"""Read-only Guance replay & SQLite reader with deduplication, perspective grouping, and incremental watermarks."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

# Ensure src/guance is importable even without editable pip install.
_REPO_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from guance.infrastructure.storage.replays import (  # noqa: E402
    PUBLIC_REPLAY_SCHEMA,
    replay_richness_score,
    validate_public_replay_document,
)

from .models import assert_no_forbidden_keys, read_json, sha256_obj  # noqa: E402


@dataclass(frozen=True)
class LoadedReplay:
    game_uid: str
    match_group_id: str
    source_id: str
    file_path: str
    content_sha256: str
    deal_action_hash: str
    richness: tuple[int, int, int, int, int, int]
    doc: dict[str, Any]


@dataclass
class ScanResult:
    selected: list[LoadedReplay] = field(default_factory=list)
    pending_unsettled: list[dict[str, Any]] = field(default_factory=list)
    skipped_existing: list[dict[str, Any]] = field(default_factory=list)
    skipped_filtered: list[dict[str, Any]] = field(default_factory=list)
    anomalies: list[dict[str, Any]] = field(default_factory=list)
    total_files_scanned: int = 0


def load_prior_watermarks(output_root: Path) -> dict[str, str]:
    """Load game_uid -> content_sha256 watermarks from prior finalized or active batches."""
    watermarks: dict[str, str] = {}
    if not output_root.is_dir():
        return watermarks
    for manifest_path in sorted(output_root.glob("*/manifest.json")):
        try:
            manifest = read_json(manifest_path)
        except Exception:
            continue
        if not isinstance(manifest, Mapping):
            continue
        wm = manifest.get("game_watermarks")
        if isinstance(wm, Mapping):
            for uid, digest in wm.items():
                if isinstance(uid, str) and isinstance(digest, str) and digest:
                    watermarks[uid] = digest
    return watermarks


def _read_db_match_index(db_path: Path | None) -> dict[tuple[str, str], dict[str, Any]]:
    """Read-only lookup from guance.db matches table for optional metadata enrichment."""
    if db_path is None or not db_path.is_file():
        return {}
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    out: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return {}
    try:
        rows = conn.execute(
            """
            SELECT session_id, game_id, model_id, model_version, model_sha256,
                   room_tag, play_mode, autoplay_used, double_mode, double_decision,
                   double_reason, opening_strength, archived
            FROM matches
            """
        ).fetchall()
        for row in rows:
            key = (str(row["session_id"]), str(row["game_id"]))
            out[key] = dict(row)
    except sqlite3.Error:
        return {}
    finally:
        conn.close()
    return out


def compute_deal_action_hash(doc: Mapping[str, Any]) -> str:
    """Stable content hash of public deal/table action flow (seat-agnostic for cross-device duo grouping)."""
    actions_sig = []
    for act in doc.get("actions") or ():
        if not isinstance(act, Mapping):
            continue
        cards = sorted(int(c) for c in (act.get("cards") or ()) if isinstance(c, int))
        actions_sig.append((
            int(act.get("player", -1)),
            str(act.get("kind") or ""),
            cards,
            act.get("combo_type"),
        ))
    payload = {
        "level": int(doc.get("level", 0) or 0),
        "first_seat": int(doc.get("first_seat", -1)),
        "actions": actions_sig,
    }
    return sha256_obj(payload)[:24]


def compute_replay_content_hash(doc: Mapping[str, Any]) -> str:
    """Deterministic fingerprint of all review-relevant replay fields (for incremental change detection)."""
    payload = {
        "session_id": doc.get("session_id"),
        "game_id": doc.get("game_id"),
        "final_phase": doc.get("final_phase"),
        "level": doc.get("level"),
        "my_seat": doc.get("my_seat"),
        "first_seat": doc.get("first_seat"),
        "my_initial_hand": sorted(doc.get("my_initial_hand") or ()),
        "actions": doc.get("actions") or (),
        "decisions": doc.get("decisions") or (),
        "settlement": doc.get("settlement") or {},
        "double": doc.get("double") or {},
        "model": doc.get("model") or {},
        "room": doc.get("room") or {},
    }
    return sha256_obj(payload)[:32]


def _is_settled_complete(doc: Mapping[str, Any]) -> tuple[bool, str]:
    if str(doc.get("final_phase") or "") != "settled":
        return False, f"final_phase={doc.get('final_phase')!r}"
    settlement = doc.get("settlement")
    if not isinstance(settlement, Mapping):
        return False, "missing_settlement"
    ranks = settlement.get("finish_ranks")
    if not isinstance(ranks, list) or len(ranks) != 4 or sorted(ranks) != [1, 2, 3, 4]:
        return False, "incomplete_finish_ranks"
    return True, "ok"


def _merge_db_metadata(doc: dict[str, Any], db_row: Mapping[str, Any] | None) -> dict[str, Any]:
    if not db_row:
        return doc
    merged = dict(doc)
    model = dict(merged.get("model") or {})
    for field_name in ("model_id", "model_version", "model_sha256"):
        if not model.get(field_name) and db_row.get(field_name):
            model[field_name] = str(db_row[field_name])
    merged["model"] = model
    room = dict(merged.get("room") or {})
    if not room.get("tag") and db_row.get("room_tag"):
        room["tag"] = str(db_row["room_tag"])
    merged["room"] = room
    dbl = dict(merged.get("double") or {})
    for src_k, dst_k in (
        ("double_mode", "mode"),
        ("double_decision", "decision"),
        ("double_reason", "reason"),
        ("opening_strength", "opening_strength"),
    ):
        if not dbl.get(dst_k) and db_row.get(src_k) not in (None, ""):
            dbl[dst_k] = db_row[src_k]
    merged["double"] = dbl
    if "play_mode" not in merged and db_row.get("play_mode"):
        merged["play_mode"] = str(db_row["play_mode"])
    if "autoplay_used" not in merged and db_row.get("autoplay_used") is not None:
        merged["autoplay_used"] = bool(db_row["autoplay_used"])
    return merged


def scan_replays(
    sources: Sequence[tuple[str, Path]],
    *,
    db_path: Path | None = None,
    prior_watermarks: Mapping[str, str] | None = None,
    only_new: bool = False,
    session_filter: str = "",
    model_filter: str = "",
    room_filter: str = "",
    since_iso: str = "",
    until_iso: str = "",
    include_unsettled: bool = False,
    limit: int | None = None,
    latest: bool = False,
) -> ScanResult:
    """Strictly read-only scan, validation, deduplication, and incremental selection of Guance replays."""
    result = ScanResult()
    db_index = _read_db_match_index(db_path)
    wm = dict(prior_watermarks or {})

    # Dedup same-perspective copies by (my_seat, deal_action_hash) -> keep richest replay.
    by_perspective: dict[tuple[int, str], LoadedReplay] = {}

    for source_id, root_path in sources:
        root = Path(root_path)
        if not root.exists():
            result.anomalies.append({
                "source_id": source_id,
                "file_path": str(root),
                "reason": "source_path_missing",
            })
            continue
        files = [root] if root.is_file() else sorted(root.rglob("*.json"))
        for fpath in files:
            result.total_files_scanned += 1
            try:
                raw_doc = json.loads(fpath.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                result.anomalies.append({
                    "source_id": source_id,
                    "file_path": str(fpath),
                    "reason": f"json_parse_error:{type(exc).__name__}",
                })
                continue

            if not isinstance(raw_doc, dict) or raw_doc.get("schema") != PUBLIC_REPLAY_SCHEMA:
                result.anomalies.append({
                    "source_id": source_id,
                    "file_path": str(fpath),
                    "reason": "unsupported_schema",
                })
                continue

            try:
                validate_public_replay_document(raw_doc)
                assert_no_forbidden_keys(raw_doc, context=str(fpath.name))
            except ValueError as exc:
                result.anomalies.append({
                    "source_id": source_id,
                    "file_path": str(fpath),
                    "session_id": str(raw_doc.get("session_id") or ""),
                    "game_id": str(raw_doc.get("game_id") or ""),
                    "reason": f"validation_error:{exc}",
                })
                continue

            sid = str(raw_doc["session_id"]).strip()
            gid = str(raw_doc["game_id"]).strip()
            doc = _merge_db_metadata(raw_doc, db_index.get((sid, gid)))

            # Structural integrity checks
            my_seat = doc.get("my_seat", -1)
            level = doc.get("level", 0)
            init_hand = doc.get("my_initial_hand")
            if my_seat not in (0, 1, 2, 3) or not isinstance(level, int) or not (1 <= level <= 13):
                result.anomalies.append({
                    "source_id": source_id,
                    "file_path": str(fpath),
                    "session_id": sid,
                    "game_id": gid,
                    "reason": "invalid_seat_or_level",
                })
                continue
            if not isinstance(init_hand, list) or len(init_hand) != 27 or len(set(init_hand)) != 27:
                result.anomalies.append({
                    "source_id": source_id,
                    "file_path": str(fpath),
                    "session_id": sid,
                    "game_id": gid,
                    "reason": f"incomplete_initial_hand:{len(init_hand) if isinstance(init_hand, list) else 'none'}",
                })
                continue
            if not doc.get("actions"):
                result.anomalies.append({
                    "source_id": source_id,
                    "file_path": str(fpath),
                    "session_id": sid,
                    "game_id": gid,
                    "reason": "empty_actions",
                })
                continue

            # Apply scope filters
            if session_filter and session_filter not in sid:
                result.skipped_filtered.append({"session_id": sid, "game_id": gid, "filter": "session"})
                continue
            model_id = str((doc.get("model") or {}).get("model_id") or "")
            if model_filter and model_filter not in model_id:
                result.skipped_filtered.append({"session_id": sid, "game_id": gid, "filter": "model"})
                continue
            room_tag = str((doc.get("room") or {}).get("tag") or "")
            if room_filter and room_filter != room_tag:
                result.skipped_filtered.append({"session_id": sid, "game_id": gid, "filter": "room"})
                continue
            ts = str(doc.get("ended_at") or doc.get("started_at") or "")
            if since_iso and ts and ts < since_iso:
                result.skipped_filtered.append({"session_id": sid, "game_id": gid, "filter": "since"})
                continue
            if until_iso and ts and ts > until_iso:
                result.skipped_filtered.append({"session_id": sid, "game_id": gid, "filter": "until"})
                continue

            settled_ok, settled_reason = _is_settled_complete(doc)
            if not settled_ok and not include_unsettled:
                result.pending_unsettled.append({
                    "source_id": source_id,
                    "session_id": sid,
                    "game_id": gid,
                    "file_path": str(fpath),
                    "reason": settled_reason,
                })
                continue

            device_id = str(doc.get("device_id") or "local").strip() or "local"
            game_uid = f"{source_id}:{device_id}:{sid}:{gid}"
            content_sha = compute_replay_content_hash(doc)
            if only_new and wm.get(game_uid) == content_sha:
                result.skipped_existing.append({
                    "game_uid": game_uid,
                    "session_id": sid,
                    "game_id": gid,
                    "content_sha256": content_sha,
                })
                continue

            da_hash = compute_deal_action_hash(doc)
            richness = replay_richness_score(doc)
            loaded = LoadedReplay(
                game_uid=game_uid,
                match_group_id=f"mg_{da_hash[:16]}",
                source_id=source_id,
                file_path=str(fpath),
                content_sha256=content_sha,
                deal_action_hash=da_hash,
                richness=richness,
                doc=doc,
            )

            persp_key = (int(my_seat), da_hash)
            prev = by_perspective.get(persp_key)
            if prev is not None:
                if richness > prev.richness:
                    result.anomalies.append({
                        "source_id": prev.source_id,
                        "session_id": prev.doc.get("session_id"),
                        "game_id": prev.doc.get("game_id"),
                        "reason": "duplicate_perspective_superseded",
                        "kept_game_uid": loaded.game_uid,
                    })
                    by_perspective[persp_key] = loaded
                else:
                    result.anomalies.append({
                        "source_id": loaded.source_id,
                        "session_id": sid,
                        "game_id": gid,
                        "reason": "duplicate_perspective_skipped",
                        "kept_game_uid": prev.game_uid,
                    })
                continue
            by_perspective[persp_key] = loaded

    ordered = sorted(
        by_perspective.values(),
        key=lambda item: (
            str(item.doc.get("ended_at") or item.doc.get("started_at") or ""),
            item.game_uid,
        ),
    )
    if limit is not None and limit > 0:
        ordered = ordered[-limit:] if latest else ordered[:limit]
    result.selected = ordered
    return result
