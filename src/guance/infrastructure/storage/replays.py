"""Lightweight, privacy-safe standard public replay storage and capture backfill.

Every completed game is recorded as one self-contained UTF-8 JSON file under
``<data_dir>/replays/<session_id>/<game_id>.json`` conforming to schema
``guance-public-replay-v1``.

Strict privacy boundaries:
  - Stores ONLY our own initial 27-card hand, publicly played actions on the
    table, our own model recommendations / autoplay telemetry, and public
    numeric settlement economics.
  - NEVER stores hidden opponent unplayed cards (``3008.field13`` /
    ``SettlementEvent.remaining_hands``), player nicknames/avatars/OpenIDs
    (``3008.field22``), cookies, authorization headers, CA keys, or absolute
    filesystem paths.
"""
from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import threading
from typing import Any

from guance.domain.cards import CardCodecError, card_label
from guance.domain.events import (
    ActionEvent,
    DealEvent,
    InformationalEvent,
    OwnSeatCandidateEvent,
    SettlementEvent,
    StartEvent,
)
from guance.domain.table_economics import (
    TableEconomicsSnapshot,
    compute_table_economics,
    extract_table_economics_from_table,
)
from guance.domain.win_stats import classify_room_tag, evaluate_game_outcome, relative_seat_label
from guance.infrastructure.protocol import live

PUBLIC_REPLAY_SCHEMA = "guance-public-replay-v1"
PUBLIC_REPLAY_SCHEMA_VERSION = 1
MAX_REPLAY_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB safety ceiling per single game replay

_SAFE_SEGMENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_FORBIDDEN_REPLAY_KEYS = frozenset({
    "remaining_hands",
    "opponent_hands",
    "hidden_hands",
    "private_hands",
    "partner_hand",
    "partner_cards",
    "eval_obs",
    "partner_eval_obs",
    "nicknames",
    "player_names",
    "openid",
    "unionid",
    "cookie",
    "cookies",
    "authorization",
    "private_key",
    "ca_key",
})
_SAFE_DECISION_META_KEYS = frozenset({
    "route",
    "use_shared_model",
    "partner_reason",
    "partner_reconciled",
    "gate_kind",
    "search_triggered",
    "search_overridden",
    "soft_fuse_tripped",
    "hard_fuse_tripped",
    "wave_cap_tripped",
    "blade_triggered",
    "blade_name",
    "blade_overridden",
    "fuse_tripped",
    "rollouts",
    "ort_calls",
    "m_worlds_4p",
    "decision_backend",
    "fast_table_ok",
    "fast_table_fail_code",
    "belief_used",
    "belief_postgate",
    "belief_k_1t",
    "belief_p_1t",
    "mult_applied",
    "human_pass_cal_applied",
    "switched_via_3lock_1t",
    "v2_engine_tag",
})
_BOMB_COMBO_TYPES = frozenset({8, 9, 10, 11})


def sanitize_decision_meta(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Filter per-turn inference metadata to strictly non-sensitive scalar keys."""
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Any] = {}
    for key in _SAFE_DECISION_META_KEYS:
        if key not in raw:
            continue
        val = raw.get(key)
        if type(val) is bool:
            out[key] = val
        elif type(val) is int and 0 <= val <= 1_000_000:
            out[key] = val
        elif type(val) is float and 0.0 <= val <= 100.0:
            out[key] = round(val, 4)
        elif isinstance(val, str):
            text = val.strip()[:64]
            if text and all(ch.isalnum() or ch in "._:-" for ch in text):
                out[key] = text
    return out


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _ts_to_iso(ts: float | None) -> str:
    if ts is None or ts <= 0:
        return ""
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).replace(microsecond=0).isoformat()
    except (OSError, OverflowError, ValueError):
        return ""


def _parse_iso_ts(value: str | None) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def safe_replay_segment(value: str, fallback: str) -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", str(value or "").strip()).strip("._")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned[:96]


def replay_relative_path(session_id: str, game_id: str) -> str:
    sid = safe_replay_segment(session_id, "session")
    gid = safe_replay_segment(game_id, "game")
    return f"{sid}/{gid}.json"


def safe_card_codes(raw_cards: Any) -> list[int]:
    if not isinstance(raw_cards, (list, tuple)):
        return []
    out: list[int] = []
    for item in raw_cards:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            code = item
        elif isinstance(item, Mapping) and isinstance(item.get("code"), int) and not isinstance(item.get("code"), bool):
            code = int(item["code"])
        else:
            continue
        try:
            card_label(code)
            out.append(code)
        except CardCodecError:
            continue
    return out


def card_labels_for_codes(codes: Sequence[int]) -> list[str]:
    labels: list[str] = []
    for code in codes:
        try:
            labels.append(card_label(int(code)))
        except (CardCodecError, TypeError, ValueError):
            labels.append(str(code))
    return labels


def format_candidates_for_storage(
    raw_candidates: Any,
    *,
    max_candidates: int = 5,
) -> tuple[str, str, float | None, str, list[dict[str, Any]]]:
    """Extract bounded privacy-safe Top-1 & Top-N decision fields from advice wire candidates.

    Returns ``(top1_cards_csv, top1_labels_csv, top1_top2_gap, candidates_json, candidates_list)``.
    """
    if not isinstance(raw_candidates, list) or not raw_candidates:
        return ("", "", None, "", [])
    cleaned: list[dict[str, Any]] = []
    scores: list[float | None] = []
    for idx, entry in enumerate(raw_candidates[:max_candidates], start=1):
        if not isinstance(entry, Mapping):
            continue
        codes = safe_card_codes(entry.get("cards"))
        labels = card_labels_for_codes(codes)
        raw_score = entry.get("score")
        score_val: float | None = None
        if isinstance(raw_score, (int, float)) and not isinstance(raw_score, bool):
            fval = float(raw_score)
            if fval == fval and abs(fval) != float("inf"):
                score_val = round(fval, 6)
        scores.append(score_val)
        kind = str(entry.get("kind") or "").strip()[:48]
        rank_raw = entry.get("rank", idx)
        try:
            rank = max(1, int(rank_raw))
        except (TypeError, ValueError):
            rank = idx
        item: dict[str, Any] = {
            "rank": rank,
            "kind": kind,
            "cards": codes,
            "labels": labels,
        }
        if score_val is not None:
            item["score"] = score_val
        cleaned.append(item)

    if not cleaned:
        return ("", "", None, "", [])
    top1 = cleaned[0]
    top1_cards_csv = ",".join(str(c) for c in top1["cards"])[:200]
    top1_labels_csv = " ".join(top1["labels"])[:240]
    gap: float | None = None
    if len(scores) >= 2 and scores[0] is not None and scores[1] is not None:
        gap = round(float(scores[0]) - float(scores[1]), 6)
    cand_json = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))
    if len(cand_json) > 4096:
        cand_json = json.dumps(cleaned[:3], ensure_ascii=False, separators=(",", ":"))[:4096]
    return (top1_cards_csv, top1_labels_csv, gap, cand_json, cleaned)


def validate_public_replay_document(doc: Any) -> dict[str, Any]:
    """Validate that a parsed JSON object is a privacy-safe public replay document."""
    if not isinstance(doc, dict):
        raise ValueError("replay document must be a JSON object")
    if doc.get("schema") != PUBLIC_REPLAY_SCHEMA:
        raise ValueError(f"unsupported replay schema: {doc.get('schema')!r}")
    if doc.get("schema_version") != PUBLIC_REPLAY_SCHEMA_VERSION:
        raise ValueError(f"unsupported replay schema_version: {doc.get('schema_version')!r}")
    if not str(doc.get("session_id") or "").strip() or not str(doc.get("game_id") or "").strip():
        raise ValueError("replay document missing session_id or game_id")

    def _scan_keys(obj: Any, depth: int = 0) -> None:
        if depth > 8:
            raise ValueError("replay document nesting too deep")
        if isinstance(obj, dict):
            for k, v in obj.items():
                if str(k).strip().lower() in _FORBIDDEN_REPLAY_KEYS:
                    raise ValueError(f"forbidden private field in replay: {k!r}")
                _scan_keys(v, depth + 1)
        elif isinstance(obj, list):
            for elem in obj:
                _scan_keys(elem, depth + 1)

    _scan_keys(doc)

    hand = doc.get("my_initial_hand")
    if hand is not None:
        if not isinstance(hand, list) or len(hand) > 27:
            raise ValueError("replay my_initial_hand must be a list of at most 27 card codes")
        for code in hand:
            if not isinstance(code, int) or isinstance(code, bool):
                raise ValueError("replay my_initial_hand contains non-integer card code")
            card_label(code)

    actions = doc.get("actions")
    if not isinstance(actions, list):
        raise ValueError("replay actions must be a list")
    return doc


def replay_richness_score(doc: Mapping[str, Any]) -> tuple[int, int, int, int, int, int]:
    """Monotonic richness tuple used to decide whether an incoming replay supersedes an existing one."""
    settled = 1 if str(doc.get("final_phase") or "") == "settled" else 0
    has_beans = 0
    settlement = doc.get("settlement")
    if isinstance(settlement, Mapping) and settlement.get("my_bean_delta") is not None:
        has_beans = 1
    econ = doc.get("table_economics")
    has_econ = 1 if isinstance(econ, Mapping) else 0
    tl_count = (
        len(econ.get("double_timeline"))
        if isinstance(econ, Mapping) and isinstance(econ.get("double_timeline"), list)
        else 0
    )
    decisions = doc.get("decisions")
    dec_count = len(decisions) if isinstance(decisions, list) else 0
    actions = doc.get("actions")
    act_count = len(actions) if isinstance(actions, list) else 0
    return (settled, has_beans, has_econ, tl_count, dec_count, act_count)


def _build_replay_settlement_dict(
    *,
    outcome: Any | None,
    ranks: Sequence[int],
    econ: TableEconomicsSnapshot,
) -> dict[str, Any]:
    """Build canonical replay ``settlement`` dictionary from pure domain economics SSOT."""
    settlement: dict[str, Any] = {}
    if outcome is not None:
        settlement.update({
            "won": bool(outcome.won),
            "grade_delta": int(outcome.grade_delta),
            "tier": str(outcome.tier),
            "my_rank": int(outcome.my_rank),
            "partner_rank": int(outcome.partner_rank),
        })
    rank_list = [int(r) for r in ranks] if len(ranks) == 4 else []
    if len(rank_list) == 4 and sorted(rank_list) == [1, 2, 3, 4]:
        settlement["finish_ranks"] = rank_list
    if econ.seat_double_multipliers is not None:
        settlement["table_double_mults"] = list(econ.seat_double_multipliers)
        if 0 <= econ.my_seat < 4:
            settlement["my_double_mult"] = int(econ.my_double_mult)
    if econ.seat_bean_deltas is not None:
        settlement["table_bean_deltas"] = list(econ.seat_bean_deltas)
        if econ.my_bean_delta is not None:
            settlement["my_bean_delta"] = int(econ.my_bean_delta)
        if econ.net_bean_delta is not None:
            settlement["net_bean_delta"] = int(econ.net_bean_delta)
    if econ.seat_settlement_flags is not None:
        settlement["table_settle_flags"] = list(econ.seat_settlement_flags)
    if econ.grade_multiplier is not None:
        settlement["grade_multiplier"] = int(econ.grade_multiplier)
    if econ.table_multiplier is not None:
        settlement["table_multiplier"] = round(float(econ.table_multiplier), 4)
    if econ.double_factor is not None:
        settlement["double_factor"] = round(float(econ.double_factor), 4)
    if econ.server_duration_s is not None:
        settlement["server_duration_s"] = max(0, int(econ.server_duration_s))
    return settlement


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


def _normalize_table_actions(raw_history: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_history, (list, tuple)):
        return []
    actions: list[dict[str, Any]] = []
    for idx, entry in enumerate(raw_history):
        if not isinstance(entry, Mapping):
            continue
        try:
            player = int(entry.get("player", -1))
        except (TypeError, ValueError):
            player = -1
        kind = str(entry.get("kind") or "").strip().lower()
        if kind not in {"play", "pass"}:
            continue
        codes = safe_card_codes(entry.get("cards")) if kind == "play" else []
        combo_raw = entry.get("combo_type")
        combo_type = int(combo_raw) if isinstance(combo_raw, int) and not isinstance(combo_raw, bool) else None
        rem_raw = entry.get("remaining_after")
        rem_after = int(rem_raw) if isinstance(rem_raw, int) and not isinstance(rem_raw, bool) else None
        trick_raw = entry.get("trick")
        trick_val = int(trick_raw) if isinstance(trick_raw, int) and not isinstance(trick_raw, bool) else None
        finish_raw = entry.get("finish_rank")
        finish_rank = int(finish_raw) if isinstance(finish_raw, int) and not isinstance(finish_raw, bool) else None
        free_lead = entry.get("is_free_lead")
        if free_lead is None:
            free_lead = entry.get("free_lead")
        act: dict[str, Any] = {
            "idx": idx,
            "player": player,
            "kind": kind,
            "cards": codes,
            "labels": card_labels_for_codes(codes),
        }
        if combo_type is not None:
            act["combo_type"] = combo_type
        if rem_after is not None:
            act["remaining_after"] = rem_after
        if trick_val is not None:
            act["trick"] = trick_val
        if isinstance(free_lead, bool):
            act["is_free_lead"] = free_lead
        if bool(entry.get("is_hosted", False)):
            act["is_hosted"] = True
        if finish_rank is not None and finish_rank in (1, 2, 3, 4):
            act["finish_rank"] = finish_rank
        actions.append(act)
    return actions


class PublicReplayRecorder:
    """Default-on, zero-frame-I/O live public replay accumulator.

    Buffers lightweight state for active games in memory and performs a single
    atomic JSON write per completed game on ``ended`` / ``settled``.
    """

    def __init__(
        self,
        replays_dir: Path | str,
        *,
        device_id: str = "",
        device_name: str = "",
    ) -> None:
        self._root = Path(replays_dir)
        self._device_id = str(device_id or "").strip()[:64]
        self._device_name = str(device_name or "").strip()[:48]
        self._lock = threading.RLock()
        self._games: dict[tuple[str, str], dict[str, Any]] = {}
        self._finalized_paths: dict[tuple[str, str], str] = {}

    @property
    def root(self) -> Path:
        return self._root

    def set_device_identity(self, device_id: str, device_name: str = "") -> None:
        with self._lock:
            if device_id:
                self._device_id = str(device_id).strip()[:64]
            self._device_name = str(device_name or "").strip()[:48]

    def _get_or_create(self, session_id: str, game_id: str) -> dict[str, Any]:
        key = (session_id, game_id)
        buf = self._games.get(key)
        if buf is None:
            if len(self._games) >= 16:
                oldest = next(iter(self._games))
                self._games.pop(oldest, None)
            buf = {
                "session_id": session_id,
                "game_id": game_id,
                "started_at": "",
                "level": 0,
                "my_seat": -1,
                "first_seat": -1,
                "room": {"tag": "", "ticket": None, "base_score": None, "cap": None},
                "model": {"model_id": "", "model_version": "", "model_sha256": ""},
                "my_initial_hand": [],
                "actions": [],
                "double": {},
                "decisions": {},  # state_version -> dict
                "hosted_actions_by_seat": [0, 0, 0, 0],
                "bombs_by_seat": [0, 0, 0, 0],
                "total_tricks": 0,
                "capture_rel_path": "",
                "episode_id": "",
                "last_doc": None,
            }
            self._games[key] = buf
        return buf

    def observe_table(self, table: Mapping[str, Any], *, started_at: str = "") -> None:
        """Record in-memory snapshots during live play (performs zero disk I/O)."""
        if not isinstance(table, Mapping):
            return
        sid = str(table.get("session_id") or "").strip()
        gid = str(table.get("game_id") or "").strip()
        if not sid or not gid:
            return
        with self._lock:
            buf = self._get_or_create(sid, gid)
            if started_at and not buf["started_at"]:
                buf["started_at"] = str(started_at).strip()
            elif not buf["started_at"]:
                buf["started_at"] = _utc_now()
            try:
                lvl = int(table.get("level", 0) or 0)
                if lvl > 0:
                    buf["level"] = lvl
            except (TypeError, ValueError):
                pass
            try:
                ms = int(table.get("my_seat", -1))
                if ms in range(4):
                    buf["my_seat"] = ms
            except (TypeError, ValueError):
                pass
            try:
                fs = int(table.get("first_seat", -1))
                if fs in range(4):
                    buf["first_seat"] = fs
            except (TypeError, ValueError):
                pass

            # Capture opening hand cleanly (prefer full 27-card hand; never shrink).
            hand_codes = safe_card_codes(table.get("hand"))
            if hand_codes and (not buf["my_initial_hand"] or len(hand_codes) > len(buf["my_initial_hand"])):
                buf["my_initial_hand"] = hand_codes[:27]

            room = buf["room"]
            for src_key, dst_key in (
                ("room_ticket", "ticket"),
                ("room_base_score", "base_score"),
                ("room_cap", "cap"),
            ):
                val = table.get(src_key)
                if isinstance(val, int) and not isinstance(val, bool):
                    room[dst_key] = val
            r_tag = str(table.get("room_tag") or "").strip()[:40]
            if r_tag:
                room["tag"] = r_tag
            elif not room["tag"]:
                room["tag"] = classify_room_tag(room["ticket"], room["base_score"], room["cap"])

            actions = _normalize_table_actions(table.get("history"))
            if len(actions) >= len(buf["actions"]):
                buf["actions"] = actions
            try:
                trick = int(table.get("trick", 0) or 0)
                if trick > buf["total_tricks"]:
                    buf["total_tricks"] = trick
            except (TypeError, ValueError):
                pass
            raw_hosted = table.get("hosted_actions_by_seat")
            if isinstance(raw_hosted, (list, tuple)) and len(raw_hosted) == 4:
                buf["hosted_actions_by_seat"] = [max(0, int(v or 0)) for v in raw_hosted]
            raw_bombs = table.get("bombs_by_seat")
            if isinstance(raw_bombs, (list, tuple)) and len(raw_bombs) == 4:
                buf["bombs_by_seat"] = [max(0, int(v or 0)) for v in raw_bombs]

    def observe_advice(
        self,
        *,
        session_id: str,
        game_id: str,
        state_version: int,
        trick: int = 0,
        is_free_lead: bool = False,
        hand_size: int = 0,
        pre_history_len: int | None = None,
        model_id: str = "",
        model_version: str = "",
        model_sha256: str = "",
        advice_status: str = "ready",
        defer_code: str = "",
        elapsed_ms: float | None = None,
        candidates: list[dict[str, Any]] | None = None,
        top1_kind: str = "",
        top1_score: float | None = None,
        top1_top2_gap: float | None = None,
        decision_meta: Mapping[str, Any] | None = None,
    ) -> None:
        sid = str(session_id or "").strip()
        gid = str(game_id or "").strip()
        sv = int(state_version or 0)
        if not sid or not gid or sv <= 0:
            return
        with self._lock:
            buf = self._get_or_create(sid, gid)
            if model_id:
                buf["model"]["model_id"] = str(model_id).strip()[:128]
            if model_version:
                buf["model"]["model_version"] = str(model_version).strip()[:128]
            if model_sha256:
                buf["model"]["model_sha256"] = str(model_sha256).strip()[:64]
            entry = buf["decisions"].setdefault(sv, {"state_version": sv})
            entry["trick"] = max(0, int(trick or 0))
            entry["is_free_lead"] = bool(is_free_lead)
            entry["hand_size"] = max(0, int(hand_size or 0))
            if isinstance(pre_history_len, int) and not isinstance(pre_history_len, bool) and pre_history_len >= 0:
                entry["pre_history_len"] = int(pre_history_len)
            if model_id:
                entry["model_id"] = str(model_id).strip()[:128]
            entry["advice_status"] = str(advice_status or "ready")[:32]
            if defer_code:
                entry["defer_code"] = str(defer_code)[:64]
            if elapsed_ms is not None:
                entry["elapsed_ms"] = round(float(elapsed_ms), 3)
            if top1_kind:
                entry["top1_kind"] = str(top1_kind)[:48]
            if top1_score is not None:
                entry["top1_score"] = round(float(top1_score), 6)
            if top1_top2_gap is not None:
                entry["top1_top2_gap"] = round(float(top1_top2_gap), 6)
            if candidates:
                entry["candidates"] = list(candidates[:5])
                first = candidates[0]
                if isinstance(first, Mapping):
                    entry["top1_cards"] = list(first.get("cards") or [])
                    entry["top1_labels"] = list(first.get("labels") or [])
            safe_meta = sanitize_decision_meta(decision_meta)
            if safe_meta:
                entry["decision_meta"] = safe_meta

    def observe_autoplay_event(self, event: str, payload: Mapping[str, Any] | None) -> None:
        if not isinstance(payload, Mapping):
            return
        sid = str(payload.get("session_id") or "").strip()
        gid = str(payload.get("game_id") or "").strip()
        if not sid or not gid:
            return
        safe_event = str(event or "").strip()
        with self._lock:
            buf = self._get_or_create(sid, gid)
            if safe_event == "autoplay_double_decision":
                dbl: dict[str, Any] = {
                    "mode": str(payload.get("double_mode") or "")[:40],
                    "decision": str(payload.get("double_decision") or "")[:40],
                    "reason": str(payload.get("double_reason") or "")[:80],
                    "clicked_double": bool(payload.get("clicked_double", False)),
                }
                strength = payload.get("opening_strength")
                if isinstance(strength, (int, float)) and not isinstance(strength, bool):
                    dbl["opening_strength"] = round(float(strength), 4)
                buf["double"] = dbl
            elif safe_event in {"autoplay_action", "autoplay_paused"}:
                try:
                    sv = int(payload.get("state_version", 0) or 0)
                except (TypeError, ValueError):
                    sv = 0
                if sv > 0:
                    entry = buf["decisions"].setdefault(sv, {"state_version": sv})
                    if safe_event == "autoplay_action" and payload.get("ok") is True:
                        kind = str(payload.get("kind") or "")
                        if kind in {"play", "pass"}:
                            entry["autoplay_action"] = kind
                    elif safe_event == "autoplay_paused":
                        reason = str(payload.get("reason") or "")
                        if reason and reason != "user_stop":
                            entry["autoplay_pause_reason"] = reason[:64]
                    pause_detail = str(payload.get("pause_detail") or "").strip()[:240]
                    if pause_detail:
                        entry["pause_detail"] = pause_detail

    def finalize_game(
        self,
        table: Mapping[str, Any],
        *,
        started_at: str = "",
        model_id: str = "",
        model_version: str = "",
        model_sha256: str = "",
        capture_rel_path: str = "",
        episode_id: str = "",
    ) -> str:
        """Atomically persist the completed game's public replay and return its relative path."""
        if not isinstance(table, Mapping):
            return ""
        phase = str(table.get("phase") or "").strip()
        if phase not in {"ended", "settled"}:
            return ""
        sid = str(table.get("session_id") or "").strip()
        gid = str(table.get("game_id") or "").strip()
        if not sid or not gid:
            return ""

        with self._lock:
            self.observe_table(table, started_at=started_at)
            buf = self._get_or_create(sid, gid)
            clean_started = str(started_at or "").strip()
            if clean_started:
                buf["started_at"] = clean_started
            if model_id:
                buf["model"]["model_id"] = str(model_id).strip()[:128]
            if model_version:
                buf["model"]["model_version"] = str(model_version).strip()[:128]
            if model_sha256:
                buf["model"]["model_sha256"] = str(model_sha256).strip()[:64]
            if capture_rel_path:
                buf["capture_rel_path"] = str(capture_rel_path).strip().replace("\\", "/")[:240]
            if episode_id:
                buf["episode_id"] = str(episode_id).strip()[:128]

            my_seat = int(buf["my_seat"])
            first_seat = int(buf["first_seat"])
            raw_ranks = table.get("finish_ranks_by_seat", ())
            ranks: list[int] = []
            if isinstance(raw_ranks, (list, tuple)) and len(raw_ranks) == 4:
                try:
                    ranks = [int(v) for v in raw_ranks]
                except (TypeError, ValueError):
                    ranks = []

            outcome = evaluate_game_outcome(my_seat, ranks) if len(ranks) == 4 else None
            table_for_econ = dict(table)
            if my_seat in range(4):
                table_for_econ["my_seat"] = my_seat
            econ = extract_table_economics_from_table(
                table_for_econ,
                room_tag=buf["room"]["tag"],
                room_ticket=buf["room"]["ticket"],
                room_base_score=buf["room"]["base_score"],
                room_cap=buf["room"]["cap"],
            )
            room = {
                "tag": econ.room_tag,
                "ticket": econ.room_ticket,
                "base_score": econ.room_base_score,
                "cap": econ.room_cap,
            }
            settlement = _build_replay_settlement_dict(outcome=outcome, ranks=ranks, econ=econ)

            decisions_list = [
                buf["decisions"][sv] for sv in sorted(buf["decisions"].keys())
            ]
            init_hand = list(buf["my_initial_hand"])
            doc: dict[str, Any] = {
                "schema": PUBLIC_REPLAY_SCHEMA,
                "schema_version": PUBLIC_REPLAY_SCHEMA_VERSION,
                "source": "live",
                "device_id": self._device_id,
                "device_name": self._device_name,
                "session_id": sid,
                "game_id": gid,
                "started_at": buf["started_at"],
                "ended_at": _utc_now(),
                "final_phase": phase,
                "level": int(buf["level"]),
                "my_seat": my_seat,
                "first_seat": first_seat,
                "first_seat_rel": relative_seat_label(my_seat, first_seat),
                "room": room,
                "model": dict(buf["model"]),
                "my_initial_hand": init_hand,
                "my_initial_hand_labels": card_labels_for_codes(init_hand),
                "actions": list(buf["actions"]),
                "total_actions": len(buf["actions"]),
                "total_tricks": int(buf["total_tricks"]),
                "hosted_actions_by_seat": list(buf["hosted_actions_by_seat"]),
                "bombs_by_seat": list(buf["bombs_by_seat"]),
                "double": dict(buf["double"]),
                "table_economics": econ.to_dict(),
                "decisions": decisions_list,
                "settlement": settlement,
                "capture_rel_path": buf["capture_rel_path"],
                "episode_id": buf["episode_id"],
            }
            validate_public_replay_document(doc)

            rel = replay_relative_path(sid, gid)
            dest = self._root / Path(*PurePosixPath(rel).parts)
            # Keep previous richer settlement if `ended` somehow arrives after `settled`.
            prev = buf.get("last_doc")
            if isinstance(prev, dict) and replay_richness_score(prev) > replay_richness_score(doc):
                return rel
            try:
                _atomic_write_json(dest, doc)
                buf["last_doc"] = doc
                self._finalized_paths[(sid, gid)] = rel
                return rel
            except OSError:
                return ""


# ---------------------------------------------------------------------------
# Offline Historical Backfill from local_data/debug/captures/
# ---------------------------------------------------------------------------


def _parse_games_from_frames_file(frames_path: Path) -> list[dict[str, Any]]:
    """Parse one or more privacy-safe public games from a raw debug ``frames.jsonl``.

    Uses only ``live.parse_aggregate`` public fields and NEVER reads or retains
    ``SettlementEvent.remaining_hands`` (``3008.field13``) or ``3008.field22``.
    """
    games: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    last_terms: tuple[int | None, int | None, int | None] = (None, None, None)

    with frames_path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except ValueError:
                continue
            if rec.get("host") != live.GAME_HOST or rec.get("direction") != "server":
                continue
            payload_b64 = rec.get("payload_b64")
            if not isinstance(payload_b64, str) or not payload_b64:
                continue
            try:
                payload = base64.b64decode(payload_b64)
                events = live.parse_aggregate(payload)
            except Exception:
                continue
            ts_raw = rec.get("received_at")
            ts = float(ts_raw) if isinstance(ts_raw, (int, float)) else 0.0

            for ev in events:
                if isinstance(ev, InformationalEvent):
                    if ev.room_base_score is not None:
                        last_terms = (ev.room_ticket, ev.room_base_score, ev.room_cap)
                    if cur is not None and ev.room_base_score is not None:
                        if cur["room"]["ticket"] is None and ev.room_ticket is not None:
                            cur["room"]["ticket"] = int(ev.room_ticket)
                        if cur["room"]["base_score"] is None:
                            cur["room"]["base_score"] = int(ev.room_base_score)
                        if cur["room"]["cap"] is None and ev.room_cap is not None:
                            cur["room"]["cap"] = int(ev.room_cap)
                    if cur is not None and ev.command == 3003:
                        if ev.reported_seat_snapshot and len(ev.reported_seat_snapshot) == 4:
                            snap = [max(1, int(v)) for v in ev.reported_seat_snapshot]
                            cur["live_seat_snapshot"] = snap
                            entry: dict[str, Any] = {"seat_snapshot": snap}
                            if ev.reported_actor_seat is not None and ev.reported_actor_seat in range(4):
                                entry["seat"] = int(ev.reported_actor_seat)
                                entry["mult"] = int(snap[int(ev.reported_actor_seat)])
                            if ev.reported_values:
                                entry["reported_values"] = [round(float(v), 4) for v in ev.reported_values]
                            if len(cur["double_timeline"]) < 16:
                                cur["double_timeline"].append(entry)
                elif isinstance(ev, DealEvent):
                    if cur is not None and (cur["actions"] or cur["settlement"]):
                        games.append(cur)
                    hand = safe_card_codes(ev.hand)[:27]
                    cur = {
                        "started_ts": ts,
                        "ended_ts": ts,
                        "level": max(0, int(ev.level or 0)),
                        "my_seat": int(ev.my_seat) if ev.my_seat in range(4) else -1,
                        "seat_candidates": [],
                        "first_seat": -1,
                        "room": {
                            "tag": "",
                            "ticket": last_terms[0],
                            "base_score": last_terms[1],
                            "cap": last_terms[2],
                        },
                        "my_initial_hand": hand,
                        "hand_set": set(hand),
                        "actions": [],
                        "remaining": [27, 27, 27, 27],
                        "trick": 1,
                        "is_free_lead": True,
                        "hosted_actions_by_seat": [0, 0, 0, 0],
                        "bombs_by_seat": [0, 0, 0, 0],
                        "finish_ranks_by_seat": [-1, -1, -1, -1],
                        "final_phase": "playing",
                        "live_seat_snapshot": None,
                        "double_timeline": [],
                        "settlement": {},
                    }
                elif isinstance(ev, OwnSeatCandidateEvent) and cur is not None:
                    if ev.candidate_seat_present and ev.candidate_seat in range(4):
                        ref_cards = set(safe_card_codes(ev.referenced_cards))
                        if not ref_cards or ref_cards.issubset(cur["hand_set"]):
                            cur["seat_candidates"].append(int(ev.candidate_seat))
                elif isinstance(ev, StartEvent) and cur is not None:
                    if ev.first_seat_present and ev.first_seat in range(4):
                        cur["first_seat"] = int(ev.first_seat)
                elif isinstance(ev, ActionEvent) and cur is not None:
                    cur["ended_ts"] = max(cur["ended_ts"], ts)
                    player = int(ev.player) if ev.player in range(4) else -1
                    codes = safe_card_codes(ev.cards) if ev.kind == "play" else []
                    # Physical card codes in the 108-card two-deck wire format are globally unique.
                    if cur["my_seat"] < 0 and player in range(4) and codes:
                        if any(c in cur["hand_set"] for c in codes):
                            cur["my_seat"] = player
                    if player in range(4):
                        if ev.remaining_after is not None:
                            cur["remaining"][player] = max(0, int(ev.remaining_after))
                        elif ev.kind == "play":
                            cur["remaining"][player] = max(0, cur["remaining"][player] - len(codes))
                        if ev.is_hosted:
                            cur["hosted_actions_by_seat"][player] += 1
                        if ev.kind == "play" and ev.combo_type in _BOMB_COMBO_TYPES:
                            cur["bombs_by_seat"][player] += 1
                        if ev.finish_rank in (1, 2, 3, 4):
                            cur["finish_ranks_by_seat"][player] = int(ev.finish_rank)
                    act: dict[str, Any] = {
                        "idx": len(cur["actions"]),
                        "player": player,
                        "kind": ev.kind,
                        "cards": codes,
                        "labels": card_labels_for_codes(codes),
                        "trick": int(cur["trick"]),
                        "is_free_lead": bool(cur["is_free_lead"]) if ev.kind == "play" else False,
                    }
                    if ev.combo_type is not None:
                        act["combo_type"] = int(ev.combo_type)
                    if player in range(4):
                        act["remaining_after"] = int(cur["remaining"][player])
                    if ev.is_hosted:
                        act["is_hosted"] = True
                    if ev.finish_rank in (1, 2, 3, 4):
                        act["finish_rank"] = int(ev.finish_rank)
                    cur["actions"].append(act)

                    if ev.kind == "play":
                        cur["is_free_lead"] = False
                    elif ev.kind == "pass" and ev.reset_flag in (1, 2):
                        cur["trick"] += 1
                        cur["is_free_lead"] = True
                elif isinstance(ev, SettlementEvent) and cur is not None:
                    # Strictly ignore ev.remaining_hands (3008.field13) for privacy!
                    cur["ended_ts"] = max(cur["ended_ts"], ts)
                    ranks = [int(r) for r in ev.ranks_by_seat] if len(ev.ranks_by_seat) == 4 else []
                    if len(ranks) == 4 and sorted(ranks) == [1, 2, 3, 4]:
                        cur["finish_ranks_by_seat"] = ranks
                    cur["final_phase"] = "settled"
                    if cur["room"]["base_score"] is None and isinstance(ev.base_score, int):
                        cur["room"]["base_score"] = int(ev.base_score)
                    settle: dict[str, Any] = {}
                    if len(ranks) == 4 and sorted(ranks) == [1, 2, 3, 4]:
                        settle["finish_ranks"] = ranks
                    if ev.seat_double_multipliers and len(ev.seat_double_multipliers) == 4:
                        settle["table_double_mults"] = [max(1, int(v)) for v in ev.seat_double_multipliers]
                    if ev.seat_bean_deltas and len(ev.seat_bean_deltas) == 4:
                        settle["table_bean_deltas"] = [int(v) for v in ev.seat_bean_deltas]
                    if ev.seat_settlement_flags and len(ev.seat_settlement_flags) == 4:
                        settle["table_settle_flags"] = [int(v) for v in ev.seat_settlement_flags]
                    if isinstance(ev.grade_multiplier, int):
                        settle["grade_multiplier"] = int(ev.grade_multiplier)
                    if isinstance(ev.table_multiplier, (int, float)):
                        settle["table_multiplier"] = round(float(ev.table_multiplier), 4)
                    if isinstance(ev.double_factor, (int, float)):
                        settle["double_factor"] = round(float(ev.double_factor), 4)
                    if isinstance(ev.server_duration_s, int):
                        settle["server_duration_s"] = max(0, int(ev.server_duration_s))
                    cur["settlement"] = settle

    if cur is not None and (cur["actions"] or cur["settlement"]):
        games.append(cur)

    for g in games:
        if g["my_seat"] < 0 and g["seat_candidates"]:
            counts: dict[int, int] = {}
            for seat in g["seat_candidates"]:
                counts[seat] = counts.get(seat, 0) + 1
            g["my_seat"] = max(counts.items(), key=lambda kv: kv[1])[0]
        if g["final_phase"] != "settled":
            # Check if at least 2 players finished (ended without 3008 settlement packet).
            finished_count = sum(1 for r in g["finish_ranks_by_seat"] if r in (1, 2, 3, 4))
            if finished_count >= 2:
                g["final_phase"] = "ended"
    return games


def _load_decisions_for_match(
    conn: sqlite3.Connection, session_id: str, game_id: str
) -> list[dict[str, Any]]:
    cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(turn_telemetry)").fetchall()}
    has_v5 = {"top1_cards", "top1_labels", "top1_top2_gap", "candidates_json"}.issubset(cols)
    has_pause_detail = "pause_detail" in cols
    select_cols = (
        "state_version, trick, is_free_lead, hand_size, model_id, advice_status, "
        "defer_code, top1_kind, top1_score, elapsed_ms, autoplay_action, autoplay_pause_reason"
        + (", top1_cards, top1_labels, top1_top2_gap, candidates_json" if has_v5 else "")
        + (", pause_detail" if has_pause_detail else "")
    )
    rows = conn.execute(
        f"SELECT {select_cols} FROM turn_telemetry WHERE session_id = ? AND game_id = ? ORDER BY state_version ASC",
        (session_id, game_id),
    ).fetchall()
    decisions: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = {
            "state_version": int(row["state_version"]),
            "trick": int(row["trick"] or 0),
            "is_free_lead": bool(row["is_free_lead"]),
            "hand_size": int(row["hand_size"] or 0),
            "model_id": str(row["model_id"] or ""),
            "advice_status": str(row["advice_status"] or "ready"),
        }
        if str(row["defer_code"] or ""):
            item["defer_code"] = str(row["defer_code"])
        if str(row["top1_kind"] or ""):
            item["top1_kind"] = str(row["top1_kind"])
        if row["top1_score"] is not None:
            item["top1_score"] = round(float(row["top1_score"]), 6)
        if row["elapsed_ms"] is not None:
            item["elapsed_ms"] = round(float(row["elapsed_ms"]), 3)
        if str(row["autoplay_action"] or ""):
            item["autoplay_action"] = str(row["autoplay_action"])
        if str(row["autoplay_pause_reason"] or ""):
            item["autoplay_pause_reason"] = str(row["autoplay_pause_reason"])
        if has_pause_detail and str(row["pause_detail"] or "").strip():
            item["pause_detail"] = str(row["pause_detail"]).strip()
        if has_v5:
            t1_cards = str(row["top1_cards"] or "").strip()
            if t1_cards:
                try:
                    item["top1_cards"] = [int(x) for x in t1_cards.split(",") if x.strip()]
                except ValueError:
                    pass
            t1_labels = str(row["top1_labels"] or "").strip()
            if t1_labels:
                item["top1_labels"] = t1_labels.split()
            if row["top1_top2_gap"] is not None:
                item["top1_top2_gap"] = round(float(row["top1_top2_gap"]), 6)
            raw_cand = str(row["candidates_json"] or "").strip()
            if raw_cand:
                try:
                    parsed_c = json.loads(raw_cand)
                    if isinstance(parsed_c, list):
                        item["candidates"] = parsed_c
                except ValueError:
                    pass
        decisions.append(item)
    return decisions


def _discover_capture_sources(captures_root: Path) -> list[tuple[str, str, Path, bool]]:
    """Return list of ``(capture_rel_path, fallback_session_id, frames_path, is_per_game)``."""
    if not captures_root.is_dir():
        return []
    sources: list[tuple[str, str, Path, bool]] = []

    def _scan_dir(cap_dir: Path, prefix: str) -> None:
        games_dir = cap_dir / "games"
        per_game = sorted(
            p for p in (games_dir.glob("game-*/frames.jsonl") if games_dir.is_dir() else [])
            if p.is_file() and not p.is_symlink()
        )
        if per_game:
            for gf in per_game:
                gname = gf.parent.name
                rel = f"{prefix}{cap_dir.name}/games/{gname}"
                sources.append((rel, f"capture-{prefix.replace('/', '-')}{cap_dir.name}", gf, True))
        else:
            top_frames = cap_dir / "frames.jsonl"
            if top_frames.is_file() and not top_frames.is_symlink():
                rel = f"{prefix}{cap_dir.name}"
                sources.append((rel, f"capture-{prefix.replace('/', '-')}{cap_dir.name}", top_frames, False))

    for child in sorted(p for p in captures_root.iterdir() if p.is_dir() and not p.is_symlink()):
        if child.name == "imported":
            for dev_dir in sorted(p for p in child.iterdir() if p.is_dir() and not p.is_symlink()):
                for cap_dir in sorted(p for p in dev_dir.iterdir() if p.is_dir() and not p.is_symlink()):
                    _scan_dir(cap_dir, f"imported/{dev_dir.name}/")
        else:
            _scan_dir(child, "")
    return sources


def backfill_replays_from_captures(
    data_dir: Path | str,
    *,
    store: Any | None = None,
    device_id: str = "",
    device_name: str = "",
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Idempotently reconstruct standard public replays from local debug captures.

    Joins captured games against ``guance.db`` (``matches`` + ``turn_telemetry``)
    when present, writes ``<data_dir>/replays/<session_id>/<game_id>.json``, and
    monotonically populates ``matches.replay_rel_path``.
    """
    root = Path(data_dir)
    captures_root = root / "debug" / "captures"
    replays_root = root / "replays"
    db_path = root / "data" / "guance.db"

    sources = _discover_capture_sources(captures_root)
    if not sources:
        return {
            "ok": True,
            "dry_run": dry_run,
            "sources_scanned": 0,
            "games_parsed": 0,
            "replays_written": 0,
            "replays_updated": 0,
            "replays_skipped": 0,
            "db_matches_linked": 0,
            "unlinked_replays": 0,
            "incomplete_skipped": 0,
        }

    own_conn: sqlite3.Connection | None = None
    db_lock = None
    conn: sqlite3.Connection | None = None
    if store is not None and hasattr(store, "database"):
        conn = store.database.conn
        db_lock = store.database.lock
        if not device_id:
            device_id = str(getattr(store, "device_id", "") or "")
        if not device_name:
            device_name = str(getattr(store, "device_name", "") or "")
    elif db_path.is_file():
        own_conn = sqlite3.connect(str(db_path), timeout=5.0)
        own_conn.row_factory = sqlite3.Row
        conn = own_conn

    by_cap_rel: dict[str, list[dict[str, Any]]] = {}
    all_local_matches: list[dict[str, Any]] = []
    if conn is not None:
        def _load_db() -> None:
            rows = conn.execute("SELECT * FROM matches ORDER BY id ASC").fetchall()
            for row in rows:
                d = dict(row)
                d["_ended_ts"] = _parse_iso_ts(d.get("ended_at"))
                cap_rel = str(d.get("capture_rel_path") or "").strip().replace("\\", "/")
                if cap_rel.startswith("debug/captures/"):
                    cap_rel = cap_rel[len("debug/captures/"):]
                if cap_rel:
                    by_cap_rel.setdefault(cap_rel, []).append(d)
                if not str(d.get("imported_from") or "").strip():
                    all_local_matches.append(d)

        if db_lock is not None:
            with db_lock:
                _load_db()
        else:
            _load_db()

    used_match_ids: set[int] = set()
    games_parsed = 0
    replays_written = 0
    replays_updated = 0
    replays_skipped = 0
    db_matches_linked = 0
    unlinked_replays = 0
    incomplete_skipped = 0
    pending_db_links: list[tuple[str, str, str]] = []  # (replay_rel, session_id, game_id)
    pending_econ_updates: list[tuple[TableEconomicsSnapshot, str, str]] = []

    try:
        for cap_rel, fallback_sid, frames_path, is_per_game in sources:
            parsed_games = _parse_games_from_frames_file(frames_path)
            per_game_name = frames_path.parent.name if is_per_game else ""
            for idx, g in enumerate(parsed_games, start=1):
                # Skip fragments that never played a single action and never settled.
                if not g["actions"] and not g["settlement"]:
                    incomplete_skipped += 1
                    continue
                if g["final_phase"] not in {"ended", "settled"} and len(g["actions"]) < 4:
                    incomplete_skipped += 1
                    continue
                games_parsed += 1

                ranks_csv = (
                    ",".join(str(r) for r in g["finish_ranks_by_seat"])
                    if sorted(g["finish_ranks_by_seat"]) == [1, 2, 3, 4]
                    else ""
                )

                # Join against SQLite matches:
                # 1) Exact capture_rel_path (filtering out historic duplicated capture_rel_path mismatches)
                # 2) Exact timestamp (+/- 45s) + level + finish_ranks across all unused local matches
                matched_row: dict[str, Any] | None = None
                if is_per_game and len(parsed_games) == 1:
                    candidates = [
                        c for c in by_cap_rel.get(cap_rel, ())
                        if int(c["id"]) not in used_match_ids
                    ]
                    for cand in candidates:
                        if int(cand.get("level") or 0) != int(g["level"] or 0):
                            continue
                        cand_ranks = str(cand.get("finish_ranks") or "").strip()
                        if cand_ranks and ranks_csv and cand_ranks != ranks_csv:
                            continue
                        if per_game_name and str(cand.get("game_id") or "") == per_game_name:
                            matched_row = cand
                            break
                    if matched_row is None and len(candidates) == 1:
                        cand = candidates[0]
                        cand_ranks = str(cand.get("finish_ranks") or "").strip()
                        if (
                            int(cand.get("level") or 0) == int(g["level"] or 0)
                            and (not cand_ranks or not ranks_csv or cand_ranks == ranks_csv)
                        ):
                            matched_row = cand

                if matched_row is None and g["ended_ts"] > 0 and all_local_matches:
                    best_row: dict[str, Any] | None = None
                    best_key: tuple[int, float] = (2, 45.0)
                    for cand in all_local_matches:
                        cid = int(cand["id"])
                        if cid in used_match_ids:
                            continue
                        ets = cand.get("_ended_ts")
                        if ets is None:
                            continue
                        dt = abs(float(ets) - float(g["ended_ts"]))
                        if dt > 45.0:
                            continue
                        if int(cand.get("level") or 0) != int(g["level"] or 0):
                            continue
                        cand_ranks = str(cand.get("finish_ranks") or "").strip()
                        if cand_ranks and ranks_csv and cand_ranks != ranks_csv:
                            continue
                        gid_rank = 0 if (per_game_name and str(cand.get("game_id") or "") == per_game_name) else 1
                        score_key = (gid_rank, dt)
                        if score_key < best_key:
                            best_key = score_key
                            best_row = cand
                    if best_row is not None:
                        matched_row = best_row

                if matched_row is not None:
                    used_match_ids.add(int(matched_row["id"]))

                if matched_row is not None:
                    sid = str(matched_row["session_id"])
                    gid = str(matched_row["game_id"])
                    my_seat = (
                        int(matched_row["my_seat"])
                        if int(matched_row.get("my_seat", -1) if matched_row.get("my_seat") is not None else -1) in range(4)
                        else int(g["my_seat"])
                    )
                    started_at = str(matched_row.get("started_at") or "").strip() or _ts_to_iso(g["started_ts"])
                    ended_at = str(matched_row.get("ended_at") or "").strip() or _ts_to_iso(g["ended_ts"]) or _utc_now()
                    row_dev_id = str(matched_row.get("device_id") or device_id).strip()[:64]
                    row_dev_name = str(matched_row.get("device_name") or device_name).strip()[:48]
                    model_info = {
                        "model_id": str(matched_row.get("model_id") or ""),
                        "model_version": str(matched_row.get("model_version") or ""),
                        "model_sha256": str(matched_row.get("model_sha256") or ""),
                    }
                    double_info: dict[str, Any] = {}
                    if str(matched_row.get("double_mode") or "") or str(matched_row.get("double_decision") or ""):
                        double_info = {
                            "mode": str(matched_row.get("double_mode") or ""),
                            "decision": str(matched_row.get("double_decision") or ""),
                            "reason": str(matched_row.get("double_reason") or ""),
                            "clicked_double": bool(int(matched_row.get("autoplay_double") or 0) > 0),
                        }
                        if matched_row.get("opening_strength") is not None:
                            double_info["opening_strength"] = round(float(matched_row["opening_strength"]), 4)
                    episode_id = str(matched_row.get("episode_id") or "")
                    decisions = []
                    if conn is not None:
                        if db_lock is not None:
                            with db_lock:
                                decisions = _load_decisions_for_match(conn, sid, gid)
                        else:
                            decisions = _load_decisions_for_match(conn, sid, gid)
                else:
                    unlinked_replays += 1
                    sid = fallback_sid
                    gid = frames_path.parent.name if is_per_game else f"game-{idx:04d}"
                    my_seat = int(g["my_seat"])
                    started_at = _ts_to_iso(g["started_ts"])
                    ended_at = _ts_to_iso(g["ended_ts"]) or _utc_now()
                    row_dev_id = device_id
                    row_dev_name = device_name
                    model_info = {"model_id": "", "model_version": "", "model_sha256": ""}
                    double_info = {}
                    episode_id = ""
                    decisions = []

                room = dict(g["room"])
                if matched_row is not None:
                    if room["ticket"] is None and matched_row.get("room_ticket") is not None:
                        room["ticket"] = int(matched_row["room_ticket"])
                    if room["base_score"] is None and matched_row.get("room_base_score") is not None:
                        room["base_score"] = int(matched_row["room_base_score"])
                    if room["cap"] is None and matched_row.get("room_cap") is not None:
                        room["cap"] = int(matched_row["room_cap"])
                    if not room["tag"] and str(matched_row.get("room_tag") or "").strip():
                        room["tag"] = str(matched_row["room_tag"]).strip()
                if not room["tag"]:
                    room["tag"] = classify_room_tag(room["ticket"], room["base_score"], room["cap"])

                raw_settle = g["settlement"]
                ranks = g["finish_ranks_by_seat"]
                outcome = evaluate_game_outcome(my_seat, ranks) if len(ranks) == 4 else None
                econ = compute_table_economics(
                    my_seat=my_seat,
                    seat_double_multipliers=(
                        raw_settle.get("table_double_mults")
                        or (matched_row.get("table_double_mults") if matched_row is not None else None)
                    ),
                    live_seat_snapshot=g.get("live_seat_snapshot"),
                    room_ticket=room["ticket"],
                    room_base_score=room["base_score"],
                    room_cap=room["cap"],
                    room_tag=room["tag"],
                    seat_bean_deltas=raw_settle.get("table_bean_deltas"),
                    seat_settlement_flags=raw_settle.get("table_settle_flags"),
                    grade_multiplier=raw_settle.get("grade_multiplier"),
                    table_multiplier=raw_settle.get("table_multiplier"),
                    double_factor=raw_settle.get("double_factor"),
                    server_duration_s=raw_settle.get("server_duration_s"),
                    double_timeline=g.get("double_timeline"),
                )
                room = {
                    "tag": econ.room_tag,
                    "ticket": econ.room_ticket,
                    "base_score": econ.room_base_score,
                    "cap": econ.room_cap,
                }
                settlement = _build_replay_settlement_dict(outcome=outcome, ranks=ranks, econ=econ)

                init_hand = list(g["my_initial_hand"])
                first_seat = int(g["first_seat"])
                doc: dict[str, Any] = {
                    "schema": PUBLIC_REPLAY_SCHEMA,
                    "schema_version": PUBLIC_REPLAY_SCHEMA_VERSION,
                    "source": "capture_backfill",
                    "device_id": row_dev_id,
                    "device_name": row_dev_name,
                    "session_id": sid,
                    "game_id": gid,
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "final_phase": g["final_phase"],
                    "level": int(g["level"]),
                    "my_seat": my_seat,
                    "first_seat": first_seat,
                    "first_seat_rel": relative_seat_label(my_seat, first_seat),
                    "room": room,
                    "model": model_info,
                    "my_initial_hand": init_hand,
                    "my_initial_hand_labels": card_labels_for_codes(init_hand),
                    "actions": g["actions"],
                    "total_actions": len(g["actions"]),
                    "total_tricks": int(g["trick"]),
                    "hosted_actions_by_seat": list(g["hosted_actions_by_seat"]),
                    "bombs_by_seat": list(g["bombs_by_seat"]),
                    "double": double_info,
                    "table_economics": econ.to_dict(),
                    "decisions": decisions,
                    "settlement": settlement,
                    "capture_rel_path": cap_rel,
                    "episode_id": episode_id,
                }
                validate_public_replay_document(doc)

                rel = replay_relative_path(sid, gid)
                dest = replays_root / Path(*PurePosixPath(rel).parts)
                should_write = False
                is_update = False
                if not dest.is_file():
                    should_write = True
                elif overwrite:
                    should_write = True
                    is_update = True
                else:
                    try:
                        existing_doc = json.loads(dest.read_text(encoding="utf-8"))
                        if replay_richness_score(doc) > replay_richness_score(existing_doc):
                            should_write = True
                            is_update = True
                    except (OSError, ValueError):
                        should_write = True
                        is_update = True

                if should_write:
                    if not dry_run:
                        _atomic_write_json(dest, doc)
                    if is_update:
                        replays_updated += 1
                    else:
                        replays_written += 1
                else:
                    replays_skipped += 1

                if matched_row is not None and not str(matched_row.get("replay_rel_path") or "").strip():
                    pending_db_links.append((rel, sid, gid))
                if matched_row is not None and (
                    econ.seat_double_multipliers is not None or econ.max_risk_beans is not None
                ):
                    if (
                        not str(matched_row.get("table_double_mults") or "").strip()
                        or matched_row.get("my_effective_mult") is None
                        or matched_row.get("max_risk_beans") is None
                    ):
                        pending_econ_updates.append((econ, sid, gid))

        if conn is not None and (pending_db_links or pending_econ_updates):
            cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(matches)").fetchall()}
            has_v6_econ = {
                "partner_double_mult",
                "opp_left_double_mult",
                "opp_right_double_mult",
                "my_effective_mult",
                "max_risk_beans",
            }.issubset(cols)
            if dry_run:
                if "replay_rel_path" in cols:
                    db_matches_linked = len(pending_db_links)
            else:
                def _apply_db_updates() -> int:
                    linked = 0
                    if "replay_rel_path" in cols:
                        for rel, sid, gid in pending_db_links:
                            cur = conn.execute(
                                """
                                UPDATE matches
                                SET replay_rel_path = ?
                                WHERE session_id = ? AND game_id = ? AND TRIM(replay_rel_path) = ''
                                """,
                                (rel, sid, gid),
                            )
                            if cur.rowcount > 0:
                                linked += 1
                    if has_v6_econ:
                        for econ_snap, sid, gid in pending_econ_updates:
                            conn.execute(
                                """
                                UPDATE matches
                                SET table_double_mults = CASE WHEN TRIM(table_double_mults) = '' AND ? != '' THEN ? ELSE table_double_mults END,
                                    my_double_mult = CASE WHEN my_double_mult <= 1 AND ? > 1 THEN ? ELSE my_double_mult END,
                                    partner_double_mult = CASE WHEN partner_double_mult <= 1 AND ? > 1 THEN ? ELSE partner_double_mult END,
                                    opp_left_double_mult = CASE WHEN opp_left_double_mult <= 1 AND ? > 1 THEN ? ELSE opp_left_double_mult END,
                                    opp_right_double_mult = CASE WHEN opp_right_double_mult <= 1 AND ? > 1 THEN ? ELSE opp_right_double_mult END,
                                    my_effective_mult = COALESCE(my_effective_mult, ?),
                                    max_risk_beans = COALESCE(max_risk_beans, ?)
                                WHERE session_id = ? AND game_id = ?
                                """,
                                (
                                    econ_snap.table_double_mults_csv,
                                    econ_snap.table_double_mults_csv,
                                    econ_snap.my_double_mult,
                                    econ_snap.my_double_mult,
                                    econ_snap.partner_double_mult,
                                    econ_snap.partner_double_mult,
                                    econ_snap.opp_left_double_mult,
                                    econ_snap.opp_left_double_mult,
                                    econ_snap.opp_right_double_mult,
                                    econ_snap.opp_right_double_mult,
                                    econ_snap.my_effective_mult,
                                    econ_snap.max_risk_beans,
                                    sid,
                                    gid,
                                ),
                            )
                    conn.commit()
                    return linked

                if db_lock is not None:
                    with db_lock:
                        db_matches_linked = _apply_db_updates()
                else:
                    db_matches_linked = _apply_db_updates()
    finally:
        if own_conn is not None:
            own_conn.close()

    return {
        "ok": True,
        "dry_run": dry_run,
        "sources_scanned": len(sources),
        "games_parsed": games_parsed,
        "replays_written": replays_written,
        "replays_updated": replays_updated,
        "replays_skipped": replays_skipped,
        "db_matches_linked": db_matches_linked,
        "unlinked_replays": unlinked_replays,
        "incomplete_skipped": incomplete_skipped,
    }


__all__ = [
    "MAX_REPLAY_FILE_BYTES",
    "PUBLIC_REPLAY_SCHEMA",
    "PUBLIC_REPLAY_SCHEMA_VERSION",
    "PublicReplayRecorder",
    "backfill_replays_from_captures",
    "card_labels_for_codes",
    "format_candidates_for_storage",
    "replay_relative_path",
    "replay_richness_score",
    "safe_card_codes",
    "safe_replay_segment",
    "validate_public_replay_document",
]
