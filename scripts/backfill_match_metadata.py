"""Idempotent historical backfill of room, settlement economics, hosting, and path metadata.

Reads existing local debug captures (``local_data/debug/captures/*/frames.jsonl``) and
training manifests (``local_data/training_data/manifests/*.json``) and populates Schema v3
columns in ``local_data/data/guance.db`` without ever retaining hidden opponent hands
(``3008.field13``) or player profile identifiers/nicknames (``3008.field22``).
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from guance.domain.win_stats import (  # noqa: E402
    classify_room_tag,
    format_beans_delta,
    relative_seat_label,
    room_display_label,
)
from guance.infrastructure.protocol import live, wire  # noqa: E402
from guance.infrastructure.storage.db import GuanceDatabase  # noqa: E402


def _parse_iso_ts(value: str | None) -> float | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _csv_ints(values: tuple[int, ...] | list[int] | None) -> str:
    if not values or len(values) != 4:
        return ""
    return ",".join(str(int(v)) for v in values)


def extract_settled_capture_games(captures_dir: Path) -> list[dict[str, Any]]:
    """Scan local debug captures for settled games using only privacy-safe numeric fields."""
    if not captures_dir.is_dir():
        return []
    settled: list[dict[str, Any]] = []
    for session_dir in sorted(p for p in captures_dir.iterdir() if p.is_dir()):
        frames_path = session_dir / "frames.jsonl"
        if not frames_path.is_file():
            continue
        status_games: list[dict[str, Any]] = []
        status_path = session_dir / "capture_status.json"
        if status_path.is_file():
            try:
                raw_status = json.loads(status_path.read_text(encoding="utf-8"))
                if isinstance(raw_status, dict) and isinstance(raw_status.get("games"), list):
                    status_games = [g for g in raw_status["games"] if isinstance(g, dict)]
            except (OSError, ValueError):
                status_games = []

        last_terms: tuple[int | None, int | None, int | None] = (None, None, None)
        cur: dict[str, Any] | None = None
        deal_ordinal = 0

        with frames_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("host") != live.GAME_HOST or rec.get("direction") != "server":
                    continue
                payload_b64 = rec.get("payload_b64")
                if not isinstance(payload_b64, str):
                    continue
                try:
                    payload = base64.b64decode(payload_b64)
                    bundle = live.extract_bundle(payload)
                except Exception:
                    continue
                if not bundle:
                    continue
                ts = float(rec.get("received_at", 0.0) or 0.0)
                seq = int(rec.get("sequence", -1) if rec.get("sequence") is not None else -1)
                for item in bundle[1]:
                    if item.get("type") != live.PB_RECORD_TYPE:
                        continue
                    raw_pb = item.get("payload")
                    if not isinstance(raw_pb, bytes):
                        continue
                    try:
                        outer = wire.fields(raw_pb)
                        cmd = wire.scalar(outer, 1)
                        variant = live.COMMAND_VARIANTS.get(cmd)
                        if variant is None or 3 not in outer:
                            continue
                        wrapper = wire.fields(wire.one_blob(outer, 3))
                        if variant not in wrapper:
                            continue
                        grp = wire.fields(wire.one_blob(wrapper, variant))
                    except ValueError:
                        continue

                    if cmd in (3000, 3010):
                        t, b, c = live._optional_room_terms(cmd, grp)
                        if b is not None:
                            last_terms = (t, b, c)
                    elif cmd == 3001:
                        deal_ordinal += 1
                        cur = {
                            "capture_dir": session_dir.name,
                            "deal_ordinal": deal_ordinal,
                            "deal_seq": seq,
                            "deal_ts": ts,
                            "settle_ts": None,
                            "level": wire.scalar(grp, 4, 0),
                            "room_ticket": last_terms[0],
                            "room_base_score": last_terms[1],
                            "room_cap": last_terms[2],
                            "first_seat": -1,
                            "hosted_by_seat": [0, 0, 0, 0],
                            "bombs_by_seat": [0, 0, 0, 0],
                            "total_actions": 0,
                            "total_tricks": 0,
                        }
                    elif cmd == 3004 and cur is not None:
                        fs = wire.scalar(grp, 1, 0)
                        if fs in range(4):
                            cur["first_seat"] = fs
                    elif cmd == 3005 and cur is not None:
                        actor = wire.scalar(grp, 2, 0)
                        combo = wire.scalar(grp, 4, 0)
                        cur["total_actions"] += 1
                        if actor in range(4):
                            if combo in {8, 9, 10, 11}:
                                cur["bombs_by_seat"][actor] += 1
                            try:
                                h_ok, h_val = wire.optional_scalar(grp, 13)
                                if h_ok and h_val == 1:
                                    cur["hosted_by_seat"][actor] += 1
                            except ValueError:
                                pass
                    elif cmd == 3006 and cur is not None:
                        actor = wire.scalar(grp, 2, 0)
                        cur["total_actions"] += 1
                        try:
                            r_ok, r_val = wire.optional_scalar(grp, 4)
                            if r_ok and r_val in (1, 2):
                                cur["total_tricks"] += 1
                        except ValueError:
                            pass
                        if actor in range(4):
                            try:
                                h_ok, h_val = wire.optional_scalar(grp, 8)
                                if h_ok and h_val == 1:
                                    cur["hosted_by_seat"][actor] += 1
                            except ValueError:
                                pass
                    elif cmd == 3008 and cur is not None:
                        try:
                            ranks = tuple(int(x) for x in wire.packed_field(grp, 3))
                        except ValueError:
                            ranks = ()
                        if len(ranks) != 4 or sorted(ranks) != [1, 2, 3, 4]:
                            continue
                        econ = live._optional_3008_economics(grp)
                        if cur["room_base_score"] is None and isinstance(econ["base_score"], int):
                            cur["room_base_score"] = econ["base_score"]
                        cur["room_tag"] = classify_room_tag(
                            cur["room_ticket"], cur["room_base_score"], cur["room_cap"]
                        )
                        cur["settle_ts"] = ts
                        cur["ranks"] = ranks
                        cur["econ"] = econ
                        # Resolve materialized per-game relative path if available.
                        rel_path = session_dir.name
                        matched_sg = None
                        for sg in status_games:
                            if int(sg.get("start_sequence", -2)) == cur["deal_seq"]:
                                matched_sg = sg
                                break
                        if matched_sg is None and 1 <= cur["deal_ordinal"] <= len(status_games):
                            matched_sg = status_games[cur["deal_ordinal"] - 1]
                        if matched_sg is not None:
                            sg_gid = str(matched_sg.get("game_id", "") or "").strip()
                            if sg_gid:
                                safe_gid = "".join(
                                    ch if ch.isalnum() or ch in {"-", "_"} else "_"
                                    for ch in sg_gid
                                )[:120]
                                candidate_dir = session_dir / "games" / safe_gid
                                if candidate_dir.is_dir():
                                    rel_path = f"{session_dir.name}/games/{safe_gid}"
                        cur["capture_rel_path"] = rel_path
                        settled.append(cur)
                        cur = None
    return settled


def load_manifest_episode_map(manifests_dir: Path) -> dict[tuple[str, str], str]:
    """Map (session_id, game_id) -> episode_id from training_data/manifests/*.json."""
    mapping: dict[tuple[str, str], str] = {}
    if not manifests_dir.is_dir():
        return mapping
    for path in sorted(manifests_dir.glob("*.json"), key=lambda p: p.stat().st_mtime):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        episodes = data.get("episodes", [])
        if not isinstance(episodes, list):
            continue
        for ep in episodes:
            if not isinstance(ep, dict):
                continue
            sid = str(ep.get("session_id", "") or "").strip()
            gid = str(ep.get("game_id", "") or "").strip()
            eid = str(ep.get("episode_id", "") or "").strip()
            if sid and gid and eid:
                mapping[(sid, gid)] = eid
    return mapping


def backfill_database(
    db_path: Path,
    captures_dir: Path,
    *,
    manifests_dir: Path | None = None,
    dry_run: bool = False,
    create_backup: bool = True,
    max_time_diff_s: float = 20.0,
) -> dict[str, Any]:
    """Upgrade DB to Schema v3 and idempotently backfill historical match metadata."""
    db_path = Path(db_path)
    captures_dir = Path(captures_dir)
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    backup_path: Path | None = None
    if not dry_run and create_backup:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup_path = db_path.with_name(f"{db_path.name}.bak-{stamp}")
        suffix = 1
        while backup_path.exists():
            suffix += 1
            backup_path = db_path.with_name(f"{db_path.name}.bak-{stamp}-{suffix:02d}")
        shutil.copy2(db_path, backup_path)

    cap_games = extract_settled_capture_games(captures_dir)
    ep_map = load_manifest_episode_map(manifests_dir) if manifests_dir is not None else {}

    if dry_run:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        db_wrapper = None
    else:
        db_wrapper = GuanceDatabase(db_path)
        conn = db_wrapper.conn

    try:
        existing_cols = {
            str(r[1]) for r in conn.execute("PRAGMA table_info(matches)").fetchall()
        }
        matches = [dict(r) for r in conn.execute("SELECT * FROM matches ORDER BY id ASC").fetchall()]

        # Telemetry autoplay_action counts per (session_id, game_id) to fix final-play off-by-1 race.
        tt_play_counts: dict[tuple[str, str], tuple[int, int]] = {}
        for row in conn.execute(
            """
            SELECT session_id, game_id,
                   SUM(CASE WHEN autoplay_action = 'play' THEN 1 ELSE 0 END) AS p_cnt,
                   SUM(CASE WHEN autoplay_action = 'pass' THEN 1 ELSE 0 END) AS pass_cnt
            FROM turn_telemetry
            WHERE autoplay_action IN ('play', 'pass')
            GROUP BY session_id, game_id
            """
        ).fetchall():
            tt_play_counts[(str(row["session_id"]), str(row["game_id"]))] = (
                int(row["p_cnt"] or 0),
                int(row["pass_cnt"] or 0),
            )

        used_caps: set[int] = set()
        matched_captures = 0
        unmatched_matches = 0
        rows_to_update = 0
        episode_backfilled = 0
        autoplay_plays_reconciled = 0
        room_counts: Counter[str] = Counter()
        model_room_summary: dict[tuple[str, str], dict[str, int]] = defaultdict(
            lambda: {"games": 0, "wins": 0, "grade": 0, "beans_net": 0}
        )

        for m in matches:
            end_ts = _parse_iso_ts(m.get("ended_at"))
            best_idx: int | None = None
            best_diff = max_time_diff_s + 1.0
            if end_ts is not None:
                for idx, g in enumerate(cap_games):
                    if idx in used_caps:
                        continue
                    settle_ts = g.get("settle_ts")
                    if settle_ts is None:
                        continue
                    if int(g.get("level", 0) or 0) != int(m.get("level", 0) or 0):
                        continue
                    diff = abs(float(settle_ts) - end_ts)
                    if diff <= max_time_diff_s and diff < best_diff:
                        best_diff = diff
                        best_idx = idx

            updates: dict[str, Any] = {}
            my_seat = int(m.get("my_seat", -1) if m.get("my_seat") is not None else -1)

            if best_idx is not None:
                used_caps.add(best_idx)
                matched_captures += 1
                g = cap_games[best_idx]
                econ = g["econ"]
                ranks = g["ranks"]
                seat_mults = econ.get("seat_double_multipliers")
                seat_beans = econ.get("seat_bean_deltas")
                seat_flags = econ.get("seat_settlement_flags")
                r_ticket = g.get("room_ticket")
                r_base = g.get("room_base_score")
                r_cap = g.get("room_cap")
                r_tag = str(g.get("room_tag", "") or "")

                my_bean = seat_beans[my_seat] if (seat_beans and my_seat in range(4)) else None
                net_bean = (my_bean - r_ticket) if (my_bean is not None and r_ticket is not None) else None
                my_dbl_mult = max(1, int(seat_mults[my_seat])) if (seat_mults and my_seat in range(4)) else 1
                f_seat = int(g.get("first_seat", -1))
                f_rel = relative_seat_label(my_seat, f_seat)
                partner_seat = (my_seat + 2) % 4 if my_seat in range(4) else -1
                opp_seats = ((my_seat + 1) % 4, (my_seat + 3) % 4) if my_seat in range(4) else ()
                h_vals = g["hosted_by_seat"]
                b_vals = g["bombs_by_seat"]

                candidates: dict[str, Any] = {
                    "room_tag": r_tag,
                    "room_ticket": r_ticket,
                    "room_base_score": r_base,
                    "room_cap": r_cap,
                    "first_seat": f_seat,
                    "first_seat_rel": f_rel,
                    "finish_ranks": _csv_ints(ranks),
                    "my_bean_delta": my_bean,
                    "net_bean_delta": net_bean,
                    "my_double_mult": my_dbl_mult,
                    "table_double_mults": _csv_ints(seat_mults),
                    "table_bean_deltas": _csv_ints(seat_beans),
                    "table_settle_flags": _csv_ints(seat_flags),
                    "grade_multiplier": econ.get("grade_multiplier"),
                    "table_multiplier": econ.get("table_multiplier"),
                    "double_factor": econ.get("double_factor"),
                    "server_duration_s": econ.get("server_duration_s"),
                    "my_hosted_actions": h_vals[my_seat] if my_seat in range(4) else 0,
                    "partner_hosted_actions": h_vals[partner_seat] if partner_seat in range(4) else 0,
                    "opp_hosted_actions": (h_vals[opp_seats[0]] + h_vals[opp_seats[1]]) if opp_seats else 0,
                    "my_team_bombs": (b_vals[my_seat] + b_vals[partner_seat]) if my_seat in range(4) else 0,
                    "opp_team_bombs": (b_vals[opp_seats[0]] + b_vals[opp_seats[1]]) if opp_seats else 0,
                    "total_actions": int(g.get("total_actions", 0) or 0),
                    "total_tricks": int(g.get("total_tricks", 0) or 0),
                    "capture_rel_path": str(g.get("capture_rel_path", "") or ""),
                }
                if my_seat in range(4) and int(m.get("my_rank", -1)) == -1:
                    candidates["my_rank"] = int(ranks[my_seat])
                if partner_seat in range(4) and int(m.get("partner_rank", -1)) == -1:
                    candidates["partner_rank"] = int(ranks[partner_seat])

                for col, new_val in candidates.items():
                    if new_val is None or new_val == "" or (col == "first_seat" and new_val == -1):
                        continue
                    cur_val = m.get(col) if col in existing_cols else None
                    if cur_val != new_val:
                        updates[col] = new_val
            else:
                unmatched_matches += 1

            # Episode ID backfill from training manifests.
            key = (str(m.get("session_id", "")), str(m.get("game_id", "")))
            ep_id = ep_map.get(key, "")
            if ep_id and str(m.get("episode_id", "") or "") != ep_id:
                updates["episode_id"] = ep_id
                episode_backfilled += 1

            # Reconcile off-by-1 final-play autoplay_plays/passes from turn_telemetry.
            if int(m.get("autoplay_used", 0) or 0) == 1 and key in tt_play_counts:
                tt_p, tt_pass = tt_play_counts[key]
                cur_p = int(m.get("autoplay_plays", 0) or 0)
                cur_pass = int(m.get("autoplay_passes", 0) or 0)
                if tt_p > cur_p:
                    updates["autoplay_plays"] = tt_p
                    autoplay_plays_reconciled += 1
                if tt_pass > cur_pass:
                    updates["autoplay_passes"] = tt_pass

            eff_room = str(updates.get("room_tag", m.get("room_tag", "")) or "")
            eff_net = updates.get("net_bean_delta", m.get("net_bean_delta"))
            room_counts[eff_room or "unknown"] += 1
            mr = model_room_summary[(str(m.get("model_id", "unknown")), eff_room or "unknown")]
            mr["games"] += 1
            mr["wins"] += int(m.get("won", 0) or 0)
            mr["grade"] += int(m.get("grade_delta", 0) or 0)
            if eff_net is not None:
                mr["beans_net"] += int(eff_net)

            if updates:
                rows_to_update += 1
                if not dry_run:
                    set_clause = ", ".join(f"{col} = ?" for col in updates)
                    conn.execute(
                        f"UPDATE matches SET {set_clause} WHERE id = ?",
                        (*updates.values(), int(m["id"])),
                    )

        if not dry_run:
            conn.commit()
            integrity = str(conn.execute("PRAGMA integrity_check").fetchone()[0])
            schema_v = int(conn.execute("PRAGMA user_version").fetchone()[0])
        else:
            integrity = str(conn.execute("PRAGMA integrity_check").fetchone()[0])
            schema_v = int(conn.execute("PRAGMA user_version").fetchone()[0])

        return {
            "db_path": str(db_path),
            "backup_path": str(backup_path) if backup_path is not None else "",
            "dry_run": bool(dry_run),
            "schema_version": schema_v,
            "integrity_check": integrity,
            "total_matches": len(matches),
            "capture_settled_games": len(cap_games),
            "matched_captures": matched_captures,
            "unmatched_matches": unmatched_matches,
            "updated_rows": rows_to_update,
            "episode_ids_backfilled": episode_backfilled,
            "autoplay_plays_reconciled": autoplay_plays_reconciled,
            "room_counts": dict(room_counts),
            "model_room_summary": {
                f"{mid}|{room}": vals
                for (mid, room), vals in sorted(
                    model_room_summary.items(), key=lambda kv: (-kv[1]["games"], kv[0])
                )
            },
        }
    finally:
        if db_wrapper is not None:
            db_wrapper.close()
        else:
            conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backfill Schema v3 room, beans, multiplier, hosting, and path metadata into guance.db"
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=ROOT / "local_data" / "data" / "guance.db",
        help="Path to guance.db",
    )
    parser.add_argument(
        "--captures-dir",
        type=Path,
        default=ROOT / "local_data" / "debug" / "captures",
        help="Path to debug captures root directory",
    )
    parser.add_argument(
        "--manifests-dir",
        type=Path,
        default=ROOT / "local_data" / "training_data" / "manifests",
        help="Path to training_data manifests directory",
    )
    parser.add_argument("--dry-run", action="store_true", help="Inspect without writing")
    parser.add_argument("--no-backup", action="store_true", help="Skip creating .bak backup")
    args = parser.parse_args(argv)

    report = backfill_database(
        args.db,
        args.captures_dir,
        manifests_dir=args.manifests_dir,
        dry_run=bool(args.dry_run),
        create_backup=not bool(args.no_backup),
    )
    print(f"DB: {report['db_path']} (schema=v{report['schema_version']}, integrity={report['integrity_check']}, dry_run={report['dry_run']})")
    if report["backup_path"]:
        print(f"Backup: {report['backup_path']}")
    print(
        f"Matches: total={report['total_matches']}, matched_captures={report['matched_captures']}, "
        f"unmatched={report['unmatched_matches']}, updated_rows={report['updated_rows']}, "
        f"episode_ids={report['episode_ids_backfilled']}, autoplay_plays_reconciled={report['autoplay_plays_reconciled']}"
    )
    print("By room:")
    for r_tag, cnt in sorted(report["room_counts"].items()):
        lbl = room_display_label("" if r_tag == "unknown" else r_tag)
        print(f"  {r_tag:16s} ({lbl}): {cnt}")
    print("By model x room:")
    for key, st in report["model_room_summary"].items():
        mid, r_tag = key.split("|", 1)
        wr = st["wins"] * 100.0 / st["games"] if st["games"] else 0.0
        lbl = room_display_label("" if r_tag == "unknown" else r_tag)
        print(
            f"  {mid:32s} | {lbl:8s} | n={st['games']:3d} | wr={wr:5.1f}% | "
            f"grade={st['grade']:+4d} | net_beans={format_beans_delta(st['beans_net'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
