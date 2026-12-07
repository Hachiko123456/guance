"""SQLite-backed win-rate, per-level breakdown, telemetry, and CSV export repository."""
from __future__ import annotations

import csv
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from guance.domain.win_stats import (
    MatchRecord,
    classify_room_tag,
    evaluate_game_outcome,
    format_beans_compact,
    format_beans_delta,
    format_quick_summary,
    normalize_room_filter,
    relative_seat_label,
    room_display_label,
    room_short_label,
    room_sort_key,
    summarize_counts,
    summarize_records,
    tier_labels,
)
from .db import GuanceDatabase

_MAX_TELEMETRY_LATENCY_WINDOW = 2000
_SUMMARY_AGG_COLUMNS = """
    COUNT(*) AS games,
    COALESCE(SUM(CASE WHEN won != 0 THEN 1 ELSE 0 END), 0) AS wins,
    COALESCE(SUM(grade_delta), 0) AS grade_sum,
    COALESCE(SUM(CASE WHEN tier = 'double_win' THEN 1 ELSE 0 END), 0) AS double_wins,
    COALESCE(SUM(CASE WHEN tier = 'single_win' THEN 1 ELSE 0 END), 0) AS single_wins,
    COALESCE(SUM(CASE WHEN tier = 'narrow_win' THEN 1 ELSE 0 END), 0) AS narrow_wins,
    COALESCE(SUM(CASE WHEN tier = 'narrow_loss' THEN 1 ELSE 0 END), 0) AS narrow_losses,
    COALESCE(SUM(CASE WHEN tier = 'single_loss' THEN 1 ELSE 0 END), 0) AS single_losses,
    COALESCE(SUM(CASE WHEN tier = 'double_loss' THEN 1 ELSE 0 END), 0) AS double_losses,
    COALESCE(SUM(CASE WHEN autoplay_used != 0 THEN 1 ELSE 0 END), 0) AS autoplay_games
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


_COMBO_KIND_LABELS: dict[str, str] = {
    "single": "单张",
    "pair": "对子",
    "triple": "三张",
    "trips": "三张",
    "full": "三带二",
    "full_house": "三带二",
    "fullhouse": "三带二",
    "three_with_two": "三带二",
    "straight": "顺子",
    "serial_pair": "三连对",
    "consecutive_pairs": "三连对",
    "tube": "三连对",
    "serial_triple": "钢板",
    "steel_plate": "钢板",
    "plate": "钢板",
    "bomb": "炸弹",
    "sflush": "同花顺",
    "straight_flush": "同花顺",
    "rocket": "天王炸",
    "joker_bomb": "天王炸",
    "pass": "过牌",
}


def _parse_iso_dt(value: str | None) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def _format_duration_seconds(seconds: int | None) -> str:
    if seconds is None or seconds < 0:
        return "—"
    if seconds < 60:
        return f"{seconds}s"
    mins, secs = divmod(seconds, 60)
    if mins < 60:
        return f"{mins}m{secs:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h{mins:02d}m"


def _format_local_short_time(iso_text: str) -> str:
    dt = _parse_iso_dt(iso_text)
    if dt is None:
        return ""
    try:
        local_dt = dt.astimezone() if dt.tzinfo is not None else dt
        return local_dt.strftime("%m-%d %H:%M")
    except (OSError, ValueError):
        return iso_text[:16].replace("T", " ")


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    idx = int(round((len(sorted_values) - 1) * fraction))
    idx = max(0, min(len(sorted_values) - 1, idx))
    return sorted_values[idx]


def _int_tuple_csv(values: Any, *, expected_len: int = 4) -> str:
    if not isinstance(values, (list, tuple)) or len(values) != expected_len:
        return ""
    parts: list[str] = []
    for item in values:
        if type(item) is bool:
            return ""
        try:
            parts.append(str(int(item)))
        except (TypeError, ValueError):
            return ""
    return ",".join(parts)


def _max_mult_from_csv(text: str) -> int:
    raw = str(text or "").strip()
    if not raw:
        return 1
    best = 1
    for tok in raw.split(","):
        tok = tok.strip()
        if tok.isdigit():
            best = max(best, int(tok))
    return best


def _room_where_clause(room_filter: str, *, alias: str = "") -> tuple[str, tuple[Any, ...]]:
    norm = normalize_room_filter(room_filter)
    col = f"{alias}.room_tag" if alias else "room_tag"
    if not norm:
        return ("", ())
    if norm == "unknown":
        return (f" AND TRIM({col}) = ''", ())
    return (f" AND {col} = ?", (norm,))


class SqliteWinStatsStore:
    """Thread-safe SQLite store for match win-rate history and turn telemetry.

    Drop-in compatible with the legacy JSON WinStatsStore interface, with:
    - database-enforced UNIQUE(session_id, game_id) deduplication;
    - automatic idempotent migration from legacy ``win_stats.json``;
    - soft-archiving on ``clear_all()`` so historical data is never permanently lost;
    - per-level breakdown, turn latency/defer/pause telemetry, and privacy-safe CSV export.
    """

    def __init__(
        self,
        db_path: Path | str,
        *,
        legacy_json_path: Path | str | None = None,
    ) -> None:
        self._db = GuanceDatabase(db_path)
        self._session_ids_in_run: list[MatchRecord] = []
        if legacy_json_path is not None:
            self._migrate_legacy_json(Path(legacy_json_path))

    @property
    def path(self) -> Path:
        return self._db.path

    def close(self) -> None:
        self._db.close()

    def register_session(
        self,
        session_id: str,
        *,
        app_version: str = "",
        screen_info: str = "",
        note: str = "",
    ) -> None:
        sid = str(session_id or "").strip()
        if not sid or self._db.closed:
            return
        with self._db.lock:
            if self._db.closed:
                return
            self._db.conn.execute(
                """
                INSERT OR IGNORE INTO sessions
                    (session_id, started_at, app_version, screen_info, note)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sid, _utc_now(), str(app_version or ""), str(screen_info or ""), str(note or "")),
            )
            self._db.conn.commit()

    def finish_session(self, session_id: str) -> None:
        sid = str(session_id or "").strip()
        if not sid or self._db.closed:
            return
        with self._db.lock:
            if self._db.closed:
                return
            self._db.conn.execute(
                "UPDATE sessions SET ended_at = ? WHERE session_id = ? AND ended_at IS NULL",
                (_utc_now(), sid),
            )
            self._db.conn.commit()

    def _migrate_legacy_json(self, legacy_path: Path) -> int:
        if not legacy_path.is_file() or self._db.closed:
            return 0
        try:
            raw = json.loads(legacy_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        items = raw.get("records", []) if isinstance(raw, dict) else []
        if not isinstance(items, list):
            return 0
        migrated = 0
        with self._db.lock:
            if self._db.closed:
                return 0
            for entry in items:
                rec = MatchRecord.from_dict(entry)
                if rec is None:
                    continue
                cur = self._db.conn.execute(
                    """
                    INSERT OR IGNORE INTO matches (
                        session_id, game_id, ended_at, model_id, model_version,
                        level, won, grade_delta, tier, my_rank, partner_rank,
                        play_mode, autoplay_used
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.session_id,
                        rec.game_id,
                        rec.recorded_at or _utc_now(),
                        rec.model_id,
                        rec.model_version,
                        int(rec.level),
                        1 if rec.won else 0,
                        int(rec.grade_delta),
                        rec.tier,
                        int(rec.my_rank),
                        int(rec.partner_rank),
                        "autoplay" if rec.autoplay_used else "assisted",
                        1 if rec.autoplay_used else 0,
                    ),
                )
                if cur.rowcount > 0:
                    migrated += 1
            self._db.conn.commit()
        try:
            backup = legacy_path.with_name(legacy_path.name + ".migrated")
            if not backup.exists():
                legacy_path.replace(backup)
        except OSError:
            pass
        return migrated

    def record(
        self,
        item: MatchRecord,
        *,
        started_at: str = "",
        my_seat: int = -1,
        model_sha256: str = "",
        room_tag: str = "",
        room_ticket: int | None = None,
        room_base_score: int | None = None,
        room_cap: int | None = None,
        first_seat: int = -1,
        first_seat_rel: str = "",
        finish_ranks: str = "",
        my_bean_delta: int | None = None,
        net_bean_delta: int | None = None,
        my_double_mult: int = 1,
        table_double_mults: str = "",
        table_bean_deltas: str = "",
        table_settle_flags: str = "",
        grade_multiplier: int | None = None,
        table_multiplier: float | None = None,
        double_factor: float | None = None,
        server_duration_s: int | None = None,
        autoplay_plays: int = 0,
        autoplay_passes: int = 0,
        autoplay_no_double: int = 0,
        autoplay_double: int = 0,
        double_mode: str = "",
        double_decision: str = "",
        double_reason: str = "",
        opening_strength: float | None = None,
        autoplay_pauses: int = 0,
        deferred_turns: int = 0,
        my_hosted_actions: int = 0,
        partner_hosted_actions: int = 0,
        opp_hosted_actions: int = 0,
        my_team_bombs: int = 0,
        opp_team_bombs: int = 0,
        total_actions: int = 0,
        total_tricks: int = 0,
        episode_id: str = "",
        capture_rel_path: str = "",
        strategy_snapshot: str = "",
    ) -> bool:
        """Persist one completed match if (session_id, game_id) has not been recorded.

        If the match was already persisted on ``ended`` with unresolved ``-1`` ranks,
        pre-settlement economics, or an in-flight final-play autoplay counter, a later
        ``settled`` call backfills those fields in-place while still returning
        ``False`` so win-rate totals are never double-counted.
        """
        if self._db.closed:
            return False
        play_mode = "autoplay" if item.autoplay_used else "assisted"
        started_value = str(started_at or "").strip() or None
        r_ticket = None if room_ticket is None else max(0, int(room_ticket))
        r_base = None if room_base_score is None else max(0, int(room_base_score))
        r_cap = None if room_cap is None else max(0, int(room_cap))
        r_tag = str(room_tag or "").strip()[:40] or classify_room_tag(r_ticket, r_base, r_cap)
        f_seat = int(first_seat) if first_seat in range(4) else -1
        f_rel = str(first_seat_rel or "").strip()[:16] or relative_seat_label(int(my_seat), f_seat)
        f_ranks = str(finish_ranks or "").strip()[:32]
        m_bean = None if my_bean_delta is None else int(my_bean_delta)
        n_bean = (
            None
            if net_bean_delta is None
            else int(net_bean_delta)
        )
        if n_bean is None and m_bean is not None and r_ticket is not None:
            n_bean = m_bean - r_ticket
        m_dbl_mult = max(1, int(my_double_mult or 1))
        t_dbl_mults = str(table_double_mults or "").strip()[:32]
        t_beans = str(table_bean_deltas or "").strip()[:96]
        t_flags = str(table_settle_flags or "").strip()[:32]
        g_mult = None if grade_multiplier is None else int(grade_multiplier)
        t_mult = None if table_multiplier is None else round(float(table_multiplier), 4)
        d_fact = None if double_factor is None else round(float(double_factor), 4)
        s_dur = None if server_duration_s is None else max(0, int(server_duration_s))

        ap_plays = max(0, int(autoplay_plays))
        ap_passes = max(0, int(autoplay_passes))
        ap_no_dbl = max(0, int(autoplay_no_double))
        dbl_count = max(0, int(autoplay_double))
        ap_pauses = max(0, int(autoplay_pauses))
        def_turns = max(0, int(deferred_turns))
        dbl_mode = str(double_mode or "").strip()[:40]
        dbl_decision = str(double_decision or "").strip()[:40]
        dbl_reason = str(double_reason or "").strip()[:80]
        dbl_strength = None if opening_strength is None else round(float(opening_strength), 4)
        h_my = max(0, int(my_hosted_actions))
        h_partner = max(0, int(partner_hosted_actions))
        h_opp = max(0, int(opp_hosted_actions))
        b_my = max(0, int(my_team_bombs))
        b_opp = max(0, int(opp_team_bombs))
        t_acts = max(0, int(total_actions))
        t_tricks = max(0, int(total_tricks))
        ep_id = str(episode_id or "").strip()[:128]
        cap_rel = str(capture_rel_path or "").strip()[:240]
        strat = str(strategy_snapshot or "").strip()[:512]
        with self._db.lock:
            if self._db.closed:
                return False
            cur = self._db.conn.execute(
                """
                INSERT OR IGNORE INTO matches (
                    session_id, game_id, started_at, ended_at, model_id, model_version,
                    model_sha256, level, room_tag, room_ticket, room_base_score, room_cap,
                    won, grade_delta, tier, my_seat, my_rank, partner_rank,
                    first_seat, first_seat_rel, finish_ranks,
                    my_bean_delta, net_bean_delta, my_double_mult,
                    table_double_mults, table_bean_deltas, table_settle_flags,
                    grade_multiplier, table_multiplier, double_factor, server_duration_s,
                    play_mode, autoplay_used, autoplay_plays, autoplay_passes,
                    autoplay_no_double, autoplay_double, double_mode, double_decision,
                    double_reason, opening_strength, autoplay_pauses, deferred_turns,
                    my_hosted_actions, partner_hosted_actions, opp_hosted_actions,
                    my_team_bombs, opp_team_bombs, total_actions, total_tricks,
                    episode_id, capture_rel_path, strategy_snapshot
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                (
                    item.session_id,
                    item.game_id,
                    started_value,
                    item.recorded_at or _utc_now(),
                    item.model_id,
                    item.model_version,
                    str(model_sha256 or ""),
                    int(item.level),
                    r_tag,
                    r_ticket,
                    r_base,
                    r_cap,
                    1 if item.won else 0,
                    int(item.grade_delta),
                    item.tier,
                    int(my_seat),
                    int(item.my_rank),
                    int(item.partner_rank),
                    f_seat,
                    f_rel,
                    f_ranks,
                    m_bean,
                    n_bean,
                    m_dbl_mult,
                    t_dbl_mults,
                    t_beans,
                    t_flags,
                    g_mult,
                    t_mult,
                    d_fact,
                    s_dur,
                    play_mode,
                    1 if item.autoplay_used else 0,
                    ap_plays,
                    ap_passes,
                    ap_no_dbl,
                    dbl_count,
                    dbl_mode,
                    dbl_decision,
                    dbl_reason,
                    dbl_strength,
                    ap_pauses,
                    def_turns,
                    h_my,
                    h_partner,
                    h_opp,
                    b_my,
                    b_opp,
                    t_acts,
                    t_tricks,
                    ep_id,
                    cap_rel,
                    strat,
                ),
            )
            if cur.rowcount <= 0:
                my_r = int(item.my_rank)
                partner_r = int(item.partner_rank)
                upd = self._db.conn.execute(
                    """
                    UPDATE matches
                    SET my_rank = CASE WHEN my_rank = -1 AND ? IN (1, 2, 3, 4) THEN ? ELSE my_rank END,
                        partner_rank = CASE WHEN partner_rank = -1 AND ? IN (1, 2, 3, 4) THEN ? ELSE partner_rank END,
                        started_at = CASE WHEN started_at IS NULL AND ? IS NOT NULL THEN ? ELSE started_at END,
                        room_tag = CASE WHEN room_tag = '' AND ? != '' THEN ? ELSE room_tag END,
                        room_ticket = COALESCE(room_ticket, ?),
                        room_base_score = COALESCE(room_base_score, ?),
                        room_cap = COALESCE(room_cap, ?),
                        first_seat = CASE WHEN first_seat = -1 AND ? IN (0, 1, 2, 3) THEN ? ELSE first_seat END,
                        first_seat_rel = CASE WHEN first_seat_rel = '' AND ? != '' THEN ? ELSE first_seat_rel END,
                        finish_ranks = CASE WHEN finish_ranks = '' AND ? != '' THEN ? ELSE finish_ranks END,
                        my_bean_delta = COALESCE(my_bean_delta, ?),
                        net_bean_delta = COALESCE(net_bean_delta, ?),
                        my_double_mult = CASE WHEN my_double_mult <= 1 AND ? > 1 THEN ? ELSE my_double_mult END,
                        table_double_mults = CASE WHEN table_double_mults = '' AND ? != '' THEN ? ELSE table_double_mults END,
                        table_bean_deltas = CASE WHEN table_bean_deltas = '' AND ? != '' THEN ? ELSE table_bean_deltas END,
                        table_settle_flags = CASE WHEN table_settle_flags = '' AND ? != '' THEN ? ELSE table_settle_flags END,
                        grade_multiplier = COALESCE(grade_multiplier, ?),
                        table_multiplier = COALESCE(table_multiplier, ?),
                        double_factor = COALESCE(double_factor, ?),
                        server_duration_s = COALESCE(server_duration_s, ?),
                        autoplay_plays = MAX(autoplay_plays, ?),
                        autoplay_passes = MAX(autoplay_passes, ?),
                        autoplay_no_double = MAX(autoplay_no_double, ?),
                        autoplay_double = MAX(autoplay_double, ?),
                        autoplay_pauses = MAX(autoplay_pauses, ?),
                        deferred_turns = MAX(deferred_turns, ?),
                        double_mode = CASE WHEN double_mode = '' AND ? != '' THEN ? ELSE double_mode END,
                        double_decision = CASE WHEN double_decision = '' AND ? != '' THEN ? ELSE double_decision END,
                        double_reason = CASE WHEN double_reason = '' AND ? != '' THEN ? ELSE double_reason END,
                        opening_strength = COALESCE(opening_strength, ?),
                        my_hosted_actions = MAX(my_hosted_actions, ?),
                        partner_hosted_actions = MAX(partner_hosted_actions, ?),
                        opp_hosted_actions = MAX(opp_hosted_actions, ?),
                        my_team_bombs = MAX(my_team_bombs, ?),
                        opp_team_bombs = MAX(opp_team_bombs, ?),
                        total_actions = MAX(total_actions, ?),
                        total_tricks = MAX(total_tricks, ?),
                        episode_id = CASE WHEN episode_id = '' AND ? != '' THEN ? ELSE episode_id END,
                        capture_rel_path = CASE WHEN capture_rel_path = '' AND ? != '' THEN ? ELSE capture_rel_path END,
                        strategy_snapshot = CASE WHEN strategy_snapshot = '' AND ? != '' THEN ? ELSE strategy_snapshot END
                    WHERE session_id = ? AND game_id = ?
                    """,
                    (
                        my_r, my_r,
                        partner_r, partner_r,
                        started_value, started_value,
                        r_tag, r_tag,
                        r_ticket,
                        r_base,
                        r_cap,
                        f_seat, f_seat,
                        f_rel, f_rel,
                        f_ranks, f_ranks,
                        m_bean,
                        n_bean,
                        m_dbl_mult, m_dbl_mult,
                        t_dbl_mults, t_dbl_mults,
                        t_beans, t_beans,
                        t_flags, t_flags,
                        g_mult,
                        t_mult,
                        d_fact,
                        s_dur,
                        ap_plays,
                        ap_passes,
                        ap_no_dbl,
                        dbl_count,
                        ap_pauses,
                        def_turns,
                        dbl_mode, dbl_mode,
                        dbl_decision, dbl_decision,
                        dbl_reason, dbl_reason,
                        dbl_strength,
                        h_my,
                        h_partner,
                        h_opp,
                        b_my,
                        b_opp,
                        t_acts,
                        t_tricks,
                        ep_id, ep_id,
                        cap_rel, cap_rel,
                        strat, strat,
                        item.session_id, item.game_id,
                    ),
                )
                if upd.rowcount > 0:
                    self._db.conn.commit()
                    for idx, existing in enumerate(self._session_ids_in_run):
                        if existing.game_key == item.game_key:
                            new_my = my_r if (existing.my_rank == -1 and my_r in (1, 2, 3, 4)) else existing.my_rank
                            new_partner = (
                                partner_r
                                if (existing.partner_rank == -1 and partner_r in (1, 2, 3, 4))
                                else existing.partner_rank
                            )
                            if new_my != existing.my_rank or new_partner != existing.partner_rank:
                                self._session_ids_in_run[idx] = replace(
                                    existing, my_rank=new_my, partner_rank=new_partner
                                )
                            break
                return False
            self._db.conn.commit()
            self._session_ids_in_run.append(item)
            return True

    def record_from_table(
        self,
        table: dict[str, Any],
        *,
        started_at: str = "",
        model_id: str = "",
        model_version: str = "",
        model_sha256: str = "",
        room_tag: str = "",
        room_ticket: int | None = None,
        room_base_score: int | None = None,
        room_cap: int | None = None,
        autoplay_used: bool = False,
        autoplay_plays: int = 0,
        autoplay_passes: int = 0,
        autoplay_no_double: int = 0,
        autoplay_double: int = 0,
        double_mode: str = "",
        double_decision: str = "",
        double_reason: str = "",
        opening_strength: float | None = None,
        autoplay_pauses: int = 0,
        deferred_turns: int = 0,
        episode_id: str = "",
        capture_rel_path: str = "",
        strategy_snapshot: str = "",
    ) -> MatchRecord | None:
        """Evaluate a terminal table snapshot and insert it at most once."""
        phase = str(table.get("phase", "") or "")
        if phase not in {"ended", "settled"}:
            return None
        session_id = str(table.get("session_id", "") or "").strip()
        game_id = str(table.get("game_id", "") or "").strip()
        if not session_id or not game_id:
            return None
        try:
            my_seat = int(table.get("my_seat", -1))
            level = int(table.get("level", 0) or 0)
        except (TypeError, ValueError):
            return None
        raw_ranks = table.get("finish_ranks_by_seat", ())
        if not isinstance(raw_ranks, (list, tuple)) or len(raw_ranks) != 4:
            return None
        try:
            ranks = [int(v) for v in raw_ranks]
        except (TypeError, ValueError):
            return None
        outcome = evaluate_game_outcome(my_seat, ranks)
        if outcome is None:
            return None

        # Extract pure numeric room/settlement/structure fields from table snapshot.
        t_ticket = table.get("room_ticket") if room_ticket is None else room_ticket
        t_base = table.get("room_base_score") if room_base_score is None else room_base_score
        t_cap = table.get("room_cap") if room_cap is None else room_cap
        s_metrics = table.get("settlement_metrics")
        if not isinstance(s_metrics, dict):
            s_metrics = {}
        if t_base is None and isinstance(s_metrics.get("base_score"), int):
            t_base = s_metrics["base_score"]
        t_room_tag = (
            str(room_tag or "").strip()
            or str(table.get("room_tag", "") or "").strip()
            or classify_room_tag(
                t_ticket if type(t_ticket) is int else None,
                t_base if type(t_base) is int else None,
                t_cap if type(t_cap) is int else None,
            )
        )
        try:
            first_seat = int(table.get("first_seat", -1))
        except (TypeError, ValueError):
            first_seat = -1
        if first_seat not in range(4):
            first_seat = -1
        first_seat_rel = relative_seat_label(my_seat, first_seat)
        finish_ranks_csv = (
            ",".join(str(r) for r in ranks)
            if sorted(ranks) == [1, 2, 3, 4]
            else ""
        )

        my_bean_delta: int | None = None
        net_bean_delta: int | None = None
        my_double_mult = 1
        table_double_mults = ""
        table_bean_deltas = ""
        table_settle_flags = ""
        grade_mult: int | None = None
        table_mult: float | None = None
        double_fac: float | None = None
        server_dur: int | None = None

        raw_mults = s_metrics.get("seat_double_multipliers")
        if isinstance(raw_mults, (list, tuple)) and len(raw_mults) == 4:
            table_double_mults = _int_tuple_csv(raw_mults)
            if 0 <= my_seat < 4:
                try:
                    my_double_mult = max(1, int(raw_mults[my_seat]))
                except (TypeError, ValueError):
                    my_double_mult = 1
        raw_beans = s_metrics.get("seat_bean_deltas")
        if isinstance(raw_beans, (list, tuple)) and len(raw_beans) == 4:
            table_bean_deltas = _int_tuple_csv(raw_beans)
            if 0 <= my_seat < 4:
                try:
                    my_bean_delta = int(raw_beans[my_seat])
                except (TypeError, ValueError):
                    my_bean_delta = None
        if my_bean_delta is not None and type(t_ticket) is int:
            net_bean_delta = my_bean_delta - t_ticket
        raw_flags = s_metrics.get("seat_settlement_flags")
        if isinstance(raw_flags, (list, tuple)) and len(raw_flags) == 4:
            table_settle_flags = _int_tuple_csv(raw_flags)
        if type(s_metrics.get("grade_multiplier")) is int:
            grade_mult = int(s_metrics["grade_multiplier"])
        if isinstance(s_metrics.get("table_multiplier"), (int, float)):
            table_mult = float(s_metrics["table_multiplier"])
        if isinstance(s_metrics.get("double_factor"), (int, float)):
            double_fac = float(s_metrics["double_factor"])
        if type(s_metrics.get("server_duration_s")) is int:
            server_dur = int(s_metrics["server_duration_s"])

        partner_seat = (my_seat + 2) % 4 if my_seat in range(4) else -1
        opp_seats = ((my_seat + 1) % 4, (my_seat + 3) % 4) if my_seat in range(4) else ()
        raw_hosted = table.get("hosted_actions_by_seat")
        my_hosted = partner_hosted = opp_hosted = 0
        if isinstance(raw_hosted, (list, tuple)) and len(raw_hosted) == 4 and my_seat in range(4):
            try:
                h_vals = [max(0, int(v)) for v in raw_hosted]
                my_hosted = h_vals[my_seat]
                partner_hosted = h_vals[partner_seat]
                opp_hosted = h_vals[opp_seats[0]] + h_vals[opp_seats[1]]
            except (TypeError, ValueError):
                pass
        raw_bombs = table.get("bombs_by_seat")
        my_bombs = opp_bombs = 0
        if isinstance(raw_bombs, (list, tuple)) and len(raw_bombs) == 4 and my_seat in range(4):
            try:
                b_vals = [max(0, int(v)) for v in raw_bombs]
                my_bombs = b_vals[my_seat] + b_vals[partner_seat]
                opp_bombs = b_vals[opp_seats[0]] + b_vals[opp_seats[1]]
            except (TypeError, ValueError):
                pass
        raw_history = table.get("history")
        total_actions = len(raw_history) if isinstance(raw_history, (list, tuple)) else 0
        try:
            total_tricks = max(0, int(table.get("trick", 0) or 0))
        except (TypeError, ValueError):
            total_tricks = 0

        item = MatchRecord(
            session_id=session_id,
            game_id=game_id,
            recorded_at=_utc_now(),
            model_id=(model_id or "").strip() or "unknown",
            model_version=(model_version or "").strip(),
            level=level,
            won=outcome.won,
            grade_delta=outcome.grade_delta,
            tier=outcome.tier,
            my_rank=outcome.my_rank,
            partner_rank=outcome.partner_rank,
            autoplay_used=bool(autoplay_used),
        )
        ok = self.record(
            item,
            started_at=started_at,
            my_seat=my_seat,
            model_sha256=model_sha256,
            room_tag=t_room_tag,
            room_ticket=t_ticket if type(t_ticket) is int else None,
            room_base_score=t_base if type(t_base) is int else None,
            room_cap=t_cap if type(t_cap) is int else None,
            first_seat=first_seat,
            first_seat_rel=first_seat_rel,
            finish_ranks=finish_ranks_csv,
            my_bean_delta=my_bean_delta,
            net_bean_delta=net_bean_delta,
            my_double_mult=my_double_mult,
            table_double_mults=table_double_mults,
            table_bean_deltas=table_bean_deltas,
            table_settle_flags=table_settle_flags,
            grade_multiplier=grade_mult,
            table_multiplier=table_mult,
            double_factor=double_fac,
            server_duration_s=server_dur,
            autoplay_plays=autoplay_plays,
            autoplay_passes=autoplay_passes,
            autoplay_no_double=autoplay_no_double,
            autoplay_double=autoplay_double,
            double_mode=double_mode,
            double_decision=double_decision,
            double_reason=double_reason,
            opening_strength=opening_strength,
            autoplay_pauses=autoplay_pauses,
            deferred_turns=deferred_turns,
            my_hosted_actions=my_hosted,
            partner_hosted_actions=partner_hosted,
            opp_hosted_actions=opp_hosted,
            my_team_bombs=my_bombs,
            opp_team_bombs=opp_bombs,
            total_actions=total_actions,
            total_tricks=total_tricks,
            episode_id=episode_id,
            capture_rel_path=capture_rel_path,
            strategy_snapshot=strategy_snapshot,
        )
        return item if ok else None

    def record_turn_telemetry(
        self,
        *,
        session_id: str,
        game_id: str,
        state_version: int,
        trick: int = 0,
        is_free_lead: bool = False,
        hand_size: int = 0,
        model_id: str = "",
        advice_status: str = "ready",
        defer_code: str = "",
        top1_kind: str = "",
        top1_score: float | None = None,
        elapsed_ms: float | None = None,
        autoplay_action: str = "",
        autoplay_pause_reason: str = "",
    ) -> bool:
        """Record privacy-safe turn-level inference/execution metrics."""
        sid = str(session_id or "").strip()
        gid = str(game_id or "").strip()
        if not sid or not gid or self._db.closed:
            return False
        with self._db.lock:
            if self._db.closed:
                return False
            try:
                act_val = str(autoplay_action or "")
                self._db.conn.execute(
                    """
                    INSERT INTO turn_telemetry (
                        session_id, game_id, state_version, recorded_at, trick,
                        is_free_lead, hand_size, model_id, advice_status,
                        defer_code, top1_kind, top1_score, elapsed_ms,
                        autoplay_action, autoplay_pause_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, game_id, state_version) DO UPDATE SET
                        advice_status = excluded.advice_status,
                        defer_code = CASE WHEN excluded.defer_code != '' THEN excluded.defer_code ELSE turn_telemetry.defer_code END,
                        top1_kind = CASE WHEN excluded.top1_kind != '' THEN excluded.top1_kind ELSE turn_telemetry.top1_kind END,
                        top1_score = COALESCE(excluded.top1_score, turn_telemetry.top1_score),
                        elapsed_ms = COALESCE(excluded.elapsed_ms, turn_telemetry.elapsed_ms),
                        autoplay_action = CASE WHEN excluded.autoplay_action != '' THEN excluded.autoplay_action ELSE turn_telemetry.autoplay_action END,
                        autoplay_pause_reason = CASE WHEN excluded.autoplay_pause_reason != '' THEN excluded.autoplay_pause_reason ELSE turn_telemetry.autoplay_pause_reason END
                    """,
                    (
                        sid,
                        gid,
                        int(state_version),
                        _utc_now(),
                        int(trick),
                        1 if is_free_lead else 0,
                        max(0, int(hand_size)),
                        str(model_id or ""),
                        str(advice_status or "ready"),
                        str(defer_code or ""),
                        str(top1_kind or ""),
                        None if top1_score is None else float(top1_score),
                        None if elapsed_ms is None else float(elapsed_ms),
                        act_val,
                        str(autoplay_pause_reason or ""),
                    ),
                )
                # Final-play post-ACK can arrive right after `ended` persisted the match row.
                if act_val in {"play", "pass"}:
                    col = "autoplay_plays" if act_val == "play" else "autoplay_passes"
                    self._db.conn.execute(
                        f"""
                        UPDATE matches
                        SET {col} = MAX(
                            {col},
                            (SELECT COUNT(*) FROM turn_telemetry
                             WHERE session_id = ? AND game_id = ? AND autoplay_action = ?)
                        )
                        WHERE session_id = ? AND game_id = ? AND autoplay_used = 1
                        """,
                        (sid, gid, act_val, sid, gid),
                    )
                self._db.conn.commit()
                return True
            except sqlite3.Error:
                return False

    def reset_session(self) -> None:
        """Reset only the current-run session counters while keeping DB rows intact."""
        with self._db.lock:
            self._session_ids_in_run.clear()

    def clear_all(self) -> None:
        """Soft-archive active match rows so UI resets to 0 without losing audit history."""
        with self._db.lock:
            self._session_ids_in_run.clear()
            if self._db.closed:
                return
            self._db.conn.execute("UPDATE matches SET archived = 1 WHERE archived = 0")
            self._db.conn.commit()

    @staticmethod
    def _summary_from_row(row: sqlite3.Row | None, *, streak: int) -> dict[str, Any]:
        if row is None or int(row["games"] or 0) <= 0:
            return summarize_counts(games=0, wins=0, grade_sum=0)
        return summarize_counts(
            games=int(row["games"] or 0),
            wins=int(row["wins"] or 0),
            grade_sum=int(row["grade_sum"] or 0),
            double_wins=int(row["double_wins"] or 0),
            single_wins=int(row["single_wins"] or 0),
            narrow_wins=int(row["narrow_wins"] or 0),
            narrow_losses=int(row["narrow_losses"] or 0),
            single_losses=int(row["single_losses"] or 0),
            double_losses=int(row["double_losses"] or 0),
            streak=streak,
            autoplay_games=int(row["autoplay_games"] or 0),
        )

    def _streak_locked(self, extra_where: str = "", params: tuple[Any, ...] = ()) -> int:
        if self._db.closed:
            return 0
        cur = self._db.conn.execute(
            f"SELECT won FROM matches WHERE archived = 0{extra_where} ORDER BY id DESC",
            params,
        )
        try:
            streak = 0
            last_won: bool | None = None
            while True:
                batch = cur.fetchmany(32)
                if not batch:
                    break
                for row in batch:
                    won = bool(row["won"])
                    if last_won is None:
                        last_won = won
                        streak = 1
                    elif won == last_won:
                        streak += 1
                    else:
                        return streak if last_won else -streak
            if last_won is None:
                return 0
            return streak if last_won else -streak
        finally:
            cur.close()

    def _recent_matches_locked(
        self, limit: int = 12, *, room_filter: str = ""
    ) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        room_where, room_params = _room_where_clause(room_filter)
        rows = self._db.conn.execute(
            f"""
            SELECT game_id, level, won, grade_delta, tier, model_id, autoplay_used, ended_at
            FROM matches
            WHERE archived = 0{room_where}
            ORDER BY id DESC
            LIMIT ?
            """,
            (*room_params, max(1, int(limit))),
        ).fetchall()
        recent: list[dict[str, Any]] = []
        for row in rows:
            tier = str(row["tier"] or "")
            label, short_label = tier_labels(tier)
            recent.append({
                "game_id": str(row["game_id"] or ""),
                "level": int(row["level"] or 0),
                "won": bool(row["won"]),
                "grade_delta": int(row["grade_delta"] or 0),
                "tier": tier,
                "label": label,
                "short_label": short_label,
                "model_id": str(row["model_id"] or "unknown") or "unknown",
                "autoplay_used": bool(row["autoplay_used"]),
                "recorded_at": str(row["ended_at"] or ""),
            })
        return recent

    def _trend_locked(
        self, limit: int = 24, *, room_filter: str = ""
    ) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        room_where, room_params = _room_where_clause(room_filter)
        rows = self._db.conn.execute(
            f"""
            SELECT id, game_id, level, won, grade_delta, tier
            FROM matches
            WHERE archived = 0{room_where}
            ORDER BY id DESC
            LIMIT ?
            """,
            (*room_params, max(1, int(limit))),
        ).fetchall()
        cumulative = 0
        points: list[dict[str, Any]] = []
        for idx, row in enumerate(reversed(rows), start=1):
            delta = int(row["grade_delta"] or 0)
            cumulative += delta
            tier = str(row["tier"] or "")
            _, short_label = tier_labels(tier)
            points.append({
                "index": idx,
                "game_id": str(row["game_id"] or ""),
                "level": int(row["level"] or 0),
                "won": bool(row["won"]),
                "grade_delta": delta,
                "cumulative_grade": cumulative,
                "tier": tier,
                "short_label": short_label,
            })
        return points

    def _recent_matches_detail_locked(
        self, limit: int = 20, *, room_filter: str = ""
    ) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        room_where, room_params = _room_where_clause(room_filter)
        rows = self._db.conn.execute(
            f"""
            SELECT game_id, started_at, ended_at, model_id, level, won, grade_delta,
                   tier, my_rank, partner_rank, play_mode, autoplay_used,
                   autoplay_plays, autoplay_passes, autoplay_no_double, autoplay_double,
                   double_mode, double_decision, double_reason, opening_strength,
                   autoplay_pauses, deferred_turns,
                   room_tag, room_ticket, room_base_score,
                   my_bean_delta, net_bean_delta, my_double_mult, table_double_mults,
                   first_seat_rel, my_hosted_actions, partner_hosted_actions, opp_hosted_actions,
                   my_team_bombs, opp_team_bombs, server_duration_s,
                   capture_rel_path, episode_id
            FROM matches
            WHERE archived = 0{room_where}
            ORDER BY id DESC
            LIMIT ?
            """,
            (*room_params, max(1, int(limit))),
        ).fetchall()
        details: list[dict[str, Any]] = []
        for row in rows:
            tier = str(row["tier"] or "")
            label, short_label = tier_labels(tier)
            started_dt = _parse_iso_dt(row["started_at"])
            ended_text = str(row["ended_at"] or "")
            ended_dt = _parse_iso_dt(ended_text)
            duration_s: int | None = None
            if started_dt is not None and ended_dt is not None:
                diff = int(round((ended_dt - started_dt).total_seconds()))
                if 0 <= diff <= 14400:
                    duration_s = diff
            if duration_s is None and row["server_duration_s"] is not None:
                duration_s = int(row["server_duration_s"])
            my_r = int(row["my_rank"] if row["my_rank"] is not None else -1)
            partner_r = int(row["partner_rank"] if row["partner_rank"] is not None else -1)
            rank_text = (
                f"{my_r}/{partner_r}"
                if my_r in (1, 2, 3, 4) and partner_r in (1, 2, 3, 4)
                else "—"
            )
            dbl_cnt = int(row["autoplay_double"] or 0)
            dbl_dec = str(row["double_decision"] or "")
            r_tag = str(row["room_tag"] or "").strip()
            net_bean = row["net_bean_delta"]
            if net_bean is None and row["my_bean_delta"] is not None:
                net_bean = int(row["my_bean_delta"]) - int(row["room_ticket"] or 0)
            t_dbl_csv = str(row["table_double_mults"] or "")
            any_hosted = bool(
                int(row["my_hosted_actions"] or 0)
                + int(row["partner_hosted_actions"] or 0)
                + int(row["opp_hosted_actions"] or 0)
                > 0
            )
            details.append({
                "game_id": str(row["game_id"] or ""),
                "level": int(row["level"] or 0),
                "won": bool(row["won"]),
                "grade_delta": int(row["grade_delta"] or 0),
                "tier": tier,
                "label": label,
                "short_label": short_label,
                "my_rank": my_r,
                "partner_rank": partner_r,
                "rank_text": rank_text,
                "model_id": str(row["model_id"] or "unknown") or "unknown",
                "room_tag": r_tag,
                "room_label": room_display_label(r_tag),
                "room_short_label": room_short_label(r_tag),
                "room_ticket": row["room_ticket"],
                "room_base_score": row["room_base_score"],
                "my_bean_delta": row["my_bean_delta"],
                "net_bean_delta": net_bean,
                "net_bean_text": format_beans_delta(net_bean),
                "net_bean_compact": format_beans_compact(net_bean),
                "my_double_mult": int(row["my_double_mult"] or 1),
                "table_double_mults": t_dbl_csv,
                "table_max_mult": _max_mult_from_csv(t_dbl_csv),
                "first_seat_rel": str(row["first_seat_rel"] or ""),
                "any_hosted": any_hosted,
                "my_team_bombs": int(row["my_team_bombs"] or 0),
                "opp_team_bombs": int(row["opp_team_bombs"] or 0),
                "capture_rel_path": str(row["capture_rel_path"] or ""),
                "episode_id": str(row["episode_id"] or ""),
                "play_mode": str(row["play_mode"] or ("autoplay" if row["autoplay_used"] else "assisted")),
                "autoplay_used": bool(row["autoplay_used"]),
                "autoplay_plays": int(row["autoplay_plays"] or 0),
                "autoplay_passes": int(row["autoplay_passes"] or 0),
                "autoplay_no_double": int(row["autoplay_no_double"] or 0),
                "autoplay_double": dbl_cnt,
                "doubled": bool(dbl_cnt > 0 or dbl_dec == "double_2x" or int(row["my_double_mult"] or 1) >= 2),
                "double_mode": str(row["double_mode"] or ""),
                "double_decision": dbl_dec,
                "double_reason": str(row["double_reason"] or ""),
                "opening_strength": row["opening_strength"],
                "autoplay_pauses": int(row["autoplay_pauses"] or 0),
                "deferred_turns": int(row["deferred_turns"] or 0),
                "duration_seconds": duration_s if duration_s is not None else -1,
                "duration_text": _format_duration_seconds(duration_s),
                "ended_at": ended_text,
                "time_text": _format_local_short_time(ended_text),
            })
        return details

    def _double_stats_locked(self, *, room_filter: str = "") -> dict[str, Any]:
        empty = summarize_counts(games=0, wins=0, grade_sum=0)
        if self._db.closed:
            return {
                "doubled": dict(empty),
                "non_doubled": dict(empty),
                "dry_run_would_double": dict(empty),
                "summary_text": "",
            }
        room_where, room_params = _room_where_clause(room_filter)
        groups = {
            "doubled": (f"{room_where} AND (autoplay_double > 0 OR double_decision = 'double_2x')", room_params),
            "non_doubled": (f"{room_where} AND autoplay_double = 0 AND double_decision != 'double_2x'", room_params),
            "dry_run_would_double": (f"{room_where} AND double_decision = 'dry_run_would_double'", room_params),
        }
        out: dict[str, Any] = {}
        for key, (extra, params) in groups.items():
            row = self._db.conn.execute(
                f"SELECT {_SUMMARY_AGG_COLUMNS} FROM matches WHERE archived = 0{extra}",
                params,
            ).fetchone()
            games = int(row["games"] or 0) if row is not None else 0
            streak = self._streak_locked(extra, params) if games > 0 else 0
            out[key] = self._summary_from_row(row, streak=streak)
        parts: list[str] = []
        dbl = out["doubled"]
        if dbl["games"] > 0:
            dl_pct = round(dbl["double_losses"] * 100.0 / dbl["games"], 1)
            parts.append(
                f"2×加倍 {dbl['games']} 局 · 胜率 {dbl['win_rate_text']} · 双下 {dbl['double_losses']} 局 ({dl_pct:.1f}%)"
            )
        dry = out["dry_run_would_double"]
        if dry["games"] > 0:
            dl_pct = round(dry["double_losses"] * 100.0 / dry["games"], 1)
            parts.append(
                f"干跑应加倍 {dry['games']} 局 · 胜率 {dry['win_rate_text']} · 双下 {dry['double_losses']} 局 ({dl_pct:.1f}%)"
            )
        out["summary_text"] = " ｜ ".join(parts)
        return out

    def _mode_comparison_locked(self, *, room_filter: str = "") -> dict[str, Any]:
        empty = summarize_counts(games=0, wins=0, grade_sum=0)
        if self._db.closed:
            return {"autoplay": empty, "assisted": empty}
        room_where, room_params = _room_where_clause(room_filter)
        result = {"autoplay": dict(empty), "assisted": dict(empty)}
        for mode_key, flag in (("autoplay", 1), ("assisted", 0)):
            extra = f"{room_where} AND autoplay_used = ?"
            params = (*room_params, flag)
            row = self._db.conn.execute(
                f"SELECT {_SUMMARY_AGG_COLUMNS} FROM matches WHERE archived = 0{extra}",
                params,
            ).fetchone()
            games = int(row["games"] or 0) if row is not None else 0
            streak = self._streak_locked(extra, params) if games > 0 else 0
            result[mode_key] = self._summary_from_row(row, streak=streak)
        return result

    def _beans_summary_locked(self, *, room_filter: str = "") -> dict[str, Any]:
        empty = {
            "tracked_games": 0,
            "beans_gross": 0,
            "beans_net": 0,
            "beans_gross_text": "—",
            "beans_net_text": "—",
            "beans_compact_text": "",
            "tickets_total": 0,
            "avg_net_beans": 0,
            "my_double_games": 0,
            "table_double_games": 0,
            "table_4x_games": 0,
            "hosted_games": 0,
            "my_hosted_games": 0,
            "partner_hosted_games": 0,
            "opp_hosted_games": 0,
            "summary_text": "",
        }
        if self._db.closed:
            return empty
        room_where, room_params = _room_where_clause(room_filter)
        row = self._db.conn.execute(
            f"""
            SELECT
                COUNT(CASE WHEN my_bean_delta IS NOT NULL THEN 1 END) AS tracked_games,
                COALESCE(SUM(CASE WHEN my_bean_delta IS NOT NULL THEN my_bean_delta ELSE 0 END), 0) AS beans_gross,
                COALESCE(SUM(CASE WHEN net_bean_delta IS NOT NULL THEN net_bean_delta
                                  WHEN my_bean_delta IS NOT NULL THEN my_bean_delta - COALESCE(room_ticket, 0)
                                  ELSE 0 END), 0) AS beans_net,
                COALESCE(SUM(CASE WHEN my_bean_delta IS NOT NULL THEN COALESCE(room_ticket, 0) ELSE 0 END), 0) AS tickets_total,
                COALESCE(SUM(CASE WHEN my_double_mult >= 2 OR autoplay_double > 0 THEN 1 ELSE 0 END), 0) AS my_double_games,
                COALESCE(SUM(CASE WHEN table_double_mults LIKE '%2%' OR table_double_mults LIKE '%4%' THEN 1 ELSE 0 END), 0) AS table_double_games,
                COALESCE(SUM(CASE WHEN table_double_mults LIKE '%4%' THEN 1 ELSE 0 END), 0) AS table_4x_games,
                COALESCE(SUM(CASE WHEN (my_hosted_actions + partner_hosted_actions + opp_hosted_actions) > 0 THEN 1 ELSE 0 END), 0) AS hosted_games,
                COALESCE(SUM(CASE WHEN my_hosted_actions > 0 THEN 1 ELSE 0 END), 0) AS my_hosted_games,
                COALESCE(SUM(CASE WHEN partner_hosted_actions > 0 THEN 1 ELSE 0 END), 0) AS partner_hosted_games,
                COALESCE(SUM(CASE WHEN opp_hosted_actions > 0 THEN 1 ELSE 0 END), 0) AS opp_hosted_games
            FROM matches
            WHERE archived = 0{room_where}
            """,
            room_params,
        ).fetchone()
        if row is None:
            return empty
        tracked = int(row["tracked_games"] or 0)
        gross = int(row["beans_gross"] or 0)
        net = int(row["beans_net"] or 0)
        tickets = int(row["tickets_total"] or 0)
        avg_net = int(round(net / tracked)) if tracked > 0 else 0
        table_dbl = int(row["table_double_games"] or 0)
        table_4x = int(row["table_4x_games"] or 0)
        hosted = int(row["hosted_games"] or 0)
        parts: list[str] = []
        if tracked > 0:
            parts.append(
                f"净豆 {format_beans_delta(net)}（{tracked}局 · 毛 {format_beans_delta(gross)} · 票 {tickets:,}）"
            )
        if table_dbl > 0:
            four_txt = f"含4× {table_4x} 局" if table_4x > 0 else "无4×"
            parts.append(f"桌加倍 {table_dbl} 局（{four_txt}）")
        if hosted > 0:
            parts.append(f"托管局 {hosted} 局")
        return {
            "tracked_games": tracked,
            "beans_gross": gross,
            "beans_net": net,
            "beans_gross_text": format_beans_delta(gross) if tracked > 0 else "—",
            "beans_net_text": format_beans_delta(net) if tracked > 0 else "—",
            "beans_compact_text": format_beans_compact(net) if tracked > 0 else "",
            "tickets_total": tickets,
            "avg_net_beans": avg_net,
            "my_double_games": int(row["my_double_games"] or 0),
            "table_double_games": table_dbl,
            "table_4x_games": table_4x,
            "hosted_games": hosted,
            "my_hosted_games": int(row["my_hosted_games"] or 0),
            "partner_hosted_games": int(row["partner_hosted_games"] or 0),
            "opp_hosted_games": int(row["opp_hosted_games"] or 0),
            "summary_text": " ｜ ".join(parts),
        }

    def _by_room_locked(self, *, active_filter: str = "") -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        rows = self._db.conn.execute(
            f"""
            SELECT
                TRIM(room_tag) AS norm_room,
                {_SUMMARY_AGG_COLUMNS},
                COUNT(CASE WHEN my_bean_delta IS NOT NULL THEN 1 END) AS beans_tracked,
                COALESCE(SUM(CASE WHEN my_bean_delta IS NOT NULL THEN my_bean_delta ELSE 0 END), 0) AS beans_gross,
                COALESCE(SUM(CASE WHEN net_bean_delta IS NOT NULL THEN net_bean_delta
                                  WHEN my_bean_delta IS NOT NULL THEN my_bean_delta - COALESCE(room_ticket, 0)
                                  ELSE 0 END), 0) AS beans_net,
                COALESCE(SUM(CASE WHEN my_bean_delta IS NOT NULL THEN COALESCE(room_ticket, 0) ELSE 0 END), 0) AS tickets_total,
                COALESCE(SUM(CASE WHEN my_double_mult >= 2 OR autoplay_double > 0 THEN 1 ELSE 0 END), 0) AS doubled_games,
                COALESCE(SUM(CASE WHEN table_double_mults LIKE '%2%' OR table_double_mults LIKE '%4%' THEN 1 ELSE 0 END), 0) AS table_double_games,
                COALESCE(SUM(CASE WHEN table_double_mults LIKE '%4%' THEN 1 ELSE 0 END), 0) AS table_4x_games,
                COALESCE(SUM(CASE WHEN (my_hosted_actions + partner_hosted_actions + opp_hosted_actions) > 0 THEN 1 ELSE 0 END), 0) AS hosted_games
            FROM matches
            WHERE archived = 0
            GROUP BY norm_room
            """
        ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            raw_room = str(row["norm_room"] or "").strip()
            filter_key = raw_room if raw_room else "unknown"
            extra, params = _room_where_clause(filter_key)
            streak = self._streak_locked(extra, params) if int(row["games"] or 0) > 0 else 0
            summary = self._summary_from_row(row, streak=streak)
            tracked = int(row["beans_tracked"] or 0)
            net_beans = int(row["beans_net"] or 0)
            gross_beans = int(row["beans_gross"] or 0)
            items.append({
                "room_tag": filter_key,
                "room_label": room_display_label(raw_room),
                "room_short_label": room_short_label(raw_room) or "未分类",
                "is_active": bool(active_filter and active_filter == filter_key),
                "beans_tracked_games": tracked,
                "beans_gross": gross_beans,
                "beans_net": net_beans,
                "beans_net_text": format_beans_delta(net_beans) if tracked > 0 else "—",
                "beans_compact_text": format_beans_compact(net_beans) if tracked > 0 else "",
                "tickets_total": int(row["tickets_total"] or 0),
                "doubled_games": int(row["doubled_games"] or 0),
                "table_double_games": int(row["table_double_games"] or 0),
                "table_4x_games": int(row["table_4x_games"] or 0),
                "hosted_games": int(row["hosted_games"] or 0),
                **summary,
            })
        items.sort(key=lambda it: room_sort_key("" if it["room_tag"] == "unknown" else it["room_tag"]))
        return items

    def _by_model_room_locked(self, *, active_model: str = "") -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        rows = self._db.conn.execute(
            f"""
            SELECT
                CASE WHEN model_id = '' THEN 'unknown' ELSE model_id END AS norm_model_id,
                TRIM(room_tag) AS norm_room,
                {_SUMMARY_AGG_COLUMNS},
                COUNT(CASE WHEN my_bean_delta IS NOT NULL THEN 1 END) AS beans_tracked,
                COALESCE(SUM(CASE WHEN net_bean_delta IS NOT NULL THEN net_bean_delta
                                  WHEN my_bean_delta IS NOT NULL THEN my_bean_delta - COALESCE(room_ticket, 0)
                                  ELSE 0 END), 0) AS beans_net
            FROM matches
            WHERE archived = 0
            GROUP BY norm_model_id, norm_room
            ORDER BY games DESC, norm_model_id ASC, norm_room ASC
            """
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            mid = str(row["norm_model_id"])
            raw_room = str(row["norm_room"] or "").strip()
            filter_key = raw_room if raw_room else "unknown"
            tracked = int(row["beans_tracked"] or 0)
            net_beans = int(row["beans_net"] or 0)
            out.append({
                "model_id": mid,
                "is_current": bool(active_model and mid == active_model),
                "room_tag": filter_key,
                "room_label": room_display_label(raw_room),
                "room_short_label": room_short_label(raw_room) or "未分类",
                "beans_tracked_games": tracked,
                "beans_net": net_beans,
                "beans_net_text": format_beans_delta(net_beans) if tracked > 0 else "—",
                "beans_compact_text": format_beans_compact(net_beans) if tracked > 0 else "",
                **self._summary_from_row(row, streak=0),
            })
        return out

    def _combo_distribution_locked(
        self, current_model_id: str, *, room_filter: str = ""
    ) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        norm_room = normalize_room_filter(room_filter)
        if not norm_room:
            where = "WHERE TRIM(top1_kind) != ''"
            params: tuple[Any, ...] = ()
            if current_model_id:
                check = self._db.conn.execute(
                    "SELECT COUNT(*) AS cnt FROM turn_telemetry WHERE model_id = ? AND TRIM(top1_kind) != ''",
                    (current_model_id,),
                ).fetchone()
                if check is not None and int(check["cnt"] or 0) > 0:
                    where = "WHERE model_id = ? AND TRIM(top1_kind) != ''"
                    params = (current_model_id,)
            rows = self._db.conn.execute(
                f"""
                SELECT LOWER(TRIM(top1_kind)) AS kind, COUNT(*) AS cnt
                FROM turn_telemetry
                {where}
                GROUP BY LOWER(TRIM(top1_kind))
                ORDER BY cnt DESC, kind ASC
                LIMIT 6
                """,
                params,
            ).fetchall()
        else:
            room_where, room_params = _room_where_clause(norm_room, alias="m")
            extra_m = ""
            m_params: tuple[Any, ...] = ()
            if current_model_id:
                chk = self._db.conn.execute(
                    f"""
                    SELECT COUNT(*) AS cnt
                    FROM turn_telemetry t
                    JOIN matches m ON t.session_id = m.session_id AND t.game_id = m.game_id
                    WHERE m.archived = 0{room_where} AND t.model_id = ? AND TRIM(t.top1_kind) != ''
                    """,
                    (*room_params, current_model_id),
                ).fetchone()
                if chk is not None and int(chk["cnt"] or 0) > 0:
                    extra_m = " AND t.model_id = ?"
                    m_params = (current_model_id,)
            rows = self._db.conn.execute(
                f"""
                SELECT LOWER(TRIM(t.top1_kind)) AS kind, COUNT(*) AS cnt
                FROM turn_telemetry t
                JOIN matches m ON t.session_id = m.session_id AND t.game_id = m.game_id
                WHERE m.archived = 0{room_where}{extra_m} AND TRIM(t.top1_kind) != ''
                GROUP BY LOWER(TRIM(t.top1_kind))
                ORDER BY cnt DESC, kind ASC
                LIMIT 6
                """,
                (*room_params, *m_params),
            ).fetchall()
        total = sum(int(row["cnt"] or 0) for row in rows)
        if total <= 0:
            return []
        return [
            {
                "kind": str(row["kind"]),
                "label": _COMBO_KIND_LABELS.get(str(row["kind"]), str(row["kind"])),
                "count": int(row["cnt"]),
                "share": round(int(row["cnt"]) / total, 3),
                "share_text": f"{round(int(row['cnt']) * 100.0 / total):.0f}%",
            }
            for row in rows
        ]

    def _telemetry_summary_locked(
        self, current_model_id: str, *, room_filter: str = ""
    ) -> dict[str, Any]:
        if self._db.closed:
            return {
                "decisions": 0, "deferred": 0, "p50_ms": 0.0, "p95_ms": 0.0,
                "summary_text": "", "top_pauses": [],
            }
        norm_room = normalize_room_filter(room_filter)
        if not norm_room:
            params: tuple[Any, ...] = ()
            where = ""
            if current_model_id:
                where = "WHERE model_id = ?"
                params = (current_model_id,)
            agg = self._db.conn.execute(
                f"""
                SELECT
                    COUNT(*) AS decisions,
                    COALESCE(SUM(CASE WHEN advice_status = 'deferred' THEN 1 ELSE 0 END), 0) AS deferred,
                    COALESCE(SUM(CASE WHEN elapsed_ms IS NOT NULL AND elapsed_ms >= 0.0 THEN 1 ELSE 0 END), 0) AS latency_count
                FROM turn_telemetry {where}
                """,
                params,
            ).fetchone()
            decisions = int(agg["decisions"] or 0) if agg is not None else 0
            if decisions == 0 and current_model_id:
                where = ""
                params = ()
                agg = self._db.conn.execute(
                    """
                    SELECT
                        COUNT(*) AS decisions,
                        COALESCE(SUM(CASE WHEN advice_status = 'deferred' THEN 1 ELSE 0 END), 0) AS deferred,
                        COALESCE(SUM(CASE WHEN elapsed_ms IS NOT NULL AND elapsed_ms >= 0.0 THEN 1 ELSE 0 END), 0) AS latency_count
                    FROM turn_telemetry
                    """
                ).fetchone()
                decisions = int(agg["decisions"] or 0) if agg is not None else 0
            deferred = int(agg["deferred"] or 0) if agg is not None else 0
            latency_count = int(agg["latency_count"] or 0) if agg is not None else 0

            pause_where = f"{where} AND " if where else "WHERE "
            pause_rows = self._db.conn.execute(
                f"""
                SELECT TRIM(autoplay_pause_reason) AS reason, COUNT(*) AS cnt
                FROM turn_telemetry
                {pause_where}TRIM(autoplay_pause_reason) != ''
                GROUP BY TRIM(autoplay_pause_reason)
                ORDER BY cnt DESC, reason ASC
                LIMIT 3
                """,
                params,
            ).fetchall()
            latencies: list[float] = []
            if latency_count > 0:
                lat_rows = self._db.conn.execute(
                    f"""
                    SELECT elapsed_ms
                    FROM turn_telemetry
                    {pause_where}elapsed_ms IS NOT NULL AND elapsed_ms >= 0.0
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (*params, _MAX_TELEMETRY_LATENCY_WINDOW),
                ).fetchall()
                latencies = sorted(float(row["elapsed_ms"]) for row in lat_rows)
        else:
            room_where, room_params = _room_where_clause(norm_room, alias="m")
            base_from = (
                "FROM turn_telemetry t "
                "JOIN matches m ON t.session_id = m.session_id AND t.game_id = m.game_id "
                f"WHERE m.archived = 0{room_where}"
            )
            extra = " AND t.model_id = ?" if current_model_id else ""
            params = (*room_params, current_model_id) if current_model_id else room_params
            agg = self._db.conn.execute(
                f"""
                SELECT
                    COUNT(*) AS decisions,
                    COALESCE(SUM(CASE WHEN t.advice_status = 'deferred' THEN 1 ELSE 0 END), 0) AS deferred,
                    COALESCE(SUM(CASE WHEN t.elapsed_ms IS NOT NULL AND t.elapsed_ms >= 0.0 THEN 1 ELSE 0 END), 0) AS latency_count
                {base_from}{extra}
                """,
                params,
            ).fetchone()
            decisions = int(agg["decisions"] or 0) if agg is not None else 0
            if decisions == 0 and current_model_id:
                extra = ""
                params = room_params
                agg = self._db.conn.execute(
                    f"""
                    SELECT
                        COUNT(*) AS decisions,
                        COALESCE(SUM(CASE WHEN t.advice_status = 'deferred' THEN 1 ELSE 0 END), 0) AS deferred,
                        COALESCE(SUM(CASE WHEN t.elapsed_ms IS NOT NULL AND t.elapsed_ms >= 0.0 THEN 1 ELSE 0 END), 0) AS latency_count
                    {base_from}
                    """,
                    params,
                ).fetchone()
                decisions = int(agg["decisions"] or 0) if agg is not None else 0
            deferred = int(agg["deferred"] or 0) if agg is not None else 0
            latency_count = int(agg["latency_count"] or 0) if agg is not None else 0
            pause_rows = self._db.conn.execute(
                f"""
                SELECT TRIM(t.autoplay_pause_reason) AS reason, COUNT(*) AS cnt
                {base_from}{extra} AND TRIM(t.autoplay_pause_reason) != ''
                GROUP BY TRIM(t.autoplay_pause_reason)
                ORDER BY cnt DESC, reason ASC
                LIMIT 3
                """,
                params,
            ).fetchall()
            latencies = []
            if latency_count > 0:
                lat_rows = self._db.conn.execute(
                    f"""
                    SELECT t.elapsed_ms
                    {base_from}{extra} AND t.elapsed_ms IS NOT NULL AND t.elapsed_ms >= 0.0
                    ORDER BY t.id DESC
                    LIMIT ?
                    """,
                    (*params, _MAX_TELEMETRY_LATENCY_WINDOW),
                ).fetchall()
                latencies = sorted(float(row["elapsed_ms"]) for row in lat_rows)

        top_pauses = [
            {"reason": str(row["reason"]), "count": int(row["cnt"])}
            for row in pause_rows
        ]
        p50 = round(_percentile(latencies, 0.50), 1) if latencies else 0.0
        p95 = round(_percentile(latencies, 0.95), 1) if latencies else 0.0
        summary_text = ""
        if latency_count or deferred:
            parts = []
            if latency_count:
                parts.append(f"推理 {latency_count} 次 (P50 {p50:.0f}ms · P95 {p95:.0f}ms)")
            if deferred:
                parts.append(f"未出建议 {deferred} 次")
            summary_text = " · ".join(parts)
        return {
            "decisions": decisions,
            "deferred": deferred,
            "p50_ms": p50,
            "p95_ms": p95,
            "summary_text": summary_text,
            "top_pauses": top_pauses,
        }

    def export_csv(self, destination: Path | str, *, room_filter: str = "") -> Path:
        """Export active (non-archived) match history to UTF-8 BOM CSV for spreadsheet analysis."""
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        headers = [
            "ended_at", "started_at", "session_id", "game_id", "model_id", "model_version",
            "room_tag", "room_ticket", "room_base_score", "room_cap",
            "level", "won", "grade_delta", "tier", "my_seat", "my_rank", "partner_rank",
            "first_seat", "first_seat_rel", "finish_ranks",
            "my_bean_delta", "net_bean_delta", "my_double_mult",
            "table_double_mults", "table_bean_deltas", "table_settle_flags",
            "grade_multiplier", "table_multiplier", "double_factor", "server_duration_s",
            "play_mode", "autoplay_plays", "autoplay_passes",
            "autoplay_no_double", "autoplay_double", "double_mode",
            "double_decision", "double_reason", "opening_strength",
            "autoplay_pauses", "deferred_turns",
            "my_hosted_actions", "partner_hosted_actions", "opp_hosted_actions",
            "my_team_bombs", "opp_team_bombs", "total_actions", "total_tricks",
            "episode_id", "capture_rel_path", "strategy_snapshot",
        ]
        room_where, room_params = _room_where_clause(room_filter)
        cols_sql = ", ".join(headers)
        with self._db.lock:
            rows = [] if self._db.closed else self._db.conn.execute(
                f"""
                SELECT {cols_sql}
                FROM matches
                WHERE archived = 0{room_where}
                ORDER BY id ASC
                """,
                room_params,
            ).fetchall()
        with target.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            for row in rows:
                writer.writerow([row[col] for col in headers])
        return target

    def snapshot(
        self, *, current_model_id: str = "", room_filter: str = ""
    ) -> dict[str, Any]:
        active_model = current_model_id.strip() if isinstance(current_model_id, str) else ""
        norm_filter = normalize_room_filter(room_filter)
        room_where, room_params = _room_where_clause(norm_filter)
        with self._db.lock:
            session_summary = summarize_records(self._session_ids_in_run)
            if self._db.closed:
                total_summary = summarize_counts(games=0, wins=0, grade_sum=0)
                current_model_summary = summarize_counts(games=0, wins=0, grade_sum=0)
                by_model: list[dict[str, Any]] = []
                by_level: list[dict[str, Any]] = []
                by_room: list[dict[str, Any]] = []
                by_model_room: list[dict[str, Any]] = []
                room_options: list[dict[str, Any]] = []
                recent: list[dict[str, Any]] = []
                trend: list[dict[str, Any]] = []
                recent_matches: list[dict[str, Any]] = []
                mode_comparison = {
                    "autoplay": summarize_counts(games=0, wins=0, grade_sum=0),
                    "assisted": summarize_counts(games=0, wins=0, grade_sum=0),
                }
                double_stats = self._double_stats_locked()
                beans_summary = self._beans_summary_locked()
                combo_distribution: list[dict[str, Any]] = []
            else:
                all_games_row = self._db.conn.execute(
                    "SELECT COUNT(*) AS cnt FROM matches WHERE archived = 0"
                ).fetchone()
                unfiltered_total_games = int(all_games_row["cnt"] or 0) if all_games_row else 0

                by_room = self._by_room_locked(active_filter=norm_filter)
                by_model_room = self._by_model_room_locked(active_model=active_model)
                room_options = [
                    {
                        "key": "",
                        "label": "全部",
                        "games": unfiltered_total_games,
                        "active": norm_filter == "",
                    },
                    *[
                        {
                            "key": item["room_tag"],
                            "label": item["room_short_label"],
                            "full_label": item["room_label"],
                            "games": item["games"],
                            "active": norm_filter == item["room_tag"],
                        }
                        for item in by_room
                    ],
                ]

                total_row = self._db.conn.execute(
                    f"SELECT {_SUMMARY_AGG_COLUMNS} FROM matches WHERE archived = 0{room_where}",
                    room_params,
                ).fetchone()
                total_games = int(total_row["games"] or 0) if total_row is not None else 0
                total_streak = self._streak_locked(room_where, room_params) if total_games > 0 else 0
                total_summary = self._summary_from_row(total_row, streak=total_streak)

                model_rows = self._db.conn.execute(
                    f"""
                    SELECT
                        CASE WHEN model_id = '' THEN 'unknown' ELSE model_id END AS norm_model_id,
                        {_SUMMARY_AGG_COLUMNS}
                    FROM matches
                    WHERE archived = 0{room_where}
                    GROUP BY norm_model_id
                    ORDER BY games DESC, norm_model_id ASC
                    """,
                    room_params,
                ).fetchall()
                by_model = []
                current_model_summary = summarize_counts(games=0, wins=0, grade_sum=0)
                for row in model_rows:
                    mid = str(row["norm_model_id"])
                    m_streak = self._streak_locked(
                        f"{room_where} AND (CASE WHEN model_id = '' THEN 'unknown' ELSE model_id END) = ?",
                        (*room_params, mid),
                    )
                    summary = self._summary_from_row(row, streak=m_streak)
                    is_current = bool(active_model and mid == active_model)
                    by_model.append({
                        "model_id": mid,
                        "is_current": is_current,
                        **summary,
                    })
                    if is_current:
                        current_model_summary = dict(summary)

                filter_model_level = bool(active_model and current_model_summary["games"] > 0)
                level_extra = f"{room_where} AND model_id = ?" if filter_model_level else room_where
                level_params: tuple[Any, ...] = (
                    (*room_params, active_model) if filter_model_level else room_params
                )
                level_rows = self._db.conn.execute(
                    f"""
                    SELECT level, {_SUMMARY_AGG_COLUMNS}
                    FROM matches
                    WHERE archived = 0 AND level > 0{level_extra}
                    GROUP BY level
                    ORDER BY level ASC
                    """,
                    level_params,
                ).fetchall()
                by_level = []
                for row in level_rows:
                    lvl = int(row["level"])
                    l_streak = self._streak_locked(
                        f" AND level = ?{level_extra}",
                        (lvl, *level_params),
                    )
                    by_level.append({
                        "level": lvl,
                        **self._summary_from_row(row, streak=l_streak),
                    })

                recent = self._recent_matches_locked(12, room_filter=norm_filter)
                trend = self._trend_locked(24, room_filter=norm_filter)
                recent_matches = self._recent_matches_detail_locked(20, room_filter=norm_filter)
                mode_comparison = self._mode_comparison_locked(room_filter=norm_filter)
                double_stats = self._double_stats_locked(room_filter=norm_filter)
                beans_summary = self._beans_summary_locked(room_filter=norm_filter)
                combo_distribution = self._combo_distribution_locked(active_model, room_filter=norm_filter)

            last_result = f"上局：{recent[0]['label']}" if recent else ""
            quick_summary = format_quick_summary(session_summary, total_summary)
            return {
                "session": session_summary,
                "total": total_summary,
                "current_model": current_model_summary,
                "current_model_id": active_model,
                "active_room_filter": norm_filter,
                "active_room_label": "全部场次" if not norm_filter else room_display_label("" if norm_filter == "unknown" else norm_filter),
                "room_options": room_options,
                "by_room": by_room,
                "by_model_room": by_model_room,
                "beans_summary": beans_summary,
                "by_model": by_model,
                "recent": recent,
                "recent_matches": recent_matches,
                "trend": trend,
                "mode_comparison": mode_comparison,
                "double_stats": double_stats,
                "combo_distribution": combo_distribution,
                "session_games": session_summary["games"],
                "total_games": total_summary["games"],
                "last_result": last_result,
                "quick_summary": quick_summary,
                "by_level": by_level,
                "telemetry": self._telemetry_summary_locked(active_model, room_filter=norm_filter),
                "storage_backend": "sqlite",
                "storage_path": str(self._db.path),
            }
