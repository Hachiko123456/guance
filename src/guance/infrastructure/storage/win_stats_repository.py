"""SQLite-backed win-rate, per-level breakdown, telemetry, and CSV export repository."""
from __future__ import annotations

import csv
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from guance.domain.table_economics import (
    compute_table_economics,
    extract_table_economics_from_table,
)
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


def normalize_device_filter(device_filter: str | None) -> str:
    """Normalize device scope: default 'local', or 'all', or a specific device_id."""
    raw = str(device_filter or "").strip()
    lowered = raw.lower()
    if not lowered or lowered == "local":
        return "local"
    if lowered == "all":
        return "all"
    if lowered.startswith("device:"):
        raw = raw[7:].strip()
    return raw[:64] or "local"


def _device_where_clause(device_filter: str, *, alias: str = "") -> tuple[str, tuple[Any, ...]]:
    norm = normalize_device_filter(device_filter)
    imp_col = f"{alias}.imported_from" if alias else "imported_from"
    dev_col = f"{alias}.device_id" if alias else "device_id"
    if norm == "all":
        return ("", ())
    if norm == "local":
        return (f" AND TRIM({imp_col}) = ''", ())
    return (f" AND {dev_col} = ?", (norm,))


def _combined_where_clause(
    room_filter: str, device_filter: str, *, alias: str = ""
) -> tuple[str, tuple[Any, ...]]:
    d_where, d_params = _device_where_clause(device_filter, alias=alias)
    r_where, r_params = _room_where_clause(room_filter, alias=alias)
    return (f"{d_where}{r_where}", (*d_params, *r_params))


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
        device_id: str = "",
        device_name: str = "",
    ) -> None:
        self._db = GuanceDatabase(db_path)
        self._session_ids_in_run: list[MatchRecord] = []
        self._device_id = str(device_id or "").strip()[:64]
        self._device_name = str(device_name or "").strip()[:48]
        if legacy_json_path is not None:
            self._migrate_legacy_json(Path(legacy_json_path))
        if self._device_id:
            self.bind_local_device(self._device_id, self._device_name)

    @property
    def path(self) -> Path:
        return self._db.path

    @property
    def database(self) -> GuanceDatabase:
        return self._db

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def device_name(self) -> str:
        return self._device_name

    def bind_local_device(self, device_id: str, device_name: str = "") -> None:
        """Bind local machine identity and backfill untagged local rows idempotently."""
        dev_id = str(device_id or "").strip()[:64]
        dev_name = str(device_name or "").strip()[:48]
        if not dev_id:
            return
        self._device_id = dev_id
        self._device_name = dev_name
        if self._db.closed:
            return
        with self._db.lock:
            if self._db.closed:
                return
            self._db.conn.execute(
                "UPDATE sessions SET device_id = ?, device_name = ? WHERE TRIM(device_id) = ''",
                (dev_id, dev_name),
            )
            self._db.conn.execute(
                """
                UPDATE matches
                SET device_id = ?, device_name = ?
                WHERE TRIM(imported_from) = '' AND TRIM(device_id) = ''
                """,
                (dev_id, dev_name),
            )
            if dev_name:
                self._db.conn.execute(
                    """
                    UPDATE matches
                    SET device_name = ?
                    WHERE TRIM(imported_from) = '' AND device_id = ? AND device_name != ?
                    """,
                    (dev_name, dev_id, dev_name),
                )
                self._db.conn.execute(
                    "UPDATE sessions SET device_name = ? WHERE device_id = ? AND device_name != ?",
                    (dev_name, dev_id, dev_name),
                )
            self._db.conn.execute(
                "UPDATE turn_telemetry SET device_id = ? WHERE TRIM(device_id) = ''",
                (dev_id,),
            )
            self._db.conn.commit()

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
                    (session_id, started_at, app_version, screen_info, note, device_id, device_name)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    _utc_now(),
                    str(app_version or ""),
                    str(screen_info or ""),
                    str(note or ""),
                    self._device_id,
                    self._device_name,
                ),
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
                        play_mode, autoplay_used, device_id, device_name, imported_from
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '')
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
                        self._device_id,
                        self._device_name,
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
        partner_double_mult: int = 1,
        opp_left_double_mult: int = 1,
        opp_right_double_mult: int = 1,
        my_effective_mult: float | None = None,
        max_risk_beans: int | None = None,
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
        replay_rel_path: str = "",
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
        derived_econ = compute_table_economics(
            my_seat=int(my_seat),
            seat_double_multipliers=t_dbl_mults,
            room_ticket=r_ticket,
            room_base_score=r_base,
            room_cap=r_cap,
            room_tag=r_tag,
        )
        p_dbl_mult = max(1, int(partner_double_mult or 1), derived_econ.partner_double_mult)
        ol_dbl_mult = max(1, int(opp_left_double_mult or 1), derived_econ.opp_left_double_mult)
        or_dbl_mult = max(1, int(opp_right_double_mult or 1), derived_econ.opp_right_double_mult)
        if m_dbl_mult <= 1 and derived_econ.my_double_mult > 1:
            m_dbl_mult = derived_econ.my_double_mult
        eff_mult = (
            round(float(my_effective_mult), 4)
            if my_effective_mult is not None
            else derived_econ.my_effective_mult
        )
        risk_max = (
            max(0, int(max_risk_beans))
            if max_risk_beans is not None
            else derived_econ.max_risk_beans
        )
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
        rep_rel = str(replay_rel_path or "").strip().replace("\\", "/")[:240]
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
                    partner_double_mult, opp_left_double_mult, opp_right_double_mult,
                    my_effective_mult, max_risk_beans,
                    table_double_mults, table_bean_deltas, table_settle_flags,
                    grade_multiplier, table_multiplier, double_factor, server_duration_s,
                    play_mode, autoplay_used, autoplay_plays, autoplay_passes,
                    autoplay_no_double, autoplay_double, double_mode, double_decision,
                    double_reason, opening_strength, autoplay_pauses, deferred_turns,
                    my_hosted_actions, partner_hosted_actions, opp_hosted_actions,
                    my_team_bombs, opp_team_bombs, total_actions, total_tricks,
                    episode_id, capture_rel_path, replay_rel_path, strategy_snapshot,
                    device_id, device_name, imported_from
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ''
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
                    p_dbl_mult,
                    ol_dbl_mult,
                    or_dbl_mult,
                    eff_mult,
                    risk_max,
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
                    rep_rel,
                    strat,
                    self._device_id,
                    self._device_name,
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
                        partner_double_mult = CASE WHEN partner_double_mult <= 1 AND ? > 1 THEN ? ELSE partner_double_mult END,
                        opp_left_double_mult = CASE WHEN opp_left_double_mult <= 1 AND ? > 1 THEN ? ELSE opp_left_double_mult END,
                        opp_right_double_mult = CASE WHEN opp_right_double_mult <= 1 AND ? > 1 THEN ? ELSE opp_right_double_mult END,
                        my_effective_mult = COALESCE(my_effective_mult, ?),
                        max_risk_beans = COALESCE(max_risk_beans, ?),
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
                        replay_rel_path = CASE WHEN replay_rel_path = '' AND ? != '' THEN ? ELSE replay_rel_path END,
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
                        p_dbl_mult, p_dbl_mult,
                        ol_dbl_mult, ol_dbl_mult,
                        or_dbl_mult, or_dbl_mult,
                        eff_mult,
                        risk_max,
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
                        rep_rel, rep_rel,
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
        replay_rel_path: str = "",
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

        # Single domain SSOT extraction for room fees, relative doubling, and settlement risk.
        econ = extract_table_economics_from_table(
            table,
            room_tag=room_tag,
            room_ticket=room_ticket,
            room_base_score=room_base_score,
            room_cap=room_cap,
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
            room_tag=econ.room_tag,
            room_ticket=econ.room_ticket,
            room_base_score=econ.room_base_score,
            room_cap=econ.room_cap,
            first_seat=first_seat,
            first_seat_rel=first_seat_rel,
            finish_ranks=finish_ranks_csv,
            my_bean_delta=econ.my_bean_delta,
            net_bean_delta=econ.net_bean_delta,
            my_double_mult=econ.my_double_mult,
            partner_double_mult=econ.partner_double_mult,
            opp_left_double_mult=econ.opp_left_double_mult,
            opp_right_double_mult=econ.opp_right_double_mult,
            my_effective_mult=econ.my_effective_mult,
            max_risk_beans=econ.max_risk_beans,
            table_double_mults=econ.table_double_mults_csv,
            table_bean_deltas=econ.table_bean_deltas_csv,
            table_settle_flags=econ.table_settle_flags_csv,
            grade_multiplier=econ.grade_multiplier,
            table_multiplier=econ.table_multiplier,
            double_factor=econ.double_factor,
            server_duration_s=econ.server_duration_s,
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
            replay_rel_path=replay_rel_path,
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
        top1_cards: str = "",
        top1_labels: str = "",
        top1_score: float | None = None,
        top1_top2_gap: float | None = None,
        candidates_json: str = "",
        elapsed_ms: float | None = None,
        autoplay_action: str = "",
        autoplay_pause_reason: str = "",
        pause_detail: str = "",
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
                t1_cards = str(top1_cards or "").strip()[:200]
                t1_labels = str(top1_labels or "").strip()[:240]
                t1_gap = None if top1_top2_gap is None else round(float(top1_top2_gap), 6)
                cand_json = str(candidates_json or "").strip()[:4096]
                p_detail = str(pause_detail or "").strip()[:160]
                self._db.conn.execute(
                    """
                    INSERT INTO turn_telemetry (
                        session_id, game_id, state_version, recorded_at, trick,
                        is_free_lead, hand_size, model_id, advice_status,
                        defer_code, top1_kind, top1_cards, top1_labels,
                        top1_score, top1_top2_gap, candidates_json, elapsed_ms,
                        autoplay_action, autoplay_pause_reason, pause_detail, device_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id, game_id, state_version) DO UPDATE SET
                        advice_status = excluded.advice_status,
                        defer_code = CASE WHEN excluded.defer_code != '' THEN excluded.defer_code ELSE turn_telemetry.defer_code END,
                        top1_kind = CASE WHEN excluded.top1_kind != '' THEN excluded.top1_kind ELSE turn_telemetry.top1_kind END,
                        top1_cards = CASE WHEN excluded.top1_cards != '' THEN excluded.top1_cards ELSE turn_telemetry.top1_cards END,
                        top1_labels = CASE WHEN excluded.top1_labels != '' THEN excluded.top1_labels ELSE turn_telemetry.top1_labels END,
                        top1_score = COALESCE(excluded.top1_score, turn_telemetry.top1_score),
                        top1_top2_gap = COALESCE(excluded.top1_top2_gap, turn_telemetry.top1_top2_gap),
                        candidates_json = CASE WHEN excluded.candidates_json != '' THEN excluded.candidates_json ELSE turn_telemetry.candidates_json END,
                        elapsed_ms = COALESCE(excluded.elapsed_ms, turn_telemetry.elapsed_ms),
                        autoplay_action = CASE WHEN excluded.autoplay_action != '' THEN excluded.autoplay_action ELSE turn_telemetry.autoplay_action END,
                        autoplay_pause_reason = CASE WHEN excluded.autoplay_pause_reason != '' THEN excluded.autoplay_pause_reason ELSE turn_telemetry.autoplay_pause_reason END,
                        pause_detail = CASE WHEN excluded.pause_detail != '' THEN excluded.pause_detail ELSE turn_telemetry.pause_detail END,
                        device_id = CASE WHEN TRIM(turn_telemetry.device_id) = '' THEN excluded.device_id ELSE turn_telemetry.device_id END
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
                        t1_cards,
                        t1_labels,
                        None if top1_score is None else float(top1_score),
                        t1_gap,
                        cand_json,
                        None if elapsed_ms is None else float(elapsed_ms),
                        act_val,
                        str(autoplay_pause_reason or ""),
                        p_detail,
                        self._device_id,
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

    def set_match_replay_rel_path(
        self, session_id: str, game_id: str, replay_rel_path: str
    ) -> bool:
        """Monotonically attach a replay relative path to an existing match row."""
        sid = str(session_id or "").strip()
        gid = str(game_id or "").strip()
        rel = str(replay_rel_path or "").strip().replace("\\", "/")[:240]
        if not sid or not gid or not rel or self._db.closed:
            return False
        with self._db.lock:
            if self._db.closed:
                return False
            cur = self._db.conn.execute(
                """
                UPDATE matches
                SET replay_rel_path = ?
                WHERE session_id = ? AND game_id = ? AND TRIM(replay_rel_path) = ''
                """,
                (rel, sid, gid),
            )
            if cur.rowcount > 0:
                self._db.conn.commit()
                return True
            return False

    def upsert_model_metadata(
        self,
        *,
        model_id: str,
        provider: str = "",
        backend: str = "",
        runtime: str = "",
        model_version: str = "",
        training_version: str = "",
        encoding_version: str = "",
        algorithm: str = "",
        architecture: str = "",
        artifact_sha256: str = "",
        artifact_bytes: int | None = None,
        classification: str = "",
        updated_at: str = "",
    ) -> bool:
        """Idempotently store privacy-safe model metadata (never weights or local paths)."""
        mid = str(model_id or "").strip()[:128]
        if not mid or self._db.closed:
            return False
        with self._db.lock:
            if self._db.closed:
                return False
            try:
                self._db.conn.execute(
                    """
                    INSERT INTO model_metadata (
                        model_id, provider, backend, runtime, model_version,
                        training_version, encoding_version, algorithm, architecture,
                        artifact_sha256, artifact_bytes, classification, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(model_id) DO UPDATE SET
                        provider = CASE WHEN excluded.provider != '' THEN excluded.provider ELSE model_metadata.provider END,
                        backend = CASE WHEN excluded.backend != '' THEN excluded.backend ELSE model_metadata.backend END,
                        runtime = CASE WHEN excluded.runtime != '' THEN excluded.runtime ELSE model_metadata.runtime END,
                        model_version = CASE WHEN excluded.model_version != '' THEN excluded.model_version ELSE model_metadata.model_version END,
                        training_version = CASE WHEN excluded.training_version != '' THEN excluded.training_version ELSE model_metadata.training_version END,
                        encoding_version = CASE WHEN excluded.encoding_version != '' THEN excluded.encoding_version ELSE model_metadata.encoding_version END,
                        algorithm = CASE WHEN excluded.algorithm != '' THEN excluded.algorithm ELSE model_metadata.algorithm END,
                        architecture = CASE WHEN excluded.architecture != '' THEN excluded.architecture ELSE model_metadata.architecture END,
                        artifact_sha256 = CASE WHEN excluded.artifact_sha256 != '' THEN excluded.artifact_sha256 ELSE model_metadata.artifact_sha256 END,
                        artifact_bytes = COALESCE(excluded.artifact_bytes, model_metadata.artifact_bytes),
                        classification = CASE WHEN excluded.classification != '' THEN excluded.classification ELSE model_metadata.classification END,
                        updated_at = CASE WHEN excluded.updated_at != '' THEN excluded.updated_at ELSE model_metadata.updated_at END
                    """,
                    (
                        mid,
                        str(provider or "").strip()[:64],
                        str(backend or "").strip()[:64],
                        str(runtime or "").strip()[:64],
                        str(model_version or "").strip()[:128],
                        str(training_version or "").strip()[:128],
                        str(encoding_version or "").strip()[:128],
                        str(algorithm or "").strip()[:128],
                        str(architecture or "").strip()[:128],
                        str(artifact_sha256 or "").strip().lower()[:64],
                        None if artifact_bytes is None else max(0, int(artifact_bytes)),
                        str(classification or "").strip()[:64],
                        str(updated_at or "").strip() or _utc_now(),
                    ),
                )
                self._db.conn.commit()
                return True
            except sqlite3.Error:
                return False

    def list_model_metadata(self) -> list[dict[str, Any]]:
        """Return all persisted model metadata records ordered by model_id."""
        if self._db.closed:
            return []
        with self._db.lock:
            if self._db.closed:
                return []
            rows = self._db.conn.execute(
                """
                SELECT model_id, provider, backend, runtime, model_version,
                       training_version, encoding_version, algorithm, architecture,
                       artifact_sha256, artifact_bytes, classification, updated_at
                FROM model_metadata
                ORDER BY model_id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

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
        self, limit: int = 12, *, room_filter: str = "", device_filter: str = "local"
    ) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        extra_where, extra_params = _combined_where_clause(room_filter, device_filter)
        rows = self._db.conn.execute(
            f"""
            SELECT game_id, level, won, grade_delta, tier, model_id, autoplay_used, ended_at
            FROM matches
            WHERE archived = 0{extra_where}
            ORDER BY id DESC
            LIMIT ?
            """,
            (*extra_params, max(1, int(limit))),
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
        self, limit: int = 24, *, room_filter: str = "", device_filter: str = "local"
    ) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        extra_where, extra_params = _combined_where_clause(room_filter, device_filter)
        rows = self._db.conn.execute(
            f"""
            SELECT id, game_id, level, won, grade_delta, tier
            FROM matches
            WHERE archived = 0{extra_where}
            ORDER BY id DESC
            LIMIT ?
            """,
            (*extra_params, max(1, int(limit))),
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
        self, limit: int = 20, *, room_filter: str = "", device_filter: str = "local"
    ) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        extra_where, extra_params = _combined_where_clause(room_filter, device_filter)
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
                   capture_rel_path, episode_id, device_id, device_name, imported_from
            FROM matches
            WHERE archived = 0{extra_where}
            ORDER BY id DESC
            LIMIT ?
            """,
            (*extra_params, max(1, int(limit))),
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
                "device_id": str(row["device_id"] or ""),
                "device_name": str(row["device_name"] or ""),
                "is_imported": bool(str(row["imported_from"] or "").strip()),
            })
        return details

    def _double_stats_locked(
        self, *, room_filter: str = "", device_filter: str = "local"
    ) -> dict[str, Any]:
        empty = summarize_counts(games=0, wins=0, grade_sum=0)
        if self._db.closed:
            return {
                "doubled": dict(empty),
                "non_doubled": dict(empty),
                "dry_run_would_double": dict(empty),
                "summary_text": "",
            }
        extra_where, extra_params = _combined_where_clause(room_filter, device_filter)
        groups = {
            "doubled": (f"{extra_where} AND (autoplay_double > 0 OR double_decision = 'double_2x')", extra_params),
            "non_doubled": (f"{extra_where} AND autoplay_double = 0 AND double_decision != 'double_2x'", extra_params),
            "dry_run_would_double": (f"{extra_where} AND double_decision = 'dry_run_would_double'", extra_params),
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

    def _mode_comparison_locked(
        self, *, room_filter: str = "", device_filter: str = "local"
    ) -> dict[str, Any]:
        empty = summarize_counts(games=0, wins=0, grade_sum=0)
        if self._db.closed:
            return {"autoplay": empty, "assisted": empty}
        extra_where, extra_params = _combined_where_clause(room_filter, device_filter)
        result = {"autoplay": dict(empty), "assisted": dict(empty)}
        for mode_key, flag in (("autoplay", 1), ("assisted", 0)):
            extra = f"{extra_where} AND autoplay_used = ?"
            params = (*extra_params, flag)
            row = self._db.conn.execute(
                f"SELECT {_SUMMARY_AGG_COLUMNS} FROM matches WHERE archived = 0{extra}",
                params,
            ).fetchone()
            games = int(row["games"] or 0) if row is not None else 0
            streak = self._streak_locked(extra, params) if games > 0 else 0
            result[mode_key] = self._summary_from_row(row, streak=streak)
        return result

    def _beans_summary_locked(
        self, *, room_filter: str = "", device_filter: str = "local"
    ) -> dict[str, Any]:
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
        extra_where, extra_params = _combined_where_clause(room_filter, device_filter)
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
            WHERE archived = 0{extra_where}
            """,
            extra_params,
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

    def _by_room_locked(
        self, *, active_filter: str = "", device_filter: str = "local"
    ) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        dev_where, dev_params = _device_where_clause(device_filter)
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
            WHERE archived = 0{dev_where}
            GROUP BY norm_room
            """,
            dev_params,
        ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            raw_room = str(row["norm_room"] or "").strip()
            filter_key = raw_room if raw_room else "unknown"
            extra, params = _combined_where_clause(filter_key, device_filter)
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

    def _by_model_room_locked(
        self, *, active_model: str = "", device_filter: str = "local"
    ) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        dev_where, dev_params = _device_where_clause(device_filter)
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
            WHERE archived = 0{dev_where}
            GROUP BY norm_model_id, norm_room
            ORDER BY games DESC, norm_model_id ASC, norm_room ASC
            """,
            dev_params,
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

    def _telemetry_device_clause(self, device_filter: str, *, alias: str = "") -> tuple[str, tuple[Any, ...]]:
        norm = normalize_device_filter(device_filter)
        col = f"{alias}.device_id" if alias else "device_id"
        if norm == "all":
            return ("", ())
        if norm == "local":
            if self._device_id:
                return (f" AND (TRIM({col}) = '' OR {col} = ?)", (self._device_id,))
            return (
                " AND NOT EXISTS (SELECT 1 FROM matches _m "
                f"WHERE _m.session_id = {alias + '.' if alias else ''}session_id "
                f"AND _m.game_id = {alias + '.' if alias else ''}game_id "
                "AND TRIM(_m.imported_from) != '')",
                (),
            )
        return (f" AND {col} = ?", (norm,))

    def _combo_distribution_locked(
        self, current_model_id: str, *, room_filter: str = "", device_filter: str = "local"
    ) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        norm_room = normalize_room_filter(room_filter)
        if not norm_room:
            t_dev_where, t_dev_params = self._telemetry_device_clause(device_filter)
            where = f"WHERE TRIM(top1_kind) != ''{t_dev_where}"
            params: tuple[Any, ...] = t_dev_params
            if current_model_id:
                check = self._db.conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM turn_telemetry WHERE model_id = ? AND TRIM(top1_kind) != ''{t_dev_where}",
                    (current_model_id, *t_dev_params),
                ).fetchone()
                if check is not None and int(check["cnt"] or 0) > 0:
                    where = f"WHERE model_id = ? AND TRIM(top1_kind) != ''{t_dev_where}"
                    params = (current_model_id, *t_dev_params)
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
            extra_where, extra_params = _combined_where_clause(norm_room, device_filter, alias="m")
            extra_m = ""
            m_params: tuple[Any, ...] = ()
            if current_model_id:
                chk = self._db.conn.execute(
                    f"""
                    SELECT COUNT(*) AS cnt
                    FROM turn_telemetry t
                    JOIN matches m ON t.session_id = m.session_id AND t.game_id = m.game_id
                    WHERE m.archived = 0{extra_where} AND t.model_id = ? AND TRIM(t.top1_kind) != ''
                    """,
                    (*extra_params, current_model_id),
                ).fetchone()
                if chk is not None and int(chk["cnt"] or 0) > 0:
                    extra_m = " AND t.model_id = ?"
                    m_params = (current_model_id,)
            rows = self._db.conn.execute(
                f"""
                SELECT LOWER(TRIM(t.top1_kind)) AS kind, COUNT(*) AS cnt
                FROM turn_telemetry t
                JOIN matches m ON t.session_id = m.session_id AND t.game_id = m.game_id
                WHERE m.archived = 0{extra_where}{extra_m} AND TRIM(t.top1_kind) != ''
                GROUP BY LOWER(TRIM(t.top1_kind))
                ORDER BY cnt DESC, kind ASC
                LIMIT 6
                """,
                (*extra_params, *m_params),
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
        self, current_model_id: str, *, room_filter: str = "", device_filter: str = "local"
    ) -> dict[str, Any]:
        if self._db.closed:
            return {
                "decisions": 0, "deferred": 0, "p50_ms": 0.0, "p95_ms": 0.0,
                "summary_text": "", "top_pauses": [],
            }
        norm_room = normalize_room_filter(room_filter)
        if not norm_room:
            t_dev_where, t_dev_params = self._telemetry_device_clause(device_filter)
            base_where = f"WHERE 1=1{t_dev_where}"
            params: tuple[Any, ...] = t_dev_params
            where = base_where
            if current_model_id:
                where = f"{base_where} AND model_id = ?"
                params = (*t_dev_params, current_model_id)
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
                where = base_where
                params = t_dev_params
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
            deferred = int(agg["deferred"] or 0) if agg is not None else 0
            latency_count = int(agg["latency_count"] or 0) if agg is not None else 0

            pause_where = f"{where} AND "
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
            extra_where, extra_params = _combined_where_clause(norm_room, device_filter, alias="m")
            base_from = (
                "FROM turn_telemetry t "
                "JOIN matches m ON t.session_id = m.session_id AND t.game_id = m.game_id "
                f"WHERE m.archived = 0{extra_where}"
            )
            extra = " AND t.model_id = ?" if current_model_id else ""
            params = (*extra_params, current_model_id) if current_model_id else extra_params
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
                params = extra_params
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

    def export_csv(
        self, destination: Path | str, *, room_filter: str = "", device_filter: str = "local"
    ) -> Path:
        """Export active (non-archived) match history to UTF-8 BOM CSV for spreadsheet analysis."""
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        headers = [
            "ended_at", "started_at", "session_id", "game_id", "model_id", "model_version",
            "room_tag", "room_ticket", "room_base_score", "room_cap",
            "level", "won", "grade_delta", "tier", "my_seat", "my_rank", "partner_rank",
            "first_seat", "first_seat_rel", "finish_ranks",
            "my_bean_delta", "net_bean_delta", "my_double_mult",
            "partner_double_mult", "opp_left_double_mult", "opp_right_double_mult",
            "my_effective_mult", "max_risk_beans",
            "table_double_mults", "table_bean_deltas", "table_settle_flags",
            "grade_multiplier", "table_multiplier", "double_factor", "server_duration_s",
            "play_mode", "autoplay_plays", "autoplay_passes",
            "autoplay_no_double", "autoplay_double", "double_mode",
            "double_decision", "double_reason", "opening_strength",
            "autoplay_pauses", "deferred_turns",
            "my_hosted_actions", "partner_hosted_actions", "opp_hosted_actions",
            "my_team_bombs", "opp_team_bombs", "total_actions", "total_tricks",
            "episode_id", "capture_rel_path", "replay_rel_path", "strategy_snapshot",
            "device_id", "device_name", "imported_from",
        ]
        extra_where, extra_params = _combined_where_clause(room_filter, device_filter)
        cols_sql = ", ".join(headers)
        with self._db.lock:
            rows = [] if self._db.closed else self._db.conn.execute(
                f"""
                SELECT {cols_sql}
                FROM matches
                WHERE archived = 0{extra_where}
                ORDER BY id ASC
                """,
                extra_params,
            ).fetchall()
        with target.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            for row in rows:
                writer.writerow([row[col] for col in headers])
        return target

    def _device_options_locked(
        self, *, active_device: str
    ) -> tuple[list[dict[str, Any]], int, str]:
        if self._db.closed:
            return (
                [{"key": "local", "label": "仅本机", "games": 0, "active": True}],
                0,
                "仅本机",
            )
        counts_row = self._db.conn.execute(
            """
            SELECT
                COUNT(*) AS all_games,
                COALESCE(SUM(CASE WHEN TRIM(imported_from) = '' THEN 1 ELSE 0 END), 0) AS local_games,
                COALESCE(SUM(CASE WHEN TRIM(imported_from) != '' THEN 1 ELSE 0 END), 0) AS imported_games
            FROM matches
            WHERE archived = 0
            """
        ).fetchone()
        all_games = int(counts_row["all_games"] or 0) if counts_row else 0
        local_games = int(counts_row["local_games"] or 0) if counts_row else 0
        imported_games = int(counts_row["imported_games"] or 0) if counts_row else 0

        options: list[dict[str, Any]] = [
            {
                "key": "local",
                "label": "仅本机",
                "games": local_games,
                "active": active_device == "local",
            }
        ]
        active_label = "仅本机"
        if imported_games > 0 or active_device != "local":
            options.append({
                "key": "all",
                "label": "全部设备",
                "games": all_games,
                "active": active_device == "all",
            })
            if active_device == "all":
                active_label = "全部设备"
            remote_rows = self._db.conn.execute(
                """
                SELECT
                    TRIM(device_id) AS dev_id,
                    MAX(CASE WHEN TRIM(device_name) != '' THEN TRIM(device_name) ELSE '' END) AS dev_name,
                    COUNT(*) AS games
                FROM matches
                WHERE archived = 0 AND TRIM(imported_from) != '' AND TRIM(device_id) != ''
                GROUP BY TRIM(device_id)
                ORDER BY games DESC, dev_id ASC
                """
            ).fetchall()
            for r in remote_rows:
                did = str(r["dev_id"] or "")
                dname = str(r["dev_name"] or "") or f"设备-{did[:6]}"
                options.append({
                    "key": did,
                    "label": dname,
                    "games": int(r["games"] or 0),
                    "active": active_device == did,
                })
                if active_device == did:
                    active_label = dname
        return options, imported_games, active_label

    def snapshot(
        self,
        *,
        current_model_id: str = "",
        room_filter: str = "",
        device_filter: str = "local",
    ) -> dict[str, Any]:
        active_model = current_model_id.strip() if isinstance(current_model_id, str) else ""
        norm_filter = normalize_room_filter(room_filter)
        norm_device = normalize_device_filter(device_filter)
        extra_where, extra_params = _combined_where_clause(norm_filter, norm_device)
        dev_where, dev_params = _device_where_clause(norm_device)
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
                device_options = [{"key": "local", "label": "仅本机", "games": 0, "active": True}]
                imported_total_games = 0
                active_device_label = "仅本机"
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
                device_options, imported_total_games, active_device_label = (
                    self._device_options_locked(active_device=norm_device)
                )
                all_games_row = self._db.conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM matches WHERE archived = 0{dev_where}",
                    dev_params,
                ).fetchone()
                unfiltered_total_games = int(all_games_row["cnt"] or 0) if all_games_row else 0

                by_room = self._by_room_locked(active_filter=norm_filter, device_filter=norm_device)
                by_model_room = self._by_model_room_locked(
                    active_model=active_model, device_filter=norm_device
                )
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
                    f"SELECT {_SUMMARY_AGG_COLUMNS} FROM matches WHERE archived = 0{extra_where}",
                    extra_params,
                ).fetchone()
                total_games = int(total_row["games"] or 0) if total_row is not None else 0
                total_streak = self._streak_locked(extra_where, extra_params) if total_games > 0 else 0
                total_summary = self._summary_from_row(total_row, streak=total_streak)

                model_rows = self._db.conn.execute(
                    f"""
                    SELECT
                        CASE WHEN model_id = '' THEN 'unknown' ELSE model_id END AS norm_model_id,
                        {_SUMMARY_AGG_COLUMNS}
                    FROM matches
                    WHERE archived = 0{extra_where}
                    GROUP BY norm_model_id
                    ORDER BY games DESC, norm_model_id ASC
                    """,
                    extra_params,
                ).fetchall()
                by_model = []
                current_model_summary = summarize_counts(games=0, wins=0, grade_sum=0)
                for row in model_rows:
                    mid = str(row["norm_model_id"])
                    m_streak = self._streak_locked(
                        f"{extra_where} AND (CASE WHEN model_id = '' THEN 'unknown' ELSE model_id END) = ?",
                        (*extra_params, mid),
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
                level_extra = f"{extra_where} AND model_id = ?" if filter_model_level else extra_where
                level_params: tuple[Any, ...] = (
                    (*extra_params, active_model) if filter_model_level else extra_params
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

                recent = self._recent_matches_locked(12, room_filter=norm_filter, device_filter=norm_device)
                trend = self._trend_locked(24, room_filter=norm_filter, device_filter=norm_device)
                recent_matches = self._recent_matches_detail_locked(
                    20, room_filter=norm_filter, device_filter=norm_device
                )
                mode_comparison = self._mode_comparison_locked(
                    room_filter=norm_filter, device_filter=norm_device
                )
                double_stats = self._double_stats_locked(
                    room_filter=norm_filter, device_filter=norm_device
                )
                beans_summary = self._beans_summary_locked(
                    room_filter=norm_filter, device_filter=norm_device
                )
                combo_distribution = self._combo_distribution_locked(
                    active_model, room_filter=norm_filter, device_filter=norm_device
                )

            last_result = f"上局：{recent[0]['label']}" if recent else ""
            quick_summary = format_quick_summary(session_summary, total_summary)
            return {
                "session": session_summary,
                "total": total_summary,
                "current_model": current_model_summary,
                "current_model_id": active_model,
                "active_room_filter": norm_filter,
                "active_room_label": "全部场次" if not norm_filter else room_display_label("" if norm_filter == "unknown" else norm_filter),
                "active_device_filter": norm_device,
                "active_device_label": active_device_label,
                "device_options": device_options,
                "imported_total_games": imported_total_games,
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
                "telemetry": self._telemetry_summary_locked(
                    active_model, room_filter=norm_filter, device_filter=norm_device
                ),
                "storage_backend": "sqlite",
                "storage_path": str(self._db.path),
            }
