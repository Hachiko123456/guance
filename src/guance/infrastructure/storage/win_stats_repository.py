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
    evaluate_game_outcome,
    format_quick_summary,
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
    ) -> bool:
        """Persist one completed match if (session_id, game_id) has not been recorded.

        If the match was already persisted on ``ended`` with unresolved ``-1`` ranks
        (for example a ``double_loss`` before ``3008`` settlement arrives), a later
        ``settled`` call backfills the resolved ranks in-place while still returning
        ``False`` so win-rate totals are never double-counted.
        """
        if self._db.closed:
            return False
        play_mode = "autoplay" if item.autoplay_used else "assisted"
        started_value = str(started_at or "").strip() or None
        dbl_count = max(0, int(autoplay_double))
        dbl_mode = str(double_mode or "").strip()[:40]
        dbl_decision = str(double_decision or "").strip()[:40]
        dbl_reason = str(double_reason or "").strip()[:80]
        dbl_strength = None if opening_strength is None else round(float(opening_strength), 4)
        with self._db.lock:
            if self._db.closed:
                return False
            cur = self._db.conn.execute(
                """
                INSERT OR IGNORE INTO matches (
                    session_id, game_id, started_at, ended_at, model_id, model_version,
                    model_sha256, level, room_tag, won, grade_delta, tier,
                    my_seat, my_rank, partner_rank, play_mode, autoplay_used,
                    autoplay_plays, autoplay_passes, autoplay_no_double,
                    autoplay_double, double_mode, double_decision, double_reason,
                    opening_strength, autoplay_pauses, deferred_turns,
                    episode_id, capture_rel_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    str(room_tag or ""),
                    1 if item.won else 0,
                    int(item.grade_delta),
                    item.tier,
                    int(my_seat),
                    int(item.my_rank),
                    int(item.partner_rank),
                    play_mode,
                    1 if item.autoplay_used else 0,
                    max(0, int(autoplay_plays)),
                    max(0, int(autoplay_passes)),
                    max(0, int(autoplay_no_double)),
                    dbl_count,
                    dbl_mode,
                    dbl_decision,
                    dbl_reason,
                    dbl_strength,
                    max(0, int(autoplay_pauses)),
                    max(0, int(deferred_turns)),
                    str(episode_id or ""),
                    str(capture_rel_path or ""),
                ),
            )
            if cur.rowcount <= 0:
                my_r = int(item.my_rank)
                partner_r = int(item.partner_rank)
                if (
                    my_r in (1, 2, 3, 4)
                    or partner_r in (1, 2, 3, 4)
                    or started_value is not None
                    or dbl_count > 0
                    or bool(dbl_decision)
                    or dbl_strength is not None
                ):
                    upd = self._db.conn.execute(
                        """
                        UPDATE matches
                        SET my_rank = CASE WHEN my_rank = -1 AND ? IN (1, 2, 3, 4) THEN ? ELSE my_rank END,
                            partner_rank = CASE WHEN partner_rank = -1 AND ? IN (1, 2, 3, 4) THEN ? ELSE partner_rank END,
                            started_at = CASE WHEN started_at IS NULL AND ? IS NOT NULL THEN ? ELSE started_at END,
                            autoplay_double = CASE WHEN autoplay_double = 0 AND ? > 0 THEN ? ELSE autoplay_double END,
                            double_mode = CASE WHEN double_mode = '' AND ? != '' THEN ? ELSE double_mode END,
                            double_decision = CASE WHEN double_decision = '' AND ? != '' THEN ? ELSE double_decision END,
                            double_reason = CASE WHEN double_reason = '' AND ? != '' THEN ? ELSE double_reason END,
                            opening_strength = CASE WHEN opening_strength IS NULL AND ? IS NOT NULL THEN ? ELSE opening_strength END
                        WHERE session_id = ? AND game_id = ?
                          AND (
                              (my_rank = -1 AND ? IN (1, 2, 3, 4))
                              OR (partner_rank = -1 AND ? IN (1, 2, 3, 4))
                              OR (started_at IS NULL AND ? IS NOT NULL)
                              OR (autoplay_double = 0 AND ? > 0)
                              OR (double_mode = '' AND ? != '')
                              OR (double_decision = '' AND ? != '')
                              OR (double_reason = '' AND ? != '')
                              OR (opening_strength IS NULL AND ? IS NOT NULL)
                          )
                        """,
                        (
                            my_r, my_r,
                            partner_r, partner_r,
                            started_value, started_value,
                            dbl_count, dbl_count,
                            dbl_mode, dbl_mode,
                            dbl_decision, dbl_decision,
                            dbl_reason, dbl_reason,
                            dbl_strength, dbl_strength,
                            item.session_id, item.game_id,
                            my_r, partner_r, started_value,
                            dbl_count, dbl_mode, dbl_decision, dbl_reason, dbl_strength,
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
            room_tag=room_tag,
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
            episode_id=episode_id,
            capture_rel_path=capture_rel_path,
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
                        str(autoplay_action or ""),
                        str(autoplay_pause_reason or ""),
                    ),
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

    def _recent_matches_locked(self, limit: int = 12) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        rows = self._db.conn.execute(
            """
            SELECT game_id, level, won, grade_delta, tier, model_id, autoplay_used, ended_at
            FROM matches
            WHERE archived = 0
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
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

    def _trend_locked(self, limit: int = 24) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        rows = self._db.conn.execute(
            """
            SELECT id, game_id, level, won, grade_delta, tier
            FROM matches
            WHERE archived = 0
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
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

    def _recent_matches_detail_locked(self, limit: int = 20) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
        rows = self._db.conn.execute(
            """
            SELECT game_id, started_at, ended_at, model_id, level, won, grade_delta,
                   tier, my_rank, partner_rank, play_mode, autoplay_used,
                   autoplay_plays, autoplay_passes, autoplay_no_double, autoplay_double,
                   double_mode, double_decision, double_reason, opening_strength,
                   autoplay_pauses, deferred_turns
            FROM matches
            WHERE archived = 0
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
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
            my_r = int(row["my_rank"] if row["my_rank"] is not None else -1)
            partner_r = int(row["partner_rank"] if row["partner_rank"] is not None else -1)
            rank_text = (
                f"{my_r}/{partner_r}"
                if my_r in (1, 2, 3, 4) and partner_r in (1, 2, 3, 4)
                else "—"
            )
            dbl_cnt = int(row["autoplay_double"] or 0)
            dbl_dec = str(row["double_decision"] or "")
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
                "play_mode": str(row["play_mode"] or ("autoplay" if row["autoplay_used"] else "assisted")),
                "autoplay_used": bool(row["autoplay_used"]),
                "autoplay_plays": int(row["autoplay_plays"] or 0),
                "autoplay_passes": int(row["autoplay_passes"] or 0),
                "autoplay_no_double": int(row["autoplay_no_double"] or 0),
                "autoplay_double": dbl_cnt,
                "doubled": bool(dbl_cnt > 0 or dbl_dec == "double_2x"),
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

    def _double_stats_locked(self) -> dict[str, Any]:
        empty = summarize_counts(games=0, wins=0, grade_sum=0)
        if self._db.closed:
            return {
                "doubled": dict(empty),
                "non_doubled": dict(empty),
                "dry_run_would_double": dict(empty),
                "summary_text": "",
            }
        groups = {
            "doubled": (" AND (autoplay_double > 0 OR double_decision = 'double_2x')", ()),
            "non_doubled": (" AND autoplay_double = 0 AND double_decision != 'double_2x'", ()),
            "dry_run_would_double": (" AND double_decision = 'dry_run_would_double'", ()),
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

    def _mode_comparison_locked(self) -> dict[str, Any]:
        empty = summarize_counts(games=0, wins=0, grade_sum=0)
        if self._db.closed:
            return {"autoplay": empty, "assisted": empty}
        result = {"autoplay": dict(empty), "assisted": dict(empty)}
        for mode_key, flag in (("autoplay", 1), ("assisted", 0)):
            row = self._db.conn.execute(
                f"SELECT {_SUMMARY_AGG_COLUMNS} FROM matches WHERE archived = 0 AND autoplay_used = ?",
                (flag,),
            ).fetchone()
            games = int(row["games"] or 0) if row is not None else 0
            streak = self._streak_locked(" AND autoplay_used = ?", (flag,)) if games > 0 else 0
            result[mode_key] = self._summary_from_row(row, streak=streak)
        return result

    def _combo_distribution_locked(self, current_model_id: str) -> list[dict[str, Any]]:
        if self._db.closed:
            return []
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

    def _telemetry_summary_locked(self, current_model_id: str) -> dict[str, Any]:
        if self._db.closed:
            return {
                "decisions": 0, "deferred": 0, "p50_ms": 0.0, "p95_ms": 0.0,
                "summary_text": "", "top_pauses": [],
            }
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
        top_pauses = [
            {"reason": str(row["reason"]), "count": int(row["cnt"])}
            for row in pause_rows
        ]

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

    def export_csv(self, destination: Path | str) -> Path:
        """Export active (non-archived) match history to UTF-8 BOM CSV for spreadsheet analysis."""
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        headers = [
            "ended_at", "session_id", "game_id", "model_id", "model_version",
            "level", "won", "grade_delta", "tier", "my_rank", "partner_rank",
            "play_mode", "autoplay_plays", "autoplay_passes",
            "autoplay_no_double", "autoplay_double", "double_mode",
            "double_decision", "double_reason", "opening_strength",
            "autoplay_pauses", "deferred_turns",
        ]
        with self._db.lock:
            rows = [] if self._db.closed else self._db.conn.execute(
                """
                SELECT ended_at, session_id, game_id, model_id, model_version,
                       level, won, grade_delta, tier, my_rank, partner_rank,
                       play_mode, autoplay_plays, autoplay_passes,
                       autoplay_no_double, autoplay_double, double_mode,
                       double_decision, double_reason, opening_strength,
                       autoplay_pauses, deferred_turns
                FROM matches
                WHERE archived = 0
                ORDER BY id ASC
                """
            ).fetchall()
        with target.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            for row in rows:
                writer.writerow([row[col] for col in headers])
        return target

    def snapshot(self, *, current_model_id: str = "") -> dict[str, Any]:
        active_model = current_model_id.strip() if isinstance(current_model_id, str) else ""
        with self._db.lock:
            session_summary = summarize_records(self._session_ids_in_run)
            if self._db.closed:
                total_summary = summarize_counts(games=0, wins=0, grade_sum=0)
                current_model_summary = summarize_counts(games=0, wins=0, grade_sum=0)
                by_model: list[dict[str, Any]] = []
                by_level: list[dict[str, Any]] = []
                recent: list[dict[str, Any]] = []
            else:
                total_row = self._db.conn.execute(
                    f"SELECT {_SUMMARY_AGG_COLUMNS} FROM matches WHERE archived = 0"
                ).fetchone()
                total_games = int(total_row["games"] or 0) if total_row is not None else 0
                total_streak = self._streak_locked() if total_games > 0 else 0
                total_summary = self._summary_from_row(total_row, streak=total_streak)

                model_rows = self._db.conn.execute(
                    f"""
                    SELECT
                        CASE WHEN model_id = '' THEN 'unknown' ELSE model_id END AS norm_model_id,
                        {_SUMMARY_AGG_COLUMNS}
                    FROM matches
                    WHERE archived = 0
                    GROUP BY norm_model_id
                    ORDER BY games DESC, norm_model_id ASC
                    """
                ).fetchall()
                by_model = []
                current_model_summary = summarize_counts(games=0, wins=0, grade_sum=0)
                for row in model_rows:
                    mid = str(row["norm_model_id"])
                    m_streak = self._streak_locked(
                        " AND (CASE WHEN model_id = '' THEN 'unknown' ELSE model_id END) = ?",
                        (mid,),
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
                level_extra = " AND model_id = ?" if filter_model_level else ""
                level_params: tuple[Any, ...] = (active_model,) if filter_model_level else ()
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

                recent = self._recent_matches_locked(12)
                trend = self._trend_locked(24)
                recent_matches = self._recent_matches_detail_locked(20)
                mode_comparison = self._mode_comparison_locked()
                double_stats = self._double_stats_locked()
                combo_distribution = self._combo_distribution_locked(active_model)

            if self._db.closed:
                trend = []
                recent_matches = []
                mode_comparison = {
                    "autoplay": summarize_counts(games=0, wins=0, grade_sum=0),
                    "assisted": summarize_counts(games=0, wins=0, grade_sum=0),
                }
                double_stats = self._double_stats_locked()
                combo_distribution = []

            last_result = f"上局：{recent[0]['label']}" if recent else ""
            quick_summary = format_quick_summary(session_summary, total_summary)
            return {
                "session": session_summary,
                "total": total_summary,
                "current_model": current_model_summary,
                "current_model_id": active_model,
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
                "telemetry": self._telemetry_summary_locked(active_model),
                "storage_backend": "sqlite",
                "storage_path": str(self._db.path),
            }
