"""Win-rate, turn telemetry, and auto-play event coordination for GuanceController."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any

from guance.domain.win_stats import (
    MatchRecord,
    build_win_stats_snapshot,
    evaluate_game_outcome,
)

_ALLOWED_AUTOPLAY_EVENTS = frozenset({
    "autoplay_enabled",
    "autoplay_disabled",
    "autoplay_action",
    "autoplay_double_decision",
    "autoplay_paused",
    "autoplay_focus_grace",
    "autoplay_focus_recovered",
    "autoplay_window_ref_miss",
    "autoplay_settlement_wait",
    "autoplay_turn_wait",
    "autoplay_incident_snapshot",
})


class InMemoryWinStats:
    """Default in-memory win-rate tracker used when no persistent store is injected."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._all: list[MatchRecord] = []
        self._session: list[MatchRecord] = []
        self._seen: set[tuple[str, str]] = set()

    def record_from_table(
        self,
        table: dict[str, Any],
        *,
        model_id: str = "",
        model_version: str = "",
        autoplay_used: bool = False,
        **_extra: Any,
    ) -> MatchRecord | None:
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
            recorded_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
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
        with self._lock:
            if item.game_key in self._seen:
                return None
            self._seen.add(item.game_key)
            self._all.append(item)
            self._session.append(item)
        return item

    def reset_session(self) -> None:
        with self._lock:
            self._session.clear()

    def clear_all(self) -> None:
        with self._lock:
            self._all.clear()
            self._session.clear()
            self._seen.clear()

    def snapshot(self, *, current_model_id: str = "") -> dict[str, Any]:
        with self._lock:
            return build_win_stats_snapshot(
                self._all, self._session, current_model_id=current_model_id
            )


class StatsTelemetryCoordinator:
    """Coordinate win-rate persistence, turn telemetry, auto-play logs, and CSV export."""

    def __init__(
        self,
        *,
        store: Any,
        viewmodel: Any,
        log: Any,
        exports_dir: Path,
        model_identity_provider: Callable[[], tuple[str, str, str]],
    ) -> None:
        self._store = store
        self._viewmodel = viewmodel
        self._log = log
        self._exports_dir = Path(exports_dir)
        self._model_identity_provider = model_identity_provider
        self._double_lock = threading.RLock()
        self._double_decisions: dict[tuple[str, str], dict[str, Any]] = {}
        self._room_filter = ""
        self._device_filter = "local"
        self._peer_win_stats_sync: Any | None = None

    def attach_peer_win_stats_sync(self, coordinator: Any | None) -> None:
        self._peer_win_stats_sync = coordinator

    @property
    def room_filter(self) -> str:
        return self._room_filter

    @property
    def device_filter(self) -> str:
        return self._device_filter

    def set_room_filter(self, room_tag: str) -> None:
        raw = str(room_tag or "").strip().lower()
        norm = "" if (not raw or raw == "all") else ("unknown" if raw in ("unknown", "unclassified") else raw[:40])
        if norm != self._room_filter:
            self._room_filter = norm
        self.publish()

    def set_device_filter(self, device_key: str) -> None:
        raw = str(device_key or "").strip().lower()
        norm = "local" if (not raw or raw == "local") else ("all" if raw == "all" else raw[:64])
        if norm != self._device_filter:
            self._device_filter = norm
        self.publish()

    @property
    def store(self) -> Any:
        return self._store

    def autoplay_currently_enabled(self) -> bool:
        autoplay = getattr(self._viewmodel, "autoplay", None)
        snap = getattr(autoplay, "snapshot", None)
        return bool(isinstance(snap, dict) and snap.get("enabled") is True)

    def autoplay_counters(self) -> tuple[int, int, int, int]:
        autoplay = getattr(self._viewmodel, "autoplay", None)
        snap = getattr(autoplay, "snapshot", None)
        if not isinstance(snap, dict):
            return (0, 0, 0, 0)
        return (
            int(snap.get("plays", 0) or 0),
            int(snap.get("passes", 0) or 0),
            int(snap.get("no_doubles", 0) or 0),
            int(snap.get("pauses", 0) or 0),
        )

    def autoplay_double_count(self) -> int:
        autoplay = getattr(self._viewmodel, "autoplay", None)
        snap = getattr(autoplay, "snapshot", None)
        if not isinstance(snap, dict):
            return 0
        return int(snap.get("doubles", 0) or 0)

    def double_decision_for_game(self, session_id: str, game_id: str) -> dict[str, Any] | None:
        sid = str(session_id or "").strip()
        gid = str(game_id or "").strip()
        if not sid or not gid:
            return None
        with self._double_lock:
            found = self._double_decisions.get((sid, gid))
            return dict(found) if found is not None else None

    def record_from_table(
        self,
        table: dict[str, Any],
        *,
        started_at: str = "",
        model_id: str,
        model_version: str,
        model_sha256: str,
        room_tag: str = "",
        autoplay_used: bool,
        autoplay_plays: int,
        autoplay_passes: int,
        autoplay_no_double: int,
        autoplay_pauses: int,
        deferred_turns: int,
        autoplay_double: int = 0,
        double_mode: str = "",
        double_decision: str = "",
        double_reason: str = "",
        opening_strength: float | None = None,
        episode_id: str = "",
        capture_rel_path: str = "",
        replay_rel_path: str = "",
        strategy_snapshot: str = "",
    ) -> MatchRecord | None:
        phase = str(table.get("phase", "") or "")
        sid = str(table.get("session_id", "") or "").strip()
        gid = str(table.get("game_id", "") or "").strip()
        cached = self.double_decision_for_game(sid, gid) if (sid and gid) else None
        if cached is not None:
            if not double_mode:
                double_mode = str(cached.get("double_mode", "") or "")
            if not double_decision:
                double_decision = str(cached.get("double_decision", "") or "")
            if not double_reason:
                double_reason = str(cached.get("double_reason", "") or "")
            if opening_strength is None and cached.get("opening_strength") is not None:
                opening_strength = float(cached["opening_strength"])
            if autoplay_double <= 0 and cached.get("clicked_double") is True:
                autoplay_double = 1
        try:
            result = self._store.record_from_table(
                table,
                started_at=started_at,
                model_id=model_id,
                model_version=model_version,
                model_sha256=model_sha256,
                room_tag=room_tag,
                autoplay_used=autoplay_used,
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
                replay_rel_path=replay_rel_path,
                strategy_snapshot=strategy_snapshot,
            )
        except TypeError:
            try:
                result = self._store.record_from_table(
                    table,
                    started_at=started_at,
                    model_id=model_id,
                    model_version=model_version,
                    model_sha256=model_sha256,
                    autoplay_used=autoplay_used,
                    autoplay_plays=autoplay_plays,
                    autoplay_passes=autoplay_passes,
                    autoplay_no_double=autoplay_no_double,
                    autoplay_pauses=autoplay_pauses,
                    deferred_turns=deferred_turns,
                )
            except TypeError:
                result = self._store.record_from_table(
                    table,
                    model_id=model_id,
                    model_version=model_version,
                    autoplay_used=autoplay_used,
                )
        if (
            sid
            and gid
            and phase in {"ended", "settled"}
            and (result is not None or phase == "settled")
            and not getattr(self._viewmodel, "demoMode", False)
        ):
            sync = self._peer_win_stats_sync
            notify_fn = getattr(sync, "notify_local_match_settled", None) if sync is not None else None
            if callable(notify_fn):
                try:
                    notify_fn(sid, gid)
                except Exception:
                    pass
        return result

    def record_autoplay_event(
        self, event: str, payload: Mapping[str, Any] | None = None
    ) -> None:
        safe_event = str(event or "").strip()
        if safe_event not in _ALLOWED_AUTOPLAY_EVENTS:
            return
        raw = payload if isinstance(payload, Mapping) else {}
        safe_fields: dict[str, Any] = {}
        for key in (
            "kind", "layout", "reason", "error", "mode",
            "session_id", "game_id",
            "hand_detail", "snapshot_file", "trigger",
            "double_mode", "double_decision", "double_reason",
            "pause_detail", "fg_exe", "fg_class", "fg_size",
        ):
            val = raw.get(key)
            if isinstance(val, str) and val:
                limit = 160 if key == "pause_detail" else 120
                safe_fields[key] = val[:limit]
        for key in (
            "game_limit", "state_version", "width", "height",
            "visible_cards", "expected_cards",
        ):
            val = raw.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                safe_fields[key] = val
        for key in ("opening_strength",):
            val = raw.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                safe_fields[key] = round(float(val), 4)
        for key in (
            "ok", "auto_no_double", "clicked_double",
            "fg_same_pid", "fg_overlaps_game", "fg_is_zero", "fg_minimized",
            "fg_topmost", "fg_has_title", "fg_owned_by_game",
        ):
            val = raw.get(key)
            if isinstance(val, bool):
                safe_fields[key] = val

        if safe_event == "autoplay_double_decision":
            sid_d = str(safe_fields.get("session_id", "") or "").strip()
            gid_d = str(safe_fields.get("game_id", "") or "").strip()
            if sid_d and gid_d:
                with self._double_lock:
                    if len(self._double_decisions) >= 64 and (sid_d, gid_d) not in self._double_decisions:
                        oldest = next(iter(self._double_decisions))
                        self._double_decisions.pop(oldest, None)
                    self._double_decisions[(sid_d, gid_d)] = {
                        "double_mode": str(safe_fields.get("double_mode", "") or ""),
                        "double_decision": str(safe_fields.get("double_decision", "") or ""),
                        "double_reason": str(safe_fields.get("double_reason", "") or ""),
                        "opening_strength": safe_fields.get("opening_strength"),
                        "clicked_double": bool(safe_fields.get("clicked_double", False)),
                    }

        level = "WARNING" if (
            safe_event in {"autoplay_paused", "autoplay_window_ref_miss"}
            or (safe_event == "autoplay_action" and safe_fields.get("ok") is False)
        ) else "INFO"
        if self._log is not None:
            try:
                self._log.write(safe_event, level=level, **safe_fields)
            except Exception:
                pass

        if getattr(self._viewmodel, "demoMode", False):
            return
        fn = getattr(self._store, "record_turn_telemetry", None)
        if not callable(fn):
            return
        sid = str(safe_fields.get("session_id", "") or "")
        gid = str(safe_fields.get("game_id", "") or "")
        sv = int(safe_fields.get("state_version", 0) or 0)
        if not sid or not gid or sv <= 0:
            return
        action_val = ""
        pause_val = ""
        pause_detail_val = str(safe_fields.get("pause_detail", "") or "")[:240]
        if safe_event == "autoplay_action" and safe_fields.get("ok") is True:
            kind = str(safe_fields.get("kind", "") or "")
            if kind in {"play", "pass"}:
                action_val = kind
        elif safe_event == "autoplay_paused":
            reason = str(safe_fields.get("reason", "") or "")
            if reason and reason != "user_stop":
                pause_val = reason
        if not action_val and not pause_val:
            return
        try:
            fn(
                session_id=sid,
                game_id=gid,
                state_version=sv,
                autoplay_action=action_val,
                autoplay_pause_reason=pause_val,
                pause_detail=pause_detail_val,
            )
        except TypeError:
            try:
                fn(
                    session_id=sid,
                    game_id=gid,
                    state_version=sv,
                    autoplay_action=action_val,
                    autoplay_pause_reason=pause_val,
                )
            except Exception:
                pass
        except Exception:
            pass

    def record_turn_telemetry(
        self,
        *,
        session_id: str,
        game_id: str,
        state_version: int,
        trick: int = 0,
        is_free_lead: bool = False,
        hand_size: int = 0,
        advice_status: str = "ready",
        defer_code: str = "",
        top1_kind: str = "",
        top1_cards: str = "",
        top1_labels: str = "",
        top1_score: float | None = None,
        top1_top2_gap: float | None = None,
        candidates_json: str = "",
        elapsed_ms: float | None = None,
    ) -> None:
        if getattr(self._viewmodel, "demoMode", False):
            return
        fn = getattr(self._store, "record_turn_telemetry", None)
        if not callable(fn):
            return
        model_id, _, _ = self._model_identity_provider()
        try:
            fn(
                session_id=session_id,
                game_id=game_id,
                state_version=state_version,
                trick=trick,
                is_free_lead=is_free_lead,
                hand_size=hand_size,
                model_id=model_id,
                advice_status=advice_status,
                defer_code=defer_code,
                top1_kind=top1_kind,
                top1_cards=top1_cards,
                top1_labels=top1_labels,
                top1_score=top1_score,
                top1_top2_gap=top1_top2_gap,
                candidates_json=candidates_json,
                elapsed_ms=elapsed_ms,
            )
        except TypeError:
            try:
                fn(
                    session_id=session_id,
                    game_id=game_id,
                    state_version=state_version,
                    trick=trick,
                    is_free_lead=is_free_lead,
                    hand_size=hand_size,
                    model_id=model_id,
                    advice_status=advice_status,
                    defer_code=defer_code,
                    top1_kind=top1_kind,
                    top1_score=top1_score,
                    elapsed_ms=elapsed_ms,
                )
            except Exception:
                pass
        except Exception:
            pass

    def upsert_model_metadata(self, metadata: Mapping[str, Any]) -> None:
        if getattr(self._viewmodel, "demoMode", False) or not isinstance(metadata, Mapping):
            return
        fn = getattr(self._store, "upsert_model_metadata", None)
        if not callable(fn):
            return
        model_id = str(metadata.get("model_id") or "").strip()
        if not model_id:
            return
        try:
            fn(
                model_id=model_id,
                provider=str(metadata.get("provider") or ""),
                backend=str(metadata.get("backend") or ""),
                runtime=str(metadata.get("runtime") or ""),
                model_version=str(metadata.get("model_version") or ""),
                training_version=str(metadata.get("training_version") or ""),
                encoding_version=str(metadata.get("encoding_version") or ""),
                algorithm=str(metadata.get("algorithm") or ""),
                architecture=str(metadata.get("architecture") or ""),
                artifact_sha256=str(metadata.get("model_sha256") or metadata.get("artifact_sha256") or ""),
                artifact_bytes=metadata.get("artifact_bytes"),
                classification=str(metadata.get("classification") or ""),
            )
        except Exception:
            pass

    def publish(self) -> None:
        apply_fn = getattr(self._viewmodel, "apply_win_stats", None)
        if self._store is None or not callable(apply_fn):
            return
        model_id, _, _ = self._model_identity_provider()
        try:
            snap = self._store.snapshot(
                current_model_id=model_id,
                room_filter=self._room_filter,
                device_filter=self._device_filter,
            )
        except TypeError:
            try:
                snap = self._store.snapshot(current_model_id=model_id, room_filter=self._room_filter)
            except TypeError:
                snap = self._store.snapshot(current_model_id=model_id)
        apply_fn(snap)

    def reset_session(self) -> None:
        self._store.reset_session()
        self.publish()
        self._log.write("win_stats_session_reset", message="已清零本轮胜率统计")

    def clear_all(self) -> None:
        self._store.clear_all()
        self.publish()
        feedback_fn = getattr(self._viewmodel, "set_win_stats_export_feedback", None)
        if callable(feedback_fn):
            feedback_fn("")
        self._log.write("win_stats_cleared", message="已清空全部历史胜率统计")

    def export_csv(self) -> Path | None:
        export_fn = getattr(self._store, "export_csv", None)
        feedback_fn = getattr(self._viewmodel, "set_win_stats_export_feedback", None)
        if not callable(export_fn):
            if callable(feedback_fn):
                feedback_fn("当前统计存储不支持 CSV 导出")
            return None
        destination = self._exports_dir / f"win-stats-{time.strftime('%Y%m%d-%H%M%S')}.csv"
        try:
            try:
                exported = Path(
                    export_fn(
                        destination,
                        room_filter=self._room_filter,
                        device_filter=self._device_filter,
                    )
                )
            except TypeError:
                try:
                    exported = Path(export_fn(destination, room_filter=self._room_filter))
                except TypeError:
                    exported = Path(export_fn(destination))
        except Exception as exc:
            self._log.write("win_stats_export_failed", level="ERROR", message=type(exc).__name__)
            if callable(feedback_fn):
                feedback_fn("战绩导出失败，请查看诊断日志")
            return None
        self._log.write("win_stats_exported", message="实战战绩已导出为 CSV", path=str(exported))
        self._viewmodel.append_log({
            "level": "INFO",
            "code": "WIN_STATS_EXPORTED",
            "message": f"实战战绩已导出：{exported}",
        })
        if callable(feedback_fn):
            feedback_fn(f"已导出：{exported.name}（位于 exports 目录）")
        return exported


__all__ = ["InMemoryWinStats", "StatsTelemetryCoordinator"]
