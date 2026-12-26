"""Qt-thread bridge connecting accepted DanKS recommendations, window frames, and SendInput auto-play."""
from __future__ import annotations

import inspect
import os
import sys
from collections import Counter
from threading import Condition, Thread
from time import monotonic

from PySide6.QtCore import QObject, Property, Qt, QTimer, Signal, Slot

from guance.application.autoplay import (
    AutoPlayEngine,
    AutoPlayObservation,
    ClickPlan,
    TurnContext,
)
from guance.domain.opening_strength import DEFAULT_DOUBLE_MODE
from guance.domain.cards import RANK_NAMES
from guance.domain.hand_matching import check_candidate, printed_face
from guance.contracts import (
    CanonicalPublicGameView,
    DeclaredFacts,
    decode_canonical_advice,
    validate_advice_for_view,
)
from guance.ports.model import DANKS_PROVIDERS
from guance.ports.vision import ActionButtons, HandReading


_WINDOW_LOSS_REASONS = frozenset({"waiting_window", "unavailable_window", "ambiguous_window"})
TRANSIENT_BLUR_GRACE_SECONDS = 0.45
FOCUS_RECOVERY_COOLDOWN_SECONDS = 600.0
FOCUS_RECOVERY_IDLE_FALLBACK_SECONDS = 10.0
FOCUS_RECOVERY_SETTLE_SECONDS = 0.15
FOCUS_RECOVERY_PARK_DRIFT_PX = 12
_TRANSIENT_SHELL_EXES = frozenset({
    "textinputhost.exe",
    "searchhost.exe",
    "shellexperiencehost.exe",
})
_TRANSIENT_TASKBAR_CLASSES = frozenset({
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
})


def _default_describe_foreground(fg_hwnd: int, *, game_hwnd: int = 0) -> dict[str, object]:
    from guance.infrastructure.windows.mouse_input import describe_foreground_window

    return describe_foreground_window(fg_hwnd, game_hwnd=game_hwnd)


def _default_point_hits_game(point: tuple[int, int], game_hwnd: int) -> bool:
    from guance.infrastructure.windows.mouse_input import point_hits_window

    return point_hits_window(point, game_hwnd)


def _default_system_tick_ms() -> int | None:
    from guance.infrastructure.windows.mouse_input import system_tick_ms

    return system_tick_ms()


def _is_transient_foreground_blur(fg_hwnd: int, fg_info: dict[str, object]) -> bool:
    """Allow brief passive grace ONLY for fg==0, non-overlapping input/shell overlays, or taskbar click."""
    if bool(fg_info.get("fg_minimized", False)):
        return False
    if fg_hwnd <= 0 or bool(fg_info.get("fg_is_zero", False)):
        return True
    exe = str(fg_info.get("fg_exe") or "").strip().lower()
    cls = str(fg_info.get("fg_class") or "").strip()
    if exe in _TRANSIENT_SHELL_EXES and not bool(fg_info.get("fg_overlaps_game", False)):
        return True
    if exe == "explorer.exe" and cls in _TRANSIENT_TASKBAR_CLASSES and not bool(fg_info.get("fg_overlaps_game", False)):
        return True
    return False


def _is_recoverable_wechat_host_blur(fg_info: dict[str, object]) -> bool:
    """Gate 1 & Gate 3: strict WeChatAppEx Chrome_WidgetWin_0 non-topmost whitelist."""
    if bool(fg_info.get("fg_minimized", False)) or bool(fg_info.get("fg_is_zero", False)):
        return False
    if bool(fg_info.get("fg_topmost", False)):
        return False
    exe = str(fg_info.get("fg_exe") or "").strip().lower()
    cls = str(fg_info.get("fg_class") or "").strip()
    return exe == "wechatappex.exe" and cls == "Chrome_WidgetWin_0"


def _fg_event_fields(fg_info: dict[str, object]) -> dict[str, object]:
    fields: dict[str, object] = {}
    summary = str(fg_info.get("summary") or "").strip()
    if summary:
        fields["pause_detail"] = summary[:160]
    for skey in ("fg_exe", "fg_class", "fg_size"):
        val = str(fg_info.get(skey) or "").strip()
        if val:
            fields[skey] = val[:64]
    for bkey in (
        "fg_same_pid",
        "fg_overlaps_game",
        "fg_is_zero",
        "fg_minimized",
        "fg_topmost",
        "fg_has_title",
        "fg_owned_by_game",
    ):
        if bkey in fg_info:
            fields[bkey] = bool(fg_info.get(bkey))
    return fields


def _foreground_hwnd() -> int:
    if sys.platform != "win32":
        return 0
    import win32gui

    return int(win32gui.GetForegroundWindow() or 0)


def _is_own_process_window(hwnd: int) -> bool:
    if sys.platform != "win32" or not isinstance(hwnd, int) or hwnd <= 0:
        return False
    try:
        import win32process

        _tid, pid = win32process.GetWindowThreadProcessId(hwnd)
        return int(pid) == os.getpid()
    except Exception:
        return False


def _refocus_window(hwnd: int) -> bool:
    """Hand foreground focus from Guance back to the verified live game window."""
    if sys.platform != "win32" or not isinstance(hwnd, int) or hwnd <= 0:
        return False
    try:
        import win32gui

        if not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
            return False
        try:
            win32gui.BringWindowToTop(hwnd)
        except Exception:
            pass
        win32gui.SetForegroundWindow(hwnd)
        return int(win32gui.GetForegroundWindow() or 0) == hwnd
    except Exception:
        return False


def _physical_cursor_pos() -> tuple[int, int] | None:
    if sys.platform != "win32":
        return None
    try:
        from guance.infrastructure.windows.mouse_input import dpi_aware_v2, get_cursor_pos

        with dpi_aware_v2():
            return get_cursor_pos()
    except Exception:
        return None


def _format_candidate_label(candidate) -> str:
    if candidate.kind == "pass" or not candidate.cards:
        return "不出"
    faces = " ".join(printed_face(code) for code in candidate.cards[:6])
    suffix = "…" if len(candidate.cards) > 6 else ""
    return f"出牌 {faces}{suffix}"


def _diagnose_hand_changed(reading: HandReading, view: CanonicalPublicGameView) -> str:
    """Return a privacy-safe diagnostic code explaining selection:hand_changed (no card faces)."""
    if not reading.readable:
        return ""
    level_rank = RANK_NAMES.get(view.level, str(view.level))
    if any(
        c.printed.endswith("H") and (c.face.endswith("*") != (c.printed[:-1] == level_rank))
        for c in reading.cards
    ):
        return "wild_mismatch"
    vis = [c.printed for c in reading.cards]
    exp = [printed_face(code) for code in view.hand]
    if len(vis) != len(exp):
        return f"count(vis={len(vis)},exp={len(exp)})"
    vis_c = Counter(vis)
    exp_c = Counter(exp)
    delta = sum((vis_c - exp_c).values())
    rank_only = lambda face: face if face in ("BJ", "RJ") else face[:-1]
    suit_only = int(Counter(rank_only(f) for f in vis) == Counter(rank_only(f) for f in exp))
    return f"face_diff(delta={delta},suit_only={suit_only})"


def _default_hand_diagnoser(rgb) -> str:
    from guance.infrastructure.vision.hand import diagnose_hand_failure

    return diagnose_hand_failure(rgb)


def _default_settlement_diagnoser(rgb, *, require_clock: bool = False, cursor_pos=None) -> str:
    from guance.infrastructure.vision.rematch import diagnose_settlement_unverified

    return diagnose_settlement_unverified(rgb, require_clock=require_clock, cursor_pos=cursor_pos)


def _retain_watch_frame(rgb):
    if rgb.flags.c_contiguous and not rgb.flags.writeable:
        return rgb
    return rgb.copy()


class AutoPlaySession(QObject):
    changed = Signal()
    _seatConfirmRequested = Signal(str, int, bool)

    def __init__(
        self,
        vm,
        source,
        engine: AutoPlayEngine,
        hand_reader,
        button_detector,
        window_ref,
        click_fn,
        *,
        settlement_detector=None,
        hotkey_poll=None,
        foreground_fn=_foreground_hwnd,
        own_window_fn=_is_own_process_window,
        refocus_fn=_refocus_window,
        describe_foreground_fn=_default_describe_foreground,
        unattended_check_fn=None,
        point_hits_game_fn=_default_point_hits_game,
        point_occlusion_fn=None,
        input_tick_fn=_default_system_tick_ms,
        clock_fn=monotonic,
        cursor_pos_fn=_physical_cursor_pos,
        hand_diagnoser=None,
        settlement_diagnoser=None,
        incident_store=None,
        event_callback=None,
    ) -> None:
        super().__init__(vm)
        self._vm = vm
        self._source = source
        self._engine = engine
        self._hand_reader = hand_reader
        self._button_detector = button_detector
        self._settlement_detector = settlement_detector
        self._hand_diagnoser = hand_diagnoser if hand_diagnoser is not None else _default_hand_diagnoser
        self._settlement_diagnoser = (
            settlement_diagnoser if settlement_diagnoser is not None else _default_settlement_diagnoser
        )
        self._window_ref = window_ref
        self._click_fn = click_fn
        self._click_supports_park_pos = False
        self._click_supports_abort_on_mouse_move = False
        try:
            params = inspect.signature(click_fn).parameters
            has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            self._click_supports_park_pos = "park_pos" in params or has_varkw
            self._click_supports_abort_on_mouse_move = (
                "abort_on_mouse_move" in params or has_varkw
            )
        except (TypeError, ValueError):
            self._click_supports_park_pos = False
            self._click_supports_abort_on_mouse_move = False
        self._hotkey_poll = hotkey_poll
        self._foreground_fn = foreground_fn
        self._own_window_fn = own_window_fn
        self._refocus_fn = refocus_fn
        self._describe_foreground_fn = describe_foreground_fn
        self._unattended_check_fn = unattended_check_fn
        self._point_hits_game_fn = point_hits_game_fn
        self._point_occlusion_fn = point_occlusion_fn
        self._input_tick_fn = input_tick_fn
        self._clock_fn = clock_fn
        self._cursor_pos_fn = cursor_pos_fn
        self._incident_store = incident_store
        self._event_callback = event_callback

        self._gate = Condition()
        self._closed = False
        self._running = False
        self._pending_arm_after_capture = False
        self._awaiting_initial_foreground = False
        self._last_game_hwnd = 0
        self._last_park_pos: tuple[int, int] | None = None
        self._last_own_input_tick: int | None = None
        self._focus_recovered_games: set[tuple[str, str]] = set()
        self._last_focus_recovery_at = 0.0
        self._transient_blur_since = 0.0
        self._transient_blur_info: dict[str, object] = {}
        self._last_pause_fg_info: dict[str, object] = {}
        self._last_pause_turn_key: tuple[str, str, int] | None = None
        self._last_ref_miss_at = 0.0
        self._last_settlement_diag_at = 0.0
        self._last_turn_wait_diag_at = 0.0
        self._blade_auto_stop_armed_seq = -1
        self._last_turn_wait_key: tuple[str, str, int] | None = None
        self._turn_wait_started_key: tuple[str, str, int] | None = None
        self._turn_wait_started_at = 0.0
        self._turn_wait_snapped_key: tuple[str, str, int] | None = None
        self._settlement_wait_started_game = ""
        self._settlement_wait_started_at = 0.0
        self._settlement_wait_snapped_game = ""
        self._last_rematch_watch_frame = None
        self._last_ack_watch_frame = None
        self._last_logged_pause_count = 0
        self._sync_error_paused = False
        self._last_known_game: tuple[str, str] = ("", "")
        self._next = None
        self._active_view: CanonicalPublicGameView | None = None
        self._active_candidate = None
        self._applied_source = None
        self._bound_rematch = None
        self._state: dict[str, object] = {}

        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._poll)

        source.captured.connect(self._capture)
        if hasattr(source, "waiting"):
            source.waiting.connect(self._on_source_waiting)
        if hasattr(source, "add_demand_predicate"):
            source.add_demand_predicate(self.needs_frames)
        vm.statusChanged.connect(self.sync)
        vm.tableChanged.connect(self.sync)
        vm.adviceChanged.connect(self.sync)
        vm.observationChanged.connect(self.sync)
        if hasattr(vm, "partnerHandChanged"):
            vm.partnerHandChanged.connect(self.sync)
        if hasattr(vm, "bladeHealthChanged"):
            vm.bladeHealthChanged.connect(self._sync_blade_fuse_guard)
        if hasattr(vm, "rematchChanged"):
            vm.rematchChanged.connect(self._bind_rematch)
        if hasattr(vm, "request_visual_turn_seat_confirm"):
            self._seatConfirmRequested.connect(
                vm.request_visual_turn_seat_confirm,
                Qt.ConnectionType.QueuedConnection,
            )
        self._enforce_unified_autoplay_preset()
        self._bind_rematch()

        self._worker = Thread(target=self._work, name="Guance autoplay worker", daemon=True)
        self._worker.start()
        self.sync()
        self._publish()
        self._timer.start()

    def _enforce_unified_autoplay_preset(self) -> None:
        """Lock AutoPlay to the unified preset: continuous play + selective 2x + auto captain."""
        self._engine.set_continue_mode("continuous", 0)
        self._engine.set_double_mode("selective_2x")
        if hasattr(self._engine, "set_team_settlement_role"):
            self._engine.set_team_settlement_role("auto")

    @Property("QVariantMap", notify=changed)
    def snapshot(self) -> dict[str, object]:
        return dict(self._state)

    @Slot()
    def _bind_rematch(self) -> None:
        rematch = getattr(self._vm, "rematch", None)
        if rematch is self._bound_rematch:
            return
        if self._bound_rematch is not None:
            try:
                self._bound_rematch.changed.disconnect(self._sync_rematch_conflict)
            except (RuntimeError, TypeError):
                pass
        self._bound_rematch = rematch
        if rematch is not None and hasattr(rematch, "changed"):
            rematch.changed.connect(self._sync_rematch_conflict)
        self._sync_rematch_conflict()

    @Slot()
    def _sync_rematch_conflict(self) -> None:
        rematch = getattr(self._vm, "rematch", None)
        snap = getattr(rematch, "snapshot", None)
        active = bool(isinstance(snap, dict) and snap.get("enabled") is True)
        self._engine.set_external_rematch_active(active)
        self._publish()

    def _emit_event(self, event: str, **fields: object) -> None:
        cb = self._event_callback
        if not callable(cb):
            return
        try:
            cb(event, fields)
        except Exception:
            pass

    @Slot(bool)
    def set_enabled(self, enabled: bool) -> None:
        if self._closed or self._vm.demoMode:
            return
        self._pending_arm_after_capture = False
        if enabled:
            self._enforce_unified_autoplay_preset()
        self._sync_rematch_conflict()
        if enabled and self._hotkey_poll is not None:
            # Drain any prior F9 tap before arming so an old keypress does not immediately stop it.
            self._hotkey_poll()
        self._engine.set_enabled(bool(enabled))
        snap = self._engine.snapshot()
        with self._gate:
            self._awaiting_initial_foreground = bool(snap.get("enabled") is True)
            self._transient_blur_since = 0.0
            self._transient_blur_info = {}
            self._last_pause_fg_info = {}
            self._last_pause_turn_key = None
            self._next = None
            self._last_rematch_watch_frame = None
            self._last_ack_watch_frame = None
        if enabled and snap.get("enabled") is True:
            bh_now = getattr(self._vm, "bladeHealth", None)
            if isinstance(bh_now, dict):
                self._blade_auto_stop_armed_seq = int(bh_now.get("alert_seq", 0) or 0)
            self._turn_wait_started_key = None
            self._turn_wait_started_at = 0.0
            self._turn_wait_snapped_key = None
            self._settlement_wait_started_game = ""
            self._settlement_wait_started_at = 0.0
            self._settlement_wait_snapped_game = ""
            self._emit_event(
                "autoplay_enabled",
                mode=str(snap.get("continue_mode", "single")),
                game_limit=int(snap.get("game_limit", 0) or 0),
                auto_no_double=bool(snap.get("auto_no_double", True)),
                double_mode=str(snap.get("double_mode", DEFAULT_DOUBLE_MODE)),
            )
            self._return_focus_to_game()
        elif not enabled:
            self._emit_event("autoplay_disabled")
        self.sync()
        self._publish()

    @Slot(str)
    def _on_source_waiting(self, reason: str) -> None:
        if self._closed or not self._running or reason not in _WINDOW_LOSS_REASONS:
            return
        if self._engine.snapshot().get("enabled") is not True:
            return
        detail = (
            "检测到多个大掼蛋窗口，已暂停自动出牌"
            if reason == "ambiguous_window"
            else "大掼蛋窗口已关闭或最小化，已暂停自动出牌"
        )
        self._engine.pause("window_lost", detail)
        with self._gate:
            self._awaiting_initial_foreground = False
            self._transient_blur_since = 0.0
            self._transient_blur_info = {}
            self._last_game_hwnd = 0
            self._next = None
            self._last_rematch_watch_frame = None
            self._last_ack_watch_frame = None
        self._publish()

    def _return_focus_to_game(self) -> bool:
        """If Guance itself currently holds foreground focus, hand it back to the live game window."""
        if self._refocus_fn is None:
            return False
        fg = self._foreground_fn()
        if not self._own_window_fn(fg):
            return False
        with self._gate:
            target_hwnd = self._last_game_hwnd
        if target_hwnd <= 0:
            source_hwnd = getattr(self._source, "current_hwnd", 0)
            if isinstance(source_hwnd, int) and source_hwnd > 0:
                target_hwnd = source_hwnd
        if target_hwnd <= 0 or target_hwnd == fg:
            return False
        try:
            ok = bool(self._refocus_fn(target_hwnd))
        except Exception:
            ok = False
        if ok and self._foreground_fn() == target_hwnd:
            with self._gate:
                self._awaiting_initial_foreground = False
            self._engine.set_waiting_foreground(False)
        return ok

    @Slot(result=bool)
    def arm_after_capture(self) -> bool:
        """Queue a one-shot auto-play arm once capture startup finishes (or arm immediately if running)."""
        if self._closed or self._vm.demoMode:
            return False
        self._enforce_unified_autoplay_preset()
        self._sync_rematch_conflict()
        if self._running:
            self.set_enabled(True)
            return bool(self._state.get("enabled") is True)
        rematch = getattr(self._vm, "rematch", None)
        rematch_snap = getattr(rematch, "snapshot", None)
        ext_rematch = bool(isinstance(rematch_snap, dict) and rematch_snap.get("enabled") is True)
        if ext_rematch and str(self._engine.snapshot().get("continue_mode", "single")) != "single":
            self._pending_arm_after_capture = False
            self._engine.pause("rematch_conflict")
            self._publish()
            return False
        if self._hotkey_poll is not None:
            self._hotkey_poll()
        self._pending_arm_after_capture = True
        self._publish()
        return True

    @Slot()
    def cancel_pending_arm(self) -> None:
        """Clear any pending auto-play arm (e.g., consent dialog cancelled or start aborted)."""
        if self._pending_arm_after_capture:
            self._pending_arm_after_capture = False
            self._publish()

    @Slot()
    def toggle(self) -> None:
        if self._closed or self._vm.demoMode:
            return
        if self._pending_arm_after_capture:
            self._pending_arm_after_capture = False
            self._publish()
            return
        if not bool(self._state.get("enabled")):
            self.set_enabled(True)
            return
        deferred = self._engine.request_stop()
        if deferred:
            with self._gate:
                self._awaiting_initial_foreground = True
            self._emit_event("autoplay_stop_after_game")
            self._return_focus_to_game()
        else:
            with self._gate:
                self._awaiting_initial_foreground = False
                self._next = None
                self._last_rematch_watch_frame = None
                self._last_ack_watch_frame = None
            self._emit_event("autoplay_disabled")
        self.sync()
        self._publish()

    @Slot()
    def stop_immediately(self) -> None:
        self.set_enabled(False)

    @Slot(bool)
    def set_auto_no_double(self, enabled: bool) -> None:
        if self._closed:
            return
        self._engine.set_auto_no_double(bool(enabled))
        self._publish()

    @Slot(str)
    def set_double_mode(self, mode: str) -> None:
        if self._closed:
            return
        self._engine.set_double_mode(str(mode))
        self._publish()

    @Slot(str, int)
    def set_continue_mode(self, mode: str, game_limit: int = 0) -> None:
        if self._closed:
            return
        self._engine.set_continue_mode(str(mode), int(game_limit))
        self._publish()

    @Slot(str)
    def set_team_settlement_role(self, role: str) -> None:
        if self._closed:
            return
        self._engine.set_team_settlement_role(str(role))
        self._publish()

    @Slot()
    def emergency_stop(self) -> None:
        if self._closed:
            return
        self._pending_arm_after_capture = False
        self._engine.pause("hotkey_stop")
        with self._gate:
            self._awaiting_initial_foreground = False
            self._transient_blur_since = 0.0
            self._transient_blur_info = {}
            self._last_pause_fg_info = {}
            self._last_pause_turn_key = None
            self._next = None
            self._last_rematch_watch_frame = None
            self._last_ack_watch_frame = None
        self._publish()

    def _safe_describe_foreground(self, fg: int, game_hwnd: int) -> dict[str, object]:
        raw: object = None
        fn = self._describe_foreground_fn
        if callable(fn):
            try:
                raw = fn(fg, game_hwnd=game_hwnd)
            except TypeError:
                try:
                    raw = fn(fg)
                except Exception:
                    raw = None
            except Exception:
                raw = None
        if isinstance(raw, dict):
            fg_is_zero = bool(raw.get("fg_is_zero", fg <= 0))
            fg_exe = str(raw.get("fg_exe") or "").strip()[:64]
            fg_class = str(raw.get("fg_class") or "").strip()[:64]
            fg_size = str(raw.get("fg_size") or "").strip()[:32]
            fg_same_pid = bool(raw.get("fg_same_pid", False))
            fg_overlaps_game = bool(raw.get("fg_overlaps_game", False))
            fg_minimized = bool(raw.get("fg_minimized", False))
            fg_topmost = bool(raw.get("fg_topmost", False))
            fg_has_title = bool(raw.get("fg_has_title", False))
            fg_owned_by_game = bool(raw.get("fg_owned_by_game", False))
            summary = str(raw.get("summary") or "").strip()[:160]
        else:
            fg_is_zero = fg <= 0
            fg_exe = ""
            fg_class = ""
            fg_size = ""
            fg_same_pid = False
            fg_overlaps_game = False
            fg_minimized = False
            fg_topmost = False
            fg_has_title = False
            fg_owned_by_game = False
            summary = ""
        if not summary:
            if fg_minimized:
                summary = "游戏窗口已最小化"
            elif fg_is_zero:
                summary = "fg=0(无前台窗口)"
            else:
                parts = [f"fg={fg_exe}" if fg_exe else "fg=unknown"]
                if fg_class:
                    parts.append(f"cls={fg_class}")
                if fg_size:
                    parts.append(f"sz={fg_size}")
                if fg_topmost:
                    parts.append("topmost")
                if fg_owned_by_game:
                    parts.append("owned")
                if fg_same_pid:
                    parts.append("same_pid")
                if fg_overlaps_game:
                    parts.append("overlap")
                summary = "|".join(parts)[:140]
        return {
            "fg_is_zero": fg_is_zero,
            "fg_exe": fg_exe,
            "fg_class": fg_class,
            "fg_size": fg_size,
            "fg_same_pid": fg_same_pid,
            "fg_overlaps_game": fg_overlaps_game,
            "fg_minimized": fg_minimized,
            "fg_topmost": fg_topmost,
            "fg_has_title": fg_has_title,
            "fg_owned_by_game": fg_owned_by_game,
            "summary": summary,
        }

    def _is_unattended_for_recovery(self) -> bool:
        """Gate 2: fail-closed proof that no human moved mouse or pressed keys."""
        if self._unattended_check_fn is not None:
            try:
                return bool(self._unattended_check_fn())
            except Exception:
                return False
        if sys.platform != "win32":
            return False
        try:
            from guance.infrastructure.windows import mouse_input

            if mouse_input.check_user_interrupt(None):
                return False
            with self._gate:
                last_park = self._last_park_pos
                last_own_tick = self._last_own_input_tick
            if last_park is not None:
                cur_pos = self._cursor_pos_fn() if self._cursor_pos_fn is not None else None
                if cur_pos is None:
                    return False
                if (
                    max(abs(int(cur_pos[0]) - last_park[0]), abs(int(cur_pos[1]) - last_park[1]))
                    > FOCUS_RECOVERY_PARK_DRIFT_PX
                ):
                    return False
            if last_own_tick is not None:
                touched = mouse_input.human_input_since_tick(last_own_tick, grace_ms=400)
                if touched is not False:
                    return False
            else:
                idle_s = mouse_input.last_input_idle_seconds()
                if idle_s is None or idle_s < FOCUS_RECOVERY_IDLE_FALLBACK_SECONDS:
                    return False
            return True
        except Exception:
            return False

    def _try_recover_wechat_host_focus(
        self,
        plan: ClickPlan,
        hwnd: int,
        fg_info: dict[str, object],
        *,
        layout: str,
    ) -> bool:
        """Attempt 6-gate safe refocus ONLY for unattended WeChatAppEx sibling focus steal."""
        # Gate 1 & Gate 3: strict WeChatAppEx Chrome_WidgetWin_0 non-topmost whitelist
        if not _is_recoverable_wechat_host_blur(fg_info):
            return False
        if self._refocus_fn is None or not plan.points:
            return False
        # Gate 4: anti-loop circuit breaker (max 1/game and max 1 per 10 minutes)
        game_key = (str(plan.turn_key[0]), str(plan.turn_key[1]))
        now_t = self._clock_fn()
        with self._gate:
            if game_key in self._focus_recovered_games:
                return False
            if (
                self._last_focus_recovery_at > 0.0
                and now_t - self._last_focus_recovery_at < FOCUS_RECOVERY_COOLDOWN_SECONDS
            ):
                return False
        # Gate 2: unattended physical-input proof (never fight human mouse/keyboard)
        if not self._is_unattended_for_recovery():
            return False
        # Gate 5: safe focus handback + topmost WindowFromPoint hit verification
        try:
            ok = bool(self._refocus_fn(hwnd))
        except Exception:
            return False
        if not ok or self._foreground_fn() != hwnd:
            return False
        hit_fn = self._point_hits_game_fn
        if not callable(hit_fn):
            return False
        try:
            for pt in plan.points:
                if not bool(hit_fn(pt, hwnd)):
                    return False
        except Exception:
            return False
        # Gate 6: drop stale frames, roll back unattempted plan, require fresh visual verification
        with self._gate:
            if len(self._focus_recovered_games) >= 128:
                self._focus_recovered_games.clear()
            self._focus_recovered_games.add(game_key)
            self._last_focus_recovery_at = now_t
            self._transient_blur_since = 0.0
            self._transient_blur_info = {}
            self._next = None
        self._engine.defer_plan_for_refocus(plan, settle_seconds=FOCUS_RECOVERY_SETTLE_SECONDS)
        self._emit_event(
            "autoplay_focus_recovered",
            kind=plan.kind,
            layout=layout,
            session_id=plan.turn_key[0],
            game_id=plan.turn_key[1],
            state_version=plan.turn_key[2],
            **_fg_event_fields(fg_info),
        )
        return True

    @Slot()
    def _poll(self) -> None:
        if self._closed:
            return
        if self._pending_arm_after_capture and self._hotkey_poll is not None:
            if self._hotkey_poll():
                self._pending_arm_after_capture = False
                self._publish()
                return
        if self._state.get("enabled") and self._hotkey_poll is not None:
            if self._hotkey_poll():
                self._engine.pause("hotkey_stop")
                with self._gate:
                    self._awaiting_initial_foreground = False
                    self._transient_blur_since = 0.0
                    self._transient_blur_info = {}
                    self._next = None
        if self._state.get("enabled"):
            with self._gate:
                blur_since = self._transient_blur_since
                blur_info = dict(self._transient_blur_info)
                target_hwnd = self._last_game_hwnd
            if blur_since > 0.0 and target_hwnd > 0:
                fg = self._foreground_fn()
                if fg == target_hwnd:
                    with self._gate:
                        self._transient_blur_since = 0.0
                        self._transient_blur_info = {}
                    self._emit_event(
                        "autoplay_focus_grace",
                        reason="recovered",
                        **_fg_event_fields(blur_info),
                    )
                    self._engine.set_waiting_foreground(False)
                elif self._own_window_fn(fg):
                    with self._gate:
                        self._transient_blur_since = 0.0
                        self._transient_blur_info = {}
                elif self._clock_fn() - blur_since >= TRANSIENT_BLUR_GRACE_SECONDS:
                    fg_info = self._safe_describe_foreground(fg, target_hwnd)
                    with self._gate:
                        self._transient_blur_since = 0.0
                        self._transient_blur_info = {}
                        self._last_pause_fg_info = fg_info
                    self._engine.pause(
                        "window_not_foreground",
                        detail=str(fg_info.get("summary") or ""),
                    )
        self._engine.tick()
        self._publish()

    def _publish(self) -> None:
        current = self._engine.snapshot()
        current["pending_arm"] = bool(self._pending_arm_after_capture and not self._running)
        if current["pending_arm"]:
            current["message"] = "正在启动采集，就绪后自动开启自动出牌…"
        pauses = int(current.get("pauses", 0) or 0)
        if pauses > self._last_logged_pause_count:
            self._last_logged_pause_count = pauses
            with self._gate:
                self._awaiting_initial_foreground = False
                self._transient_blur_since = 0.0
                self._transient_blur_info = {}
                fg_info = dict(self._last_pause_fg_info)
                self._last_pause_fg_info = {}
                pause_tk = self._last_pause_turn_key
                self._last_pause_turn_key = None
                view = self._active_view
                watch_frame = self._last_rematch_watch_frame
                self._last_rematch_watch_frame = None
                ack_frame = self._last_ack_watch_frame
                self._last_ack_watch_frame = None
            session_id = view.session_id if view is not None else ""
            game_id = view.game_id if view is not None else ""
            state_version = int(view.state_version) if view is not None else 0
            if pause_tk is not None:
                if not session_id and pause_tk[0]:
                    session_id = str(pause_tk[0])
                if not game_id and pause_tk[1]:
                    game_id = str(pause_tk[1])
                if state_version <= 0 and int(pause_tk[2]) > 0:
                    state_version = int(pause_tk[2])
            if not game_id:
                sid, gid, _ph, _hl = self._vm.autoplay_game_state()
                session_id = session_id or sid
                game_id = gid
            if not game_id:
                last_sid, last_gid = self._last_known_game
                session_id = session_id or last_sid
                game_id = last_gid
            pause_reason = str(current.get("last_pause_reason", "") or "paused")
            if pause_reason == "rematch_timeout" and watch_frame is not None:
                w_rgb, w_size, w_gid = watch_frame
                self._capture_incident(
                    w_rgb,
                    trigger="pause_rematch_timeout",
                    reason="rematch_timeout",
                    game_id=w_gid or game_id,
                    state_version=-2,
                    size=w_size,
                )
            elif pause_reason == "ack_timeout" and ack_frame is not None:
                a_rgb, a_size, a_gid, a_sv = ack_frame
                self._capture_incident(
                    a_rgb,
                    trigger="pause_ack_timeout",
                    reason="ack_timeout",
                    game_id=a_gid or game_id,
                    state_version=a_sv if a_gid else state_version,
                    size=a_size,
                )
            pause_event_fields: dict[str, object] = {
                "reason": pause_reason,
                "session_id": session_id,
                "game_id": game_id,
                "state_version": state_version,
            }
            if pause_reason in {"window_not_foreground", "guard_closed"} and fg_info:
                pause_event_fields.update(_fg_event_fields(fg_info))
            pause_detail = str(current.get("last_pause_detail") or "").strip()
            if pause_detail and "pause_detail" not in pause_event_fields:
                pause_event_fields["pause_detail"] = pause_detail[:160]
            self._emit_event("autoplay_paused", **pause_event_fields)
        if current != self._state:
            self._state = current
            self.changed.emit()

    @Slot()
    def sync(self) -> None:
        if self._closed:
            return
        vm = self._vm
        active = bool(
            vm.running
            and not vm.demoMode
            and vm.phase not in {"idle", "preparing", "starting", "stopping", "stopped", "error"}
        )
        if self._running != active:
            self._running = active
            self._engine.set_running(active)
            if not active:
                if self._pending_arm_after_capture and (
                    vm.demoMode or vm.phase in {"error", "stopped", "stopping"}
                ):
                    self._pending_arm_after_capture = False
                with self._gate:
                    self._awaiting_initial_foreground = False
                    self._transient_blur_since = 0.0
                    self._transient_blur_info = {}
                    self._last_pause_fg_info = {}
                    self._last_pause_turn_key = None
                    self._last_park_pos = None
                    self._last_own_input_tick = None
                    self._focus_recovered_games.clear()
                    self._last_focus_recovery_at = 0.0
                    self._last_game_hwnd = 0
                    self._next = None
                    self._last_rematch_watch_frame = None
                    self._last_ack_watch_frame = None
                    self._active_view = None
                    self._active_candidate = None
                    self._applied_source = None
                self._turn_wait_started_key = None
                self._turn_wait_started_at = 0.0
                self._turn_wait_snapped_key = None
                self._settlement_wait_started_game = ""
                self._settlement_wait_started_at = 0.0
                self._settlement_wait_snapped_game = ""
                self._sync_error_paused = False
                self._publish()
                return
            if self._pending_arm_after_capture:
                self._pending_arm_after_capture = False
                self.set_enabled(True)
                return
        elif not active and self._pending_arm_after_capture:
            if vm.demoMode or vm.phase in {"error", "stopped", "stopping"}:
                self._pending_arm_after_capture = False
                self._publish()

        if active:
            if vm.phase == "game_paused":
                with self._gate:
                    self._awaiting_initial_foreground = False
                    self._next = None
                    self._last_rematch_watch_frame = None
                    self._last_ack_watch_frame = None
                    self._active_view = None
                    self._active_candidate = None
                    self._applied_source = None
                self._engine.set_turn(None)
                if self._engine.snapshot().get("enabled") is True and not self._sync_error_paused:
                    self._sync_error_paused = True
                    self._engine.pause("sync_error")
                self._publish()
                return
            self._sync_error_paused = False
            self._sync_turn(vm)
            session_id, game_id, phase, history_len = vm.autoplay_game_state()
            if game_id:
                self._last_known_game = (session_id, game_id)
            if hasattr(vm, "autoplay_seat_confirm_state"):
                seat_confirmed, state_version, free_lead, current_seat_acted = (
                    vm.autoplay_seat_confirm_state()
                )
            else:
                seat_confirmed, state_version, free_lead, current_seat_acted = (True, 0, False, False)
            if hasattr(vm, "autoplay_opening_context"):
                opening_hand, opening_level, exchange_status = vm.autoplay_opening_context()
            else:
                opening_hand, opening_level, exchange_status = ((), 0, "none")
            if hasattr(vm, "autoplay_dual_double_context"):
                partner_opening_hand, opp_has_4x, both_opps_acted = vm.autoplay_dual_double_context()
            else:
                partner_opening_hand, opp_has_4x, both_opps_acted = ((), False, False)
            self._engine.set_game_state(
                session_id,
                game_id,
                phase,
                history_len=history_len,
                seat_confirmed=seat_confirmed,
                state_version=state_version,
                free_lead=free_lead,
                current_seat_acted=current_seat_acted,
                opening_hand=opening_hand,
                opening_level=opening_level,
                exchange_status=exchange_status,
                partner_opening_hand=partner_opening_hand,
                opp_has_4x=opp_has_4x,
                both_opps_acted=both_opps_acted,
            )
            if getattr(vm, "stopAfterGame", False):
                snap_now = self._engine.snapshot()
                if snap_now.get("enabled") is True:
                    was_stopping = bool(snap_now.get("stop_after_game"))
                    self._engine.set_stop_after_game(True)
                    if not was_stopping:
                        with self._gate:
                            self._awaiting_initial_foreground = True
                        self._return_focus_to_game()
            self._sync_blade_fuse_guard()
            self._publish()
            if not self._engine.needs_ack_watch():
                with self._gate:
                    self._last_ack_watch_frame = None

    @Slot()
    def _sync_blade_fuse_guard(self) -> None:
        """Automatically arm stop-after-current-game when severe Blade fuse storm hits."""
        if self._closed or self._vm.demoMode:
            return
        bh = getattr(self._vm, "bladeHealth", None)
        if not isinstance(bh, dict) or not bool(bh.get("auto_stop_requested", False)):
            return
        alert_seq = int(bh.get("alert_seq", 0) or 0)
        if alert_seq <= 0 or alert_seq == self._blade_auto_stop_armed_seq:
            return
        snap_now = self._engine.snapshot()
        if snap_now.get("enabled") is not True:
            return
        was_stopping = bool(snap_now.get("stop_after_game"))
        self._engine.set_stop_after_game(True)
        self._blade_auto_stop_armed_seq = alert_seq
        mark_fn = getattr(self._vm, "mark_blade_auto_stop_applied", None)
        if callable(mark_fn):
            mark_fn(True)
        if not was_stopping:
            with self._gate:
                self._awaiting_initial_foreground = True
            self._emit_event(
                "autoplay_blade_fuse_stop_after_game",
                blade_fuses=int(bh.get("blade_fuses", 0) or 0),
                blade_triggers=int(bh.get("blade_triggers", 0) or 0),
                recent3g_urgent_fuses=int(bh.get("recent3g_urgent_fuses", 0) or 0),
            )
            self._return_focus_to_game()
        self._publish()

    def _sync_turn(self, vm) -> None:
        turn = vm.hand_turn()
        source = vm.hand_source() if turn is not None else None
        if turn is None or source is None:
            with self._gate:
                self._active_view = None
                self._active_candidate = None
                self._applied_source = None
            self._engine.set_turn(None)
            return

        if source is self._applied_source:
            if self._active_view is not None and not vm.matches_hand_view(self._active_view):
                with self._gate:
                    self._active_view = None
                    self._active_candidate = None
                    self._applied_source = None
                self._engine.set_turn(None)
            return

        try:
            if hasattr(vm, "parse_hand_source"):
                view, result, facts = vm.parse_hand_source(source)
            else:
                view = CanonicalPublicGameView.from_dict(source["view"])
                result = decode_canonical_advice(source["result"])
                raw_facts = source.get("declared_facts")
                facts = DeclaredFacts.from_dict(raw_facts) if raw_facts is not None else None
            if (
                result.key != turn
                or not vm.matches_hand_view(view)
                or result.status != "ready"
                or result.provider not in DANKS_PROVIDERS
                or not result.candidates
            ):
                raise ValueError("stale or ineligible advice")
            if hasattr(vm, "validate_hand_source"):
                vm.validate_hand_source(source, view, result, facts)
            else:
                validate_advice_for_view(view, result, declared_facts=facts)
            candidate = result.candidates[0]
        except (ValueError, KeyError, TypeError, OverflowError):
            with self._gate:
                self._active_view = None
                self._active_candidate = None
                self._applied_source = None
            self._engine.set_turn(None)
            return

        action = "pass" if (candidate.kind == "pass" or not candidate.cards) else "play"
        ctx = TurnContext(
            session_id=view.session_id,
            game_id=view.game_id,
            state_version=view.state_version,
            request_id=result.request_id,
            free_lead=view.free_lead,
            action=action,
            target_cards=tuple(candidate.cards),
            label=_format_candidate_label(candidate),
        )
        with self._gate:
            self._applied_source = source
            self._active_view = view
            self._active_candidate = candidate
        self._engine.set_turn(ctx)

    def _supports_captain_detection(self) -> bool:
        return callable(getattr(self._settlement_detector, "detect_teammate_captain", None))

    def needs_frames(self) -> bool:
        with self._gate:
            if self._closed or not self._running:
                return False
        if self._vm.demoMode:
            return False
        return (
            any(self._engine.frame_needs())
            or self._engine.needs_seat_confirm()
            or self._engine.needs_rematch_watch()
            or (self._supports_captain_detection() and self._engine.needs_captain_vote())
            or (self._incident_store is not None and self._engine.needs_ack_watch())
        )

    @Slot(object)
    def _capture(self, packet) -> None:
        with self._gate:
            if self._closed or not self._running or self._vm.demoMode:
                return
            try:
                pkt_hwnd = int(packet[0])
            except (TypeError, ValueError, IndexError):
                pkt_hwnd = 0
            if pkt_hwnd > 0:
                self._last_game_hwnd = pkt_hwnd
            needs = self._engine.frame_needs()
            if (
                not any(needs)
                and not self._engine.needs_seat_confirm()
                and not self._engine.needs_rematch_watch()
                and not (self._supports_captain_detection() and self._engine.needs_captain_vote())
                and not (self._incident_store is not None and self._engine.needs_ack_watch())
            ):
                return
            self._next = (packet, self._active_view, self._active_candidate)
            self._gate.notify()

    def _work(self) -> None:
        while True:
            with self._gate:
                self._gate.wait_for(lambda: self._closed or self._next is not None)
                if self._closed:
                    return
                (hwnd, generation, seq, captured_at, rgb), view, candidate = self._next
                self._next = None
            try:
                if monotonic() - captured_at > 1.5:
                    continue
                need_play, need_no_double, need_settlement = self._engine.frame_needs()
                need_seat_confirm = self._engine.needs_seat_confirm()
                need_rematch_watch = self._engine.needs_rematch_watch()
                need_captain_vote = (
                    self._supports_captain_detection() and self._engine.needs_captain_vote()
                )
                need_ack_watch = (
                    self._incident_store is not None and self._engine.needs_ack_watch()
                )
                if not need_rematch_watch:
                    with self._gate:
                        self._last_rematch_watch_frame = None
                if not (
                    need_play
                    or need_no_double
                    or need_settlement
                    or need_seat_confirm
                    or need_rematch_watch
                    or need_captain_vote
                ):
                    if need_ack_watch:
                        ack_key = self._engine.awaiting_turn_key()
                        if ack_key is not None:
                            retained_ack = _retain_watch_frame(rgb)
                            with self._gate:
                                self._last_ack_watch_frame = (
                                    retained_ack,
                                    (rgb.shape[1], rgb.shape[0]),
                                    str(ack_key[1]),
                                    int(ack_key[2]),
                                )
                    continue
                size = (rgb.shape[1], rgb.shape[0])
                window = self._window_ref(hwnd, generation, size)
                if window is None:
                    now_mono = monotonic()
                    if now_mono - self._last_ref_miss_at >= 5.0:
                        self._last_ref_miss_at = now_mono
                        reason_fn = getattr(self._window_ref, "last_error", None)
                        reason = ""
                        if callable(reason_fn):
                            try:
                                reason = str(reason_fn() or "")
                            except Exception:
                                reason = ""
                        fields: dict[str, object] = {"width": size[0], "height": size[1]}
                        if reason:
                            fields["reason"] = reason
                        self._emit_event("autoplay_window_ref_miss", **fields)
                    continue

                with self._gate:
                    self._last_game_hwnd = int(hwnd)
                    awaiting_fg = self._awaiting_initial_foreground
                    blur_since = self._transient_blur_since
                    blur_info = dict(self._transient_blur_info)
                need_autoplay_action = (
                    need_play or need_no_double or need_settlement or need_rematch_watch
                )
                if need_autoplay_action:
                    fg = self._foreground_fn()
                    if fg == hwnd:
                        if awaiting_fg or blur_since > 0.0:
                            with self._gate:
                                self._awaiting_initial_foreground = False
                                self._transient_blur_since = 0.0
                                self._transient_blur_info = {}
                            if blur_since > 0.0:
                                self._emit_event(
                                    "autoplay_focus_grace",
                                    reason="recovered",
                                    **_fg_event_fields(blur_info),
                                )
                        self._engine.set_waiting_foreground(False)
                    elif self._own_window_fn(fg):
                        if blur_since > 0.0:
                            with self._gate:
                                self._transient_blur_since = 0.0
                                self._transient_blur_info = {}
                        self._engine.set_waiting_foreground(True)
                        if not need_seat_confirm:
                            continue
                        need_play = need_no_double = need_settlement = need_rematch_watch = False
                    elif blur_since > 0.0:
                        fg_info = self._safe_describe_foreground(fg, hwnd)
                        if (
                            _is_transient_foreground_blur(fg, fg_info)
                            and self._clock_fn() - blur_since < TRANSIENT_BLUR_GRACE_SECONDS
                        ):
                            self._engine.set_waiting_foreground(True)
                            if not need_seat_confirm:
                                continue
                            need_play = need_no_double = need_settlement = need_rematch_watch = False
                        else:
                            with self._gate:
                                self._transient_blur_since = 0.0
                                self._transient_blur_info = {}
                                self._last_pause_fg_info = fg_info
                            self._engine.pause(
                                "window_not_foreground",
                                detail=str(fg_info.get("summary") or ""),
                            )
                            if not need_seat_confirm:
                                continue
                            need_play = need_no_double = need_settlement = need_rematch_watch = False
                    else:
                        if awaiting_fg:
                            with self._gate:
                                self._awaiting_initial_foreground = False
                        self._engine.set_waiting_foreground(False)

                captain_signal = ""
                if need_captain_vote:
                    try:
                        captain_signal = str(
                            self._settlement_detector.detect_teammate_captain(rgb) or ""
                        )
                    except Exception:
                        captain_signal = ""
                if (
                    not need_play
                    and not need_no_double
                    and not need_settlement
                    and not need_seat_confirm
                    and not need_rematch_watch
                ):
                    if captain_signal:
                        self._engine.observe_captain_signal(captain_signal)
                    continue
                buttons = (
                    self._button_detector.detect(rgb)
                    if (need_play or need_no_double or need_seat_confirm)
                    else ActionButtons()
                )
                reading = (
                    self._hand_reader.read(rgb)
                    if (need_play and view is not None and candidate is not None)
                    else HandReading()
                )
                selection = (
                    check_candidate(reading, candidate, view)
                    if (need_play and reading.readable and candidate is not None and candidate.cards)
                    else None
                )
                local_cursor: tuple[int, int] | None = None
                if (need_settlement or need_rematch_watch) and self._settlement_detector is not None:
                    if self._cursor_pos_fn is not None:
                        try:
                            cur_pos = self._cursor_pos_fn()
                        except Exception:
                            cur_pos = None
                        if cur_pos is not None:
                            lx = int(cur_pos[0]) - int(window.rect[0])
                            ly = int(cur_pos[1]) - int(window.rect[1])
                            if 0 <= lx < size[0] and 0 <= ly < size[1]:
                                local_cursor = (lx, ly)
                    detect_fn = (
                        getattr(self._settlement_detector, "detect_for_autoplay", None)
                        or self._settlement_detector.detect
                    )
                    try:
                        settlement_scene = detect_fn(rgb, cursor_pos=local_cursor)
                    except TypeError:
                        settlement_scene = detect_fn(rgb)
                else:
                    settlement_scene = None
                obs = AutoPlayObservation(
                    window_rect=window.rect,
                    frame_seq=seq,
                    captured_at=captured_at,
                    reading=reading,
                    selection=selection,
                    buttons=buttons,
                    settlement_scene=settlement_scene,
                    captain_signal=captain_signal,
                )
                pauses_before = int(self._engine.snapshot().get("pauses", 0) or 0)
                plan = self._engine.observe(obs)
                if plan is None and need_rematch_watch:
                    gid = str(self._vm.autoplay_game_state()[1] or "")
                    snap_watch = self._engine.snapshot()
                    if int(snap_watch.get("pauses", 0) or 0) > pauses_before:
                        with self._gate:
                            self._last_rematch_watch_frame = None
                        pause_reason = str(snap_watch.get("last_pause_reason", "") or "paused")
                        if pause_reason not in {"user_stop", "hotkey_stop"}:
                            scene_reason = (
                                f"{settlement_scene.kind}/{settlement_scene.reason}"
                                if settlement_scene is not None
                                else pause_reason
                            )
                            self._capture_incident(
                                rgb,
                                trigger=f"pause_{pause_reason}",
                                reason=scene_reason,
                                game_id=gid,
                                state_version=-2,
                                size=size,
                            )
                    else:
                        retained_watch = _retain_watch_frame(rgb)
                        with self._gate:
                            self._last_rematch_watch_frame = (retained_watch, size, gid)
                if plan is None and need_seat_confirm:
                    confirm_req = self._engine.observe_seat_confirm(obs)
                    if confirm_req is not None:
                        cgid, csv, cfree = confirm_req
                        self._emit_event(
                            "autoplay_visual_seat_confirm",
                            game_id=cgid,
                            state_version=csv,
                            free_lead=cfree,
                            layout=buttons.layout,
                        )
                        self._seatConfirmRequested.emit(cgid, csv, cfree)
                if plan is not None:
                    self._last_turn_wait_diag_at = 0.0
                    self._last_turn_wait_key = None
                    self._turn_wait_started_key = None
                    self._turn_wait_started_at = 0.0
                    action_layout = (
                        settlement_scene.reason
                        if (plan.kind in ("rematch", "dismiss_popup") and settlement_scene is not None)
                        else buttons.layout
                    )
                    self._execute_plan(plan, hwnd, generation, size, window, layout=action_layout)
                    snap_post = self._engine.snapshot()
                    if int(snap_post.get("pauses", 0) or 0) > pauses_before:
                        pause_reason = str(snap_post.get("last_pause_reason", "") or "paused")
                        if pause_reason not in {"user_stop", "hotkey_stop"}:
                            self._capture_incident(
                                rgb,
                                trigger=f"pause_{pause_reason}",
                                reason=pause_reason,
                                layout=action_layout,
                                game_id=str(plan.turn_key[1]),
                                state_version=int(plan.turn_key[2]),
                                size=size,
                            )
                elif need_play and view is not None:
                    snap_after = self._engine.snapshot()
                    if int(snap_after.get("pauses", 0) or 0) > pauses_before:
                        pause_reason = str(snap_after.get("last_pause_reason", "") or "paused")
                        if pause_reason not in {"user_stop", "hotkey_stop"}:
                            self._capture_incident(
                                rgb,
                                trigger=f"pause_{pause_reason}",
                                reason=pause_reason,
                                layout=buttons.layout,
                                game_id=view.game_id,
                                state_version=view.state_version,
                                size=size,
                                visible_cards=len(reading.cards),
                                expected_cards=len(view.hand),
                            )
                    wait_phase = str(snap_after.get("phase", "") or "")
                    if wait_phase in {"waiting_hand", "waiting_button"}:
                        if wait_phase == "waiting_button":
                            detail_reason = f"button:{buttons.layout or 'none'}"
                        elif not reading.readable:
                            detail_reason = f"hand:{reading.wait_reason or 'unreadable'}"
                        elif selection is None:
                            detail_reason = "selection:none"
                        elif selection.status not in ("match", "mismatch"):
                            detail_reason = f"selection:{selection.status}"
                        else:
                            detail_reason = "hand:confirming_stability"
                        turn_key = view.key
                        now_mono = monotonic()
                        if turn_key != self._turn_wait_started_key:
                            self._turn_wait_started_key = turn_key
                            self._turn_wait_started_at = now_mono
                        hand_detail = ""
                        need_log = False
                        # Skip logging the normal 1st frame of 2-frame StableHand debounce.
                        if detail_reason == "hand:confirming_stability":
                            if turn_key != self._last_turn_wait_key:
                                self._last_turn_wait_key = turn_key
                                self._last_turn_wait_diag_at = now_mono
                            elif now_mono - self._last_turn_wait_diag_at >= 2.0:
                                self._last_turn_wait_diag_at = now_mono
                                need_log = True
                        elif (
                            turn_key != self._last_turn_wait_key
                            or now_mono - self._last_turn_wait_diag_at >= 2.0
                        ):
                            self._last_turn_wait_key = turn_key
                            self._last_turn_wait_diag_at = now_mono
                            need_log = True

                        need_snap = (
                            self._incident_store is not None
                            and turn_key != self._turn_wait_snapped_key
                            and now_mono - self._turn_wait_started_at >= 4.0
                        )
                        if (need_log or need_snap) and not reading.readable:
                            try:
                                if self._hand_diagnoser is not None:
                                    hand_detail = self._hand_diagnoser(rgb)
                                else:
                                    hand_detail = ""
                            except Exception:
                                hand_detail = ""
                        elif (need_log or need_snap) and detail_reason == "selection:hand_changed":
                            try:
                                hand_detail = _diagnose_hand_changed(reading, view)
                            except Exception:
                                hand_detail = ""
                        if need_log:
                            self._emit_event(
                                "autoplay_turn_wait",
                                reason=detail_reason,
                                hand_detail=hand_detail,
                                layout=buttons.layout,
                                session_id=view.session_id,
                                game_id=view.game_id,
                                state_version=view.state_version,
                                visible_cards=len(reading.cards),
                                expected_cards=len(view.hand),
                                width=size[0],
                                height=size[1],
                            )
                        if need_snap:
                            self._turn_wait_snapped_key = turn_key
                            self._capture_incident(
                                rgb,
                                trigger="turn_wait_stalled",
                                reason=detail_reason,
                                hand_detail=hand_detail,
                                layout=buttons.layout,
                                game_id=view.game_id,
                                state_version=view.state_version,
                                size=size,
                                visible_cards=len(reading.cards),
                                expected_cards=len(view.hand),
                            )
                elif (
                    need_settlement
                    and settlement_scene is not None
                    and settlement_scene.kind != "settlement"
                    and settlement_scene.reason not in ("settlement_ad_popup", "settlement_promo_popup")
                ):
                    snap_after = self._engine.snapshot()
                    gid = str(snap_after.get("game_id", "") or self._vm.autoplay_game_state()[1] or "")
                    if int(snap_after.get("pauses", 0) or 0) > pauses_before:
                        pause_reason = str(snap_after.get("last_pause_reason", "") or "paused")
                        if pause_reason not in {"user_stop", "hotkey_stop"}:
                            self._capture_incident(
                                rgb,
                                trigger=f"pause_{pause_reason}",
                                reason=f"{settlement_scene.kind}/{settlement_scene.reason}",
                                game_id=gid,
                                state_version=-2,
                                size=size,
                            )
                    now_mono = monotonic()
                    if gid != self._settlement_wait_started_game:
                        self._settlement_wait_started_game = gid
                        self._settlement_wait_started_at = now_mono
                    need_log = now_mono - self._last_settlement_diag_at >= 5.0
                    need_snap = (
                        self._incident_store is not None
                        and gid != self._settlement_wait_snapped_game
                        and now_mono - self._settlement_wait_started_at >= 8.0
                    )
                    if need_log or need_snap:
                        reason_text = f"{settlement_scene.kind}/{settlement_scene.reason}"
                        if settlement_scene.reason == "settlement_unverified":
                            try:
                                if self._settlement_diagnoser is not None:
                                    sub = self._settlement_diagnoser(
                                        rgb, require_clock=False, cursor_pos=local_cursor
                                    )
                                    if sub and sub != "ok":
                                        reason_text = f"{reason_text}:{sub}"
                            except Exception:
                                pass
                        if need_log:
                            self._last_settlement_diag_at = now_mono
                            self._emit_event(
                                "autoplay_settlement_wait",
                                reason=reason_text,
                                width=size[0],
                                height=size[1],
                            )
                        if need_snap:
                            self._settlement_wait_snapped_game = gid
                            self._capture_incident(
                                rgb,
                                trigger="settlement_wait_stalled",
                                reason=reason_text,
                                game_id=gid,
                                state_version=-2,
                                size=size,
                            )
            except Exception:
                self._engine.pause("click_error")
            finally:
                del rgb

    def _capture_incident(
        self,
        rgb,
        *,
        trigger: str,
        reason: str,
        game_id: str,
        state_version: int,
        size: tuple[int, int],
        layout: str = "",
        hand_detail: str = "",
        visible_cards: int | None = None,
        expected_cards: int | None = None,
    ) -> None:
        store = self._incident_store
        if store is None:
            return
        try:
            filename = store.submit(
                rgb,
                trigger=trigger,
                game_id=game_id,
                state_version=state_version,
            )
        except Exception:
            filename = None
        if not filename:
            return
        fields: dict[str, object] = {
            "trigger": trigger,
            "reason": reason,
            "snapshot_file": filename,
            "game_id": game_id,
            "state_version": state_version,
            "width": size[0],
            "height": size[1],
        }
        if layout:
            fields["layout"] = layout
        if hand_detail:
            fields["hand_detail"] = hand_detail
        if visible_cards is not None:
            fields["visible_cards"] = visible_cards
        if expected_cards is not None:
            fields["expected_cards"] = expected_cards
        self._emit_event("autoplay_incident_snapshot", **fields)

    def _execute_plan(
        self, plan: ClickPlan, hwnd: int, generation: int, size, window, *, layout: str = ""
    ) -> None:
        fg = self._foreground_fn()
        if fg != hwnd:
            if self._own_window_fn(fg):
                with self._gate:
                    self._transient_blur_since = 0.0
                    self._transient_blur_info = {}
                self._engine.defer_plan_for_own_window(plan)
                return
            fg_info = self._safe_describe_foreground(fg, hwnd)
            if self._try_recover_wechat_host_focus(plan, hwnd, fg_info, layout=layout):
                return
            if _is_transient_foreground_blur(fg, fg_info):
                now_t = self._clock_fn()
                first_defer = False
                with self._gate:
                    if self._transient_blur_since <= 0.0:
                        self._transient_blur_since = now_t
                        self._transient_blur_info = fg_info
                        first_defer = True
                    elapsed = now_t - self._transient_blur_since
                if elapsed < TRANSIENT_BLUR_GRACE_SECONDS:
                    if first_defer:
                        self._emit_event(
                            "autoplay_focus_grace",
                            reason="defer_transient",
                            kind=plan.kind,
                            layout=layout,
                            session_id=plan.turn_key[0],
                            game_id=plan.turn_key[1],
                            state_version=plan.turn_key[2],
                            **_fg_event_fields(fg_info),
                        )
                    self._engine.defer_plan_for_own_window(plan)
                    return
            with self._gate:
                self._transient_blur_since = 0.0
                self._transient_blur_info = {}
                self._last_pause_fg_info = fg_info
                self._last_pause_turn_key = plan.turn_key
            summary = str(fg_info.get("summary") or "")
            self._engine.complete_plan(
                plan,
                ok=False,
                error="window_not_foreground",
                attempted=False,
                detail=summary,
            )
            self._emit_event(
                "autoplay_action",
                kind=plan.kind,
                layout=layout,
                session_id=plan.turn_key[0],
                game_id=plan.turn_key[1],
                state_version=plan.turn_key[2],
                ok=False,
                error="window_not_foreground",
                **_fg_event_fields(fg_info),
            )
            return
        with self._gate:
            self._transient_blur_since = 0.0
            self._transient_blur_info = {}
        latest_ref = self._window_ref(hwnd, generation, size)
        if latest_ref != window:
            self._engine.complete_plan(plan, ok=False, error="window_changed", attempted=False)
            self._emit_event(
                "autoplay_action",
                kind=plan.kind,
                layout=layout,
                session_id=plan.turn_key[0],
                game_id=plan.turn_key[1],
                state_version=plan.turn_key[2],
                ok=False,
                error="window_changed",
            )
            return

        occ_fn = self._point_occlusion_fn
        if callable(occ_fn) and plan.points:
            for pt in plan.points:
                try:
                    occ_result = occ_fn(pt, hwnd)
                except Exception:
                    occ_result = (True, hwnd)
                if isinstance(occ_result, tuple) and len(occ_result) >= 2:
                    hits_game, blocker_hwnd = bool(occ_result[0]), int(occ_result[1] or 0)
                else:
                    hits_game, blocker_hwnd = bool(occ_result), 0
                if not hits_game:
                    blocked_by_own = bool(blocker_hwnd > 0 and self._own_window_fn(blocker_hwnd))
                    detail = (
                        "掼策窗口遮挡了大掼蛋按钮或手牌，请移开或点击右上角「⋯ → 贴靠大掼蛋旁」"
                        if blocked_by_own
                        else "大掼蛋点击区域被其他窗口遮挡，请移开遮挡窗口后再开启"
                    )
                    self._engine.complete_plan(
                        plan,
                        ok=False,
                        error="window_occluded",
                        attempted=False,
                        detail=detail,
                    )
                    self._emit_event(
                        "autoplay_action",
                        kind=plan.kind,
                        layout=layout,
                        session_id=plan.turn_key[0],
                        game_id=plan.turn_key[1],
                        state_version=plan.turn_key[2],
                        ok=False,
                        error="window_occluded",
                        blocked_by_own_window=blocked_by_own,
                    )
                    return

        guard_fg_info: list[dict[str, object]] = []

        def guard() -> bool:
            if not self._engine.guard_plan(plan):
                return False
            cur_fg = self._foreground_fn()
            if cur_fg != hwnd:
                if not guard_fg_info:
                    guard_fg_info.append(self._safe_describe_foreground(cur_fg, hwnd))
                return False
            return True

        rx, ry, rr, rb = window.rect
        rw, rh = max(1, rr - rx), max(1, rb - ry)
        park_pos = (rx + max(16, int(round(rw * 0.14))), ry + max(48, int(round(rh * 0.10))))
        try:
            click_kwargs: dict[str, object] = {"guard": guard}
            if self._click_supports_park_pos:
                click_kwargs["park_pos"] = park_pos
            if self._click_supports_abort_on_mouse_move:
                click_kwargs["abort_on_mouse_move"] = False
            self._click_fn(plan.points, **click_kwargs)
        except Exception as exc:
            code = getattr(exc, "code", "") or "click_error"
            extra_fg_fields: dict[str, object] = {}
            detail_msg = ""
            if guard_fg_info:
                fg_info = guard_fg_info[0]
                detail_msg = str(fg_info.get("summary") or "")
                extra_fg_fields = _fg_event_fields(fg_info)
                with self._gate:
                    self._last_pause_fg_info = fg_info
                    self._last_pause_turn_key = plan.turn_key
            self._engine.complete_plan(plan, ok=False, error=code, attempted=True, detail=detail_msg)
            self._emit_event(
                "autoplay_action",
                kind=plan.kind,
                layout=layout,
                session_id=plan.turn_key[0],
                game_id=plan.turn_key[1],
                state_version=plan.turn_key[2],
                ok=False,
                error=code,
                **extra_fg_fields,
            )
        else:
            with self._gate:
                self._last_park_pos = park_pos if self._click_supports_park_pos else None
                if plan.kind in ("play", "pass"):
                    self._last_ack_watch_frame = None
                    self._next = None
            self._engine.complete_plan(plan, ok=True)
            if callable(self._input_tick_fn):
                try:
                    own_tick = self._input_tick_fn()
                except Exception:
                    own_tick = None
                if own_tick is not None:
                    with self._gate:
                        self._last_own_input_tick = int(own_tick)
            self._emit_event(
                "autoplay_action",
                kind=plan.kind,
                layout=layout,
                session_id=plan.turn_key[0],
                game_id=plan.turn_key[1],
                state_version=plan.turn_key[2],
                ok=True,
                error="",
            )
            if plan.kind in ("no_double", "double_2x"):
                decision_fields: dict[str, object] = {
                    "session_id": plan.turn_key[0],
                    "game_id": plan.turn_key[1],
                    "double_mode": plan.double_mode,
                    "double_decision": plan.double_decision,
                    "double_reason": plan.double_reason,
                    "clicked_double": plan.kind == "double_2x",
                }
                if plan.opening_strength is not None:
                    decision_fields["opening_strength"] = plan.opening_strength
                self._emit_event("autoplay_double_decision", **decision_fields)

    @Slot()
    def close(self) -> None:
        if self._closed:
            return
        self._timer.stop()
        if self._source is not None:
            if hasattr(self._source, "waiting"):
                try:
                    self._source.waiting.disconnect(self._on_source_waiting)
                except (RuntimeError, TypeError):
                    pass
            if hasattr(self._source, "remove_demand_predicate"):
                self._source.remove_demand_predicate(self.needs_frames)
        with self._gate:
            self._closed = True
            self._next = None
            self._last_rematch_watch_frame = None
            self._last_ack_watch_frame = None
            self._gate.notify_all()
        self._pending_arm_after_capture = False
        self._engine.set_running(False)
        self._worker.join(timeout=1.5)
        if self._incident_store is not None and hasattr(self._incident_store, "close"):
            try:
                self._incident_store.close()
            except Exception:
                pass


def install_autoplay(
    vm,
    source,
    *,
    event_callback=None,
    incident_dir=None,
    hand_reader=None,
    button_detector=None,
    settlement_detector=None,
    window_ref=None,
    click_fn=None,
    hotkey_poll=None,
    point_occlusion_fn=None,
    hand_diagnoser=None,
    settlement_diagnoser=None,
    incident_store=None,
    unattended_resilience: bool = False,
    dual_team_double: bool = True,
    late_random_double_delay: bool = False,
) -> AutoPlaySession:
    if (
        hand_reader is None
        or button_detector is None
        or settlement_detector is None
        or window_ref is None
        or click_fn is None
        or hotkey_poll is None
        or hand_diagnoser is None
        or settlement_diagnoser is None
        or (incident_dir is not None and incident_store is None)
    ):
        from guance.infrastructure.vision.hand import HandReader, diagnose_hand_failure
        from guance.infrastructure.vision.incident_snapshots import IncidentSnapshotStore
        from guance.infrastructure.vision.play_buttons import PlayButtonDetector
        from guance.infrastructure.vision.rematch import (
            RematchDetector,
            diagnose_settlement_unverified,
        )
        from guance.infrastructure.windows import mouse_input
        from guance.infrastructure.windows.rematch_input import capture_window_ref_tolerant

        hand_reader = hand_reader or HandReader()
        button_detector = button_detector or PlayButtonDetector()
        settlement_detector = settlement_detector or RematchDetector()
        window_ref = window_ref or capture_window_ref_tolerant
        click_fn = click_fn or mouse_input.click_points
        hotkey_poll = hotkey_poll or mouse_input.poll_hotkey_edge
        hand_diagnoser = hand_diagnoser or diagnose_hand_failure
        settlement_diagnoser = settlement_diagnoser or diagnose_settlement_unverified
        if incident_store is None and incident_dir is not None:
            incident_store = IncidentSnapshotStore(incident_dir)

    engine = AutoPlayEngine(
        unattended_resilience=bool(unattended_resilience),
        dual_team_double=bool(dual_team_double),
        late_random_double_delay=bool(late_random_double_delay),
    )
    session = AutoPlaySession(
        vm,
        source,
        engine,
        hand_reader,
        button_detector,
        window_ref,
        click_fn,
        settlement_detector=settlement_detector,
        hotkey_poll=hotkey_poll,
        point_occlusion_fn=point_occlusion_fn,
        hand_diagnoser=hand_diagnoser,
        settlement_diagnoser=settlement_diagnoser,
        incident_store=incident_store,
        event_callback=event_callback,
    )
    vm.attach_autoplay(session)
    return session
