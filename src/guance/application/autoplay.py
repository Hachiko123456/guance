"""Pure turn-level state machine for controlled evaluation auto-play.

No Qt, Win32, OpenCV, or network dependencies: receives verified turn context,
game lifecycle state, and visual observations; emits bounded physical-screen
ClickPlans; and enforces at-most-once submission per turn, per pre-play
no-double prompt, and per settled game rematch.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import random
from threading import RLock
import time
from typing import Literal

from guance.application.hand_review import StableHand
from guance.domain.opening_strength import (
    DEFAULT_DOUBLE_MODE,
    DEFAULT_DOUBLE_THRESHOLD,
    DEFAULT_DUAL_OPP_4X_BRAKE_DELTA,
    DEFAULT_DUAL_TEAM_DOUBLE_THRESHOLD,
    DOUBLE_MODES,
    DoubleMode,
    evaluate_opening_double,
)
from guance.ports.vision import ActionButtons, Box, HandReading, Scene, SelectionCheck

MAX_SELECT_ATTEMPTS = 2
POST_SELECT_SETTLE_SECONDS = 0.28
POPUP_DISMISS_COOLDOWN_SECONDS = 0.8
MAX_POPUP_DISMISSALS_PER_GAME = 3
MAX_SAME_POPUP_DISMISSALS = 2
SETTLEMENT_SETTLE_SECONDS = 1.0
REMATCH_STALE_RETRY_SECONDS = 5.0
DOUBLE_BUTTON_FALLBACK_SECONDS = 1.5
LATE_DOUBLE_MAIN_MIN_SECONDS = 7.0
LATE_DOUBLE_MAIN_MAX_SECONDS = 9.2
LATE_DOUBLE_EARLY_MIN_SECONDS = 5.0
LATE_DOUBLE_EARLY_MAX_SECONDS = 7.0
LATE_DOUBLE_MAIN_PROB = 0.70
LATE_DOUBLE_BOTH_OPPS_EXTRA_MIN_SECONDS = 0.6
LATE_DOUBLE_BOTH_OPPS_EXTRA_MAX_SECONDS = 1.6
LATE_DOUBLE_HARD_DEADLINE_SECONDS = 9.5
LATE_DOUBLE_URGENT_FALLBACK_SECONDS = 0.5
ACK_TIMEOUT_SECONDS = 2.5
SETTLEMENT_WAIT_TIMEOUT_SECONDS = 25.0
REMATCH_NEW_GAME_TIMEOUT_SECONDS = 30.0
TEAM_REMATCH_NEW_GAME_TIMEOUT_SECONDS = 65.0
STALLED_PLAY_PASS_FALLBACK_SECONDS = 6.5
STALLED_FREE_LEAD_PLAY_FALLBACK_SECONDS = 7.5
UNATTENDED_MAX_CONSECUTIVE_ACK_TIMEOUTS = 3
UNATTENDED_TEAM_REMATCH_REWAIT_LIMIT = 3
FRAME_MAX_AGE_SECONDS = 1.5

ContinueMode = Literal["single", "count", "continuous"]
TeamSettlementRole = Literal["auto", "captain", "teammate"]
_CONTINUE_MODES = {"single", "count", "continuous"}
_TEAM_SETTLEMENT_ROLES = {"auto", "captain", "teammate"}
TEAM_CAPTAIN_MIN_POSITIVE_VOTES = 2
TEAM_CAPTAIN_MIN_NEGATIVE_VOTES = 3
_TERMINAL_PHASES = {"ended", "settled"}
_EXIT_SCENE_REASONS = {"blocking_dialog", "replay", "lobby"}
_DISMISSIBLE_POPUP_REASONS = {"settlement_ad_popup", "settlement_promo_popup"}
_VERIFIED_SETTLEMENT_REASONS = frozenset({"verified_again", "verified_team_settlement"})

_PAUSE_MESSAGES = {
    "user_stop": "已手动关闭自动出牌",
    "hotkey_stop": "已按 F9 急停自动出牌",
    "user_mouse_moved": "检测到手动移动鼠标，已暂停自动出牌",
    "input_held": "检测到手动键鼠操作，已暂停自动出牌",
    "guard_closed": "回合或窗口状态已变更，已暂停",
    "window_not_foreground": "大掼蛋窗口未在前台，请切回前台后重新开启",
    "window_occluded": "大掼蛋点击区域被其他窗口遮挡，请移开遮挡窗口后再开启",
    "window_changed": "窗口位置或尺寸变更，已暂停自动出牌",
    "window_lost": "大掼蛋窗口已关闭或最小化，已暂停自动出牌",
    "send_input_blocked": "系统拦截了鼠标输入（请确认权限一致），已暂停",
    "selection_failed": "选牌复核未通过，请人工出牌",
    "play_disabled": "「出牌」按钮当前不可用，请人工确认",
    "free_lead_pass": "自由领出不允许过牌，已暂停",
    "ack_timeout": "已点击提交但未收到落牌确认（可能弹出选牌型窗），请人工接管",
    "settlement_timeout": "对局结束后未检测到可确认的「换桌」按钮，已暂停",
    "rematch_timeout": "已点击「换桌」但未收到新局发牌，已暂停",
    "exit_scene": "检测到弹窗、大厅或回放页面，已暂停连续对局",
    "rematch_conflict": "设置页自动续局已开启，请先关闭后再启用自动出牌连打",
    "sync_error": "本局同步异常已跳过，请人工接管（下局发牌后可重新开启）",
    "click_error": "点击执行异常，已暂停自动出牌",
}


@dataclass(frozen=True, slots=True)
class TurnContext:
    session_id: str
    game_id: str
    state_version: int
    request_id: str
    free_lead: bool
    action: Literal["play", "pass"]
    target_cards: tuple[int, ...] = ()
    label: str = ""

    @property
    def turn_key(self) -> tuple[str, str, int]:
        return (self.session_id, self.game_id, self.state_version)

    @property
    def request_key(self) -> tuple[str, str, int, str]:
        return (self.session_id, self.game_id, self.state_version, self.request_id)


@dataclass(frozen=True, slots=True)
class AutoPlayObservation:
    window_rect: Box
    frame_seq: int
    captured_at: float
    reading: HandReading
    selection: SelectionCheck | None
    buttons: ActionButtons
    settlement_scene: Scene | None = None
    captain_signal: str = ""


@dataclass(frozen=True, slots=True)
class ClickPlan:
    kind: Literal["select", "play", "pass", "no_double", "double_2x", "rematch", "dismiss_popup"]
    points: tuple[tuple[int, int], ...]
    turn_key: tuple[str, str, int]
    request_key: tuple[str, str, int, str]
    label: str = ""
    double_mode: str = ""
    double_decision: str = ""
    double_reason: str = ""
    opening_strength: float | None = None
    is_team_rematch: bool = False


def _center_in_screen(window_rect: Box, local_box: Box) -> tuple[int, int]:
    ox, oy = window_rect[0], window_rect[1]
    l, t, r, b = local_box
    return ox + (l + r - 1) // 2, oy + (t + b - 1) // 2


def _boxes_close(first: Box | None, second: Box | None, tol: int = 4) -> bool:
    if first is None or second is None:
        return False
    return all(abs(a - b) <= tol for a, b in zip(first, second, strict=True))


def _settlement_target_and_label(
    scene: Scene, *, team_role: str = "unknown"
) -> tuple[Box | None, str, bool]:
    """Choose the verified settlement CTA box, display label, and duo-team flag.

    In duo team-play (``verified_team_settlement``):
      - When confirmed ``captain`` (visually via top-center teammate avatar lacking
        the orange vertical 「队长」 ribbon across >=3 live-table frames with 0 badge
        hits, or explicit user override), clicks the left blue 「换对手」 button
        (``scene.switch_button``) once.
      - When confirmed ``teammate`` (top-center teammate avatar displays 「队长」)
        or ``unknown`` (fail-closed when armed mid-settlement without live-table
        evidence), clicks the verified right orange 「再来一局」 button
        (``scene.button``).
    Solo classic-room settlement (``verified_again``) always keeps clicking 「换桌」.
    """
    if scene.reason == "verified_team_settlement":
        if team_role == "captain" and scene.switch_button is not None:
            return (scene.switch_button, "换对手", True)
        return (scene.button, "再来一局", True)
    if scene.switch_button is not None:
        return (scene.switch_button, "换桌", False)
    return (scene.button, "再来一局", False)


class AutoPlayEngine:
    """Coordinate pre-play no-double, card selection, turn submission, and continuous rematch."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        unattended_resilience: bool = False,
        dual_team_double: bool = True,
        dual_team_threshold: float = DEFAULT_DUAL_TEAM_DOUBLE_THRESHOLD,
        dual_opp_4x_brake_delta: float = DEFAULT_DUAL_OPP_4X_BRAKE_DELTA,
        late_random_double_delay: bool = False,
        double_delay_rng: Callable[[], float] | None = None,
    ) -> None:
        self._clock = clock
        self._unattended_resilience = bool(unattended_resilience)
        self._dual_team_double = bool(dual_team_double)
        self._dual_team_threshold = float(dual_team_threshold)
        self._dual_opp_4x_brake_delta = float(dual_opp_4x_brake_delta)
        self._late_random_double_delay = bool(late_random_double_delay)
        self._double_delay_rng = double_delay_rng if callable(double_delay_rng) else random.random
        self._lock = RLock()
        self._enabled = False
        self._stop_after_game = False
        self._running = False
        self._phase = "off"
        self._message = "自动出牌未开启（按 F9 随时急停）"

        # User-selectable mode options (auto-play switch stays default-off on launch;
        # default continue mode is continuous play, still locked while armed).
        self._double_mode: DoubleMode = DEFAULT_DOUBLE_MODE
        self._double_threshold: float = DEFAULT_DOUBLE_THRESHOLD
        self._auto_no_double = True
        self._continue_mode: ContinueMode = "continuous"
        self._team_settlement_role: TeamSettlementRole = "auto"
        self._game_limit = 0
        self._external_rematch_active = False

        # Game lifecycle state.
        self._game_key: tuple[str, str] | None = None
        self._game_phase = ""
        self._game_history_len = 0
        self._opening_hand: tuple[int, ...] = ()
        self._opening_level = 0
        self._exchange_status = "none"
        self._partner_opening_hand: tuple[int, ...] = ()
        self._opp_has_4x = False
        self._both_opps_acted = False
        self._double_first_seen_at = 0.0
        self._double_target_wait_s = 0.0
        self._double_both_opps_deadline = 0.0
        self._seat_confirmed = True
        self._game_state_version = 0
        self._game_free_lead = False
        self._current_seat_acted = False
        self._arm_settled_key: tuple[str, str] | None = None
        self._games_completed = 0
        self._completed_games: deque[tuple[str, str]] = deque(maxlen=128)
        self._no_doubled_games: deque[tuple[str, str]] = deque(maxlen=128)
        self._rematched_games: deque[tuple[str, str]] = deque(maxlen=128)
        # game_key -> (total_dismissals, last_reason, last_close_box, same_spot_count)
        self._popup_dismiss_state: dict[tuple[str, str], tuple[int, str, Box | None, int]] = {}
        self._in_flight_popup_prev: tuple[
            tuple[str, str], tuple[int, str, Box | None, int] | None
        ] | None = None
        self._popup_dismiss_floor = 0.0
        self._post_popup_rematched_games: deque[tuple[str, str]] = deque(maxlen=128)
        self._seat_confirmed_requests: deque[tuple[str, str, int]] = deque(maxlen=128)

        # Turn / action state.
        self._turn: TurnContext | None = None
        self._stability = StableHand()
        self._last_pass_box: Box | None = None
        self._fallback_play_box: Box | None = None
        self._last_no_double_box: Box | None = None
        self._last_double_box: Box | None = None
        self._double_wait_since = 0.0
        self._last_rematch_box: Box | None = None
        self._last_rematch_since = 0.0
        self._last_popup_close_box: Box | None = None
        self._last_seat_confirm_key: tuple[str, str, int, bool] | None = None
        self._last_seat_confirm_box: Box | None = None
        self._select_attempts = 0
        self._waiting_hand_since = 0.0
        self._frame_floor = 0.0
        self._in_flight: ClickPlan | None = None
        self._awaiting_turn: tuple[str, str, int] | None = None
        self._awaiting_kind: Literal["play", "pass"] | None = None
        self._awaiting_since = 0.0
        self._settlement_since = 0.0
        self._awaiting_rematch_from: tuple[str, str] | None = None
        self._awaiting_rematch_since = 0.0
        self._awaiting_rematch_is_team = False
        self._awaiting_rematch_label = ""
        self._awaiting_rematch_was_captain_switch = False
        self._team_captain_pos_votes = 0
        self._team_captain_neg_votes = 0
        self._detected_team_role: Literal["unknown", "captain", "teammate"] = "unknown"
        self._submitted: deque[tuple[str, str, int]] = deque(maxlen=256)

        # Counters.
        self._plays = 0
        self._passes = 0
        self._no_doubles = 0
        self._doubles = 0
        self._dry_run_would_doubles = 0
        self._last_double_decision = ""
        self._last_opening_strength: float | None = None
        self._current_double_decision = ""
        self._current_opening_strength: float | None = None
        self._rematches = 0
        self._pauses = 0
        self._unattended_recoveries = 0
        self._consecutive_ack_timeouts = 0
        self._team_rematch_rewait_count = 0
        self._last_pause_reason = ""
        self._last_pause_detail = ""

    def _mode_suffix(self) -> str:
        if self._continue_mode == "count" and self._game_limit > 0:
            return f"（连打 {self._games_completed}/{self._game_limit} 局）"
        if self._continue_mode == "continuous":
            return f"（持续连打 · 已完 {self._games_completed} 局）"
        return ""

    def _armed_message(self) -> str:
        if self._stop_after_game:
            return "本局结束后自动停止（不换桌） · 等待本人回合"
        suffix = self._mode_suffix()
        return f"自动出牌已开启{suffix} · 等待本人回合（F9 急停）"

    def _settlement_wait_message(self) -> str:
        suffix = self._mode_suffix()
        return f"本局已结束{suffix} · 等待「换桌 / 再来一局」按钮"

    def _awaiting_new_game_message(self) -> str:
        if self._awaiting_rematch_is_team:
            if self._awaiting_rematch_label == "换对手":
                return "已点击「换对手」（队长），等待新局发牌"
            return "已点击「再来一局」，等待队友准备与新局发牌"
        return "已点击「换桌」，等待下一局发牌"

    def _reset_captain_votes_locked(self) -> None:
        self._team_captain_pos_votes = 0
        self._team_captain_neg_votes = 0
        self._detected_team_role = "unknown"

    def _record_captain_signal_locked(self, signal: str) -> None:
        if (
            self._game_key is None
            or not self._game_phase
            or self._game_phase in _TERMINAL_PHASES
        ):
            return
        if signal == "teammate_captain":
            self._team_captain_pos_votes += 1
        elif signal == "teammate_not_captain":
            self._team_captain_neg_votes += 1
        else:
            return
        if self._team_captain_pos_votes >= TEAM_CAPTAIN_MIN_POSITIVE_VOTES:
            self._detected_team_role = "teammate"
        elif (
            self._team_captain_pos_votes == 0
            and self._team_captain_neg_votes >= TEAM_CAPTAIN_MIN_NEGATIVE_VOTES
        ):
            self._detected_team_role = "captain"
        else:
            self._detected_team_role = "unknown"

    def _effective_team_role_locked(self) -> Literal["unknown", "captain", "teammate"]:
        if self._team_settlement_role == "captain":
            return "captain"
        if self._team_settlement_role == "teammate":
            return "teammate"
        return self._detected_team_role

    def set_team_settlement_role(self, role: str) -> None:
        with self._lock:
            if self._enabled or role not in _TEAM_SETTLEMENT_ROLES:
                return
            self._team_settlement_role = role  # type: ignore[assignment]

    def observe_captain_signal(self, signal: str) -> str:
        """Record one live-table teammate captain-badge observation for the active game."""
        with self._lock:
            if self._running:
                self._record_captain_signal_locked(str(signal or ""))
            return self._detected_team_role

    def needs_captain_vote(self) -> bool:
        """True while passive live-table frames are still needed to classify captain vs teammate."""
        with self._lock:
            return bool(
                self._enabled
                and self._running
                and self._continue_mode != "single"
                and self._in_flight is None
                and self._awaiting_turn is None
                and self._team_settlement_role == "auto"
                and self._game_key is not None
                and bool(self._game_phase)
                and self._game_phase not in _TERMINAL_PHASES
                and self._team_captain_pos_votes < TEAM_CAPTAIN_MIN_POSITIVE_VOTES
                and self._team_captain_neg_votes < TEAM_CAPTAIN_MIN_NEGATIVE_VOTES
            )

    def set_double_mode(self, mode: str) -> None:
        with self._lock:
            if self._enabled or mode not in DOUBLE_MODES:
                return
            self._double_mode = mode  # type: ignore[assignment]
            self._auto_no_double = mode != "manual"

    def set_auto_no_double(self, enabled: bool) -> None:
        with self._lock:
            if self._enabled:
                return
            flag = bool(enabled)
            self._auto_no_double = flag
            self._double_mode = "always_no_double" if flag else "manual"

    def set_continue_mode(self, mode: str, game_limit: int = 0) -> None:
        with self._lock:
            if self._enabled or mode not in _CONTINUE_MODES:
                return
            self._continue_mode = mode  # type: ignore[assignment]
            if mode == "count":
                try:
                    parsed = int(game_limit)
                except (TypeError, ValueError):
                    parsed = 3
                self._game_limit = max(1, min(99, parsed if parsed > 0 else 3))
            else:
                self._game_limit = 0

    def set_external_rematch_active(self, active: bool) -> None:
        with self._lock:
            self._external_rematch_active = bool(active)
            if self._enabled and self._external_rematch_active and self._continue_mode != "single":
                self._pause("rematch_conflict")

    def set_running(self, running: bool) -> None:
        with self._lock:
            running = bool(running)
            if self._running == running:
                return
            self._running = running
            if not running:
                self._turn = None
                self._game_key = None
                self._game_phase = ""
                self._game_history_len = 0
                self._opening_hand = ()
                self._opening_level = 0
                self._exchange_status = "none"
                self._partner_opening_hand = ()
                self._opp_has_4x = False
                self._both_opps_acted = False
                self._double_first_seen_at = 0.0
                self._double_target_wait_s = 0.0
                self._double_both_opps_deadline = 0.0
                self._arm_settled_key = None
                self._games_completed = 0
                self._completed_games.clear()
                self._no_doubled_games.clear()
                self._rematched_games.clear()
                self._popup_dismiss_state.clear()
                self._in_flight_popup_prev = None
                self._popup_dismiss_floor = 0.0
                self._post_popup_rematched_games.clear()
                self._seat_confirmed_requests.clear()
                self._submitted.clear()
                self._settlement_since = 0.0
                self._awaiting_rematch_from = None
                self._awaiting_rematch_since = 0.0
                self._awaiting_rematch_is_team = False
                self._awaiting_rematch_label = ""
                self._awaiting_rematch_was_captain_switch = False
                self._reset_captain_votes_locked()
                self._last_pause_detail = ""
                self._reset_turn_state()
                if self._enabled:
                    self._enabled = False
                self._stop_after_game = False
                self._current_double_decision = ""
                self._current_opening_strength = None
                self._phase = "off"
                self._message = "助手未运行，自动出牌已关闭"
            else:
                self._phase = "off"
                self._message = "自动出牌未开启（按 F9 随时急停）"

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            if not enabled:
                self._pause("user_stop")
                return
            if not self._running:
                self._enabled = False
                self._stop_after_game = False
                self._phase = "off"
                self._message = "请先启动助手后再开启自动出牌"
                return
            if self._continue_mode != "single" and self._external_rematch_active:
                self._pause("rematch_conflict")
                return
            self._enabled = True
            self._stop_after_game = False
            self._last_pause_reason = ""
            self._last_pause_detail = ""
            self._games_completed = 0
            self._completed_games.clear()
            self._arm_settled_key = (
                self._game_key if self._game_phase in _TERMINAL_PHASES else None
            )
            self._consecutive_ack_timeouts = 0
            self._team_rematch_rewait_count = 0
            self._settlement_since = 0.0
            self._awaiting_rematch_from = None
            self._awaiting_rematch_since = 0.0
            self._awaiting_rematch_is_team = False
            self._awaiting_rematch_label = ""
            self._awaiting_rematch_was_captain_switch = False
            self._reset_turn_state()
            now = self._clock()
            self._frame_floor = now
            if self._turn is not None:
                if self._turn.turn_key in self._submitted:
                    self._phase = "awaiting_ack"
                    self._message = "本回合已提交过，请人工完成本回合，下回合自动恢复"
                else:
                    self._phase = "waiting_frame"
                    self._message = f"自动出牌已开启 · 等待核对 {self._turn.label or '当前回合'}"
            elif (
                self._continue_mode != "single"
                and self._game_key is not None
                and self._game_phase in _TERMINAL_PHASES
                and self._game_key not in self._rematched_games
            ):
                self._settlement_since = now
                self._phase = "waiting_settlement"
                self._message = self._settlement_wait_message()
            else:
                self._phase = "armed"
                self._message = self._armed_message()

    def set_stop_after_game(self, enabled: bool) -> None:
        """Request stopping automatically once the active game finishes (no rematch)."""
        with self._lock:
            flag = bool(enabled)
            if not self._enabled:
                self._stop_after_game = False
                return
            self._stop_after_game = flag
            if flag and self._in_flight is None:
                if self._phase == "waiting_foreground":
                    self._message = "已预约本局结束后停止 · 等待大掼蛋切回前台继续打完本局"
                else:
                    self._message = "本局结束后自动停止（不换桌），再点开关或按 F9 立即停"

    def request_stop(self) -> bool:
        """Graceful UI stop: defer to end-of-game on 1st click mid-game, immediate on 2nd click.

        Returns ``True`` when deferred until the active game finishes, or ``False``
        when stopped immediately. ``F9`` / ``pause()`` / ``set_enabled(False)``
        always remain 0ms immediate hard stops.
        """
        with self._lock:
            if not self._enabled:
                self._stop_after_game = False
                return False
            if self._stop_after_game:
                self._pause("user_stop")
                return False
            active_game = (
                self._game_key is not None
                and bool(self._game_phase)
                and self._game_phase not in _TERMINAL_PHASES
            )
            if active_game:
                self._stop_after_game = True
                if self._in_flight is None:
                    if self._phase == "waiting_foreground":
                        self._message = "已预约本局结束后停止 · 等待大掼蛋切回前台继续打完本局"
                    else:
                        self._message = "本局结束后自动停止（不换桌），再点开关或按 F9 立即停"
                return True
            self._pause("user_stop")
            return False

    def pause(self, reason: str, detail: str = "") -> None:
        with self._lock:
            self._pause(reason, detail)

    def set_waiting_foreground(self, waiting: bool) -> None:
        """Hold without sending input while Guance's own UI holds focus until focus returns to the game."""
        with self._lock:
            if not self._enabled or not self._running:
                return
            if waiting:
                if self._in_flight is None and self._awaiting_turn is None:
                    self._phase = "waiting_foreground"
                    if self._stop_after_game:
                        self._message = "已预约本局结束后停止 · 等待大掼蛋切回前台继续打完本局"
                    else:
                        self._message = "自动出牌已就绪 · 请点击大掼蛋窗口切回前台（F9 急停）"
                return
            if self._phase == "waiting_foreground":
                now = self._clock()
                self._frame_floor = now
                self._reset_turn_state()
                if self._turn is not None:
                    if self._turn.turn_key in self._submitted:
                        self._phase = "awaiting_ack"
                        self._message = "本回合已提交过，请人工完成本回合，下回合自动恢复"
                    else:
                        self._phase = "waiting_frame"
                        prefix = "本局后停 · " if self._stop_after_game else ""
                        self._message = f"{prefix}准备执行：{self._turn.label or self._turn.action}"
                elif self._awaiting_rematch_from is not None:
                    self._phase = "awaiting_new_game"
                    self._message = self._awaiting_new_game_message()
                elif (
                    self._continue_mode != "single"
                    and self._game_key is not None
                    and self._game_phase in _TERMINAL_PHASES
                    and self._game_key not in self._rematched_games
                    and self._awaiting_rematch_from is None
                ):
                    self._settlement_since = now
                    self._phase = "waiting_settlement"
                    self._message = self._settlement_wait_message()
                else:
                    self._phase = "armed"
                    self._message = self._armed_message()

    def defer_plan_for_own_window(self, plan: ClickPlan) -> None:
        """Roll back an unattempted plan without pausing when Guance's own window took focus."""
        with self._lock:
            if self._in_flight != plan:
                return
            self._in_flight = None
            self._rollback_unattempted_plan(plan)
            self._reset_turn_state()
            if self._enabled and self._running:
                self.set_waiting_foreground(True)

    def defer_plan_for_refocus(
        self, plan: ClickPlan, *, settle_seconds: float = 0.15
    ) -> None:
        """Roll back an unattempted plan after verified focus handback and require fresh frames."""
        with self._lock:
            if self._in_flight != plan:
                return
            self._in_flight = None
            self._rollback_unattempted_plan(plan)
            preserved_select_attempts = self._select_attempts
            self._reset_turn_state()
            self._select_attempts = preserved_select_attempts
            if self._enabled and self._running:
                now = self._clock()
                self._frame_floor = now + max(0.0, float(settle_seconds))
                if self._turn is not None:
                    self._phase = "waiting_frame"
                    self._message = f"已恢复游戏前台 · 复核：{self._turn.label or self._turn.action}"
                elif self._awaiting_rematch_from is not None:
                    self._phase = "awaiting_new_game"
                    self._message = self._awaiting_new_game_message()
                elif self._game_phase in _TERMINAL_PHASES and self._continue_mode != "single":
                    self._phase = "waiting_settlement"
                    self._message = "已恢复游戏前台 · 重新确认结算按钮"
                else:
                    self._phase = "armed"
                    self._message = self._armed_message()

    def _rollback_unattempted_plan(self, plan: ClickPlan) -> None:
        if plan.kind == "select":
            self._select_attempts = max(0, self._select_attempts - 1)
        elif plan.kind in ("play", "pass"):
            try:
                self._submitted.remove(plan.turn_key)
            except ValueError:
                pass
        elif plan.kind in ("no_double", "double_2x"):
            try:
                self._no_doubled_games.remove(plan.turn_key[:2])
            except ValueError:
                pass
        elif plan.kind == "rematch":
            if plan.request_key == (*plan.turn_key[:2], -2, "rematch_retry"):
                try:
                    self._post_popup_rematched_games.remove(plan.turn_key[:2])
                except ValueError:
                    pass
            else:
                try:
                    self._rematched_games.remove(plan.turn_key[:2])
                except ValueError:
                    pass
        elif plan.kind == "dismiss_popup":
            if self._in_flight_popup_prev is not None:
                p_key, p_val = self._in_flight_popup_prev
                if p_val is None:
                    self._popup_dismiss_state.pop(p_key, None)
                else:
                    self._popup_dismiss_state[p_key] = p_val
                self._in_flight_popup_prev = None

    def _pause(self, reason: str, detail: str = "") -> None:
        self._enabled = False
        self._stop_after_game = False
        self._in_flight = None
        self._awaiting_turn = None
        self._awaiting_kind = None
        self._settlement_since = 0.0
        self._awaiting_rematch_from = None
        self._awaiting_rematch_since = 0.0
        self._awaiting_rematch_is_team = False
        self._awaiting_rematch_label = ""
        self._awaiting_rematch_was_captain_switch = False
        self._reset_turn_state()
        self._last_pause_reason = str(reason or "")
        clean_detail = str(detail or "").strip()[:160]
        self._last_pause_detail = clean_detail
        if reason != "user_stop":
            self._pauses += 1
        self._phase = "off" if reason == "user_stop" else "paused"
        if clean_detail:
            if reason == "window_not_foreground" and not clean_detail.startswith("大掼蛋"):
                self._message = f"大掼蛋窗口未在前台（{clean_detail}），请切回前台后重新开启"
            elif reason == "guard_closed" and not clean_detail.startswith("回合"):
                self._message = f"回合或窗口状态已变更（{clean_detail}），已暂停"
            else:
                self._message = clean_detail
        else:
            self._message = _PAUSE_MESSAGES.get(reason, "自动出牌已暂停")

    def _reset_turn_state(self) -> None:
        self._stability.reset()
        self._last_pass_box = None
        self._fallback_play_box = None
        self._last_no_double_box = None
        self._last_double_box = None
        self._double_wait_since = 0.0
        self._last_rematch_box = None
        self._last_rematch_since = 0.0
        self._last_popup_close_box = None
        self._last_seat_confirm_key = None
        self._last_seat_confirm_box = None
        self._select_attempts = 0
        self._waiting_hand_since = 0.0
        self._in_flight = None
        self._in_flight_popup_prev = None

    def set_game_state(
        self,
        session_id: str,
        game_id: str,
        phase: str,
        *,
        history_len: int = 0,
        seat_confirmed: bool = True,
        state_version: int = 0,
        free_lead: bool = False,
        current_seat_acted: bool = False,
        opening_hand: tuple[int, ...] | list[int] | None = None,
        opening_level: int | None = None,
        exchange_status: str | None = None,
        partner_opening_hand: tuple[int, ...] | list[int] | None = None,
        opp_has_4x: bool | None = None,
        both_opps_acted: bool | None = None,
    ) -> None:
        """Update current game identity, opening context, and lifecycle phase."""
        with self._lock:
            new_key = (session_id, game_id) if (session_id and game_id) else None
            prev_key = self._game_key
            prev_phase = self._game_phase
            prev_sv = self._game_state_version
            self._game_key = new_key
            self._game_phase = phase or ""
            self._game_history_len = max(0, int(history_len))
            self._seat_confirmed = bool(seat_confirmed)
            self._game_state_version = int(state_version)
            self._game_free_lead = bool(free_lead)
            self._current_seat_acted = bool(current_seat_acted)
            if new_key != prev_key or self._game_state_version != prev_sv or self._seat_confirmed:
                self._last_seat_confirm_key = None
                self._last_seat_confirm_box = None

            if new_key is not None and new_key != prev_key:
                self._settlement_since = 0.0
                self._last_no_double_box = None
                self._last_double_box = None
                self._double_wait_since = 0.0
                self._opening_hand = ()
                self._opening_level = 0
                self._exchange_status = "none"
                self._partner_opening_hand = ()
                self._opp_has_4x = False
                self._both_opps_acted = False
                self._double_first_seen_at = 0.0
                self._double_target_wait_s = 0.0
                self._double_both_opps_deadline = 0.0
                self._current_double_decision = ""
                self._current_opening_strength = None
                self._last_rematch_box = None
                self._last_rematch_since = 0.0
                self._last_popup_close_box = None
                self._popup_dismiss_floor = 0.0
                self._arm_settled_key = None
                self._consecutive_ack_timeouts = 0
                self._team_rematch_rewait_count = 0
                self._reset_captain_votes_locked()
                if self._awaiting_rematch_from is not None and new_key != self._awaiting_rematch_from:
                    self._awaiting_rematch_from = None
                    self._awaiting_rematch_since = 0.0
                    self._awaiting_rematch_is_team = False
                    self._awaiting_rematch_label = ""
                    self._awaiting_rematch_was_captain_switch = False
                    self._frame_floor = self._clock()
                    if self._enabled and self._turn is None:
                        self._phase = "armed"
                        self._message = self._armed_message()

            if opening_hand is not None:
                self._opening_hand = tuple(int(c) for c in opening_hand)
            if opening_level is not None:
                self._opening_level = int(opening_level)
            if exchange_status is not None:
                self._exchange_status = str(exchange_status or "none")
            if partner_opening_hand is not None:
                p_codes = tuple(int(c) for c in partner_opening_hand)
                if len(p_codes) == 27:
                    self._partner_opening_hand = p_codes
                elif not p_codes and self._game_phase == "waiting_start":
                    self._partner_opening_hand = ()
            if opp_has_4x is not None:
                self._opp_has_4x = bool(opp_has_4x)
            if both_opps_acted is not None:
                self._both_opps_acted = bool(both_opps_acted)

            if new_key is not None and self._game_phase in _TERMINAL_PHASES:
                if new_key not in self._completed_games and new_key != self._arm_settled_key:
                    self._completed_games.append(new_key)
                    if self._enabled:
                        self._games_completed += 1
                        if self._stop_after_game:
                            self._enabled = False
                            self._stop_after_game = False
                            self._in_flight = None
                            self._awaiting_turn = None
                            self._awaiting_kind = None
                            self._settlement_since = 0.0
                            self._awaiting_rematch_from = None
                            self._awaiting_rematch_since = 0.0
                            self._reset_turn_state()
                            self._phase = "completed"
                            self._message = "本局已完成，已自动停止"
                            return
                        if self._continue_mode == "single":
                            self._enabled = False
                            self._in_flight = None
                            self._awaiting_turn = None
                            self._awaiting_kind = None
                            self._settlement_since = 0.0
                            self._awaiting_rematch_from = None
                            self._awaiting_rematch_since = 0.0
                            self._reset_turn_state()
                            self._phase = "completed"
                            self._message = "本局已完成，已自动停止（仅本局模式）"
                            return
                        if self._continue_mode == "count" and self._games_completed >= self._game_limit:
                            self._enabled = False
                            self._in_flight = None
                            self._awaiting_turn = None
                            self._awaiting_kind = None
                            self._settlement_since = 0.0
                            self._awaiting_rematch_from = None
                            self._awaiting_rematch_since = 0.0
                            self._reset_turn_state()
                            self._phase = "completed"
                            self._message = f"已完成 {self._games_completed}/{self._game_limit} 局自动对局，已停止"
                            return
                if not self._enabled:
                    return
                if self._continue_mode == "single":
                    if self._turn is None and self._in_flight is None:
                        self._phase = "armed"
                        self._message = "等待新局开始（仅本局模式不自动续局）"
                    return
                if self._external_rematch_active:
                    self._pause("rematch_conflict")
                    return
                if (
                    new_key not in self._rematched_games
                    and self._awaiting_rematch_from is None
                    and self._in_flight is None
                ):
                    now = self._clock()
                    if self._settlement_since == 0.0 or prev_phase not in _TERMINAL_PHASES:
                        self._settlement_since = now
                        self._frame_floor = max(self._frame_floor, now)
                    self._phase = "waiting_settlement"
                    self._message = self._settlement_wait_message()

    def set_turn(self, turn: TurnContext | None) -> None:
        """Bind a verified DanKS recommendation for the current turn, or None when turn ends."""
        with self._lock:
            previous_key = self._turn.turn_key if self._turn is not None else None
            new_key = turn.turn_key if turn is not None else None
            if self._awaiting_turn is not None and new_key != self._awaiting_turn:
                if self._awaiting_kind == "play":
                    self._plays += 1
                elif self._awaiting_kind == "pass":
                    self._passes += 1
                self._awaiting_turn = None
                self._awaiting_kind = None
                self._consecutive_ack_timeouts = 0
            if turn is not None and self._turn is not None and turn.request_key == self._turn.request_key:
                return
            self._turn = turn
            if new_key != previous_key:
                self._reset_turn_state()
                self._frame_floor = self._clock()
            if not self._enabled:
                return
            if turn is None:
                if self._awaiting_rematch_from is not None:
                    self._phase = "awaiting_new_game"
                    self._message = self._awaiting_new_game_message()
                elif self._game_phase in _TERMINAL_PHASES and self._continue_mode != "single":
                    self._phase = "waiting_settlement"
                    self._message = self._settlement_wait_message()
                else:
                    self._phase = "armed"
                    self._message = self._armed_message()
            elif turn.turn_key in self._submitted:
                self._phase = "awaiting_ack"
                self._message = "本回合已提交，等待牌桌确认"
            else:
                self._phase = "waiting_frame"
                self._message = f"准备执行：{turn.label or turn.action}"

    def frame_needs(self) -> tuple[bool, bool, bool]:
        """Return (need_play, need_no_double, need_settlement) to avoid idle frame work."""
        with self._lock:
            if (
                not self._enabled
                or not self._running
                or self._in_flight is not None
                or self._awaiting_turn is not None
            ):
                return (False, False, False)
            need_play = (
                self._turn is not None
                and self._turn.turn_key not in self._submitted
            )
            need_no_double = (
                self._auto_no_double
                and self._game_key is not None
                and self._game_phase not in _TERMINAL_PHASES
                and self._game_history_len == 0
                and self._game_key not in self._no_doubled_games
            )
            need_settlement = (
                self._turn is None
                and self._continue_mode != "single"
                and not self._external_rematch_active
                and self._game_key is not None
                and self._game_phase in _TERMINAL_PHASES
                and self._game_key not in self._rematched_games
                and self._awaiting_rematch_from is None
            )
            return (need_play, need_no_double, need_settlement)

    def needs_rematch_watch(self) -> bool:
        """True while awaiting a fresh deal after clicking '再来一局'."""
        with self._lock:
            return bool(
                self._enabled
                and self._running
                and self._in_flight is None
                and self._awaiting_rematch_from is not None
            )

    def needs_ack_watch(self) -> bool:
        """True while awaiting protocol confirmation after submitting play/pass."""
        with self._lock:
            return bool(
                self._enabled
                and self._running
                and self._in_flight is None
                and self._awaiting_turn is not None
            )

    def awaiting_turn_key(self) -> tuple[str, str, int] | None:
        """Return the (session_id, game_id, state_version) awaiting protocol ack, if any."""
        with self._lock:
            return self._awaiting_turn

    def observe_rematch_watch(self, scene: Scene | None) -> bool:
        """Pause immediately if a blocking modal, lobby, or replay interrupts rematch wait."""
        with self._lock:
            if not self.needs_rematch_watch() or scene is None:
                return False
            if scene.kind == "other" and scene.reason in _EXIT_SCENE_REASONS:
                self._pause("exit_scene")
                return True
            return False

    def needs_seat_confirm(self) -> bool:
        """True when active game lacks pre-start 3019 seat confirmation in opening round.

        Strictly read-only visual verification (never emits mouse/keyboard input),
        so it runs whenever capture is active even if auto-play is disabled.
        """
        with self._lock:
            if (
                not self._running
                or self._in_flight is not None
                or self._awaiting_turn is not None
                or self._turn is not None
                or self._game_key is None
                or self._game_phase != "active"
                or self._seat_confirmed
                or self._game_history_len > 3
                or self._current_seat_acted
            ):
                return False
            req_key = (self._game_key[0], self._game_key[1], self._game_state_version)
            return req_key not in self._seat_confirmed_requests

    def observe_seat_confirm(self, obs: AutoPlayObservation) -> tuple[str, int, bool] | None:
        """Verify two consecutive stable active-turn button frames to confirm own seat."""
        with self._lock:
            if not self.needs_seat_confirm():
                self._last_seat_confirm_key = None
                self._last_seat_confirm_box = None
                return None
            now = self._clock()
            if obs.captured_at < self._frame_floor or now - obs.captured_at > FRAME_MAX_AGE_SECONDS:
                return None
            assert self._game_key is not None
            buttons = obs.buttons
            if self._game_free_lead:
                if buttons.layout != "lead" or buttons.play_box is None:
                    self._last_seat_confirm_key = None
                    self._last_seat_confirm_box = None
                    return None
                anchor_box = buttons.play_box
            else:
                if buttons.layout not in ("follow", "forced_pass") or buttons.pass_box is None:
                    self._last_seat_confirm_key = None
                    self._last_seat_confirm_box = None
                    return None
                anchor_box = buttons.pass_box
            cand_key = (
                self._game_key[0],
                self._game_key[1],
                self._game_state_version,
                self._game_free_lead,
            )
            if self._last_seat_confirm_key != cand_key or not _boxes_close(
                self._last_seat_confirm_box, anchor_box
            ):
                self._last_seat_confirm_key = cand_key
                self._last_seat_confirm_box = anchor_box
                return None
            self._last_seat_confirm_key = None
            self._last_seat_confirm_box = None
            self._seat_confirmed_requests.append(
                (self._game_key[0], self._game_key[1], self._game_state_version)
            )
            return (self._game_key[1], self._game_state_version, self._game_free_lead)

    def tick(self) -> None:
        with self._lock:
            if not self._enabled:
                return
            now = self._clock()
            if self._awaiting_turn is not None:
                if now - self._awaiting_since >= ACK_TIMEOUT_SECONDS:
                    if (
                        self._unattended_resilience
                        and self._consecutive_ack_timeouts + 1 < UNATTENDED_MAX_CONSECUTIVE_ACK_TIMEOUTS
                    ):
                        self._consecutive_ack_timeouts += 1
                        self._unattended_recoveries += 1
                        self._awaiting_turn = None
                        self._awaiting_kind = None
                        self._awaiting_since = 0.0
                        self._turn = None
                        self._reset_turn_state()
                        self._phase = "armed"
                        self._message = "出牌回执超时已跳过本手，等待局面同步自动恢复"
                        return
                    self._pause("ack_timeout")
                    return
            if self._awaiting_rematch_from is not None:
                timeout_s = (
                    TEAM_REMATCH_NEW_GAME_TIMEOUT_SECONDS
                    if self._awaiting_rematch_is_team
                    else REMATCH_NEW_GAME_TIMEOUT_SECONDS
                )
                if now - self._awaiting_rematch_since >= timeout_s:
                    if (
                        self._unattended_resilience
                        and self._awaiting_rematch_is_team
                        and self._team_rematch_rewait_count < UNATTENDED_TEAM_REMATCH_REWAIT_LIMIT
                    ):
                        self._team_rematch_rewait_count += 1
                        self._unattended_recoveries += 1
                        self._awaiting_rematch_since = now
                        self._message = (
                            f"队友准备较慢，继续等待新局发牌"
                            f"（第 {self._team_rematch_rewait_count}/{UNATTENDED_TEAM_REMATCH_REWAIT_LIMIT} 次续等）"
                        )
                        return
                    timeout_detail = (
                        f"已点击「{self._awaiting_rematch_label or '再来一局'}」但超时未收到新局发牌（可能队友未准备），已暂停"
                        if self._awaiting_rematch_is_team
                        else ""
                    )
                    self._pause("rematch_timeout", detail=timeout_detail)
                    return
            if (
                self._settlement_since > 0.0
                and self._phase != "waiting_foreground"
                and self._continue_mode != "single"
                and self._game_key is not None
                and self._game_phase in _TERMINAL_PHASES
                and self._game_key not in self._rematched_games
                and self._in_flight is None
                and self._awaiting_rematch_from is None
            ):
                if now - self._settlement_since >= SETTLEMENT_WAIT_TIMEOUT_SECONDS:
                    self._pause("settlement_timeout")

    def observe(self, obs: AutoPlayObservation) -> ClickPlan | None:
        """Process one window observation and optionally return the next ClickPlan."""
        with self._lock:
            self.tick()
            if not self._enabled or not self._running:
                return None
            if self._in_flight is not None or self._awaiting_turn is not None:
                return None
            now = self._clock()
            if obs.captured_at < self._frame_floor or now - obs.captured_at > FRAME_MAX_AGE_SECONDS:
                return None
            if obs.captain_signal:
                self._record_captain_signal_locked(obs.captain_signal)

            need_play, need_no_double, need_settlement = self.frame_needs()

            if need_no_double:
                plan = self._step_opening_double(obs)
                if plan is not None or obs.buttons.layout == "double":
                    return plan

            if need_play and self._turn is not None:
                turn = self._turn
                if turn.action == "pass":
                    return self._step_pass(turn, obs)
                return self._step_play(turn, obs)

            if need_settlement:
                return self._step_rematch(obs)

            if self.needs_rematch_watch():
                return self._step_rematch_watch(obs)

            return None

    def _draw_late_double_wait_seconds(self) -> float:
        u1 = max(0.0, min(0.999999, float(self._double_delay_rng())))
        u2 = max(0.0, min(1.0, float(self._double_delay_rng())))
        if u1 < LATE_DOUBLE_MAIN_PROB:
            raw = LATE_DOUBLE_MAIN_MIN_SECONDS + u2 * (
                LATE_DOUBLE_MAIN_MAX_SECONDS - LATE_DOUBLE_MAIN_MIN_SECONDS
            )
        else:
            raw = LATE_DOUBLE_EARLY_MIN_SECONDS + u2 * (
                LATE_DOUBLE_EARLY_MAX_SECONDS - LATE_DOUBLE_EARLY_MIN_SECONDS
            )
        return min(LATE_DOUBLE_HARD_DEADLINE_SECONDS, max(0.0, raw))

    def _step_opening_double(self, obs: AutoPlayObservation) -> ClickPlan | None:
        buttons = obs.buttons
        if (
            buttons.layout != "double"
            or not buttons.no_double_enabled
            or buttons.no_double_box is None
            or self._game_key is None
        ):
            self._last_no_double_box = None
            self._last_double_box = None
            self._double_wait_since = 0.0
            return None

        if self._double_mode == "manual":
            self._last_no_double_box = None
            self._last_double_box = None
            self._double_wait_since = 0.0
            return None

        now = self._clock()
        late_urgent = False
        if self._late_random_double_delay:
            if self._double_first_seen_at <= 0.0:
                self._double_first_seen_at = now
                self._double_target_wait_s = self._draw_late_double_wait_seconds()
                self._double_both_opps_deadline = 0.0
            hard_at = self._double_first_seen_at + LATE_DOUBLE_HARD_DEADLINE_SECONDS
            target_at = min(hard_at, self._double_first_seen_at + self._double_target_wait_s)
            if self._both_opps_acted and self._double_both_opps_deadline <= 0.0:
                u3 = max(0.0, min(1.0, float(self._double_delay_rng())))
                extra = LATE_DOUBLE_BOTH_OPPS_EXTRA_MIN_SECONDS + u3 * (
                    LATE_DOUBLE_BOTH_OPPS_EXTRA_MAX_SECONDS
                    - LATE_DOUBLE_BOTH_OPPS_EXTRA_MIN_SECONDS
                )
                self._double_both_opps_deadline = min(target_at, hard_at, now + extra)
            if self._double_both_opps_deadline > 0.0:
                target_at = min(target_at, self._double_both_opps_deadline)
            if now < target_at:
                # Keep button box stability warm so we click promptly once delay expires.
                self._last_no_double_box = buttons.no_double_box
                if buttons.double_enabled and buttons.double_box is not None:
                    self._last_double_box = buttons.double_box
                else:
                    self._last_double_box = None
                rem_s = max(0.0, target_at - now)
                self._phase = "confirming_button"
                self._message = f"观察加倍局面（剩 {rem_s:.1f}s）"
                return None
            late_urgent = now >= hard_at

        decision = evaluate_opening_double(
            self._opening_hand,
            self._opening_level,
            mode=self._double_mode,
            exchange_status=self._exchange_status,
            threshold=self._double_threshold,
            partner_hand=self._partner_opening_hand or None,
            opp_has_4x=self._opp_has_4x,
            dual_team_enabled=self._dual_team_double,
            team_threshold=self._dual_team_threshold,
            opp_4x_brake_delta=self._dual_opp_4x_brake_delta,
        )
        if decision.action == "none":
            self._last_no_double_box = None
            self._last_double_box = None
            self._double_wait_since = 0.0
            return None

        wants_double = decision.action == "double_2x"
        final_decision = decision.decision
        final_reason = decision.reason

        if wants_double and (self._game_phase != "waiting_start" or self._game_history_len > 0):
            wants_double = False
            final_decision = "fallback_no_double"
            final_reason = "phase_invalid"

        prev_nd = self._last_no_double_box
        self._last_no_double_box = buttons.no_double_box
        nd_stable = _boxes_close(prev_nd, buttons.no_double_box)

        if wants_double:
            if buttons.double_enabled and buttons.double_box is not None:
                prev_db = self._last_double_box
                self._last_double_box = buttons.double_box
                fallback_limit = (
                    LATE_DOUBLE_URGENT_FALLBACK_SECONDS
                    if late_urgent
                    else DOUBLE_BUTTON_FALLBACK_SECONDS
                )
                if _boxes_close(prev_db, buttons.double_box, tol=6):
                    self._double_wait_since = 0.0
                    point = _center_in_screen(obs.window_rect, buttons.double_box)
                    turn_key = (*self._game_key, -1)
                    req_key = (*self._game_key, -1, "double_2x")
                    score_txt = f"{decision.score:.2f}" if decision.score is not None else ""
                    plan = ClickPlan(
                        "double_2x",
                        (point,),
                        turn_key,
                        req_key,
                        f"加倍×2 ({score_txt})" if score_txt else "加倍×2",
                        double_mode=decision.mode,
                        double_decision="double_2x",
                        double_reason=decision.reason,
                        opening_strength=decision.score,
                    )
                    self._in_flight = plan
                    self._no_doubled_games.append(self._game_key)
                    self._phase = "submitting"
                    self._message = (
                        f"强牌 {score_txt} 分 · 正在点击「加倍×2」"
                        if score_txt
                        else "强牌 · 正在点击「加倍×2」"
                    )
                    return plan
                if self._double_wait_since <= 0.0:
                    self._double_wait_since = now
                if now - self._double_wait_since >= fallback_limit and nd_stable:
                    final_decision = "fallback_no_double"
                    final_reason = "double_unstable_fallback"
                else:
                    self._phase = "confirming_button"
                    self._message = "正在确认「加倍×2」按钮稳定"
                    return None
            else:
                self._last_double_box = None
                self._double_wait_since = 0.0
                final_decision = "fallback_no_double"
                final_reason = buttons.double_guard_reason or (
                    "double_disabled_grey" if buttons.double_box is not None else "double_unverified"
                )
        elif final_decision == "dry_run_would_double":
            if not (buttons.double_enabled and buttons.double_box is not None):
                guard = buttons.double_guard_reason or "double_unverified"
                final_reason = f"{final_reason}|{guard}"

        if not nd_stable:
            self._phase = "confirming_button"
            self._message = "正在确认「不加倍」按钮稳定"
            return None

        self._double_wait_since = 0.0
        point = _center_in_screen(obs.window_rect, buttons.no_double_box)
        turn_key = (*self._game_key, -1)
        req_key = (*self._game_key, -1, "no_double")
        plan = ClickPlan(
            "no_double",
            (point,),
            turn_key,
            req_key,
            "不加倍",
            double_mode=decision.mode,
            double_decision=final_decision,
            double_reason=final_reason,
            opening_strength=decision.score,
        )
        self._in_flight = plan
        self._no_doubled_games.append(self._game_key)
        self._phase = "submitting"
        if final_decision == "dry_run_would_double" and decision.score is not None:
            self._message = f"干跑演练 {decision.score:.2f} 分（应加倍）· 正在点击「不加倍」"
        elif final_decision == "fallback_no_double":
            self._message = f"安全降级（{final_reason}）· 正在点击「不加倍」"
        else:
            self._message = "正在点击「不加倍」"
        return plan

    def _maybe_dismiss_popup(self, obs: AutoPlayObservation) -> ClickPlan | None:
        scene = obs.settlement_scene
        if (
            scene is None
            or self._game_key is None
            or scene.kind != "other"
            or scene.reason not in _DISMISSIBLE_POPUP_REASONS
            or scene.button is None
        ):
            self._last_popup_close_box = None
            return None
        self._last_rematch_box = None
        self._last_rematch_since = 0.0
        total, last_reason, last_box, same_spot = self._popup_dismiss_state.get(
            self._game_key, (0, "", None, 0)
        )
        if total >= MAX_POPUP_DISMISSALS_PER_GAME:
            self._last_popup_close_box = None
            return None
        same_as_last = (
            last_reason == scene.reason
            and last_box is not None
            and _boxes_close(last_box, scene.button, tol=12)
        )
        if same_as_last and same_spot >= MAX_SAME_POPUP_DISMISSALS:
            self._last_popup_close_box = None
            return None
        if obs.captured_at < self._popup_dismiss_floor:
            self._last_popup_close_box = None
            return None
        prev = self._last_popup_close_box
        self._last_popup_close_box = scene.button
        is_promo = scene.reason == "settlement_promo_popup"
        if not _boxes_close(prev, scene.button):
            self._phase = "confirming_settlement"
            self._message = (
                "检测到买豆促销弹窗，正在确认关闭按钮"
                if is_promo
                else "检测到结算广告弹窗，正在确认关闭按钮"
            )
            return None
        point = _center_in_screen(obs.window_rect, scene.button)
        next_total = total + 1
        next_same = (same_spot + 1) if same_as_last else 1
        turn_key = (*self._game_key, -3)
        req_key = (*self._game_key, -3, f"dismiss_popup_{next_total}")
        label = "关闭促销弹窗" if is_promo else "关闭结算弹窗"
        plan = ClickPlan("dismiss_popup", (point,), turn_key, req_key, label)
        self._in_flight = plan
        prev_entry = self._popup_dismiss_state.get(self._game_key)
        self._in_flight_popup_prev = (self._game_key, prev_entry)
        self._popup_dismiss_state[self._game_key] = (
            next_total,
            scene.reason,
            scene.button,
            next_same,
        )
        while len(self._popup_dismiss_state) > 128:
            self._popup_dismiss_state.pop(next(iter(self._popup_dismiss_state)))
        self._phase = "submitting"
        suffix = f"（第 {next_total} 个）" if next_total > 1 else ""
        self._message = f"正在{label}{suffix}"
        return plan

    def _step_rematch(self, obs: AutoPlayObservation) -> ClickPlan | None:
        scene = obs.settlement_scene
        if scene is None or self._game_key is None:
            return None
        if scene.kind == "other" and scene.reason in _EXIT_SCENE_REASONS:
            self._pause("exit_scene")
            return None
        if (
            scene.kind == "other"
            and scene.reason in _DISMISSIBLE_POPUP_REASONS
            and scene.button is not None
        ):
            return self._maybe_dismiss_popup(obs)
        self._last_popup_close_box = None
        target_box, btn_label, is_team = _settlement_target_and_label(
            scene, team_role=self._effective_team_role_locked()
        )
        if (
            scene.kind != "settlement"
            or scene.reason not in _VERIFIED_SETTLEMENT_REASONS
            or target_box is None
        ):
            self._last_rematch_box = None
            self._last_rematch_since = 0.0
            return None
        prev = self._last_rematch_box
        self._last_rematch_box = target_box
        now = self._clock()
        if not _boxes_close(prev, target_box):
            self._last_rematch_since = now
            self._phase = "confirming_settlement"
            self._message = f"正在确认结算页「{btn_label}」按钮稳定"
            return None
        if self._last_rematch_since <= 0.0:
            self._last_rematch_since = now
        if now - self._last_rematch_since + 1e-9 < SETTLEMENT_SETTLE_SECONDS:
            self._phase = "confirming_settlement"
            self._message = f"正在确认结算页「{btn_label}」按钮稳定"
            return None
        point = _center_in_screen(obs.window_rect, target_box)
        turn_key = (*self._game_key, -2)
        req_key = (*self._game_key, -2, "rematch")
        plan = ClickPlan("rematch", (point,), turn_key, req_key, btn_label, is_team_rematch=is_team)
        self._in_flight = plan
        self._rematched_games.append(self._game_key)
        self._phase = "submitting"
        self._message = f"正在点击「{btn_label}」"
        return plan

    def _step_rematch_watch(self, obs: AutoPlayObservation) -> ClickPlan | None:
        """Watch post-switch frames for blocking dialogs, promo modals, or a single stale-settlement retry."""
        scene = obs.settlement_scene
        if scene is None or self._game_key is None:
            self._last_rematch_box = None
            self._last_rematch_since = 0.0
            return None
        if scene.kind == "other" and scene.reason in _EXIT_SCENE_REASONS:
            self._last_rematch_box = None
            self._last_rematch_since = 0.0
            self._pause("exit_scene")
            return None
        if (
            scene.kind == "other"
            and scene.reason in _DISMISSIBLE_POPUP_REASONS
            and scene.button is not None
            and self._game_key not in self._post_popup_rematched_games
        ):
            return self._maybe_dismiss_popup(obs)
        self._last_popup_close_box = None
        now = self._clock()
        retry_role = self._effective_team_role_locked()
        # Belt-and-suspenders anti-deadlock fallback: if auto-detected captain clicked
        # '换对手' and >=5s later the exact same settlement sheet still hasn't left
        # (with no promo popup), degrade the single bounded retry to '再来一局'.
        if (
            self._team_settlement_role == "auto"
            and self._awaiting_rematch_was_captain_switch
            and scene.reason == "verified_team_settlement"
        ):
            retry_role = "teammate"
        target_box, btn_label, is_team = _settlement_target_and_label(
            scene, team_role=retry_role
        )
        if (
            self._awaiting_rematch_from == self._game_key
            and self._game_phase in _TERMINAL_PHASES
            and self._game_key not in self._post_popup_rematched_games
            and now - self._awaiting_rematch_since >= REMATCH_STALE_RETRY_SECONDS
            and scene.kind == "settlement"
            and scene.reason in _VERIFIED_SETTLEMENT_REASONS
            and target_box is not None
        ):
            prev = self._last_rematch_box
            self._last_rematch_box = target_box
            if not _boxes_close(prev, target_box):
                self._last_rematch_since = now
                self._phase = "confirming_settlement"
                self._message = f"结算页未跳转，正在复核补点「{btn_label}」"
                return None
            if self._last_rematch_since <= 0.0:
                self._last_rematch_since = now
            if now - self._last_rematch_since + 1e-9 < SETTLEMENT_SETTLE_SECONDS:
                self._phase = "confirming_settlement"
                self._message = f"结算页未跳转，正在复核补点「{btn_label}」"
                return None
            point = _center_in_screen(obs.window_rect, target_box)
            turn_key = (*self._game_key, -2)
            req_key = (*self._game_key, -2, "rematch_retry")
            plan = ClickPlan("rematch", (point,), turn_key, req_key, btn_label, is_team_rematch=is_team)
            self._in_flight = plan
            self._post_popup_rematched_games.append(self._game_key)
            self._phase = "submitting"
            self._message = f"正在补点「{btn_label}」"
            return plan
        self._last_rematch_box = None
        self._last_rematch_since = 0.0
        if self._phase == "confirming_settlement" and self._awaiting_rematch_from is not None:
            self._phase = "awaiting_new_game"
            self._message = self._awaiting_new_game_message()
        return None

    def _step_pass(self, turn: TurnContext, obs: AutoPlayObservation) -> ClickPlan | None:
        if turn.free_lead:
            self._pause("free_lead_pass")
            return None
        buttons = obs.buttons
        if not buttons.pass_enabled or buttons.pass_box is None:
            self._last_pass_box = None
            self._phase = "waiting_button"
            self._message = "等待「不出 / 要不起」按钮出现"
            return None
        btn_name = "要不起" if buttons.layout == "forced_pass" else "不出"
        prev = self._last_pass_box
        self._last_pass_box = buttons.pass_box
        if not _boxes_close(prev, buttons.pass_box):
            self._phase = "confirming_button"
            self._message = f"正在确认「{btn_name}」按钮稳定"
            return None
        point = _center_in_screen(obs.window_rect, buttons.pass_box)
        plan = ClickPlan("pass", (point,), turn.turn_key, turn.request_key, turn.label or btn_name)
        self._in_flight = plan
        self._submitted.append(turn.turn_key)
        self._phase = "submitting"
        self._message = f"正在点击「{btn_name}」"
        return plan

    def _unattended_fallback_pass_or_skip(
        self,
        turn: TurnContext,
        obs: AutoPlayObservation,
        *,
        pass_label: str,
        skip_message: str,
    ) -> ClickPlan | None:
        buttons = obs.buttons
        if not turn.free_lead and buttons.pass_enabled and buttons.pass_box is not None:
            prev = self._last_pass_box
            self._last_pass_box = buttons.pass_box
            if not _boxes_close(prev, buttons.pass_box):
                self._phase = "confirming_button"
                self._message = "视觉异常 · 正在确认「不出」按钮以防托管"
                return None
            point = _center_in_screen(obs.window_rect, buttons.pass_box)
            plan = ClickPlan("pass", (point,), turn.turn_key, turn.request_key, pass_label)
            self._in_flight = plan
            self._submitted.append(turn.turn_key)
            self._unattended_recoveries += 1
            self._phase = "submitting"
            self._message = f"正在点击「不出」（{pass_label}）"
            return plan
        self._submitted.append(turn.turn_key)
        self._turn = None
        self._reset_turn_state()
        self._unattended_recoveries += 1
        self._phase = "armed"
        self._message = skip_message
        return None

    def _step_play(self, turn: TurnContext, obs: AutoPlayObservation) -> ClickPlan | None:
        now = self._clock()
        stable = self._stability.observe(obs.reading)
        if not stable.readable:
            if self._waiting_hand_since <= 0.0:
                self._waiting_hand_since = now
            waited = now - self._waiting_hand_since
            if self._unattended_resilience and stable.wait_reason != "hand_obscured":
                buttons = obs.buttons
                if (
                    not turn.free_lead
                    and waited >= STALLED_PLAY_PASS_FALLBACK_SECONDS
                    and buttons.pass_enabled
                    and buttons.pass_box is not None
                ):
                    return self._unattended_fallback_pass_or_skip(
                        turn,
                        obs,
                        pass_label="核对超时·防托管不出",
                        skip_message="手牌核对超时已跳过本手，等待下回合恢复",
                    )
                if (
                    turn.free_lead
                    and self._select_attempts >= 1
                    and waited >= STALLED_FREE_LEAD_PLAY_FALLBACK_SECONDS
                    and buttons.play_enabled
                    and buttons.play_box is not None
                ):
                    prev_pb = self._fallback_play_box
                    self._fallback_play_box = buttons.play_box
                    if _boxes_close(prev_pb, buttons.play_box):
                        point = _center_in_screen(obs.window_rect, buttons.play_box)
                        plan = ClickPlan(
                            "play",
                            (point,),
                            turn.turn_key,
                            turn.request_key,
                            turn.label or "核对超时·防托管出牌",
                        )
                        self._in_flight = plan
                        self._submitted.append(turn.turn_key)
                        self._unattended_recoveries += 1
                        self._phase = "submitting"
                        self._message = "核对超时且已选合法牌 · 防托管直接点击「出牌」"
                        return plan
            self._phase = "waiting_hand"
            if waited >= 6.0 and stable.wait_reason != "hand_obscured":
                self._message = "手牌核对持续异常，可手动出牌接管（F9 急停）"
            else:
                self._message = (
                    "手牌被遮挡，等待恢复" if stable.wait_reason == "hand_obscured"
                    else "正在核对手牌位置"
                )
            return None
        selection = obs.selection
        if selection is None or selection.status not in ("match", "mismatch"):
            if self._waiting_hand_since <= 0.0:
                self._waiting_hand_since = now
            waited = now - self._waiting_hand_since
            if (
                self._unattended_resilience
                and not turn.free_lead
                and waited >= STALLED_PLAY_PASS_FALLBACK_SECONDS
                and obs.buttons.pass_enabled
                and obs.buttons.pass_box is not None
            ):
                return self._unattended_fallback_pass_or_skip(
                    turn,
                    obs,
                    pass_label="核对超时·防托管不出",
                    skip_message="手牌同步超时已跳过本手，等待下回合恢复",
                )
            self._phase = "waiting_hand"
            if waited >= 6.0:
                self._message = "手牌核对持续异常，可手动出牌接管（F9 急停）"
            else:
                self._message = "等待窗口手牌与牌局同步"
            return None
        self._waiting_hand_since = 0.0
        self._fallback_play_box = None

        buttons = obs.buttons
        if buttons.play_box is None:
            self._phase = "waiting_button"
            self._message = "等待「出牌」按钮出现"
            return None

        if selection.status == "mismatch":
            if self._select_attempts >= MAX_SELECT_ATTEMPTS:
                if self._unattended_resilience:
                    return self._unattended_fallback_pass_or_skip(
                        turn,
                        obs,
                        pass_label="选牌异常·防托管不出",
                        skip_message="本手选牌异常已跳过，等待下回合自动恢复",
                    )
                self._pause("selection_failed")
                return None
            raised = {idx for idx, card in enumerate(stable.cards) if card.raised}
            wanted = set(selection.target_slots)
            to_toggle = sorted((wanted - raised) | (raised - wanted))
            if not to_toggle:
                return None
            points = tuple(
                _center_in_screen(obs.window_rect, stable.cards[idx].corner) for idx in to_toggle
            )
            self._select_attempts += 1
            plan = ClickPlan("select", points, turn.turn_key, turn.request_key, turn.label or "选牌")
            self._in_flight = plan
            self._phase = "selecting"
            self._message = f"正在选牌（{len(points)} 张）"
            return plan

        # selection.status == "match": verified raised cards match DanKS candidate.
        if not buttons.play_enabled:
            if self._unattended_resilience:
                return self._unattended_fallback_pass_or_skip(
                    turn,
                    obs,
                    pass_label="出牌键灰·防托管不出",
                    skip_message="出牌按钮不可用已跳过本手，等待下回合自动恢复",
                )
            self._pause("play_disabled")
            return None
        point = _center_in_screen(obs.window_rect, buttons.play_box)
        plan = ClickPlan("play", (point,), turn.turn_key, turn.request_key, turn.label or "出牌")
        self._in_flight = plan
        self._submitted.append(turn.turn_key)
        self._phase = "submitting"
        self._message = f"正在点击「出牌」：{turn.label}" if turn.label else "正在点击「出牌」"
        return plan

    def complete_plan(
        self,
        plan: ClickPlan,
        *,
        ok: bool,
        error: str = "",
        attempted: bool = True,
        detail: str = "",
    ) -> None:
        """Report outcome of executing ClickPlan back to the state machine."""
        with self._lock:
            if self._in_flight != plan:
                return
            self._in_flight = None
            if not ok:
                if not attempted:
                    self._rollback_unattempted_plan(plan)
                else:
                    self._in_flight_popup_prev = None
                self._pause(error or "click_error", detail=detail)
                return
            now = self._clock()
            if plan.kind == "select":
                # Require fresh stable frames captured after card animation settles.
                self._stability.reset()
                self._frame_floor = now + POST_SELECT_SETTLE_SECONDS
                if self._enabled:
                    self._phase = "verifying_selection"
                    self._message = "已选牌，等待复核抬起状态"
            elif plan.kind == "dismiss_popup":
                self._in_flight_popup_prev = None
                self._last_popup_close_box = None
                self._last_rematch_box = None
                self._last_rematch_since = 0.0
                self._frame_floor = now + POST_SELECT_SETTLE_SECONDS
                self._popup_dismiss_floor = now + POPUP_DISMISS_COOLDOWN_SECONDS
                game_key = plan.turn_key[:2]
                if (
                    self._awaiting_rematch_from == game_key
                    and game_key not in self._post_popup_rematched_games
                ):
                    self._post_popup_rematched_games.append(game_key)
                    try:
                        self._rematched_games.remove(game_key)
                    except ValueError:
                        pass
                    self._awaiting_rematch_from = None
                    self._awaiting_rematch_since = 0.0
                    self._awaiting_rematch_is_team = False
                    self._awaiting_rematch_label = ""
                    self._awaiting_rematch_was_captain_switch = False
                    self._settlement_since = now
                    if self._enabled:
                        self._phase = "waiting_settlement"
                        self._message = "已关闭促销弹窗 · 等待重新点击「换桌」"
                elif self._enabled:
                    self._settlement_since = now
                    self._phase = "waiting_settlement"
                    self._message = "已关闭结算弹窗 · 等待「换桌」按钮"
            elif plan.kind == "double_2x":
                self._doubles += 1
                self._last_double_decision = plan.double_decision or "double_2x"
                self._last_opening_strength = plan.opening_strength
                self._current_double_decision = self._last_double_decision
                self._current_opening_strength = plan.opening_strength
                self._last_no_double_box = None
                self._last_double_box = None
                self._double_wait_since = 0.0
                self._frame_floor = now + POST_SELECT_SETTLE_SECONDS
                if self._enabled:
                    if self._turn is not None:
                        self._phase = "waiting_frame"
                        self._message = f"已加倍×2 · 准备执行：{self._turn.label or self._turn.action}"
                    else:
                        self._phase = "armed"
                        score_txt = (
                            f"（{plan.opening_strength:.2f}分）"
                            if plan.opening_strength is not None
                            else ""
                        )
                        self._message = f"已点击「加倍×2」{score_txt}，等待开局"
            elif plan.kind == "no_double":
                self._no_doubles += 1
                if plan.double_decision == "dry_run_would_double":
                    self._dry_run_would_doubles += 1
                self._last_double_decision = plan.double_decision or "no_double"
                self._last_opening_strength = plan.opening_strength
                self._current_double_decision = self._last_double_decision
                self._current_opening_strength = plan.opening_strength
                self._last_no_double_box = None
                self._last_double_box = None
                self._double_wait_since = 0.0
                self._frame_floor = now + POST_SELECT_SETTLE_SECONDS
                if self._enabled:
                    if self._turn is not None:
                        self._phase = "waiting_frame"
                        self._message = f"已选不加倍 · 准备执行：{self._turn.label or self._turn.action}"
                    elif plan.double_decision == "dry_run_would_double" and plan.opening_strength is not None:
                        self._phase = "armed"
                        self._message = f"干跑演练 {plan.opening_strength:.2f} 分（已点不加倍），等待开局"
                    else:
                        self._phase = "armed"
                        self._message = "已点击「不加倍」，等待开局"
            elif plan.kind == "rematch":
                is_retry = plan.request_key == (*plan.turn_key[:2], -2, "rematch_retry")
                self._rematches += 1
                self._last_rematch_box = None
                self._last_rematch_since = 0.0
                self._settlement_since = 0.0
                self._awaiting_rematch_from = plan.turn_key[:2]
                self._awaiting_rematch_is_team = bool(plan.is_team_rematch)
                self._awaiting_rematch_label = str(plan.label or "")
                if not is_retry:
                    self._awaiting_rematch_was_captain_switch = bool(
                        plan.is_team_rematch and plan.label == "换对手"
                    )
                elif plan.label != "换对手":
                    self._awaiting_rematch_was_captain_switch = False
                if not is_retry or self._awaiting_rematch_since <= 0.0:
                    self._awaiting_rematch_since = now
                self._frame_floor = now + POST_SELECT_SETTLE_SECONDS
                if self._enabled:
                    self._phase = "awaiting_new_game"
                    action_word = "已补点" if is_retry else "已点击"
                    if self._awaiting_rematch_is_team:
                        if plan.label == "换对手":
                            self._message = f"{action_word}「换对手」（队长），等待新局发牌"
                        else:
                            self._message = f"{action_word}「{plan.label or '再来一局'}」，等待队友准备与新局发牌"
                    else:
                        self._message = f"{action_word}「{plan.label or '换桌'}」，等待下一局发牌"
            else:
                self._awaiting_turn = plan.turn_key
                self._awaiting_kind = plan.kind
                self._awaiting_since = now
                if self._enabled:
                    self._phase = "awaiting_ack"
                    self._message = "已点击提交，等待协议确认落牌"

    def guard_plan(self, plan: ClickPlan) -> bool:
        """Return True only while auto-play stays armed and bound to the same target state."""
        with self._lock:
            if not (self._enabled and self._running and self._in_flight == plan):
                return False
            if plan.kind in ("no_double", "double_2x"):
                return (
                    self._game_key == plan.turn_key[:2]
                    and self._game_phase not in _TERMINAL_PHASES
                )
            if plan.kind in ("rematch", "dismiss_popup"):
                return (
                    self._game_key == plan.turn_key[:2]
                    and self._game_phase in _TERMINAL_PHASES
                    and not self._external_rematch_active
                )
            return self._turn is not None and self._turn.request_key == plan.request_key

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            self.tick()
            return {
                "enabled": self._enabled,
                "stop_after_game": self._stop_after_game,
                "running": self._running,
                "phase": self._phase,
                "message": self._message,
                "plays": self._plays,
                "passes": self._passes,
                "no_doubles": self._no_doubles,
                "doubles": self._doubles,
                "dry_run_would_doubles": self._dry_run_would_doubles,
                "last_double_decision": self._last_double_decision,
                "last_opening_strength": self._last_opening_strength,
                "current_double_decision": self._current_double_decision,
                "current_opening_strength": self._current_opening_strength,
                "rematches": self._rematches,
                "pauses": self._pauses,
                "unattended_resilience": self._unattended_resilience,
                "unattended_recoveries": self._unattended_recoveries,
                "last_pause_reason": self._last_pause_reason,
                "last_pause_detail": self._last_pause_detail,
                "games_completed": self._games_completed,
                "auto_no_double": self._auto_no_double,
                "double_mode": self._double_mode,
                "double_threshold": self._double_threshold,
                "continue_mode": self._continue_mode,
                "game_limit": self._game_limit,
                "team_settlement_role": self._team_settlement_role,
                "detected_team_role": self._detected_team_role,
            }
