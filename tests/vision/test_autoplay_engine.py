"""Unit tests for the pure AutoPlayEngine turn state machine."""
from __future__ import annotations

from guance.application.autoplay import (
    ACK_TIMEOUT_SECONDS,
    POST_SELECT_SETTLE_SECONDS,
    SETTLEMENT_SETTLE_SECONDS,
    AutoPlayEngine,
    AutoPlayObservation,
    TurnContext,
)
from guance.application.hand_review import HandReading, SelectionCheck, VisibleCard
from guance.infrastructure.vision.play_buttons import ActionButtons

WIN = (100, 50, 961, 534)
PLAY_BTN = (540, 165, 660, 205)
PASS_BTN = (200, 165, 320, 205)


class FakeClock:
    def __init__(self, now: float = 10.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


def _hand(*raised_indices: int) -> HandReading:
    cards = tuple(
        VisibleCard(
            face=face,
            raised=(i in raised_indices),
            corner=(200 + i * 30, 315 if i in raised_indices else 340, 228 + i * 30, 370 if i in raised_indices else 395),
        )
        for i, face in enumerate(("3S", "4H", "5C", "6D", "7S"))
    )
    return HandReading(cards=cards)


def _turn(action: str = "play", *, version: int = 1, free_lead: bool = False) -> TurnContext:
    return TurnContext(
        session_id="s1",
        game_id="g1",
        state_version=version,
        request_id=f"req-{version}",
        free_lead=free_lead,
        action=action,  # type: ignore[arg-type]
        target_cards=(0x13, 0x24) if action == "play" else (),
        label="出牌 3S 4H" if action == "play" else "不出",
    )


def _obs(
    clock: FakeClock,
    seq: int,
    reading: HandReading,
    selection: SelectionCheck | None,
    buttons: ActionButtons,
) -> AutoPlayObservation:
    return AutoPlayObservation(
        window_rect=WIN,
        frame_seq=seq,
        captured_at=clock.now,
        reading=reading,
        selection=selection,
        buttons=buttons,
    )


def test_default_off_and_requires_running() -> None:
    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    assert engine.snapshot()["enabled"] is False
    engine.set_enabled(True)
    assert engine.snapshot()["enabled"] is False
    engine.set_running(True)
    engine.set_enabled(True)
    assert engine.snapshot()["enabled"] is True
    assert engine.snapshot()["phase"] == "armed"


def test_full_play_cycle_selects_verifies_submits_and_counts() -> None:
    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_enabled(True)
    engine.set_turn(_turn("play", version=1, free_lead=True))

    lead_buttons = ActionButtons(play_box=PLAY_BTN, play_enabled=True, layout="lead")
    mismatch = SelectionCheck("mismatch", target_slots=(0, 1), missing=("3S", "4H"))
    match = SelectionCheck("match", target_slots=(0, 1))

    # First frame only seeds StableHand -> no click yet.
    assert engine.observe(_obs(clock, 1, _hand(), mismatch, lead_buttons)) is None
    clock.advance(0.1)
    # Second coherent frame triggers selection of slots 0 and 1.
    select_plan = engine.observe(_obs(clock, 2, _hand(), mismatch, lead_buttons))
    assert select_plan is not None and select_plan.kind == "select"
    assert len(select_plan.points) == 2
    assert select_plan.points[0] == (100 + 213, 50 + 367)
    assert engine.guard_plan(select_plan) is True
    engine.complete_plan(select_plan, ok=True)

    # Frame captured too early (during settle window) is ignored.
    clock.advance(0.1)
    assert engine.observe(_obs(clock, 3, _hand(0, 1), match, lead_buttons)) is None

    # After settle window, requires 2 fresh stable post-select frames with match.
    clock.advance(POST_SELECT_SETTLE_SECONDS)
    assert engine.observe(_obs(clock, 4, _hand(0, 1), match, lead_buttons)) is None
    clock.advance(0.1)
    play_plan = engine.observe(_obs(clock, 5, _hand(0, 1), match, lead_buttons))
    assert play_plan is not None and play_plan.kind == "play"
    assert play_plan.points == ((100 + 599, 50 + 184),)
    engine.complete_plan(play_plan, ok=True)
    assert engine.snapshot()["phase"] == "awaiting_ack"

    # Duplicate frames for the same turn never double-submit.
    clock.advance(0.1)
    assert engine.observe(_obs(clock, 6, _hand(0, 1), match, lead_buttons)) is None

    # Protocol advances turn -> counts play and returns to armed.
    engine.set_turn(None)
    snap = engine.snapshot()
    assert snap["plays"] == 1 and snap["passes"] == 0 and snap["phase"] == "armed"


def test_selection_correction_toggles_only_diff_and_pauses_if_exhausted() -> None:
    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_enabled(True)
    engine.set_turn(_turn("play", version=2))
    btns = ActionButtons(play_box=PLAY_BTN, play_enabled=True, pass_box=PASS_BTN, pass_enabled=True, layout="follow")

    # Attempt 1: slot 0 & 1 should raise.
    mismatch_1 = SelectionCheck("mismatch", target_slots=(0, 1), missing=("3S", "4H"))
    engine.observe(_obs(clock, 1, _hand(), mismatch_1, btns))
    clock.advance(0.1)
    p1 = engine.observe(_obs(clock, 2, _hand(), mismatch_1, btns))
    assert p1 is not None and p1.kind == "select" and len(p1.points) == 2
    engine.complete_plan(p1, ok=True)

    # Suppose slot 0 raised, slot 1 missed, and slot 2 got accidentally raised -> toggle only 1 & 2!
    clock.advance(POST_SELECT_SETTLE_SECONDS + 0.1)
    mismatch_2 = SelectionCheck("mismatch", target_slots=(0, 1), missing=("4H",), extra=("5C",))
    engine.observe(_obs(clock, 3, _hand(0, 2), mismatch_2, btns))
    clock.advance(0.1)
    p2 = engine.observe(_obs(clock, 4, _hand(0, 2), mismatch_2, btns))
    assert p2 is not None and p2.kind == "select" and len(p2.points) == 2
    engine.complete_plan(p2, ok=True)

    # Still mismatched after 2 attempts -> must pause instead of looping forever.
    clock.advance(POST_SELECT_SETTLE_SECONDS + 0.1)
    engine.observe(_obs(clock, 5, _hand(0, 2), mismatch_2, btns))
    clock.advance(0.1)
    assert engine.observe(_obs(clock, 6, _hand(0, 2), mismatch_2, btns)) is None
    assert engine.snapshot()["enabled"] is False
    assert engine.snapshot()["phase"] == "paused"


def test_pass_flow_and_free_lead_pass_forbidden() -> None:
    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_enabled(True)

    # Free lead pass is strictly forbidden.
    engine.set_turn(_turn("pass", version=3, free_lead=True))
    btns = ActionButtons(play_box=PLAY_BTN, play_enabled=True, pass_box=PASS_BTN, pass_enabled=True, layout="follow")
    assert engine.observe(_obs(clock, 1, _hand(), None, btns)) is None
    assert engine.snapshot()["enabled"] is False and engine.snapshot()["phase"] == "paused"

    # Follow-play pass requires 2 stable pass button frames and submits once.
    engine.set_enabled(True)
    engine.set_turn(_turn("pass", version=4, free_lead=False))
    assert engine.observe(_obs(clock, 2, _hand(), None, btns)) is None
    clock.advance(0.1)
    pass_plan = engine.observe(_obs(clock, 3, _hand(), None, btns))
    assert pass_plan is not None and pass_plan.kind == "pass"
    assert pass_plan.points == ((100 + 259, 50 + 184),)
    engine.complete_plan(pass_plan, ok=True)
    engine.set_turn(None)
    assert engine.snapshot()["passes"] == 1


def test_disabled_play_button_and_ack_timeout_pause_for_manual_takeover() -> None:
    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_enabled(True)
    engine.set_turn(_turn("play", version=5))

    match = SelectionCheck("match", target_slots=(0, 1))
    grey_btns = ActionButtons(play_box=PLAY_BTN, play_enabled=False, pass_box=PASS_BTN, pass_enabled=True, layout="follow")
    engine.observe(_obs(clock, 1, _hand(0, 1), match, grey_btns))
    clock.advance(0.1)
    assert engine.observe(_obs(clock, 2, _hand(0, 1), match, grey_btns)) is None
    assert engine.snapshot()["enabled"] is False and "不可用" in str(engine.snapshot()["message"])

    # Now submit on enabled button and simulate wild-card dialog causing no protocol ack.
    engine.set_enabled(True)
    engine.set_turn(_turn("play", version=6))
    ok_btns = ActionButtons(play_box=PLAY_BTN, play_enabled=True, pass_box=PASS_BTN, pass_enabled=True, layout="follow")
    engine.observe(_obs(clock, 3, _hand(0, 1), match, ok_btns))
    clock.advance(0.1)
    plan = engine.observe(_obs(clock, 4, _hand(0, 1), match, ok_btns))
    assert plan is not None and plan.kind == "play"
    engine.complete_plan(plan, ok=True)

    clock.advance(ACK_TIMEOUT_SECONDS + 0.1)
    engine.tick()
    assert engine.snapshot()["enabled"] is False
    assert engine.snapshot()["phase"] == "paused"
    assert "选牌型窗" in str(engine.snapshot()["message"])


def test_pre_attempt_abort_does_not_burn_turn_slot() -> None:
    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_enabled(True)
    engine.set_turn(_turn("pass", version=7, free_lead=False))
    btns = ActionButtons(play_box=PLAY_BTN, play_enabled=True, pass_box=PASS_BTN, pass_enabled=True, layout="follow")

    engine.observe(_obs(clock, 1, _hand(), None, btns))
    clock.advance(0.1)
    plan = engine.observe(_obs(clock, 2, _hand(), None, btns))
    assert plan is not None
    engine.complete_plan(plan, ok=False, error="window_not_foreground", attempted=False)
    assert engine.snapshot()["enabled"] is False

    # User brings game to foreground and re-enables on the same turn -> allowed!
    engine.set_enabled(True)
    clock.advance(0.1)
    assert engine.observe(_obs(clock, 3, _hand(), None, btns)) is None
    clock.advance(0.1)
    retry = engine.observe(_obs(clock, 4, _hand(), None, btns))
    assert retry is not None and retry.kind == "pass"


def test_auto_no_double_clicks_once_per_game_and_respects_toggle() -> None:
    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    assert engine.snapshot()["auto_no_double"] is True

    engine.set_game_state("s1", "g1", "waiting_start", history_len=0)
    assert engine.snapshot()["continue_mode"] == "continuous"
    engine.set_enabled(True)
    # Settings stay locked while enabled.
    engine.set_auto_no_double(False)
    engine.set_continue_mode("single")
    assert engine.snapshot()["auto_no_double"] is True
    assert engine.snapshot()["continue_mode"] == "continuous"

    dbl_btn = (596, 163, 723, 207)
    btns = ActionButtons(no_double_box=dbl_btn, no_double_enabled=True, layout="double")
    assert engine.observe(_obs(clock, 1, HandReading(), None, btns)) is None
    clock.advance(0.1)
    plan = engine.observe(_obs(clock, 2, HandReading(), None, btns))
    assert plan is not None and plan.kind == "no_double"
    assert plan.points == ((100 + 659, 50 + 184),)
    assert engine.guard_plan(plan) is True
    engine.complete_plan(plan, ok=True)
    assert engine.snapshot()["no_doubles"] == 1

    # Same game cannot click no-double a second time.
    clock.advance(POST_SELECT_SETTLE_SECONDS + 0.1)
    assert engine.observe(_obs(clock, 3, HandReading(), None, btns)) is None
    clock.advance(0.1)
    assert engine.observe(_obs(clock, 4, HandReading(), None, btns)) is None

    # Disabling auto_no_double skips doubling prompt on next game.
    engine.set_enabled(False)
    engine.set_auto_no_double(False)
    engine.set_game_state("s1", "g2", "waiting_start", history_len=0)
    engine.set_enabled(True)
    clock.advance(0.1)
    assert engine.observe(_obs(clock, 5, HandReading(), None, btns)) is None
    clock.advance(0.1)
    assert engine.observe(_obs(clock, 6, HandReading(), None, btns)) is None
    assert engine.snapshot()["no_doubles"] == 1


def test_continuous_count_mode_rematches_and_stops_at_game_limit() -> None:
    from guance.application.rematch_types import Scene

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_continue_mode("count", 2)
    engine.set_game_state("s1", "g1", "active", history_len=1)
    engine.set_enabled(True)

    # Game 1 ends -> 1/2 completed -> clicks verified settlement 再来一局 once.
    engine.set_game_state("s1", "g1", "settled", history_len=20)
    assert engine.snapshot()["phase"] == "waiting_settlement"
    assert engine.snapshot()["games_completed"] == 1

    settled_scene = Scene("settlement", button=(650, 538, 811, 583), reason="verified_again")
    obs1 = AutoPlayObservation(WIN, 1, clock(), HandReading(), None, ActionButtons(), settled_scene)
    assert engine.observe(obs1) is None
    clock.advance(0.25)
    assert engine.observe(AutoPlayObservation(WIN, 2, clock(), HandReading(), None, ActionButtons(), settled_scene)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    obs3 = AutoPlayObservation(WIN, 3, clock(), HandReading(), None, ActionButtons(), settled_scene)
    rematch_plan = engine.observe(obs3)
    assert rematch_plan is not None and rematch_plan.kind == "rematch"
    assert rematch_plan.points == ((100 + 730, 50 + 560),)
    assert engine.guard_plan(rematch_plan) is True
    engine.complete_plan(rematch_plan, ok=True)
    assert engine.snapshot()["rematches"] == 1
    assert engine.snapshot()["phase"] == "awaiting_new_game"

    # Game 2 deals -> resumes armed; Game 2 settles -> hits 2/2 and stops without clicking rematch.
    clock.advance(1.0)
    engine.set_game_state("s1", "g2", "waiting_start", history_len=0)
    assert engine.snapshot()["enabled"] is True and engine.snapshot()["phase"] == "armed"
    engine.set_game_state("s1", "g2", "settled", history_len=18)
    snap = engine.snapshot()
    assert snap["enabled"] is False
    assert snap["phase"] == "completed"
    assert snap["games_completed"] == 2
    assert "2/2" in str(snap["message"])


def test_continuous_mode_pauses_on_exit_scene_timeout_and_rematch_conflict() -> None:
    from guance.application.autoplay import REMATCH_NEW_GAME_TIMEOUT_SECONDS
    from guance.application.rematch_types import Scene

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_continue_mode("continuous")
    engine.set_game_state("s1", "g1", "settled", history_len=10)
    engine.set_enabled(True)

    # Blocking dialog / popup pauses immediately.
    popup = Scene("other", reason="blocking_dialog")
    assert engine.observe(AutoPlayObservation(WIN, 1, clock(), HandReading(), None, ActionButtons(), popup)) is None
    assert engine.snapshot()["enabled"] is False
    assert engine.snapshot()["phase"] == "paused"
    assert "弹窗" in str(engine.snapshot()["message"])

    # External SettingsPage rematch active -> refuses continuous arming.
    engine.set_external_rematch_active(True)
    engine.set_enabled(True)
    assert engine.snapshot()["enabled"] is False
    assert "设置页自动续局" in str(engine.snapshot()["message"])
    engine.set_external_rematch_active(False)

    # Rematch clicked but no new deal arrives within timeout -> pauses cleanly.
    engine.set_game_state("s1", "g2", "settled", history_len=12)
    engine.set_enabled(True)
    settled = Scene("settlement", button=(650, 538, 811, 583), reason="verified_again")
    engine.observe(AutoPlayObservation(WIN, 2, clock(), HandReading(), None, ActionButtons(), settled))
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    plan = engine.observe(AutoPlayObservation(WIN, 3, clock(), HandReading(), None, ActionButtons(), settled))
    assert plan is not None and plan.kind == "rematch"
    engine.complete_plan(plan, ok=True)
    clock.advance(REMATCH_NEW_GAME_TIMEOUT_SECONDS + 0.5)
    engine.tick()
    assert engine.snapshot()["enabled"] is False
    assert engine.snapshot()["phase"] == "paused"
    assert "未收到新局发牌" in str(engine.snapshot()["message"])


def test_settlement_ad_popup_dismisses_at_most_once_then_clicks_rematch() -> None:
    from guance.application.rematch_types import Scene

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_continue_mode("continuous")
    engine.set_game_state("s1", "g1", "settled", history_len=20)
    engine.set_enabled(True)

    popup_scene = Scene("other", button=(643, 116, 667, 140), reason="settlement_ad_popup")
    # Frame 1 seeds stability; Frame 2 emits dismiss_popup plan.
    assert engine.observe(AutoPlayObservation(WIN, 1, clock(), HandReading(), None, ActionButtons(), popup_scene)) is None
    clock.advance(0.1)
    plan = engine.observe(AutoPlayObservation(WIN, 2, clock(), HandReading(), None, ActionButtons(), popup_scene))
    assert plan is not None and plan.kind == "dismiss_popup"
    assert plan.points == ((100 + 654, 50 + 127),)
    assert engine.guard_plan(plan) is True

    # Pre-attempt abort does NOT burn the per-game dismiss quota.
    engine.complete_plan(plan, ok=False, error="window_not_foreground", attempted=False)
    assert engine.snapshot()["enabled"] is False
    engine.set_enabled(True)
    clock.advance(0.1)
    assert engine.observe(AutoPlayObservation(WIN, 3, clock(), HandReading(), None, ActionButtons(), popup_scene)) is None
    clock.advance(0.1)
    retry = engine.observe(AutoPlayObservation(WIN, 4, clock(), HandReading(), None, ActionButtons(), popup_scene))
    assert retry is not None and retry.kind == "dismiss_popup"
    engine.complete_plan(retry, ok=True)
    assert engine.snapshot()["phase"] == "waiting_settlement"

    # A lingering popup after one click must never be clicked a second time.
    clock.advance(POST_SELECT_SETTLE_SECONDS + 0.1)
    assert engine.observe(AutoPlayObservation(WIN, 5, clock(), HandReading(), None, ActionButtons(), popup_scene)) is None
    clock.advance(0.1)
    assert engine.observe(AutoPlayObservation(WIN, 6, clock(), HandReading(), None, ActionButtons(), popup_scene)) is None

    # Once dismissed, verified_again must hold stable >= SETTLEMENT_SETTLE_SECONDS before clicking.
    settled_scene = Scene("settlement", button=(650, 538, 811, 583), reason="verified_again")
    assert engine.observe(AutoPlayObservation(WIN, 7, clock(), HandReading(), None, ActionButtons(), settled_scene)) is None
    clock.advance(0.4)
    assert engine.observe(AutoPlayObservation(WIN, 8, clock(), HandReading(), None, ActionButtons(), settled_scene)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    rematch_plan = engine.observe(AutoPlayObservation(WIN, 9, clock(), HandReading(), None, ActionButtons(), settled_scene))
    assert rematch_plan is not None and rematch_plan.kind == "rematch"
    engine.complete_plan(rematch_plan, ok=True)
    assert engine.snapshot()["rematches"] == 1


def test_reenable_after_pause_handles_submitted_turn_and_foreground_settlement_timer() -> None:
    from guance.application.autoplay import SETTLEMENT_WAIT_TIMEOUT_SECONDS

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_turn(_turn("pass", version=9, free_lead=False))
    engine.set_enabled(True)

    btns = ActionButtons(pass_box=PASS_BTN, pass_enabled=True, layout="forced_pass")
    engine.observe(_obs(clock, 1, _hand(), None, btns))
    clock.advance(0.1)
    plan = engine.observe(_obs(clock, 2, _hand(), None, btns))
    assert plan is not None and plan.kind == "pass"
    engine.complete_plan(plan, ok=True)

    # Pause on ack_timeout, then user stops/re-enables on the same turn -> clear message, no re-submit.
    clock.advance(ACK_TIMEOUT_SECONDS + 0.1)
    engine.tick()
    assert engine.snapshot()["phase"] == "paused"
    engine.set_enabled(True)
    snap = engine.snapshot()
    assert snap["enabled"] is True
    assert snap["phase"] == "awaiting_ack"
    assert "已提交过" in str(snap["message"])
    assert engine.frame_needs() == (False, False, False)

    # Re-enable on settled screen while waiting for foreground -> settlement timer must not expire early.
    engine.set_enabled(False)
    engine.set_turn(None)
    engine.set_continue_mode("continuous")
    engine.set_game_state("s1", "g1", "settled", history_len=20)
    engine.set_enabled(True)
    engine.set_waiting_foreground(True)
    clock.advance(SETTLEMENT_WAIT_TIMEOUT_SECONDS + 5.0)
    engine.tick()
    assert engine.snapshot()["enabled"] is True
    assert engine.snapshot()["phase"] == "waiting_foreground"

    # Returning foreground resets settlement timer cleanly.
    engine.set_waiting_foreground(False)
    assert engine.snapshot()["phase"] == "waiting_settlement"
    clock.advance(SETTLEMENT_WAIT_TIMEOUT_SECONDS - 1.0)
    engine.tick()
    assert engine.snapshot()["enabled"] is True


def test_visual_seat_confirm_requires_two_matching_frames_and_guards_layout() -> None:
    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_enabled(True)
    engine.set_game_state(
        "s1", "g1", "active",
        history_len=0, seat_confirmed=False, state_version=2, free_lead=True, current_seat_acted=False,
    )
    assert engine.needs_seat_confirm() is True

    # Mismatched layout (follow when free_lead=True) is rejected.
    follow_btns = ActionButtons(play_box=PLAY_BTN, play_enabled=True, pass_box=PASS_BTN, pass_enabled=True, layout="follow")
    assert engine.observe_seat_confirm(_obs(clock, 1, _hand(), None, follow_btns)) is None
    clock.advance(0.1)
    assert engine.observe_seat_confirm(_obs(clock, 2, _hand(), None, follow_btns)) is None

    # Matching lead layout requires 2 consecutive stable frames and fires once per state_version.
    lead_btns = ActionButtons(play_box=PLAY_BTN, play_enabled=True, layout="lead")
    clock.advance(0.1)
    assert engine.observe_seat_confirm(_obs(clock, 3, _hand(), None, lead_btns)) is None
    clock.advance(0.1)
    assert engine.observe_seat_confirm(_obs(clock, 4, _hand(), None, lead_btns)) == ("g1", 2, True)
    assert engine.needs_seat_confirm() is False

    # First follow turn (history_len=1, free_lead=False): accepts follow/forced_pass after 2 frames.
    engine.set_game_state(
        "s1", "g2", "active",
        history_len=1, seat_confirmed=False, state_version=3, free_lead=False, current_seat_acted=False,
    )
    assert engine.needs_seat_confirm() is True
    clock.advance(0.1)
    assert engine.observe_seat_confirm(_obs(clock, 5, _hand(), None, lead_btns)) is None
    clock.advance(0.1)
    assert engine.observe_seat_confirm(_obs(clock, 6, _hand(), None, follow_btns)) is None
    clock.advance(0.1)
    assert engine.observe_seat_confirm(_obs(clock, 7, _hand(), None, follow_btns)) == ("g2", 3, False)

    # Never requests once current_seat already acted or history_len > 3.
    engine.set_game_state(
        "s1", "g3", "active",
        history_len=2, seat_confirmed=False, state_version=4, free_lead=False, current_seat_acted=True,
    )
    assert engine.needs_seat_confirm() is False


def test_visual_seat_confirm_runs_read_only_even_when_autoplay_disabled() -> None:
    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    # Auto-play stays strictly disabled (default manual mode).
    assert engine.snapshot()["enabled"] is False
    engine.set_game_state(
        "s1", "g-manual", "active",
        history_len=2, seat_confirmed=False, state_version=4, free_lead=False, current_seat_acted=False,
    )
    assert engine.needs_seat_confirm() is True
    assert engine.frame_needs() == (False, False, False)

    follow_btns = ActionButtons(play_box=PLAY_BTN, play_enabled=True, pass_box=PASS_BTN, pass_enabled=True, layout="follow")
    obs1 = _obs(clock, 1, _hand(), None, follow_btns)
    assert engine.observe(obs1) is None  # Never emits any ClickPlan when disabled.
    assert engine.observe_seat_confirm(obs1) is None

    clock.advance(0.1)
    obs2 = _obs(clock, 2, _hand(), None, follow_btns)
    assert engine.observe(obs2) is None
    assert engine.observe_seat_confirm(obs2) == ("g-manual", 4, False)
    assert engine.needs_seat_confirm() is False
    assert engine.snapshot()["enabled"] is False
    assert engine.snapshot()["pauses"] == 0


def test_single_mode_auto_completes_after_one_game_and_ignores_stale_settlement() -> None:
    from guance.application.rematch_types import Scene

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_continue_mode("single")

    # Arming while still sitting on an old settled game waits for the NEXT game rather than stopping immediately.
    engine.set_game_state("s1", "g0", "settled", history_len=20)
    engine.set_enabled(True)
    assert engine.snapshot()["enabled"] is True
    assert engine.snapshot()["phase"] == "armed"

    # Next game starts, plays, and settles -> auto-completes and turns OFF without clicking rematch.
    engine.set_game_state("s1", "g1", "active", history_len=2)
    engine.set_game_state("s1", "g1", "settled", history_len=22)
    snap = engine.snapshot()
    assert snap["enabled"] is False
    assert snap["phase"] == "completed"
    assert snap["games_completed"] == 1
    assert "仅本局" in str(snap["message"])

    # Even if user manually starts game 2 later, auto-play remains OFF and never clicks anything.
    engine.set_game_state("s1", "g2", "waiting_start", history_len=0)
    dbl_btn = (596, 163, 723, 207)
    btns = ActionButtons(no_double_box=dbl_btn, no_double_enabled=True, layout="double")
    settled = Scene("settlement", button=(650, 538, 811, 583), switch_button=(343, 538, 505, 583), reason="verified_again")
    assert engine.observe(AutoPlayObservation(WIN, 1, clock(), HandReading(), None, btns, settled)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS + 0.5)
    assert engine.observe(AutoPlayObservation(WIN, 2, clock(), HandReading(), None, btns, settled)) is None


def test_settlement_settle_window_resets_on_drop_or_shift_and_waits_full_second() -> None:
    from guance.application.rematch_types import Scene

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_continue_mode("continuous")
    engine.set_game_state("s1", "g1", "settled", history_len=20)
    engine.set_enabled(True)

    sw = (343, 538, 505, 583)
    settled = Scene("settlement", button=(650, 538, 811, 583), switch_button=sw, reason="verified_again")
    empty = Scene("other", reason="insufficient_visual")

    # 0.00s, 0.25s, 0.50s, 0.75s must NOT click prematurely.
    for seq in range(1, 5):
        assert engine.observe(AutoPlayObservation(WIN, seq, clock(), HandReading(), None, ActionButtons(), settled)) is None
        if seq < 4:
            clock.advance(0.25)

    # A brief drop at 0.90s resets the settle timer so click does not fire at 1.00s.
    clock.advance(0.15)
    assert engine.observe(AutoPlayObservation(WIN, 5, clock(), HandReading(), None, ActionButtons(), empty)) is None
    clock.advance(0.10)
    assert engine.observe(AutoPlayObservation(WIN, 6, clock(), HandReading(), None, ActionButtons(), settled)) is None
    clock.advance(0.75)
    assert engine.observe(AutoPlayObservation(WIN, 7, clock(), HandReading(), None, ActionButtons(), settled)) is None

    # After a full continuous >= 1.0s since frame 6 -> clicks 换桌 once!
    clock.advance(0.25)
    plan = engine.observe(AutoPlayObservation(WIN, 8, clock(), HandReading(), None, ActionButtons(), settled))
    assert plan is not None and plan.kind == "rematch" and plan.label == "换桌"


def test_stop_and_restart_running_clears_per_run_game_quotas() -> None:
    from guance.application.rematch_types import Scene

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_continue_mode("continuous")
    engine.set_game_state("s1", "g1", "settled", history_len=20)
    engine.set_enabled(True)

    settled = Scene("settlement", button=(650, 538, 811, 583), switch_button=(343, 538, 505, 583), reason="verified_again")
    engine.observe(AutoPlayObservation(WIN, 1, clock(), HandReading(), None, ActionButtons(), settled))
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    p1 = engine.observe(AutoPlayObservation(WIN, 2, clock(), HandReading(), None, ActionButtons(), settled))
    assert p1 is not None and p1.kind == "rematch"
    engine.complete_plan(p1, ok=True)

    # Stopping and restarting monitoring clears stale per-run quotas even if game_id repeats.
    engine.set_running(False)
    engine.set_running(True)
    engine.set_game_state("s1", "g1", "settled", history_len=20)
    engine.set_enabled(True)
    clock.advance(0.5)
    engine.observe(AutoPlayObservation(WIN, 3, clock(), HandReading(), None, ActionButtons(), settled))
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    p2 = engine.observe(AutoPlayObservation(WIN, 4, clock(), HandReading(), None, ActionButtons(), settled))
    assert p2 is not None and p2.kind == "rematch"


def test_needs_ack_watch_and_awaiting_turn_key_lifecycle() -> None:
    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_turn(_turn("pass", version=12, free_lead=False))
    engine.set_enabled(True)
    assert engine.needs_ack_watch() is False
    assert engine.awaiting_turn_key() is None

    btns = ActionButtons(pass_box=PASS_BTN, pass_enabled=True, layout="follow")
    assert engine.observe(_obs(clock, 1, _hand(), None, btns)) is None
    clock.advance(0.1)
    plan = engine.observe(_obs(clock, 2, _hand(), None, btns))
    assert plan is not None and plan.kind == "pass"
    # While in-flight, ack watch must stay False.
    assert engine.needs_ack_watch() is False

    engine.complete_plan(plan, ok=True)
    assert engine.needs_ack_watch() is True
    assert engine.awaiting_turn_key() == ("s1", "g1", 12)
    assert engine.frame_needs() == (False, False, False)

    # ack_timeout pause clears ack watch immediately.
    clock.advance(ACK_TIMEOUT_SECONDS + 0.05)
    engine.tick()
    assert engine.snapshot()["last_pause_reason"] == "ack_timeout"
    assert engine.needs_ack_watch() is False
    assert engine.awaiting_turn_key() is None


def _make_27_hand(*, strong: bool, level: int = 2) -> tuple[int, ...]:
    from guance.domain.cards import encode_card

    if strong:
        base = [
            encode_card(1, 9, 0), encode_card(2, 9, 0), encode_card(3, 9, 0),
            encode_card(4, 9, 0), encode_card(1, 9, 1),
            encode_card(1, 13, 0), encode_card(2, 13, 0), encode_card(3, 13, 0),
            encode_card(4, 13, 0),
            encode_card(2, level, 0), encode_card(1, level, 0), encode_card(0, 15, 0),
        ]
    else:
        base = [encode_card(1, 3, 0), encode_card(3, 5, 0)]
    chosen = set(base)
    rank_used: dict[int, int] = {}
    for c in base:
        if (c >> 4) in (1, 2, 3, 4):
            r = c & 0x0F
            rank_used[r] = rank_used.get(r, 0) + 1
    for rank in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1, 2):
        if rank == level:
            continue
        suits = (1, 3) if (rank % 2 == 1) else (2, 4)
        for suit in suits:
            for copy in (0, 1):
                if len(chosen) >= 27:
                    return tuple(sorted(chosen))
                if rank_used.get(rank, 0) >= 3:
                    break
                code = encode_card(suit, rank, copy)
                if code not in chosen:
                    chosen.add(code)
                    rank_used[rank] = rank_used.get(rank, 0) + 1
    assert len(chosen) == 27
    return tuple(sorted(chosen))


def test_selective_2x_dry_run_live_and_fail_closed_downgrades() -> None:
    from guance.application.autoplay import DOUBLE_BUTTON_FALLBACK_SECONDS

    strong = _make_27_hand(strong=True, level=2)
    weak = _make_27_hand(strong=False, level=2)
    nd_box = (596, 163, 723, 207)
    db_box = (168, 163, 296, 207)
    both_ok = ActionButtons(
        no_double_box=nd_box,
        no_double_enabled=True,
        layout="double",
        double_box=db_box,
        double_enabled=True,
        double_guard_reason="",
    )

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)

    # 1. Dry-run on strong hand -> clicks no_double, records dry_run_would_double!
    engine.set_double_mode("selective_2x_dry_run")
    engine.set_game_state(
        "s1", "g1", "waiting_start",
        history_len=0, opening_hand=strong, opening_level=2, exchange_status="none",
    )
    engine.set_enabled(True)
    # Mode is locked while armed.
    engine.set_double_mode("selective_2x")
    assert engine.snapshot()["double_mode"] == "selective_2x_dry_run"

    assert engine.observe(_obs(clock, 1, HandReading(), None, both_ok)) is None
    clock.advance(0.1)
    p1 = engine.observe(_obs(clock, 2, HandReading(), None, both_ok))
    assert p1 is not None and p1.kind == "no_double"
    assert p1.double_mode == "selective_2x_dry_run"
    assert p1.double_decision == "dry_run_would_double"
    assert p1.opening_strength is not None and p1.opening_strength >= 7.30
    engine.complete_plan(p1, ok=True)
    assert engine.snapshot()["doubles"] == 0
    assert engine.snapshot()["no_doubles"] == 1
    assert engine.snapshot()["dry_run_would_doubles"] == 1

    # 2. Live selective_2x on strong hand -> clicks double_2x once per game!
    engine.set_enabled(False)
    engine.set_double_mode("selective_2x")
    engine.set_game_state(
        "s1", "g2", "waiting_start",
        history_len=0, opening_hand=strong, opening_level=2, exchange_status="none",
    )
    engine.set_enabled(True)
    assert engine.observe(_obs(clock, 3, HandReading(), None, both_ok)) is None
    clock.advance(0.1)
    p2 = engine.observe(_obs(clock, 4, HandReading(), None, both_ok))
    assert p2 is not None and p2.kind == "double_2x"
    assert p2.points == ((WIN[0] + 231, WIN[1] + 184),)
    assert p2.double_decision == "double_2x"
    assert p2.double_reason == "score>=7.30"
    assert engine.guard_plan(p2) is True
    engine.complete_plan(p2, ok=True)
    assert engine.snapshot()["doubles"] == 1
    # At-most-once guard: subsequent double frames in same game do nothing.
    clock.advance(0.5)
    assert engine.observe(_obs(clock, 5, HandReading(), None, both_ok)) is None

    # 3. Live selective_2x on weak hand -> clicks no_double (below_threshold).
    engine.set_game_state(
        "s1", "g3", "waiting_start",
        history_len=0, opening_hand=weak, opening_level=2, exchange_status="none",
    )
    assert engine.observe(_obs(clock, 6, HandReading(), None, both_ok)) is None
    clock.advance(0.1)
    p3 = engine.observe(_obs(clock, 7, HandReading(), None, both_ok))
    assert p3 is not None and p3.kind == "no_double"
    assert p3.double_decision == "no_double" and p3.double_reason == "below_threshold"
    engine.complete_plan(p3, ok=True)

    # 4. Fail-closed downgrade on strong hand when tribute exchange is pending -> no_double.
    engine.set_game_state(
        "s1", "g4", "waiting_start",
        history_len=0, opening_hand=strong, opening_level=2, exchange_status="pending",
    )
    clock.advance(0.5)
    assert engine.observe(_obs(clock, 8, HandReading(), None, both_ok)) is None
    clock.advance(0.1)
    p4 = engine.observe(_obs(clock, 9, HandReading(), None, both_ok))
    assert p4 is not None and p4.kind == "no_double"
    assert p4.double_decision == "fallback_no_double" and p4.double_reason == "exchange_active"
    engine.complete_plan(p4, ok=True)

    # 5. Fail-closed downgrade on strong hand when double button is grey or blocked by super-double guard.
    for idx, (gid, guard_reason) in enumerate((("g5", "double_disabled_grey"), ("g6", "super_double_guard"))):
        engine.set_game_state(
            "s1", gid, "waiting_start",
            history_len=0, opening_hand=strong, opening_level=2, exchange_status="none",
        )
        blocked_btns = ActionButtons(
            no_double_box=nd_box,
            no_double_enabled=True,
            layout="double",
            double_box=None,
            double_enabled=False,
            double_guard_reason=guard_reason,
        )
        clock.advance(0.5)
        assert engine.observe(_obs(clock, 10 + idx * 2, HandReading(), None, blocked_btns)) is None
        clock.advance(0.1)
        p_fb = engine.observe(_obs(clock, 11 + idx * 2, HandReading(), None, blocked_btns))
        assert p_fb is not None and p_fb.kind == "no_double"
        assert p_fb.double_decision == "fallback_no_double" and p_fb.double_reason == guard_reason
        engine.complete_plan(p_fb, ok=True)

    # 6. Fail-closed downgrade when double_box jitters >6px for >= 1.5s while no_double_box is stable.
    engine.set_game_state(
        "s1", "g7", "waiting_start",
        history_len=0, opening_hand=strong, opening_level=2, exchange_status="none",
    )
    clock.advance(0.5)
    b_a = ActionButtons(no_double_box=nd_box, no_double_enabled=True, layout="double", double_box=db_box, double_enabled=True)
    b_b = ActionButtons(no_double_box=nd_box, no_double_enabled=True, layout="double", double_box=(190, 163, 318, 207), double_enabled=True)
    assert engine.observe(_obs(clock, 20, HandReading(), None, b_a)) is None
    clock.advance(DOUBLE_BUTTON_FALLBACK_SECONDS + 0.1)
    p7 = engine.observe(_obs(clock, 21, HandReading(), None, b_b))
    assert p7 is not None and p7.kind == "no_double"
    assert p7.double_decision == "fallback_no_double" and p7.double_reason == "double_unstable_fallback"
    engine.complete_plan(p7, ok=True)


def test_stale_settlement_retries_switch_table_at_most_once_and_respects_guardrails() -> None:
    """P1: when first '换桌' click is swallowed on a verified settlement screen,
    retry at most once after >=5s + >=1s stability, preserve 30s total timeout,
    and still pause immediately on exit_scene or cap total clicks at <=2."""
    from guance.application.autoplay import (
        REMATCH_NEW_GAME_TIMEOUT_SECONDS,
        REMATCH_STALE_RETRY_SECONDS,
    )
    from guance.application.rematch_types import Scene

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_continue_mode("continuous")
    engine.set_game_state("s1", "g1", "settled", history_len=20)
    engine.set_enabled(True)

    again_box = (784, 691, 979, 745)
    switch_box = (410, 693, 606, 748)
    settled_sc = Scene("settlement", button=again_box, reason="verified_again", switch_button=switch_box)
    transition_sc = Scene("other", reason="insufficient_visual")

    # 1. First verified '换桌' click after 1.0s stability.
    assert engine.observe(AutoPlayObservation(WIN, 1, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    first_plan = engine.observe(AutoPlayObservation(WIN, 2, clock(), HandReading(), None, ActionButtons(), settled_sc))
    assert first_plan is not None and first_plan.kind == "rematch" and first_plan.label == "换桌"
    first_clicked_at = clock()
    engine.complete_plan(first_plan, ok=True)
    assert engine.needs_rematch_watch() is True
    assert engine.snapshot()["rematches"] == 1

    # 2. Before REMATCH_STALE_RETRY_SECONDS (5.0s), staying on settlement must NOT retry.
    clock.advance(REMATCH_STALE_RETRY_SECONDS - 0.5)
    assert engine.observe(AutoPlayObservation(WIN, 3, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    assert engine.snapshot()["phase"] == "awaiting_new_game"

    # 3. At >=5.0s, first frame starts 1.0s coordinate stability confirmation; if
    #    screen transitions away mid-confirmation, confirmation resets cleanly.
    clock.advance(0.6)
    assert engine.observe(AutoPlayObservation(WIN, 4, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    assert engine.snapshot()["phase"] == "confirming_settlement"
    clock.advance(0.3)
    assert engine.observe(AutoPlayObservation(WIN, 5, clock(), HandReading(), None, ActionButtons(), transition_sc)) is None
    assert engine.snapshot()["phase"] == "awaiting_new_game"

    # 4. Back on stale settlement -> requires full 1.0s stability before emitting 1 retry.
    clock.advance(0.2)
    assert engine.observe(AutoPlayObservation(WIN, 6, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    clock.advance(0.4)
    assert engine.observe(AutoPlayObservation(WIN, 7, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    retry_plan = engine.observe(AutoPlayObservation(WIN, 8, clock(), HandReading(), None, ActionButtons(), settled_sc))
    assert retry_plan is not None and retry_plan.kind == "rematch" and retry_plan.label == "换桌"
    assert retry_plan.request_key == ("s1", "g1", -2, "rematch_retry")
    assert engine.guard_plan(retry_plan) is True

    # Pre-attempt abort on retry must NOT burn the retry quota.
    engine.complete_plan(retry_plan, ok=False, error="window_not_foreground", attempted=False)
    assert engine.snapshot()["enabled"] is False
    engine.set_enabled(True)
    # Re-enabling on same settled game resumes waiting_settlement or awaiting_new_game safely.
    assert engine.snapshot()["enabled"] is True

    # Fresh game g2: first click -> stale retry succeeds -> NEVER a 3rd click -> 30s timeout from 1st click.
    engine.set_game_state("s1", "g2", "settled", history_len=24)
    clock.advance(0.5)
    assert engine.observe(AutoPlayObservation(WIN, 10, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    p1 = engine.observe(AutoPlayObservation(WIN, 11, clock(), HandReading(), None, ActionButtons(), settled_sc))
    assert p1 is not None and p1.kind == "rematch"
    g2_first_at = clock()
    engine.complete_plan(p1, ok=True)

    clock.advance(REMATCH_STALE_RETRY_SECONDS + 0.1)
    assert engine.observe(AutoPlayObservation(WIN, 12, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    p2 = engine.observe(AutoPlayObservation(WIN, 13, clock(), HandReading(), None, ActionButtons(), settled_sc))
    assert p2 is not None and p2.kind == "rematch" and p2.request_key == ("s1", "g2", -2, "rematch_retry")
    engine.complete_plan(p2, ok=True)
    assert "补点" in str(engine.snapshot()["message"])

    # Even 10 seconds later on the exact same settlement screen, NEVER emit a 3rd click!
    clock.advance(10.0)
    assert engine.observe(AutoPlayObservation(WIN, 14, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    clock.advance(2.0)
    assert engine.observe(AutoPlayObservation(WIN, 15, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None

    # Total timeout remains strictly bounded to REMATCH_NEW_GAME_TIMEOUT_SECONDS from first click.
    remaining = REMATCH_NEW_GAME_TIMEOUT_SECONDS - (clock() - g2_first_at) + 0.2
    assert remaining > 0
    clock.advance(remaining)
    engine.tick()
    assert engine.snapshot()["enabled"] is False
    assert engine.snapshot()["last_pause_reason"] == "rematch_timeout"
    assert first_clicked_at < g2_first_at


def test_graceful_stop_after_game_defers_first_click_and_hard_stops_second_or_f9():
    """Mid-game 1st stop request finishes current game (no rematch); 2nd click or F9 stops immediately."""
    from guance.application.rematch_types import Scene

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    assert engine.snapshot()["double_mode"] == "selective_2x"
    engine.set_running(True)
    engine.set_continue_mode("continuous")
    engine.set_game_state("s1", "g1", "active", history_len=4)
    engine.set_enabled(True)
    assert engine.snapshot()["enabled"] is True
    assert engine.snapshot()["stop_after_game"] is False

    # 1st UI stop mid-game -> defers until settlement (stays enabled to finish game, no rematch later).
    assert engine.request_stop() is True
    snap = engine.snapshot()
    assert snap["enabled"] is True
    assert snap["stop_after_game"] is True

    # Settlement arrives -> stops cleanly as 'completed', ZERO rematch attempts.
    engine.set_game_state("s1", "g1", "settled", history_len=24)
    snap2 = engine.snapshot()
    assert snap2["enabled"] is False
    assert snap2["stop_after_game"] is False
    assert snap2["phase"] == "completed"
    settled_sc = Scene("settlement", button=(784, 691, 979, 745), reason="verified_again", switch_button=(410, 693, 606, 748))
    assert engine.observe(AutoPlayObservation(WIN, 1, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None

    # Game 2 active: 1st stop -> deferred; 2nd stop -> immediate hard stop!
    engine.set_game_state("s1", "g2", "active", history_len=2)
    engine.set_enabled(True)
    assert engine.request_stop() is True
    assert engine.snapshot()["stop_after_game"] is True
    assert engine.request_stop() is False
    assert engine.snapshot()["enabled"] is False
    assert engine.snapshot()["stop_after_game"] is False
    assert engine.snapshot()["phase"] == "off"

    # Game 2 active: 1st stop -> deferred; F9 emergency pause -> immediate hard stop!
    engine.set_enabled(True)
    assert engine.request_stop() is True
    engine.pause("hotkey_stop")
    assert engine.snapshot()["enabled"] is False
    assert engine.snapshot()["stop_after_game"] is False
    assert engine.snapshot()["last_pause_reason"] == "hotkey_stop"

    # Non-active / settled game: 1st stop immediately disables without deferring.
    engine.set_game_state("s1", "g2", "settled", history_len=24)
    engine.set_enabled(True)
    assert engine.request_stop() is False
    assert engine.snapshot()["enabled"] is False


def test_consecutive_verified_popups_dismiss_up_to_cap_with_cooldown_and_anti_stuck_guard() -> None:
    """Up to 3 verified ad/promo popups per game dismiss cleanly with >=0.8s cooldown & anti-stuck cap."""
    from guance.application.autoplay import (
        MAX_POPUP_DISMISSALS_PER_GAME,
        MAX_SAME_POPUP_DISMISSALS,
        POPUP_DISMISS_COOLDOWN_SECONDS,
    )
    from guance.application.rematch_types import Scene

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_continue_mode("continuous")
    engine.set_game_state("s1", "g1", "settled", history_len=20)
    engine.set_enabled(True)

    ad_popup = Scene("other", button=(643, 116, 667, 140), reason="settlement_ad_popup")
    promo_popup = Scene("other", button=(1024, 104, 1055, 135), reason="settlement_promo_popup")
    ad_popup_shifted = Scene("other", button=(820, 118, 844, 142), reason="settlement_ad_popup")
    settled_sc = Scene(
        "settlement",
        button=(650, 538, 811, 583),
        reason="verified_again",
        switch_button=(316, 538, 478, 583),
    )

    # 1. Popup #1 (ad) before rematch -> 2 stable frames -> dismiss #1.
    assert engine.observe(AutoPlayObservation(WIN, 1, clock(), HandReading(), None, ActionButtons(), ad_popup)) is None
    clock.advance(0.1)
    p1 = engine.observe(AutoPlayObservation(WIN, 2, clock(), HandReading(), None, ActionButtons(), ad_popup))
    assert p1 is not None and p1.kind == "dismiss_popup"
    assert p1.request_key[-1] == "dismiss_popup_1"
    engine.complete_plan(p1, ok=True)

    # 2. Within POPUP_DISMISS_COOLDOWN_SECONDS (0.8s): Popup #2 MUST wait (no premature double-click).
    clock.advance(POST_SELECT_SETTLE_SECONDS + 0.15)
    assert engine.observe(AutoPlayObservation(WIN, 3, clock(), HandReading(), None, ActionButtons(), promo_popup)) is None
    clock.advance(0.1)
    assert engine.observe(AutoPlayObservation(WIN, 4, clock(), HandReading(), None, ActionButtons(), promo_popup)) is None

    # After cooldown expires: 2 fresh stable frames dismiss Popup #2 (promo)!
    clock.advance(POPUP_DISMISS_COOLDOWN_SECONDS)
    assert engine.observe(AutoPlayObservation(WIN, 5, clock(), HandReading(), None, ActionButtons(), promo_popup)) is None
    clock.advance(0.1)
    p2 = engine.observe(AutoPlayObservation(WIN, 6, clock(), HandReading(), None, ActionButtons(), promo_popup))
    assert p2 is not None and p2.kind == "dismiss_popup"
    assert p2.request_key[-1] == "dismiss_popup_2"
    engine.complete_plan(p2, ok=True)

    # 3. Settlement screen clears -> clicks 换桌 (#1).
    clock.advance(POST_SELECT_SETTLE_SECONDS + 0.1)
    assert engine.observe(AutoPlayObservation(WIN, 7, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    r1 = engine.observe(AutoPlayObservation(WIN, 8, clock(), HandReading(), None, ActionButtons(), settled_sc))
    assert r1 is not None and r1.kind == "rematch" and r1.label == "换桌"
    engine.complete_plan(r1, ok=True)
    assert engine.needs_rematch_watch() is True

    # 4. Clicking 换桌 triggers Popup #3 (shifted ad) -> dismissed in rematch watch (hits cap=3)!
    clock.advance(POPUP_DISMISS_COOLDOWN_SECONDS + 0.1)
    assert engine.observe(AutoPlayObservation(WIN, 9, clock(), HandReading(), None, ActionButtons(), ad_popup_shifted)) is None
    clock.advance(0.1)
    p3 = engine.observe(AutoPlayObservation(WIN, 10, clock(), HandReading(), None, ActionButtons(), ad_popup_shifted))
    assert p3 is not None and p3.kind == "dismiss_popup"
    assert p3.request_key[-1] == f"dismiss_popup_{MAX_POPUP_DISMISSALS_PER_GAME}"
    engine.complete_plan(p3, ok=True)
    assert engine.snapshot()["phase"] == "waiting_settlement"

    # 5. A 4th distinct popup past MAX_POPUP_DISMISSALS_PER_GAME (3) is strictly refused.
    clock.advance(POPUP_DISMISS_COOLDOWN_SECONDS + 0.2)
    assert engine.observe(AutoPlayObservation(WIN, 11, clock(), HandReading(), None, ActionButtons(), ad_popup)) is None
    clock.advance(0.1)
    assert engine.observe(AutoPlayObservation(WIN, 12, clock(), HandReading(), None, ActionButtons(), ad_popup)) is None

    # Settlement clears -> follow-up 换桌 (#2), total rematches strictly <= 2.
    clock.advance(0.1)
    assert engine.observe(AutoPlayObservation(WIN, 13, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    r2 = engine.observe(AutoPlayObservation(WIN, 14, clock(), HandReading(), None, ActionButtons(), settled_sc))
    assert r2 is not None and r2.kind == "rematch"
    engine.complete_plan(r2, ok=True)
    assert engine.snapshot()["rematches"] == 2

    # 6. Game 2: two stacked popups right AFTER clicking 换桌 (#1) both dismiss before 换桌 (#2).
    engine.set_game_state("s1", "g2", "active", history_len=2)
    engine.set_game_state("s1", "g2", "settled", history_len=20)
    clock.advance(0.2)
    assert engine.observe(AutoPlayObservation(WIN, 15, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    g2_r1 = engine.observe(AutoPlayObservation(WIN, 16, clock(), HandReading(), None, ActionButtons(), settled_sc))
    assert g2_r1 is not None and g2_r1.kind == "rematch"
    engine.complete_plan(g2_r1, ok=True)

    clock.advance(POST_SELECT_SETTLE_SECONDS + 0.1)
    assert engine.observe(AutoPlayObservation(WIN, 17, clock(), HandReading(), None, ActionButtons(), promo_popup)) is None
    clock.advance(0.1)
    g2_p1 = engine.observe(AutoPlayObservation(WIN, 18, clock(), HandReading(), None, ActionButtons(), promo_popup))
    assert g2_p1 is not None and g2_p1.kind == "dismiss_popup"
    engine.complete_plan(g2_p1, ok=True)
    assert engine.snapshot()["phase"] == "waiting_settlement"

    clock.advance(POPUP_DISMISS_COOLDOWN_SECONDS + 0.1)
    assert engine.observe(AutoPlayObservation(WIN, 19, clock(), HandReading(), None, ActionButtons(), ad_popup)) is None
    clock.advance(0.1)
    g2_p2 = engine.observe(AutoPlayObservation(WIN, 20, clock(), HandReading(), None, ActionButtons(), ad_popup))
    assert g2_p2 is not None and g2_p2.kind == "dismiss_popup"
    engine.complete_plan(g2_p2, ok=True)

    clock.advance(POST_SELECT_SETTLE_SECONDS + 0.1)
    assert engine.observe(AutoPlayObservation(WIN, 21, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    g2_r2 = engine.observe(AutoPlayObservation(WIN, 22, clock(), HandReading(), None, ActionButtons(), settled_sc))
    assert g2_r2 is not None and g2_r2.kind == "rematch"
    engine.complete_plan(g2_r2, ok=True)

    # 7. Game 3: stuck identical modal allows at most MAX_SAME_POPUP_DISMISSALS (2) clicks, refuses 3rd!
    engine.set_game_state("s1", "g3", "active", history_len=2)
    engine.set_game_state("s1", "g3", "settled", history_len=20)
    seq = 30
    dismissed_same = 0
    for _ in range(MAX_SAME_POPUP_DISMISSALS):
        clock.advance(POPUP_DISMISS_COOLDOWN_SECONDS + 0.2)
        assert engine.observe(AutoPlayObservation(WIN, seq, clock(), HandReading(), None, ActionButtons(), ad_popup)) is None
        seq += 1
        clock.advance(0.1)
        plan = engine.observe(AutoPlayObservation(WIN, seq, clock(), HandReading(), None, ActionButtons(), ad_popup))
        seq += 1
        assert plan is not None and plan.kind == "dismiss_popup"
        engine.complete_plan(plan, ok=True)
        dismissed_same += 1
    assert dismissed_same == MAX_SAME_POPUP_DISMISSALS
    # 3rd attempt on the exact same stuck box is strictly refused even though total(2) < cap(3).
    clock.advance(POPUP_DISMISS_COOLDOWN_SECONDS + 0.2)
    assert engine.observe(AutoPlayObservation(WIN, seq, clock(), HandReading(), None, ActionButtons(), ad_popup)) is None
    clock.advance(0.1)
    assert engine.observe(AutoPlayObservation(WIN, seq + 1, clock(), HandReading(), None, ActionButtons(), ad_popup)) is None


def test_defer_plan_for_own_window_rolls_back_without_pausing_and_preserves_stop_after_game() -> None:
    """Own-window foreground deferral must roll back quotas without pausing or dropping stop_after_game."""
    from guance.application.rematch_types import Scene

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_continue_mode("continuous")
    engine.set_game_state("s1", "g1", "active", history_len=4)
    engine.set_turn(_turn("pass", version=5, free_lead=False))
    engine.set_enabled(True)
    assert engine.request_stop() is True

    btns = ActionButtons(pass_box=PASS_BTN, pass_enabled=True, layout="forced_pass")
    assert engine.observe(_obs(clock, 1, _hand(), None, btns)) is None
    clock.advance(0.1)
    plan = engine.observe(_obs(clock, 2, _hand(), None, btns))
    assert plan is not None and plan.kind == "pass"

    # Focus moved to Guance right before click -> rollback without pausing or clearing stop_after_game!
    engine.defer_plan_for_own_window(plan)
    snap = engine.snapshot()
    assert snap["enabled"] is True
    assert snap["stop_after_game"] is True
    assert snap["pauses"] == 0
    assert snap["phase"] == "waiting_foreground"
    assert "本局结束后停止" in str(snap["message"])

    # Focus returns to game -> turn quota was rolled back so the pass plan re-emits cleanly.
    engine.set_waiting_foreground(False)
    assert engine.snapshot()["phase"] == "waiting_frame"
    assert engine.snapshot()["stop_after_game"] is True
    clock.advance(0.1)
    assert engine.observe(_obs(clock, 3, _hand(), None, btns)) is None
    clock.advance(0.1)
    retry = engine.observe(_obs(clock, 4, _hand(), None, btns))
    assert retry is not None and retry.kind == "pass"
    engine.complete_plan(retry, ok=True)

    # Also verify dismiss_popup quota rolls back cleanly and awaiting_new_game survives waiting_foreground.
    engine.set_turn(None)
    engine.set_game_state("s1", "g2", "active", history_len=2)
    engine.set_game_state("s1", "g2", "settled", history_len=20)
    engine.set_enabled(True)
    popup = Scene("other", button=(643, 116, 667, 140), reason="settlement_ad_popup")
    clock.advance(0.1)
    assert engine.observe(AutoPlayObservation(WIN, 5, clock(), HandReading(), None, ActionButtons(), popup)) is None
    clock.advance(0.1)
    dp = engine.observe(AutoPlayObservation(WIN, 6, clock(), HandReading(), None, ActionButtons(), popup))
    assert dp is not None and dp.kind == "dismiss_popup" and dp.request_key[-1] == "dismiss_popup_1"
    engine.defer_plan_for_own_window(dp)
    assert engine.snapshot()["pauses"] == 0
    assert engine.snapshot()["enabled"] is True
    engine.set_waiting_foreground(False)
    clock.advance(0.1)
    assert engine.observe(AutoPlayObservation(WIN, 7, clock(), HandReading(), None, ActionButtons(), popup)) is None
    clock.advance(0.1)
    dp_retry = engine.observe(AutoPlayObservation(WIN, 8, clock(), HandReading(), None, ActionButtons(), popup))
    assert dp_retry is not None and dp_retry.request_key[-1] == "dismiss_popup_1"
    engine.complete_plan(dp_retry, ok=True)

    # After clicking rematch, brief Guance focus must restore awaiting_new_game when focus returns.
    settled_sc = Scene("settlement", button=(650, 538, 811, 583), reason="verified_again")
    clock.advance(POST_SELECT_SETTLE_SECONDS + 0.1)
    assert engine.observe(AutoPlayObservation(WIN, 9, clock(), HandReading(), None, ActionButtons(), settled_sc)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    rm = engine.observe(AutoPlayObservation(WIN, 10, clock(), HandReading(), None, ActionButtons(), settled_sc))
    assert rm is not None and rm.kind == "rematch"
    engine.complete_plan(rm, ok=True)
    assert engine.snapshot()["phase"] == "awaiting_new_game"
    engine.set_waiting_foreground(True)
    assert engine.snapshot()["phase"] == "waiting_foreground"
    engine.set_waiting_foreground(False)
    assert engine.snapshot()["phase"] == "awaiting_new_game"


def test_defer_plan_for_refocus_rolls_back_and_enforces_fresh_frame_floor() -> None:
    """defer_plan_for_refocus must roll back unattempted plans and reject stale pre-floor frames."""
    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_game_state("s1", "g1", "active", history_len=3)
    engine.set_turn(_turn("play", version=7, free_lead=True))
    engine.set_enabled(True)

    btns = ActionButtons(play_box=PLAY_BTN, play_enabled=True, layout="lead")
    sel_mismatch = SelectionCheck(status="mismatch", target_slots=(0,))
    sel_match = SelectionCheck(status="match", target_slots=(0,))

    # 1. Select rollback preserves attempt budget and advances frame_floor.
    assert engine.observe(_obs(clock, 1, _hand(), sel_mismatch, btns)) is None
    clock.advance(0.1)
    sel_plan = engine.observe(_obs(clock, 2, _hand(), sel_mismatch, btns))
    assert sel_plan is not None and sel_plan.kind == "select"
    engine.defer_plan_for_refocus(sel_plan, settle_seconds=0.15)
    assert engine.snapshot()["enabled"] is True
    assert engine.snapshot()["pauses"] == 0
    assert engine.snapshot()["phase"] == "waiting_frame"

    # Pre-floor frames (t + 0.05, t + 0.14) MUST be ignored completely.
    clock.advance(0.05)
    assert engine.observe(_obs(clock, 3, _hand(0), sel_match, btns)) is None
    clock.advance(0.09)
    assert engine.observe(_obs(clock, 4, _hand(0), sel_match, btns)) is None

    # 2. Fresh frames at/after floor require full 2-frame stability before emitting play plan.
    clock.advance(0.02)  # now +0.16s >= 0.15s
    assert engine.observe(_obs(clock, 5, _hand(0), sel_match, btns)) is None
    clock.advance(0.05)
    play_plan = engine.observe(_obs(clock, 6, _hand(0), sel_match, btns))
    assert play_plan is not None and play_plan.kind == "play"

    # Play rollback restores _submitted so the same turn can submit cleanly on fresh frames.
    engine.defer_plan_for_refocus(play_plan, settle_seconds=0.15)
    assert engine.snapshot()["pauses"] == 0
    clock.advance(0.16)
    assert engine.observe(_obs(clock, 7, _hand(0), sel_match, btns)) is None
    clock.advance(0.05)
    retry = engine.observe(_obs(clock, 8, _hand(0), sel_match, btns))
    assert retry is not None and retry.kind == "play"
    engine.complete_plan(retry, ok=True)
    assert engine.snapshot()["phase"] == "awaiting_ack"


def test_duo_team_settlement_uniformly_clicks_play_again_on_initial_and_retry_while_solo_clicks_switch() -> None:
    """Route 1: duo team settlement clicks '再来一局' (button) for both captain & teammate; solo still clicks '换桌'."""
    from guance.application.autoplay import (
        REMATCH_STALE_RETRY_SECONDS,
        TEAM_REMATCH_NEW_GAME_TIMEOUT_SECONDS,
    )
    from guance.ports.vision import Scene

    clock = FakeClock()
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_continue_mode("continuous", 0)
    engine.set_game_state("s-team", "g-team-1", "active", history_len=4)
    engine.set_enabled(True)

    again_box = (488, 416, 605, 449)
    switch_box = (231, 418, 349, 451)
    team_scene = Scene(
        "settlement",
        button=again_box,
        switch_button=switch_box,
        reason="verified_team_settlement",
    )

    # 1. Duo settlement initial click must land on '再来一局' (again_box), NOT '换对手' (switch_box).
    engine.set_game_state("s-team", "g-team-1", "settled", history_len=80)
    assert engine.observe(AutoPlayObservation(WIN, 1, clock(), HandReading(), None, ActionButtons(), team_scene)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    plan1 = engine.observe(AutoPlayObservation(WIN, 2, clock(), HandReading(), None, ActionButtons(), team_scene))
    assert plan1 is not None and plan1.kind == "rematch"
    assert plan1.is_team_rematch is True
    assert plan1.label == "再来一局"
    px1, py1 = plan1.points[0]
    assert WIN[0] + again_box[0] <= px1 <= WIN[0] + again_box[2]
    assert WIN[1] + again_box[1] <= py1 <= WIN[1] + again_box[3]
    engine.complete_plan(plan1, ok=True)
    assert engine.snapshot()["phase"] == "awaiting_new_game"
    assert "再来一局" in str(engine.snapshot()["message"])
    assert "换对手" not in str(engine.snapshot()["message"])

    # 2. Bounded stale-settlement retry after >=5s also clicks '再来一局' (at most once).
    clock.advance(REMATCH_STALE_RETRY_SECONDS + 0.1)
    assert engine.observe(AutoPlayObservation(WIN, 3, clock(), HandReading(), None, ActionButtons(), team_scene)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    plan2 = engine.observe(AutoPlayObservation(WIN, 4, clock(), HandReading(), None, ActionButtons(), team_scene))
    assert plan2 is not None and plan2.kind == "rematch"
    assert plan2.request_key[-1] == "rematch_retry"
    assert plan2.is_team_rematch is True
    assert plan2.label == "再来一局"
    px2, py2 = plan2.points[0]
    assert WIN[0] + again_box[0] <= px2 <= WIN[0] + again_box[2]
    assert WIN[1] + again_box[1] <= py2 <= WIN[1] + again_box[3]
    engine.complete_plan(plan2, ok=True)

    # No third click even if still stuck on the same settlement sheet.
    clock.advance(REMATCH_STALE_RETRY_SECONDS + 2.0)
    assert engine.observe(AutoPlayObservation(WIN, 5, clock(), HandReading(), None, ActionButtons(), team_scene)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    assert engine.observe(AutoPlayObservation(WIN, 6, clock(), HandReading(), None, ActionButtons(), team_scene)) is None

    # 3. Verify 65s teammate-ready timeout message references '再来一局', not '换对手'.
    clock.advance(TEAM_REMATCH_NEW_GAME_TIMEOUT_SECONDS)
    engine.tick()
    assert engine.snapshot()["phase"] == "paused"
    assert engine.snapshot()["last_pause_reason"] == "rematch_timeout"
    assert "再来一局" in str(engine.snapshot()["message"])
    assert "换对手" not in str(engine.snapshot()["message"])

    # 4. Solo classic settlement (verified_again) MUST still click '换桌' (switch_button).
    engine2 = AutoPlayEngine(clock=clock)
    engine2.set_running(True)
    engine2.set_continue_mode("continuous", 0)
    engine2.set_game_state("s-solo", "g-solo-1", "active", history_len=4)
    engine2.set_enabled(True)
    engine2.set_game_state("s-solo", "g-solo-1", "settled", history_len=80)
    solo_scene = Scene("settlement", button=again_box, switch_button=switch_box, reason="verified_again")
    assert engine2.observe(AutoPlayObservation(WIN, 1, clock(), HandReading(), None, ActionButtons(), solo_scene)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    solo_plan = engine2.observe(AutoPlayObservation(WIN, 2, clock(), HandReading(), None, ActionButtons(), solo_scene))
    assert solo_plan is not None and solo_plan.kind == "rematch"
    assert solo_plan.is_team_rematch is False
    assert solo_plan.label == "换桌"
    sx, sy = solo_plan.points[0]
    assert WIN[0] + switch_box[0] <= sx <= WIN[0] + switch_box[2]
    assert WIN[1] + switch_box[1] <= sy <= WIN[1] + switch_box[3]


def test_duo_team_settlement_routes_captain_to_switch_and_teammate_to_again_with_fallback() -> None:
    """Auto captain detection clicks '换对手' for captain, '再来一局' for teammate, with 5s anti-deadlock fallback."""
    from guance.application.autoplay import REMATCH_STALE_RETRY_SECONDS
    from guance.ports.vision import Scene

    clock = FakeClock(1200.0)
    again_box = (660, 540, 810, 582)
    switch_box = (320, 540, 480, 582)
    team_scene = Scene(
        "settlement",
        button=again_box,
        switch_button=switch_box,
        reason="verified_team_settlement",
    )

    # 1. Auto-detected CAPTAIN (>=3 clean teammate_not_captain frames, 0 captain badge hits) -> clicks '换对手'.
    engine = AutoPlayEngine(clock=clock)
    engine.set_running(True)
    engine.set_continue_mode("continuous", 0)
    engine.set_game_state("s-cap", "g-cap-1", "active", history_len=2)
    engine.set_enabled(True)
    assert engine.needs_captain_vote() is True
    for _ in range(3):
        engine.observe_captain_signal("teammate_not_captain")
    assert engine.needs_captain_vote() is False
    assert engine.snapshot()["detected_team_role"] == "captain"

    engine.set_game_state("s-cap", "g-cap-1", "settled", history_len=80)
    assert engine.observe(AutoPlayObservation(WIN, 1, clock(), HandReading(), None, ActionButtons(), team_scene)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    cap_plan = engine.observe(AutoPlayObservation(WIN, 2, clock(), HandReading(), None, ActionButtons(), team_scene))
    assert cap_plan is not None and cap_plan.kind == "rematch"
    assert cap_plan.is_team_rematch is True
    assert cap_plan.label == "换对手"
    cx, cy = cap_plan.points[0]
    assert WIN[0] + switch_box[0] <= cx <= WIN[0] + switch_box[2]
    assert WIN[1] + switch_box[1] <= cy <= WIN[1] + switch_box[3]
    engine.complete_plan(cap_plan, ok=True)
    assert "换对手" in str(engine.snapshot()["message"])

    # 2. Belt-and-suspenders 5s stale-settlement fallback in auto mode: degrades retry to '再来一局' so never deadlocks.
    clock.advance(REMATCH_STALE_RETRY_SECONDS + 0.1)
    assert engine.observe(AutoPlayObservation(WIN, 3, clock(), HandReading(), None, ActionButtons(), team_scene)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    fb_plan = engine.observe(AutoPlayObservation(WIN, 4, clock(), HandReading(), None, ActionButtons(), team_scene))
    assert fb_plan is not None and fb_plan.kind == "rematch"
    assert fb_plan.request_key[-1] == "rematch_retry"
    assert fb_plan.label == "再来一局"
    fx, fy = fb_plan.points[0]
    assert WIN[0] + again_box[0] <= fx <= WIN[0] + again_box[2]
    assert WIN[1] + again_box[1] <= fy <= WIN[1] + again_box[3]
    engine.complete_plan(fb_plan, ok=True)

    # 3. New game resets votes cleanly; >=2 teammate_captain hits -> TEAMMATE -> clicks '再来一局' (positive evidence wins).
    engine.set_game_state("s-cap", "g-cap-2", "active", history_len=1)
    assert engine.snapshot()["detected_team_role"] == "unknown"
    assert engine.needs_captain_vote() is True
    engine.observe_captain_signal("teammate_not_captain")
    engine.observe_captain_signal("teammate_captain")
    engine.observe_captain_signal("teammate_captain")
    assert engine.snapshot()["detected_team_role"] == "teammate"
    assert engine.needs_captain_vote() is False

    engine.set_game_state("s-cap", "g-cap-2", "settled", history_len=70)
    assert engine.observe(AutoPlayObservation(WIN, 5, clock(), HandReading(), None, ActionButtons(), team_scene)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    mate_plan = engine.observe(AutoPlayObservation(WIN, 6, clock(), HandReading(), None, ActionButtons(), team_scene))
    assert mate_plan is not None and mate_plan.kind == "rematch"
    assert mate_plan.label == "再来一局"
    mx, my = mate_plan.points[0]
    assert WIN[0] + again_box[0] <= mx <= WIN[0] + again_box[2]
    assert WIN[1] + again_box[1] <= my <= WIN[1] + again_box[3]
    engine.complete_plan(mate_plan, ok=True)

    # 4. Explicit manual override works with zero visual votes and is locked while armed.
    engine.set_enabled(False)
    engine.set_team_settlement_role("captain")
    assert engine.snapshot()["team_settlement_role"] == "captain"
    engine.set_game_state("s-cap", "g-cap-3", "active", history_len=1)
    engine.set_enabled(True)
    assert engine.needs_captain_vote() is False
    engine.set_team_settlement_role("teammate")  # ignored while armed
    assert engine.snapshot()["team_settlement_role"] == "captain"
    engine.set_game_state("s-cap", "g-cap-3", "settled", history_len=65)
    assert engine.observe(AutoPlayObservation(WIN, 7, clock(), HandReading(), None, ActionButtons(), team_scene)) is None
    clock.advance(SETTLEMENT_SETTLE_SECONDS)
    forced_plan = engine.observe(AutoPlayObservation(WIN, 8, clock(), HandReading(), None, ActionButtons(), team_scene))
    assert forced_plan is not None and forced_plan.label == "换对手"

