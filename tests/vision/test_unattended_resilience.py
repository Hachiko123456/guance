"""Regression tests for Module 1:
1. hand._card_rows() first-hit top-edge detection (eliminates internal printed-ink
   false peaks like y=341 across 5 raised '5' bomb cards vs 1 unraised card at y=343).
2. AutoPlayEngine unattended_resilience=True:
   - Stalled post-select visual wait falls back to safe pass (follow) or play (free lead)
     before Tencent's 15s hosting timer.
   - selection_failed / play_disabled / ack_timeout recover cleanly without permanently
     pausing unattended overnight runs (while enforcing hard safety stops and caps).
   - Team rematch timeout allows bounded re-waits for slow teammate PCs.
"""
from __future__ import annotations

import numpy as np

from guance.application.autoplay import (
    ACK_TIMEOUT_SECONDS,
    MAX_SELECT_ATTEMPTS,
    POST_SELECT_SETTLE_SECONDS,
    STALLED_FREE_LEAD_PLAY_FALLBACK_SECONDS,
    STALLED_PLAY_PASS_FALLBACK_SECONDS,
    TEAM_REMATCH_NEW_GAME_TIMEOUT_SECONDS,
    UNATTENDED_MAX_CONSECUTIVE_ACK_TIMEOUTS,
    UNATTENDED_TEAM_REMATCH_REWAIT_LIMIT,
    AutoPlayEngine,
    AutoPlayObservation,
    TurnContext,
)
from guance.infrastructure.vision import hand as hand_mod
from guance.ports.vision import ActionButtons, HandReading, Scene, SelectionCheck, VisibleCard

WIN = (100, 50, 961, 534)
PLAY_BTN = (580, 163, 707, 207)
PASS_BTN = (195, 163, 323, 207)


class _Clock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _turn(action: str = "play", version: int = 2, free_lead: bool = False) -> TurnContext:
    return TurnContext(
        session_id="s1",
        game_id="g1",
        state_version=version,
        request_id=f"r{version}",
        free_lead=free_lead,
        action=action,  # type: ignore[arg-type]
        target_cards=(17, 18) if action == "play" else (),
        label="55555" if action == "play" else "不出",
    )


def _hand(*raised_indices: int) -> HandReading:
    cards = tuple(
        VisibleCard(
            face=f"{r}S",
            raised=(i in raised_indices),
            corner=(100 + 50 * i, 412 if i in raised_indices else 422, 128 + 50 * i, 467),
        )
        for i, r in enumerate(("K", "5", "5", "5", "5", "5"))
    )
    return HandReading(cards=cards)


def test_card_rows_ignores_internal_ink_bottom_inside_raised_cards() -> None:
    """Reproduce exact 20261219-041727-game-0014-v35 geometry:
    5 raised cards at y=334 whose printed '5' glyphs create 65px of false
    dark->white transition at y=341, competing against 1 unraised card at y=343 (56px).
    """
    paper = np.zeros((hand_mod.HEIGHT, hand_mod.WIDTH), dtype=bool)
    left, right = 239, 618
    # 1 unraised card on the left: x=239..295 (56px wide), top edge at y=343
    paper[343:440, 239:295] = True
    # 5 raised cards on the right: x=301..616 (315px wide), top edge at y=334
    paper[334:430, 301:616] = True
    # Carve internal glyph ink stripes at y=338..340 (65px wide) inside the 5 raised cards
    # so naive (paper[1:] & ~paper[:-1]) would see 65px at y=341 > 56px at y=343!
    for offset in range(5):
        gx = 308 + offset * 62
        paper[338:341, gx : gx + 13] = False

    rows = hand_mod._card_rows(paper, left, right)
    assert (343, False) in rows, f"Expected true unraised home_y=343, got {rows}"
    assert (334, True) in rows, f"Expected raised_y=334, got {rows}"
    assert all(y != 341 for y, _ in rows)


def test_unattended_stalled_follow_play_falls_back_to_safe_pass() -> None:
    clock = _Clock()
    engine = AutoPlayEngine(clock=clock, unattended_resilience=True)
    engine.set_running(True)
    engine.set_enabled(True)
    engine.set_turn(_turn("play", version=10, free_lead=False))
    btns = ActionButtons(play_box=PLAY_BTN, play_enabled=True, pass_box=PASS_BTN, pass_enabled=True, layout="follow")
    unreadable = HandReading(wait_reason="unstable_layout")

    # Still waiting at 6.1s (below 6.5s fallback)
    assert engine.observe(AutoPlayObservation(WIN, 1, clock.t, unreadable, None, btns)) is None
    clock.advance(6.1)
    assert engine.observe(AutoPlayObservation(WIN, 2, clock.t, unreadable, None, btns)) is None
    assert "持续异常" in str(engine.snapshot()["message"])

    # Past 6.5s -> 2-frame pass button confirmation -> emits safe pass instead of 15s hosting!
    clock.advance(0.5)
    assert engine.observe(AutoPlayObservation(WIN, 3, clock.t, unreadable, None, btns)) is None
    clock.advance(0.1)
    plan = engine.observe(AutoPlayObservation(WIN, 4, clock.t, unreadable, None, btns))
    assert plan is not None and plan.kind == "pass"
    engine.complete_plan(plan, ok=True)
    assert engine.snapshot()["enabled"] is True
    assert engine.snapshot()["unattended_recoveries"] == 1


def test_unattended_stalled_free_lead_after_select_clicks_enabled_play() -> None:
    clock = _Clock()
    engine = AutoPlayEngine(clock=clock, unattended_resilience=True)
    engine.set_running(True)
    engine.set_enabled(True)
    engine.set_turn(_turn("play", version=12, free_lead=True))
    btns = ActionButtons(play_box=PLAY_BTN, play_enabled=True, layout="lead")
    mismatch = SelectionCheck("mismatch", target_slots=(1, 2, 3, 4, 5), missing=("5H",))

    # Select succeeds first
    engine.observe(AutoPlayObservation(WIN, 1, clock.t, _hand(), mismatch, btns))
    clock.advance(0.1)
    sel = engine.observe(AutoPlayObservation(WIN, 2, clock.t, _hand(), mismatch, btns))
    assert sel is not None and sel.kind == "select"
    engine.complete_plan(sel, ok=True)

    # Post-select reading stalls past 7.5s while Tencent's yellow Play button is enabled
    clock.advance(POST_SELECT_SETTLE_SECONDS + 0.1)
    unreadable = HandReading(wait_reason="unstable_layout")
    assert engine.observe(AutoPlayObservation(WIN, 3, clock.t, unreadable, None, btns)) is None
    clock.advance(STALLED_FREE_LEAD_PLAY_FALLBACK_SECONDS + 0.1)
    assert engine.observe(AutoPlayObservation(WIN, 4, clock.t, unreadable, None, btns)) is None
    clock.advance(0.1)
    play_plan = engine.observe(AutoPlayObservation(WIN, 5, clock.t, unreadable, None, btns))
    assert play_plan is not None and play_plan.kind == "play"
    assert engine.snapshot()["unattended_recoveries"] == 1


def test_unattended_ack_timeout_recovers_until_cap_and_hard_stops_still_pause() -> None:
    clock = _Clock()
    engine = AutoPlayEngine(clock=clock, unattended_resilience=True)
    engine.set_running(True)
    engine.set_enabled(True)
    btns = ActionButtons(play_box=PLAY_BTN, play_enabled=True, pass_box=PASS_BTN, pass_enabled=True, layout="follow")
    match = SelectionCheck("match", target_slots=(1, 2))

    # First (limit - 1) ack timeouts recover cleanly without pausing
    for i in range(UNATTENDED_MAX_CONSECUTIVE_ACK_TIMEOUTS - 1):
        v = 20 + i
        engine.set_turn(_turn("play", version=v, free_lead=False))
        engine.observe(AutoPlayObservation(WIN, 10 + 2 * i, clock.t, _hand(1, 2), match, btns))
        clock.advance(0.1)
        p = engine.observe(AutoPlayObservation(WIN, 11 + 2 * i, clock.t, _hand(1, 2), match, btns))
        assert p is not None and p.kind == "play"
        engine.complete_plan(p, ok=True)
        clock.advance(ACK_TIMEOUT_SECONDS + 0.1)
        engine.tick()
        assert engine.snapshot()["enabled"] is True
        assert engine.snapshot()["phase"] == "armed"

    # Next consecutive ack timeout hits cap and safely pauses
    engine.set_turn(_turn("play", version=30, free_lead=False))
    engine.observe(AutoPlayObservation(WIN, 30, clock.t, _hand(1, 2), match, btns))
    clock.advance(0.1)
    p_last = engine.observe(AutoPlayObservation(WIN, 31, clock.t, _hand(1, 2), match, btns))
    assert p_last is not None
    engine.complete_plan(p_last, ok=True)
    clock.advance(ACK_TIMEOUT_SECONDS + 0.1)
    engine.tick()
    assert engine.snapshot()["enabled"] is False
    assert engine.snapshot()["last_pause_reason"] == "ack_timeout"


def test_unattended_team_rematch_rewait_extends_before_pausing() -> None:
    clock = _Clock()
    engine = AutoPlayEngine(clock=clock, unattended_resilience=True)
    engine.set_running(True)
    engine.set_continue_mode("continuous")
    engine.set_game_state("s1", "g1", "settled", history_len=20)
    engine.set_enabled(True)
    # Force an active game -> settled transition
    engine.set_game_state("s1", "g2", "active", history_len=1)
    engine.set_game_state("s1", "g2", "settled", history_len=25)
    sc = Scene("settlement", button=(650, 538, 811, 583), reason="verified_team_settlement")
    btns = ActionButtons()
    clock.advance(0.1)
    engine.observe(AutoPlayObservation(WIN, 1, clock.t, HandReading(), None, btns, sc))
    clock.advance(1.1)
    rem = engine.observe(AutoPlayObservation(WIN, 2, clock.t, HandReading(), None, btns, sc))
    assert rem is not None and rem.kind == "rematch" and rem.is_team_rematch is True
    engine.complete_plan(rem, ok=True)

    # First UNATTENDED_TEAM_REMATCH_REWAIT_LIMIT timeouts re-wait silently
    for k in range(UNATTENDED_TEAM_REMATCH_REWAIT_LIMIT):
        clock.advance(TEAM_REMATCH_NEW_GAME_TIMEOUT_SECONDS + 0.1)
        engine.tick()
        assert engine.snapshot()["enabled"] is True, f"Paused early on re-wait {k + 1}"

    # Next timeout past limit finally pauses cleanly
    clock.advance(TEAM_REMATCH_NEW_GAME_TIMEOUT_SECONDS + 0.1)
    engine.tick()
    assert engine.snapshot()["enabled"] is False
    assert engine.snapshot()["last_pause_reason"] == "rematch_timeout"
