"""Unit tests for Module 2: Dual 54-card cooperative doubling (Option A) & late randomized clicking."""
from __future__ import annotations

import pytest

from guance.application.autoplay import (
    AutoPlayEngine,
    AutoPlayObservation,
    LATE_DOUBLE_HARD_DEADLINE_SECONDS,
)
from guance.domain.opening_strength import (
    DEFAULT_DUAL_OPP_4X_BRAKE_DELTA,
    DEFAULT_DUAL_TEAM_DOUBLE_THRESHOLD,
    evaluate_opening_double,
    extract_opening_hand_features,
)
from guance.ports.vision import ActionButtons, HandReading


def _build_two_disjoint_hands() -> tuple[list[int], list[int], list[int]]:
    """Build deterministic disjoint 27-card hands at level=2:
    - strong_hand (~8.5+ score): 2 red heart 2 wilds + 2 RJ + natural 5-bomb of Aces + fillers
    - medium_hand (~5.5 score): 1 BJ + natural 4-bomb of Kings + fillers
    - weak_hand (~1.5 score): scattered low cards with no bombs/wilds/jokers
    All three are guaranteed pairwise disjoint on wire codes (copy 0 vs copy 1).
    """
    # Use deck copies carefully so strong_hand & medium_hand are strictly disjoint,
    # and strong_hand & weak_hand are strictly disjoint.
    strong = [
        (0 << 8) | (2 << 4) | 2,  # H2 wild copy 0
        (1 << 8) | (2 << 4) | 2,  # H2 wild copy 1
        (0 << 8) | 15,  # RJ copy 0
        (1 << 8) | 15,  # RJ copy 1
        # 5-bomb of Aces: SA0, SA1, HA0, CA0, DA0
        (0 << 8) | (1 << 4) | 1,
        (1 << 8) | (1 << 4) | 1,
        (0 << 8) | (2 << 4) | 1,
        (0 << 8) | (3 << 4) | 1,
        (0 << 8) | (4 << 4) | 1,
        # Paired Qs + paired 10s (copy 1 suits 1/2, strictly disjoint from medium & weak)
        # so strong scores ~10.3: solo-doubles (>=7.30), team strong+medium (>=11.0),
        # yet team strong+weak (~10.3 < 11.0) cancels reckless solo 2x!
        (0 << 8) | (1 << 4) | 12,
        (0 << 8) | (2 << 4) | 12,
        (1 << 8) | (1 << 4) | 10,
        (1 << 8) | (2 << 4) | 10,
        # Paired fillers (14 cards: 7 pairs)
        (0 << 8) | (1 << 4) | 3, (0 << 8) | (2 << 4) | 3,
        (0 << 8) | (1 << 4) | 4, (0 << 8) | (2 << 4) | 4,
        (0 << 8) | (1 << 4) | 5, (0 << 8) | (2 << 4) | 5,
        (0 << 8) | (1 << 4) | 6, (0 << 8) | (2 << 4) | 6,
        (0 << 8) | (1 << 4) | 7, (0 << 8) | (2 << 4) | 7,
        (0 << 8) | (1 << 4) | 8, (0 << 8) | (2 << 4) | 8,
        (0 << 8) | (1 << 4) | 9, (0 << 8) | (2 << 4) | 9,
    ]
    medium = [
        (0 << 8) | 14,  # BJ copy 0
        (1 << 8) | 14,  # BJ copy 1
        # 4-bomb of Ks: SK0, HK0, CK0, DK0
        (0 << 8) | (1 << 4) | 13,
        (0 << 8) | (2 << 4) | 13,
        (0 << 8) | (3 << 4) | 13,
        (0 << 8) | (4 << 4) | 13,
        # 4-bomb of Js: SJ0, HJ0, CJ0, DJ0
        (0 << 8) | (1 << 4) | 11,
        (0 << 8) | (2 << 4) | 11,
        (0 << 8) | (3 << 4) | 11,
        (0 << 8) | (4 << 4) | 11,
        # 17 paired/triple fillers strictly disjoint from strong
        (0 << 8) | (3 << 4) | 3, (0 << 8) | (4 << 4) | 3,
        (0 << 8) | (3 << 4) | 4, (0 << 8) | (4 << 4) | 4,
        (0 << 8) | (3 << 4) | 5, (0 << 8) | (4 << 4) | 5,
        (0 << 8) | (3 << 4) | 6, (0 << 8) | (4 << 4) | 6,
        (0 << 8) | (3 << 4) | 7, (0 << 8) | (4 << 4) | 7,
        (0 << 8) | (3 << 4) | 8, (0 << 8) | (4 << 4) | 8,
        (0 << 8) | (3 << 4) | 9, (0 << 8) | (4 << 4) | 9,
        (0 << 8) | (1 << 4) | 10, (0 << 8) | (2 << 4) | 10,
        (0 << 8) | (3 << 4) | 10,
    ]
    weak = [
        # Strictly disjoint from strong; no jokers, no H2 wild, no bombs, no straight flush!
        (1 << 8) | (3 << 4) | 3, (1 << 8) | (4 << 4) | 3,
        (1 << 8) | (3 << 4) | 4, (1 << 8) | (4 << 4) | 4,
        (1 << 8) | (3 << 4) | 5, (1 << 8) | (4 << 4) | 5,
        (1 << 8) | (3 << 4) | 6, (1 << 8) | (4 << 4) | 6,
        # Skip rank 7 in suits 3/4 so no 5-card straight flush exists!
        (1 << 8) | (3 << 4) | 8, (1 << 8) | (4 << 4) | 8,
        (1 << 8) | (3 << 4) | 9, (1 << 8) | (4 << 4) | 9,
        (1 << 8) | (3 << 4) | 10, (1 << 8) | (4 << 4) | 10,
        (1 << 8) | (3 << 4) | 11, (1 << 8) | (4 << 4) | 11,
        # Skip rank 12 in suits 3/4 so no 5-card straight flush exists!
        (1 << 8) | (3 << 4) | 13, (1 << 8) | (4 << 4) | 13,
        (1 << 8) | (2 << 4) | 1, (1 << 8) | (3 << 4) | 1, (1 << 8) | (4 << 4) | 1,
        (1 << 8) | (1 << 4) | 3, (1 << 8) | (2 << 4) | 4,
        (1 << 8) | (1 << 4) | 5, (1 << 8) | (2 << 4) | 6,
        (1 << 8) | (1 << 4) | 8, (1 << 8) | (2 << 4) | 9,
    ]
    assert len(strong) == 27 and len(medium) == 27 and len(weak) == 27
    assert set(strong).isdisjoint(set(medium))
    assert set(strong).isdisjoint(set(weak))
    return strong, medium, weak


def _make_double_obs(t: float, *, double_enabled: bool = True) -> AutoPlayObservation:
    return AutoPlayObservation(
        window_rect=(0, 0, 1280, 720),
        frame_seq=int(t * 10) + 1,
        captured_at=t,
        reading=HandReading((), "ok"),
        selection=None,
        buttons=ActionButtons(
            layout="double",
            no_double_enabled=True,
            no_double_box=(400, 500, 520, 550),
            double_enabled=double_enabled,
            double_box=(600, 500, 720, 550) if double_enabled else None,
        ),
    )


def test_dual_team_option_a_symmetric_and_opp4x_brake():
    strong, medium, weak = _build_two_disjoint_hands()
    f_strong = extract_opening_hand_features(strong, 2)
    f_medium = extract_opening_hand_features(medium, 2)
    f_weak = extract_opening_hand_features(weak, 2)

    assert f_strong.score >= 8.0
    assert 3.5 <= f_medium.score < 7.30
    assert f_weak.score < 1.0

    # 1. Symmetry: PC A (strong + medium) and PC B (medium + strong) produce identical team score & action!
    d_a = evaluate_opening_double(strong, 2, partner_hand=medium)
    d_b = evaluate_opening_double(medium, 2, partner_hand=strong)
    assert d_a.action == "double_2x"
    assert d_b.action == "double_2x"
    assert d_a.score == d_b.score == round(f_strong.score + f_medium.score, 4)
    assert d_a.threshold == DEFAULT_DUAL_TEAM_DOUBLE_THRESHOLD

    # 2. Strong hand + weak partner (< 12.20): cancels reckless solo 2x!
    # Solo strong would double (>= 7.30), but dual team sees weak partner and stays 1x.
    solo_strong = evaluate_opening_double(strong, 2)
    assert solo_strong.action == "double_2x"
    team_strong_weak = evaluate_opening_double(strong, 2, partner_hand=weak)
    assert f_strong.score + f_weak.score < DEFAULT_DUAL_TEAM_DOUBLE_THRESHOLD
    assert team_strong_weak.action == "no_double"
    assert team_strong_weak.reason == "dual_team_below_threshold"

    # 3. Opp 4x brake: raises cutoff from 12.20 to 14.70!
    # Pick a threshold right below team_score so normal doubles, then opp_4x brakes it.
    team_sum = f_strong.score + f_medium.score
    brake_thresh = round(team_sum - 1.0, 2)  # normal: team_sum >= brake_thresh -> double_2x
    d_no4x = evaluate_opening_double(
        strong, 2, partner_hand=medium, opp_has_4x=False, team_threshold=brake_thresh
    )
    d_with4x = evaluate_opening_double(
        strong, 2, partner_hand=medium, opp_has_4x=True, team_threshold=brake_thresh
    )
    assert d_no4x.action == "double_2x"
    assert d_with4x.action == "no_double"
    assert d_with4x.threshold == round(brake_thresh + DEFAULT_DUAL_OPP_4X_BRAKE_DELTA, 4)
    assert d_with4x.reason.startswith("dual_team_opp4x_brake<")

    # 4. Fail-closed on overlapping or incomplete partner hand -> falls back cleanly to single hand!
    overlapping = list(medium)
    overlapping[0] = strong[0]
    d_overlap = evaluate_opening_double(strong, 2, partner_hand=overlapping)
    assert d_overlap.action == "double_2x"
    assert d_overlap.score == f_strong.score
    assert d_overlap.reason == "score>=7.30"

    d_short = evaluate_opening_double(strong, 2, partner_hand=medium[:20])
    assert d_short.action == "double_2x"
    assert d_short.score == f_strong.score


def test_late_random_double_delay_observes_opp4x_and_exits_early_when_both_opps_acted():
    strong, medium, _ = _build_two_disjoint_hands()
    f_strong = extract_opening_hand_features(strong, 2)
    f_medium = extract_opening_hand_features(medium, 2)
    team_sum = f_strong.score + f_medium.score
    # Set team threshold so team_sum passes normal cutoff, but fails opp_4x (+2.5) brake!
    thresh = round(team_sum - 1.0, 2)

    now = [100.0]
    # rng returns 0.5 -> main branch (70%): 7.0 + 0.5*(9.2-7.0) = 8.1s
    rng_vals = iter([0.5, 0.5, 0.5])
    eng = AutoPlayEngine(
        clock=lambda: now[0],
        dual_team_double=True,
        dual_team_threshold=thresh,
        late_random_double_delay=True,
        double_delay_rng=lambda: next(rng_vals, 0.5),
    )
    eng.set_running(True)
    eng.set_enabled(True)
    eng.set_game_state(
        "s1", "g1", "waiting_start",
        opening_hand=strong,
        opening_level=2,
        partner_opening_hand=medium,
        opp_has_4x=False,
        both_opps_acted=False,
    )

    # At t=100.0, 103.0, 105.0 -> MUST wait (no click yet)
    for dt in (0.0, 3.0, 5.0):
        now[0] = 100.0 + dt
        assert eng.observe(_make_double_obs(now[0])) is None
        assert "观察加倍局面" in eng.snapshot()["message"]

    # At t=105.2, live cmd=3003 reports opponent 4x AND both opponents acted!
    # Early-exit adds 0.6 + 0.5*(1.6-0.6) = 1.1s -> ready_at = 106.3s (earlier than 108.1s!)
    now[0] = 105.2
    eng.set_game_state(
        "s1", "g1", "waiting_start",
        opening_hand=strong,
        opening_level=2,
        partner_opening_hand=medium,
        opp_has_4x=True,
        both_opps_acted=True,
    )
    assert eng.observe(_make_double_obs(now[0])) is None

    # Still waiting at 106.0
    now[0] = 106.0
    assert eng.observe(_make_double_obs(now[0])) is None

    # At 106.4 -> delay expired AND opp_4x brake cancels the marginal 2x into no_double!
    now[0] = 106.4
    plan = eng.observe(_make_double_obs(now[0]))
    assert plan is not None
    assert plan.kind == "no_double"
    assert plan.double_reason.startswith("dual_team_opp4x_brake<")


def test_late_random_double_delay_hard_deadline_and_distribution():
    strong, medium, _ = _build_two_disjoint_hands()
    now = [200.0]
    # rng returns 0.99, 1.0 -> early branch (30%): 5.0 + 1.0*(7.0-5.0) = 7.0s
    rng_early = iter([0.99, 1.0])
    eng = AutoPlayEngine(
        clock=lambda: now[0],
        dual_team_double=True,
        late_random_double_delay=True,
        double_delay_rng=lambda: next(rng_early, 1.0),
    )
    eng.set_running(True)
    eng.set_enabled(True)
    eng.set_game_state(
        "s1", "g2", "waiting_start",
        opening_hand=strong,
        opening_level=2,
        partner_opening_hand=medium,
    )
    now[0] = 200.0
    assert eng.observe(_make_double_obs(now[0])) is None
    now[0] = 206.8
    assert eng.observe(_make_double_obs(now[0])) is None
    now[0] = 207.1
    plan = eng.observe(_make_double_obs(now[0]))
    assert plan is not None
    assert plan.kind == "double_2x"

    # Also verify hard deadline <= 9.5s even with max RNG (0.0, 1.0 -> 9.2s <= 9.5s)
    now2 = [300.0]
    eng2 = AutoPlayEngine(
        clock=lambda: now2[0],
        dual_team_double=True,
        late_random_double_delay=True,
        double_delay_rng=lambda: 0.0,  # u1=0.0 (<0.7), u2=0.0 -> 7.0s
    )
    eng2.set_running(True)
    eng2.set_enabled(True)
    eng2.set_game_state("s1", "g3", "waiting_start", opening_hand=strong, opening_level=2, partner_opening_hand=medium)
    assert eng2.observe(_make_double_obs(300.0)) is None
    now2[0] = 300.0 + LATE_DOUBLE_HARD_DEADLINE_SECONDS + 0.1
    plan2 = eng2.observe(_make_double_obs(now2[0]))
    assert plan2 is not None
    assert plan2.kind == "double_2x"


def test_viewmodel_dual_double_context_confirmed_and_unconfirmed_seat():
    from guance.presentation.viewmodel import GuanceViewModel

    strong, medium, _ = _build_two_disjoint_hands()
    vm = GuanceViewModel()
    vm._apply_partner_hand({
        "visible": True,
        "synced": True,
        "cards": list(medium),
        "level": 2,
    })

    # Case 1: my_seat confirmed = 3; left=0 (4x), right=2 (1x) -> opp_has_4x=True, both_opps_acted=True
    vm._table = {
        "my_seat": 3,
        "table_economics": {
            "opp_4x_seats": ["left"],
            "seat_double_multipliers": [4, 1, 1, 1],
            "double_timeline": [
                {"step": 1, "seat": 0, "rel_seat": "left", "mult": 4},
                {"step": 2, "seat": 2, "rel_seat": "right", "mult": 1},
            ],
        },
    }
    p_hand, opp4x, both_acted = vm.autoplay_dual_double_context()
    assert len(p_hand) == 27 and set(p_hand) == set(medium)
    assert opp4x is True
    assert both_acted is True

    # Case 2: my_seat = -1 (pre-3019); seat 1 has 4x -> opp_has_4x=True even without my_seat!
    # Only 2 seats acted -> both_opps_acted must stay False (fail-closed until >=3 seats acted).
    vm._table = {
        "my_seat": -1,
        "table_economics": {
            "opp_4x_seats": [],
            "seat_double_multipliers": [1, 4, 1, 1],
            "double_timeline": [
                {"step": 1, "seat": 1, "rel_seat": "", "mult": 4},
                {"step": 2, "seat": 2, "rel_seat": "", "mult": 1},
            ],
        },
    }
    p_hand2, opp4x2, both_acted2 = vm.autoplay_dual_double_context()
    assert len(p_hand2) == 27
    assert opp4x2 is True
    assert both_acted2 is False

    # Case 3: my_seat = -1 and 3 other seats acted -> both_opps_acted becomes True.
    vm._table["table_economics"]["double_timeline"].append(
        {"step": 3, "seat": 0, "rel_seat": "", "mult": 1}
    )
    _, opp4x3, both_acted3 = vm.autoplay_dual_double_context()
    assert opp4x3 is True
    assert both_acted3 is True


def test_controller_exposes_partner_hand_during_waiting_start_when_both_seats_unconfirmed(tmp_path):
    """Regression for the -1 != -1 bug that blocked 54-card dual_team doubling during waiting_start."""
    from guance.application.controller import GuanceController
    from guance.domain.events import DealEvent, SourceMeta
    from tests.infrastructure.test_offline_eval_sync import _HeadlessViewModel, _make_paths

    assert DEFAULT_DUAL_TEAM_DOUBLE_THRESHOLD == 12.20

    strong, medium, _ = _build_two_disjoint_hands()
    paths = _make_paths(tmp_path / "inst_double")
    vm = _HeadlessViewModel()
    vm.demoMode = False
    ctrl = GuanceController(vm, paths=paths)
    try:
        # Simulate live waiting_start deal (my_seat == -1) + synced peer deal snapshot (sole.seat == -1)
        ctrl._offline_eval_sync = object()
        meta = SourceMeta(connection_id="c1", sequence=1, received_at=100.0)
        ctrl.session._apply_event(DealEvent(my_seat=-1, level=2, hand=tuple(strong), meta=meta), 100.0, 1)
        state = ctrl.session.state
        assert state is not None and state.phase == "waiting_start" and state.my_seat == -1
        applied = state.apply_offline_eval_peer_observation(
            match_id=state.game_id,
            sender_id="peer-device-2",
            seat=-1,
            phase="deal",
            rev=1,
            cards=tuple(medium),
            received_at=100.1,
            sender_boot_id="boot-2",
        )
        assert applied is True

        payload = ctrl._build_partner_hand_payload_locked()
        assert payload["synced"] is True
        assert payload["count"] == 27
        assert set(payload["cards"]) == set(medium)

        # Feed directly into evaluate_opening_double -> MUST use dual_team (>= 12.20), NOT single-hand!
        dec = evaluate_opening_double(strong, 2, partner_hand=payload["cards"])
        assert dec.action == "double_2x"
        assert dec.reason == "dual_team>=12.20"
        assert dec.threshold == 12.20
    finally:
        ctrl.close()


