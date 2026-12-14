"""Pure domain tests for table_economics SSOT (doubling, room fees, 1x/2x/4x settlement risk)."""
from __future__ import annotations

import pytest

from guance.domain.cards import encode_card
from guance.domain.events import (
    UNCONFIRMED_SEAT,
    DealEvent,
    InformationalEvent,
    OwnSeatCandidateEvent,
    SettlementEvent,
    StartEvent,
)
from guance.domain.state import GameState
from guance.domain.table_economics import (
    compute_table_economics,
    extract_table_economics_from_table,
    format_four_ints_csv,
    parse_four_ints,
)


def test_parse_and_format_four_ints() -> None:
    assert parse_four_ints("1,2,4,1") == (1, 2, 4, 1)
    assert parse_four_ints([1, 2, 4, 1]) == (1, 2, 4, 1)
    assert parse_four_ints("1,2,4") is None
    assert parse_four_ints([True, 1, 1, 1]) is None
    assert format_four_ints_csv((1, 2, 4, 1)) == "1,2,4,1"
    assert format_four_ints_csv(None) == ""


def test_compute_table_economics_exact_risk_formula_and_relative_seats() -> None:
    # my_seat = 2 -> left = 3 (4x), partner = 0 (2x), right = 1 (2x), self = 2 (2x)
    # opp_team_avg = (4 + 2) / 2 = 3.0; my_effective_mult = 2 * 3.0 = 6.0
    # base_score = 4000, cap = 70000, ticket = 600:
    #   gross_1x = 24000, gross_2x = 48000, gross_4x = min(70000, 96000) = 70000
    snap = compute_table_economics(
        my_seat=2,
        seat_double_multipliers=(2, 2, 2, 4),
        room_ticket=600,
        room_base_score=4000,
        room_cap=70_000,
        seat_bean_deltas=(48000, -48000, 48000, -48000),
        seat_settlement_flags=(1, 1, 1, 1),
        grade_multiplier=2,
        table_multiplier=6.0,
        double_factor=1.5,
        server_duration_s=142,
        double_timeline=[
            {"seat": 0, "mult": 2, "seat_snapshot": [2, 1, 1, 1]},
            {"seat": 1, "mult": 2, "seat_snapshot": [2, 2, 1, 1]},
            {"seat": 2, "mult": 2, "seat_snapshot": [2, 2, 2, 1]},
            {"seat": 3, "mult": 4, "seat_snapshot": [2, 2, 2, 4]},
        ],
    )
    assert snap.room_tag == "classic_middle"
    assert snap.double_source == "settled"
    assert snap.my_double_mult == 2
    assert snap.partner_double_mult == 2
    assert snap.opp_left_double_mult == 4
    assert snap.opp_right_double_mult == 2
    assert snap.partner_doubled is True
    assert snap.partner_super_doubled is False
    assert snap.opp_2x_seats == ("right",)
    assert snap.opp_4x_seats == ("left",)
    assert snap.my_team_avg_mult == 2.0
    assert snap.opp_team_avg_mult == 3.0
    assert snap.my_effective_mult == 6.0

    assert snap.risk_gross_1x == 24_000
    assert snap.risk_gross_2x == 48_000
    assert snap.risk_gross_4x == 70_000
    assert snap.max_risk_beans == 70_000
    assert snap.risk_win_net_1x == 23_400
    assert snap.risk_win_net_2x == 47_400
    assert snap.risk_win_net_4x == 69_400
    assert snap.risk_loss_net_1x == -24_600
    assert snap.risk_loss_net_2x == -48_600
    assert snap.risk_loss_net_4x == -70_600

    assert snap.my_bean_delta == 48_000
    assert snap.net_bean_delta == 47_400
    assert snap.bankruptcy_protected is False
    assert [e["rel_seat"] for e in snap.double_timeline] == ["partner", "right", "self", "left"]

    payload = snap.to_dict()
    assert payload["room"] == {"tag": "classic_middle", "ticket": 600, "base_score": 4000, "cap": 70_000}
    assert payload["opp_4x_seats"] == ["left"]
    assert payload["opp_2x_seats"] == ["right"]
    assert payload["risk"]["max_risk_beans"] == 70_000


def test_bankruptcy_flag_and_live_3003_fallback() -> None:
    snap = compute_table_economics(
        my_seat=0,
        live_seat_snapshot=(1, 4, 4, 1),
        room_ticket=100,
        room_base_score=1000,
        room_cap=20_000,
        seat_settlement_flags=(1, 2, 1, 1),
    )
    assert snap.double_source == "live_3003"
    assert snap.partner_super_doubled is True
    assert snap.opp_4x_seats == ("left",)
    assert snap.opp_2x_seats == ()
    assert snap.my_effective_mult == pytest.approx(2.5)
    assert snap.risk_gross_1x == 2500
    assert snap.risk_gross_2x == 5000
    assert snap.risk_gross_4x == 10000
    assert snap.bankruptcy_protected is True


def test_game_state_tracks_live_3003_timeline_and_table_economics() -> None:
    state = GameState("game-econ-1")
    deck = [
        encode_card(suit, rank, deck_idx)
        for deck_idx in (0, 1)
        for suit in (1, 2, 3, 4)
        for rank in range(1, 14)
    ] + [
        encode_card(0, 14, 0),
        encode_card(0, 14, 1),
        encode_card(0, 15, 0),
        encode_card(0, 15, 1),
    ]
    seat_hands = (tuple(deck[0:27]), tuple(deck[27:54]), tuple(deck[54:81]), tuple(deck[81:108]))
    hand = list(seat_hands[1])
    state.set_room_terms(600, 4000, 70_000)
    state.apply_deal(DealEvent(level=2, hand=tuple(hand), my_seat=UNCONFIRMED_SEAT))
    assert state.apply_own_seat_candidate(
        OwnSeatCandidateEvent(
            candidate_seat=1,
            candidate_seat_present=True,
            referenced_cards=tuple(hand),
        )
    ) is True
    state.apply_informational(
        InformationalEvent(
            command=3003,
            reported_actor_seat=0,
            reported_seat_snapshot=(4, 1, 1, 1),
            reported_values=(2.5,),
        )
    )
    state.apply_informational(
        InformationalEvent(
            command=3003,
            reported_actor_seat=3,
            reported_seat_snapshot=(4, 1, 2, 2),
            reported_values=(3.0,),
        )
    )
    state.apply_start(StartEvent(first_seat=1, first_seat_present=True))

    table = state.table_snapshot("s-econ", 100.0)
    econ_live = table["table_economics"]
    assert econ_live["double_source"] == "live_3003"
    # my_seat=1 -> left=2 (2x), partner=3 (2x), right=0 (4x), self=1 (1x)
    assert econ_live["partner_double_mult"] == 2
    assert econ_live["opp_left_double_mult"] == 2
    assert econ_live["opp_right_double_mult"] == 4
    assert econ_live["opp_2x_seats"] == ["left"]
    assert econ_live["opp_4x_seats"] == ["right"]
    assert econ_live["my_effective_mult"] == 3.0
    assert econ_live["risk"]["gross_4x"] == 48_000
    assert len(econ_live["double_timeline"]) == 2
    assert econ_live["double_timeline"][0]["rel_seat"] == "right"
    assert econ_live["double_timeline"][0]["mult"] == 4

    # Settled metrics overlay promotes double_source -> "settled" cleanly
    settled_table = {
        **table,
        "phase": "settled",
        "settlement_metrics": {
            "base_score": 4000,
            "seat_double_multipliers": [4, 1, 2, 2],
            "seat_bean_deltas": [-48000, 48000, -48000, 48000],
            "seat_settlement_flags": [1, 1, 1, 1],
            "grade_multiplier": 4,
            "table_multiplier": 3.0,
            "double_factor": 1.5,
            "server_duration_s": 110,
        },
    }
    settled_econ = extract_table_economics_from_table(settled_table)
    assert settled_econ.double_source == "settled"
    assert settled_econ.my_bean_delta == 48_000
    assert settled_econ.net_bean_delta == 47_400
    assert settled_econ.max_risk_beans == 48_000
    assert len(settled_econ.double_timeline) == 2
