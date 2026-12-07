from __future__ import annotations

import math
import struct

import pytest


def varint(value: int) -> bytes:
    out = bytearray()
    while value >= 128:
        out.append((value & 127) | 128)
        value >>= 7
    out.append(value)
    return bytes(out)


def field(number: int, wire: int, value: bytes | int) -> bytes:
    out = bytearray(varint(number * 8 + wire))
    if wire == 0:
        out.extend(varint(int(value)))
    else:
        assert isinstance(value, bytes)
        out.extend(varint(len(value)))
        out.extend(value)
    return bytes(out)


def record(command: int, variant: int, body: bytes) -> bytes:
    envelope = field(1, 0, command) + field(3, 2, field(variant, 2, body))
    payload = envelope
    sub_size = 16 + len(payload)
    # Live record header fields are structural; only the declared payload length
    # and type/version are relevant to the pure parser.
    sub = bytearray()
    sub.extend(sub_size.to_bytes(2, "big"))
    sub.extend((15815).to_bytes(2, "big"))
    sub.extend((2).to_bytes(2, "big"))
    sub.extend(b"\x00" * 8)
    sub.extend((len(payload) + 2).to_bytes(4, "big"))
    sub.extend(payload)
    return bytes(sub)


def aggregate(records: list[bytes]) -> bytes:
    body = len(records).to_bytes(2, "big") + b"".join(records)
    aggregate_body = (len(body) + 2).to_bytes(2, "big") + body
    raw = bytearray(24 + len(aggregate_body))
    raw[8:10] = b"\xff\xfd"
    raw[24:] = aggregate_body
    raw[0:2] = len(raw).to_bytes(2, "big")
    return bytes(raw)

def test_live_parser_reads_deal_and_start() -> None:
    from guance.infrastructure.protocol.live import parse_aggregate
    from guance.public_state_contract import guandan_card_id_to_wire
    hand = [guandan_card_id_to_wire(card_id) for card_id in range(27)]
    packed = b"".join(varint(x) for x in hand)
    # The 3001 hint intentionally differs from 3004 to prove it is not
    # treated as the observer seat.
    deal = field(1, 0, 27) + field(2, 2, packed) + field(3, 0, 1) + field(4, 0, 5)
    start = field(1, 0, 2) + field(2, 0, 20) + field(3, 0, 2) + field(4, 0, 35)
    raw = aggregate([record(3001, 2, deal), record(3004, 5, start)])
    events = parse_aggregate(raw)
    assert events[0].level == 5
    assert events[0].my_seat == -1
    assert events[0].hand[0] == guandan_card_id_to_wire(0)
    assert events[0].first_seat_hint is None
    assert events[0].first_seat_hint_present is False
    assert events[1].first_seat == 2


def test_live_parser_ignores_conflicting_unresolved_3001_hints_under_observed_shape() -> None:
    from guance.infrastructure.protocol.live import parse_aggregate
    from guance.public_state_contract import guandan_card_id_to_wire

    hand = b"".join(varint(guandan_card_id_to_wire(card_id)) for card_id in range(27))
    nested = field(3, 0, 3)
    body = (field(1, 0, 27) + field(2, 2, hand) + field(3, 0, 2)
            + field(4, 0, 6) + field(5, 2, b"opaque") + field(6, 2, nested))
    event = parse_aggregate(aggregate([record(3001, 2, body)]))[0]
    assert event.first_seat_hint is None and event.first_seat_hint_secondary is None


def test_live_parser_extracts_3019_own_hand_candidate_without_confirming_it() -> None:
    from guance.domain.events import OwnSeatCandidateEvent
    from guance.infrastructure.protocol.live import parse_aggregate

    hand = [((1 << 4) | (2 + i)) for i in range(27)]
    packed = b"".join(varint(x) for x in hand)
    entry = field(1, 0, len(hand)) + field(2, 2, packed)
    nested = field(2, 2, entry)
    body = field(2, 0, 3) + field(3, 2, nested)
    events = parse_aggregate(aggregate([record(3019, 26, body)]))

    assert len(events) == 1
    assert isinstance(events[0], OwnSeatCandidateEvent)
    assert events[0].candidate_seat == 3
    assert events[0].candidate_seat_present is True
    assert events[0].referenced_cards == tuple(hand)


def test_live_parser_maps_exact_3019_missing_seat_shape_to_seat_zero_candidate() -> None:
    from guance.domain.events import InformationalEvent, OwnSeatCandidateEvent
    from guance.infrastructure.protocol.live import parse_aggregate

    hand = [((1 << 4) | (2 + i)) for i in range(27)]
    packed = b"".join(varint(x) for x in hand)
    entry = field(1, 0, len(hand)) + field(2, 2, packed)
    body = field(3, 2, field(2, 2, entry))
    events = parse_aggregate(aggregate([record(3019, 26, body)]))
    assert len(events) == 1 and isinstance(events[0], OwnSeatCandidateEvent)
    assert events[0].candidate_seat == 0
    assert events[0].candidate_seat_present is True
    assert events[0].referenced_cards == tuple(hand)

    empty_cards = field(3, 2, field(2, 2, field(1, 0, 0)))
    empty_events = parse_aggregate(aggregate([record(3019, 26, empty_cards)]))
    assert len(empty_events) == 1 and isinstance(empty_events[0], InformationalEvent)
    assert empty_events[0].command == 3019


def test_live_parser_accepts_3007_as_non_authoritative_information() -> None:
    from guance.domain.events import InformationalEvent
    from guance.infrastructure.protocol.live import parse_aggregate

    # The live command carries auxiliary fields whose business meaning is not
    # established here.  Parsing must accept the command but expose no cards or
    # other payload to the domain/UI layers.
    auxiliary = field(1, 0, 8) + field(2, 2, varint(7) + varint(6))
    events = parse_aggregate(aggregate([record(3007, 8, auxiliary)]))

    assert len(events) == 1
    assert isinstance(events[0], InformationalEvent)
    assert events[0].command == 3007
    assert 'cards=' not in repr(events[0])
    assert 'payload=' not in repr(events[0])


def test_live_parser_preserves_end_auxiliary_settlement_order_in_one_aggregate() -> None:
    from guance.domain.events import ActionEvent, InformationalEvent, SettlementEvent
    from guance.infrastructure.protocol.live import parse_aggregate

    last_play = (
        field(2, 0, 0)
        + field(3, 0, (1 << 64) - 1)
        + field(4, 0, 1)
        + field(1, 0, 2)
        + field(6, 0, 1)
        + field(7, 2, varint(17))
        + field(8, 0, 1)
        + field(9, 0, 1)
        + field(11, 2, b"x" * 20)
    )
    empty_hand = field(1, 0, 0)
    settlement = field(3, 2, b"\x02\x04\x01\x03") + b"".join(
        field(13, 2, empty_hand) for _ in range(4)
    )
    raw = aggregate([
        record(3005, 6, last_play),
        record(3007, 8, b""),
        record(3008, 9, settlement),
    ])

    events = parse_aggregate(raw)

    assert [type(event) for event in events] == [ActionEvent, InformationalEvent, SettlementEvent]
    assert events[0].next_player is None
    assert events[0].finish_rank == 2
    assert events[1].command == 3007
    assert events[2].ranks_by_seat == (2, 4, 1, 3)


def fixed64_field(number: int, value: float) -> bytes:
    return varint(number * 8 + 1) + struct.pack("<d", value)


def test_live_parser_preserves_neutral_3003_evidence_without_semantic_claims() -> None:
    from guance.domain.events import InformationalEvent, SourceMeta
    from guance.infrastructure.protocol.live import parse_command

    field5 = (
        fixed64_field(1, 1.5)
        + fixed64_field(2, 2.0)
        + field(4, 0, 1)
    )
    event = parse_command(3003, {
        1: [(0, 1)],
        3: [(0, 1)],
        4: [(2, b"\x01\x02\x01\x02")],
        5: [(2, field5)],
    }, SourceMeta())

    assert isinstance(event, InformationalEvent)
    assert event.command == 3003
    assert event.reported_seat_snapshot == (1, 2, 1, 2)
    assert event.reported_values == (1.5, 2.0)
    assert event.reported_flag == 1
    assert not hasattr(event, "doubling_success")


def test_live_parser_drops_malformed_3003_evidence_without_fabricating_values() -> None:
    from guance.domain.events import InformationalEvent, SourceMeta
    from guance.infrastructure.protocol.live import parse_command

    nan_field5 = fixed64_field(1, math.nan) + fixed64_field(2, 1.0)
    event = parse_command(3003, {
        4: [(2, b"\x01\x02")],
        5: [(2, nan_field5), (2, nan_field5)],
    }, SourceMeta())

    assert isinstance(event, InformationalEvent)
    assert event.reported_seat_snapshot is None
    assert event.reported_values is None
    assert event.reported_flag is None


def test_live_parser_accepts_existing_3002_structure_as_information_only() -> None:
    from guance.domain.events import InformationalEvent, SourceMeta
    from guance.infrastructure.protocol.live import parse_command

    event = parse_command(3002, {
        2: [(0, 12)],
        4: [(2, b"\x00\x0e\x0e\x00")],
        5: [(0, 1)],
    }, SourceMeta())

    assert isinstance(event, InformationalEvent)
    assert event.command == 3002
    assert event.reported_seat_snapshot is None
    assert event.reported_values is None


def test_live_parser_treats_3019_status_without_cards_as_informational() -> None:
    import pytest
    from guance.domain.events import InformationalEvent
    from guance.infrastructure.protocol.live import parse_aggregate

    for body in (field(1, 0, 100200009) + field(2, 0, 3), field(1, 0, 100200009)):
        events = parse_aggregate(aggregate([record(3019, 26, body)]))
        assert len(events) == 1
        assert isinstance(events[0], InformationalEvent)
        assert events[0].command == 3019

    bad_seat = field(1, 0, 100200009) + field(2, 0, 9)
    with pytest.raises(ValueError, match="candidate seat"):
        parse_aggregate(aggregate([record(3019, 26, bad_seat)]))


def test_protocol_rejection_carries_safe_metadata_without_leaking_payload() -> None:
    from guance.contracts import SourceFrame
    from guance.domain.session import SessionEngine
    from guance.infrastructure.protocol.live import GAME_HOST, parse_aggregate

    engine = SessionEngine("diag", aggregate_parser=parse_aggregate, accepted_host=GAME_HOST)
    # Invalid wire type on core seat field (2:2) must fail closed without leaking bytes.
    bad_body = field(1, 0, 1) + field(2, 2, b"PRIVATE_SECRET")
    updates = engine.feed(SourceFrame(
        host=GAME_HOST, received_at=1.0, connection_id="c1", sequence=0,
        direction="server", payload=aggregate([record(3019, 26, bad_body)]),
    ))
    assert len(updates) == 1
    assert updates[0].kind == "error"
    assert updates[0].error_code == "protocol_rejected"
    assert updates[0].message == "protocol frame rejected"
    assert updates[0].data.get("protocol_detail") == "cmd=3019 shape=1:0,2:2"
    assert "PRIVATE_SECRET" not in repr(updates)

    # Core semantic failure (out-of-range seat 9) also carries bounded safe metadata.
    engine2 = SessionEngine("diag2", aggregate_parser=parse_aggregate, accepted_host=GAME_HOST)
    bad_seat_body = field(1, 0, 1) + field(2, 0, 9)
    updates2 = engine2.feed(SourceFrame(
        host=GAME_HOST, received_at=1.0, connection_id="c1", sequence=0,
        direction="server", payload=aggregate([record(3019, 26, bad_seat_body)]),
    ))
    assert len(updates2) == 1
    assert updates2[0].kind == "error"
    assert updates2[0].error_code == "protocol_rejected"
    assert updates2[0].data.get("protocol_detail") == "cmd=3019 shape=1:0,2:0"


def test_live_parser_tolerates_unknown_peripheral_fields_across_all_seats_and_emits_dedup_diagnostics() -> None:
    from guance.contracts import SourceFrame
    from guance.domain.cards import full_deck
    from guance.domain.events import ActionEvent, InformationalEvent, StartEvent
    from guance.domain.session import SessionEngine
    from guance.infrastructure.protocol.live import GAME_HOST, parse_aggregate

    deck = list(full_deck())
    hand = deck[:27]
    packed_hand = b"".join(varint(c) for c in hand)
    deal = field(1, 0, 27) + field(2, 2, packed_hand) + field(3, 0, 1) + field(4, 0, 5)
    # 3004 with unknown peripheral field 9:0
    start = (
        field(1, 0, 1)
        + field(2, 0, 20)
        + field(3, 0, 2)
        + field(4, 0, 35)
        + field(9, 0, 1)
    )
    ev_start = parse_aggregate(aggregate([record(3004, 5, start)]))[0]
    assert isinstance(ev_start, StartEvent) and ev_start.first_seat == 1
    assert ev_start.meta.peripheral_fields == "9:0"

    # 3019 with unknown peripheral blob carrying secret bytes must NOT fail or leak payload
    obs_3019 = field(1, 0, 1) + field(2, 0, 3) + field(99, 2, b"PRIVATE_SECRET")
    ev_3019 = parse_aggregate(aggregate([record(3019, 26, obs_3019)]))[0]
    assert isinstance(ev_3019, InformationalEvent)
    assert ev_3019.meta.peripheral_fields == "99:2"
    assert "PRIVATE_SECRET" not in repr(ev_3019)

    # 3006 with field 8=1 (game-0037 AI-hosting shape) + arbitrary future fields across all seats & timers
    for actor, nxt, timer in ((0, 3, 10), (1, 0, 25), (2, 1, 30), (3, 2, 12)):
        parts = []
        if actor != 0:
            parts.append(field(2, 0, actor))
        if nxt != 0:
            parts.append(field(3, 0, nxt))
        parts.extend([
            field(5, 0, timer),
            field(8, 0, 1),
            field(17, 2, b"FUTURE_PERIPHERAL_SECRET"),
        ])
        ev = parse_aggregate(aggregate([record(3006, 7, b"".join(parts))]))[0]
        assert isinstance(ev, ActionEvent) and ev.kind == "pass"
        assert ev.player == actor and ev.next_player == nxt
        assert ev.meta.peripheral_fields == "8:0,17:2"
        assert "FUTURE_PERIPHERAL_SECRET" not in repr(ev)

    # 3005 with field 13=1 (game-0037 AI-hosting play shape) across seats + valid extended timer
    for actor, nxt, card, timer in ((0, 3, deck[30], 10), (1, 0, hand[0], 25), (2, 1, deck[31], 60)):
        parts = []
        if actor != 0:
            parts.append(field(2, 0, actor))
        if nxt != 0:
            parts.append(field(3, 0, nxt))
        parts.extend([
            field(4, 0, 1),
            field(5, 0, 26),
            field(6, 0, 1),
            field(7, 2, varint(card)),
            field(8, 0, 1),
            field(9, 0, timer),
            field(11, 2, b"x" * 20),
            field(13, 0, 1),
            field(14, 0, 2),
        ])
        ev = parse_aggregate(aggregate([record(3005, 6, b"".join(parts))]))[0]
        assert isinstance(ev, ActionEvent) and ev.kind == "play"
        assert ev.player == actor and ev.next_player == nxt and ev.cards == (card,)
        assert ev.meta.peripheral_fields == "13:0,14:0"

    # End-to-end SessionEngine: peripheral fields advance state and emit deduped diagnostics once per key.
    engine = SessionEngine("periph", aggregate_parser=parse_aggregate, accepted_host=GAME_HOST)
    play_seat1 = (
        field(2, 0, 1)
        + field(4, 0, 1)
        + field(5, 0, 26)
        + field(6, 0, 1)
        + field(7, 2, varint(hand[0]))
        + field(8, 0, 1)
        + field(9, 0, 15)
        + field(11, 2, b"x" * 20)
        + field(13, 0, 1)
    )
    pass_seat0_a = field(3, 0, 3) + field(5, 0, 10) + field(8, 0, 1)
    pass_seat3 = field(2, 0, 3) + field(3, 0, 2) + field(5, 0, 15)
    pass_seat2_reset = field(2, 0, 2) + field(3, 0, 1) + field(4, 0, 1) + field(5, 0, 15)
    play_seat1_b = (
        field(2, 0, 1)
        + field(4, 0, 1)
        + field(5, 0, 25)
        + field(6, 0, 1)
        + field(7, 2, varint(hand[1]))
        + field(8, 0, 1)
        + field(9, 0, 15)
        + field(11, 2, b"x" * 20)
        + field(13, 0, 1)
    )
    pass_seat0_b = field(3, 0, 3) + field(5, 0, 10) + field(8, 0, 1)

    seq_payloads = [
        aggregate([record(3001, 2, deal)]),
        aggregate([record(3004, 5, start)]),
        aggregate([record(3005, 6, play_seat1)]),
        aggregate([record(3006, 7, pass_seat0_a)]),
        aggregate([record(3006, 7, pass_seat3)]),
        aggregate([record(3006, 7, pass_seat2_reset)]),
        aggregate([record(3005, 6, play_seat1_b)]),
        aggregate([record(3006, 7, pass_seat0_b)]),
    ]
    diags = []
    for seq, raw in enumerate(seq_payloads):
        ups = engine.feed(SourceFrame(
            host=GAME_HOST, received_at=float(seq + 1), connection_id="c1",
            sequence=seq, direction="server", payload=raw,
        ))
        assert not any(u.kind == "error" for u in ups)
        diags.extend(u for u in ups if u.kind == "diagnostic" and u.error_code == "unknown_protocol_field")

    assert not engine.paused
    assert engine.state is not None and engine.state.phase == "active"
    assert engine.state.current_seat == 3
    # One deduplicated diagnostic per (variant, peripheral_fields): 3004(9:0), 3005(13:0), 3006(8:0).
    assert [(d.data["variant"], d.data["peripheral_fields"]) for d in diags] == [
        (5, "9:0"),
        (6, "13:0"),
        (7, "8:0"),
    ]


def test_live_parser_core_corruption_fuzz_still_fails_closed() -> None:
    from guance.infrastructure.protocol.live import ProtocolFrameError, parse_aggregate

    valid_card = varint(17)
    base_play = (
        field(2, 0, 1) + field(3, 0, 0) + field(4, 0, 1) + field(5, 0, 26)
        + field(6, 0, 1) + field(7, 2, valid_card)
        + field(8, 0, 1) + field(9, 0, 15) + field(11, 2, b"x" * 20)
    )
    bad_records = [
        # Out-of-range countdown timers on 3005/3006 must still fail closed.
        record(3005, 6, field(2, 0, 1) + field(3, 0, 0) + field(4, 0, 1) + field(5, 0, 26)
               + field(6, 0, 1) + field(7, 2, valid_card) + field(8, 0, 1)
               + field(9, 0, 0) + field(11, 2, b"x" * 20) + field(13, 0, 1)),
        record(3005, 6, field(2, 0, 1) + field(3, 0, 0) + field(4, 0, 1) + field(5, 0, 26)
               + field(6, 0, 1) + field(7, 2, valid_card) + field(8, 0, 1)
               + field(9, 0, 121) + field(11, 2, b"x" * 20) + field(13, 0, 1)),
        record(3006, 7, field(3, 0, 3) + field(5, 0, 0) + field(8, 0, 1)),
        record(3006, 7, field(3, 0, 3) + field(5, 0, 200) + field(8, 0, 1)),
        # Even when a valid peripheral field is present, corrupted core fields MUST fail closed.
        record(3005, 6, field(4, 0, 1) + field(5, 0, 26) + field(6, 0, 1) + field(7, 2, valid_card)
               + field(8, 0, 1) + field(9, 0, 15) + field(11, 2, b"x" * 20) + field(13, 0, 1)),  # missing 2 & 3
        record(3005, 6, field(2, 0, 1) + field(3, 0, 0) + field(4, 0, 99) + field(5, 0, 26)
               + field(6, 0, 1) + field(7, 2, valid_card) + field(8, 0, 1)
               + field(9, 0, 15) + field(11, 2, b"x" * 20) + field(13, 0, 1)),  # invalid combo_type
        record(3005, 6, field(2, 0, 1) + field(3, 0, 0) + field(4, 0, 1) + field(5, 0, 26)
               + field(6, 0, 2) + field(7, 2, valid_card) + field(8, 0, 1)
               + field(9, 0, 15) + field(11, 2, b"x" * 20) + field(13, 0, 1)),  # count mismatch
        record(3005, 6, field(2, 0, 1) + field(3, 0, 0) + field(4, 0, 1) + field(5, 0, 26)
               + field(6, 0, 1) + field(7, 2, varint(9999)) + field(8, 0, 1)
               + field(9, 0, 15) + field(11, 2, b"x" * 20) + field(13, 0, 1)),  # invalid card
        record(3005, 6, base_play + field(4, 0, 1)),  # duplicate core field 4
        record(3006, 7, field(5, 0, 10) + field(8, 0, 1)),  # missing 2 & 3 without reset_flag
        record(3006, 7, field(2, 0, 5) + field(3, 0, 1) + field(5, 0, 10) + field(8, 0, 1)),  # invalid actor
        record(3006, 7, field(3, 0, 3) + field(4, 0, 3) + field(5, 0, 10) + field(8, 0, 1)),  # invalid reset_flag
        record(3006, 7, field(3, 0, 3) + field(5, 2, b"SECRET") + field(8, 0, 1)),  # wrong wire on field 5
        record(3004, 5, field(1, 0, 4) + field(2, 0, 20) + field(3, 0, 2) + field(4, 0, 35) + field(9, 0, 1)),
        record(3019, 26, field(2, 2, b"SECRET") + field(99, 0, 1)),  # wrong wire on core field 2
        # Truncated protobuf payload inside valid outer framing
        record(3006, 7, b"\x18\x03\x28\x0a\x42\x05abc"),
    ]
    for idx, rec in enumerate(bad_records):
        with pytest.raises((ProtocolFrameError, ValueError)) as caught:
            parse_aggregate(aggregate([rec]))
        assert "SECRET" not in str(caught.value), f"secret leaked on case {idx}"


def test_seat0_inherited_lead_pass_shape_advances_state_without_rejection() -> None:
    from guance.domain.cards import full_deck
    from guance.domain.events import ActionEvent, DealEvent, StartEvent
    from guance.domain.state import GameState
    from guance.infrastructure.protocol.live import parse_aggregate

    body = field(4, 0, 2) + field(5, 0, 20)
    events = parse_aggregate(aggregate([record(3006, 7, body)]))
    assert len(events) == 1
    ev = events[0]
    assert isinstance(ev, ActionEvent)
    assert ev.kind == "pass" and ev.player == 0 and ev.next_player == 0 and ev.reset_flag == 2

    # Reproduce the exact endgame 接风 (inherited lead): Seat 2 finishes, Seat 1 passes,
    # Seat 3 already finished, Seat 0 passes and immediately inherits the free lead.
    deck = list(full_deck())
    state = GameState("g-jiefeng")
    state.apply_deal(DealEvent(my_seat=-1, level=2, hand=tuple(deck[:27])))
    state.apply_start(StartEvent(first_seat=2, first_seat_present=True))
    # Simulate Seat 3 already finished and Seat 2 playing its final card.
    state.remaining = [4, 5, 1, 0]
    state._finished = [3]
    state._finish_rank_by_seat[3] = 1
    state.apply_action(ActionEvent(
        player=2, kind="play", cards=(deck[30],), combo_type=1,
        next_player=1, remaining_after=0, finish_rank=2,
    ))
    state.apply_action(ActionEvent(
        player=1, kind="pass", cards=(), next_player=0, reset_flag=None,
    ))
    state.apply_action(ev)
    assert state.phase == "active"
    assert state.current_seat == 0
    assert state.free_lead is True
    assert state.leader_seat == 0


def test_live_parser_downgrades_unknown_peripheral_command_without_dropping_sibling_settlement() -> None:
    from guance.domain.events import ActionEvent, InformationalEvent, SettlementEvent
    from guance.infrastructure.protocol.live import parse_aggregate

    last_play = (
        field(2, 0, 0)
        + field(3, 0, (1 << 64) - 1)
        + field(4, 0, 1)
        + field(1, 0, 2)
        + field(6, 0, 1)
        + field(7, 2, varint(17))
        + field(8, 0, 1)
        + field(9, 0, 1)
        + field(11, 2, b"x" * 20)
    )
    empty_hand = field(1, 0, 0)
    settlement = (
        field(3, 2, b"\x02\x04\x01\x03")
        + b"".join(field(13, 2, empty_hand) for _ in range(4))
        + field(25, 2, b"extra")
        + field(26, 2, b"meta")
        + field(27, 0, 1)
    )
    # Observed live peripheral command 3039 (variant 46, fields 1:0, 2:0) arriving in the
    # same aggregate as 3005 + 3008 must not discard sibling core game events.
    unknown_3039 = field(1, 0, 3143893108) + field(2, 0, 2)
    raw = aggregate([
        record(3005, 6, last_play),
        record(3008, 9, settlement),
        record(3039, 46, unknown_3039),
    ])

    events = parse_aggregate(raw)
    assert [type(ev) for ev in events] == [ActionEvent, SettlementEvent, InformationalEvent]
    assert events[1].ranks_by_seat == (2, 4, 1, 3)
    assert events[2].command == 3039
    assert events[2].unknown_command is True
    assert "3143893108" not in repr(events[2])

    # Corrupted outer protobuf framing in an unknown command must still fail closed.
    bad_envelope = field(1, 0, 3039) + field(3, 2, b"\xff\xff\xff")
    sub = bytearray()
    sub.extend((16 + len(bad_envelope)).to_bytes(2, "big"))
    sub.extend((15815).to_bytes(2, "big"))
    sub.extend((2).to_bytes(2, "big"))
    sub.extend(b"\x00" * 8)
    sub.extend((len(bad_envelope) + 2).to_bytes(4, "big"))
    sub.extend(bad_envelope)
    with pytest.raises(ValueError):
        parse_aggregate(aggregate([bytes(sub)]))


def test_live_parser_extracts_room_terms_from_3000_and_3010_safely() -> None:
    from guance.domain.events import InformationalEvent
    from guance.infrastructure.protocol.live import parse_aggregate

    body_3000 = field(1, 0, 100) + field(2, 0, 1000) + field(3, 0, 20000)
    body_3010 = field(5, 0, 600) + field(6, 0, 4000) + field(7, 0, 70000)
    events = parse_aggregate(aggregate([
        record(3000, 1, body_3000),
        record(3010, 11, body_3010),
    ]))
    assert len(events) == 2
    assert isinstance(events[0], InformationalEvent) and events[0].command == 3000
    assert (events[0].room_ticket, events[0].room_base_score, events[0].room_cap) == (100, 1000, 20000)
    assert isinstance(events[1], InformationalEvent) and events[1].command == 3010
    assert (events[1].room_ticket, events[1].room_base_score, events[1].room_cap) == (600, 4000, 70000)

    # Malformed / empty 3000 must degrade softly to None without failing closed.
    soft = parse_aggregate(aggregate([record(3000, 1, field(1, 0, 0))]))[0]
    assert isinstance(soft, InformationalEvent)
    assert soft.room_ticket is None and soft.room_base_score is None and soft.room_cap is None


def test_live_parser_extracts_3008_numeric_economics_without_leaking_hands_or_identities() -> None:
    from guance.domain.events import SettlementEvent
    from guance.infrastructure.protocol.live import parse_aggregate

    neg_delta = (1 << 64) - 16000  # signed int64 -> -16000
    pos_delta = 16000
    packed_f10 = b"".join(varint(x) for x in (2, 1, 1, 4))
    packed_f11 = b"".join(varint(x) for x in (pos_delta, neg_delta, pos_delta, neg_delta))
    packed_f12 = b"".join(varint(x) for x in (1, 2, 1, 1))
    f15_blob = field(8, 0, 187)
    f17_blob = fixed64_field(1, 16.0) + fixed64_field(2, 4.0)
    # Include opponent remaining hand (f13) and sensitive player identity blob (f22).
    opp_hand = field(1, 0, 2) + field(2, 2, b"\x11\x12")
    secret_identity = field(1, 2, b"SECRET_PLAYER_NICKNAME_UID_999999")
    settlement = (
        field(2, 0, 4000)
        + field(3, 2, b"\x01\x03\x02\x04")
        + field(8, 0, 4)
        + field(10, 2, packed_f10)
        + field(11, 2, packed_f11)
        + field(12, 2, packed_f12)
        + b"".join(field(13, 2, opp_hand) for _ in range(4))
        + field(15, 2, f15_blob)
        + field(17, 2, f17_blob)
        + field(22, 2, secret_identity)
    )
    events = parse_aggregate(aggregate([record(3008, 9, settlement)]))
    assert len(events) == 1
    ev = events[0]
    assert isinstance(ev, SettlementEvent)
    assert ev.ranks_by_seat == (1, 3, 2, 4)
    assert ev.base_score == 4000
    assert ev.grade_multiplier == 4
    assert ev.seat_double_multipliers == (2, 1, 1, 4)
    assert ev.seat_bean_deltas == (16000, -16000, 16000, -16000)
    assert ev.seat_settlement_flags == (1, 2, 1, 1)
    assert ev.table_multiplier == 16.0
    assert ev.double_factor == 4.0
    assert ev.server_duration_s == 187
    # Strict privacy boundary: neither opponent hands (f13) nor player identities (f22) appear.
    assert "SECRET_PLAYER_NICKNAME" not in repr(ev)
    assert not hasattr(ev, "opponent_hands")
    assert not hasattr(ev, "player_info")


def test_live_parser_extracts_hosting_flag_and_session_exposes_snapshot_only() -> None:
    from guance.domain.events import ActionEvent
    from guance.domain.session import SessionEngine
    from guance.infrastructure.protocol.live import parse_aggregate
    from guance.domain.cards import full_deck

    deck = list(full_deck())
    my_hand = deck[:27]
    # Include 4 cards for a bomb play (combo_type=8) and a hosted pass (3006.f8=1).
    body_3000 = field(1, 0, 600) + field(2, 0, 4000) + field(3, 0, 70000)
    packed_hand = b"".join(varint(c) for c in my_hand)
    body_3001 = field(1, 0, 27) + field(2, 2, packed_hand) + field(3, 0, 0) + field(4, 0, 2)
    body_3004 = field(1, 0, 0) + field(2, 0, 20) + field(3, 0, 2) + field(4, 0, 35)
    bomb_cards = my_hand[:4]
    body_3005_hosted = (
        field(2, 0, 0)
        + field(3, 0, 3)
        + field(4, 0, 8)
        + field(5, 0, 23)
        + field(6, 0, 4)
        + field(7, 2, b"".join(varint(c) for c in bomb_cards))
        + field(8, 0, 1)
        + field(9, 0, 20)
        + field(11, 2, b"x" * 20)
        + field(13, 0, 1)
    )
    body_3006_hosted = (
        field(2, 0, 3)
        + field(3, 0, 2)
        + field(5, 0, 20)
        + field(8, 0, 1)
    )
    body_3006_normal = field(2, 0, 2) + field(3, 0, 1) + field(5, 0, 20)
    events = parse_aggregate(aggregate([
        record(3000, 1, body_3000),
        record(3001, 2, body_3001),
        record(3004, 5, body_3004),
        record(3005, 6, body_3005_hosted),
        record(3006, 7, body_3006_hosted),
        record(3006, 7, body_3006_normal),
    ]))
    assert isinstance(events[3], ActionEvent) and events[3].is_hosted is True
    assert isinstance(events[4], ActionEvent) and events[4].is_hosted is True
    assert isinstance(events[5], ActionEvent) and events[5].is_hosted is False

    from guance.contracts import SourceFrame
    from guance.infrastructure.protocol.live import GAME_HOST

    engine = SessionEngine("sess-meta", aggregate_parser=parse_aggregate, accepted_host=GAME_HOST)
    # 3000 alone must not emit any state_update.
    f0 = SourceFrame(
        host=GAME_HOST, direction="server", payload=aggregate([record(3000, 1, body_3000)]),
        received_at=1.0, sequence=1, connection_id="c1",
    )
    assert engine.feed(f0) == []
    f1 = SourceFrame(
        host=GAME_HOST, direction="server",
        payload=aggregate([
            record(3001, 2, body_3001),
            record(3004, 5, body_3004),
            record(3005, 6, body_3005_hosted),
            record(3006, 7, body_3006_hosted),
            record(3006, 7, body_3006_normal),
        ]),
        received_at=2.0, sequence=2, connection_id="c1",
    )
    engine.feed(f1)
    state = engine.state
    assert state is not None
    snap = state.table_snapshot("sess-meta", 2.0)
    assert snap["room_ticket"] == 600
    assert snap["room_base_score"] == 4000
    assert snap["room_cap"] == 70000
    assert snap["room_tag"] == "classic_middle"
    assert snap["hosted_actions_by_seat"] == [1, 0, 0, 1]
    assert snap["bombs_by_seat"] == [1, 0, 0, 0]
    # Observation / public_state_v2 must remain pure protocol game state (no room_ticket leakage).
    obs = state.observation("sess-meta", 2.0)
    assert obs is not None
    assert "room_ticket" not in obs.to_dict() and "settlement_metrics" not in obs.to_dict()
