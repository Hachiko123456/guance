"""Unit tests for the offline historical replay protocol parser."""
from __future__ import annotations

import gzip
import zlib

import pytest

from guance.domain.cards import CardCodecError, encode_card
from guance.domain.events import ActionEvent, SettlementEvent, SourceMeta
from guance.infrastructure.protocol import replay, wire


def _tnet(value) -> bytes:
    if isinstance(value, bytes):
        body, tag = value, b","
    elif isinstance(value, str):
        body, tag = value.encode("utf-8"), b";"
    elif isinstance(value, bool):
        body, tag = (b"true" if value else b"false"), b"!"
    elif isinstance(value, int):
        body, tag = str(value).encode("ascii"), b"#"
    elif isinstance(value, list):
        body, tag = b"".join(_tnet(item) for item in value), b"]"
    elif isinstance(value, dict):
        body = b"".join(_tnet(key) + _tnet(item) for key, item in value.items())
        tag = b"}"
    else:
        raise TypeError(type(value).__name__)
    return str(len(body)).encode("ascii") + b":" + body + tag


def _card_msg(suit: int, rank: int, copy: int = 0) -> bytes:
    return wire.build_message(
        wire.build_field(1, 0, suit),
        wire.build_field(2, 0, rank),
        wire.build_field(3, 0, copy),
    )


def _envelope(variant: int, payload: bytes) -> bytes:
    return wire.build_field(variant, 2, payload)


def _frame(*envelopes: bytes) -> bytes:
    return wire.build_message(*(wire.build_field(1, 2, env) for env in envelopes))


def _replay_body(*frames: bytes, teams: tuple[bytes, ...] = ()) -> bytes:
    metadata = wire.build_message(*(wire.build_field(2, 2, team) for team in teams))
    return wire.build_message(
        wire.build_field(1, 2, metadata),
        *(wire.build_field(2, 2, frame) for frame in frames),
    )


def test_iter_replay_events_emits_valid_actions_and_settlement() -> None:
    initial = wire.build_field(
        1,
        2,
        wire.build_message(
            wire.build_field(1, 0, 0),
            wire.build_field(2, 2, _card_msg(1, 2, 0)),
            wire.build_field(2, 2, _card_msg(0, 14, 1)),
        ),
    )
    play_payload = wire.build_message(
        wire.build_field(1, 0, 2),
        wire.build_field(3, 0, 1),
        wire.build_field(5, 0, 1),
        wire.build_field(
            11,
            2,
            wire.build_message(
                wire.build_field(1, 0, 1),
                wire.build_field(2, 2, _card_msg(1, 2, 0)),
            ),
        ),
    )
    pass_payload = wire.build_message(
        wire.build_field(1, 0, 1),
        wire.build_field(3, 0, 1),
        wire.build_field(5, 0, 0),
        wire.build_field(12, 0, 1),
    )
    packed_ranks = b"".join(wire.encode_varint(v) for v in (1, 2, 3, 4))
    settlement_payload = wire.build_field(3, 2, packed_ranks)

    body = _replay_body(
        _frame(_envelope(11, initial)),
        _frame(_envelope(16, b""), _envelope(17, play_payload)),
        _frame(_envelope(17, pass_payload)),
        _frame(_envelope(18, settlement_payload)),
        teams=(wire.build_field(1, 0, 0),),
    )

    events = list(replay.iter_replay_events(body, observer_seat=2))

    assert events == [
        ActionEvent(
            player=2,
            kind="play",
            cards=(encode_card(1, 2, 0),),
            combo_type=1,
            next_player=1,
            action_index=0,
            expected_trick=1,
            meta=SourceMeta(sequence=1),
        ),
        ActionEvent(
            player=1,
            kind="pass",
            next_player=0,
            action_index=1,
            expected_trick=1,
            meta=SourceMeta(sequence=2),
        ),
        SettlementEvent(
            ranks_by_seat=(1, 2, 3, 4),
            remaining_hands=(),
            meta=SourceMeta(sequence=3),
        ),
    ]
    assert replay.decode_replay_summary(body) == {
        "event_count": 3,
        "play_count": 1,
        "pass_count": 1,
        "has_settlement": True,
    }


def test_settlement_scalar_and_repeated_ranks_supported() -> None:
    single = _replay_body(_frame(_envelope(18, wire.build_field(3, 0, 1))))
    repeated = _replay_body(
        _frame(
            _envelope(
                18,
                wire.build_message(
                    wire.build_field(3, 0, 1),
                    wire.build_field(3, 0, 3),
                ),
            )
        )
    )
    assert list(replay.iter_replay_events(single)) == [
        SettlementEvent(ranks_by_seat=(1,), remaining_hands=(), meta=SourceMeta(sequence=0))
    ]
    assert list(replay.iter_replay_events(repeated)) == [
        SettlementEvent(ranks_by_seat=(1, 3), remaining_hands=(), meta=SourceMeta(sequence=0))
    ]


@pytest.mark.parametrize("bad_seat", [-1, 4, True])
def test_iter_replay_events_rejects_invalid_observer_seat(bad_seat) -> None:
    body = _replay_body()
    with pytest.raises(ValueError, match="invalid observer seat"):
        list(replay.iter_replay_events(body, observer_seat=bad_seat))


def test_iter_replay_events_rejects_invalid_cards_and_ambiguous_actions() -> None:
    bad_initial = _replay_body(
        _frame(
            _envelope(
                11,
                wire.build_field(
                    1,
                    2,
                    wire.build_message(
                        wire.build_field(1, 0, 0),
                        wire.build_field(2, 2, _card_msg(5, 1, 0)),
                    ),
                ),
            )
        )
    )
    with pytest.raises(CardCodecError):
        list(replay.iter_replay_events(bad_initial))

    ambiguous = _replay_body(
        _frame(
            _envelope(
                17,
                wire.build_message(
                    wire.build_field(1, 0, 0),
                    wire.build_field(5, 0, 3),
                    wire.build_field(11, 2, b""),
                    wire.build_field(12, 0, 1),
                ),
            )
        )
    )
    with pytest.raises(ValueError, match="ambiguous replay action"):
        list(replay.iter_replay_events(ambiguous))

    unknown = _replay_body(_frame(_envelope(99, b"")))
    with pytest.raises(ValueError, match="unsupported replay event variant"):
        list(replay.iter_replay_events(unknown))


@pytest.mark.parametrize("encoding", ["identity", "gzip", "deflate"])
def test_extract_replay_bodies_supports_raw_and_mitm_encodings(tmp_path, encoding: str) -> None:
    raw = b"replay-payload"
    raw_file = tmp_path / "sample.bin"
    raw_file.write_bytes(raw)
    assert replay.extract_replay_bodies(raw_file) == [raw]

    if encoding == "gzip":
        encoded = gzip.compress(raw)
    elif encoding == "deflate":
        encoded = zlib.compress(raw)
    else:
        encoded = raw

    mitm = tmp_path / "sample.mitm"
    flow = {
        "request": {"host": replay.SOURCE_HOST, "path": replay.SOURCE_PREFIX + "abc"},
        "response": {
            "status_code": 200,
            "content": encoded,
            "headers": [["Content-Encoding", encoding]],
        },
    }
    mitm.write_bytes(_tnet(flow))
    assert replay.extract_replay_bodies(mitm) == [raw]


def test_extract_replay_bodies_rejects_bad_status_and_encoding(tmp_path) -> None:
    bad_status = tmp_path / "bad_status.mitm"
    bad_status.write_bytes(
        _tnet({
            "request": {"host": replay.SOURCE_HOST, "path": replay.SOURCE_PREFIX + "1"},
            "response": {"status_code": 404, "content": b"", "headers": []},
        })
    )
    with pytest.raises(ValueError, match="HTTP 200"):
        replay.extract_replay_bodies(bad_status)

    bad_encoding = tmp_path / "bad_enc.mitm"
    bad_encoding.write_bytes(
        _tnet({
            "request": {"host": replay.SOURCE_HOST, "path": replay.SOURCE_PREFIX + "2"},
            "response": {
                "status_code": 200,
                "content": b"x",
                "headers": [["content-encoding", "br"]],
            },
        })
    )
    with pytest.raises(ValueError, match="content encoding"):
        replay.extract_replay_bodies(bad_encoding)
