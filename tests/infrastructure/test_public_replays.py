"""Tests for lightweight standard public replays (live recorder, privacy firewall, capture backfill)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from guance.domain.cards import encode_card
from guance.infrastructure.storage import (
    PUBLIC_REPLAY_SCHEMA,
    PUBLIC_REPLAY_SCHEMA_VERSION,
    PublicReplayRecorder,
    SqliteWinStatsStore,
    backfill_replays_from_captures,
)
from guance.infrastructure.storage.replays import (
    format_candidates_for_storage,
    replay_richness_score,
    validate_public_replay_document,
)


def _sample_hand_27() -> list[int]:
    cards: list[int] = []
    for suit in (1, 2, 3):
        for rank in range(1, 10):
            cards.append(encode_card(suit, rank, 0))
    return cards


def test_public_replay_recorder_live_flow_and_settled_enrichment(tmp_path: Path) -> None:
    replays_dir = tmp_path / "replays"
    rec = PublicReplayRecorder(replays_dir, device_id="aaaa1111bbbb2222", device_name="主台式机")
    hand = _sample_hand_27()

    # 1. Opening deal: zero disk writes yet
    rec.observe_table(
        {
            "session_id": "desktop-s1",
            "game_id": "game-0001",
            "phase": "waiting_start",
            "level": 5,
            "my_seat": 2,
            "first_seat": 0,
            "hand": hand,
            "room_tag": "classic_entry",
            "room_ticket": 100,
            "room_base_score": 1000,
            "room_cap": 20000,
            "history": [],
            "trick": 0,
        },
        started_at="2026-12-13T01:00:00+00:00",
    )
    assert not replays_dir.exists()

    # 2. Opening doubling + turn advice + autoplay action
    rec.observe_autoplay_event(
        "autoplay_double_decision",
        {
            "session_id": "desktop-s1",
            "game_id": "game-0001",
            "double_mode": "selective_2x",
            "double_decision": "double_2x",
            "double_reason": "score>=threshold",
            "opening_strength": 3.45,
            "clicked_double": True,
        },
    )
    t1_c, t1_l, gap, c_json, c_list = format_candidates_for_storage([
        {"rank": 1, "kind": "Single", "cards": [hand[0]], "score": 2.5},
        {"rank": 2, "kind": "Pass", "cards": [], "score": 1.2},
    ])
    assert t1_c == str(hand[0])
    assert t1_l == "SA"
    assert abs(float(gap) - 1.3) < 1e-6
    assert len(json.loads(c_json)) == 2

    rec.observe_advice(
        session_id="desktop-s1",
        game_id="game-0001",
        state_version=4,
        trick=1,
        is_free_lead=True,
        hand_size=27,
        model_id="danks-v5-v50-r4-iter03-a100-onnx",
        model_version="v50-r4-iter03",
        model_sha256="566091a9" + "0" * 56,
        elapsed_ms=11.2,
        candidates=c_list,
        top1_kind="Single",
        top1_score=2.5,
        top1_top2_gap=gap,
    )
    rec.observe_autoplay_event(
        "autoplay_action",
        {
            "session_id": "desktop-s1",
            "game_id": "game-0001",
            "state_version": 4,
            "kind": "play",
            "ok": True,
        },
    )

    # 3. `ended` writes the replay atomically
    ended_table = {
        "session_id": "desktop-s1",
        "game_id": "game-0001",
        "phase": "ended",
        "level": 5,
        "my_seat": 2,
        "first_seat": 0,
        "hand": hand[1:],  # shrunk hand must NOT overwrite 27-card opening hand!
        "room_tag": "classic_entry",
        "room_ticket": 100,
        "room_base_score": 1000,
        "room_cap": 20000,
        "finish_ranks_by_seat": [3, 4, 1, 2],
        "history": [
            {"player": 0, "kind": "play", "cards": [encode_card(4, 2, 0)], "combo_type": 1, "remaining_after": 26, "trick": 1, "free_lead": True},
            {"player": 2, "kind": "play", "cards": [hand[0]], "combo_type": 1, "remaining_after": 26, "trick": 1, "free_lead": False},
        ],
        "trick": 1,
        "hosted_actions_by_seat": [0, 0, 0, 0],
        "bombs_by_seat": [0, 0, 1, 0],
    }
    rel_ended = rec.finalize_game(
        ended_table,
        model_id="danks-v5-v50-r4-iter03-a100-onnx",
        model_version="v50-r4-iter03",
        model_sha256="566091a9" + "0" * 56,
    )
    assert rel_ended == "desktop-s1/game-0001.json"
    out_file = replays_dir / "desktop-s1" / "game-0001.json"
    assert out_file.is_file()
    doc_ended = json.loads(out_file.read_text(encoding="utf-8"))
    assert doc_ended["schema"] == PUBLIC_REPLAY_SCHEMA
    assert doc_ended["schema_version"] == PUBLIC_REPLAY_SCHEMA_VERSION
    assert doc_ended["final_phase"] == "ended"
    assert len(doc_ended["my_initial_hand"]) == 27
    assert doc_ended["double"]["clicked_double"] is True
    assert len(doc_ended["decisions"]) == 1
    assert doc_ended["decisions"][0]["autoplay_action"] == "play"
    assert doc_ended["settlement"]["won"] is True

    # 4. `settled` enriches the same file with economics (monotonic)
    settled_table = dict(ended_table)
    settled_table["phase"] = "settled"
    settled_table["settlement_metrics"] = {
        "base_score": 1000,
        "grade_multiplier": 2,
        "seat_double_multipliers": [1, 1, 2, 1],
        "seat_bean_deltas": [-3000, -3000, 3000, 3000],
        "seat_settlement_flags": [1, 1, 1, 1],
        "table_multiplier": 1.5,
        "double_factor": 1.5,
        "server_duration_s": 145,
    }
    rel_settled = rec.finalize_game(settled_table)
    assert rel_settled == rel_ended
    doc_settled = json.loads(out_file.read_text(encoding="utf-8"))
    assert doc_settled["final_phase"] == "settled"
    assert doc_settled["settlement"]["my_bean_delta"] == 3000
    assert doc_settled["settlement"]["net_bean_delta"] == 2900
    assert replay_richness_score(doc_settled) > replay_richness_score(doc_ended)


@pytest.mark.parametrize(
    "bad_key",
    ["remaining_hands", "opponent_hands", "nicknames", "openid", "cookie", "authorization", "private_key"],
)
def test_validate_public_replay_document_rejects_private_fields(bad_key: str) -> None:
    doc = {
        "schema": PUBLIC_REPLAY_SCHEMA,
        "schema_version": PUBLIC_REPLAY_SCHEMA_VERSION,
        "session_id": "s1",
        "game_id": "g1",
        "my_initial_hand": [encode_card(1, 1, 0)],
        "actions": [],
        "settlement": {bad_key: "secret"},
    }
    with pytest.raises(ValueError, match="forbidden private field"):
        validate_public_replay_document(doc)


def test_backfill_replays_from_real_capture_is_idempotent_and_privacy_safe(tmp_path: Path) -> None:
    real_cap = Path("local_data/debug/captures/20261212-161316/games/game-0006/frames.jsonl")
    if not real_cap.is_file():
        pytest.skip("local sample capture 20261212-161316/games/game-0006 not present")

    # Stage a sandbox copy of 1 real captured game + matching SQLite DB row + telemetry
    data_dir = tmp_path / "local_data"
    dst_frames = data_dir / "debug" / "captures" / "20261212-161316" / "games" / "game-0006" / "frames.jsonl"
    dst_frames.parent.mkdir(parents=True, exist_ok=True)
    dst_frames.write_bytes(real_cap.read_bytes())

    store = SqliteWinStatsStore(
        data_dir / "data" / "guance.db",
        device_id="663efc457c5b450a83e783719db1c9d1",
        device_name="测试机",
    )
    try:
        store.database.conn.execute(
            """
            INSERT INTO matches (
                session_id, game_id, ended_at, model_id, model_version, level,
                won, grade_delta, tier, my_seat, capture_rel_path, device_id, device_name
            ) VALUES (
                'desktop-real-cap', 'game-0006', '2026-12-12T09:40:18+00:00',
                'danks-v5-v50-r4-iter03-a100-onnx', 'v50-r4-iter03', 10,
                1, 2, 'single_win', 3, '20261212-161316/games/game-0006',
                '663efc457c5b450a83e783719db1c9d1', '测试机'
            )
            """
        )
        store.database.conn.commit()
        store.record_turn_telemetry(
            session_id="desktop-real-cap",
            game_id="game-0006",
            state_version=5,
            trick=1,
            hand_size=27,
            model_id="danks-v5-v50-r4-iter03-a100-onnx",
            top1_kind="Pair",
            top1_score=1.5,
            elapsed_ms=10.2,
        )

        # Dry run writes nothing
        dry = backfill_replays_from_captures(data_dir, store=store, dry_run=True)
        assert dry["games_parsed"] == 1
        assert dry["replays_written"] == 1
        assert dry["db_matches_linked"] == 1
        assert not (data_dir / "replays").exists()

        # Real run writes replay & links matches.replay_rel_path
        res1 = backfill_replays_from_captures(data_dir, store=store, dry_run=False)
        assert res1["games_parsed"] == 1
        assert res1["replays_written"] == 1
        assert res1["db_matches_linked"] == 1

        replay_path = data_dir / "replays" / "desktop-real-cap" / "game-0006.json"
        assert replay_path.is_file()
        doc = json.loads(replay_path.read_text(encoding="utf-8"))
        validate_public_replay_document(doc)
        assert doc["source"] == "capture_backfill"
        assert doc["final_phase"] == "settled"
        assert doc["level"] == 10
        assert doc["my_seat"] == 3
        assert len(doc["my_initial_hand"]) == 27
        assert len(doc["actions"]) == 78
        assert len(doc["decisions"]) == 1
        assert doc["settlement"]["finish_ranks"] == [2, 4, 3, 1]
        assert "table_economics" in doc
        econ = doc["table_economics"]
        assert econ["double_source"] in {"settled", "live_3003"}
        assert isinstance(econ["seat_double_multipliers"], list) and len(econ["seat_double_multipliers"]) == 4
        assert econ["risk"]["max_risk_beans"] is not None
        assert len(econ.get("double_timeline") or []) >= 1
        assert "remaining_hands" not in json.dumps(doc)

        linked = store.database.conn.execute(
            "SELECT replay_rel_path, my_effective_mult, max_risk_beans FROM matches WHERE session_id = 'desktop-real-cap' AND game_id = 'game-0006'"
        ).fetchone()
        assert linked["replay_rel_path"] == "desktop-real-cap/game-0006.json"
        assert linked["my_effective_mult"] is not None
        assert linked["max_risk_beans"] is not None

        # Second run is 100% idempotent
        res2 = backfill_replays_from_captures(data_dir, store=store, dry_run=False)
        assert res2["replays_written"] == 0
        assert res2["replays_updated"] == 0
        assert res2["replays_skipped"] == 1
        assert res2["db_matches_linked"] == 0
    finally:
        store.close()


def test_finalize_game_authoritative_started_at_overrides_stale_observe_timestamp(tmp_path: Path) -> None:
    rec = PublicReplayRecorder(tmp_path / "replays", device_id="dev1", device_name="PC")
    table_active = {
        "session_id": "s1",
        "game_id": "game-0002",
        "phase": "active",
        "level": 2,
        "my_seat": 0,
        "first_seat": 0,
        "hand": [encode_card(1, 3, 0)],
        "history": [],
    }
    rec.observe_table(table_active, started_at="2026-12-13T02:31:11+00:00")
    rel = rec.finalize_game(
        {
            **table_active,
            "phase": "settled",
            "finish_ranks_by_seat": [1, 3, 2, 4],
        },
        started_at="2026-12-13T02:34:45+00:00",
    )
    doc = json.loads((tmp_path / "replays" / rel).read_text(encoding="utf-8"))
    assert doc["started_at"] == "2026-12-13T02:34:45+00:00"


def test_observe_advice_persists_pre_history_len_and_whitelisted_decision_meta(tmp_path: Path) -> None:
    rec = PublicReplayRecorder(tmp_path / "replays", device_id="dev-m0", device_name="PC")
    hand = _sample_hand_27()
    rec.observe_table(
        {
            "session_id": "s-m0",
            "game_id": "game-0001",
            "phase": "active",
            "level": 2,
            "my_seat": 0,
            "first_seat": 0,
            "hand": hand,
            "history": [],
        },
        started_at="2026-12-18T01:00:00+00:00",
    )
    rec.observe_advice(
        session_id="s-m0",
        game_id="game-0001",
        state_version=7,
        trick=3,
        is_free_lead=False,
        hand_size=14,
        pre_history_len=19,
        model_id="danks-v5-p3-2-dual-shared-blade",
        top1_kind="bomb",
        top1_score=-0.42,
        top1_top2_gap=-1.15,
        decision_meta={
            "route": "shared_v1_blade",
            "use_shared_model": True,
            "partner_reason": "reconciled_ok",
            "partner_reconciled": True,
            "blade_triggered": True,
            "blade_name": "opp_urgent_le5",
            "blade_overridden": True,
            "fuse_tripped": False,
            "rollouts": 24,
            "ort_calls": 13,
            "m_worlds_4p": 4,
            "decision_backend": "cpu",
            # Forbidden / non-whitelisted fields must be stripped silently
            "partner_hand": [0x11, 0x12],
            "partner_cards": "SA HA",
            "opponent_hands": [0x21],
            "cookie": "SECRET",
        },
    )
    rel = rec.finalize_game(
        {
            "session_id": "s-m0",
            "game_id": "game-0001",
            "phase": "settled",
            "level": 2,
            "my_seat": 0,
            "first_seat": 0,
            "hand": hand,
            "history": [],
            "finish_ranks_by_seat": [1, 3, 2, 4],
        },
        started_at="2026-12-18T01:00:00+00:00",
    )
    doc = json.loads((tmp_path / "replays" / rel).read_text(encoding="utf-8"))
    validate_public_replay_document(doc)
    dec = doc["decisions"][0]
    assert dec["pre_history_len"] == 19
    assert dec["decision_meta"] == {
        "route": "shared_v1_blade",
        "use_shared_model": True,
        "partner_reason": "reconciled_ok",
        "partner_reconciled": True,
        "blade_triggered": True,
        "blade_name": "opp_urgent_le5",
        "blade_overridden": True,
        "fuse_tripped": False,
        "rollouts": 24,
        "ort_calls": 13,
        "m_worlds_4p": 4,
        "decision_backend": "cpu",
    }
    raw_text = json.dumps(doc, ensure_ascii=False)
    assert "SECRET" not in raw_text
    assert "partner_hand" not in raw_text
    assert "partner_cards" not in raw_text

    # Forbidden partner_hand / eval_obs keys must be rejected by validator
    for bad_key in ("partner_hand", "partner_cards", "eval_obs", "partner_eval_obs"):
        evil = json.loads(raw_text)
        evil["decisions"][0][bad_key] = [0x11]
        with pytest.raises(ValueError, match="forbidden private field"):
            validate_public_replay_document(evil)
