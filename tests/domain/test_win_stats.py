"""Tests for GuanDan win-rate evaluation, persistent store, and controller wiring."""
from __future__ import annotations

from pathlib import Path

import pytest

from guance.application.controller import GuanceController
from guance.contracts import EngineUpdate
from guance.domain.win_stats import (
    MatchRecord,
    build_win_stats_snapshot,
    evaluate_game_outcome,
)
from guance.infrastructure.win_stats_store import WinStatsStore
from guance.presentation.viewmodel import GuanceViewModel


@pytest.mark.parametrize(
    ("my_seat", "ranks", "expected_won", "expected_delta", "expected_tier"),
    [
        # Settled (all 4 ranks present)
        (0, [1, 3, 2, 4], True, 3, "double_win"),
        (2, [1, 3, 2, 4], True, 3, "double_win"),
        (0, [1, 2, 3, 4], True, 2, "single_win"),
        (0, [1, 2, 4, 3], True, 1, "narrow_win"),
        (1, [1, 2, 4, 3], False, -1, "narrow_loss"),
        (1, [1, 2, 3, 4], False, -2, "single_loss"),
        (1, [1, 3, 2, 4], False, -3, "double_loss"),
        # Ended before 3008 settlement (unfinished seats have -1)
        (0, [1, -1, 2, -1], True, 3, "double_win"),
        (3, [1, -1, 2, -1], False, -3, "double_loss"),
        (0, [1, 2, 3, -1], True, 2, "single_win"),
        (1, [1, 2, 3, -1], False, -2, "single_loss"),
        (0, [1, 2, -1, 3], True, 1, "narrow_win"),
        (1, [1, 2, -1, 3], False, -1, "narrow_loss"),
    ],
)
def test_evaluate_game_outcome_covers_all_guandan_tiers(
    my_seat: int,
    ranks: list[int],
    expected_won: bool,
    expected_delta: int,
    expected_tier: str,
) -> None:
    outcome = evaluate_game_outcome(my_seat, ranks)
    assert outcome is not None
    assert outcome.won is expected_won
    assert outcome.grade_delta == expected_delta
    assert outcome.tier == expected_tier


def test_evaluate_game_outcome_rejects_unconfirmed_or_incomplete_games() -> None:
    assert evaluate_game_outcome(-1, [1, 3, 2, 4]) is None
    assert evaluate_game_outcome(0, [-1, -1, -1, -1]) is None
    # Two opponents finished 1 & 2 is NOT possible as opposing seats (0 and 1): game not ended!
    assert evaluate_game_outcome(0, [1, 2, -1, -1]) is None
    assert evaluate_game_outcome(0, [1, 1, 2, 3]) is None
    assert evaluate_game_outcome(0, [1, 2, 3]) is None


def test_win_stats_store_deduplicates_persists_groups_by_model_and_resets(tmp_path: Path) -> None:
    store_path = tmp_path / "win_stats.json"
    store = WinStatsStore(store_path)

    # First game ends (ended) then settles (settled) -> recorded ONCE!
    ended_table = {
        "session_id": "s1", "game_id": "g1", "phase": "ended",
        "level": 2, "my_seat": 0, "finish_ranks_by_seat": [1, -1, 2, -1],
    }
    settled_table = {**ended_table, "phase": "settled", "finish_ranks_by_seat": [1, 3, 2, 4]}
    first = store.record_from_table(ended_table, model_id="danks-v3-phase2-s1-u000150", autoplay_used=True)
    dup = store.record_from_table(settled_table, model_id="danks-v3-phase2-s1-u000150", autoplay_used=True)
    assert first is not None and first.grade_delta == 3
    assert dup is None

    # Second game (loss) on same model, third game (win) on legacy model.
    store.record_from_table(
        {"session_id": "s1", "game_id": "g2", "phase": "settled",
         "level": 5, "my_seat": 0, "finish_ranks_by_seat": [2, 1, 4, 3]},
        model_id="danks-v3-phase2-s1-u000150",
    )
    store.record_from_table(
        {"session_id": "s1", "game_id": "g3", "phase": "settled",
         "level": 5, "my_seat": 0, "finish_ranks_by_seat": [1, 2, 3, 4]},
        model_id="danks-v3-top10-selector",
    )

    snap = store.snapshot(current_model_id="danks-v3-phase2-s1-u000150")
    assert snap["session"]["games"] == 3
    assert snap["session"]["wins"] == 2
    assert snap["session"]["losses"] == 1
    assert snap["session"]["grade_sum"] == 3 - 2 + 2  # +3
    assert snap["current_model"]["games"] == 2
    assert snap["current_model"]["wins"] == 1
    assert snap["current_model"]["grade_sum"] == 1
    assert [row["model_id"] for row in snap["by_model"]] == [
        "danks-v3-phase2-s1-u000150",
        "danks-v3-top10-selector",
    ]
    assert snap["total"]["autoplay_games"] == 1

    # Reload from disk: historical records persist, session starts fresh at 0.
    reloaded = WinStatsStore(store_path)
    snap2 = reloaded.snapshot(current_model_id="danks-v3-phase2-s1-u000150")
    assert snap2["session"]["games"] == 0
    assert snap2["total"]["games"] == 3
    assert snap2["total"]["wins"] == 2

    # Reset session keeps total intact; clear_all wipes both memory and disk.
    store.reset_session()
    assert store.snapshot()["session"]["games"] == 0
    assert store.snapshot()["total"]["games"] == 3
    store.clear_all()
    assert WinStatsStore(store_path).snapshot()["total"]["games"] == 0

    # Corrupt JSON fails softly without raising.
    store_path.write_text("{corrupt", encoding="utf-8")
    assert WinStatsStore(store_path).snapshot()["total"]["games"] == 0


_QAPP_KEEPALIVE = None


def test_controller_records_game_outcome_once_and_wires_reset_signals(tmp_path: Path) -> None:
    global _QAPP_KEEPALIVE
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        _QAPP_KEEPALIVE = QApplication([])
        app = _QAPP_KEEPALIVE
    vm = GuanceViewModel()
    store = WinStatsStore(tmp_path / "win_stats.json")
    controller = GuanceController(
        vm,
        paths={
            "data_dir": tmp_path,
            "config_dir": tmp_path / "config",
            "logs_dir": tmp_path / "logs",
            "cert_dir": tmp_path / "certs",
            "runtime_dir": tmp_path / "runtime",
            "exports_dir": tmp_path / "exports",
            "models_dir": tmp_path / "models",
            "catalog_dir": tmp_path / "models" / "catalog",
            "active_model_file": tmp_path / "models" / "active_model.json",
            "root_dir": tmp_path,
        },
        win_stats_store=store,
    )
    controller._active_catalog_id = "danks-v3-phase2-s1-u000150"
    try:
        ended = {
            "session_id": "live-1", "game_id": "g1", "state_version": 50,
            "phase": "ended", "level": 2, "my_seat": 0, "seat_confirmed": True,
            "first_seat": 0, "current_seat": -1, "hand": [], "remaining": [0, 4, 0, 5],
            "history": [], "finish_ranks_by_seat": [1, -1, 2, -1],
            "card_counter": [], "counter_unseen_total": 9,
        }
        settled = {**ended, "state_version": 51, "phase": "settled", "finish_ranks_by_seat": [1, 3, 2, 4]}

        controller._handle_update(EngineUpdate(kind="state", message="action", data={"phase": "ended", "game_id": "g1", "my_seat": 0, "table": ended}))
        controller._handle_update(EngineUpdate(kind="state", message="settlement", data={"phase": "settled", "game_id": "g1", "my_seat": 0, "table": settled}))
        app.processEvents()

        assert vm.winStats["total"]["games"] == 1
        assert vm.winStats["total"]["wins"] == 1
        assert vm.winStats["total"]["double_wins"] == 1
        assert vm.winStats["current_model"]["games"] == 1
        assert "1胜0负" in vm.winStatsSummary

        vm.request_reset_session_win_stats()
        app.processEvents()
        assert vm.winStats["session"]["games"] == 0
        assert vm.winStats["total"]["games"] == 1

        vm.request_clear_all_win_stats()
        app.processEvents()
        assert vm.winStats["total"]["games"] == 0
    finally:
        controller.close()


def test_room_classification_and_bean_formatting_helpers() -> None:
    from guance.domain.win_stats import (
        classify_room_tag,
        format_beans_compact,
        format_beans_delta,
        normalize_room_filter,
        relative_seat_label,
        room_display_label,
        room_short_label,
    )

    assert classify_room_tag(100, 1000, 20000) == "classic_entry"
    assert classify_room_tag(600, 4000, 70000) == "classic_middle"
    assert classify_room_tag(None, 1000, None) == "classic_entry"
    assert classify_room_tag(None, 4000, None) == "classic_middle"
    assert classify_room_tag(1500, 12000, 200000) == "classic_base_12000"
    assert classify_room_tag(None, None, None) == ""

    assert normalize_room_filter("") == ""
    assert normalize_room_filter("all") == ""
    assert normalize_room_filter("classic_entry") == "classic_entry"
    assert normalize_room_filter("CLASSIC_MIDDLE") == "classic_middle"
    assert normalize_room_filter("unknown") == "unknown"

    assert room_display_label("classic_entry") == "经典初级场"
    assert room_display_label("classic_middle") == "经典中级场"
    assert room_display_label("") == "未分类"
    assert room_short_label("classic_entry") == "初级"
    assert room_short_label("classic_middle") == "中级"
    assert room_short_label("unknown") == "未知"

    # Counterclockwise turn order: my_seat -> right (+3 mod 4, i.e. (my-target)%4==1) -> partner -> left.
    assert relative_seat_label(0, 0) == "self"
    assert relative_seat_label(0, 3) == "right"
    assert relative_seat_label(0, 2) == "partner"
    assert relative_seat_label(0, 1) == "left"
    assert relative_seat_label(-1, 0) == ""

    assert format_beans_delta(None) == "—"
    assert format_beans_delta(2900) == "+2,900"
    assert format_beans_delta(-16600) == "-16,600"
    assert format_beans_compact(None) == ""
    assert format_beans_compact(2900) == "+2.9k"
    assert format_beans_compact(-181815) == "-18.18w"
