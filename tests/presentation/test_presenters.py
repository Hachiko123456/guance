"""Focused tests for Qt-free presenters, theme persistence, and extended SQLite stats."""
from __future__ import annotations

from pathlib import Path

from guance.application.controller import GuanceController
from guance.config import load_preferences
from guance.domain.win_stats import MatchRecord
from guance.infrastructure.storage.win_stats_repository import SqliteWinStatsStore
from guance.presentation.presenters import (
    build_card_counter,
    build_hand_history,
    build_lead_action_summary,
    format_advice_candidates,
)
from guance.presentation.viewmodel import GuanceViewModel


def test_format_advice_candidates_builds_claim_text_codes_and_relative_score_ratio() -> None:
    payload = {
        "provider": "danks_v3",
        "score_kind": "danks_v3_selector_logit",
        "candidates": [
            {"kind": "pair", "cards": [0x15, 0x25], "claim": [5], "claim_kind": "fabledan_rank_index", "score": 2.4},
            {"kind": "single", "cards": [0x1A], "score": 1.2},
            {"kind": "pass", "cards": [], "score": 0.4},
        ],
    }
    rows = format_advice_candidates(payload, level=5)
    assert len(rows) == 3
    assert rows[0]["claimText"] == "配牌作 5"
    assert rows[0]["cardCodes"] == [0x15, 0x25]
    assert rows[0]["scoreRatio"] == 1.0
    assert rows[1]["scoreRatio"] > rows[2]["scoreRatio"] > 0.0
    assert "非胜率" in rows[0]["scoreLabel"]


def test_card_counter_flags_bomb_risk_and_builds_lead_and_history_summaries() -> None:
    counter, total = build_card_counter({
        "card_counter": [
            {"rank": 1, "total": 8, "played": 1, "in_hand": 2, "remaining": 5, "is_level": False},
            {"rank": 14, "total": 2, "played": 0, "in_hand": 0, "remaining": 2, "is_level": False},
            {"rank": 5, "total": 8, "played": 4, "in_hand": 2, "remaining": 2, "is_level": True},
        ],
    })
    assert total >= 7
    by_rank = {row["rank"]: row for row in counter}
    assert by_rank[1]["bombRisk"] is True
    assert by_rank[5]["bombRisk"] is False
    assert by_rank[5]["isLevel"] is True
    assert by_rank[14]["bombRisk"] is False
    assert [row["rank"] for row in counter] == [15, 14, 5, 1, 13, 12, 11, 10, 9, 8, 7, 6, 4, 3, 2]

    # Verify Guandan descending strength order across representative levels (idle, 2, 6, A, K).
    for lvl, expected in (
        (0, [15, 14, 1, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2]),
        (2, [15, 14, 2, 1, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3]),
        (6, [15, 14, 6, 1, 13, 12, 11, 10, 9, 8, 7, 5, 4, 3, 2]),
        (1, [15, 14, 1, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2]),
        (13, [15, 14, 13, 1, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2]),
    ):
        ordered_rows, _ = build_card_counter({
            "level": lvl,
            "card_counter": [
                {"rank": r, "total": 2 if r >= 14 else 8, "played": 0, "in_hand": 0, "remaining": 2 if r >= 14 else 8, "is_level": (r == lvl and 1 <= lvl <= 13)}
                for r in range(1, 16)
            ],
        })
        assert [row["rank"] for row in ordered_rows] == expected

    table = {
        "free_lead": False,
        "lead_action": {"player": 0, "kind": "play", "cards": [0x1D, 0x2D], "combo_type": "pair"},
        "history": [
            {"index": 1, "player": 2, "kind": "play", "cards": [0x15, 0x25], "trick": 0, "combo_type": "pair"},
            {"index": 2, "player": 1, "kind": "pass", "cards": [], "trick": 0},
            {"index": 3, "player": 0, "kind": "play", "cards": [0x1D, 0x2D], "trick": 0, "combo_type": "pair"},
        ],
    }
    assert "当前压牌" in build_lead_action_summary(table, level=5, my_seat=2)
    assert build_lead_action_summary({"free_lead": True}, level=5, my_seat=2) == "自由领出"
    hist = build_hand_history(table, level=5, my_seat=2)
    assert len(hist) == 3
    assert hist[0]["index"] == 3
    assert hist[0]["name"] == "对家"
    assert hist[2]["isSelf"] is True


def test_sqlite_stats_snapshot_exposes_trend_matches_modes_and_combo_distribution(tmp_path: Path) -> None:
    store = SqliteWinStatsStore(tmp_path / "guance.db")
    try:
        store.record(
            MatchRecord(
                session_id="s1", game_id="g1", recorded_at="2026-12-01T10:05:00+00:00",
                model_id="danks-v3", model_version="v3", level=2, won=True,
                grade_delta=3, tier="double_win", my_rank=1, partner_rank=2, autoplay_used=True,
            ),
            started_at="2026-12-01T10:01:30+00:00",
            autoplay_plays=14,
            autoplay_pauses=1,
        )
        store.record(
            MatchRecord(
                session_id="s1", game_id="g2", recorded_at="2026-12-01T10:12:00+00:00",
                model_id="danks-v3", model_version="v3", level=5, won=False,
                grade_delta=-2, tier="single_loss", my_rank=3, partner_rank=4, autoplay_used=False,
            ),
            started_at="2026-12-01T10:08:00+00:00",
        )
        store.record_turn_telemetry(
            session_id="s1", game_id="g1", state_version=1, model_id="danks-v3",
            top1_kind="pair", elapsed_ms=42.0, autoplay_pause_reason="window_lost",
        )
        store.record_turn_telemetry(
            session_id="s1", game_id="g1", state_version=2, model_id="danks-v3",
            top1_kind="pair", elapsed_ms=36.0,
        )
        store.record_turn_telemetry(
            session_id="s1", game_id="g2", state_version=1, model_id="danks-v3",
            top1_kind="bomb", elapsed_ms=55.0,
        )
        snap = store.snapshot(current_model_id="danks-v3")
        assert [pt["cumulative_grade"] for pt in snap["trend"]] == [3, 1]
        assert len(snap["recent_matches"]) == 2
        assert snap["recent_matches"][0]["duration_seconds"] == 240
        assert snap["recent_matches"][0]["rank_text"] == "3/4"
        assert snap["recent_matches"][1]["duration_text"] == "3m30s"
        assert snap["mode_comparison"]["autoplay"]["games"] == 1
        assert snap["mode_comparison"]["assisted"]["games"] == 1
        assert snap["combo_distribution"][0]["kind"] == "pair"
        assert snap["combo_distribution"][0]["label"] == "对子"
        assert snap["telemetry"]["top_pauses"] == [{"reason": "window_lost", "count": 1}]
    finally:
        store.close()


def test_default_theme_is_dark_and_persists_via_controller(tmp_path: Path) -> None:
    paths = {
        "data_dir": tmp_path,
        "config_dir": tmp_path / "config",
        "logs_dir": tmp_path / "logs",
        "cert_dir": tmp_path / "config" / "mitmproxy",
        "runtime_dir": tmp_path / "runtime",
        "exports_dir": tmp_path / "exports",
        "models_dir": tmp_path / "models",
        "catalog_dir": tmp_path / "models" / "catalog",
        "active_model_file": tmp_path / "models" / "active_model.json",
        "root_dir": tmp_path,
    }
    vm = GuanceViewModel()
    assert vm.themeMode == "dark"
    controller = GuanceController(vm, paths=paths)
    try:
        assert load_preferences(paths)["theme"] == "dark"
        vm.set_theme("light")
        assert load_preferences(paths)["theme"] == "light"
        vm.set_theme("system")
        assert load_preferences(paths)["theme"] == "system"
    finally:
        controller.close()
