"""Tests for SQLite WAL win-rate store, legacy JSON migration, telemetry, CSV export, and controller wiring."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sqlite3

from guance.application.controller import GuanceController
from guance.contracts import (
    AdviceCandidate,
    CanonicalAdviceResult,
    CanonicalPublicGameView,
    EngineUpdate,
)
from guance.infrastructure.storage import GuanceDatabase, SCHEMA_VERSION, SqliteWinStatsStore
from guance.infrastructure.win_stats_store import WinStatsStore
from guance.presentation.viewmodel import GuanceViewModel


def _controller_paths(root: Path) -> dict[str, Path]:
    return {
        "data_dir": root,
        "config_dir": root / "config",
        "logs_dir": root / "logs",
        "cert_dir": root / "certs",
        "runtime_dir": root / "runtime",
        "exports_dir": root / "exports",
        "models_dir": root / "models",
        "catalog_dir": root / "models" / "catalog",
        "active_model_file": root / "models" / "active_model.json",
        "root_dir": root,
    }


def test_sqlite_database_enables_wal_and_creates_v3_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "guance.db"
    db = GuanceDatabase(db_path)
    try:
        assert db.schema_version() == SCHEMA_VERSION == 7
        mode = str(db.conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        assert mode == "wal"
        tables = {
            row[0]
            for row in db.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"sessions", "matches", "turn_telemetry"} <= tables
        cols = {row[1] for row in db.conn.execute("PRAGMA table_info(matches)").fetchall()}
        assert {
            "autoplay_double",
            "double_mode",
            "double_decision",
            "double_reason",
            "opening_strength",
            "room_tag",
            "room_ticket",
            "room_base_score",
            "room_cap",
            "first_seat",
            "first_seat_rel",
            "finish_ranks",
            "my_bean_delta",
            "net_bean_delta",
            "my_double_mult",
            "table_double_mults",
            "table_bean_deltas",
            "table_settle_flags",
            "grade_multiplier",
            "table_multiplier",
            "double_factor",
            "server_duration_s",
            "my_hosted_actions",
            "partner_hosted_actions",
            "opp_hosted_actions",
            "my_team_bombs",
            "opp_team_bombs",
            "episode_id",
            "capture_rel_path",
            "strategy_snapshot",
        } <= cols
    finally:
        db.close()


def test_sqlite_store_migrates_legacy_json_idempotently(tmp_path: Path) -> None:
    legacy_path = tmp_path / "win_stats.json"
    legacy_store = WinStatsStore(legacy_path)
    legacy_store.record_from_table(
        {"session_id": "old-s1", "game_id": "g1", "phase": "settled",
         "level": 2, "my_seat": 0, "finish_ranks_by_seat": [1, 3, 2, 4]},
        model_id="danks-v3-top10-selector",
        model_version="v1",
        autoplay_used=False,
    )
    legacy_store.record_from_table(
        {"session_id": "old-s1", "game_id": "g2", "phase": "settled",
         "level": 5, "my_seat": 0, "finish_ranks_by_seat": [2, 1, 4, 3]},
        model_id="danks-v3-phase2-s1-u000150",
        model_version="p2",
        autoplay_used=True,
    )
    assert legacy_path.is_file()

    db_path = tmp_path / "data" / "guance.db"
    store = SqliteWinStatsStore(db_path, legacy_json_path=legacy_path)
    try:
        assert not legacy_path.exists()
        assert (tmp_path / "win_stats.json.migrated").is_file()
        snap = store.snapshot(current_model_id="danks-v3-phase2-s1-u000150")
        assert snap["total"]["games"] == 2
        assert snap["total"]["wins"] == 1
        assert snap["total"]["autoplay_games"] == 1
        assert snap["storage_backend"] == "sqlite"
    finally:
        store.close()

    # Re-opening even if the backup is copied back must not create duplicates.
    legacy_path.write_text(
        (tmp_path / "win_stats.json.migrated").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    reopened = SqliteWinStatsStore(db_path, legacy_json_path=legacy_path)
    try:
        assert reopened.snapshot()["total"]["games"] == 2
    finally:
        reopened.close()


def test_sqlite_store_dedup_soft_archive_levels_telemetry_and_csv(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "guance.db"
    store = SqliteWinStatsStore(db_path)
    try:
        store.register_session("sess-1", app_version="0.1.0")
        ended = {
            "session_id": "sess-1", "game_id": "g1", "phase": "ended",
            "level": 2, "my_seat": 0, "finish_ranks_by_seat": [1, -1, 2, -1],
        }
        settled = {**ended, "phase": "settled", "finish_ranks_by_seat": [1, 3, 2, 4]}
        first = store.record_from_table(
            ended, model_id="danks-v3-phase2-s1-u000150", model_version="p2",
            autoplay_used=True, autoplay_plays=8, autoplay_passes=2,
            autoplay_no_double=1, deferred_turns=1,
        )
        dup = store.record_from_table(settled, model_id="danks-v3-phase2-s1-u000150")
        assert first is not None and dup is None

        store.record_from_table(
            {"session_id": "sess-1", "game_id": "g2", "phase": "settled",
             "level": 14, "my_seat": 0, "finish_ranks_by_seat": [3, 1, 4, 2]},
            model_id="danks-v3-phase2-s1-u000150", model_version="p2",
        )

        # Upsert turn telemetry for the same state_version and add additional turns.
        store.record_turn_telemetry(
            session_id="sess-1", game_id="g1", state_version=10,
            trick=1, is_free_lead=True, hand_size=27,
            model_id="danks-v3-phase2-s1-u000150",
            advice_status="ready", top1_kind="play", top1_score=0.91, elapsed_ms=120.0,
        )
        store.record_turn_telemetry(
            session_id="sess-1", game_id="g1", state_version=10,
            trick=1, is_free_lead=True, hand_size=27,
            model_id="danks-v3-phase2-s1-u000150",
            advice_status="ready", autoplay_action="play",
        )
        store.record_turn_telemetry(
            session_id="sess-1", game_id="g1", state_version=12,
            trick=2, is_free_lead=False, hand_size=24,
            model_id="danks-v3-phase2-s1-u000150",
            advice_status="deferred", defer_code="LIVE_EXCHANGE_VARIANT_UNSUPPORTED",
            autoplay_pause_reason="ack_timeout",
        )
        store.record_turn_telemetry(
            session_id="sess-1", game_id="g2", state_version=5,
            trick=1, is_free_lead=True, hand_size=27,
            model_id="danks-v3-phase2-s1-u000150",
            advice_status="ready", top1_kind="play", top1_score=0.80, elapsed_ms=260.0,
        )

        snap = store.snapshot(current_model_id="danks-v3-phase2-s1-u000150")
        assert snap["total"]["games"] == 2
        assert [row["level"] for row in snap["by_level"]] == [2, 14]
        assert snap["by_level"][0]["win_rate_text"] == "100.0%"
        assert snap["by_level"][1]["win_rate_text"] == "0.0%"
        assert snap["telemetry"]["decisions"] == 3
        assert snap["telemetry"]["deferred"] == 1
        assert snap["telemetry"]["p50_ms"] == 120.0
        assert snap["telemetry"]["p95_ms"] == 260.0
        assert snap["telemetry"]["top_pauses"] == [{"reason": "ack_timeout", "count": 1}]
        assert "推理 2 次" in snap["telemetry"]["summary_text"]
        assert "未出建议 1 次" in snap["telemetry"]["summary_text"]

        # Privacy-safe UTF-8 BOM CSV export.
        csv_path = store.export_csv(tmp_path / "exports" / "stats.csv")
        raw_bytes = csv_path.read_bytes()
        assert raw_bytes.startswith(b"\xef\xbb\xbf")
        rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8-sig").splitlines()))
        assert len(rows) == 2
        assert rows[0]["game_id"] == "g1"
        assert rows[0]["autoplay_plays"] == "8"
        assert rows[0]["autoplay_no_double"] == "1"
        assert rows[0]["deferred_turns"] == "1"
        for forbidden in ("hand", "cookie", "authorization", "private_key"):
            assert forbidden not in rows[0]

        # Soft archive clears UI snapshot while retaining rows in SQLite for audit.
        store.clear_all()
        assert store.snapshot()["total"]["games"] == 0
        store.finish_session("sess-1")
    finally:
        store.close()

    conn = sqlite3.connect(str(db_path))
    try:
        archived_count = conn.execute("SELECT COUNT(*) FROM matches WHERE archived = 1").fetchone()[0]
        assert archived_count == 2
        ended_at = conn.execute(
            "SELECT ended_at FROM sessions WHERE session_id = 'sess-1'"
        ).fetchone()[0]
        assert ended_at is not None and len(ended_at) > 0
    finally:
        conn.close()


_QAPP_KEEPALIVE = None


def _ensure_qapp():
    global _QAPP_KEEPALIVE
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    if app is None:
        _QAPP_KEEPALIVE = QApplication([])
        app = _QAPP_KEEPALIVE
    return app


def test_controller_with_sqlite_store_tracks_telemetry_exports_csv_and_closes(tmp_path: Path) -> None:
    app = _ensure_qapp()
    vm = GuanceViewModel()
    db_path = tmp_path / "data" / "guance.db"
    store = SqliteWinStatsStore(db_path)
    controller = GuanceController(
        vm,
        paths=_controller_paths(tmp_path),
        win_stats_store=store,
        session_id="ctrl-sess-1",
    )
    controller._active_catalog_id = "danks-v3-phase2-s1-u000150"
    try:
        active = {
            "session_id": "ctrl-sess-1", "game_id": "g1", "state_version": 1,
            "phase": "active", "level": 2, "my_seat": 0, "seat_confirmed": True,
            "first_seat": 0, "current_seat": 0, "hand": [0x12, 0x22], "remaining": [2, 5, 4, 6],
            "history": [], "finish_ranks_by_seat": [-1, -1, -1, -1],
            "card_counter": [], "counter_unseen_total": 15,
        }
        controller._handle_update(
            EngineUpdate(
                kind="state", message="start",
                data={"phase": "active", "game_id": "g1", "my_seat": 0, "table": active},
            )
        )
        # Simulate a ready turn advice (v10) and a deferred turn (v12), then match end.
        obs_ready = CanonicalPublicGameView(
            session_id="ctrl-sess-1", game_id="g1", state_version=10,
            my_seat=0, current_seat=0, first_seat=0, partner_seat=2,
            level=2, trick=3, hand=(0x12, 0x22),
            remaining=(2, 5, 4, 6), free_lead=True,
        )
        obs_deferred = CanonicalPublicGameView(
            session_id="ctrl-sess-1", game_id="g1", state_version=12,
            my_seat=0, current_seat=0, first_seat=0, partner_seat=2,
            level=2, trick=4, hand=(0x12,),
            remaining=(1, 4, 3, 5), free_lead=True,
        )
        controller._latest_model_observation = obs_ready
        controller._active_advice_key = obs_ready.key
        controller._on_advice(
            CanonicalAdviceResult(
                session_id="ctrl-sess-1", game_id="g1", state_version=10,
                request_id="req-10",
                candidates=(
                    AdviceCandidate(
                        cards=(0x12, 0x22), kind="play", label="对2",
                        score=0.95, score_kind="logit", rank=1,
                    ),
                ),
                elapsed_ms=145.0, status="ready",
                provider="danks_v3", model_version="v12-p2", score_kind="logit",
            )
        )
        controller._record_advice_deferred(obs_deferred)

        ended = {
            "session_id": "ctrl-sess-1", "game_id": "g1", "state_version": 20,
            "phase": "settled", "level": 2, "my_seat": 0, "seat_confirmed": True,
            "first_seat": 0, "current_seat": -1, "hand": [], "remaining": [0, 3, 0, 4],
            "history": [], "finish_ranks_by_seat": [1, 3, 2, 4],
            "card_counter": [], "counter_unseen_total": 7,
        }
        controller._handle_update(
            EngineUpdate(
                kind="state", message="settlement",
                data={"phase": "settled", "game_id": "g1", "my_seat": 0, "table": ended},
            )
        )
        app.processEvents()

        assert vm.winStats["total"]["games"] == 1
        assert vm.winStats["telemetry"]["decisions"] == 2
        assert vm.winStats["telemetry"]["deferred"] == 1
        assert vm.winStats["telemetry"]["p50_ms"] == 145.0
        assert vm.winStats["by_level"][0]["level"] == 2

        vm.request_export_win_stats()
        app.processEvents()
        exported_files = list((tmp_path / "exports").glob("win-stats-*.csv"))
        assert len(exported_files) == 1
        assert "已导出" in vm.winStatsExportFeedback
    finally:
        controller.close()

    # Verify session closed cleanly in SQLite and match captured deferred_turns and started_at.
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT deferred_turns, model_id, started_at FROM matches WHERE game_id = 'g1'"
        ).fetchone()
        assert row[0] == 1 and row[1] == "danks-v3-phase2-s1-u000150"
        assert row[2] is not None and len(row[2]) > 0
        ended_at = conn.execute(
            "SELECT ended_at FROM sessions WHERE session_id = 'ctrl-sess-1'"
        ).fetchone()[0]
        assert ended_at is not None
    finally:
        conn.close()


def test_controller_record_autoplay_event_updates_telemetry_and_strips_private_keys(tmp_path: Path) -> None:
    _ensure_qapp()
    paths = _controller_paths(tmp_path)
    db_path = tmp_path / "data" / "guance.db"
    store = SqliteWinStatsStore(db_path)
    vm = GuanceViewModel()
    controller = GuanceController(vm, paths=paths, session_id="ap-log-1", win_stats_store=store)
    try:
        controller._record_turn_telemetry(
            session_id="ap-log-1", game_id="g1", state_version=15,
            trick=2, hand_size=14, advice_status="ready", top1_kind="pass", elapsed_ms=18.0,
        )
        controller.record_autoplay_event(
            "autoplay_action",
            {
                "kind": "pass", "layout": "forced_pass", "ok": True,
                "session_id": "ap-log-1", "game_id": "g1", "state_version": 15,
                "cards": [0x12, 0x22], "cookie": "SECRET_COOKIE",
            },
        )
        controller.record_autoplay_event(
            "autoplay_paused",
            {
                "reason": "ack_timeout", "session_id": "ap-log-1",
                "game_id": "g1", "state_version": 15, "authorization": "Bearer SECRET",
            },
        )
        controller.record_autoplay_event(
            "autoplay_turn_wait",
            {
                "reason": "hand:inconsistent_hand", "layout": "follow",
                "session_id": "ap-log-1", "game_id": "g1", "state_version": 15,
                "visible_cards": 2, "expected_cards": 3, "width": 1280, "height": 720,
                "faces": ["H2", "S3"],
            },
        )
    finally:
        controller.close()

    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT autoplay_action, autoplay_pause_reason FROM turn_telemetry "
            "WHERE session_id = 'ap-log-1' AND game_id = 'g1' AND state_version = 15"
        ).fetchone()
        assert row == ("pass", "ack_timeout")
    finally:
        conn.close()

    log_text = (tmp_path / "logs" / "guance.jsonl").read_text(encoding="utf-8")
    assert '"event": "autoplay_action"' in log_text
    assert '"event": "autoplay_paused"' in log_text
    assert '"layout": "forced_pass"' in log_text
    assert '"reason": "ack_timeout"' in log_text
    assert '"event": "autoplay_turn_wait"' in log_text
    assert '"visible_cards": 2' in log_text
    assert '"expected_cards": 3' in log_text
    assert "SECRET_COOKIE" not in log_text
    assert "Bearer SECRET" not in log_text
    assert '"cards"' not in log_text
    assert '"faces"' not in log_text


def test_create_live_controller_provisions_sqlite_db(tmp_path: Path) -> None:
    from guance.bootstrap import create_live_controller

    _ensure_qapp()
    paths = _controller_paths(tmp_path)
    controller = create_live_controller(GuanceViewModel(), paths)
    try:
        assert (tmp_path / "data" / "guance.db").is_file()
        assert not (tmp_path / "win_stats.json").exists()
    finally:
        controller.close()


def test_sqlite_store_backfills_double_loss_ranks_and_started_at_without_double_counting(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "guance.db"
    store = SqliteWinStatsStore(db_path)
    try:
        ended_double_loss = {
            "session_id": "sess-dl", "game_id": "g-dl", "phase": "ended",
            "level": 3, "my_seat": 1, "finish_ranks_by_seat": [1, -1, 2, -1],
        }
        settled_double_loss = {
            **ended_double_loss, "phase": "settled", "finish_ranks_by_seat": [1, 3, 2, 4],
        }
        first = store.record_from_table(
            ended_double_loss,
            started_at="2026-11-30T00:00:00+00:00",
            model_id="danks-v3-phase2-s1-u000150",
            autoplay_used=True,
        )
        dup = store.record_from_table(
            settled_double_loss,
            started_at="2026-11-30T00:00:00+00:00",
            model_id="danks-v3-phase2-s1-u000150",
            autoplay_used=True,
        )
        assert first is not None and first.tier == "double_loss"
        assert first.my_rank == -1 and first.partner_rank == -1
        assert dup is None
        snap = store.snapshot(current_model_id="danks-v3-phase2-s1-u000150")
        assert snap["total"]["games"] == 1
        assert snap["session"]["games"] == 1
        assert snap["total"]["double_losses"] == 1
    finally:
        store.close()

    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT started_at, my_rank, partner_rank, tier FROM matches WHERE game_id = 'g-dl'"
        ).fetchone()
        assert row == ("2026-11-30T00:00:00+00:00", 3, 4, "double_loss")
    finally:
        conn.close()


def test_sqlite_store_sql_aggregation_scales_past_5000_matches_and_matches_domain_oracle(
    tmp_path: Path,
) -> None:
    from guance.domain.win_stats import MatchRecord, build_win_stats_snapshot

    db_path = tmp_path / "data" / "guance.db"
    store = SqliteWinStatsStore(db_path)
    try:
        # 1. Exact parity against pure domain oracle across mixed models, levels, and streaks.
        samples = [
            ("g1", "model-a", 2, True, 3, "double_win", True),
            ("g2", "model-a", 5, False, -2, "single_loss", False),
            ("g3", "model-b", 2, True, 2, "single_win", True),
            ("g4", "model-a", 5, True, 1, "narrow_win", True),
            ("g5", "model-a", 2, True, 3, "double_win", True),
            ("g6", "model-b", 14, False, -3, "double_loss", False),
        ]
        oracle_records: list[MatchRecord] = []
        for gid, mid, lvl, won, delta, tier, ap in samples:
            rec = MatchRecord(
                session_id="s-parity", game_id=gid, recorded_at="2026-11-30T00:00:00+00:00",
                model_id=mid, model_version="v1", level=lvl, won=won,
                grade_delta=delta, tier=tier, my_rank=1 if won else 3,
                partner_rank=2 if won else 4, autoplay_used=ap,
            )
            assert store.record(rec) is True
            oracle_records.append(rec)

        oracle = build_win_stats_snapshot(
            oracle_records, oracle_records, current_model_id="model-a"
        )
        got = store.snapshot(current_model_id="model-a")
        for key in (
            "session", "total", "current_model", "current_model_id",
            "by_model", "recent", "session_games", "total_games",
            "last_result", "quick_summary",
        ):
            assert got[key] == oracle[key], f"mismatch on key {key}"

        # 2. Bulk insert 5,050 additional matches to verify zero 5,000-row truncation.
        bulk_rows = [
            (
                "s-bulk", f"bulk-{i:05d}", "2026-11-30T00:00:00+00:00",
                "model-a", "v1", 2 + (i % 13), 1 if (i % 2 == 0) else 0,
                3 if (i % 2 == 0) else -1,
                "double_win" if (i % 2 == 0) else "narrow_loss",
                1 if (i % 2 == 0) else 3, 2 if (i % 2 == 0) else 4,
                "autoplay", 1,
            )
            for i in range(5050)
        ]
        with store._db.lock:
            store._db.conn.executemany(
                """
                INSERT INTO matches (
                    session_id, game_id, ended_at, model_id, model_version,
                    level, won, grade_delta, tier, my_rank, partner_rank,
                    play_mode, autoplay_used
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                bulk_rows,
            )
            store._db.conn.commit()
        scaled = store.snapshot(current_model_id="model-a")
        assert scaled["total"]["games"] == 5056
        assert scaled["total_games"] == 5056
        assert len(scaled["recent"]) == 12
        assert scaled["current_model"]["games"] == 5054
    finally:
        store.close()


def test_sqlite_v1_to_v2_migration_and_double_flags_persistence(tmp_path: Path) -> None:
    """Existing v1 databases migrate idempotently without losing rows and persist doubling flags."""
    db_path = tmp_path / "data" / "legacy_v1.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, ended_at TEXT,
                app_version TEXT NOT NULL DEFAULT '', screen_info TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL, game_id TEXT NOT NULL, started_at TEXT,
                ended_at TEXT NOT NULL, model_id TEXT NOT NULL DEFAULT 'unknown',
                model_version TEXT NOT NULL DEFAULT '', model_sha256 TEXT NOT NULL DEFAULT '',
                level INTEGER NOT NULL DEFAULT 0, room_tag TEXT NOT NULL DEFAULT '',
                won INTEGER NOT NULL, grade_delta INTEGER NOT NULL, tier TEXT NOT NULL,
                my_seat INTEGER NOT NULL DEFAULT -1, my_rank INTEGER NOT NULL DEFAULT -1,
                partner_rank INTEGER NOT NULL DEFAULT -1, play_mode TEXT NOT NULL DEFAULT 'assisted',
                autoplay_used INTEGER NOT NULL DEFAULT 0, autoplay_plays INTEGER NOT NULL DEFAULT 0,
                autoplay_passes INTEGER NOT NULL DEFAULT 0, autoplay_no_double INTEGER NOT NULL DEFAULT 0,
                autoplay_pauses INTEGER NOT NULL DEFAULT 0, deferred_turns INTEGER NOT NULL DEFAULT 0,
                episode_id TEXT NOT NULL DEFAULT '', capture_rel_path TEXT NOT NULL DEFAULT '',
                archived INTEGER NOT NULL DEFAULT 0, UNIQUE(session_id, game_id)
            );
            CREATE TABLE turn_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                game_id TEXT NOT NULL, state_version INTEGER NOT NULL, recorded_at TEXT NOT NULL,
                trick INTEGER NOT NULL DEFAULT 0, is_free_lead INTEGER NOT NULL DEFAULT 0,
                hand_size INTEGER NOT NULL DEFAULT 0, model_id TEXT NOT NULL DEFAULT '',
                advice_status TEXT NOT NULL, defer_code TEXT NOT NULL DEFAULT '',
                top1_kind TEXT NOT NULL DEFAULT '', top1_score REAL, elapsed_ms REAL,
                autoplay_action TEXT NOT NULL DEFAULT '', autoplay_pause_reason TEXT NOT NULL DEFAULT '',
                UNIQUE(session_id, game_id, state_version)
            );
            INSERT INTO matches (
                session_id, game_id, ended_at, model_id, level, won, grade_delta, tier,
                autoplay_used, autoplay_no_double
            ) VALUES (
                'old-s', 'old-g1', '2026-12-01T00:00:00+00:00', 'u000331', 2, 1, 3, 'double_win', 1, 1
            );
            PRAGMA user_version = 1;
            """
        )
        raw.commit()
    finally:
        raw.close()

    # Open through SqliteWinStatsStore -> triggers automatic v1 -> v2 -> v3 migration.
    app = _ensure_qapp()
    vm = GuanceViewModel()
    store = SqliteWinStatsStore(db_path)
    controller = GuanceController(
        vm,
        paths=_controller_paths(tmp_path),
        win_stats_store=store,
        session_id="dbl-sess",
    )
    controller._active_catalog_id = "u000331"
    try:
        assert store._db.schema_version() == SCHEMA_VERSION

        # Simulate live 2x doubled win via controller autoplay_double_decision + settled table.
        controller.record_autoplay_event(
            "autoplay_double_decision",
            {
                "session_id": "dbl-sess",
                "game_id": "g-dbl-1",
                "double_mode": "selective_2x",
                "double_decision": "double_2x",
                "double_reason": "score>=7.30",
                "opening_strength": 7.45,
                "clicked_double": True,
            },
        )
        controller._handle_update(
            EngineUpdate(
                kind="state",
                message="settlement",
                data={
                    "phase": "settled",
                    "game_id": "g-dbl-1",
                    "my_seat": 0,
                    "table": {
                        "session_id": "dbl-sess", "game_id": "g-dbl-1", "state_version": 20,
                        "phase": "settled", "level": 3, "my_seat": 0, "seat_confirmed": True,
                        "finish_ranks_by_seat": [1, 3, 2, 4],
                    },
                },
            )
        )

        # Simulate dry-run would-double loss.
        controller.record_autoplay_event(
            "autoplay_double_decision",
            {
                "session_id": "dbl-sess",
                "game_id": "g-dry-2",
                "double_mode": "selective_2x_dry_run",
                "double_decision": "dry_run_would_double",
                "double_reason": "score>=7.30",
                "opening_strength": 8.10,
                "clicked_double": False,
            },
        )
        controller._handle_update(
            EngineUpdate(
                kind="state",
                message="settlement",
                data={
                    "phase": "settled",
                    "game_id": "g-dry-2",
                    "my_seat": 0,
                    "table": {
                        "session_id": "dbl-sess", "game_id": "g-dry-2", "state_version": 25,
                        "phase": "settled", "level": 5, "my_seat": 0, "seat_confirmed": True,
                        "finish_ranks_by_seat": [3, 1, 4, 2],
                    },
                },
            )
        )
        app.processEvents()

        snap = store.snapshot(current_model_id="u000331")
        assert snap["total"]["games"] == 3  # old-g1 preserved + 2 new games
        assert snap["double_stats"]["doubled"]["games"] == 1
        assert snap["double_stats"]["doubled"]["wins"] == 1
        assert snap["double_stats"]["dry_run_would_double"]["games"] == 1
        assert snap["double_stats"]["dry_run_would_double"]["double_losses"] == 1
        assert "2×加倍 1 局" in snap["double_stats"]["summary_text"]
        assert "干跑应加倍 1 局" in snap["double_stats"]["summary_text"]

        by_gid = {row["game_id"]: row for row in snap["recent_matches"]}
        assert by_gid["old-g1"]["doubled"] is False and by_gid["old-g1"]["opening_strength"] is None
        assert by_gid["g-dbl-1"]["doubled"] is True
        assert by_gid["g-dbl-1"]["autoplay_double"] == 1
        assert by_gid["g-dbl-1"]["double_mode"] == "selective_2x"
        assert by_gid["g-dbl-1"]["double_decision"] == "double_2x"
        assert by_gid["g-dbl-1"]["double_reason"] == "score>=7.30"
        assert by_gid["g-dbl-1"]["opening_strength"] == 7.45
        assert by_gid["g-dry-2"]["doubled"] is False
        assert by_gid["g-dry-2"]["double_decision"] == "dry_run_would_double"
        assert by_gid["g-dry-2"]["opening_strength"] == 8.1

        # CSV export includes all 5 doubling columns.
        csv_path = store.export_csv(tmp_path / "exports" / "v2_stats.csv")
        csv_rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8-sig").splitlines()))
        csv_by_gid = {r["game_id"]: r for r in csv_rows}
        assert csv_by_gid["g-dbl-1"]["autoplay_double"] == "1"
        assert csv_by_gid["g-dbl-1"]["double_decision"] == "double_2x"
        assert csv_by_gid["g-dbl-1"]["opening_strength"] == "7.45"
        assert csv_by_gid["g-dry-2"]["double_decision"] == "dry_run_would_double"
    finally:
        controller.close()
        store.close()


def test_sqlite_v2_to_v3_migration_room_filtering_beans_and_autoplay_reconciliation(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "v2_upgrade.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY, started_at TEXT NOT NULL,
                app_version TEXT NOT NULL DEFAULT '', screen_info TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL, game_id TEXT NOT NULL,
                started_at TEXT, ended_at TEXT NOT NULL,
                model_id TEXT NOT NULL DEFAULT 'unknown', model_version TEXT NOT NULL DEFAULT '',
                level INTEGER NOT NULL DEFAULT 2, won INTEGER NOT NULL,
                grade_delta INTEGER NOT NULL, tier TEXT NOT NULL,
                my_seat INTEGER NOT NULL DEFAULT -1, my_rank INTEGER NOT NULL DEFAULT -1,
                partner_rank INTEGER NOT NULL DEFAULT -1, play_mode TEXT NOT NULL DEFAULT 'assisted',
                autoplay_used INTEGER NOT NULL DEFAULT 0, autoplay_plays INTEGER NOT NULL DEFAULT 0,
                autoplay_passes INTEGER NOT NULL DEFAULT 0, autoplay_no_double INTEGER NOT NULL DEFAULT 0,
                autoplay_double INTEGER NOT NULL DEFAULT 0, double_mode TEXT NOT NULL DEFAULT '',
                double_decision TEXT NOT NULL DEFAULT '', double_reason TEXT NOT NULL DEFAULT '',
                opening_strength REAL, autoplay_pauses INTEGER NOT NULL DEFAULT 0,
                deferred_turns INTEGER NOT NULL DEFAULT 0, total_actions INTEGER NOT NULL DEFAULT 0,
                total_tricks INTEGER NOT NULL DEFAULT 0, archived INTEGER NOT NULL DEFAULT 0,
                UNIQUE(session_id, game_id)
            );
            CREATE TABLE turn_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL, game_id TEXT NOT NULL,
                state_version INTEGER NOT NULL, recorded_at TEXT NOT NULL,
                trick INTEGER NOT NULL DEFAULT 0, is_free_lead INTEGER NOT NULL DEFAULT 0,
                hand_size INTEGER NOT NULL DEFAULT 0, model_id TEXT NOT NULL DEFAULT '',
                advice_status TEXT NOT NULL, defer_code TEXT NOT NULL DEFAULT '',
                top1_kind TEXT NOT NULL DEFAULT '', top1_score REAL, elapsed_ms REAL,
                autoplay_action TEXT NOT NULL DEFAULT '', autoplay_pause_reason TEXT NOT NULL DEFAULT '',
                UNIQUE(session_id, game_id, state_version)
            );
            INSERT INTO matches (
                session_id, game_id, ended_at, model_id, level, won, grade_delta, tier, autoplay_used
            ) VALUES (
                'legacy-s', 'legacy-unknown', '2026-11-30T10:00:00+00:00', 'u000150', 2, 0, -2, 'single_loss', 1
            );
            PRAGMA user_version = 2;
            """
        )
        raw.commit()
    finally:
        raw.close()

    store = SqliteWinStatsStore(db_path)
    try:
        assert store._db.schema_version() == SCHEMA_VERSION
        # Ended match arrives first with autoplay_plays=1 (final play telemetry arrives right after).
        ended_mid = {
            "session_id": "s-v3",
            "game_id": "g-mid-1",
            "phase": "ended",
            "level": 5,
            "my_seat": 0,
            "first_seat": 3,
            "finish_ranks_by_seat": [1, -1, 2, -1],
            "room_ticket": 600,
            "room_base_score": 4000,
            "room_cap": 70000,
            "room_tag": "classic_middle",
            "hosted_actions_by_seat": [0, 0, 0, 2],
            "bombs_by_seat": [2, 1, 0, 0],
        }
        rec = store.record_from_table(
            ended_mid,
            model_id="hco-50",
            autoplay_used=True,
            autoplay_plays=1,
            episode_id="ep-mid-1",
            capture_rel_path="20261206-100000-abc/frames.jsonl",
            strategy_snapshot='{"double_threshold":7.3}',
        )
        assert rec is not None
        # Two play telemetry rows arrive; the second arrives AFTER ended -> must reconcile autoplay_plays to 2.
        store.record_turn_telemetry(
            session_id="s-v3", game_id="g-mid-1", state_version=10,
            advice_status="ready", autoplay_action="play",
        )
        store.record_turn_telemetry(
            session_id="s-v3", game_id="g-mid-1", state_version=12,
            advice_status="ready", autoplay_action="play",
        )
        # Now 3008 settled arrives with pure numeric economics -> backfills in place without losing autoplay_plays=2.
        settled_mid = {
            **ended_mid,
            "phase": "settled",
            "finish_ranks_by_seat": [1, 3, 2, 4],
            "settlement_metrics": {
                "base_score": 4000,
                "grade_multiplier": 4,
                "seat_double_multipliers": [2, 1, 1, 1],
                "seat_bean_deltas": [32000, -32000, 32000, -32000],
                "seat_settlement_flags": [1, 1, 1, 1],
                "table_multiplier": 8.0,
                "double_factor": 2.0,
                "server_duration_s": 142,
            },
        }
        dup = store.record_from_table(
            settled_mid,
            model_id="hco-50",
            autoplay_used=True,
            autoplay_plays=1,
        )
        assert dup is None

        # Add a classic_entry loss.
        store.record_from_table(
            {
                "session_id": "s-v3",
                "game_id": "g-entry-1",
                "phase": "settled",
                "level": 2,
                "my_seat": 1,
                "first_seat": 1,
                "finish_ranks_by_seat": [1, 3, 2, 4],
                "room_ticket": 100,
                "room_base_score": 1000,
                "room_cap": 20000,
                "room_tag": "classic_entry",
                "settlement_metrics": {
                    "base_score": 1000,
                    "grade_multiplier": 4,
                    "seat_double_multipliers": [1, 1, 1, 1],
                    "seat_bean_deltas": [4000, -4000, 4000, -4000],
                    "seat_settlement_flags": [1, 1, 1, 1],
                    "table_multiplier": 4.0,
                    "double_factor": 1.0,
                    "server_duration_s": 95,
                },
            },
            model_id="u000331",
            autoplay_used=True,
            autoplay_plays=4,
        )

        snap_all = store.snapshot()
        assert snap_all["total"]["games"] == 3
        assert snap_all["beans_summary"]["tracked_games"] == 2
        assert snap_all["beans_summary"]["beans_gross"] == 32000 - 4000
        assert snap_all["beans_summary"]["beans_net"] == (32000 - 600) + (-4000 - 100)
        assert snap_all["beans_summary"]["hosted_games"] == 1
        assert snap_all["beans_summary"]["opp_hosted_games"] == 1
        assert {r["room_tag"] for r in snap_all["by_room"]} == {
            "classic_entry", "classic_middle", "unknown",
        }

        snap_mid = store.snapshot(room_filter="classic_middle")
        assert snap_mid["active_room_filter"] == "classic_middle"
        assert snap_mid["total"]["games"] == 1
        assert snap_mid["beans_summary"]["beans_net"] == 31400
        mid_row = snap_mid["recent_matches"][0]
        assert mid_row["game_id"] == "g-mid-1"
        assert mid_row["autoplay_plays"] == 2  # reconciled!
        assert mid_row["net_bean_delta"] == 31400
        assert mid_row["first_seat_rel"] == "right"
        assert mid_row["any_hosted"] is True
        assert mid_row["my_team_bombs"] == 2
        assert mid_row["opp_team_bombs"] == 1
        assert mid_row["episode_id"] == "ep-mid-1"
        assert mid_row["capture_rel_path"] == "20261206-100000-abc/frames.jsonl"

        snap_unk = store.snapshot(room_filter="unknown")
        assert snap_unk["total"]["games"] == 1
        assert snap_unk["recent_matches"][0]["game_id"] == "legacy-unknown"

        csv_path = store.export_csv(
            tmp_path / "exports" / "mid_only.csv", room_filter="classic_middle"
        )
        csv_text = csv_path.read_text(encoding="utf-8-sig")
        rows = list(csv.DictReader(csv_text.splitlines()))
        assert len(rows) == 1
        assert rows[0]["room_tag"] == "classic_middle"
        assert rows[0]["net_bean_delta"] == "31400"
        assert rows[0]["finish_ranks"] == "1,3,2,4"
        assert rows[0]["autoplay_plays"] == "2"
        assert "opponent_hand" not in csv_text.lower()
        assert "authorization" not in csv_text.lower()
    finally:
        store.close()


def test_controller_wires_v3_metadata_room_filter_and_screen_info(tmp_path: Path) -> None:
    app = _ensure_qapp()
    vm = GuanceViewModel()
    store = SqliteWinStatsStore(tmp_path / "data" / "ctrl_v3.db")
    controller = GuanceController(
        vm,
        paths=_controller_paths(tmp_path),
        win_stats_store=store,
        session_id="ctrl-v3-sess",
        screen_info='{"w":1920,"h":1080,"dpi_scale":1.25}',
        strategy_metadata_provider=lambda: {
            "double_threshold": 7.3,
            "vendor_sha": "abc123",
        },
    )
    controller._active_catalog_id = "hco-50"
    try:
        screen_row = store._db.conn.execute(
            "SELECT screen_info FROM sessions WHERE session_id = ?", ("ctrl-v3-sess",)
        ).fetchone()
        assert screen_row is not None and "1920" in str(screen_row[0])

        for gid, r_tag, ticket, base, cap, delta in (
            ("g-e", "classic_entry", 100, 1000, 20000, 2000),
            ("g-m", "classic_middle", 600, 4000, 70000, -8000),
        ):
            controller._handle_update(
                EngineUpdate(
                    kind="state",
                    message="settlement",
                    data={
                        "phase": "settled",
                        "game_id": gid,
                        "my_seat": 0,
                        "table": {
                            "session_id": "ctrl-v3-sess",
                            "game_id": gid,
                            "state_version": 15,
                            "phase": "settled",
                            "level": 2,
                            "my_seat": 0,
                            "seat_confirmed": True,
                            "first_seat": 0,
                            "finish_ranks_by_seat": [1, 3, 2, 4] if delta > 0 else [3, 1, 4, 2],
                            "room_ticket": ticket,
                            "room_base_score": base,
                            "room_cap": cap,
                            "room_tag": r_tag,
                            "settlement_metrics": {
                                "base_score": base,
                                "grade_multiplier": 2,
                                "seat_double_multipliers": [1, 1, 1, 1],
                                "seat_bean_deltas": [delta, -delta, delta, -delta],
                                "seat_settlement_flags": [1, 1, 1, 1],
                                "table_multiplier": 2.0,
                                "double_factor": 1.0,
                                "server_duration_s": 88,
                            },
                        },
                    },
                )
            )
        app.processEvents()
        assert vm.winStats["total"]["games"] == 2
        assert vm.winStats["active_room_filter"] == ""
        strat_row = store._db.conn.execute(
            "SELECT strategy_snapshot FROM matches WHERE game_id = ?", ("g-m",)
        ).fetchone()
        assert strat_row is not None and "double_threshold" in str(strat_row[0])

        vm.request_win_stats_room_filter("classic_middle")
        app.processEvents()
        assert vm.winStats["active_room_filter"] == "classic_middle"
        assert vm.winStats["total"]["games"] == 1
        assert vm.winStats["beans_summary"]["beans_net"] == -8600

        vm.request_win_stats_room_filter("")
        app.processEvents()
        assert vm.winStats["active_room_filter"] == ""
        assert vm.winStats["total"]["games"] == 2
    finally:
        controller.close()
        store.close()


def test_backfill_match_metadata_script_upgrades_reconciles_and_is_idempotent(
    tmp_path: Path,
) -> None:
    import base64
    import importlib.util
    import struct
    from guance.domain.cards import full_deck

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "backfill_match_metadata.py"
    spec = importlib.util.spec_from_file_location("backfill_match_metadata", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Minimal protobuf helpers matching live wire format.
    def _v(val: int) -> bytes:
        out = bytearray()
        while val >= 128:
            out.append((val & 127) | 128)
            val >>= 7
        out.append(val)
        return bytes(out)

    def _f(num: int, wire: int, val: bytes | int) -> bytes:
        out = bytearray(_v(num * 8 + wire))
        if wire == 0:
            out.extend(_v(int(val)))
        elif wire == 1:
            assert isinstance(val, bytes) and len(val) == 8
            out.extend(val)
        else:
            assert isinstance(val, bytes)
            out.extend(_v(len(val)))
            out.extend(val)
        return bytes(out)

    def _rec(cmd: int, var: int, body: bytes) -> bytes:
        env = _f(1, 0, cmd) + _f(3, 2, _f(var, 2, body))
        sub = bytearray()
        sub.extend((16 + len(env)).to_bytes(2, "big"))
        sub.extend((15815).to_bytes(2, "big"))
        sub.extend((2).to_bytes(2, "big"))
        sub.extend(b"\x00" * 8)
        sub.extend((len(env) + 2).to_bytes(4, "big"))
        sub.extend(env)
        return bytes(sub)

    def _agg(recs: list[bytes]) -> bytes:
        body = len(recs).to_bytes(2, "big") + b"".join(recs)
        agg_body = (len(body) + 2).to_bytes(2, "big") + body
        raw = bytearray(24 + len(agg_body))
        raw[8:10] = b"\xff\xfd"
        raw[24:] = agg_body
        raw[0:2] = len(raw).to_bytes(2, "big")
        return bytes(raw)

    # 1. Build synthetic v2 DB with 1 settled game and off-by-1 autoplay_plays.
    db_path = tmp_path / "data" / "guance.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY, started_at TEXT NOT NULL,
                app_version TEXT NOT NULL DEFAULT '', screen_info TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL, game_id TEXT NOT NULL,
                started_at TEXT, ended_at TEXT NOT NULL,
                model_id TEXT NOT NULL DEFAULT 'unknown', model_version TEXT NOT NULL DEFAULT '',
                level INTEGER NOT NULL DEFAULT 2, won INTEGER NOT NULL,
                grade_delta INTEGER NOT NULL, tier TEXT NOT NULL,
                my_seat INTEGER NOT NULL DEFAULT -1, my_rank INTEGER NOT NULL DEFAULT -1,
                partner_rank INTEGER NOT NULL DEFAULT -1, play_mode TEXT NOT NULL DEFAULT 'assisted',
                autoplay_used INTEGER NOT NULL DEFAULT 0, autoplay_plays INTEGER NOT NULL DEFAULT 0,
                autoplay_passes INTEGER NOT NULL DEFAULT 0, autoplay_no_double INTEGER NOT NULL DEFAULT 0,
                autoplay_double INTEGER NOT NULL DEFAULT 0, double_mode TEXT NOT NULL DEFAULT '',
                double_decision TEXT NOT NULL DEFAULT '', double_reason TEXT NOT NULL DEFAULT '',
                opening_strength REAL, autoplay_pauses INTEGER NOT NULL DEFAULT 0,
                deferred_turns INTEGER NOT NULL DEFAULT 0, total_actions INTEGER NOT NULL DEFAULT 0,
                total_tricks INTEGER NOT NULL DEFAULT 0, archived INTEGER NOT NULL DEFAULT 0,
                UNIQUE(session_id, game_id)
            );
            CREATE TABLE turn_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL, game_id TEXT NOT NULL,
                state_version INTEGER NOT NULL, recorded_at TEXT NOT NULL,
                trick INTEGER NOT NULL DEFAULT 0, is_free_lead INTEGER NOT NULL DEFAULT 0,
                hand_size INTEGER NOT NULL DEFAULT 0, model_id TEXT NOT NULL DEFAULT '',
                advice_status TEXT NOT NULL, defer_code TEXT NOT NULL DEFAULT '',
                top1_kind TEXT NOT NULL DEFAULT '', top1_score REAL, elapsed_ms REAL,
                autoplay_action TEXT NOT NULL DEFAULT '', autoplay_pause_reason TEXT NOT NULL DEFAULT '',
                UNIQUE(session_id, game_id, state_version)
            );
            INSERT INTO matches (
                session_id, game_id, started_at, ended_at, model_id, level, won, grade_delta,
                tier, my_seat, my_rank, partner_rank, autoplay_used, autoplay_plays
            ) VALUES (
                '20261206-120000-test', 'game-0001', '2026-12-06T04:00:00+00:00',
                '2026-12-06T04:02:00+00:00', 'hco-50', 5, 1, 3, 'double_win', 0, 1, 2, 1, 1
            );
            INSERT INTO turn_telemetry (
                session_id, game_id, state_version, recorded_at, advice_status, autoplay_action
            ) VALUES
                ('20261206-120000-test', 'game-0001', 1, '2026-12-06T04:00:30+00:00', 'ready', 'play'),
                ('20261206-120000-test', 'game-0001', 2, '2026-12-06T04:01:59+00:00', 'ready', 'play');
            PRAGMA user_version = 2;
            """
        )
        raw.commit()
    finally:
        raw.close()

    # 2. Build matching synthetic capture frames.jsonl + manifest.
    captures_dir = tmp_path / "debug" / "captures"
    sess_dir = captures_dir / "20261206-120000-test"
    sess_dir.mkdir(parents=True, exist_ok=True)
    deck = list(full_deck())
    packed_hand = b"".join(_v(c) for c in deck[:27])
    neg = (1 << 64) - 16000
    f3000 = _rec(3000, 1, _f(1, 0, 600) + _f(2, 0, 4000) + _f(3, 0, 70000))
    f3001 = _rec(3001, 2, _f(1, 0, 27) + _f(2, 2, packed_hand) + _f(3, 0, 0) + _f(4, 0, 5))
    f3004 = _rec(3004, 5, _f(1, 0, 0) + _f(2, 0, 20) + _f(3, 0, 2) + _f(4, 0, 35))
    f3008 = _rec(
        3008,
        9,
        _f(2, 0, 4000)
        + _f(3, 2, b"\x01\x03\x02\x04")
        + _f(8, 0, 4)
        + _f(10, 2, b"\x02\x01\x01\x01")
        + _f(11, 2, b"".join(_v(x) for x in (16000, neg, 16000, neg)))
        + _f(12, 2, b"\x01\x01\x01\x01")
        + _f(15, 2, _f(8, 0, 120))
        + _f(17, 2, _f(1, 1, struct.pack("<d", 8.0)) + _f(2, 1, struct.pack("<d", 2.0))),
    )
    from datetime import datetime, timezone
    from guance.infrastructure.protocol.live import GAME_HOST

    ts_start = datetime(2026, 12, 6, 4, 0, 1, tzinfo=timezone.utc).timestamp()
    ts_end = datetime(2026, 12, 6, 4, 2, 0, tzinfo=timezone.utc).timestamp()
    frames = [
        {"host": GAME_HOST, "direction": "server", "received_at": ts_start, "sequence": 1,
         "payload_b64": base64.b64encode(_agg([f3000, f3001, f3004])).decode("ascii")},
        {"host": GAME_HOST, "direction": "server", "received_at": ts_end, "sequence": 2,
         "payload_b64": base64.b64encode(_agg([f3008])).decode("ascii")},
    ]
    (sess_dir / "frames.jsonl").write_text(
        "\n".join(json.dumps(f) for f in frames) + "\n", encoding="utf-8"
    )
    manifests_dir = tmp_path / "training_data" / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    (manifests_dir / "ep_20261206.json").write_text(
        json.dumps({
            "episodes": [{
                "session_id": "20261206-120000-test",
                "game_id": "game-0001",
                "episode_id": "ep-test-0001",
            }]
        }),
        encoding="utf-8",
    )

    # Dry run must leave DB at v2.
    dry = mod.backfill_database(
        db_path=db_path, captures_dir=captures_dir, manifests_dir=manifests_dir,
        dry_run=True, create_backup=False,
    )
    assert dry["schema_version"] == 2
    assert dry["matched_captures"] == 1
    assert dry["updated_rows"] == 1
    assert dry["autoplay_plays_reconciled"] == 1

    # Live run upgrades to v3, creates backup, backfills room/beans/episode/autoplay_plays.
    live = mod.backfill_database(
        db_path=db_path, captures_dir=captures_dir, manifests_dir=manifests_dir,
        dry_run=False, create_backup=True,
    )
    assert live["schema_version"] == SCHEMA_VERSION
    assert live["integrity_check"] == "ok"
    assert live["backup_path"] and Path(live["backup_path"]).is_file()
    assert live["updated_rows"] == 1
    assert live["episode_ids_backfilled"] == 1
    assert live["autoplay_plays_reconciled"] == 1

    store = SqliteWinStatsStore(db_path)
    try:
        snap = store.snapshot(room_filter="classic_middle")
        assert snap["total"]["games"] == 1
        assert snap["beans_summary"]["beans_net"] == 15400
        row = snap["recent_matches"][0]
        assert row["episode_id"] == "ep-test-0001"
        assert row["autoplay_plays"] == 2
    finally:
        store.close()

    # Second run must be strictly idempotent (zero rows changed).
    second = mod.backfill_database(
        db_path=db_path, captures_dir=captures_dir, manifests_dir=manifests_dir,
        dry_run=False, create_backup=False,
    )
    assert second["updated_rows"] == 0
    assert second["episode_ids_backfilled"] == 0
    assert second["autoplay_plays_reconciled"] == 0


def test_sqlite_v3_to_v4_migration_and_device_filter_defaults_to_local(tmp_path: Path) -> None:
    from guance.infrastructure.storage.device import load_or_create_device_identity, save_device_name

    db_path = tmp_path / "data" / "v3_to_v4.db"
    db_path.parent.mkdir(parents=True)
    # Create a real Schema v3 database without v4 device/sync columns or tables.
    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                app_version TEXT NOT NULL DEFAULT '',
                screen_info TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                game_id TEXT NOT NULL,
                started_at TEXT,
                ended_at TEXT NOT NULL,
                model_id TEXT NOT NULL DEFAULT 'unknown',
                model_version TEXT NOT NULL DEFAULT '',
                model_sha256 TEXT NOT NULL DEFAULT '',
                level INTEGER NOT NULL DEFAULT 0,
                room_tag TEXT NOT NULL DEFAULT '',
                room_ticket INTEGER,
                room_base_score INTEGER,
                room_cap INTEGER,
                won INTEGER NOT NULL,
                grade_delta INTEGER NOT NULL,
                tier TEXT NOT NULL,
                my_seat INTEGER NOT NULL DEFAULT -1,
                my_rank INTEGER NOT NULL DEFAULT -1,
                partner_rank INTEGER NOT NULL DEFAULT -1,
                first_seat INTEGER NOT NULL DEFAULT -1,
                first_seat_rel TEXT NOT NULL DEFAULT '',
                finish_ranks TEXT NOT NULL DEFAULT '',
                my_bean_delta INTEGER,
                net_bean_delta INTEGER,
                my_double_mult INTEGER NOT NULL DEFAULT 1,
                table_double_mults TEXT NOT NULL DEFAULT '',
                table_bean_deltas TEXT NOT NULL DEFAULT '',
                table_settle_flags TEXT NOT NULL DEFAULT '',
                grade_multiplier INTEGER,
                table_multiplier REAL,
                double_factor REAL,
                server_duration_s INTEGER,
                play_mode TEXT NOT NULL DEFAULT 'assisted',
                autoplay_used INTEGER NOT NULL DEFAULT 0,
                autoplay_plays INTEGER NOT NULL DEFAULT 0,
                autoplay_passes INTEGER NOT NULL DEFAULT 0,
                autoplay_no_double INTEGER NOT NULL DEFAULT 0,
                autoplay_double INTEGER NOT NULL DEFAULT 0,
                double_mode TEXT NOT NULL DEFAULT '',
                double_decision TEXT NOT NULL DEFAULT '',
                double_reason TEXT NOT NULL DEFAULT '',
                opening_strength REAL,
                autoplay_pauses INTEGER NOT NULL DEFAULT 0,
                deferred_turns INTEGER NOT NULL DEFAULT 0,
                my_hosted_actions INTEGER NOT NULL DEFAULT 0,
                partner_hosted_actions INTEGER NOT NULL DEFAULT 0,
                opp_hosted_actions INTEGER NOT NULL DEFAULT 0,
                my_team_bombs INTEGER NOT NULL DEFAULT 0,
                opp_team_bombs INTEGER NOT NULL DEFAULT 0,
                total_actions INTEGER NOT NULL DEFAULT 0,
                total_tricks INTEGER NOT NULL DEFAULT 0,
                episode_id TEXT NOT NULL DEFAULT '',
                capture_rel_path TEXT NOT NULL DEFAULT '',
                strategy_snapshot TEXT NOT NULL DEFAULT '',
                archived INTEGER NOT NULL DEFAULT 0,
                UNIQUE(session_id, game_id)
            );
            CREATE TABLE turn_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                game_id TEXT NOT NULL,
                state_version INTEGER NOT NULL,
                recorded_at TEXT NOT NULL,
                trick INTEGER NOT NULL DEFAULT 0,
                is_free_lead INTEGER NOT NULL DEFAULT 0,
                hand_size INTEGER NOT NULL DEFAULT 0,
                model_id TEXT NOT NULL DEFAULT '',
                advice_status TEXT NOT NULL,
                defer_code TEXT NOT NULL DEFAULT '',
                top1_kind TEXT NOT NULL DEFAULT '',
                top1_score REAL,
                elapsed_ms REAL,
                autoplay_action TEXT NOT NULL DEFAULT '',
                autoplay_pause_reason TEXT NOT NULL DEFAULT '',
                UNIQUE(session_id, game_id, state_version)
            );
            INSERT INTO matches (
                session_id, game_id, ended_at, model_id, level, room_tag,
                won, grade_delta, tier, my_bean_delta, net_bean_delta
            ) VALUES (
                'desktop-local-1', 'g-local-1', '2026-12-06T10:00:00+00:00',
                'u000020-onnx', 2, 'classic_entry', 1, 3, 'double_win', 12000, 11700
            );
            PRAGMA user_version = 3;
            """
        )
        raw.commit()
    finally:
        raw.close()

    identity = load_or_create_device_identity(tmp_path / "config")
    identity = save_device_name(tmp_path / "config", "主台式机")
    assert len(identity.device_id) == 32
    assert identity.device_name == "主台式机"

    store = SqliteWinStatsStore(
        db_path, device_id=identity.device_id, device_name=identity.device_name
    )
    try:
        assert store.database.schema_version() == SCHEMA_VERSION == 7
        tables = {
            row[0]
            for row in store.database.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert {"data_sync_history", "export_watermarks"} <= tables

        # Existing v3 match was backfilled with local device_id and empty imported_from
        row = store.database.conn.execute(
            "SELECT device_id, device_name, imported_from FROM matches WHERE game_id = 'g-local-1'"
        ).fetchone()
        assert row["device_id"] == identity.device_id
        assert row["device_name"] == "主台式机"
        assert row["imported_from"] == ""

        # Simulate an imported remote match from PC-B
        remote_id = "bbbbbbbb111111112222222233333333"
        store.database.conn.execute(
            """
            INSERT INTO matches (
                session_id, game_id, ended_at, model_id, level, room_tag,
                won, grade_delta, tier, my_bean_delta, net_bean_delta,
                device_id, device_name, imported_from
            ) VALUES (
                'desktop-remote-1', 'g-remote-1', '2026-12-07T09:00:00+00:00',
                'u000050-onnx', 5, 'classic_middle', 0, -2, 'single_loss', -5000, -5600,
                ?, '朋友主机B', ?
            )
            """,
            (remote_id, remote_id),
        )
        store.database.conn.commit()

        # Default snapshot shows ONLY local machine matches!
        snap_local = store.snapshot()
        assert snap_local["active_device_filter"] == "local"
        assert snap_local["total"]["games"] == 1
        assert snap_local["imported_total_games"] == 1
        assert len(snap_local["device_options"]) == 3
        assert [opt["key"] for opt in snap_local["device_options"]] == ["local", "all", remote_id]

        # Switching to 'all' merges both machines cleanly!
        snap_all = store.snapshot(device_filter="all")
        assert snap_all["active_device_filter"] == "all"
        assert snap_all["total"]["games"] == 2
        assert snap_all["beans_summary"]["beans_net"] == 11700 - 5600

        # Filtering by specific remote device shows only remote PC-B
        snap_remote = store.snapshot(device_filter=remote_id)
        assert snap_remote["active_device_filter"] == remote_id
        assert snap_remote["active_device_label"] == "朋友主机B"
        assert snap_remote["total"]["games"] == 1
        assert snap_remote["recent_matches"][0]["is_imported"] is True
        assert snap_remote["recent_matches"][0]["device_name"] == "朋友主机B"

        # CSV export respects device_filter too
        csv_local = store.export_csv(tmp_path / "exports" / "local.csv")
        csv_all = store.export_csv(tmp_path / "exports" / "all.csv", device_filter="all")
        assert len(list(csv.DictReader(csv_local.read_text(encoding="utf-8-sig").splitlines()))) == 1
        assert len(list(csv.DictReader(csv_all.read_text(encoding="utf-8-sig").splitlines()))) == 2
    finally:
        store.close()


def test_sqlite_v4_to_v5_migration_telemetry_details_replay_link_and_model_metadata(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "data" / "v4_to_v5.db"
    db_path.parent.mkdir(parents=True)
    # Seed a realistic Schema v4 DB missing v5 columns and model_metadata table.
    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                app_version TEXT NOT NULL DEFAULT '',
                screen_info TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT '',
                device_id TEXT NOT NULL DEFAULT '',
                device_name TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                game_id TEXT NOT NULL,
                started_at TEXT,
                ended_at TEXT NOT NULL,
                model_id TEXT NOT NULL DEFAULT 'unknown',
                model_version TEXT NOT NULL DEFAULT '',
                model_sha256 TEXT NOT NULL DEFAULT '',
                level INTEGER NOT NULL DEFAULT 0,
                room_tag TEXT NOT NULL DEFAULT '',
                room_ticket INTEGER,
                room_base_score INTEGER,
                room_cap INTEGER,
                won INTEGER NOT NULL,
                grade_delta INTEGER NOT NULL,
                tier TEXT NOT NULL,
                my_seat INTEGER NOT NULL DEFAULT -1,
                my_rank INTEGER NOT NULL DEFAULT -1,
                partner_rank INTEGER NOT NULL DEFAULT -1,
                first_seat INTEGER NOT NULL DEFAULT -1,
                first_seat_rel TEXT NOT NULL DEFAULT '',
                finish_ranks TEXT NOT NULL DEFAULT '',
                my_bean_delta INTEGER,
                net_bean_delta INTEGER,
                my_double_mult INTEGER NOT NULL DEFAULT 1,
                table_double_mults TEXT NOT NULL DEFAULT '',
                table_bean_deltas TEXT NOT NULL DEFAULT '',
                table_settle_flags TEXT NOT NULL DEFAULT '',
                grade_multiplier INTEGER,
                table_multiplier REAL,
                double_factor REAL,
                server_duration_s INTEGER,
                play_mode TEXT NOT NULL DEFAULT 'assisted',
                autoplay_used INTEGER NOT NULL DEFAULT 0,
                autoplay_plays INTEGER NOT NULL DEFAULT 0,
                autoplay_passes INTEGER NOT NULL DEFAULT 0,
                autoplay_no_double INTEGER NOT NULL DEFAULT 0,
                autoplay_double INTEGER NOT NULL DEFAULT 0,
                double_mode TEXT NOT NULL DEFAULT '',
                double_decision TEXT NOT NULL DEFAULT '',
                double_reason TEXT NOT NULL DEFAULT '',
                opening_strength REAL,
                autoplay_pauses INTEGER NOT NULL DEFAULT 0,
                deferred_turns INTEGER NOT NULL DEFAULT 0,
                my_hosted_actions INTEGER NOT NULL DEFAULT 0,
                partner_hosted_actions INTEGER NOT NULL DEFAULT 0,
                opp_hosted_actions INTEGER NOT NULL DEFAULT 0,
                my_team_bombs INTEGER NOT NULL DEFAULT 0,
                opp_team_bombs INTEGER NOT NULL DEFAULT 0,
                total_actions INTEGER NOT NULL DEFAULT 0,
                total_tricks INTEGER NOT NULL DEFAULT 0,
                episode_id TEXT NOT NULL DEFAULT '',
                capture_rel_path TEXT NOT NULL DEFAULT '',
                strategy_snapshot TEXT NOT NULL DEFAULT '',
                device_id TEXT NOT NULL DEFAULT '',
                device_name TEXT NOT NULL DEFAULT '',
                imported_from TEXT NOT NULL DEFAULT '',
                archived INTEGER NOT NULL DEFAULT 0,
                UNIQUE(session_id, game_id)
            );
            CREATE TABLE turn_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                game_id TEXT NOT NULL,
                state_version INTEGER NOT NULL,
                recorded_at TEXT NOT NULL,
                trick INTEGER NOT NULL DEFAULT 0,
                is_free_lead INTEGER NOT NULL DEFAULT 0,
                hand_size INTEGER NOT NULL DEFAULT 0,
                model_id TEXT NOT NULL DEFAULT '',
                advice_status TEXT NOT NULL,
                defer_code TEXT NOT NULL DEFAULT '',
                top1_kind TEXT NOT NULL DEFAULT '',
                top1_score REAL,
                elapsed_ms REAL,
                autoplay_action TEXT NOT NULL DEFAULT '',
                autoplay_pause_reason TEXT NOT NULL DEFAULT '',
                device_id TEXT NOT NULL DEFAULT '',
                UNIQUE(session_id, game_id, state_version)
            );
            CREATE TABLE data_sync_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                direction TEXT NOT NULL,
                bundle_id TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT '',
                source_device_id TEXT NOT NULL DEFAULT '',
                source_name TEXT NOT NULL DEFAULT '',
                archive_name TEXT NOT NULL DEFAULT '',
                archive_sha256 TEXT NOT NULL DEFAULT '',
                recorded_at TEXT NOT NULL,
                summary_json TEXT NOT NULL DEFAULT '{}',
                UNIQUE(direction, bundle_id)
            );
            CREATE TABLE export_watermarks (
                kind TEXT NOT NULL,
                item_key TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                exported_at TEXT NOT NULL,
                bundle_id TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (kind, item_key)
            );
            INSERT INTO matches (
                session_id, game_id, ended_at, model_id, level, won, grade_delta, tier
            ) VALUES (
                'desktop-v4', 'game-0001', '2026-12-12T10:00:00+00:00',
                'danks-v5-v50-r4-iter03-a100-onnx', 5, 1, 2, 'single_win'
            );
            PRAGMA user_version = 4;
            """
        )
        raw.commit()
    finally:
        raw.close()

    store = SqliteWinStatsStore(db_path, device_id="1111222233334444", device_name="测试机")
    try:
        assert store.database.schema_version() == SCHEMA_VERSION == 7
        m_cols = {r[1] for r in store.database.conn.execute("PRAGMA table_info(matches)").fetchall()}
        t_cols = {r[1] for r in store.database.conn.execute("PRAGMA table_info(turn_telemetry)").fetchall()}
        tables = {r[0] for r in store.database.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "replay_rel_path" in m_cols
        assert {"top1_cards", "top1_labels", "top1_top2_gap", "candidates_json"} <= t_cols
        assert "model_metadata" in tables

        assert store.set_match_replay_rel_path("desktop-v4", "game-0001", "desktop-v4/game-0001.json") is True
        # Monotonic: second call must not overwrite already-populated path
        assert store.set_match_replay_rel_path("desktop-v4", "game-0001", "other/path.json") is False
        rel = store.database.conn.execute(
            "SELECT replay_rel_path FROM matches WHERE session_id = 'desktop-v4' AND game_id = 'game-0001'"
        ).fetchone()[0]
        assert rel == "desktop-v4/game-0001.json"

        cand_json = json.dumps([
            {"rank": 1, "kind": "Pair", "cards": [20, 276], "labels": ["S4", "S4"], "score": 2.4},
            {"rank": 2, "kind": "Single", "cards": [20], "labels": ["S4"], "score": 1.8},
        ])
        assert store.record_turn_telemetry(
            session_id="desktop-v4",
            game_id="game-0001",
            state_version=7,
            trick=2,
            is_free_lead=True,
            hand_size=25,
            model_id="danks-v5-v50-r4-iter03-a100-onnx",
            top1_kind="Pair",
            top1_cards="20,276",
            top1_labels="S4 S4",
            top1_score=2.4,
            top1_top2_gap=0.6,
            candidates_json=cand_json,
            elapsed_ms=9.8,
        ) is True
        # Subsequent autoplay action update must preserve v5 candidate details
        assert store.record_turn_telemetry(
            session_id="desktop-v4",
            game_id="game-0001",
            state_version=7,
            autoplay_action="play",
        ) is True
        trow = store.database.conn.execute(
            "SELECT top1_cards, top1_labels, top1_top2_gap, candidates_json, autoplay_action "
            "FROM turn_telemetry WHERE session_id = 'desktop-v4' AND game_id = 'game-0001' AND state_version = 7"
        ).fetchone()
        assert trow["top1_cards"] == "20,276"
        assert trow["top1_labels"] == "S4 S4"
        assert abs(float(trow["top1_top2_gap"]) - 0.6) < 1e-6
        assert json.loads(trow["candidates_json"])[0]["kind"] == "Pair"
        assert trow["autoplay_action"] == "play"

        assert store.upsert_model_metadata(
            model_id="danks-v5-v50-r4-iter03-a100-onnx",
            provider="danks_v5",
            backend="onnx",
            runtime="onnx",
            model_version="danks_v5_schema_v3-v50-r4-iter03",
            encoding_version="danks_v5_schema_v3",
            algorithm="danks-v5-full-action-set",
            architecture="DanKSv5Net-v50",
            artifact_sha256="566091a9" + "0" * 56,
            artifact_bytes=82446153,
        ) is True
        metas = store.list_model_metadata()
        assert len(metas) == 1
        assert metas[0]["provider"] == "danks_v5"
        assert metas[0]["artifact_bytes"] == 82446153
    finally:
        store.close()


def test_sqlite_v5_to_v6_migration_backfills_table_economics_and_persists_pause_detail(
    tmp_path: Path,
) -> None:
    """Opening a Schema v5 DB upgrades to v6, auto-backfills economics, and stores pause_detail."""
    db_path = tmp_path / "data" / "v5_to_v6.db"
    db_path.parent.mkdir(parents=True)
    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                app_version TEXT NOT NULL DEFAULT '',
                screen_info TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT '',
                device_id TEXT NOT NULL DEFAULT '',
                device_name TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                game_id TEXT NOT NULL,
                started_at TEXT,
                ended_at TEXT NOT NULL,
                model_id TEXT NOT NULL DEFAULT 'unknown',
                model_version TEXT NOT NULL DEFAULT '',
                model_sha256 TEXT NOT NULL DEFAULT '',
                level INTEGER NOT NULL DEFAULT 0,
                room_tag TEXT NOT NULL DEFAULT '',
                room_ticket INTEGER,
                room_base_score INTEGER,
                room_cap INTEGER,
                won INTEGER NOT NULL,
                grade_delta INTEGER NOT NULL,
                tier TEXT NOT NULL,
                my_seat INTEGER NOT NULL DEFAULT -1,
                my_rank INTEGER NOT NULL DEFAULT -1,
                partner_rank INTEGER NOT NULL DEFAULT -1,
                first_seat INTEGER NOT NULL DEFAULT -1,
                first_seat_rel TEXT NOT NULL DEFAULT '',
                finish_ranks TEXT NOT NULL DEFAULT '',
                my_bean_delta INTEGER,
                net_bean_delta INTEGER,
                my_double_mult INTEGER NOT NULL DEFAULT 1,
                table_double_mults TEXT NOT NULL DEFAULT '',
                table_bean_deltas TEXT NOT NULL DEFAULT '',
                table_settle_flags TEXT NOT NULL DEFAULT '',
                grade_multiplier INTEGER,
                table_multiplier REAL,
                double_factor REAL,
                server_duration_s INTEGER,
                play_mode TEXT NOT NULL DEFAULT 'assisted',
                autoplay_used INTEGER NOT NULL DEFAULT 0,
                autoplay_plays INTEGER NOT NULL DEFAULT 0,
                autoplay_passes INTEGER NOT NULL DEFAULT 0,
                autoplay_no_double INTEGER NOT NULL DEFAULT 0,
                autoplay_double INTEGER NOT NULL DEFAULT 0,
                double_mode TEXT NOT NULL DEFAULT '',
                double_decision TEXT NOT NULL DEFAULT '',
                double_reason TEXT NOT NULL DEFAULT '',
                opening_strength REAL,
                autoplay_pauses INTEGER NOT NULL DEFAULT 0,
                deferred_turns INTEGER NOT NULL DEFAULT 0,
                my_hosted_actions INTEGER NOT NULL DEFAULT 0,
                partner_hosted_actions INTEGER NOT NULL DEFAULT 0,
                opp_hosted_actions INTEGER NOT NULL DEFAULT 0,
                my_team_bombs INTEGER NOT NULL DEFAULT 0,
                opp_team_bombs INTEGER NOT NULL DEFAULT 0,
                total_actions INTEGER NOT NULL DEFAULT 0,
                total_tricks INTEGER NOT NULL DEFAULT 0,
                episode_id TEXT NOT NULL DEFAULT '',
                capture_rel_path TEXT NOT NULL DEFAULT '',
                replay_rel_path TEXT NOT NULL DEFAULT '',
                strategy_snapshot TEXT NOT NULL DEFAULT '',
                device_id TEXT NOT NULL DEFAULT '',
                device_name TEXT NOT NULL DEFAULT '',
                imported_from TEXT NOT NULL DEFAULT '',
                archived INTEGER NOT NULL DEFAULT 0,
                UNIQUE(session_id, game_id)
            );
            CREATE TABLE turn_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                game_id TEXT NOT NULL,
                state_version INTEGER NOT NULL,
                recorded_at TEXT NOT NULL,
                trick INTEGER NOT NULL DEFAULT 0,
                is_free_lead INTEGER NOT NULL DEFAULT 0,
                hand_size INTEGER NOT NULL DEFAULT 0,
                model_id TEXT NOT NULL DEFAULT '',
                advice_status TEXT NOT NULL,
                defer_code TEXT NOT NULL DEFAULT '',
                top1_kind TEXT NOT NULL DEFAULT '',
                top1_cards TEXT NOT NULL DEFAULT '',
                top1_labels TEXT NOT NULL DEFAULT '',
                top1_score REAL,
                top1_top2_gap REAL,
                candidates_json TEXT NOT NULL DEFAULT '',
                elapsed_ms REAL,
                autoplay_action TEXT NOT NULL DEFAULT '',
                autoplay_pause_reason TEXT NOT NULL DEFAULT '',
                device_id TEXT NOT NULL DEFAULT '',
                UNIQUE(session_id, game_id, state_version)
            );
            CREATE TABLE model_metadata (
                model_id TEXT PRIMARY KEY,
                provider TEXT NOT NULL DEFAULT '',
                backend TEXT NOT NULL DEFAULT '',
                runtime TEXT NOT NULL DEFAULT '',
                model_version TEXT NOT NULL DEFAULT '',
                training_version TEXT NOT NULL DEFAULT '',
                encoding_version TEXT NOT NULL DEFAULT '',
                algorithm TEXT NOT NULL DEFAULT '',
                architecture TEXT NOT NULL DEFAULT '',
                artifact_sha256 TEXT NOT NULL DEFAULT '',
                artifact_bytes INTEGER,
                classification TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE data_sync_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                direction TEXT NOT NULL,
                bundle_id TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT '',
                source_device_id TEXT NOT NULL DEFAULT '',
                source_name TEXT NOT NULL DEFAULT '',
                archive_name TEXT NOT NULL DEFAULT '',
                archive_sha256 TEXT NOT NULL DEFAULT '',
                recorded_at TEXT NOT NULL,
                summary_json TEXT NOT NULL DEFAULT '{}',
                UNIQUE(direction, bundle_id)
            );
            CREATE TABLE export_watermarks (
                kind TEXT NOT NULL,
                item_key TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                exported_at TEXT NOT NULL,
                bundle_id TEXT NOT NULL DEFAULT '',
                PRIMARY KEY (kind, item_key)
            );
            -- my_seat=1 -> left=2 (4x), partner=3 (2x), right=0 (1x), self=1 (2x)
            -- eff = 2 * (4+1)/2 = 5.0; base=4000; cap=70000 -> max_risk = min(70000, 80000) = 70000
            INSERT INTO matches (
                session_id, game_id, ended_at, model_id, level,
                room_ticket, room_base_score, room_cap,
                won, grade_delta, tier, my_seat, my_double_mult, table_double_mults
            ) VALUES (
                'desktop-v5', 'game-0001', '2026-12-13T01:00:00+00:00',
                'danks-v5-v50-r4-iter03-a100-onnx', 4,
                600, 4000, 70000,
                1, 2, 'single_win', 1, 2, '1,2,4,2'
            );
            PRAGMA user_version = 5;
            """
        )
        raw.commit()
    finally:
        raw.close()

    store = SqliteWinStatsStore(db_path, device_id="aaaa1111bbbb2222", device_name="测试机")
    try:
        assert store.database.schema_version() == 7
        row = store.database.conn.execute(
            """
            SELECT partner_double_mult, opp_left_double_mult, opp_right_double_mult,
                   my_effective_mult, max_risk_beans
            FROM matches
            WHERE session_id = 'desktop-v5' AND game_id = 'game-0001'
            """
        ).fetchone()
        assert row["partner_double_mult"] == 2
        assert row["opp_left_double_mult"] == 4
        assert row["opp_right_double_mult"] == 1
        assert abs(float(row["my_effective_mult"]) - 5.0) < 1e-6
        assert row["max_risk_beans"] == 70_000

        assert store.record_turn_telemetry(
            session_id="desktop-v5",
            game_id="game-0001",
            state_version=9,
            autoplay_pause_reason="window_not_foreground",
            pause_detail="fg=SearchHost.exe|cls=Windows.UI.Core.CoreWindow",
        ) is True
        trow = store.database.conn.execute(
            "SELECT autoplay_pause_reason, pause_detail FROM turn_telemetry WHERE session_id = 'desktop-v5' AND state_version = 9"
        ).fetchone()
        assert trow["autoplay_pause_reason"] == "window_not_foreground"
        assert trow["pause_detail"] == "fg=SearchHost.exe|cls=Windows.UI.Core.CoreWindow"

        csv_out = tmp_path / "export.csv"
        assert store.export_csv(csv_out) == csv_out
        csv_text = csv_out.read_text(encoding="utf-8-sig")
        for col in (
            "partner_double_mult",
            "opp_left_double_mult",
            "opp_right_double_mult",
            "my_effective_mult",
            "max_risk_beans",
            "replay_rel_path",
        ):
            assert col in csv_text.splitlines()[0]
    finally:
        store.close()


def test_sqlite_v6_to_v7_migration_normalizes_whitespace_preserves_metrics_and_hits_covering_indexes(
    tmp_path: Path,
) -> None:
    """Upgrading v6 -> v7 cleans whitespace/casing, preserves exact metrics, and eliminates SCAN turn_telemetry."""
    db_path = tmp_path / "data" / "v6_to_v7.db"
    db_path.parent.mkdir(parents=True)
    dev_local = "aaaa1111bbbb2222cccc3333dddd4444"
    dev_remote = "eeee5555ffff66667777888899990000"
    model_main = "danks-v5-hq1-b05-s1-20261225"

    raw = sqlite3.connect(str(db_path))
    try:
        raw.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                app_version TEXT NOT NULL DEFAULT '',
                screen_info TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT '',
                device_id TEXT NOT NULL DEFAULT '',
                device_name TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                game_id TEXT NOT NULL,
                started_at TEXT,
                ended_at TEXT NOT NULL,
                model_id TEXT NOT NULL DEFAULT 'unknown',
                model_version TEXT NOT NULL DEFAULT '',
                model_sha256 TEXT NOT NULL DEFAULT '',
                level INTEGER NOT NULL DEFAULT 0,
                room_tag TEXT NOT NULL DEFAULT '',
                room_ticket INTEGER,
                room_base_score INTEGER,
                room_cap INTEGER,
                won INTEGER NOT NULL,
                grade_delta INTEGER NOT NULL,
                tier TEXT NOT NULL,
                my_seat INTEGER NOT NULL DEFAULT -1,
                my_rank INTEGER NOT NULL DEFAULT -1,
                partner_rank INTEGER NOT NULL DEFAULT -1,
                first_seat INTEGER NOT NULL DEFAULT -1,
                first_seat_rel TEXT NOT NULL DEFAULT '',
                finish_ranks TEXT NOT NULL DEFAULT '',
                my_bean_delta INTEGER,
                net_bean_delta INTEGER,
                my_double_mult INTEGER NOT NULL DEFAULT 1,
                partner_double_mult INTEGER NOT NULL DEFAULT 1,
                opp_left_double_mult INTEGER NOT NULL DEFAULT 1,
                opp_right_double_mult INTEGER NOT NULL DEFAULT 1,
                my_effective_mult REAL,
                max_risk_beans INTEGER,
                table_double_mults TEXT NOT NULL DEFAULT '',
                table_bean_deltas TEXT NOT NULL DEFAULT '',
                table_settle_flags TEXT NOT NULL DEFAULT '',
                grade_multiplier INTEGER,
                table_multiplier REAL,
                double_factor REAL,
                server_duration_s INTEGER,
                play_mode TEXT NOT NULL DEFAULT 'assisted',
                autoplay_used INTEGER NOT NULL DEFAULT 0,
                autoplay_plays INTEGER NOT NULL DEFAULT 0,
                autoplay_passes INTEGER NOT NULL DEFAULT 0,
                autoplay_no_double INTEGER NOT NULL DEFAULT 0,
                autoplay_double INTEGER NOT NULL DEFAULT 0,
                double_mode TEXT NOT NULL DEFAULT '',
                double_decision TEXT NOT NULL DEFAULT '',
                double_reason TEXT NOT NULL DEFAULT '',
                opening_strength REAL,
                autoplay_pauses INTEGER NOT NULL DEFAULT 0,
                deferred_turns INTEGER NOT NULL DEFAULT 0,
                my_hosted_actions INTEGER NOT NULL DEFAULT 0,
                partner_hosted_actions INTEGER NOT NULL DEFAULT 0,
                opp_hosted_actions INTEGER NOT NULL DEFAULT 0,
                my_team_bombs INTEGER NOT NULL DEFAULT 0,
                opp_team_bombs INTEGER NOT NULL DEFAULT 0,
                total_actions INTEGER NOT NULL DEFAULT 0,
                total_tricks INTEGER NOT NULL DEFAULT 0,
                episode_id TEXT NOT NULL DEFAULT '',
                capture_rel_path TEXT NOT NULL DEFAULT '',
                replay_rel_path TEXT NOT NULL DEFAULT '',
                strategy_snapshot TEXT NOT NULL DEFAULT '',
                device_id TEXT NOT NULL DEFAULT '',
                device_name TEXT NOT NULL DEFAULT '',
                imported_from TEXT NOT NULL DEFAULT '',
                archived INTEGER NOT NULL DEFAULT 0,
                UNIQUE(session_id, game_id)
            );
            CREATE TABLE turn_telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                game_id TEXT NOT NULL,
                state_version INTEGER NOT NULL,
                recorded_at TEXT NOT NULL,
                trick INTEGER NOT NULL DEFAULT 0,
                is_free_lead INTEGER NOT NULL DEFAULT 0,
                hand_size INTEGER NOT NULL DEFAULT 0,
                model_id TEXT NOT NULL DEFAULT '',
                advice_status TEXT NOT NULL,
                defer_code TEXT NOT NULL DEFAULT '',
                top1_kind TEXT NOT NULL DEFAULT '',
                top1_cards TEXT NOT NULL DEFAULT '',
                top1_labels TEXT NOT NULL DEFAULT '',
                top1_score REAL,
                top1_top2_gap REAL,
                candidates_json TEXT NOT NULL DEFAULT '',
                elapsed_ms REAL,
                autoplay_action TEXT NOT NULL DEFAULT '',
                autoplay_pause_reason TEXT NOT NULL DEFAULT '',
                pause_detail TEXT NOT NULL DEFAULT '',
                device_id TEXT NOT NULL DEFAULT '',
                UNIQUE(session_id, game_id, state_version)
            );
            CREATE INDEX idx_telemetry_game ON turn_telemetry(session_id, game_id);
            """
        )
        raw.execute(
            "INSERT INTO sessions (session_id, started_at, device_id, device_name) VALUES (?, ?, ?, ?)",
            ("desktop-dirty-1", "2026-12-20T10:00:00+00:00", f"  {dev_local}  ", "  主机A  "),
        )
        raw.execute(
            """
            INSERT INTO matches (
                session_id, game_id, ended_at, model_id, level, room_tag,
                won, grade_delta, tier, my_bean_delta, net_bean_delta,
                device_id, device_name, imported_from
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "desktop-dirty-1", "game-0001", "2026-12-20T10:08:00+00:00",
                model_main, 5, "  classic_middle  ",
                1, 3, "double_win", 12000, 11400,
                f" {dev_local} ", " 主机A ", "   ",
            ),
        )
        raw.execute(
            """
            INSERT INTO matches (
                session_id, game_id, ended_at, model_id, level, room_tag,
                won, grade_delta, tier, my_bean_delta, net_bean_delta,
                device_id, device_name, imported_from
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "desktop-dirty-2", "game-0002", "2026-12-20T10:18:00+00:00",
                model_main, 5, "   ",
                0, -2, "single_loss", -4000, -4600,
                f" {dev_remote} ", " 副机B ", f"  {dev_remote}  ",
            ),
        )
        dirty_telem = [
            ("desktop-dirty-1", "game-0001", 1, f" {model_main} ", "ready", "  PAIR ", 12.0, "  ", f" {dev_local} "),
            ("desktop-dirty-1", "game-0001", 2, model_main, "ready", " pair", 16.0, " window_not_foreground ", "   "),
            ("desktop-dirty-1", "game-0001", 3, model_main, "deferred", "   ", None, "", dev_local),
            ("desktop-dirty-2", "game-0002", 1, model_main, "ready", " SFlush ", 20.0, "", f" {dev_remote} "),
        ]
        for sid, gid, sv, mid, st, kind, ms, pause, did in dirty_telem:
            raw.execute(
                """
                INSERT INTO turn_telemetry (
                    session_id, game_id, state_version, recorded_at,
                    model_id, advice_status, top1_kind, elapsed_ms,
                    autoplay_pause_reason, device_id
                ) VALUES (?, ?, ?, '2026-12-20T10:05:00+00:00', ?, ?, ?, ?, ?, ?)
                """,
                (sid, gid, sv, mid, st, kind, ms, pause, did),
            )
        raw.execute("PRAGMA user_version = 6")
        raw.commit()

        v6_local_games = raw.execute(
            "SELECT COUNT(*) FROM matches WHERE archived = 0 AND TRIM(imported_from) = ''"
        ).fetchone()[0]
        v6_unknown_room = raw.execute(
            "SELECT COUNT(*) FROM matches WHERE archived = 0 AND TRIM(room_tag) = ''"
        ).fetchone()[0]
        v6_pair_local = raw.execute(
            "SELECT COUNT(*) FROM turn_telemetry WHERE TRIM(model_id) = ? "
            "AND (TRIM(device_id) = '' OR TRIM(device_id) = ?) AND LOWER(TRIM(top1_kind)) = 'pair'",
            (model_main, dev_local),
        ).fetchone()[0]
    finally:
        raw.close()

    store = SqliteWinStatsStore(db_path, device_id=dev_local, device_name="主机A")
    try:
        assert store.database.schema_version() == SCHEMA_VERSION == 7
        indexes = {
            r[0]
            for r in store.database.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
        assert {
            "idx_telemetry_model_dev_kind",
            "idx_telemetry_model_dev_recent",
            "idx_telemetry_dev_recent",
            "idx_matches_active_dev_room_time",
        } <= indexes

        m1 = store.database.conn.execute(
            "SELECT room_tag, device_id, imported_from FROM matches WHERE game_id = 'game-0001'"
        ).fetchone()
        assert (m1["room_tag"], m1["device_id"], m1["imported_from"]) == ("classic_middle", dev_local, "")

        snap_local = store.snapshot(current_model_id=model_main, device_filter="local")
        assert snap_local["total"]["games"] == v6_local_games == 1
        assert snap_local["combo_distribution"][0]["kind"] == "pair"
        assert snap_local["combo_distribution"][0]["count"] == v6_pair_local == 2
        assert snap_local["telemetry"]["decisions"] == 3
        assert snap_local["telemetry"]["deferred"] == 1
        assert snap_local["telemetry"]["top_pauses"] == [
            {"reason": "window_not_foreground", "count": 1}
        ]

        snap_unknown_all = store.snapshot(
            current_model_id=model_main, room_filter="unknown", device_filter="all"
        )
        assert snap_unknown_all["total"]["games"] == v6_unknown_room == 1

        conn = store.database.conn
        checked_sqls = [
            (
                "SELECT top1_kind AS kind, COUNT(*) AS cnt FROM turn_telemetry "
                "WHERE model_id = ? AND device_id IN ('', ?) AND top1_kind != '' "
                "GROUP BY top1_kind ORDER BY cnt DESC, kind ASC LIMIT 6",
                (model_main, dev_local),
            ),
            (
                "SELECT top1_kind AS kind, COUNT(*) AS cnt FROM turn_telemetry "
                "WHERE model_id = ? AND top1_kind != '' "
                "GROUP BY top1_kind ORDER BY cnt DESC, kind ASC LIMIT 6",
                (model_main,),
            ),
            (
                "SELECT COUNT(*), COALESCE(SUM(CASE WHEN advice_status = 'deferred' THEN 1 ELSE 0 END), 0), "
                "COALESCE(SUM(CASE WHEN elapsed_ms IS NOT NULL AND elapsed_ms >= 0.0 THEN 1 ELSE 0 END), 0) "
                "FROM turn_telemetry WHERE model_id = ? AND device_id IN ('', ?)",
                (model_main, dev_local),
            ),
            (
                "SELECT elapsed_ms FROM turn_telemetry "
                "WHERE model_id = ? AND device_id IN ('', ?) AND elapsed_ms IS NOT NULL AND elapsed_ms >= 0.0 "
                "ORDER BY id DESC LIMIT 2000",
                (model_main, dev_local),
            ),
            (
                "SELECT elapsed_ms FROM turn_telemetry "
                "WHERE device_id IN ('', ?) AND elapsed_ms IS NOT NULL AND elapsed_ms >= 0.0 "
                "ORDER BY id DESC LIMIT 2000",
                (dev_local,),
            ),
        ]
        for sql, params in checked_sqls:
            details = [str(r[3]) for r in conn.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()]
            assert any("USING COVERING INDEX idx_telemetry_" in d for d in details), details
            assert "SCAN turn_telemetry" not in details, details
    finally:
        store.close()
