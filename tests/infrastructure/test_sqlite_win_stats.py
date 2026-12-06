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


def test_sqlite_database_enables_wal_and_creates_v2_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "data" / "guance.db"
    db = GuanceDatabase(db_path)
    try:
        assert db.schema_version() == SCHEMA_VERSION == 2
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

    # Open through SqliteWinStatsStore -> triggers automatic v1 -> v2 migration.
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
        assert store._db.schema_version() == 2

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
