"""SQLite WAL database bootstrap and versioned schema migrations for Guance.

Stores structured, privacy-safe local records (session metadata, completed match
outcomes, and turn-level performance/pause telemetry). Never stores cookies,
authorization headers, CA private keys, or hidden opponent hands.
"""
from __future__ import annotations

from pathlib import Path
import sqlite3
from threading import RLock

from guance.domain.table_economics import compute_table_economics

SCHEMA_VERSION = 7

_MIGRATION_V1 = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    started_at   TEXT NOT NULL,
    ended_at     TEXT,
    app_version  TEXT NOT NULL DEFAULT '',
    screen_info  TEXT NOT NULL DEFAULT '',
    note         TEXT NOT NULL DEFAULT '',
    device_id    TEXT NOT NULL DEFAULT '',
    device_name  TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS matches (
    id                     INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id             TEXT NOT NULL,
    game_id                TEXT NOT NULL,
    started_at             TEXT,
    ended_at               TEXT NOT NULL,
    model_id               TEXT NOT NULL DEFAULT 'unknown',
    model_version          TEXT NOT NULL DEFAULT '',
    model_sha256           TEXT NOT NULL DEFAULT '',
    level                  INTEGER NOT NULL DEFAULT 0,
    room_tag               TEXT NOT NULL DEFAULT '',
    room_ticket            INTEGER,
    room_base_score        INTEGER,
    room_cap               INTEGER,
    won                    INTEGER NOT NULL CHECK (won IN (0, 1)),
    grade_delta            INTEGER NOT NULL CHECK (grade_delta IN (-3, -2, -1, 1, 2, 3)),
    tier                   TEXT NOT NULL,
    my_seat                INTEGER NOT NULL DEFAULT -1,
    my_rank                INTEGER NOT NULL DEFAULT -1,
    partner_rank           INTEGER NOT NULL DEFAULT -1,
    first_seat             INTEGER NOT NULL DEFAULT -1,
    first_seat_rel         TEXT NOT NULL DEFAULT '',
    finish_ranks           TEXT NOT NULL DEFAULT '',
    my_bean_delta          INTEGER,
    net_bean_delta         INTEGER,
    my_double_mult         INTEGER NOT NULL DEFAULT 1,
    partner_double_mult    INTEGER NOT NULL DEFAULT 1,
    opp_left_double_mult   INTEGER NOT NULL DEFAULT 1,
    opp_right_double_mult  INTEGER NOT NULL DEFAULT 1,
    my_effective_mult      REAL,
    max_risk_beans         INTEGER,
    table_double_mults     TEXT NOT NULL DEFAULT '',
    table_bean_deltas      TEXT NOT NULL DEFAULT '',
    table_settle_flags     TEXT NOT NULL DEFAULT '',
    grade_multiplier       INTEGER,
    table_multiplier       REAL,
    double_factor          REAL,
    server_duration_s      INTEGER,
    play_mode              TEXT NOT NULL DEFAULT 'assisted',
    autoplay_used          INTEGER NOT NULL DEFAULT 0 CHECK (autoplay_used IN (0, 1)),
    autoplay_plays         INTEGER NOT NULL DEFAULT 0,
    autoplay_passes        INTEGER NOT NULL DEFAULT 0,
    autoplay_no_double     INTEGER NOT NULL DEFAULT 0,
    autoplay_double        INTEGER NOT NULL DEFAULT 0,
    double_mode            TEXT NOT NULL DEFAULT '',
    double_decision        TEXT NOT NULL DEFAULT '',
    double_reason          TEXT NOT NULL DEFAULT '',
    opening_strength       REAL,
    autoplay_pauses        INTEGER NOT NULL DEFAULT 0,
    deferred_turns         INTEGER NOT NULL DEFAULT 0,
    my_hosted_actions      INTEGER NOT NULL DEFAULT 0,
    partner_hosted_actions INTEGER NOT NULL DEFAULT 0,
    opp_hosted_actions     INTEGER NOT NULL DEFAULT 0,
    my_team_bombs          INTEGER NOT NULL DEFAULT 0,
    opp_team_bombs         INTEGER NOT NULL DEFAULT 0,
    total_actions          INTEGER NOT NULL DEFAULT 0,
    total_tricks           INTEGER NOT NULL DEFAULT 0,
    episode_id             TEXT NOT NULL DEFAULT '',
    capture_rel_path       TEXT NOT NULL DEFAULT '',
    replay_rel_path        TEXT NOT NULL DEFAULT '',
    strategy_snapshot      TEXT NOT NULL DEFAULT '',
    device_id              TEXT NOT NULL DEFAULT '',
    device_name            TEXT NOT NULL DEFAULT '',
    imported_from          TEXT NOT NULL DEFAULT '',
    archived               INTEGER NOT NULL DEFAULT 0 CHECK (archived IN (0, 1)),
    UNIQUE(session_id, game_id)
);

CREATE INDEX IF NOT EXISTS idx_matches_model_time
    ON matches(model_id, archived, ended_at DESC);
CREATE INDEX IF NOT EXISTS idx_matches_ended_at
    ON matches(archived, ended_at DESC);
CREATE INDEX IF NOT EXISTS idx_matches_model_level
    ON matches(model_id, level) WHERE archived = 0;
CREATE INDEX IF NOT EXISTS idx_matches_double
    ON matches(archived, autoplay_double, double_decision);
CREATE INDEX IF NOT EXISTS idx_matches_room_model
    ON matches(archived, room_tag, model_id, ended_at DESC);
CREATE INDEX IF NOT EXISTS idx_matches_device_imported
    ON matches(archived, imported_from, device_id, ended_at DESC);
CREATE INDEX IF NOT EXISTS idx_matches_active_dev_room_time
    ON matches(archived, device_id, room_tag, ended_at DESC);

CREATE TABLE IF NOT EXISTS turn_telemetry (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id            TEXT NOT NULL,
    game_id               TEXT NOT NULL,
    state_version         INTEGER NOT NULL,
    recorded_at           TEXT NOT NULL,
    trick                 INTEGER NOT NULL DEFAULT 0,
    is_free_lead          INTEGER NOT NULL DEFAULT 0 CHECK (is_free_lead IN (0, 1)),
    hand_size             INTEGER NOT NULL DEFAULT 0,
    model_id              TEXT NOT NULL DEFAULT '',
    advice_status         TEXT NOT NULL,
    defer_code            TEXT NOT NULL DEFAULT '',
    top1_kind             TEXT NOT NULL DEFAULT '',
    top1_cards            TEXT NOT NULL DEFAULT '',
    top1_labels           TEXT NOT NULL DEFAULT '',
    top1_score            REAL,
    top1_top2_gap         REAL,
    candidates_json       TEXT NOT NULL DEFAULT '',
    elapsed_ms            REAL,
    autoplay_action       TEXT NOT NULL DEFAULT '',
    autoplay_pause_reason TEXT NOT NULL DEFAULT '',
    pause_detail          TEXT NOT NULL DEFAULT '',
    device_id             TEXT NOT NULL DEFAULT '',
    UNIQUE(session_id, game_id, state_version)
);

CREATE INDEX IF NOT EXISTS idx_telemetry_game
    ON turn_telemetry(session_id, game_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_pause
    ON turn_telemetry(autoplay_pause_reason) WHERE autoplay_pause_reason != '';
CREATE INDEX IF NOT EXISTS idx_telemetry_model_dev_kind
    ON turn_telemetry(model_id, device_id, top1_kind) WHERE top1_kind != '';
CREATE INDEX IF NOT EXISTS idx_telemetry_model_dev_recent
    ON turn_telemetry(model_id, device_id, id DESC, advice_status, elapsed_ms, autoplay_pause_reason);
CREATE INDEX IF NOT EXISTS idx_telemetry_dev_recent
    ON turn_telemetry(device_id, id DESC, advice_status, elapsed_ms, top1_kind, autoplay_pause_reason);

CREATE TABLE IF NOT EXISTS data_sync_history (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    direction        TEXT NOT NULL CHECK (direction IN ('export', 'import')),
    bundle_id        TEXT NOT NULL,
    mode             TEXT NOT NULL DEFAULT '',
    source_device_id TEXT NOT NULL DEFAULT '',
    source_name      TEXT NOT NULL DEFAULT '',
    archive_name     TEXT NOT NULL DEFAULT '',
    archive_sha256   TEXT NOT NULL DEFAULT '',
    recorded_at      TEXT NOT NULL,
    summary_json     TEXT NOT NULL DEFAULT '{}',
    UNIQUE(direction, bundle_id)
);

CREATE TABLE IF NOT EXISTS export_watermarks (
    kind        TEXT NOT NULL,
    item_key    TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    exported_at TEXT NOT NULL,
    bundle_id   TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (kind, item_key)
);

CREATE TABLE IF NOT EXISTS model_metadata (
    model_id         TEXT PRIMARY KEY,
    provider         TEXT NOT NULL DEFAULT '',
    backend          TEXT NOT NULL DEFAULT '',
    runtime          TEXT NOT NULL DEFAULT '',
    model_version    TEXT NOT NULL DEFAULT '',
    training_version TEXT NOT NULL DEFAULT '',
    encoding_version TEXT NOT NULL DEFAULT '',
    algorithm        TEXT NOT NULL DEFAULT '',
    architecture     TEXT NOT NULL DEFAULT '',
    artifact_sha256  TEXT NOT NULL DEFAULT '',
    artifact_bytes   INTEGER,
    classification   TEXT NOT NULL DEFAULT '',
    updated_at       TEXT NOT NULL DEFAULT ''
);
"""

_MATCHES_V2_COLUMNS: tuple[tuple[str, str], ...] = (
    ("autoplay_double", "INTEGER NOT NULL DEFAULT 0"),
    ("double_mode", "TEXT NOT NULL DEFAULT ''"),
    ("double_decision", "TEXT NOT NULL DEFAULT ''"),
    ("double_reason", "TEXT NOT NULL DEFAULT ''"),
    ("opening_strength", "REAL"),
)

_MATCHES_V3_COLUMNS: tuple[tuple[str, str], ...] = (
    ("model_sha256", "TEXT NOT NULL DEFAULT ''"),
    ("room_tag", "TEXT NOT NULL DEFAULT ''"),
    ("episode_id", "TEXT NOT NULL DEFAULT ''"),
    ("capture_rel_path", "TEXT NOT NULL DEFAULT ''"),
    ("room_ticket", "INTEGER"),
    ("room_base_score", "INTEGER"),
    ("room_cap", "INTEGER"),
    ("my_bean_delta", "INTEGER"),
    ("net_bean_delta", "INTEGER"),
    ("my_double_mult", "INTEGER NOT NULL DEFAULT 1"),
    ("table_double_mults", "TEXT NOT NULL DEFAULT ''"),
    ("table_bean_deltas", "TEXT NOT NULL DEFAULT ''"),
    ("table_settle_flags", "TEXT NOT NULL DEFAULT ''"),
    ("grade_multiplier", "INTEGER"),
    ("table_multiplier", "REAL"),
    ("double_factor", "REAL"),
    ("server_duration_s", "INTEGER"),
    ("first_seat", "INTEGER NOT NULL DEFAULT -1"),
    ("first_seat_rel", "TEXT NOT NULL DEFAULT ''"),
    ("finish_ranks", "TEXT NOT NULL DEFAULT ''"),
    ("my_hosted_actions", "INTEGER NOT NULL DEFAULT 0"),
    ("partner_hosted_actions", "INTEGER NOT NULL DEFAULT 0"),
    ("opp_hosted_actions", "INTEGER NOT NULL DEFAULT 0"),
    ("my_team_bombs", "INTEGER NOT NULL DEFAULT 0"),
    ("opp_team_bombs", "INTEGER NOT NULL DEFAULT 0"),
    ("total_actions", "INTEGER NOT NULL DEFAULT 0"),
    ("total_tricks", "INTEGER NOT NULL DEFAULT 0"),
    ("strategy_snapshot", "TEXT NOT NULL DEFAULT ''"),
)

_SESSIONS_V4_COLUMNS: tuple[tuple[str, str], ...] = (
    ("device_id", "TEXT NOT NULL DEFAULT ''"),
    ("device_name", "TEXT NOT NULL DEFAULT ''"),
)

_MATCHES_V4_COLUMNS: tuple[tuple[str, str], ...] = (
    ("device_id", "TEXT NOT NULL DEFAULT ''"),
    ("device_name", "TEXT NOT NULL DEFAULT ''"),
    ("imported_from", "TEXT NOT NULL DEFAULT ''"),
)

_TELEMETRY_V4_COLUMNS: tuple[tuple[str, str], ...] = (
    ("device_id", "TEXT NOT NULL DEFAULT ''"),
)

_SYNC_TABLES_V4 = """
CREATE INDEX IF NOT EXISTS idx_matches_device_imported
    ON matches(archived, imported_from, device_id, ended_at DESC);
CREATE INDEX IF NOT EXISTS idx_matches_active_dev_room_time
    ON matches(archived, device_id, room_tag, ended_at DESC);

CREATE TABLE IF NOT EXISTS data_sync_history (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    direction        TEXT NOT NULL CHECK (direction IN ('export', 'import')),
    bundle_id        TEXT NOT NULL,
    mode             TEXT NOT NULL DEFAULT '',
    source_device_id TEXT NOT NULL DEFAULT '',
    source_name      TEXT NOT NULL DEFAULT '',
    archive_name     TEXT NOT NULL DEFAULT '',
    archive_sha256   TEXT NOT NULL DEFAULT '',
    recorded_at      TEXT NOT NULL,
    summary_json     TEXT NOT NULL DEFAULT '{}',
    UNIQUE(direction, bundle_id)
);

CREATE TABLE IF NOT EXISTS export_watermarks (
    kind        TEXT NOT NULL,
    item_key    TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    exported_at TEXT NOT NULL,
    bundle_id   TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (kind, item_key)
);
"""

_MATCHES_V5_COLUMNS: tuple[tuple[str, str], ...] = (
    ("replay_rel_path", "TEXT NOT NULL DEFAULT ''"),
)

_TELEMETRY_V5_COLUMNS: tuple[tuple[str, str], ...] = (
    ("top1_cards", "TEXT NOT NULL DEFAULT ''"),
    ("top1_labels", "TEXT NOT NULL DEFAULT ''"),
    ("top1_top2_gap", "REAL"),
    ("candidates_json", "TEXT NOT NULL DEFAULT ''"),
)

_MODEL_METADATA_TABLE_V5 = """
CREATE TABLE IF NOT EXISTS model_metadata (
    model_id         TEXT PRIMARY KEY,
    provider         TEXT NOT NULL DEFAULT '',
    backend          TEXT NOT NULL DEFAULT '',
    runtime          TEXT NOT NULL DEFAULT '',
    model_version    TEXT NOT NULL DEFAULT '',
    training_version TEXT NOT NULL DEFAULT '',
    encoding_version TEXT NOT NULL DEFAULT '',
    algorithm        TEXT NOT NULL DEFAULT '',
    architecture     TEXT NOT NULL DEFAULT '',
    artifact_sha256  TEXT NOT NULL DEFAULT '',
    artifact_bytes   INTEGER,
    classification   TEXT NOT NULL DEFAULT '',
    updated_at       TEXT NOT NULL DEFAULT ''
);
"""

_MATCHES_V6_COLUMNS: tuple[tuple[str, str], ...] = (
    ("partner_double_mult", "INTEGER NOT NULL DEFAULT 1"),
    ("opp_left_double_mult", "INTEGER NOT NULL DEFAULT 1"),
    ("opp_right_double_mult", "INTEGER NOT NULL DEFAULT 1"),
    ("my_effective_mult", "REAL"),
    ("max_risk_beans", "INTEGER"),
)

_TELEMETRY_V6_COLUMNS: tuple[tuple[str, str], ...] = (
    ("pause_detail", "TEXT NOT NULL DEFAULT ''"),
)

_COVERING_INDEXES_V7: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_telemetry_model_dev_kind "
    "ON turn_telemetry(model_id, device_id, top1_kind) WHERE top1_kind != ''",
    "CREATE INDEX IF NOT EXISTS idx_telemetry_model_dev_recent "
    "ON turn_telemetry(model_id, device_id, id DESC, advice_status, elapsed_ms, autoplay_pause_reason)",
    "CREATE INDEX IF NOT EXISTS idx_telemetry_dev_recent "
    "ON turn_telemetry(device_id, id DESC, advice_status, elapsed_ms, top1_kind, autoplay_pause_reason)",
    "CREATE INDEX IF NOT EXISTS idx_matches_active_dev_room_time "
    "ON matches(archived, device_id, room_tag, ended_at DESC)",
)


class GuanceDatabase:
    """Thread-safe SQLite connection manager with WAL mode and schema versioning."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._lock = RLock()
        self._closed = False
        if str(self._path) != ":memory:":
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            str(self._path),
            timeout=3.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_and_migrate()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def lock(self) -> RLock:
        return self._lock

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    @property
    def closed(self) -> bool:
        return self._closed

    def _configure_and_migrate(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON")
            self._conn.execute("PRAGMA busy_timeout = 3000")
            if str(self._path) != ":memory:":
                try:
                    self._conn.execute("PRAGMA journal_mode = WAL")
                except sqlite3.OperationalError:
                    pass
                self._conn.execute("PRAGMA synchronous = NORMAL")
            current = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
            if current < 1:
                self._conn.executescript(_MIGRATION_V1)
                self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                self._conn.commit()
            else:
                if current < 2:
                    self._migrate_v1_to_v2()
                if current < 3:
                    self._migrate_v2_to_v3()
                if current < 4:
                    self._migrate_v3_to_v4()
                if current < 5:
                    self._migrate_v4_to_v5()
                if current < 6:
                    self._migrate_v5_to_v6()
                if current < 7:
                    self._migrate_v6_to_v7()

    def _migrate_v1_to_v2(self) -> None:
        """Idempotently add opening-double audit columns to an existing v1 database."""
        existing = {
            str(row[1])
            for row in self._conn.execute("PRAGMA table_info(matches)").fetchall()
        }
        for col_name, col_def in _MATCHES_V2_COLUMNS:
            if col_name not in existing:
                self._conn.execute(f"ALTER TABLE matches ADD COLUMN {col_name} {col_def}")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_matches_double "
            "ON matches(archived, autoplay_double, double_decision)"
        )
        self._conn.execute("PRAGMA user_version = 2")
        self._conn.commit()

    def _migrate_v2_to_v3(self) -> None:
        """Idempotently add room/economics/structure/strategy columns to an existing v2 database."""
        existing = {
            str(row[1])
            for row in self._conn.execute("PRAGMA table_info(matches)").fetchall()
        }
        for col_name, col_def in _MATCHES_V3_COLUMNS:
            if col_name not in existing:
                self._conn.execute(f"ALTER TABLE matches ADD COLUMN {col_name} {col_def}")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_matches_room_model "
            "ON matches(archived, room_tag, model_id, ended_at DESC)"
        )
        self._conn.execute("PRAGMA user_version = 3")
        self._conn.commit()

    def _migrate_v3_to_v4(self) -> None:
        """Idempotently add multi-device identity and export/import sync tables."""
        for table, columns in (
            ("sessions", _SESSIONS_V4_COLUMNS),
            ("matches", _MATCHES_V4_COLUMNS),
            ("turn_telemetry", _TELEMETRY_V4_COLUMNS),
        ):
            existing = {
                str(row[1])
                for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col_name, col_def in columns:
                if col_name not in existing:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")
        self._conn.executescript(_SYNC_TABLES_V4)
        self._conn.execute("PRAGMA user_version = 4")
        self._conn.commit()

    def _migrate_v4_to_v5(self) -> None:
        """Idempotently add replay path links, rich turn decision details, and model metadata."""
        for table, columns in (
            ("matches", _MATCHES_V5_COLUMNS),
            ("turn_telemetry", _TELEMETRY_V5_COLUMNS),
        ):
            existing = {
                str(row[1])
                for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col_name, col_def in columns:
                if col_name not in existing:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")
        self._conn.executescript(_MODEL_METADATA_TABLE_V5)
        self._conn.execute("PRAGMA user_version = 5")
        self._conn.commit()

    def _migrate_v5_to_v6(self) -> None:
        """Idempotently add relative doubling / settlement risk columns and focus pause detail."""
        for table, columns in (
            ("matches", _MATCHES_V6_COLUMNS),
            ("turn_telemetry", _TELEMETRY_V6_COLUMNS),
        ):
            existing = {
                str(row[1])
                for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            for col_name, col_def in columns:
                if col_name not in existing:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")

        # Backfill relative doubling & risk metrics for all existing rows from table_double_mults + room terms.
        rows = self._conn.execute(
            """
            SELECT id, my_seat, table_double_mults, room_base_score, room_ticket, room_cap, room_tag
            FROM matches
            WHERE my_seat IN (0, 1, 2, 3)
              AND (TRIM(table_double_mults) != '' OR room_base_score IS NOT NULL)
            """
        ).fetchall()
        for row in rows:
            econ = compute_table_economics(
                my_seat=int(row["my_seat"]),
                seat_double_multipliers=str(row["table_double_mults"] or ""),
                room_ticket=row["room_ticket"],
                room_base_score=row["room_base_score"],
                room_cap=row["room_cap"],
                room_tag=str(row["room_tag"] or ""),
            )
            self._conn.execute(
                """
                UPDATE matches
                SET partner_double_mult = CASE WHEN partner_double_mult <= 1 AND ? > 1 THEN ? ELSE partner_double_mult END,
                    opp_left_double_mult = CASE WHEN opp_left_double_mult <= 1 AND ? > 1 THEN ? ELSE opp_left_double_mult END,
                    opp_right_double_mult = CASE WHEN opp_right_double_mult <= 1 AND ? > 1 THEN ? ELSE opp_right_double_mult END,
                    my_effective_mult = COALESCE(my_effective_mult, ?),
                    max_risk_beans = COALESCE(max_risk_beans, ?)
                WHERE id = ?
                """,
                (
                    econ.partner_double_mult, econ.partner_double_mult,
                    econ.opp_left_double_mult, econ.opp_left_double_mult,
                    econ.opp_right_double_mult, econ.opp_right_double_mult,
                    econ.my_effective_mult,
                    econ.max_risk_beans,
                    int(row["id"]),
                ),
            )
        self._conn.execute("PRAGMA user_version = 6")
        self._conn.commit()

    def _migrate_v6_to_v7(self) -> None:
        """Idempotently normalize whitespace/casing and build covering indexes."""
        self._conn.execute(
            """
            UPDATE sessions
            SET device_id = TRIM(device_id),
                device_name = TRIM(device_name)
            WHERE device_id != TRIM(device_id)
               OR device_name != TRIM(device_name)
            """
        )
        self._conn.execute(
            """
            UPDATE matches
            SET room_tag = TRIM(room_tag),
                device_id = TRIM(device_id),
                device_name = TRIM(device_name),
                imported_from = TRIM(imported_from)
            WHERE room_tag != TRIM(room_tag)
               OR device_id != TRIM(device_id)
               OR device_name != TRIM(device_name)
               OR imported_from != TRIM(imported_from)
            """
        )
        self._conn.execute(
            """
            UPDATE turn_telemetry
            SET model_id = TRIM(model_id),
                top1_kind = LOWER(TRIM(top1_kind)),
                device_id = TRIM(device_id),
                autoplay_pause_reason = TRIM(autoplay_pause_reason)
            WHERE model_id != TRIM(model_id)
               OR top1_kind != LOWER(TRIM(top1_kind))
               OR device_id != TRIM(device_id)
               OR autoplay_pause_reason != TRIM(autoplay_pause_reason)
            """
        )
        for ddl in _COVERING_INDEXES_V7:
            self._conn.execute(ddl)
        self._conn.execute("PRAGMA user_version = 7")
        self._conn.commit()

    def schema_version(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
