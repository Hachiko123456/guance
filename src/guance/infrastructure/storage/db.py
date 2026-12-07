"""SQLite WAL database bootstrap and versioned schema migrations for Guance.

Stores structured, privacy-safe local records (session metadata, completed match
outcomes, and turn-level performance/pause telemetry). Never stores cookies,
authorization headers, CA private keys, or hidden opponent hands.
"""
from __future__ import annotations

from pathlib import Path
import sqlite3
from threading import RLock

SCHEMA_VERSION = 3

_MIGRATION_V1 = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    started_at   TEXT NOT NULL,
    ended_at     TEXT,
    app_version  TEXT NOT NULL DEFAULT '',
    screen_info  TEXT NOT NULL DEFAULT '',
    note         TEXT NOT NULL DEFAULT ''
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
    strategy_snapshot      TEXT NOT NULL DEFAULT '',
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
    top1_score            REAL,
    elapsed_ms            REAL,
    autoplay_action       TEXT NOT NULL DEFAULT '',
    autoplay_pause_reason TEXT NOT NULL DEFAULT '',
    UNIQUE(session_id, game_id, state_version)
);

CREATE INDEX IF NOT EXISTS idx_telemetry_game
    ON turn_telemetry(session_id, game_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_pause
    ON turn_telemetry(autoplay_pause_reason) WHERE autoplay_pause_reason != '';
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
        self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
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
