"""Local SQLite structured storage for Guance match statistics and telemetry."""
from __future__ import annotations

from .data_transfer import BUNDLE_SCHEMA, BUNDLE_SCHEMA_VERSION, DataTransferError, DataTransferService
from .db import SCHEMA_VERSION, GuanceDatabase
from .device import DeviceIdentity, load_or_create_device_identity, save_device_name
from .replays import (
    PUBLIC_REPLAY_SCHEMA,
    PUBLIC_REPLAY_SCHEMA_VERSION,
    PublicReplayRecorder,
    backfill_replays_from_captures,
)
from .win_stats_repository import SqliteWinStatsStore

__all__ = [
    "BUNDLE_SCHEMA",
    "BUNDLE_SCHEMA_VERSION",
    "DataTransferError",
    "DataTransferService",
    "DeviceIdentity",
    "GuanceDatabase",
    "PUBLIC_REPLAY_SCHEMA",
    "PUBLIC_REPLAY_SCHEMA_VERSION",
    "PublicReplayRecorder",
    "SCHEMA_VERSION",
    "SqliteWinStatsStore",
    "backfill_replays_from_captures",
    "load_or_create_device_identity",
    "save_device_name",
]
