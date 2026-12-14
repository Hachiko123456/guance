"""Persistent per-machine identity for multi-device dataset export/import.

Stored locally under ``config/device.json`` and never synced as a secret.
Each installation gets an immutable UUIDv4 ``device_id`` and an editable,
sanitized ``device_name`` so captures and matches from multiple machines can
be merged idempotently without filename or key collisions.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
from uuid import uuid4

DEVICE_FILE_NAME = "device.json"
_DEVICE_ID_RE = re.compile(r"^[0-9a-f]{16,64}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sanitize_device_name(raw: str | None, *, fallback: str = "guance-pc") -> str:
    text = _CONTROL_RE.sub(" ", str(raw or "")).strip()
    text = re.sub(r"\s+", " ", text)[:48].strip()
    return text or fallback


def _default_hostname() -> str:
    try:
        host = socket.gethostname()
    except OSError:
        host = ""
    return sanitize_device_name(host, fallback="guance-pc")


@dataclass(frozen=True, slots=True)
class DeviceIdentity:
    """Stable identifier for the current Guance installation."""

    device_id: str
    device_name: str
    created_at: str

    @property
    def short_id(self) -> str:
        return self.device_id[:8]

    def to_dict(self) -> dict[str, str]:
        return {
            "device_id": self.device_id,
            "device_name": self.device_name,
            "short_id": self.short_id,
            "created_at": self.created_at,
        }


def _write_device_file(path: Path, identity: DeviceIdentity) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "device_id": identity.device_id,
        "device_name": identity.device_name,
        "created_at": identity.created_at,
    }
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_or_create_device_identity(config_dir: Path | str) -> DeviceIdentity:
    """Load the persisted local device identity or atomically create one."""
    target = Path(config_dir) / DEVICE_FILE_NAME
    if target.is_file():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                dev_id = str(raw.get("device_id", "") or "").strip().lower()
                if _DEVICE_ID_RE.match(dev_id):
                    dev_name = sanitize_device_name(raw.get("device_name"), fallback=_default_hostname())
                    created = str(raw.get("created_at", "") or "").strip() or _utc_now()
                    return DeviceIdentity(device_id=dev_id, device_name=dev_name, created_at=created)
        except (OSError, ValueError, TypeError):
            pass

    identity = DeviceIdentity(
        device_id=uuid4().hex,
        device_name=_default_hostname(),
        created_at=_utc_now(),
    )
    try:
        _write_device_file(target, identity)
    except OSError:
        # Read-only or restricted environments still receive a valid in-memory identity.
        pass
    return identity


def save_device_name(config_dir: Path | str, new_name: str) -> DeviceIdentity:
    """Persist an updated human-friendly device name while keeping device_id immutable."""
    current = load_or_create_device_identity(config_dir)
    updated = DeviceIdentity(
        device_id=current.device_id,
        device_name=sanitize_device_name(new_name, fallback=current.device_name),
        created_at=current.created_at,
    )
    _write_device_file(Path(config_dir) / DEVICE_FILE_NAME, updated)
    return updated


__all__ = [
    "DEVICE_FILE_NAME",
    "DeviceIdentity",
    "load_or_create_device_identity",
    "sanitize_device_name",
    "save_device_name",
]
