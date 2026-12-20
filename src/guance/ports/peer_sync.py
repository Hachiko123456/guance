"""Pure domain-free port contracts for bidirectional E2EE peer transport.

This module has zero inner-layer or third-party dependencies so both the
application layer and infrastructure adapters can share one strict schema and
privacy guardrail without violating architectural boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import re
from typing import Any, Callable, Mapping, Protocol

PEER_PROTOCOL_VERSION = 1
DEFAULT_MQTT_TLS_PORT = 8883
MAX_ACTIVE_ROOM_PEERS = 2  # Self + 1 active peer (2-slot room)
MAX_CHUNK_RAW_BYTES = 48 * 1024  # 48 KiB raw (~64 KiB base64, well under EMQX limit)
MAX_BLOB_BYTES = 16 * 1024 * 1024  # 16 MiB hard cap per chunked transfer
REPLAY_WINDOW_SECONDS = 60.0
MIN_E2EE_SECRET_LENGTH = 16
PEER_SYNC_ROOM_DEFAULT = "1"
PEER_SYNC_ROOM_OFF = "off"
PEER_SYNC_PRESET_ROOMS = ("1", "2", "3", "4")

# Transport-only allowlist active right now (no gameplay/business payloads yet).
TRANSPORT_MESSAGE_TYPES = frozenset({
    "presence",
    "ping",
    "pong",
    "ack",
    "chunk_meta",
    "chunk_data",
    "chunk_ack",
})

# Explicit offline rlcard-guandan evaluation exception (opt-in only; never live mode).
EVAL_OBS_MSG_TYPE = "eval_obs"
OFFLINE_EVAL_SYNC_ENV_VAR = "GUANCE_OFFLINE_EVAL_SYNC"
OFFLINE_EVAL_HOST_ENV_VAR = "GUANCE_OFFLINE_EVAL_HOST"
OFFLINE_EVAL_MESSAGE_TYPES = TRANSPORT_MESSAGE_TYPES | frozenset({
    EVAL_OBS_MSG_TYPE,
})

# Credential/secret denylist always enforced even in explicit offline evaluation mode.
SECRET_FORBIDDEN_PAYLOAD_KEYS = frozenset({
    "cookie",
    "cookies",
    "authorization",
    "password",
    "e2ee_secret",
    "secret",
    "private_key",
    "ca_key",
    "hand_case_key",
})

# Hard privacy & fair-play denylist enforced before encrypt AND after decrypt.
FORBIDDEN_PAYLOAD_KEYS = frozenset({
    "hand",
    "cards",
    "opening_hand",
    "private_hand",
    "hidden_hand",
    "teammate_hand",
    "opponent_hand",
    "candidates",
    "cookie",
    "cookies",
    "authorization",
    "password",
    "e2ee_secret",
    "secret",
    "private_key",
    "ca_key",
    "hand_case_key",
})

_HOST_RE = re.compile(r"^[A-Za-z0-9._-]{1,253}\Z")
_ROOM_TAG_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}\Z")
_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}\Z")
_LIVE_GAME_HOSTS = frozenset({
    "qq.com",
    "tencent.com",
    "wechat.com",
    "hlxyxws.huanle.qq.com",
    "hlsjwshall.huanle.qq.com",
    "long.wxagame.weixin.qq.com",
    "guandangamelog.huanle.qq.com",
})


def is_offline_eval_host(host: str | None) -> bool:
    """Validate that host is a non-empty hostname or IP address for opt-in eval sync."""
    clean = str(host or "").strip().lower().rstrip(".")
    if not clean:
        return False
    try:
        ipaddress.ip_address(clean)
        return True
    except ValueError:
        pass
    return bool(_HOST_RE.match(clean))


class PeerSyncError(RuntimeError):
    """Base error raised on invalid peer-sync configuration, crypto, or protocol state."""


class PeerPayloadRejectedError(PeerSyncError):
    """Raised when a message type or payload key violates the strict allowlist/denylist."""


class PeerCryptoError(PeerSyncError):
    """Raised when E2EE encryption, authentication, AAD, or replay verification fails."""


class PeerClockSkewError(PeerCryptoError):
    """Raised when an authenticated message falls outside the ±replay window."""

    def __init__(self, message: str, *, skew_seconds: float) -> None:
        super().__init__(message)
        self.skew_seconds = float(skew_seconds)


def validate_peer_payload(
        msg_type: str,
        payload: Mapping[str, Any],
        *,
        allowed_types: frozenset[str] = TRANSPORT_MESSAGE_TYPES,
        forbidden_keys: frozenset[str] = FORBIDDEN_PAYLOAD_KEYS,
        max_depth: int = 8,
        max_nodes: int = 512,
) -> dict[str, Any]:
    """Fail-closed validation for outbound and inbound peer-sync payloads."""
    clean_type = str(msg_type or "").strip()
    if clean_type not in allowed_types:
        raise PeerPayloadRejectedError(f"disallowed peer message type: {clean_type!r}")
    if not isinstance(payload, Mapping):
        raise PeerPayloadRejectedError("peer payload must be a JSON object")
    blocked_keys = (
        FORBIDDEN_PAYLOAD_KEYS
        if forbidden_keys is None
        else (
            forbidden_keys
            if forbidden_keys is FORBIDDEN_PAYLOAD_KEYS
            else frozenset(str(k).strip().lower() for k in forbidden_keys)
        )
    )

    visited = 0

    def _walk(value: Any, depth: int) -> Any:
        nonlocal visited
        if depth > max_depth:
            raise PeerPayloadRejectedError("peer payload exceeds maximum nesting depth")
        visited += 1
        if visited > max_nodes:
            raise PeerPayloadRejectedError("peer payload exceeds maximum node budget")
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for raw_k, raw_v in value.items():
                key = str(raw_k)
                if key.strip().lower() in blocked_keys:
                    raise PeerPayloadRejectedError(f"forbidden payload key: {key!r}")
                out[key] = _walk(raw_v, depth + 1)
            return out
        if isinstance(value, (list, tuple)):
            return [_walk(item, depth + 1) for item in value]
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        raise PeerPayloadRejectedError(f"unsupported payload value type: {type(value).__name__}")

    return _walk(payload, 0)


@dataclass(frozen=True, slots=True)
class PeerSyncConfig:
    """Connection and E2EE configuration loaded from an untracked local/release preset."""

    broker_host: str
    broker_port: int = DEFAULT_MQTT_TLS_PORT
    username: str = ""
    password: str = ""
    e2ee_secret: str = ""
    room_tag: str = "default"
    enabled: bool = True
    ca_cert_path: str = ""
    keepalive_s: int = 30
    connect_timeout_s: float = 10.0
    source: str = "preset"

    def validate(self) -> None:
        host = str(self.broker_host or "").strip()
        if not host or not _HOST_RE.match(host):
            raise PeerSyncError("broker_host must be a valid hostname or IPv4 address")
        if not isinstance(self.broker_port, int) or not 1 <= self.broker_port <= 65535:
            raise PeerSyncError("broker_port must be between 1 and 65535")
        if not str(self.username or "").strip():
            raise PeerSyncError("username must be non-empty")
        if not str(self.password or ""):
            raise PeerSyncError("password must be non-empty")
        if len(str(self.e2ee_secret or "")) < MIN_E2EE_SECRET_LENGTH:
            raise PeerSyncError(
                f"e2ee_secret must be at least {MIN_E2EE_SECRET_LENGTH} characters"
            )
        tag = str(self.room_tag or "").strip()
        if not tag or not _ROOM_TAG_RE.match(tag):
            raise PeerSyncError("room_tag must match [A-Za-z0-9._-]{1,64}")
        if not isinstance(self.keepalive_s, int) or not 10 <= self.keepalive_s <= 300:
            raise PeerSyncError("keepalive_s must be between 10 and 300")
        if not isinstance(self.connect_timeout_s, (int, float)) or self.connect_timeout_s <= 0:
            raise PeerSyncError("connect_timeout_s must be positive")


@dataclass(frozen=True, slots=True)
class PeerPresence:
    """Observed online/offline state of one device inside the dynamic 2-slot room."""

    device_id: str
    device_name: str
    online: bool
    app_version: str = ""
    updated_at: float = 0.0
    boot_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self.device_id,
            "short_id": self.device_id[:8],
            "device_name": self.device_name,
            "online": self.online,
            "app_version": self.app_version,
            "updated_at": round(float(self.updated_at), 3),
        }


@dataclass(frozen=True, slots=True)
class PeerCommand:
    """Authenticated, decrypted point-to-point transport command."""

    msg_id: str
    sender_id: str
    target_id: str
    msg_type: str
    payload: dict[str, Any]
    sent_at: float
    sender_boot_id: str = ""


@dataclass(frozen=True, slots=True)
class PeerAck:
    """Structured acknowledgement returned for a point-to-point command."""

    ack_msg_id: str
    sender_id: str
    ok: bool
    reason: str = ""
    rtt_ms: float | None = None


@dataclass(frozen=True, slots=True)
class PeerBlob:
    """Verified, reassembled binary payload delivered across E2EE 48 KiB chunks."""

    transfer_id: str
    sender_id: str
    kind: str
    data: bytes
    sha256: str
    received_at: float


@dataclass(frozen=True, slots=True)
class PeerSyncSnapshot:
    """Privacy-safe transport status snapshot exposed to ViewModel / QML / diagnostics."""

    configured: bool = False
    enabled: bool = False
    state: str = "disabled"  # disabled | connecting | waiting_peer | connected | conflict | offline
    self_device_id: str = ""
    self_device_name: str = ""
    room_id: str = ""
    peer_device_id: str = ""
    peer_device_name: str = ""
    online_peer_count: int = 0
    active_peers: tuple[PeerPresence, ...] = field(default_factory=tuple)
    last_rtt_ms: float | None = None
    last_error: str = ""
    status_text: str = "未启用"
    tone: str = "neutral"  # neutral | info | success | warning | danger

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured": self.configured,
            "enabled": self.enabled,
            "state": self.state,
            "self_device_id": self.self_device_id,
            "self_short_id": self.self_device_id[:8],
            "self_device_name": self.self_device_name,
            "room_id": self.room_id,
            "peer_device_id": self.peer_device_id,
            "peer_short_id": self.peer_device_id[:8],
            "peer_device_name": self.peer_device_name,
            "online_peer_count": self.online_peer_count,
            "active_peers": [p.to_dict() for p in self.active_peers],
            "last_rtt_ms": round(self.last_rtt_ms, 1) if self.last_rtt_ms is not None else None,
            "last_error": self.last_error,
            "status_text": self.status_text,
            "tone": self.tone,
        }


def validate_device_id(device_id: str) -> str:
    clean = str(device_id or "").strip()
    if not clean or not _DEVICE_ID_RE.match(clean):
        raise PeerSyncError("device_id must match [A-Za-z0-9_-]{8,64}")
    return clean


def normalize_peer_sync_room(raw: str | None) -> str:
    """Normalize a user-selected peer-sync room choice ('1'..'4', custom tag, or 'off')."""
    clean = str(raw or "").strip()
    if not clean or clean.lower() in {"1", "default"}:
        return PEER_SYNC_ROOM_DEFAULT
    if clean.lower() in {"off", "solo", "disabled", "none"}:
        return PEER_SYNC_ROOM_OFF
    if not _ROOM_TAG_RE.match(clean):
        raise PeerSyncError("room choice must match [A-Za-z0-9._-]{1,64}")
    return clean


def resolve_effective_room_tag(base_room_tag: str, room_choice: str | None) -> str:
    """Map logical room choice onto MQTT/E2EE room_tag while keeping '1' backward compatible."""
    choice = normalize_peer_sync_room(room_choice)
    base = str(base_room_tag or "").strip() or "default"
    if choice == PEER_SYNC_ROOM_DEFAULT:
        return base
    if choice == PEER_SYNC_ROOM_OFF:
        return base
    return choice


def format_peer_sync_room_label(room_choice: str | None) -> str:
    """Return a compact human-readable room badge label ('1房', '2房', '单机', or custom tag)."""
    try:
        choice = normalize_peer_sync_room(room_choice)
    except PeerSyncError:
        choice = PEER_SYNC_ROOM_DEFAULT
    if choice == PEER_SYNC_ROOM_OFF:
        return "单机"
    if choice.isdigit():
        return f"{choice}房"
    return choice[:12]


CommandCallback = Callable[[PeerCommand], tuple[bool, str] | None]
BlobCallback = Callable[[PeerBlob], None]
SnapshotCallback = Callable[[PeerSyncSnapshot], None]


class PeerSyncTransport(Protocol):
    """Transport abstraction implemented by ``EmqxMqttTransport``."""

    def set_callbacks(
            self,
            *,
            on_snapshot: SnapshotCallback | None = None,
            on_command: CommandCallback | None = None,
            on_blob: BlobCallback | None = None,
    ) -> None:
        ...

    def start(self) -> bool:
        ...

    def stop(self) -> None:
        ...

    def snapshot(self) -> PeerSyncSnapshot:
        ...

    def send_command(
            self,
            msg_type: str,
            payload: Mapping[str, Any] | None = None,
            *,
            target_device_id: str | None = None,
            wait_ack: bool = False,
            timeout_s: float = 5.0,
    ) -> PeerAck | None:
        ...

    def ping_peer(self, *, timeout_s: float = 5.0) -> PeerAck:
        ...

    def send_blob(
            self,
            kind: str,
            data: bytes,
            *,
            target_device_id: str | None = None,
            wait_ack: bool = True,
            timeout_s: float = 15.0,
    ) -> PeerAck | None:
        ...


__all__ = [
    "BlobCallback",
    "CommandCallback",
    "DEFAULT_MQTT_TLS_PORT",
    "EVAL_OBS_MSG_TYPE",
    "FORBIDDEN_PAYLOAD_KEYS",
    "MAX_ACTIVE_ROOM_PEERS",
    "MAX_BLOB_BYTES",
    "MAX_CHUNK_RAW_BYTES",
    "MIN_E2EE_SECRET_LENGTH",
    "OFFLINE_EVAL_HOST_ENV_VAR",
    "OFFLINE_EVAL_MESSAGE_TYPES",
    "OFFLINE_EVAL_SYNC_ENV_VAR",
    "PEER_PROTOCOL_VERSION",
    "PEER_SYNC_PRESET_ROOMS",
    "PEER_SYNC_ROOM_DEFAULT",
    "PEER_SYNC_ROOM_OFF",
    "PeerAck",
    "PeerBlob",
    "PeerClockSkewError",
    "PeerCommand",
    "PeerCryptoError",
    "PeerPayloadRejectedError",
    "PeerPresence",
    "PeerSyncConfig",
    "PeerSyncError",
    "PeerSyncSnapshot",
    "PeerSyncTransport",
    "REPLAY_WINDOW_SECONDS",
    "SECRET_FORBIDDEN_PAYLOAD_KEYS",
    "SnapshotCallback",
    "TRANSPORT_MESSAGE_TYPES",
    "format_peer_sync_room_label",
    "is_offline_eval_host",
    "normalize_peer_sync_room",
    "resolve_effective_room_tag",
    "validate_device_id",
    "validate_peer_payload",
]
