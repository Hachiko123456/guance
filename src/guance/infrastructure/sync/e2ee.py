"""End-to-end AES-256-GCM AEAD codec with HKDF key derivation and replay protection.

The MQTT broker (EMQX Cloud Serverless) only routes ciphertext envelopes and
never learns the derived AES key, the plaintext message body, or the raw pairing
secret. Every wire envelope binds ``(topic, sender_id, msg_type, protocol_version)``
into AEAD Associated Data (AAD) so ciphertext cannot be replayed across topics
or re-attributed to another sender.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
import hashlib
import json
import os
import threading
import time
from typing import Any, Callable, Mapping
from uuid import uuid4

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from guance.ports.peer_sync import (
    FORBIDDEN_PAYLOAD_KEYS,
    MIN_E2EE_SECRET_LENGTH,
    PEER_PROTOCOL_VERSION,
    PeerClockSkewError,
    PeerCryptoError,
    PeerSyncError,
    REPLAY_WINDOW_SECONDS,
    TRANSPORT_MESSAGE_TYPES,
    validate_device_id,
    validate_peer_payload,
)

_NONCE_BYTES = 12
_MAX_WIRE_BYTES = 256 * 1024  # 256 KiB hard cap on a single MQTT message
_MAX_SEEN_IDS = 2048
_MAX_SENDER_SESSIONS = 128


def derive_room_id(e2ee_secret: str, room_tag: str = "default") -> str:
    """Derive a stable opaque 16-hex room identifier without exposing the secret."""
    secret = str(e2ee_secret or "")
    if len(secret) < MIN_E2EE_SECRET_LENGTH:
        raise PeerSyncError(f"e2ee_secret must be at least {MIN_E2EE_SECRET_LENGTH} characters")
    tag = str(room_tag or "default").strip() or "default"
    digest = hashlib.sha256(f"guance-room-v1:{tag}:{secret}".encode("utf-8")).hexdigest()
    return digest[:16]


def derive_e2ee_key(e2ee_secret: str, room_id: str) -> bytes:
    """Derive a 256-bit AES-GCM key from the shared secret and room identifier."""
    secret = str(e2ee_secret or "")
    if len(secret) < MIN_E2EE_SECRET_LENGTH:
        raise PeerSyncError(f"e2ee_secret must be at least {MIN_E2EE_SECRET_LENGTH} characters")
    salt = hashlib.sha256(f"guance-e2ee-salt-v1:{room_id}".encode("utf-8")).digest()
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=b"guance-peer-sync-aes256gcm-v1",
    )
    return hkdf.derive(secret.encode("utf-8"))


def _build_aad(topic: str, sender_id: str, msg_type: str, version: int) -> bytes:
    return f"{topic}|{sender_id}|{msg_type}|v{version}".encode("utf-8")


class E2EECodec:
    """Thread-safe AES-256-GCM encoder/decoder with strict replay & AAD guards."""

    def __init__(
        self,
        e2ee_secret: str,
        room_id: str,
        *,
        boot_id: str | None = None,
        allowed_types: frozenset[str] = TRANSPORT_MESSAGE_TYPES,
        forbidden_keys: frozenset[str] = FORBIDDEN_PAYLOAD_KEYS,
        replay_window_s: float = REPLAY_WINDOW_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._room_id = str(room_id or "").strip()
        if not self._room_id:
            raise PeerSyncError("room_id must be non-empty")
        self._key = derive_e2ee_key(e2ee_secret, self._room_id)
        self._aead = AESGCM(self._key)
        self._boot_id = (boot_id or uuid4().hex[:12]).strip()
        self._allowed_types = frozenset(allowed_types)
        self._forbidden_keys = frozenset(
            FORBIDDEN_PAYLOAD_KEYS if forbidden_keys is None else forbidden_keys
        )
        self._replay_window_s = max(5.0, float(replay_window_s))
        self._clock = clock
        self._lock = threading.Lock()
        self._tx_seq = 0
        # Replay state: bounded msg_id cache + monotonic seq per (sender_id, boot_id, channel)
        self._seen_ids: OrderedDict[tuple[str, str], float] = OrderedDict()
        self._last_seq: OrderedDict[tuple[str, str, str], int] = OrderedDict()

    @property
    def room_id(self) -> str:
        return self._room_id

    @property
    def boot_id(self) -> str:
        return self._boot_id

    @property
    def allowed_types(self) -> frozenset[str]:
        return self._allowed_types

    @property
    def forbidden_keys(self) -> frozenset[str]:
        return self._forbidden_keys

    def encrypt(
        self,
        topic: str,
        sender_id: str,
        msg_type: str,
        payload: Mapping[str, Any],
        *,
        msg_id: str | None = None,
        seq: int | None = None,
        timestamp: float | None = None,
    ) -> tuple[bytes, str]:
        """Validate, wrap, and encrypt a payload into compact JSON wire bytes."""
        clean_topic = str(topic or "").strip()
        if not clean_topic:
            raise PeerCryptoError("topic must be non-empty")
        clean_sender = validate_device_id(sender_id)
        clean_body = validate_peer_payload(
            msg_type,
            payload,
            allowed_types=self._allowed_types,
            forbidden_keys=self._forbidden_keys,
        )
        wire_id = str(msg_id or uuid4().hex)
        now = float(self._clock() if timestamp is None else timestamp)

        with self._lock:
            if seq is None:
                self._tx_seq += 1
                wire_seq = self._tx_seq
            else:
                wire_seq = int(seq)

        envelope = {
            "v": PEER_PROTOCOL_VERSION,
            "id": wire_id,
            "ts": round(now, 3),
            "seq": wire_seq,
            "boot": self._boot_id,
            "sender": clean_sender,
            "type": msg_type,
            "body": clean_body,
        }
        plaintext = json.dumps(
            envelope, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        nonce = os.urandom(_NONCE_BYTES)
        aad = _build_aad(clean_topic, clean_sender, msg_type, PEER_PROTOCOL_VERSION)
        ciphertext = self._aead.encrypt(nonce, plaintext, aad)
        wire_obj = {
            "v": PEER_PROTOCOL_VERSION,
            "sender": clean_sender,
            "type": msg_type,
            "n": base64.b64encode(nonce).decode("ascii"),
            "ct": base64.b64encode(ciphertext).decode("ascii"),
        }
        wire_bytes = json.dumps(
            wire_obj, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        if len(wire_bytes) > _MAX_WIRE_BYTES:
            raise PeerCryptoError(
                f"encrypted wire message exceeds {_MAX_WIRE_BYTES} bytes ({len(wire_bytes)})"
            )
        return wire_bytes, wire_id

    def decrypt(
        self,
        topic: str,
        raw: bytes,
        *,
        enforce_replay: bool = True,
        allow_retained_age: bool = False,
    ) -> dict[str, Any]:
        """Authenticate, decrypt, replay-check, and schema-validate one wire message."""
        clean_topic = str(topic or "").strip()
        if not clean_topic:
            raise PeerCryptoError("topic must be non-empty")
        if not isinstance(raw, (bytes, bytearray)) or not raw:
            raise PeerCryptoError("empty wire payload")
        if len(raw) > _MAX_WIRE_BYTES:
            raise PeerCryptoError("wire payload exceeds size limit")

        try:
            wire_obj = json.loads(bytes(raw).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PeerCryptoError("malformed wire JSON") from exc

        if not isinstance(wire_obj, dict):
            raise PeerCryptoError("wire envelope must be a JSON object")
        version = wire_obj.get("v")
        if version != PEER_PROTOCOL_VERSION:
            raise PeerCryptoError(f"unsupported wire protocol version: {version!r}")

        outer_sender = str(wire_obj.get("sender") or "").strip()
        outer_type = str(wire_obj.get("type") or "").strip()
        if outer_type not in self._allowed_types:
            raise PeerCryptoError(f"disallowed outer message type: {outer_type!r}")
        validate_device_id(outer_sender)

        try:
            nonce = base64.b64decode(str(wire_obj.get("n") or ""), validate=True)
            ciphertext = base64.b64decode(str(wire_obj.get("ct") or ""), validate=True)
        except (ValueError, TypeError) as exc:
            raise PeerCryptoError("invalid base64 nonce or ciphertext") from exc
        if len(nonce) != _NONCE_BYTES or len(ciphertext) < 16:
            raise PeerCryptoError("invalid nonce or ciphertext length")

        aad = _build_aad(clean_topic, outer_sender, outer_type, PEER_PROTOCOL_VERSION)
        try:
            plaintext = self._aead.decrypt(nonce, ciphertext, aad)
        except InvalidTag as exc:
            raise PeerCryptoError("E2EE authentication tag mismatch") from exc

        try:
            envelope = json.loads(plaintext.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PeerCryptoError("malformed plaintext envelope") from exc

        if not isinstance(envelope, dict):
            raise PeerCryptoError("plaintext envelope must be an object")
        if envelope.get("v") != PEER_PROTOCOL_VERSION:
            raise PeerCryptoError("inner protocol version mismatch")
        if str(envelope.get("sender") or "") != outer_sender:
            raise PeerCryptoError("inner/outer sender mismatch")
        if str(envelope.get("type") or "") != outer_type:
            raise PeerCryptoError("inner/outer message type mismatch")

        msg_id = str(envelope.get("id") or "").strip()
        boot_id = str(envelope.get("boot") or "").strip()
        if not msg_id or len(msg_id) > 64:
            raise PeerCryptoError("missing or invalid msg_id")
        if not boot_id or len(boot_id) > 64:
            raise PeerCryptoError("missing or invalid boot_id")
        try:
            ts = float(envelope["ts"])
            seq = int(envelope["seq"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PeerCryptoError("missing or invalid ts/seq") from exc
        if seq <= 0:
            raise PeerCryptoError("sequence number must be positive")

        body = validate_peer_payload(
            outer_type,
            envelope.get("body"),
            allowed_types=self._allowed_types,
            forbidden_keys=self._forbidden_keys,
        )

        if enforce_replay:
            self._check_and_record_replay(
                sender_id=outer_sender,
                boot_id=boot_id,
                channel=clean_topic,
                msg_id=msg_id,
                seq=seq,
                ts=ts,
                allow_retained_age=allow_retained_age,
            )

        return {
            "v": PEER_PROTOCOL_VERSION,
            "id": msg_id,
            "ts": ts,
            "seq": seq,
            "boot": boot_id,
            "sender": outer_sender,
            "type": outer_type,
            "body": body,
        }

    def _check_and_record_replay(
        self,
        *,
        sender_id: str,
        boot_id: str,
        channel: str,
        msg_id: str,
        seq: int,
        ts: float,
        allow_retained_age: bool,
    ) -> None:
        now = float(self._clock())
        if not allow_retained_age:
            skew_s = now - ts
            if abs(skew_s) > self._replay_window_s:
                raise PeerClockSkewError(
                    f"message timestamp outside ±{int(self._replay_window_s)}s replay window",
                    skew_seconds=skew_s,
                )
        with self._lock:
            # Prune expired seen_ids opportunistically
            cutoff = now - max(self._replay_window_s * 2.0, 120.0)
            while self._seen_ids:
                first_key, first_ts = next(iter(self._seen_ids.items()))
                if first_ts < cutoff or len(self._seen_ids) > _MAX_SEEN_IDS:
                    self._seen_ids.popitem(last=False)
                else:
                    break
            id_key = (sender_id, msg_id)
            if id_key in self._seen_ids:
                raise PeerCryptoError("replayed message id")

            seq_key = (sender_id, boot_id, channel)
            prev_seq = self._last_seq.get(seq_key)
            if prev_seq is not None and seq <= prev_seq:
                raise PeerCryptoError("non-monotonic message sequence")

            self._seen_ids[id_key] = now
            self._last_seq[seq_key] = seq
            self._last_seq.move_to_end(seq_key)
            while len(self._last_seq) > _MAX_SENDER_SESSIONS:
                self._last_seq.popitem(last=False)


__all__ = [
    "E2EECodec",
    "derive_e2ee_key",
    "derive_room_id",
]
