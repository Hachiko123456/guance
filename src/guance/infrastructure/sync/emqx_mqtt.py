"""EMQX Cloud Serverless MQTT 5.0 over TLS (8883) bidirectional E2EE transport.

Design invariants:
  - Direct TCP + TLS on port 8883 (explicitly zero HTTP proxy usage) so Guance's
    Windows capture proxy never intercepts or interferes with EMQX traffic.
  - Strict TLS verification (``CERT_REQUIRED`` + ``check_hostname=True``).
  - Stable per-machine ``ClientID = guance-{device_id[:16]}`` preventing cross-PC
    kick-outs while sharing a single low-privilege EMQX username across A/B/C/D.
  - MQTT Last Will & Testament (LWT) on ``presence/{device_id}`` so unexpected
    disconnects/crashes automatically mark the peer offline.
  - Dynamic 2-slot room discovery (A/B -> A/C -> D/C with zero config changes)
    and automatic conflict protection if >= 3 devices are simultaneously online.
  - Built-in 48 KiB E2EE chunked binary transfer with SHA-256 verification.
  - Fail-independent daemon background loop: offline/errors never block Guance.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
import logging
import ssl
import threading
import time
from typing import Any, Callable, Mapping
from uuid import uuid4

from guance.ports.peer_sync import (
    BlobCallback,
    CommandCallback,
    FORBIDDEN_PAYLOAD_KEYS,
    MAX_ACTIVE_ROOM_PEERS,
    MAX_BLOB_BYTES,
    MAX_CHUNK_RAW_BYTES,
    PeerAck,
    PeerBlob,
    PeerClockSkewError,
    PeerCommand,
    PeerCryptoError,
    PeerPayloadRejectedError,
    PeerPresence,
    PeerSyncConfig,
    PeerSyncError,
    PeerSyncSnapshot,
    SnapshotCallback,
    TRANSPORT_MESSAGE_TYPES,
    validate_device_id,
)
from .e2ee import E2EECodec, derive_room_id

_LWT_PRESENCE_SEQ = 1_000_000_000
_CLEAN_OFFLINE_SEQ = 1_000_000_001
_MAX_INFLIGHT_TRANSFERS = 4
_TRANSFER_IDLE_TTL_SECONDS = 120.0
_MAX_PRESENCE_NAME_LEN = 48
_CLOCK_SKEW_LOG_INTERVAL_SECONDS = 30.0
_MQTT_RC_SESSION_TAKEN_OVER = 142
_DUPLICATE_CLIENT_ID_HINT = (
    "检测到同 ClientID 互踢（可能两台电脑复制了同一份 "
    "local_data/config/device.json，请删除其中一台的 device.json 后重启）"
)

logger = logging.getLogger("guance.peer_sync")


def _topic_root(room_id: str) -> str:
    return f"guance/v1/{room_id}"


def presence_topic(room_id: str, device_id: str) -> str:
    return f"{_topic_root(room_id)}/presence/{device_id}"


def cmd_topic(room_id: str, target_device_id: str) -> str:
    return f"{_topic_root(room_id)}/cmd/{target_device_id}"


def ack_topic(room_id: str, target_device_id: str) -> str:
    return f"{_topic_root(room_id)}/ack/{target_device_id}"


def sync_topic(room_id: str, target_device_id: str, transfer_id: str) -> str:
    return f"{_topic_root(room_id)}/sync/{target_device_id}/{transfer_id}"


@dataclass
class _PendingTransfer:
    transfer_id: str
    sender_id: str
    kind: str
    total_bytes: int
    total_chunks: int
    expected_sha256: str
    created_at: float
    updated_at: float
    chunks: dict[int, bytes] = field(default_factory=dict)


class ChunkReassembler:
    """Bounded, SHA-256 verified reassembler for E2EE 48 KiB chunked transfers."""

    def __init__(
        self,
        *,
        max_transfers: int = _MAX_INFLIGHT_TRANSFERS,
        max_blob_bytes: int = MAX_BLOB_BYTES,
        idle_ttl_s: float = _TRANSFER_IDLE_TTL_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._max_transfers = max(1, int(max_transfers))
        self._max_blob_bytes = max(1, int(max_blob_bytes))
        self._idle_ttl_s = max(5.0, float(idle_ttl_s))
        self._clock = clock
        self._lock = threading.Lock()
        self._active: dict[tuple[str, str], _PendingTransfer] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [
            key
            for key, item in self._active.items()
            if now - item.updated_at > self._idle_ttl_s
        ]
        for key in expired:
            self._active.pop(key, None)

    def handle_meta(
        self, sender_id: str, body: Mapping[str, Any]
    ) -> tuple[PeerBlob | None, str]:
        """Register transfer metadata; immediately completes if total_bytes == 0."""
        transfer_id = str(body.get("transfer_id") or "").strip()
        kind = str(body.get("kind") or "").strip()[:64]
        expected_sha256 = str(body.get("sha256") or "").strip().lower()
        try:
            total_bytes = int(body["total_bytes"])
            total_chunks = int(body["total_chunks"])
            chunk_size = int(body.get("chunk_size", MAX_CHUNK_RAW_BYTES))
        except (KeyError, TypeError, ValueError):
            return None, "invalid_meta"
        if not transfer_id or len(transfer_id) > 64 or not kind:
            return None, "invalid_meta"
        if len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256):
            return None, "invalid_sha256"
        if total_bytes < 0 or total_bytes > self._max_blob_bytes:
            return None, "blob_too_large"
        if not (1 <= chunk_size <= MAX_CHUNK_RAW_BYTES):
            return None, "invalid_chunk_size"
        expected_chunks = 0 if total_bytes == 0 else (total_bytes + chunk_size - 1) // chunk_size
        if total_chunks != expected_chunks:
            return None, "invalid_chunk_count"
        if total_bytes == 0:
            if total_chunks != 0:
                return None, "invalid_chunk_count"
            empty_sha = hashlib.sha256(b"").hexdigest()
            if empty_sha != expected_sha256:
                return None, "sha256_mismatch"
            return (
                PeerBlob(
                    transfer_id=transfer_id,
                    sender_id=sender_id,
                    kind=kind,
                    data=b"",
                    sha256=empty_sha,
                    received_at=float(self._clock()),
                ),
                "ok",
            )

        now = float(self._clock())
        key = (sender_id, transfer_id)
        with self._lock:
            self._prune_locked(now)
            if key not in self._active and len(self._active) >= self._max_transfers:
                return None, "too_many_transfers"
            self._active[key] = _PendingTransfer(
                transfer_id=transfer_id,
                sender_id=sender_id,
                kind=kind,
                total_bytes=total_bytes,
                total_chunks=total_chunks,
                expected_sha256=expected_sha256,
                created_at=now,
                updated_at=now,
            )
        return None, "accepted"

    def handle_chunk(
        self, sender_id: str, body: Mapping[str, Any]
    ) -> tuple[PeerBlob | None, str]:
        """Append one verified chunk; returns completed PeerBlob on final chunk."""
        transfer_id = str(body.get("transfer_id") or "").strip()
        try:
            index = int(body["index"])
            chunk_bytes = base64.b64decode(str(body.get("b64") or ""), validate=True)
        except (KeyError, TypeError, ValueError):
            return None, "invalid_chunk"
        if len(chunk_bytes) > MAX_CHUNK_RAW_BYTES:
            return None, "chunk_too_large"

        now = float(self._clock())
        key = (sender_id, transfer_id)
        with self._lock:
            self._prune_locked(now)
            item = self._active.get(key)
            if item is None:
                return None, "unknown_transfer"
            if not (0 <= index < item.total_chunks):
                return None, "chunk_index_out_of_range"
            item.chunks[index] = chunk_bytes
            item.updated_at = now
            if len(item.chunks) < item.total_chunks:
                return None, "partial"
            assembled = b"".join(item.chunks[i] for i in range(item.total_chunks))
            self._active.pop(key, None)

        if len(assembled) != item.total_bytes:
            return None, "size_mismatch"
        actual_sha = hashlib.sha256(assembled).hexdigest()
        if actual_sha != item.expected_sha256:
            return None, "sha256_mismatch"
        return (
            PeerBlob(
                transfer_id=item.transfer_id,
                sender_id=item.sender_id,
                kind=item.kind,
                data=assembled,
                sha256=actual_sha,
                received_at=now,
            ),
            "ok",
        )


def _create_default_paho_client(
    client_id: str,
    config: PeerSyncConfig,
    lwt_topic: str,
    lwt_payload: bytes,
) -> Any:
    """Create a production paho-mqtt 2.x MQTTv5 client over direct TLS (no proxy)."""
    import paho.mqtt.client as mqtt

    client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=client_id,
        protocol=mqtt.MQTTv5,
        transport="tcp",
    )
    client.username_pw_set(config.username, config.password)
    ca_path = str(config.ca_cert_path or "").strip() or None
    ssl_ctx = ssl.create_default_context(cafile=ca_path)
    ssl_ctx.check_hostname = True
    ssl_ctx.verify_mode = ssl.CERT_REQUIRED
    ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    client.tls_set_context(ssl_ctx)
    client.will_set(lwt_topic, payload=lwt_payload, qos=1, retain=True)
    client.reconnect_delay_set(min_delay=1, max_delay=30)
    return client


def _rc_is_success(reason_code: Any) -> bool:
    if reason_code is None:
        return True
    if hasattr(reason_code, "is_failure"):
        return not bool(reason_code.is_failure)
    try:
        return int(reason_code) == 0
    except (TypeError, ValueError):
        return str(reason_code).strip().lower() in {"0", "success", "normal disconnection"}


def _rc_is_session_taken_over(reason_code: Any) -> bool:
    if reason_code is None:
        return False
    val = getattr(reason_code, "value", None)
    if isinstance(val, int) and val == _MQTT_RC_SESSION_TAKEN_OVER:
        return True
    try:
        if int(reason_code) == _MQTT_RC_SESSION_TAKEN_OVER:
            return True
    except (TypeError, ValueError):
        pass
    text = str(reason_code).strip().lower()
    return text == "142" or "session taken over" in text


class EmqxMqttTransport:
    """Bidirectional E2EE MQTT transport with dynamic 2-slot discovery and chunking."""

    def __init__(
        self,
        config: PeerSyncConfig,
        *,
        device_id: str,
        device_name: str,
        app_version: str = "",
        allowed_types: frozenset[str] = TRANSPORT_MESSAGE_TYPES,
        forbidden_keys: frozenset[str] = FORBIDDEN_PAYLOAD_KEYS,
        mqtt_client_factory: Callable[[str, PeerSyncConfig, str, bytes], Any] | None = None,
        clock: Callable[[], float] = time.time,
        mono_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        config.validate()
        self._config = config
        self._device_id = validate_device_id(device_id)
        self._device_name = str(device_name or "guance-pc").strip()[:_MAX_PRESENCE_NAME_LEN] or "guance-pc"
        self._app_version = str(app_version or "").strip()[:32]
        self._room_id = derive_room_id(config.e2ee_secret, config.room_tag)
        self._client_id = f"guance-{self._device_id[:16]}"
        self._clock = clock
        self._mono = mono_clock
        self._codec = E2EECodec(
            config.e2ee_secret,
            self._room_id,
            allowed_types=allowed_types,
            forbidden_keys=forbidden_keys,
            clock=clock,
        )
        self._client_factory = mqtt_client_factory or _create_default_paho_client
        self._reassembler = ChunkReassembler(clock=clock)

        self._lock = threading.Lock()
        # Separate per-channel TX locks preserve strict per-topic seq ordering
        # without introducing AB-BA lock cycles on synchronous in-process brokers
        # (cmd_tx -> peer ack_tx -> self _lock forms a strict DAG).
        self._cmd_tx_lock = threading.RLock()
        self._ack_tx_lock = threading.RLock()
        self._sync_tx_lock = threading.RLock()
        self._client: Any = None
        self._started = False
        self._broker_connected = False
        self._presence_seq = 0
        self._peers: dict[str, PeerPresence] = {}
        self._peer_versions: dict[str, tuple[str, int, float]] = {}
        self._peer_last_online_seq: dict[str, tuple[str, int]] = {}
        self._last_rtt_ms: float | None = None
        self._last_error = ""
        self._clock_skew_error = ""
        self._last_clock_skew_log_mono = -_CLOCK_SKEW_LOG_INTERVAL_SECONDS
        self._session_taken_over = False
        self._last_taken_over_log_mono = -_CLOCK_SKEW_LOG_INTERVAL_SECONDS
        self._pending_acks: dict[str, tuple[threading.Event, float, list[PeerAck]]] = {}

        self._on_snapshot: SnapshotCallback | None = None
        self._on_command: CommandCallback | None = None
        self._on_blob: BlobCallback | None = None

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def room_id(self) -> str:
        return self._room_id

    @property
    def client_id(self) -> str:
        return self._client_id

    @property
    def allowed_types(self) -> frozenset[str]:
        return self._codec.allowed_types

    @property
    def forbidden_keys(self) -> frozenset[str]:
        return self._codec.forbidden_keys

    def set_callbacks(
        self,
        *,
        on_snapshot: SnapshotCallback | None = None,
        on_command: CommandCallback | None = None,
        on_blob: BlobCallback | None = None,
    ) -> None:
        with self._lock:
            self._on_snapshot = on_snapshot
            self._on_command = on_command
            self._on_blob = on_blob

    def _build_presence_bytes(self, *, online: bool, seq: int) -> bytes:
        topic = presence_topic(self._room_id, self._device_id)
        wire, _ = self._codec.encrypt(
            topic,
            self._device_id,
            "presence",
            {
                "online": bool(online),
                "device_name": self._device_name,
                "app_version": self._app_version,
            },
            seq=seq,
        )
        return wire

    def _compute_snapshot_locked(self) -> PeerSyncSnapshot:
        online_peers = sorted(
            (p for p in self._peers.values() if p.online),
            key=lambda p: (p.updated_at, p.device_id),
            reverse=True,
        )
        count = len(online_peers)
        if not self._config.enabled:
            state = "disabled"
            status_text = "未启用"
            tone = "neutral"
            peer_id = ""
            peer_name = ""
        elif not self._started:
            state = "disabled"
            status_text = "未连接"
            tone = "neutral"
            peer_id = ""
            peer_name = ""
        elif not self._broker_connected:
            if self._session_taken_over:
                state = "offline"
                status_text = _DUPLICATE_CLIENT_ID_HINT
                tone = "warning"
            else:
                state = "offline" if self._last_error else "connecting"
                status_text = "连接中…" if state == "connecting" else "离线重连中（不影响本机运行）"
                tone = "info" if state == "connecting" else "warning"
            peer_id = ""
            peer_name = ""
        elif count >= MAX_ACTIVE_ROOM_PEERS:
            state = "conflict"
            total_online = count + 1
            status_text = f"检测到 {total_online} 台设备同时在线（超出 2 台上限，已暂停联控）"
            tone = "warning"
            peer_id = ""
            peer_name = ""
        elif count == 1:
            state = "connected"
            peer_id = online_peers[0].device_id
            peer_name = online_peers[0].device_name
            if self._clock_skew_error:
                status_text = f"队友在线：{peer_name} · 系统时钟偏差（请校准时间）"
                tone = "warning"
            else:
                rtt_part = f" · {round(self._last_rtt_ms)} ms" if self._last_rtt_ms is not None else ""
                status_text = f"队友在线：{peer_name}{rtt_part}"
                tone = "success"
        else:
            state = "waiting_peer"
            status_text = "已连云端 · 等待队友上线"
            tone = "info"
            peer_id = ""
            peer_name = ""

        return PeerSyncSnapshot(
            configured=True,
            enabled=bool(self._config.enabled),
            state=state,
            self_device_id=self._device_id,
            self_device_name=self._device_name,
            room_id=self._room_id,
            peer_device_id=peer_id,
            peer_device_name=peer_name,
            online_peer_count=count,
            active_peers=tuple(online_peers),
            last_rtt_ms=self._last_rtt_ms,
            last_error=self._last_error,
            status_text=status_text,
            tone=tone,
        )

    def snapshot(self) -> PeerSyncSnapshot:
        with self._lock:
            return self._compute_snapshot_locked()

    def _emit_snapshot(self) -> None:
        with self._lock:
            snap = self._compute_snapshot_locked()
            cb = self._on_snapshot
        if cb is not None:
            try:
                cb(snap)
            except Exception:
                pass

    def start(self) -> bool:
        """Start the background MQTT daemon connection (non-blocking, fail-independent)."""
        if not self._config.enabled:
            self._emit_snapshot()
            return False
        with self._lock:
            if self._started:
                return True
            lwt_topic = presence_topic(self._room_id, self._device_id)
            lwt_payload = self._build_presence_bytes(online=False, seq=_LWT_PRESENCE_SEQ)
            try:
                client = self._client_factory(
                    self._client_id, self._config, lwt_topic, lwt_payload
                )
            except Exception as exc:
                self._last_error = type(exc).__name__
                self._started = False
                snap_needed = True
            else:
                client.on_connect = self._on_connect
                client.on_disconnect = self._on_disconnect
                client.on_message = self._on_message
                self._client = client
                self._started = True
                self._last_error = ""
                snap_needed = True
        if not self._started:
            if snap_needed:
                self._emit_snapshot()
            return False

        try:
            connect_async = getattr(client, "connect_async", None)
            if callable(connect_async):
                connect_async(
                    self._config.broker_host,
                    self._config.broker_port,
                    keepalive=self._config.keepalive_s,
                )
            else:
                client.connect(
                    self._config.broker_host,
                    self._config.broker_port,
                    keepalive=self._config.keepalive_s,
                )
            client.loop_start()
        except Exception as exc:
            with self._lock:
                self._broker_connected = False
                self._last_error = type(exc).__name__
            self._emit_snapshot()
            return False

        self._emit_snapshot()
        return True

    def stop(self) -> None:
        """Publish clean offline presence and tear down the MQTT background loop."""
        with self._lock:
            client = self._client
            was_connected = self._broker_connected
            self._started = False
            self._broker_connected = False
            self._session_taken_over = False
            self._client = None
            pending = list(self._pending_acks.values())
            self._pending_acks.clear()
        for ev, _sent, _holder in pending:
            ev.set()

        if client is not None:
            if was_connected:
                try:
                    offline_bytes = self._build_presence_bytes(
                        online=False, seq=_CLEAN_OFFLINE_SEQ
                    )
                    info = client.publish(
                        presence_topic(self._room_id, self._device_id),
                        payload=offline_bytes,
                        qos=1,
                        retain=True,
                    )
                    wait_fn = getattr(info, "wait_for_publish", None)
                    if callable(wait_fn):
                        wait_fn(timeout=1.0)
                except Exception:
                    pass

            def _teardown_client() -> None:
                try:
                    client.disconnect()
                except Exception:
                    pass
                try:
                    client.loop_stop()
                except Exception:
                    pass

            teardown = threading.Thread(
                target=_teardown_client,
                name="guance-peer-sync-stop",
                daemon=True,
            )
            teardown.start()
            teardown.join(timeout=1.5)
            if teardown.is_alive():
                sock_fn = getattr(client, "socket", None)
                if callable(sock_fn):
                    try:
                        sock = sock_fn()
                        if sock is not None:
                            sock.close()
                    except Exception:
                        pass
                teardown.join(timeout=0.3)
        self._emit_snapshot()

    def _on_connect(self, client: Any, _userdata: Any, _flags: Any, reason_code: Any, _props: Any = None) -> None:
        if not _rc_is_success(reason_code):
            with self._lock:
                self._broker_connected = False
                self._last_error = f"connect_rejected:{reason_code}"
            self._emit_snapshot()
            return

        root = _topic_root(self._room_id)
        try:
            client.subscribe(
                [
                    (f"{root}/presence/+", 1),
                    (f"{root}/cmd/{self._device_id}", 1),
                    (f"{root}/ack/{self._device_id}", 1),
                    (f"{root}/sync/{self._device_id}/+", 1),
                ]
            )
            with self._lock:
                self._presence_seq += 1
                seq = self._presence_seq
                self._broker_connected = True
                self._session_taken_over = False
                self._last_error = ""
            online_bytes = self._build_presence_bytes(online=True, seq=seq)
            client.publish(
                presence_topic(self._room_id, self._device_id),
                payload=online_bytes,
                qos=1,
                retain=True,
            )
        except Exception as exc:
            with self._lock:
                self._broker_connected = False
                self._last_error = type(exc).__name__
        self._emit_snapshot()

    def _on_disconnect(self, _client: Any, _userdata: Any, *args: Any) -> None:
        # paho-mqtt v2 passes (disconnect_flags, reason_code, properties)
        reason_code = args[1] if len(args) >= 2 else (args[0] if args else None)
        taken_over = _rc_is_session_taken_over(reason_code)
        should_log_taken_over = False
        now_mono = self._mono()
        with self._lock:
            was_started = self._started
            self._broker_connected = False
            if was_started and taken_over:
                self._session_taken_over = True
                self._last_error = f"session_taken_over:142 {_DUPLICATE_CLIENT_ID_HINT}"
                if now_mono - self._last_taken_over_log_mono >= _CLOCK_SKEW_LOG_INTERVAL_SECONDS:
                    self._last_taken_over_log_mono = now_mono
                    should_log_taken_over = True
            elif was_started and not _rc_is_success(reason_code):
                self._session_taken_over = False
                self._last_error = f"disconnected:{reason_code}"
        if should_log_taken_over:
            logger.warning(
                "[peer_sync] session_taken_over (rc=142, client=%s): %s",
                self._client_id[:16],
                _DUPLICATE_CLIENT_ID_HINT,
            )
        self._emit_snapshot()

    def _on_message(self, _client: Any, _userdata: Any, msg: Any) -> None:
        topic = str(getattr(msg, "topic", "") or "")
        payload = bytes(getattr(msg, "payload", b"") or b"")
        root = _topic_root(self._room_id)
        if not topic.startswith(root + "/"):
            return
        rel = topic[len(root) + 1 :]
        parts = rel.split("/")
        if len(parts) < 2:
            return
        channel = parts[0]

        try:
            if channel == "presence" and len(parts) == 2:
                self._handle_presence(topic, parts[1], payload)
            elif channel == "cmd" and len(parts) == 2 and parts[1] == self._device_id:
                self._handle_command(topic, payload)
            elif channel == "ack" and len(parts) == 2 and parts[1] == self._device_id:
                self._handle_ack(topic, payload)
            elif channel == "sync" and len(parts) == 3 and parts[1] == self._device_id:
                self._handle_sync(topic, parts[2], payload)
        except PeerClockSkewError as exc:
            # Fail-closed: still reject out-of-window packets, but surface a secret-free clock-skew warning.
            self._record_clock_skew(channel, exc.skew_seconds)
            return
        except (PeerCryptoError, PeerPayloadRejectedError, PeerSyncError):
            # Fail-closed: silently drop unauthenticated, tampered, or disallowed packets.
            return
        except Exception:
            return

    def _record_clock_skew(self, channel: str, skew_s: float) -> None:
        abs_skew = int(round(abs(float(skew_s))))
        err_token = f"clock_skew:{abs_skew}s"
        now_mono = self._mono()
        should_log = False
        changed = False
        with self._lock:
            if self._clock_skew_error != err_token or self._last_error != err_token:
                self._clock_skew_error = err_token
                self._last_error = err_token
                changed = True
            if now_mono - self._last_clock_skew_log_mono >= _CLOCK_SKEW_LOG_INTERVAL_SECONDS:
                self._last_clock_skew_log_mono = now_mono
                should_log = True
        if should_log:
            logger.warning(
                "[peer_sync] clock_skew_suspected channel=%s skew_s=%+d (replay window exceeded; sync system clock)",
                channel,
                int(round(float(skew_s))),
            )
        if changed:
            self._emit_snapshot()

    def _clear_clock_skew(self) -> None:
        changed = False
        with self._lock:
            if self._clock_skew_error:
                self._clock_skew_error = ""
                if self._last_error.startswith("clock_skew:"):
                    self._last_error = ""
                changed = True
        if changed:
            self._emit_snapshot()

    def _handle_presence(self, topic: str, topic_device_id: str, payload: bytes) -> None:
        env = self._codec.decrypt(
            topic, payload, enforce_replay=False, allow_retained_age=True
        )
        sender_id = str(env["sender"])
        if sender_id != topic_device_id or sender_id == self._device_id:
            return
        if env["type"] != "presence":
            return
        body = env["body"]
        boot_id = str(env["boot"])
        seq = int(env["seq"])
        ts = float(env["ts"])

        online = bool(body.get("online", False))
        is_normal_online = online and seq not in (_LWT_PRESENCE_SEQ, _CLEAN_OFFLINE_SEQ)

        changed = False
        with self._lock:
            prev = self._peer_versions.get(sender_id)
            last_online_entry = self._peer_last_online_seq.get(sender_id)
            last_online_seq = (
                last_online_entry[1]
                if last_online_entry is not None and last_online_entry[0] == boot_id
                else 0
            )
            if prev is not None:
                prev_boot, prev_seq, prev_ts = prev
                if boot_id == prev_boot:
                    if seq < prev_seq:
                        allow_lwt_reconnect = (
                            prev_seq == _LWT_PRESENCE_SEQ
                            and is_normal_online
                            and seq > last_online_seq
                            and ts >= prev_ts
                        )
                        if not allow_lwt_reconnect:
                            return
                elif ts + 5.0 < prev_ts:
                    return
            self._peer_versions[sender_id] = (boot_id, seq, ts)
            if is_normal_online:
                if seq > last_online_seq:
                    self._peer_last_online_seq[sender_id] = (boot_id, seq)
            elif last_online_entry is not None and last_online_entry[0] != boot_id:
                self._peer_last_online_seq.pop(sender_id, None)
            presence = PeerPresence(
                device_id=sender_id,
                device_name=str(body.get("device_name") or sender_id[:8]).strip()[:_MAX_PRESENCE_NAME_LEN],
                online=online,
                app_version=str(body.get("app_version") or "").strip()[:32],
                updated_at=ts,
                boot_id=boot_id,
            )
            if self._peers.get(sender_id) != presence:
                self._peers[sender_id] = presence
                changed = True
        if changed:
            self._emit_snapshot()

    def _send_ack(self, target_device_id: str, ack_msg_id: str, *, ok: bool, reason: str) -> None:
        topic = ack_topic(self._room_id, target_device_id)
        with self._ack_tx_lock:
            with self._lock:
                client = self._client
                connected = self._broker_connected
            if client is None or not connected:
                return
            wire, _ = self._codec.encrypt(
                topic,
                self._device_id,
                "ack",
                {
                    "ack_msg_id": str(ack_msg_id),
                    "ok": bool(ok),
                    "reason": str(reason or "")[:96],
                },
            )
            client.publish(topic, payload=wire, qos=1, retain=False)

    def _handle_command(self, topic: str, payload: bytes) -> None:
        env = self._codec.decrypt(topic, payload, enforce_replay=True, allow_retained_age=False)
        self._clear_clock_skew()
        sender_id = str(env["sender"])
        if sender_id == self._device_id:
            return
        msg_type = str(env["type"])
        msg_id = str(env["id"])
        body = dict(env["body"])

        if msg_type == "ping":
            self._send_ack(sender_id, msg_id, ok=True, reason="pong")
            return

        with self._lock:
            cb = self._on_command
            snap = self._compute_snapshot_locked()
        if snap.state == "conflict":
            self._send_ack(sender_id, msg_id, ok=False, reason="room_conflict")
            return
        if cb is None:
            self._send_ack(sender_id, msg_id, ok=False, reason="no_handler")
            return

        cmd = PeerCommand(
            msg_id=msg_id,
            sender_id=sender_id,
            target_id=self._device_id,
            msg_type=msg_type,
            payload=body,
            sent_at=float(env["ts"]),
            sender_boot_id=str(env.get("boot") or ""),
        )
        try:
            result = cb(cmd)
        except Exception as exc:
            self._send_ack(sender_id, msg_id, ok=False, reason=f"handler_error:{type(exc).__name__}")
            return
        if result is None:
            self._send_ack(sender_id, msg_id, ok=True, reason="ok")
        else:
            self._send_ack(sender_id, msg_id, ok=bool(result[0]), reason=str(result[1] or ""))

    def _handle_ack(self, topic: str, payload: bytes) -> None:
        env = self._codec.decrypt(topic, payload, enforce_replay=True, allow_retained_age=False)
        self._clear_clock_skew()
        sender_id = str(env["sender"])
        if sender_id == self._device_id or env["type"] != "ack":
            return
        body = env["body"]
        ack_msg_id = str(body.get("ack_msg_id") or "").strip()
        if not ack_msg_id:
            return
        now_mono = self._mono()
        rtt_updated = False
        with self._lock:
            pending = self._pending_acks.pop(ack_msg_id, None)
            if pending is not None:
                ev, sent_mono, holder = pending
                rtt_ms = max(0.0, (now_mono - sent_mono) * 1000.0)
                ack = PeerAck(
                    ack_msg_id=ack_msg_id,
                    sender_id=sender_id,
                    ok=bool(body.get("ok", False)),
                    reason=str(body.get("reason") or ""),
                    rtt_ms=rtt_ms,
                )
                holder.append(ack)
                if ack.ok:
                    self._last_rtt_ms = rtt_ms
                    rtt_updated = True
                ev.set()
        if rtt_updated:
            self._emit_snapshot()

    def _handle_sync(self, topic: str, transfer_id: str, payload: bytes) -> None:
        env = self._codec.decrypt(topic, payload, enforce_replay=True, allow_retained_age=False)
        self._clear_clock_skew()
        sender_id = str(env["sender"])
        if sender_id == self._device_id:
            return
        msg_type = str(env["type"])
        body = env["body"]
        if str(body.get("transfer_id") or "") != transfer_id:
            return

        with self._lock:
            snap = self._compute_snapshot_locked()
            blob_cb = self._on_blob
        if snap.state == "conflict":
            self._send_ack(sender_id, transfer_id, ok=False, reason="room_conflict")
            return

        if msg_type == "chunk_meta":
            blob, status = self._reassembler.handle_meta(sender_id, body)
            if status not in ("accepted", "ok"):
                self._send_ack(sender_id, transfer_id, ok=False, reason=status)
                return
            if blob is not None:
                if blob_cb is not None:
                    blob_cb(blob)
                self._send_ack(sender_id, transfer_id, ok=True, reason="blob_ok")
        elif msg_type == "chunk_data":
            blob, status = self._reassembler.handle_chunk(sender_id, body)
            if status == "partial":
                return
            if blob is None:
                self._send_ack(sender_id, transfer_id, ok=False, reason=status)
                return
            if blob_cb is not None:
                blob_cb(blob)
            self._send_ack(sender_id, transfer_id, ok=True, reason="blob_ok")

    def _resolve_active_target(self, explicit_target: str | None) -> str:
        with self._lock:
            if not self._started or not self._broker_connected or self._client is None:
                raise PeerSyncError("transport_offline")
            snap = self._compute_snapshot_locked()
            if snap.state == "conflict":
                raise PeerSyncError("room_conflict_too_many_peers")
            if explicit_target:
                return validate_device_id(explicit_target)
            if not snap.peer_device_id:
                raise PeerSyncError("no_active_peer")
            return snap.peer_device_id

    def send_command(
        self,
        msg_type: str,
        payload: Mapping[str, Any] | None = None,
        *,
        target_device_id: str | None = None,
        wait_ack: bool = False,
        timeout_s: float = 5.0,
    ) -> PeerAck | None:
        """Encrypt and publish one point-to-point command to the active peer."""
        target = self._resolve_active_target(target_device_id)
        topic = cmd_topic(self._room_id, target)

        ev: threading.Event | None = None
        holder: list[PeerAck] = []
        with self._cmd_tx_lock:
            wire, msg_id = self._codec.encrypt(
                topic, self._device_id, msg_type, dict(payload or {})
            )
            with self._lock:
                client = self._client
                if client is None or not self._broker_connected:
                    raise PeerSyncError("transport_offline")
                if wait_ack:
                    ev = threading.Event()
                    self._pending_acks[msg_id] = (ev, self._mono(), holder)

            try:
                client.publish(topic, payload=wire, qos=1, retain=False)
            except Exception as exc:
                if wait_ack:
                    with self._lock:
                        self._pending_acks.pop(msg_id, None)
                raise PeerSyncError(f"publish_failed:{type(exc).__name__}") from exc

        if not wait_ack or ev is None:
            return None
        signaled = ev.wait(timeout=max(0.1, float(timeout_s)))
        with self._lock:
            self._pending_acks.pop(msg_id, None)
        if not signaled or not holder:
            return PeerAck(ack_msg_id=msg_id, sender_id=target, ok=False, reason="timeout")
        return holder[0]

    def ping_peer(self, *, timeout_s: float = 5.0) -> PeerAck:
        """Send an encrypted transport-only ping and return the verified RTT ack."""
        try:
            ack = self.send_command("ping", {"probe": "rtt"}, wait_ack=True, timeout_s=timeout_s)
        except PeerSyncError as exc:
            return PeerAck(ack_msg_id="", sender_id="", ok=False, reason=str(exc))
        assert ack is not None
        return ack

    def send_blob(
        self,
        kind: str,
        data: bytes,
        *,
        target_device_id: str | None = None,
        wait_ack: bool = True,
        timeout_s: float = 15.0,
    ) -> PeerAck | None:
        """Encrypt and send a binary payload in verified 48 KiB E2EE MQTT chunks."""
        clean_kind = str(kind or "").strip()[:64]
        if not clean_kind:
            raise PeerSyncError("blob kind must be non-empty")
        raw = bytes(data)
        if len(raw) > MAX_BLOB_BYTES:
            raise PeerSyncError(f"blob exceeds {MAX_BLOB_BYTES} bytes ({len(raw)})")

        target = self._resolve_active_target(target_device_id)
        transfer_id = uuid4().hex[:20]
        topic = sync_topic(self._room_id, target, transfer_id)
        digest = hashlib.sha256(raw).hexdigest()
        total_chunks = (
            0
            if len(raw) == 0
            else (len(raw) + MAX_CHUNK_RAW_BYTES - 1) // MAX_CHUNK_RAW_BYTES
        )

        ev: threading.Event | None = None
        holder: list[PeerAck] = []
        with self._sync_tx_lock:
            with self._lock:
                client = self._client
                if client is None or not self._broker_connected:
                    raise PeerSyncError("transport_offline")
                if wait_ack:
                    ev = threading.Event()
                    self._pending_acks[transfer_id] = (ev, self._mono(), holder)

            try:
                meta_wire, _ = self._codec.encrypt(
                    topic,
                    self._device_id,
                    "chunk_meta",
                    {
                        "transfer_id": transfer_id,
                        "kind": clean_kind,
                        "total_bytes": len(raw),
                        "total_chunks": total_chunks,
                        "chunk_size": MAX_CHUNK_RAW_BYTES,
                        "sha256": digest,
                    },
                )
                client.publish(topic, payload=meta_wire, qos=1, retain=False)
                for idx in range(total_chunks):
                    start = idx * MAX_CHUNK_RAW_BYTES
                    chunk = raw[start : start + MAX_CHUNK_RAW_BYTES]
                    chunk_wire, _ = self._codec.encrypt(
                        topic,
                        self._device_id,
                        "chunk_data",
                        {
                            "transfer_id": transfer_id,
                            "index": idx,
                            "b64": base64.b64encode(chunk).decode("ascii"),
                        },
                    )
                    client.publish(topic, payload=chunk_wire, qos=1, retain=False)
            except Exception as exc:
                if wait_ack:
                    with self._lock:
                        self._pending_acks.pop(transfer_id, None)
                raise PeerSyncError(f"blob_publish_failed:{type(exc).__name__}") from exc

        if not wait_ack or ev is None:
            return None
        signaled = ev.wait(timeout=max(0.1, float(timeout_s)))
        with self._lock:
            self._pending_acks.pop(transfer_id, None)
        if not signaled or not holder:
            return PeerAck(ack_msg_id=transfer_id, sender_id=target, ok=False, reason="timeout")
        return holder[0]


__all__ = [
    "ChunkReassembler",
    "EmqxMqttTransport",
    "ack_topic",
    "cmd_topic",
    "presence_topic",
    "sync_topic",
]
