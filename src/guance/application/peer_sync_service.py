"""Application-layer lifecycle coordinator for bidirectional E2EE peer transport.

Strictly depends ONLY on ``guance.ports.peer_sync`` (zero infrastructure imports).
By design, this service currently operates in transport-standby mode: it maintains
automatic 2-slot presence discovery and supports explicit connectivity probes
(``ping_peer``) plus pluggable command/blob handler registration, without sending
any gameplay or business payloads automatically.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Mapping

from guance.ports.peer_sync import (
    BlobCallback,
    CommandCallback,
    PeerAck,
    PeerBlob,
    PeerCommand,
    PeerSyncError,
    PeerSyncSnapshot,
    PeerSyncTransport,
    SnapshotCallback,
)


class PeerSyncService:
    """Thread-safe coordinator wrapping an injected ``PeerSyncTransport``."""

    def __init__(
        self,
        transport: PeerSyncTransport | None,
        *,
        on_snapshot: SnapshotCallback | None = None,
    ) -> None:
        self._transport = transport
        self._lock = threading.Lock()
        self._on_snapshot = on_snapshot
        self._snapshot_listeners: list[SnapshotCallback] = []
        self._command_handlers: dict[str, CommandCallback] = {}
        self._blob_handlers: dict[str, BlobCallback] = {}
        self._room_switcher: Callable[[str], bool] | None = None
        self._closed = False
        if self._transport is not None:
            self._transport.set_callbacks(
                on_snapshot=self._handle_snapshot,
                on_command=self._dispatch_command,
                on_blob=self._dispatch_blob,
            )

    @property
    def configured(self) -> bool:
        return self._transport is not None

    def set_snapshot_callback(self, callback: SnapshotCallback | None) -> None:
        with self._lock:
            self._on_snapshot = callback

    def add_snapshot_listener(self, callback: SnapshotCallback) -> None:
        with self._lock:
            if callback not in self._snapshot_listeners:
                self._snapshot_listeners.append(callback)

    def remove_snapshot_listener(self, callback: SnapshotCallback) -> None:
        with self._lock:
            try:
                self._snapshot_listeners.remove(callback)
            except ValueError:
                pass

    def register_command_handler(self, msg_type: str, handler: CommandCallback) -> None:
        clean = str(msg_type or "").strip()
        if not clean:
            raise PeerSyncError("msg_type must be non-empty")
        with self._lock:
            self._command_handlers[clean] = handler

    def unregister_command_handler(self, msg_type: str) -> None:
        with self._lock:
            self._command_handlers.pop(str(msg_type or "").strip(), None)

    def register_blob_handler(self, kind: str, handler: BlobCallback) -> None:
        clean = str(kind or "").strip()
        if not clean:
            raise PeerSyncError("blob kind must be non-empty")
        with self._lock:
            self._blob_handlers[clean] = handler

    def unregister_blob_handler(self, kind: str) -> None:
        with self._lock:
            self._blob_handlers.pop(str(kind or "").strip(), None)

    def start(self) -> bool:
        with self._lock:
            if self._closed:
                return False
            transport = self._transport
        if transport is None:
            self._handle_snapshot(self.snapshot())
            return False
        return bool(transport.start())

    def replace_transport(self, transport: PeerSyncTransport | None) -> bool:
        """Hot-swap the underlying transport cleanly without dropping registered handlers."""
        with self._lock:
            if self._closed:
                return False
            old_transport = self._transport
            self._transport = transport
            if transport is not None:
                transport.set_callbacks(
                    on_snapshot=self._handle_snapshot,
                    on_command=self._dispatch_command,
                    on_blob=self._dispatch_blob,
                )
        if old_transport is not None and old_transport is not transport:
            try:
                old_transport.set_callbacks(on_snapshot=None, on_command=None, on_blob=None)
            except Exception:
                pass
            try:
                old_transport.stop()
            except Exception:
                pass
        if transport is None:
            self._handle_snapshot(self.snapshot())
            return False
        return bool(transport.start())

    def stop(self) -> None:
        with self._lock:
            self._closed = True
            transport = self._transport
        if transport is not None:
            transport.stop()

    def close(self) -> None:
        self.stop()

    def set_room_switcher(self, switcher: Callable[[str], bool] | None) -> None:
        with self._lock:
            self._room_switcher = switcher

    def switch_room(self, room_choice: str) -> bool:
        with self._lock:
            switcher = self._room_switcher
            closed = self._closed
        if closed or switcher is None:
            return False
        return bool(switcher(room_choice))

    def snapshot(self) -> PeerSyncSnapshot:
        transport = self._transport
        if transport is None:
            return PeerSyncSnapshot(
                configured=False,
                enabled=False,
                state="disabled",
                status_text="未配置双机通道",
                tone="neutral",
            )
        return transport.snapshot()

    def ping_peer(self, *, timeout_s: float = 5.0) -> PeerAck:
        """Run an end-to-end encrypted transport ping probe against the active peer."""
        transport = self._transport
        if transport is None:
            return PeerAck(ack_msg_id="", sender_id="", ok=False, reason="not_configured")
        return transport.ping_peer(timeout_s=timeout_s)

    def send_command(
        self,
        msg_type: str,
        payload: Mapping[str, Any] | None = None,
        *,
        target_device_id: str | None = None,
        wait_ack: bool = False,
        timeout_s: float = 5.0,
    ) -> PeerAck | None:
        transport = self._transport
        if transport is None:
            raise PeerSyncError("peer_sync_not_configured")
        return transport.send_command(
            msg_type,
            payload,
            target_device_id=target_device_id,
            wait_ack=wait_ack,
            timeout_s=timeout_s,
        )

    def send_blob(
        self,
        kind: str,
        data: bytes,
        *,
        target_device_id: str | None = None,
        wait_ack: bool = True,
        timeout_s: float = 15.0,
    ) -> PeerAck | None:
        transport = self._transport
        if transport is None:
            raise PeerSyncError("peer_sync_not_configured")
        return transport.send_blob(
            kind,
            data,
            target_device_id=target_device_id,
            wait_ack=wait_ack,
            timeout_s=timeout_s,
        )

    def _handle_snapshot(self, snap: PeerSyncSnapshot) -> None:
        with self._lock:
            cb = self._on_snapshot
            listeners = list(self._snapshot_listeners)
        if cb is not None:
            try:
                cb(snap)
            except Exception:
                pass
        for listener in listeners:
            try:
                listener(snap)
            except Exception:
                pass

    def _dispatch_command(self, cmd: PeerCommand) -> tuple[bool, str] | None:
        with self._lock:
            handler = self._command_handlers.get(cmd.msg_type)
        if handler is None:
            return (False, f"unhandled_command:{cmd.msg_type}")
        return handler(cmd)

    def _dispatch_blob(self, blob: PeerBlob) -> None:
        with self._lock:
            handler = self._blob_handlers.get(blob.kind)
        if handler is not None:
            handler(blob)


__all__ = ["PeerSyncService"]
