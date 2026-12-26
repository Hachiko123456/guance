"""Real-time bidirectional E2EE settled win-stats synchronization coordinator.

Strictly depends ONLY on ``guance.ports.peer_sync`` and the Python standard
library (zero ``guance.infrastructure`` imports). Reuses ``PeerSyncService``'s
existing ``register_blob_handler("win_stats_sync_v1", ...)`` and
``send_blob("win_stats_sync_v1", ..., wait_ack=False)`` over the unmodified
``TRANSPORT_MESSAGE_TYPES`` chunked ChaCha20-Poly1305 E2EE transport.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
import hashlib
import json
import threading
from typing import Any

from guance.ports.peer_sync import (
    FORBIDDEN_PAYLOAD_KEYS,
    PeerBlob,
    PeerPayloadRejectedError,
    PeerSyncError,
    PeerSyncSnapshot,
    SECRET_FORBIDDEN_PAYLOAD_KEYS,
    validate_peer_payload,
)

WIN_STATS_SYNC_BLOB_KIND = "win_stats_sync_v1"
WIN_STATS_SYNC_SCHEMA = "guance.win_stats_sync.v1"
WIN_STATS_SYNC_SCHEMA_VERSION = 1
MAX_WIN_STATS_SYNC_BLOB_BYTES = 256 * 1024  # 256 KiB hard fail-closed cap
RECONNECT_CATCHUP_LIMIT = 50
_WIN_STATS_ALLOWED_TYPES = frozenset({WIN_STATS_SYNC_BLOB_KIND})
_WIN_STATS_FORBIDDEN_KEYS = (
    FORBIDDEN_PAYLOAD_KEYS
    | SECRET_FORBIDDEN_PAYLOAD_KEYS
    | frozenset({"capture_rel_path", "replay_rel_path"})
)
_MAX_SENT_DIGEST_CACHE = 256


def _connected_epoch_key(snap: PeerSyncSnapshot | None) -> tuple[str, str] | None:
    if snap is None:
        return None
    if str(getattr(snap, "state", "") or "") != "connected":
        return None
    if int(getattr(snap, "online_peer_count", 0) or 0) < 1:
        return None
    peer_id = str(getattr(snap, "peer_device_id", "") or "").strip()
    if not peer_id:
        return None
    room_id = str(getattr(snap, "room_id", "") or "").strip()
    return (room_id, peer_id)


def _encode_sync_document(doc: Mapping[str, Any]) -> bytes:
    validate_peer_payload(
        WIN_STATS_SYNC_BLOB_KIND,
        doc,
        allowed_types=_WIN_STATS_ALLOWED_TYPES,
        forbidden_keys=_WIN_STATS_FORBIDDEN_KEYS,
        max_depth=6,
        max_nodes=16384,
    )
    raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(raw) > MAX_WIN_STATS_SYNC_BLOB_BYTES:
        raise PeerPayloadRejectedError(
            f"win_stats_sync_v1 payload exceeds {MAX_WIN_STATS_SYNC_BLOB_BYTES} bytes ({len(raw)})"
        )
    return raw


class PeerWinStatsSyncCoordinator:
    """Async non-blocking settled match summary publisher + fail-closed merger."""

    def __init__(
        self,
        peer_sync: Any,
        store: Any,
        *,
        on_remote_merged: Callable[[int], None] | None = None,
        log: Any | None = None,
    ) -> None:
        self._peer_sync = peer_sync
        self._store = store
        self._on_remote_merged = on_remote_merged
        self._log = log

        self._cond = threading.Condition(threading.Lock())
        self._closed = False
        self._queue: deque[tuple[str, str, str, int]] = deque()
        self._in_flight = 0
        self._worker: threading.Thread | None = None

        self._active_connected_key: tuple[str, str] | None = None
        self._sent_match_digests: OrderedDict[tuple[str, str], str] = OrderedDict()

        self._tx_single_count = 0
        self._tx_catchup_count = 0
        self._tx_error_count = 0
        self._rx_merged_matches = 0
        self._rx_rejected_count = 0

        reg_blob = getattr(self._peer_sync, "register_blob_handler", None)
        if callable(reg_blob):
            reg_blob(WIN_STATS_SYNC_BLOB_KIND, self._handle_inbound_blob)
        add_listener = getattr(self._peer_sync, "add_snapshot_listener", None)
        if callable(add_listener):
            add_listener(self._on_peer_snapshot)

        # If transport is already connected at attach time, trigger catch-up once.
        try:
            initial_snap = self._peer_sync.snapshot()
        except Exception:
            initial_snap = None
        if initial_snap is not None:
            self._on_peer_snapshot(initial_snap)

    @property
    def stats(self) -> dict[str, int]:
        with self._cond:
            return {
                "tx_single_count": self._tx_single_count,
                "tx_catchup_count": self._tx_catchup_count,
                "tx_error_count": self._tx_error_count,
                "rx_merged_matches": self._rx_merged_matches,
                "rx_rejected_count": self._rx_rejected_count,
            }

    def _ensure_worker_locked(self) -> None:
        if self._closed:
            return
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="guance-peer-win-stats-sync",
                daemon=True,
            )
            self._worker.start()

    def notify_local_match_settled(self, session_id: str, game_id: str) -> bool:
        """Schedule a non-blocking single-match push if a peer is currently online."""
        sid = str(session_id or "").strip()
        gid = str(game_id or "").strip()
        if not sid or not gid:
            return False
        try:
            snap = self._peer_sync.snapshot()
        except Exception:
            return False
        if _connected_epoch_key(snap) is None:
            return False
        with self._cond:
            if self._closed:
                return False
            self._queue.append(("single", sid, gid, 1))
            self._ensure_worker_locked()
            self._cond.notify()
            return True

    def _on_peer_snapshot(self, snap: PeerSyncSnapshot) -> None:
        key = _connected_epoch_key(snap)
        with self._cond:
            if self._closed:
                return
            if key is None:
                self._active_connected_key = None
                self._sent_match_digests.clear()
                return
            if key == self._active_connected_key:
                return
            self._active_connected_key = key
            self._sent_match_digests.clear()
            self._queue.append(("catchup", key[0], key[1], RECONNECT_CATCHUP_LIMIT))
            self._ensure_worker_locked()
            self._cond.notify()

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._closed and not self._queue:
                    self._cond.wait(timeout=30.0)
                    if not self._queue and not self._closed:
                        # Exit idle daemon thread cleanly; respawned on next task.
                        self._worker = None
                        return
                if self._closed:
                    self._queue.clear()
                    self._worker = None
                    self._cond.notify_all()
                    return
                task = self._queue.popleft()
                self._in_flight += 1
            try:
                self._execute_outbound_task(task)
            finally:
                with self._cond:
                    self._in_flight = max(0, self._in_flight - 1)
                    if not self._queue and self._in_flight == 0:
                        self._cond.notify_all()

    def _execute_outbound_task(self, task: tuple[str, str, str, int]) -> None:
        mode, arg1, arg2, limit = task
        export_fn = getattr(self._store, "export_local_settled_matches", None)
        if not callable(export_fn):
            return
        try:
            snap = self._peer_sync.snapshot()
        except Exception:
            return
        if _connected_epoch_key(snap) is None:
            return
        try:
            if mode == "single":
                doc = export_fn(session_id=arg1, game_id=arg2, limit=1)
                if not isinstance(doc, Mapping) or not doc.get("matches"):
                    return
                match_payload = doc["matches"][0]
                digest = hashlib.sha256(
                    json.dumps(match_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest()
                with self._cond:
                    if self._sent_match_digests.get((arg1, arg2)) == digest:
                        return
                raw = _encode_sync_document(doc)
                self._peer_sync.send_blob(WIN_STATS_SYNC_BLOB_KIND, raw, wait_ack=False)
                with self._cond:
                    self._sent_match_digests[(arg1, arg2)] = digest
                    self._sent_match_digests.move_to_end((arg1, arg2))
                    while len(self._sent_match_digests) > _MAX_SENT_DIGEST_CACHE:
                        self._sent_match_digests.popitem(last=False)
                    self._tx_single_count += 1
            elif mode == "catchup":
                current_limit = max(1, min(RECONNECT_CATCHUP_LIMIT, int(limit)))
                doc = None
                raw = b""
                while current_limit >= 1:
                    candidate = export_fn(limit=current_limit)
                    if not isinstance(candidate, Mapping) or not candidate.get("matches"):
                        return
                    try:
                        raw = _encode_sync_document(candidate)
                        doc = candidate
                        break
                    except PeerPayloadRejectedError:
                        if current_limit <= 1:
                            raise
                        current_limit = max(1, current_limit // 2)
                if doc is None or not raw:
                    return
                self._peer_sync.send_blob(WIN_STATS_SYNC_BLOB_KIND, raw, wait_ack=False)
                with self._cond:
                    for item in doc.get("matches", ()):
                        if isinstance(item, Mapping):
                            sid = str(item.get("session_id") or "").strip()
                            gid = str(item.get("game_id") or "").strip()
                            if sid and gid:
                                d = hashlib.sha256(
                                    json.dumps(item, ensure_ascii=False, sort_keys=True).encode("utf-8")
                                ).hexdigest()
                                self._sent_match_digests[(sid, gid)] = d
                                self._sent_match_digests.move_to_end((sid, gid))
                    while len(self._sent_match_digests) > _MAX_SENT_DIGEST_CACHE:
                        self._sent_match_digests.popitem(last=False)
                    self._tx_catchup_count += 1
        except Exception:
            # Never disrupt gameplay or settlement; reconnect catch-up reconciles later.
            with self._cond:
                self._tx_error_count += 1

    def _handle_inbound_blob(self, blob: PeerBlob) -> None:
        with self._cond:
            if self._closed:
                return
        if str(getattr(blob, "kind", "") or "") != WIN_STATS_SYNC_BLOB_KIND:
            return
        raw = getattr(blob, "data", b"")
        sender_id = str(getattr(blob, "sender_id", "") or "").strip()
        if (
            not sender_id
            or not isinstance(raw, (bytes, bytearray))
            or len(raw) == 0
            or len(raw) > MAX_WIN_STATS_SYNC_BLOB_BYTES
        ):
            self._record_rejection("size_or_sender_invalid")
            return
        try:
            doc = json.loads(bytes(raw).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._record_rejection("invalid_json")
            return
        if not isinstance(doc, Mapping):
            self._record_rejection("non_object_json")
            return
        merge_fn = getattr(self._store, "merge_peer_settled_matches", None)
        if not callable(merge_fn):
            return
        try:
            merged = int(merge_fn(sender_id, doc) or 0)
        except (PeerSyncError, ValueError, TypeError) as exc:
            self._record_rejection(type(exc).__name__)
            return
        except Exception as exc:
            self._record_rejection(f"unexpected:{type(exc).__name__}")
            return
        if merged > 0:
            with self._cond:
                self._rx_merged_matches += merged
                cb = self._on_remote_merged
            if self._log is not None:
                try:
                    self._log.write(
                        "peer_win_stats_merged",
                        sender_short_id=sender_id[:8],
                        merged_games=merged,
                    )
                except Exception:
                    pass
            if callable(cb):
                try:
                    cb(merged)
                except Exception:
                    pass

    def _record_rejection(self, reason: str) -> None:
        with self._cond:
            self._rx_rejected_count += 1
        if self._log is not None:
            try:
                self._log.write(
                    "peer_win_stats_rejected",
                    level="WARNING",
                    reason=str(reason or "")[:64],
                )
            except Exception:
                pass

    def wait_idle(self, timeout_s: float = 3.0) -> bool:
        """Wait for queued outbound sync tasks to drain (primarily for deterministic tests)."""
        with self._cond:
            return self._cond.wait_for(
                lambda: self._closed or (not self._queue and self._in_flight == 0),
                timeout=max(0.05, float(timeout_s)),
            )

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._queue.clear()
            worker = self._worker
            self._cond.notify_all()
        unreg_blob = getattr(self._peer_sync, "unregister_blob_handler", None)
        if callable(unreg_blob):
            try:
                unreg_blob(WIN_STATS_SYNC_BLOB_KIND)
            except Exception:
                pass
        rm_listener = getattr(self._peer_sync, "remove_snapshot_listener", None)
        if callable(rm_listener):
            try:
                rm_listener(self._on_peer_snapshot)
            except Exception:
                pass
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=1.5)


__all__ = [
    "MAX_WIN_STATS_SYNC_BLOB_BYTES",
    "PeerWinStatsSyncCoordinator",
    "RECONNECT_CATCHUP_LIMIT",
    "WIN_STATS_SYNC_BLOB_KIND",
    "WIN_STATS_SYNC_SCHEMA",
    "WIN_STATS_SYNC_SCHEMA_VERSION",
]
