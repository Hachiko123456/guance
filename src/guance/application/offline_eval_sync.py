"""Non-blocking reliable peer observation sync for explicit offline evaluation.

Used ONLY when explicit offline evaluation mode (``GUANCE_OFFLINE_EVAL_SYNC=1``
targeting a self-hosted offline ``rlcard-guandan`` evaluation server, never live
WeChat/Tencent sessions) is enabled. Strictly depends only on ``guance.ports``,
``guance.domain.cards``, and the Python standard library (zero infrastructure
imports).
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import logging
import math
import threading
import time
from typing import Any

from guance.domain.cards import CardCodecError, card_label, card_parts
from guance.ports.peer_sync import (
    EVAL_OBS_MSG_TYPE,
    PeerCommand,
    PeerPayloadRejectedError,
    PeerSyncError,
    PeerSyncSnapshot,
)

logger = logging.getLogger("guance.offline_eval_sync")

DEFAULT_EVAL_ACK_TIMEOUT_S = 3.0
DEFAULT_INITIAL_BACKOFF_S = 1.0
DEFAULT_MAX_BACKOFF_S = 10.0
VALID_EVAL_PHASES = frozenset({"deal", "playing", "ended"})
_MAX_TRACKED_MATCHES = 64


@dataclass(frozen=True, slots=True)
class EvalObsSnapshot:
    """Immutable seat hand observation exchanged between paired offline eval instances."""

    match_id: str
    seat: int
    phase: str  # "deal" | "playing" | "ended"
    rev: int
    cards: tuple[int, ...]
    level: int = 0
    state_version: int = 0
    remaining: tuple[int, ...] = ()
    sender_id: str = ""
    received_at: float = 0.0
    first_seat: int | None = None
    deal_ts: float = 0.0
    sender_boot_id: str = ""

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "match_id": self.match_id,
            "seat": int(self.seat),
            "phase": self.phase,
            "rev": int(self.rev),
            "cards": list(self.cards),
            "level": int(self.level),
            "state_version": int(self.state_version),
        }
        if len(self.remaining) == 4:
            payload["remaining"] = list(self.remaining)
        if self.first_seat is not None and 0 <= int(self.first_seat) <= 3:
            payload["first_seat"] = int(self.first_seat)
        if isinstance(self.deal_ts, (int, float)) and math.isfinite(self.deal_ts) and self.deal_ts > 0.0:
            payload["deal_ts"] = round(float(self.deal_ts), 3)
        return payload


ObservationCallback = Callable[[EvalObsSnapshot], None]
DeliveryCallback = Callable[[EvalObsSnapshot, bool, str], None]


def _connected_peer_key(snap: PeerSyncSnapshot) -> tuple[str, str] | None:
    if snap.state != "connected" or not snap.peer_device_id:
        return None
    boot_id = ""
    for peer in snap.active_peers:
        if peer.device_id == snap.peer_device_id:
            boot_id = peer.boot_id
            break
    return (snap.peer_device_id, boot_id)


def _format_cards_preview(cards: Sequence[int]) -> str:
    labels: list[str] = []
    for code in cards:
        try:
            labels.append(card_label(code))
        except CardCodecError:
            labels.append(str(code))
    return " ".join(labels)


class OfflineEvalSyncCoordinator:
    """Single-worker reliable snapshot publisher + deduplicated inbound receiver.

    Guarantees:
      - Outbound publishing never blocks the caller or UI thread.
      - Keeps only the latest unacknowledged snapshot (newer ``rev`` supersedes older).
      - Retries retryable errors (``transport_offline``, ``no_active_peer``,
        ``timeout``, ``room_conflict``) with exponential backoff
        ``1s -> 2s -> 4s -> 8s -> 10s`` (capped at ``max_backoff_s``) until
        ``ok`` ACK, newer ``rev``, or match end.
      - Listens to ``PeerSyncSnapshot`` and triggers an immediate resync whenever
        the link enters ``connected`` (or pairs with a restarted/new peer) while
        an active match snapshot exists.
      - Inbound ``eval_obs`` validates schema, ``match_id``, physical card codes,
        and monotonic ``rev`` per ``(sender_id, match_id)`` so duplicate or
        out-of-order packets are ignored idempotently while returning ``(True, "ok")``.
    """

    def __init__(
        self,
        peer_sync: Any,
        *,
        on_peer_observation: ObservationCallback | None = None,
        on_delivery: DeliveryCallback | None = None,
        ack_timeout_s: float = DEFAULT_EVAL_ACK_TIMEOUT_S,
        initial_backoff_s: float = DEFAULT_INITIAL_BACKOFF_S,
        max_backoff_s: float = DEFAULT_MAX_BACKOFF_S,
        clock: Callable[[], float] = time.time,
        mono_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._peer_sync = peer_sync
        self._on_peer_observation = on_peer_observation
        self._on_delivery = on_delivery
        self._ack_timeout_s = max(0.05, float(ack_timeout_s))
        self._initial_backoff_s = max(0.005, float(initial_backoff_s))
        self._max_backoff_s = max(self._initial_backoff_s, float(max_backoff_s))
        self._clock = clock
        self._mono = mono_clock

        self._cond = threading.Condition(threading.Lock())
        self._closed = False
        self._worker: threading.Thread | None = None

        self._generation = 0
        self._active_snapshot: EvalObsSnapshot | None = None
        self._pending_snapshot: EvalObsSnapshot | None = None
        self._pending_retry_allowed = False
        self._backoff_s = self._initial_backoff_s
        self._next_attempt_mono = 0.0
        self._last_acked: tuple[str, int] | None = None

        self._tx_rev_by_match: OrderedDict[str, int] = OrderedDict()
        self._ended_matches: OrderedDict[str, bool] = OrderedDict()
        self._rx_latest_rev: OrderedDict[tuple[str, str], tuple[str, int]] = OrderedDict()

        self._send_attempts = 0
        self._sent_ok_count = 0
        self._retry_count = 0
        self._retry_delays: list[float] = []
        self._rx_accepted_count = 0
        self._rx_ignored_stale_count = 0
        self._reconnect_resync_count = 0

        try:
            initial_snap = self._peer_sync.snapshot()
        except Exception:
            initial_snap = PeerSyncSnapshot()
        self._last_connected_key = _connected_peer_key(initial_snap)

        self._peer_sync.register_command_handler(EVAL_OBS_MSG_TYPE, self._handle_eval_obs)
        add_listener = getattr(self._peer_sync, "add_snapshot_listener", None)
        if callable(add_listener):
            add_listener(self._on_peer_snapshot)
        else:
            set_cb = getattr(self._peer_sync, "set_snapshot_callback", None)
            if callable(set_cb):
                set_cb(self._on_peer_snapshot)

    def set_observation_callback(self, callback: ObservationCallback | None) -> None:
        with self._cond:
            self._on_peer_observation = callback

    def set_delivery_callback(self, callback: DeliveryCallback | None) -> None:
        with self._cond:
            self._on_delivery = callback

    def _ensure_worker_locked(self) -> None:
        if self._closed:
            return
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="guance-eval-obs-sync",
                daemon=True,
            )
            self._worker.start()

    def _bump_tx_rev_locked(self, match_id: str) -> int:
        rev = self._tx_rev_by_match.get(match_id, 0) + 1
        self._tx_rev_by_match[match_id] = rev
        self._tx_rev_by_match.move_to_end(match_id)
        while len(self._tx_rev_by_match) > _MAX_TRACKED_MATCHES:
            self._tx_rev_by_match.popitem(last=False)
        return rev

    def publish_snapshot(
        self,
        *,
        match_id: str,
        seat: int,
        phase: str,
        cards: Sequence[int],
        level: int = 0,
        state_version: int = 0,
        remaining: Sequence[int] | None = None,
        first_seat: int | None = None,
        deal_ts: float = 0.0,
    ) -> EvalObsSnapshot | None:
        """Queue the latest local seat observation for non-blocking reliable E2EE delivery."""
        clean_match_id = str(match_id or "").strip()
        if not clean_match_id or len(clean_match_id) > 96:
            return None
        clean_phase = str(phase or "").strip().lower()
        if clean_phase not in VALID_EVAL_PHASES:
            return None
        if type(seat) is not int or seat not in (-1, 0, 1, 2, 3):
            return None
        if clean_phase == "ended":
            return self.end_match(
                clean_match_id,
                seat=seat,
                level=int(level or 0),
                state_version=int(state_version or 0),
            )

        clean_cards_list: list[int] = []
        for raw_c in cards:
            if type(raw_c) is not int or raw_c < 0:
                return None
            try:
                card_parts(raw_c)
            except CardCodecError:
                return None
            clean_cards_list.append(raw_c)
        if len(clean_cards_list) > 28 or len(clean_cards_list) != len(set(clean_cards_list)):
            return None
        clean_cards = tuple(sorted(clean_cards_list))

        clean_level = int(level) if type(level) is int and 0 <= level <= 13 else 0
        clean_sv = int(state_version) if type(state_version) is int and state_version >= 0 else 0
        clean_first_seat = (
            int(first_seat)
            if type(first_seat) is int and 0 <= first_seat <= 3
            else None
        )
        clean_deal_ts = (
            float(deal_ts)
            if isinstance(deal_ts, (int, float))
            and not isinstance(deal_ts, bool)
            and math.isfinite(float(deal_ts))
            and float(deal_ts) > 0.0
            else 0.0
        )
        clean_remaining: tuple[int, ...] = ()
        if remaining is not None and len(remaining) == 4:
            if all(type(x) is int and 0 <= x <= 28 for x in remaining):
                clean_remaining = tuple(remaining)

        with self._cond:
            if self._closed:
                return None
            if (
                self._active_snapshot is not None
                and self._active_snapshot.match_id == clean_match_id
                and self._active_snapshot.seat == seat
                and self._active_snapshot.phase == clean_phase
                and self._active_snapshot.cards == clean_cards
                and self._active_snapshot.first_seat == clean_first_seat
            ):
                return self._active_snapshot

            rev = self._bump_tx_rev_locked(clean_match_id)
            self._ended_matches.pop(clean_match_id, None)
            snap = EvalObsSnapshot(
                match_id=clean_match_id,
                seat=seat,
                phase=clean_phase,
                rev=rev,
                cards=clean_cards,
                level=clean_level,
                state_version=clean_sv,
                remaining=clean_remaining,
                first_seat=clean_first_seat,
                deal_ts=clean_deal_ts,
            )
            self._active_snapshot = snap
            self._pending_snapshot = snap
            self._pending_retry_allowed = True
            self._generation += 1
            self._backoff_s = self._initial_backoff_s
            self._next_attempt_mono = 0.0
            self._ensure_worker_locked()
            self._cond.notify_all()

        logger.info(
            "[offline_eval_sync] TX queued match_id=%s seat=%d phase=%s rev=%d cards=%d [%s]",
            snap.match_id,
            snap.seat,
            snap.phase,
            snap.rev,
            len(snap.cards),
            _format_cards_preview(snap.cards),
        )
        return snap

    def end_match(
        self,
        match_id: str,
        *,
        seat: int = -1,
        level: int = 0,
        state_version: int = 0,
    ) -> EvalObsSnapshot | None:
        """Stop retries for an ended match and send at most one best-effort ended notice."""
        clean_match_id = str(match_id or "").strip()
        if not clean_match_id:
            return None
        clean_seat = seat if (type(seat) is int and seat in (-1, 0, 1, 2, 3)) else -1
        clean_level = int(level) if type(level) is int and 0 <= level <= 13 else 0
        clean_sv = int(state_version) if type(state_version) is int and state_version >= 0 else 0

        ended_snap: EvalObsSnapshot | None = None
        with self._cond:
            if self._closed:
                return None
            had_prior = (
                clean_match_id in self._tx_rev_by_match
                or (self._active_snapshot is not None and self._active_snapshot.match_id == clean_match_id)
            )
            already_ended = clean_match_id in self._ended_matches
            self._ended_matches[clean_match_id] = True
            self._ended_matches.move_to_end(clean_match_id)
            while len(self._ended_matches) > _MAX_TRACKED_MATCHES:
                self._ended_matches.popitem(last=False)

            if self._active_snapshot is not None and self._active_snapshot.match_id == clean_match_id:
                self._active_snapshot = None
            if self._pending_snapshot is not None and self._pending_snapshot.match_id == clean_match_id:
                self._pending_snapshot = None
                self._pending_retry_allowed = False

            self._generation += 1
            self._backoff_s = self._initial_backoff_s
            self._next_attempt_mono = 0.0

            if had_prior and not already_ended:
                rev = self._bump_tx_rev_locked(clean_match_id)
                ended_snap = EvalObsSnapshot(
                    match_id=clean_match_id,
                    seat=clean_seat,
                    phase="ended",
                    rev=rev,
                    cards=(),
                    level=clean_level,
                    state_version=clean_sv,
                    remaining=(0, 0, 0, 0),
                )
                self._pending_snapshot = ended_snap
                self._pending_retry_allowed = False
                self._ensure_worker_locked()
            self._cond.notify_all()

        if ended_snap is not None:
            logger.info(
                "[offline_eval_sync] TX match_ended match_id=%s seat=%d rev=%d (best-effort reset)",
                ended_snap.match_id,
                ended_snap.seat,
                ended_snap.rev,
            )
        return ended_snap

    def reset(self) -> None:
        """Clear all outbound/inbound match state and cancel any pending retries."""
        with self._cond:
            self._active_snapshot = None
            self._pending_snapshot = None
            self._pending_retry_allowed = False
            self._generation += 1
            self._backoff_s = self._initial_backoff_s
            self._next_attempt_mono = 0.0
            self._last_acked = None
            self._tx_rev_by_match.clear()
            self._ended_matches.clear()
            self._rx_latest_rev.clear()
            self._cond.notify_all()
        logger.debug("[offline_eval_sync] coordinator state reset")

    def close(self) -> None:
        """Unregister transport hooks and stop the background sync worker."""
        try:
            self._peer_sync.unregister_command_handler(EVAL_OBS_MSG_TYPE)
        except Exception:
            pass
        remove_listener = getattr(self._peer_sync, "remove_snapshot_listener", None)
        if callable(remove_listener):
            try:
                remove_listener(self._on_peer_snapshot)
            except Exception:
                pass

        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._active_snapshot = None
            self._pending_snapshot = None
            self._pending_retry_allowed = False
            self._generation += 1
            worker = self._worker
            self._cond.notify_all()

        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=2.0)

    def stats(self) -> dict[str, Any]:
        """Return bounded operational counters for verification and debugging."""
        with self._cond:
            return {
                "active_match_id": self._active_snapshot.match_id if self._active_snapshot else "",
                "active_rev": self._active_snapshot.rev if self._active_snapshot else 0,
                "pending_rev": self._pending_snapshot.rev if self._pending_snapshot else 0,
                "last_acked": self._last_acked,
                "send_attempts": self._send_attempts,
                "sent_ok_count": self._sent_ok_count,
                "retry_count": self._retry_count,
                "retry_delays": tuple(self._retry_delays),
                "rx_accepted_count": self._rx_accepted_count,
                "rx_ignored_stale_count": self._rx_ignored_stale_count,
                "reconnect_resync_count": self._reconnect_resync_count,
            }

    def _on_peer_snapshot(self, snap: PeerSyncSnapshot) -> None:
        """Auto-resync active snapshot whenever peer connection enters ``connected``."""
        new_key = _connected_peer_key(snap)
        resync_snap: EvalObsSnapshot | None = None
        with self._cond:
            if self._closed:
                return
            if new_key is None:
                self._last_connected_key = None
                return
            if new_key == self._last_connected_key:
                return
            self._last_connected_key = new_key
            if self._active_snapshot is not None and self._active_snapshot.phase != "ended":
                self._pending_snapshot = self._active_snapshot
                self._pending_retry_allowed = True
                self._generation += 1
                self._backoff_s = self._initial_backoff_s
                self._next_attempt_mono = 0.0
                self._reconnect_resync_count += 1
                resync_snap = self._active_snapshot
                self._ensure_worker_locked()
                self._cond.notify_all()

        if resync_snap is not None:
            logger.info(
                "[offline_eval_sync] peer connected (%s) -> auto-resync match_id=%s rev=%d",
                new_key[0][:8],
                resync_snap.match_id,
                resync_snap.rev,
            )

    def _send_once(self, snap: EvalObsSnapshot) -> tuple[bool, str, bool]:
        """Send one eval_obs snapshot and return ``(ok, reason, retryable)``."""
        payload = snap.to_payload()
        try:
            ack = self._peer_sync.send_command(
                EVAL_OBS_MSG_TYPE,
                payload,
                wait_ack=True,
                timeout_s=self._ack_timeout_s,
            )
        except PeerPayloadRejectedError as exc:
            return False, f"payload_rejected:{exc}", False
        except PeerSyncError as exc:
            reason = str(exc) or type(exc).__name__
            retryable = (
                reason in {
                    "transport_offline",
                    "no_active_peer",
                    "room_conflict_too_many_peers",
                }
                or reason.startswith("publish_failed:")
            )
            return False, reason, retryable
        except Exception as exc:
            return False, f"send_error:{type(exc).__name__}", False

        if ack is None:
            return False, "timeout", True
        if ack.ok:
            return True, str(ack.reason or "ok"), False
        reason = str(ack.reason or "nack")
        retryable = (
            reason in {
                "timeout",
                "transport_offline",
                "no_active_peer",
                "room_conflict",
                "no_handler",
            }
            or reason.startswith("unhandled_command:")
        )
        return False, reason, retryable

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._closed:
                    pending = self._pending_snapshot
                    if pending is None:
                        self._cond.wait()
                        continue
                    now = self._mono()
                    delay = self._next_attempt_mono - now
                    if delay > 0.0:
                        self._cond.wait(timeout=delay)
                        continue
                    to_send = pending
                    retry_allowed = self._pending_retry_allowed
                    send_generation = self._generation
                    self._send_attempts += 1
                    break
                else:
                    return

            ok, reason, retryable = self._send_once(to_send)

            delivery_cb: DeliveryCallback | None = None
            scheduled_wait: float | None = None
            with self._cond:
                if self._closed:
                    return
                delivery_cb = self._on_delivery
                if self._generation != send_generation or self._pending_snapshot != to_send:
                    # Superseded by a newer rev, match end, reset, or reconnect trigger.
                    if ok:
                        self._sent_ok_count += 1
                        self._last_acked = (to_send.match_id, to_send.rev)
                    continue
                if ok:
                    self._pending_snapshot = None
                    self._backoff_s = self._initial_backoff_s
                    self._next_attempt_mono = 0.0
                    self._last_acked = (to_send.match_id, to_send.rev)
                    self._sent_ok_count += 1
                elif not retry_allowed or not retryable:
                    self._pending_snapshot = None
                    self._backoff_s = self._initial_backoff_s
                    self._next_attempt_mono = 0.0
                else:
                    wait_s = min(self._max_backoff_s, self._backoff_s)
                    self._retry_count += 1
                    if len(self._retry_delays) < 64:
                        self._retry_delays.append(wait_s)
                    self._next_attempt_mono = self._mono() + wait_s
                    self._backoff_s = min(self._max_backoff_s, wait_s * 2.0)
                    scheduled_wait = wait_s

            if ok:
                logger.info(
                    "[offline_eval_sync] TX acked match_id=%s seat=%d phase=%s rev=%d reason=%s",
                    to_send.match_id,
                    to_send.seat,
                    to_send.phase,
                    to_send.rev,
                    reason,
                )
            elif scheduled_wait is not None:
                logger.warning(
                    "[offline_eval_sync] TX retry scheduled match_id=%s rev=%d reason=%s backoff=%.2fs",
                    to_send.match_id,
                    to_send.rev,
                    reason,
                    scheduled_wait,
                )
            else:
                logger.warning(
                    "[offline_eval_sync] TX dropped match_id=%s rev=%d reason=%s",
                    to_send.match_id,
                    to_send.rev,
                    reason,
                )

            if delivery_cb is not None:
                try:
                    delivery_cb(to_send, ok, reason)
                except Exception:
                    pass

    def _handle_eval_obs(self, cmd: PeerCommand) -> tuple[bool, str]:
        """Validate, deduplicate by (sender_id, match_id, rev), dispatch, and ACK."""
        payload = cmd.payload
        if not isinstance(payload, Mapping):
            return (False, "invalid_eval_obs:payload")

        raw_match_id = payload.get("match_id")
        if not isinstance(raw_match_id, str) or not raw_match_id.strip() or len(raw_match_id.strip()) > 96:
            return (False, "invalid_eval_obs:match_id")
        match_id = raw_match_id.strip()

        raw_rev = payload.get("rev")
        if type(raw_rev) is not int or raw_rev < 1:
            return (False, "invalid_eval_obs:rev")
        rev = raw_rev

        raw_seat = payload.get("seat")
        if type(raw_seat) is not int or raw_seat not in (-1, 0, 1, 2, 3):
            return (False, "invalid_eval_obs:seat")
        seat = raw_seat

        raw_phase = payload.get("phase")
        if not isinstance(raw_phase, str) or raw_phase.strip().lower() not in VALID_EVAL_PHASES:
            return (False, "invalid_eval_obs:phase")
        phase = raw_phase.strip().lower()

        raw_cards = payload.get("cards")
        if not isinstance(raw_cards, (list, tuple)) or len(raw_cards) > 28:
            return (False, "invalid_eval_obs:cards")
        cards_list: list[int] = []
        for item in raw_cards:
            if type(item) is not int or item < 0:
                return (False, "invalid_eval_obs:card_code")
            try:
                card_parts(item)
            except CardCodecError:
                return (False, "invalid_eval_obs:card_code")
            cards_list.append(item)
        if len(cards_list) != len(set(cards_list)):
            return (False, "invalid_eval_obs:duplicate_card")
        cards = tuple(sorted(cards_list))

        raw_level = payload.get("level", 0)
        if type(raw_level) is not int or not (0 <= raw_level <= 13):
            return (False, "invalid_eval_obs:level")
        raw_sv = payload.get("state_version", 0)
        if type(raw_sv) is not int or raw_sv < 0:
            return (False, "invalid_eval_obs:state_version")
        raw_rem = payload.get("remaining")
        remaining: tuple[int, ...] = ()
        if raw_rem is not None:
            if (
                not isinstance(raw_rem, (list, tuple))
                or len(raw_rem) != 4
                or any(type(x) is not int or not (0 <= x <= 28) for x in raw_rem)
            ):
                return (False, "invalid_eval_obs:remaining")
            remaining = tuple(raw_rem)

        raw_first_seat = payload.get("first_seat")
        first_seat: int | None = None
        if raw_first_seat is not None:
            if type(raw_first_seat) is not int or raw_first_seat not in range(4):
                return (False, "invalid_eval_obs:first_seat")
            first_seat = raw_first_seat

        raw_deal_ts = payload.get("deal_ts")
        deal_ts = 0.0
        if raw_deal_ts is not None:
            if (
                isinstance(raw_deal_ts, bool)
                or not isinstance(raw_deal_ts, (int, float))
                or not math.isfinite(float(raw_deal_ts))
                or float(raw_deal_ts) < 0.0
            ):
                return (False, "invalid_eval_obs:deal_ts")
            deal_ts = float(raw_deal_ts)

        sender_boot = str(getattr(cmd, "sender_boot_id", "") or "").strip()[:64]
        dedup_key = (cmd.sender_id, match_id)
        prev_entry: tuple[str, int] | None
        with self._cond:
            if self._closed:
                return (False, "coordinator_closed")
            prev_entry = self._rx_latest_rev.get(dedup_key)
            if prev_entry is not None:
                prev_boot, prev_rev = prev_entry
                same_boot = (
                    not sender_boot
                    or not prev_boot
                    or sender_boot == prev_boot
                )
                if same_boot and rev <= prev_rev:
                    self._rx_ignored_stale_count += 1
                    logger.debug(
                        "[offline_eval_sync] RX ignored stale/duplicate sender=%s match_id=%s rev=%d latest=%d",
                        cmd.sender_id[:8],
                        match_id,
                        rev,
                        prev_rev,
                    )
                    return (True, "ok")
            self._rx_latest_rev[dedup_key] = (sender_boot, rev)
            self._rx_latest_rev.move_to_end(dedup_key)
            while len(self._rx_latest_rev) > _MAX_TRACKED_MATCHES:
                self._rx_latest_rev.popitem(last=False)
            on_obs = self._on_peer_observation

        obs = EvalObsSnapshot(
            match_id=match_id,
            seat=seat,
            phase=phase,
            rev=rev,
            cards=cards,
            level=raw_level,
            state_version=raw_sv,
            remaining=remaining,
            sender_id=cmd.sender_id,
            received_at=float(self._clock()),
            first_seat=first_seat,
            deal_ts=deal_ts,
            sender_boot_id=sender_boot,
        )
        try:
            if on_obs is not None:
                on_obs(obs)
        except Exception:
            with self._cond:
                if self._rx_latest_rev.get(dedup_key) == (sender_boot, rev):
                    if prev_entry is None:
                        self._rx_latest_rev.pop(dedup_key, None)
                    else:
                        self._rx_latest_rev[dedup_key] = prev_entry
            raise

        with self._cond:
            self._rx_accepted_count += 1
        logger.info(
            "[offline_eval_sync] RX accepted sender=%s match_id=%s seat=%d phase=%s rev=%d cards=%d [%s]",
            obs.sender_id[:8],
            obs.match_id,
            obs.seat,
            obs.phase,
            obs.rev,
            len(obs.cards),
            _format_cards_preview(obs.cards),
        )
        return (True, "ok")


__all__ = [
    "DEFAULT_EVAL_ACK_TIMEOUT_S",
    "DEFAULT_INITIAL_BACKOFF_S",
    "DEFAULT_MAX_BACKOFF_S",
    "DeliveryCallback",
    "EvalObsSnapshot",
    "ObservationCallback",
    "OfflineEvalSyncCoordinator",
    "VALID_EVAL_PHASES",
]
