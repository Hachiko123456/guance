"""End-to-end verification of offline-eval E2EE seat observation sync from real historical captures.

Read-only with respect to project source and capture files. Feeds real historical
capture frames (``frames.jsonl`` via ``offline_replay`` or ``.mitm`` via
``saved_capture``) through the production ``parse_aggregate`` +
``NormalExchangeLiveSubsetProvider`` + ``GuanceController`` ->
``OfflineEvalSyncCoordinator`` -> E2EE MQTT -> peer ``GuanceController`` ->
``GameState`` pipeline.

Dual verification modes:
  - Mode A (offline deterministic): FakeMqttBroker linking two full GuanceController
    instances, verifying every phase (deal, seat confirm, tribute/return exchange,
    plays, settlement & next-game reset), staggered pre-deal buffering, mid-replay
    ACK loss + disconnect/reconnect recovery, game_id mismatch boundary, MQTT wire
    ciphertext opacity, and DiagnosticLog export sanitization.
  - Mode B (optional real EMQX Cloud TLS 8883): auto-detects local ``emqx_preset.json``;
    if present and safe, runs real TLS 8883 E2EE replay & measures ping/eval_obs RTT.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import secrets
import statistics
import sys
import tempfile
import threading
import time
from typing import Any, Iterator
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
for _p in (str(SRC_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guance.application.controller import GuanceController
from guance.application.offline_eval_sync import (
    EvalObsSnapshot,
    OfflineEvalSyncCoordinator,
    _format_cards_preview,
)
from guance.application.peer_sync_service import PeerSyncService
from guance.bootstrap import _discover_dev_rules_source
from guance.config import app_base_dir, app_paths
from guance.contracts import SourceFrame
from guance.domain.cards import full_deck
from guance.domain.events import DealEvent, OwnSeatCandidateEvent, SettlementEvent
from guance.infrastructure.capture.live_subset import NormalExchangeLiveSubsetProvider
from guance.infrastructure.capture.offline_replay import iter_debug_frames
from guance.infrastructure.model.catalog import ModelCatalog
from guance.infrastructure.protocol.live import GAME_HOST, parse_aggregate
from guance.infrastructure.protocol.saved_capture import iter_game_frames
from guance.infrastructure.sync.emqx_mqtt import (
    EmqxMqttTransport,
    _create_default_paho_client,
    presence_topic,
)
from guance.infrastructure.sync.preset_store import (
    load_peer_sync_preset,
    load_preset_file,
    redact_peer_sync_config,
)
from guance.ports.peer_sync import (
    OFFLINE_EVAL_MESSAGE_TYPES,
    PeerAck,
    PeerSyncConfig,
    SECRET_FORBIDDEN_PAYLOAD_KEYS,
)
from tests.infrastructure.test_peer_sync_mqtt import FakeMqttBroker, FakeMqttClient

_MODE_A_SECRET = "Capture-Verify-Offline-Eval-E2EE-Secret-2026!!"
_DEV_A_OFFLINE = "aaaa1111aaaa1111aaaa1111aaaa1111"
_DEV_B_OFFLINE = "bbbb2222bbbb2222bbbb2222bbbb2222"


# ---------------------------------------------------------------------------
# Minimal Qt-free ViewModel & helpers
# ---------------------------------------------------------------------------

class _FakeSignal:
    def __init__(self) -> None:
        self._slots: list[Any] = []

    def connect(self, fn: Any) -> None:
        self._slots.append(fn)


class _HeadlessViewModel:
    """Qt-free ViewModel double for deterministic real GuanceController execution."""

    demoMode = False

    def __init__(self) -> None:
        for name in (
            "startRequested",
            "stopRequested",
            "stopNowRequested",
            "authorizeRequested",
            "repairRequested",
            "removeCertificateRequested",
            "exportDiagnosticsRequested",
            "openDiagnosticsDirectoryRequested",
            "openCaptureDirectoryRequested",
            "floatingLayoutSaveRequested",
            "confirmSeatRequested",
            "modelImportRequested",
            "debugCaptureRequested",
            "peerSyncPingRequested",
        ):
            setattr(self, name, _FakeSignal())
        self.phase = "idle"
        self.statusTitle = ""
        self.statusDetail = ""
        self.lastError = ""
        self.statuses: list[dict[str, Any]] = []
        self.tables: list[dict[str, Any]] = []
        self.observations: list[dict[str, Any]] = []
        self.peer_sync_snapshots: list[dict[str, Any]] = []
        self.logs: list[dict[str, Any]] = []

    def set_theme(self, _theme: str) -> None:
        pass

    def set_split_layout(self, _layout: str) -> None:
        pass

    def set_autoplay_incident_directory(self, _path: str) -> None:
        pass

    def set_debug_capture_enabled(self, _enabled: bool) -> None:
        pass

    def restore_floating_layout(self, _layout: dict[str, Any]) -> None:
        pass

    def set_model_selection_generation(self, _gen: int) -> None:
        pass

    def apply_status(self, data: dict[str, Any]) -> None:
        self.statuses.append(dict(data))

    def apply_table_state(self, data: dict[str, Any]) -> None:
        self.tables.append(dict(data))

    def apply_observation(self, data: dict[str, Any]) -> None:
        self.observations.append(dict(data))

    def apply_peer_sync(self, data: dict[str, Any]) -> None:
        self.peer_sync_snapshots.append(dict(data))

    def apply_win_stats(self, _data: dict[str, Any]) -> None:
        pass

    def apply_data_transfer(self, _data: dict[str, Any]) -> None:
        pass

    def clear_advice(self, _reason: str = "", **_kwargs: Any) -> None:
        pass

    def append_log(self, entry: dict[str, Any]) -> None:
        self.logs.append(dict(entry))


def _make_isolated_paths(root: Path) -> dict[str, Path]:
    data_dir = root / "local_data"
    return {
        "root_dir": root,
        "data_dir": data_dir,
        "config_dir": data_dir / "config",
        "logs_dir": data_dir / "logs",
        "exports_dir": data_dir / "exports",
        "models_dir": data_dir / "models",
        "cert_dir": data_dir / "config" / "mitmproxy",
        "runtime_dir": root / "runtime",
    }


def _wait_until(predicate: Any, *, timeout_s: float = 5.0, step_s: float = 0.005) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step_s)
    return bool(predicate())


# ---------------------------------------------------------------------------
# Fault-injecting broker & RTT-measuring service wrapper (without touching src/)
# ---------------------------------------------------------------------------

class _FaultInjectingBroker(FakeMqttBroker):
    """FakeMqttBroker subclass capable of dropping ACKs in transit mid-replay."""

    def __init__(self) -> None:
        super().__init__()
        self.drop_acks_remaining = 0
        self.dropped_acks_total = 0

    def publish(self, topic: str, payload: bytes, *, qos: int = 1, retain: bool = False) -> None:
        with self._lock:
            should_drop = "/ack/" in topic and self.drop_acks_remaining > 0
            if should_drop:
                self.drop_acks_remaining -= 1
                self.dropped_acks_total += 1
                self.published_log.append((topic, bytes(payload), bool(retain)))
        if should_drop:
            return
        super().publish(topic, payload, qos=qos, retain=retain)


class _RttTrackingPeerSyncProxy:
    """Thin proxy around PeerSyncService that records eval_obs ACK RTTs."""

    def __init__(self, inner: PeerSyncService) -> None:
        self._inner = inner
        self.eval_obs_rtts_ms: list[float] = []
        self.eval_obs_wall_rtts_ms: list[float] = []
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def send_command(
        self,
        msg_type: str,
        payload: dict[str, Any] | None = None,
        *,
        target_device_id: str | None = None,
        wait_ack: bool = False,
        timeout_s: float = 5.0,
    ) -> PeerAck | None:
        t0 = time.monotonic()
        ack = self._inner.send_command(
            msg_type,
            payload,
            target_device_id=target_device_id,
            wait_ack=wait_ack,
            timeout_s=timeout_s,
        )
        wall_ms = (time.monotonic() - t0) * 1000.0
        if msg_type == "eval_obs" and ack is not None and ack.ok:
            with self._lock:
                self.eval_obs_wall_rtts_ms.append(wall_ms)
                if ack.rtt_ms is not None:
                    self.eval_obs_rtts_ms.append(float(ack.rtt_ms))
        return ack


class _SniffingPahoClient:
    """Transparent wrapper around a real paho-mqtt client to audit wire bytes & clean retained presence."""

    def __init__(
        self,
        inner: Any,
        wire_log: list[tuple[str, bytes, bool]],
        wire_lock: threading.Lock,
        sub_rc_log: list[Any],
        clean_retained_topic: str,
    ) -> None:
        self._inner = inner
        self._wire_log = wire_log
        self._wire_lock = wire_lock
        self._sub_rc_log = sub_rc_log
        self._clean_retained_topic = clean_retained_topic

        def _on_subscribe(_client: Any, _userdata: Any, _mid: Any, reason_code_list: Any, _props: Any = None) -> None:
            with self._wire_lock:
                self._sub_rc_log.extend(list(reason_code_list or []))

        self._inner.on_subscribe = _on_subscribe

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"_inner", "_wire_log", "_wire_lock", "_sub_rc_log", "_clean_retained_topic"}:
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)

    def publish(self, topic: str, payload: bytes = b"", qos: int = 1, retain: bool = False, **kwargs: Any) -> Any:
        raw = bytes(payload) if isinstance(payload, (bytes, bytearray)) else str(payload).encode("utf-8")
        with self._wire_lock:
            self._wire_log.append((str(topic), raw, bool(retain)))
        return self._inner.publish(topic, payload=payload, qos=qos, retain=retain, **kwargs)

    def disconnect(self) -> Any:
        # Clear temporary test device retained presence before disconnecting so broker stays spotless.
        if self._clean_retained_topic:
            try:
                info = self._inner.publish(self._clean_retained_topic, payload=b"", qos=1, retain=True)
                wait_fn = getattr(info, "wait_for_publish", None)
                if callable(wait_fn):
                    wait_fn(timeout=1.5)
            except Exception:
                pass
        return self._inner.disconnect()


# ---------------------------------------------------------------------------
# Capture discovery & frame streaming
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CaptureSource:
    label: str
    path: Path
    source_kind: str  # "manifest" | "debug" | "local_data" | "explicit"


def discover_captures(
    explicit_paths: list[str],
    *,
    include_local_latest: int = 1,
) -> list[CaptureSource]:
    """Discover real historical captures (explicit paths take top priority)."""
    results: list[CaptureSource] = []
    seen: set[Path] = set()

    def _add(label: str, raw_path: Path, kind: str) -> None:
        p = raw_path.resolve()
        if p.is_dir():
            p = (p / "frames.jsonl").resolve()
        if not p.is_file():
            return
        if p in seen:
            return
        seen.add(p)
        results.append(CaptureSource(label=label, path=p, source_kind=kind))

    if explicit_paths:
        for raw in explicit_paths:
            p = Path(raw)
            if not p.is_absolute():
                p = ROOT / p
            _add(p.parent.name if p.name == "frames.jsonl" else p.name, p, "explicit")
        return results

    # 1. Curated multi-game + real tribute/return exchange capture first so fault injection has rich stages.
    exchange_cap = ROOT / "debug" / "captures" / "20261014-143204" / "frames.jsonl"
    if exchange_cap.is_file():
        _add("debug:20261014-143204", exchange_cap, "debug")

    # 2. All fixtures from tests/local_capture_manifest.json (covering seats 0, 1, 2, 3).
    manifest_path = ROOT / "tests" / "local_capture_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest:
            rel = item.get("relative_path", "")
            cid = item.get("capture_id", "unknown")
            if rel:
                _add(f"manifest:{cid}", ROOT / rel, "manifest")

    # 3. Multi-epoch connection capture.
    multi_epoch = ROOT / "debug" / "captures" / "20261014-231315" / "frames.jsonl"
    if multi_epoch.is_file():
        _add("debug:20261014-231315", multi_epoch, "debug")

    # 4. Recent real capture(s) from local_data/debug/captures/ (bounded size for fast verification).
    if include_local_latest > 0:
        local_dir = ROOT / "local_data" / "debug" / "captures"
        if local_dir.is_dir():
            candidates = sorted(
                (
                    d / "frames.jsonl"
                    for d in local_dir.iterdir()
                    if d.is_dir() and (d / "frames.jsonl").is_file()
                ),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            added_local = 0
            for cand in candidates:
                size = cand.stat().st_size
                # Prefer recent captures <= 2.5 MB (typically 5-10 games) so end-to-end run stays fast.
                if size <= 2_500_000 and size >= 100_000:
                    _add(f"local_data:{cand.parent.name}", cand, "local_data")
                    added_local += 1
                    if added_local >= include_local_latest:
                        break
    return results


def iter_capture_source_frames(path: Path) -> Iterator[SourceFrame]:
    """Stream real SourceFrame objects via saved_capture (.mitm) or offline_replay (.jsonl)."""
    if path.suffix.lower() == ".mitm":
        yield from iter_game_frames(path)
        return
    for replay_frame in iter_debug_frames(path):
        yield replay_frame.frame


# ---------------------------------------------------------------------------
# Stage verification statistics
# ---------------------------------------------------------------------------

@dataclass
class StageCounter:
    checked: int = 0
    matched: int = 0
    mismatches: list[str] = field(default_factory=list)

    def record(self, ok: bool, detail: str = "") -> None:
        self.checked += 1
        if ok:
            self.matched += 1
        elif detail:
            self.mismatches.append(detail)

    @property
    def rate(self) -> float:
        return 100.0 if self.checked == 0 else (self.matched * 100.0 / self.checked)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "matched": self.matched,
            "rate_pct": round(self.rate, 2) if self.checked > 0 else None,
            "mismatches": list(self.mismatches[:10]),
        }


@dataclass
class CaptureReplayResult:
    label: str
    path: str
    frames_replayed: int = 0
    server_frames: int = 0
    games_covered: int = 0
    game_ids: list[str] = field(default_factory=list)
    observer_seats: list[int] = field(default_factory=list)
    exchange_hand_transitions: list[str] = field(default_factory=list)
    stages: dict[str, StageCounter] = field(
        default_factory=lambda: {
            "deal": StageCounter(),
            "seat_confirm": StageCounter(),
            "exchange": StageCounter(),
            "start_play": StageCounter(),
            "play": StageCounter(),
            "settlement_reset": StageCounter(),
            "staggered_pre_deal": StageCounter(),
            "stale_game_rejection": StageCounter(),
            "fault_ack_drop": StageCounter(),
            "fault_disconnect_reconnect": StageCounter(),
        }
    )
    isolation_checks_passed: int = 0
    isolation_failures: list[str] = field(default_factory=list)
    wire_audit_ok: bool = True
    wire_audit_packets: int = 0
    wire_audit_failures: list[str] = field(default_factory=list)
    diag_audit_ok: bool = True
    diag_audit_failures: list[str] = field(default_factory=list)
    observed_card_previews: list[str] = field(default_factory=list)
    observed_match_ids: list[str] = field(default_factory=list)
    controller_errors: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    eval_obs_rtts_ms: list[float] = field(default_factory=list)
    eval_obs_wall_rtts_ms: list[float] = field(default_factory=list)
    lwt_same_boot_reconnect_b_state: str = ""

    @property
    def all_passed(self) -> bool:
        stages_ok = all(sc.matched == sc.checked for sc in self.stages.values())
        return (
            stages_ok
            and not self.isolation_failures
            and self.wire_audit_ok
            and self.diag_audit_ok
            and not self.controller_errors
        )


# ---------------------------------------------------------------------------
# Side B helper & wire/diagnostics auditors
# ---------------------------------------------------------------------------

class _PeerBDriver:
    """Drives GuanceController B's local GameState match_id lifecycle cleanly."""

    def __init__(self, ctrl_b: GuanceController, store_b: dict[bytes, tuple[object, ...]]) -> None:
        self._ctrl_b = ctrl_b
        self._store_b = store_b
        self._seq = 0
        self._deck = full_deck()

    def _feed_b(self, tag: bytes, events: tuple[object, ...]) -> None:
        self._store_b[tag] = events
        seq = self._seq
        self._seq += 1
        self._ctrl_b._on_frame(
            SourceFrame(
                host=GAME_HOST,
                payload=tag,
                received_at=1_700_000_000.0 + seq,
                connection_id="eval-b-conn-1",
                sequence=seq,
                direction="server",
            )
        )

    def deal_matching_game(self, *, level: int, exclude_cards: set[int], seat: int = 2) -> str:
        # Ensure previous game on B is terminal before dealing a new game.
        self.end_current_game_if_active()
        disjoint = tuple(c for c in self._deck if c not in exclude_cards)[:27]
        tag = f"b-deal-{self._seq}".encode("ascii")
        self._feed_b(
            tag,
            (
                DealEvent(my_seat=-1, level=max(1, min(13, int(level or 2))), hand=disjoint),
                OwnSeatCandidateEvent(
                    candidate_seat=seat,
                    candidate_seat_present=True,
                    referenced_cards=disjoint,
                ),
            ),
        )
        state = self._ctrl_b.session.state
        assert state is not None
        return state.game_id

    def end_current_game_if_active(self) -> None:
        state = self._ctrl_b.session.state
        if state is None or state.phase in {"ended", "settled"}:
            return
        # Transition B's local GameState cleanly to terminal and feed SettlementEvent.
        deck = self._deck
        state.phase = "ended"
        state.current_seat = None
        state.remaining = [0, 0, 0, 0]
        state.hand = set()
        state._played_by_seat = [list(deck[0:27]), list(deck[27:54]), list(deck[54:81]), list(deck[81:108])]
        state._played_public = set(deck)
        state._finished = [0, 2, 1, 3]
        tag = f"b-settle-{self._seq}".encode("ascii")
        self._feed_b(tag, (SettlementEvent(ranks_by_seat=(1, 3, 2, 4), remaining_hands=((), (), (), ())),))


def _audit_wire_packets(
    wire_log: list[tuple[str, bytes, bool]],
    *,
    match_ids: list[str],
    sample_card_lists: list[tuple[int, ...]],
    secrets_to_check: list[str],
) -> tuple[bool, int, list[str]]:
    """Verify MQTT wire payloads contain zero plaintext match_id, cards, or secrets."""
    failures: list[str] = []
    if not wire_log:
        return False, 0, ["no MQTT wire packets captured"]

    all_wire = b"\n".join(raw for _topic, raw, _retain in wire_log)
    for mid in sorted(set(match_ids)):
        if mid and mid.encode("utf-8") in all_wire:
            failures.append(f"plaintext match_id leaked on wire: {mid}")
    for forbidden_token in (b'"cards"', b'"hand"', b'"opening_hand"'):
        if forbidden_token in all_wire:
            failures.append(f"plaintext payload key leaked on wire: {forbidden_token!r}")
    for sec in secrets_to_check:
        if sec and sec.encode("utf-8") in all_wire:
            failures.append("secret material leaked on wire")
    for cards in sample_card_lists[:10]:
        if len(cards) >= 5:
            snippet = ",".join(str(c) for c in cards[:5]).encode("ascii")
            if snippet in all_wire:
                failures.append("plaintext card code sequence leaked on wire")

    # Verify structural E2EE envelope on every /cmd/ and /ack/ packet.
    cmd_ack_count = 0
    for topic, raw, _retain in wire_log:
        if not raw:
            continue  # empty retained cleanup payload
        if "/cmd/" in topic or "/ack/" in topic:
            cmd_ack_count += 1
            try:
                env = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                failures.append(f"wire envelope not valid JSON on {topic}: {exc}")
                continue
            if "ct" not in env or "n" not in env:
                failures.append(f"missing ciphertext/nonce fields (ct/n) on {topic}")
            else:
                try:
                    nonce_raw = base64.b64decode(str(env["n"]), validate=True)
                    ct_raw = base64.b64decode(str(env["ct"]), validate=True)
                    if len(nonce_raw) != 12 or len(ct_raw) < 16:
                        failures.append(f"invalid AES-GCM nonce/ct lengths on {topic}")
                except Exception as exc:
                    failures.append(f"invalid base64 nonce/ct on {topic}: {exc}")
            if "body" in env or "cards" in env or "match_id" in env:
                failures.append(f"plaintext envelope field present on {topic}")

    if cmd_ack_count == 0:
        failures.append("no /cmd/ or /ack/ encrypted packets observed on wire")
    return len(failures) == 0, len(wire_log), failures


def _audit_diagnostics_export(
    ctrl_a: GuanceController,
    ctrl_b: GuanceController,
    tmp_dir: Path,
    *,
    card_previews: list[str],
    sample_card_lists: list[tuple[int, ...]],
) -> tuple[bool, list[str]]:
    """Verify DiagnosticLog ZIP exports on both A and B leak zero card faces."""
    failures: list[str] = []
    for side, ctrl in (("A", ctrl_a), ("B", ctrl_b)):
        zip_path = tmp_dir / f"diag_{side}.zip"
        ctrl.log.export(zip_path, status=ctrl._diagnostic_snapshot())
        with zipfile.ZipFile(zip_path, "r") as zf:
            manifest_text = zf.read("manifest.json").decode("utf-8")
            recent_text = zf.read("recent.jsonl").decode("utf-8")
        exported = manifest_text + "\n" + recent_text
        for bad in ('"cards"', "offline_eval_peer_observations", "offline_eval_peer_hands_by_seat"):
            if bad in exported:
                failures.append(f"side {side} DiagnosticLog export contains forbidden token: {bad}")
        for preview in card_previews[:15]:
            # Check a multi-card slice (4 card labels) to avoid false hits on single digits.
            tokens = preview.split()
            if len(tokens) >= 4:
                probe = " ".join(tokens[:4])
                if probe in exported:
                    failures.append(f"side {side} DiagnosticLog export leaked card preview: {probe}")
        for cards in sample_card_lists[:10]:
            if len(cards) >= 5:
                probe_codes = ", ".join(str(c) for c in cards[:5])
                if probe_codes in exported:
                    failures.append(f"side {side} DiagnosticLog export leaked raw card codes")
        # Confirm card-free sync metadata was recorded.
        expected_ev = "offline_eval_obs_tx" if side == "A" else "offline_eval_obs_rx"
        if expected_ev not in recent_text:
            failures.append(f"side {side} DiagnosticLog missing expected metadata event {expected_ev}")
    return len(failures) == 0, failures


def _check_live_state_isolation(ctrl_b: GuanceController, peer_cards: tuple[int, ...]) -> tuple[bool, str]:
    state_b = ctrl_b.session.state
    if state_b is None:
        return True, ""
    if hasattr(state_b.snapshot(), "offline_eval_peer_observations"):
        return False, "StateSnapshot exposed offline_eval_peer_observations"
    table_b = state_b.table_snapshot(ctrl_b.session.session_id, 100.0)
    if "offline_eval_peer_observations" in table_b or "offline_eval_peer_hands_by_seat" in table_b:
        return False, "table_snapshot exposed offline_eval fields"
    if peer_cards and set(peer_cards).issubset(set(table_b.get("hand", []))) and len(peer_cards) >= 5:
        return False, "table_snapshot hand contaminated by peer cards"
    obs_b = state_b.observation(ctrl_b.session.session_id, 100.0)
    if obs_b is not None and hasattr(obs_b, "offline_eval_peer_observations"):
        return False, "GameObservation exposed offline_eval_peer_observations"
    v2_text = str(state_b.public_state_v2(ctrl_b.session.session_id).to_dict())
    if "offline_eval" in v2_text:
        return False, "public_state_v2 exposed offline_eval"
    return True, ""


def _compare_state_a_vs_b(
    *,
    ctrl_a: GuanceController,
    ctrl_b: GuanceController,
    coord_a: OfflineEvalSyncCoordinator,
    sender_a_id: str,
    stage_label: str,
    frame_idx: int,
) -> tuple[bool, str]:
    """Compare A's true GameState hand/seat/phase/rev against B's received eval_obs state."""
    state_a = ctrl_a.session.state
    state_b = ctrl_b.session.state
    if state_a is None or state_b is None:
        return False, f"frame={frame_idx} [{stage_label}]: missing state_a or state_b"

    expected_cards = tuple(sorted(state_a.hand))
    expected_seat = int(state_a.my_seat)
    expected_phase = "deal" if state_a.phase == "waiting_start" else "playing"
    expected_match_id = state_a.game_id
    expected_rev = int(coord_a.stats()["active_rev"])

    obs_b = state_b.offline_eval_peer_observations.get(sender_a_id)
    if obs_b is None:
        return False, (
            f"frame={frame_idx} [{stage_label}] {expected_match_id}: "
            f"B missing peer observation for sender {sender_a_id[:8]}"
        )
    if obs_b.match_id != expected_match_id:
        return False, f"frame={frame_idx} [{stage_label}]: match_id {obs_b.match_id!r} != {expected_match_id!r}"
    if obs_b.cards != expected_cards:
        return False, (
            f"frame={frame_idx} [{stage_label}] {expected_match_id}: "
            f"cards mismatch (B={len(obs_b.cards)} vs A={len(expected_cards)})"
        )
    if len(obs_b.cards) != len(expected_cards):
        return False, f"frame={frame_idx} [{stage_label}]: count {len(obs_b.cards)} != {len(expected_cards)}"
    if obs_b.seat != expected_seat:
        return False, f"frame={frame_idx} [{stage_label}] {expected_match_id}: seat {obs_b.seat} != {expected_seat}"
    if obs_b.phase != expected_phase:
        return False, f"frame={frame_idx} [{stage_label}] {expected_match_id}: phase {obs_b.phase!r} != {expected_phase!r}"
    if obs_b.rev != expected_rev:
        return False, f"frame={frame_idx} [{stage_label}] {expected_match_id}: rev {obs_b.rev} != {expected_rev}"

    if expected_seat in range(4):
        by_seat = state_b.offline_eval_peer_hands_by_seat.get(expected_seat)
        if by_seat != expected_cards:
            return False, (
                f"frame={frame_idx} [{stage_label}] {expected_match_id}: "
                f"offline_eval_peer_hands_by_seat[{expected_seat}] mismatch"
            )
    return True, ""


# ---------------------------------------------------------------------------
# Core replay verifier (shared by Mode A and Mode B)
# ---------------------------------------------------------------------------

def _run_capture_replay(
    source: CaptureSource,
    *,
    rules_source: Path | None,
    svc_a: PeerSyncService,
    svc_b: PeerSyncService,
    dev_a: str,
    dev_b: str,
    wire_log: list[tuple[str, bytes, bool]],
    secrets_to_check: list[str],
    broker: _FaultInjectingBroker | None = None,
    clients: dict[str, FakeMqttClient] | None = None,
    enable_fault_injection: bool = False,
    max_games: int | None = None,
    ack_timeout_s: float = 0.25,
    initial_backoff_s: float = 0.03,
    max_backoff_s: float = 0.12,
    sync_wait_s: float = 4.0,
) -> CaptureReplayResult:
    """Replay one real historical capture through dual GuanceController instances."""
    t_start = time.monotonic()
    res = CaptureReplayResult(label=source.label, path=str(source.path))

    proxy_a = _RttTrackingPeerSyncProxy(svc_a)
    coord_a = OfflineEvalSyncCoordinator(
        proxy_a,
        ack_timeout_s=ack_timeout_s,
        initial_backoff_s=initial_backoff_s,
        max_backoff_s=max_backoff_s,
    )
    coord_b = OfflineEvalSyncCoordinator(
        svc_b,
        ack_timeout_s=ack_timeout_s,
        initial_backoff_s=initial_backoff_s,
        max_backoff_s=max_backoff_s,
    )

    events_b: dict[bytes, tuple[object, ...]] = {}
    sample_card_lists: list[tuple[int, ...]] = []

    with tempfile.TemporaryDirectory(prefix="guance-eval-verify-") as tmp:
        tmp_dir = Path(tmp)
        paths_a = _make_isolated_paths(tmp_dir / "node_a")
        paths_b = _make_isolated_paths(tmp_dir / "node_b")
        vm_a = _HeadlessViewModel()
        vm_b = _HeadlessViewModel()

        live_subset_a = NormalExchangeLiveSubsetProvider(
            rules_source, allow_danks_opening=True, strongest_wild_declaration=True
        )
        ctrl_a = GuanceController(
            vm_a,
            paths=paths_a,
            aggregate_parser=parse_aggregate,
            accepted_host=GAME_HOST,
            live_subset_provider=live_subset_a,
            catalog=ModelCatalog(
                paths_a["models_dir"] / "catalog",
                paths_a["models_dir"] / "active.json",
                root=paths_a["models_dir"],
            ),
            recover_paused_on_next_deal=True,
            session_id="verify-eval-a",
            offline_eval_sync=coord_a,
        )
        ctrl_b = GuanceController(
            vm_b,
            paths=paths_b,
            aggregate_parser=lambda payload, _meta: events_b[payload],
            accepted_host=GAME_HOST,
            catalog=ModelCatalog(
                paths_b["models_dir"] / "catalog",
                paths_b["models_dir"] / "active.json",
                root=paths_b["models_dir"],
            ),
            recover_paused_on_next_deal=True,
            session_id="verify-eval-b",
            offline_eval_sync=coord_b,
        )
        driver_b = _PeerBDriver(ctrl_b, events_b)

        try:
            prev_game_id = ""
            prev_phase = ""
            prev_seat = -1
            prev_hand: tuple[int, ...] = ()
            prev_active_rev = 0
            games_seen: list[str] = []
            seats_seen: set[int] = set()
            settled_games: set[str] = set()
            play_count_in_game = 0
            ack_fault_done = False
            disconnect_fault_done = False
            offline_window_active = False
            offline_plays_buffered = 0
            offline_resync_before = 0
            offline_b_rx_before = 0
            offline_b_stale_before = 0
            last_settled_hand: tuple[int, ...] = ()

            for frame_idx, frame in enumerate(iter_capture_source_frames(source.path), 1):
                if max_games is not None and len(settled_games) >= max_games:
                    break

                res.frames_replayed += 1
                if frame.direction == "server" and frame.host == GAME_HOST:
                    res.server_frames += 1

                # Arm Fault 1 (ACK packet drop) right before Game 2's 3rd play (or Game 1's 4th play).
                arm_ack_drop = (
                    enable_fault_injection
                    and not ack_fault_done
                    and broker is not None
                    and prev_phase == "active"
                    and play_count_in_game == 2
                    and (len(games_seen) >= 2 or source.source_kind == "explicit")
                )
                ack_before_retry = 0
                ack_before_b_acc = 0
                ack_before_b_stale = 0
                if arm_ack_drop:
                    assert broker is not None
                    broker.drop_acks_remaining = 2
                    ack_before_retry = int(coord_a.stats()["retry_count"])
                    ack_before_b_acc = int(coord_b.stats()["rx_accepted_count"])
                    ack_before_b_stale = int(coord_b.stats()["rx_ignored_stale_count"])

                # Arm Fault 2 (disconnect A mid-game) on Game 3's 2nd play (or Game 1's 8th play).
                arm_disconnect = (
                    enable_fault_injection
                    and ack_fault_done
                    and not disconnect_fault_done
                    and not offline_window_active
                    and clients is not None
                    and dev_a in clients
                    and prev_phase == "active"
                    and play_count_in_game == 1
                    and len(games_seen) >= 3
                )
                if arm_disconnect:
                    assert clients is not None
                    offline_resync_before = int(coord_a.stats()["reconnect_resync_count"])
                    offline_b_rx_before = int(coord_b.stats()["rx_accepted_count"])
                    offline_b_stale_before = int(coord_b.stats()["rx_ignored_stale_count"])
                    clients[dev_a].crash_disconnect()
                    offline_window_active = True
                    offline_plays_buffered = 0

                ctrl_a._on_frame(frame)

                # Check for unexpected controller errors.
                if ctrl_a._primary_engine_error is not None:
                    err_str = f"frame={frame_idx}: {ctrl_a._primary_engine_error}"
                    if err_str not in res.controller_errors:
                        res.controller_errors.append(err_str)

                state_a = ctrl_a.session.state
                if state_a is None:
                    continue

                cur_game_id = state_a.game_id
                cur_phase = state_a.phase
                cur_seat = int(state_a.my_seat)
                cur_hand = tuple(sorted(state_a.hand))
                cur_stats_a = coord_a.stats()
                cur_active_rev = int(cur_stats_a["active_rev"])

                if cur_seat in range(4):
                    seats_seen.add(cur_seat)

                # If we were armed for ACK drop but this frame didn't change A's hand, disarm until A actually plays!
                if arm_ack_drop and (cur_active_rev == prev_active_rev or cur_game_id != prev_game_id):
                    assert broker is not None
                    broker.drop_acks_remaining = 0
                    arm_ack_drop = False

                # ----- Event A: Brand-new game dealt -----
                if cur_game_id != prev_game_id and cur_phase in {"waiting_start", "active"}:
                    if offline_window_active and clients is not None and dev_a in clients:
                        clients[dev_a].loop_start()
                        offline_window_active = False

                    games_seen.append(cur_game_id)
                    res.observed_match_ids.append(cur_game_id)
                    play_count_in_game = 0
                    sample_card_lists.append(cur_hand)
                    if len(res.observed_card_previews) < 20:
                        res.observed_card_previews.append(_format_cards_preview(cur_hand))

                    stagger_this_game = len(games_seen) == 1
                    if stagger_this_game:
                        # A deals BEFORE B deals -> verify B buffers A's observation and hydrates on B's deal.
                        acked = _wait_until(
                            lambda: coord_a.stats()["last_acked"] == (cur_game_id, cur_active_rev),
                            timeout_s=sync_wait_s,
                        )
                        buffered_ok = acked and cur_game_id in ctrl_b._offline_eval_peer_cache
                        driver_b.deal_matching_game(level=state_a.level, exclude_cards=set(cur_hand))
                        ok, detail = _compare_state_a_vs_b(
                            ctrl_a=ctrl_a, ctrl_b=ctrl_b, coord_a=coord_a,
                            sender_a_id=dev_a, stage_label="staggered_pre_deal", frame_idx=frame_idx,
                        )
                        res.stages["staggered_pre_deal"].record(
                            buffered_ok and ok,
                            detail or ("" if buffered_ok else f"frame={frame_idx}: pre-deal buffer missing"),
                        )
                        res.stages["deal"].record(ok, detail)
                    else:
                        driver_b.deal_matching_game(level=state_a.level, exclude_cards=set(cur_hand))
                        synced = _wait_until(
                            lambda: (
                                coord_a.stats()["last_acked"] == (cur_game_id, cur_active_rev)
                                and ctrl_b.session.state is not None
                                and ctrl_b.session.state.offline_eval_peer_observations.get(dev_a) is not None
                                and ctrl_b.session.state.offline_eval_peer_observations[dev_a].rev == cur_active_rev
                            ),
                            timeout_s=sync_wait_s,
                        )
                        ok, detail = _compare_state_a_vs_b(
                            ctrl_a=ctrl_a, ctrl_b=ctrl_b, coord_a=coord_a,
                            sender_a_id=dev_a, stage_label="deal", frame_idx=frame_idx,
                        )
                        res.stages["deal"].record(synced and ok, detail or ("sync timeout" if not synced else ""))

                    # Also verify stale previous-game packet cannot pollute this brand-new game!
                    if len(games_seen) >= 2 and prev_game_id:
                        stale_cards = last_settled_hand or tuple(full_deck()[:10])
                        ctrl_b._on_offline_eval_peer_observation(
                            EvalObsSnapshot(
                                match_id=prev_game_id,
                                sender_id=dev_a,
                                seat=1,
                                phase="playing",
                                rev=999,
                                cards=stale_cards,
                            )
                        )
                        obs_after = (
                            ctrl_b.session.state.offline_eval_peer_observations.get(dev_a)
                            if ctrl_b.session.state is not None else None
                        )
                        stale_ok = (
                            obs_after is not None
                            and obs_after.match_id == cur_game_id
                            and obs_after.cards == cur_hand
                        )
                        res.stages["stale_game_rejection"].record(
                            stale_ok,
                            "" if stale_ok else f"frame={frame_idx}: stale {prev_game_id} polluted {cur_game_id}",
                        )

                    iso_ok, iso_msg = _check_live_state_isolation(ctrl_b, cur_hand)
                    if iso_ok:
                        res.isolation_checks_passed += 1
                    else:
                        res.isolation_failures.append(f"frame={frame_idx}: {iso_msg}")

                    prev_game_id = cur_game_id
                    prev_phase = cur_phase
                    prev_seat = cur_seat
                    prev_hand = cur_hand
                    prev_active_rev = cur_active_rev
                    continue

                # ----- Event B: Game ended or settled -----
                if cur_phase in {"ended", "settled"} and prev_phase not in {"ended", "settled"}:
                    if offline_window_active and clients is not None and dev_a in clients:
                        clients[dev_a].loop_start()
                        _wait_until(lambda: svc_a.snapshot().state == "connected", timeout_s=sync_wait_s)
                        offline_window_active = False

                    settled_games.add(cur_game_id)
                    last_settled_hand = prev_hand
                    # Wait for A's best-effort phase="ended" notice to reach B and clear B's peer cache.
                    cleared = _wait_until(
                        lambda: (
                            coord_a.stats()["pending_rev"] == 0
                            and ctrl_b.session.state is not None
                            and ctrl_b.session.state.offline_eval_peer_observations == {}
                            and ctrl_b.session.state.offline_eval_peer_hands_by_seat == {}
                        ),
                        timeout_s=sync_wait_s,
                    )
                    driver_b.end_current_game_if_active()
                    res.stages["settlement_reset"].record(
                        cleared,
                        "" if cleared else f"frame={frame_idx} {cur_game_id}: B peer observations not cleared on end",
                    )
                    prev_game_id = cur_game_id
                    prev_phase = cur_phase
                    prev_seat = cur_seat
                    prev_hand = cur_hand
                    prev_active_rev = cur_active_rev
                    continue

                # ----- Event C: In-game state change (seat confirm / exchange / start / play) -----
                state_mutated = (
                    cur_game_id == prev_game_id
                    and cur_phase in {"waiting_start", "active"}
                    and (cur_phase != prev_phase or cur_seat != prev_seat or cur_hand != prev_hand)
                )
                if state_mutated:
                    if prev_seat == -1 and cur_seat in range(4):
                        stage = "seat_confirm"
                    elif cur_phase == "waiting_start" and cur_hand != prev_hand:
                        stage = "exchange"
                        removed = len(set(prev_hand) - set(cur_hand))
                        added = len(set(cur_hand) - set(prev_hand))
                        res.exchange_hand_transitions.append(
                            f"{cur_game_id}:{len(prev_hand)}->{len(cur_hand)}(-{removed}/+{added})"
                        )
                    elif prev_phase == "waiting_start" and cur_phase == "active" and cur_hand == prev_hand:
                        stage = "start_play"
                    else:
                        stage = "play"
                        play_count_in_game += 1

                    # If inside simulated disconnect window on A, buffer 2 real plays while offline then reconnect!
                    if offline_window_active:
                        offline_plays_buffered += 1
                        # Confirm retries occurred while offline and B has not seen this rev yet.
                        if offline_plays_buffered >= 2:
                            retry_seen = _wait_until(
                                lambda: coord_a.stats()["retry_count"] >= 1, timeout_s=1.5
                            )
                            b_obs_before = (
                                ctrl_b.session.state.offline_eval_peer_observations.get(dev_a)
                                if ctrl_b.session.state is not None else None
                            )
                            b_still_old = b_obs_before is None or b_obs_before.rev < cur_active_rev

                            # Reconnect A -> automatic reconnect resync delivers latest rev!
                            assert clients is not None
                            clients[dev_a].loop_start()
                            reconnected = _wait_until(
                                lambda: (
                                    svc_a.snapshot().state == "connected"
                                    and coord_a.stats()["last_acked"] == (cur_game_id, cur_active_rev)
                                    and coord_a.stats()["reconnect_resync_count"] >= offline_resync_before + 1
                                    and ctrl_b.session.state is not None
                                    and ctrl_b.session.state.offline_eval_peer_observations.get(dev_a) is not None
                                    and ctrl_b.session.state.offline_eval_peer_observations[dev_a].rev == cur_active_rev
                                ),
                                timeout_s=sync_wait_s,
                            )
                            # Verify no infinite resend loop after settle.
                            time.sleep(0.15)
                            attempts_stable = coord_a.stats()["send_attempts"]
                            time.sleep(0.15)
                            no_loop = coord_a.stats()["send_attempts"] == attempts_stable
                            # Verify B coalesced / applied latest rev once (no duplicate application).
                            b_rx_delta = int(coord_b.stats()["rx_accepted_count"]) - offline_b_rx_before
                            ok, detail = _compare_state_a_vs_b(
                                ctrl_a=ctrl_a, ctrl_b=ctrl_b, coord_a=coord_a,
                                sender_a_id=dev_a, stage_label="fault_disconnect_reconnect", frame_idx=frame_idx,
                            )
                            fault_ok = retry_seen and b_still_old and reconnected and no_loop and b_rx_delta == 1 and ok
                            fault_msg = detail or (
                                f"retry={retry_seen} old={b_still_old} reconn={reconnected} "
                                f"no_loop={no_loop} b_rx_delta={b_rx_delta}"
                            )
                            res.stages["fault_disconnect_reconnect"].record(fault_ok, "" if fault_ok else fault_msg)
                            res.stages[stage].record(ok, detail)
                            # Observe peer B's connection view after A's same-process LWT reconnect.
                            res.lwt_same_boot_reconnect_b_state = svc_b.snapshot().state
                            offline_window_active = False
                            disconnect_fault_done = True
                        prev_game_id = cur_game_id
                        prev_phase = cur_phase
                        prev_seat = cur_seat
                        prev_hand = cur_hand
                        prev_active_rev = cur_active_rev
                        continue

                    synced = _wait_until(
                        lambda: (
                            coord_a.stats()["last_acked"] == (cur_game_id, cur_active_rev)
                            and ctrl_b.session.state is not None
                            and ctrl_b.session.state.offline_eval_peer_observations.get(dev_a) is not None
                            and ctrl_b.session.state.offline_eval_peer_observations[dev_a].rev == cur_active_rev
                        ),
                        timeout_s=sync_wait_s,
                    )
                    ok, detail = _compare_state_a_vs_b(
                        ctrl_a=ctrl_a, ctrl_b=ctrl_b, coord_a=coord_a,
                        sender_a_id=dev_a, stage_label=stage, frame_idx=frame_idx,
                    )
                    res.stages[stage].record(synced and ok, detail or ("sync timeout" if not synced else ""))

                    if arm_ack_drop:
                        st_a = coord_a.stats()
                        st_b = coord_b.stats()
                        retries_ok = int(st_a["retry_count"]) >= ack_before_retry + 2
                        idempotent_acc = int(st_b["rx_accepted_count"]) == ack_before_b_acc + 1
                        idempotent_dup = int(st_b["rx_ignored_stale_count"]) >= ack_before_b_stale + 2
                        ack_ok = synced and ok and retries_ok and idempotent_acc and idempotent_dup
                        ack_msg = (
                            "" if ack_ok else
                            f"frame={frame_idx}: retries_ok={retries_ok} acc_ok={idempotent_acc} "
                            f"dup_ok={idempotent_dup} detail={detail}"
                        )
                        res.stages["fault_ack_drop"].record(ack_ok, ack_msg)
                        ack_fault_done = True

                    if len(sample_card_lists) < 12 and cur_hand:
                        sample_card_lists.append(cur_hand)
                    iso_ok, iso_msg = _check_live_state_isolation(ctrl_b, cur_hand)
                    if iso_ok:
                        res.isolation_checks_passed += 1
                    else:
                        res.isolation_failures.append(f"frame={frame_idx}: {iso_msg}")

                    prev_game_id = cur_game_id
                    prev_phase = cur_phase
                    prev_seat = cur_seat
                    prev_hand = cur_hand
                    prev_active_rev = cur_active_rev
                elif cur_phase in {"waiting_start", "active"} and not offline_window_active:
                    # Non-mutating frame (other player's turn / info): B's state must stay consistent.
                    if cur_active_rev != prev_active_rev:
                        res.controller_errors.append(
                            f"frame={frame_idx}: unexpected rev bump {prev_active_rev}->{cur_active_rev} without state change"
                        )

            res.games_covered = len(games_seen)
            res.game_ids = games_seen
            res.observer_seats = sorted(seats_seen)
            res.eval_obs_rtts_ms = list(proxy_a.eval_obs_rtts_ms)
            res.eval_obs_wall_rtts_ms = list(proxy_a.eval_obs_wall_rtts_ms)

            # Audit MQTT wire ciphertext opacity.
            res.wire_audit_ok, res.wire_audit_packets, res.wire_audit_failures = _audit_wire_packets(
                wire_log,
                match_ids=res.observed_match_ids,
                sample_card_lists=sample_card_lists,
                secrets_to_check=secrets_to_check,
            )
            # Audit DiagnosticLog ZIP export sanitization on both A and B.
            res.diag_audit_ok, res.diag_audit_failures = _audit_diagnostics_export(
                ctrl_a,
                ctrl_b,
                tmp_dir,
                card_previews=res.observed_card_previews,
                sample_card_lists=sample_card_lists,
            )
        finally:
            ctrl_a.close()
            ctrl_b.close()
            coord_a.close()
            coord_b.close()

    res.elapsed_s = time.monotonic() - t_start
    return res


# ---------------------------------------------------------------------------
# Boundary probe: game_id numbering offset (A on game-0002 vs B on game-0001)
# ---------------------------------------------------------------------------

def verify_game_id_offset_boundary() -> dict[str, Any]:
    """Verify fail-closed behavior when A and B have misaligned local game_id counters."""
    broker = FakeMqttBroker()
    cfg = PeerSyncConfig(
        broker_host="eval-boundary.local",
        broker_port=8883,
        username="eval_user",
        password="EvalPassword!2026",
        e2ee_secret=_MODE_A_SECRET,
        room_tag="boundary-game-id",
        enabled=True,
    )

    def _make_node(dev_id: str, name: str) -> PeerSyncService:
        tr = EmqxMqttTransport(
            cfg,
            device_id=dev_id,
            device_name=name,
            app_version="verify",
            allowed_types=OFFLINE_EVAL_MESSAGE_TYPES,
            forbidden_keys=SECRET_FORBIDDEN_PAYLOAD_KEYS,
            mqtt_client_factory=lambda cid, _c, lt, lp: FakeMqttClient(broker, cid, lt, lp),
        )
        return PeerSyncService(tr)

    svc_a = _make_node(_DEV_A_OFFLINE, "Boundary-A")
    svc_b = _make_node(_DEV_B_OFFLINE, "Boundary-B")
    coord_a = OfflineEvalSyncCoordinator(svc_a, ack_timeout_s=0.3, initial_backoff_s=0.02, max_backoff_s=0.1)
    coord_b = OfflineEvalSyncCoordinator(svc_b, ack_timeout_s=0.3, initial_backoff_s=0.02, max_backoff_s=0.1)
    ev_a: dict[bytes, tuple[object, ...]] = {}
    ev_b: dict[bytes, tuple[object, ...]] = {}

    with tempfile.TemporaryDirectory(prefix="guance-boundary-") as tmp:
        tmp_dir = Path(tmp)
        ctrl_a = GuanceController(
            _HeadlessViewModel(),
            paths=_make_isolated_paths(tmp_dir / "a"),
            aggregate_parser=lambda p, _m: ev_a[p],
            accepted_host=GAME_HOST,
            catalog=ModelCatalog(tmp_dir / "a/m/cat", tmp_dir / "a/m/act.json", root=tmp_dir / "a/m"),
            offline_eval_sync=coord_a,
        )
        ctrl_b = GuanceController(
            _HeadlessViewModel(),
            paths=_make_isolated_paths(tmp_dir / "b"),
            aggregate_parser=lambda p, _m: ev_b[p],
            accepted_host=GAME_HOST,
            catalog=ModelCatalog(tmp_dir / "b/m/cat", tmp_dir / "b/m/act.json", root=tmp_dir / "b/m"),
            offline_eval_sync=coord_b,
        )
        drv_a = _PeerBDriver(ctrl_a, ev_a)
        drv_b = _PeerBDriver(ctrl_b, ev_b)
        try:
            svc_a.start()
            svc_b.start()
            deck = full_deck()
            # 1. A plays game-0001 alone and settles, then deals game-0002 (seat 0, level 3).
            drv_a.deal_matching_game(level=2, exclude_cards=set(deck[27:54]), seat=0)
            drv_a.end_current_game_if_active()
            gid_a = drv_a.deal_matching_game(level=3, exclude_cards=set(deck[27:54]), seat=0)
            target_rev_a = int(coord_a.stats()["active_rev"])
            _wait_until(lambda: coord_a.stats()["last_acked"] == (gid_a, target_rev_a), timeout_s=2.0)

            # B only starts now -> B is on game-0001 (seat 2, level 3, disjoint hand) while A is on game-0002!
            # Same table facts (level + disjoint 108-card hands + distinct seats + deal_ts window) -> auto-aligns!
            gid_b_aligned = drv_b.deal_matching_game(level=3, exclude_cards=set(deck[0:27]), seat=2)
            a_state_2 = ctrl_a.session.state
            b_state_1 = ctrl_b.session.state
            assert a_state_2 is not None and b_state_1 is not None
            auto_aligned_b = _wait_until(
                lambda: b_state_1.offline_eval_peer_hands_by_seat.get(0) == tuple(sorted(a_state_2.hand)),
                timeout_s=2.0,
            )
            auto_aligned_a = _wait_until(
                lambda: a_state_2.offline_eval_peer_hands_by_seat.get(2) == tuple(sorted(b_state_1.hand)),
                timeout_s=2.0,
            )

            # 2. Negative fail-closed check: mismatched level (A=level 9 vs B=level 3) MUST NOT align!
            drv_a.end_current_game_if_active()
            drv_b.end_current_game_if_active()
            gid_a_diff = drv_a.deal_matching_game(level=9, exclude_cards=set(deck[27:54]), seat=0)
            rev_diff = int(coord_a.stats()["active_rev"])
            _wait_until(lambda: coord_a.stats()["last_acked"] == (gid_a_diff, rev_diff), timeout_s=2.0)
            gid_b_diff = drv_b.deal_matching_game(level=3, exclude_cards=set(deck[0:27]), seat=2)
            time.sleep(0.1)
            b_state_diff = ctrl_b.session.state
            assert b_state_diff is not None
            fail_closed_mismatch = b_state_diff.offline_eval_peer_observations == {}

            return {
                "a_game_id": gid_a,
                "b_initial_game_id": gid_b_aligned,
                "b_mismatch_game_id": gid_b_diff,
                "bidirectional_auto_aligned": auto_aligned_b and auto_aligned_a,
                "mismatched_table_fail_closed": fail_closed_mismatch,
                "ok": auto_aligned_b and auto_aligned_a and fail_closed_mismatch,
            }
        finally:
            svc_a.stop()
            svc_b.stop()
            ctrl_a.close()
            ctrl_b.close()
            coord_a.close()
            coord_b.close()


# ---------------------------------------------------------------------------
# Mode A runner
# ---------------------------------------------------------------------------

def run_mode_a(
    captures: list[CaptureSource],
    *,
    rules_source: Path | None,
) -> tuple[list[CaptureReplayResult], dict[str, Any]]:
    """Run offline deterministic verification over all discovered captures."""
    results: list[CaptureReplayResult] = []
    cfg = PeerSyncConfig(
        broker_host="eval-offline.local",
        broker_port=8883,
        username="guance_eval_pair",
        password="StrongOfflineEvalPassword!2026",
        e2ee_secret=_MODE_A_SECRET,
        room_tag="offline-capture-verify",
        enabled=True,
    )

    for idx, src in enumerate(captures):
        broker = _FaultInjectingBroker()
        clients: dict[str, FakeMqttClient] = {}

        def _make_peer(dev_id: str, name: str) -> PeerSyncService:
            def _factory(cid: str, _c: PeerSyncConfig, lwt_t: str, lwt_p: bytes) -> FakeMqttClient:
                cli = FakeMqttClient(broker, cid, lwt_t, lwt_p)
                clients[dev_id] = cli
                return cli

            transport = EmqxMqttTransport(
                cfg,
                device_id=dev_id,
                device_name=name,
                app_version="verify-mode-a",
                allowed_types=OFFLINE_EVAL_MESSAGE_TYPES,
                forbidden_keys=SECRET_FORBIDDEN_PAYLOAD_KEYS,
                mqtt_client_factory=_factory,
            )
            return PeerSyncService(transport)

        svc_a = _make_peer(_DEV_A_OFFLINE, "ModeA-Sender")
        svc_b = _make_peer(_DEV_B_OFFLINE, "ModeA-Receiver")
        try:
            svc_a.start()
            svc_b.start()
            assert svc_a.snapshot().state == "connected"
            assert svc_b.snapshot().state == "connected"

            # Enable mid-replay ACK-drop + disconnect/reconnect fault injection on the first multi-game capture.
            inject_faults = idx == 0
            res = _run_capture_replay(
                src,
                rules_source=rules_source,
                svc_a=svc_a,
                svc_b=svc_b,
                dev_a=_DEV_A_OFFLINE,
                dev_b=_DEV_B_OFFLINE,
                wire_log=broker.published_log,
                secrets_to_check=[_MODE_A_SECRET, cfg.password],
                broker=broker,
                clients=clients,
                enable_fault_injection=inject_faults,
                ack_timeout_s=0.12,
                initial_backoff_s=0.03,
                max_backoff_s=0.12,
                sync_wait_s=4.0,
            )
            results.append(res)
        finally:
            svc_b.stop()
            svc_a.stop()

    boundary = verify_game_id_offset_boundary()
    return results, boundary


# ---------------------------------------------------------------------------
# Mode B runner (Real Cloud EMQX TLS 8883)
# ---------------------------------------------------------------------------

def _summarize_rtts(values: list[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
    return {
        "count": len(ordered),
        "min_ms": round(ordered[0], 2),
        "median_ms": round(statistics.median(ordered), 2),
        "mean_ms": round(statistics.mean(ordered), 2),
        "p95_ms": round(ordered[p95_idx], 2),
        "max_ms": round(ordered[-1], 2),
    }


def _try_connect_emqx_pair(
    cfg: PeerSyncConfig,
    *,
    dev_a: str,
    dev_b: str,
    check_empty_room_first: bool,
    connect_timeout_s: float = 8.0,
) -> tuple[
    PeerSyncService | None,
    PeerSyncService | None,
    list[tuple[str, bytes, bool]],
    str,
]:
    wire_log: list[tuple[str, bytes, bool]] = []
    wire_lock = threading.Lock()
    sub_rcs: list[Any] = []

    def _make_real_peer(dev_id: str, name: str) -> PeerSyncService:
        def _factory(cid: str, c: PeerSyncConfig, lwt_t: str, lwt_p: bytes) -> _SniffingPahoClient:
            raw_cli = _create_default_paho_client(cid, c, lwt_t, lwt_p)
            return _SniffingPahoClient(
                raw_cli,
                wire_log=wire_log,
                wire_lock=wire_lock,
                sub_rc_log=sub_rcs,
                clean_retained_topic=lwt_t,
            )

        tr = EmqxMqttTransport(
            cfg,
            device_id=dev_id,
            device_name=name,
            app_version="verify-mode-b",
            allowed_types=OFFLINE_EVAL_MESSAGE_TYPES,
            forbidden_keys=SECRET_FORBIDDEN_PAYLOAD_KEYS,
            mqtt_client_factory=_factory,
        )
        return PeerSyncService(tr)

    svc_a = _make_real_peer(dev_a, "ModeB-Verify-A")
    svc_b: PeerSyncService | None = None
    try:
        if not svc_a.start():
            err = svc_a.snapshot().last_error or "start_failed"
            svc_a.stop()
            return None, None, wire_log, f"A 端启动 EMQX 连接失败: {err}"

        # Wait for A to connect to broker.
        a_ready = _wait_until(
            lambda: svc_a.snapshot().state in {"waiting_peer", "connected", "conflict"},
            timeout_s=connect_timeout_s,
            step_s=0.05,
        )
        if not a_ready:
            snap_a = svc_a.snapshot()
            svc_a.stop()
            return None, None, wire_log, f"A 端连接 EMQX 超时 (state={snap_a.state}, err={snap_a.last_error})"

        # Allow retained presence / subscribe acks to settle briefly.
        time.sleep(1.0)
        with wire_lock:
            acl_denied = any(getattr(rc, "is_failure", False) for rc in sub_rcs)
        if acl_denied:
            svc_a.stop()
            return None, None, wire_log, "acl_denied"

        if check_empty_room_first:
            snap_a = svc_a.snapshot()
            if snap_a.online_peer_count > 0 or snap_a.state in {"connected", "conflict"}:
                svc_a.stop()
                return (
                    None,
                    None,
                    wire_log,
                    "room_occupied: 检测到预设房间已有在线设备，为避免触发 3 台冲突保护已安全跳过",
                )

        svc_b = _make_real_peer(dev_b, "ModeB-Verify-B")
        if not svc_b.start():
            err = svc_b.snapshot().last_error or "start_failed"
            svc_b.stop()
            svc_a.stop()
            return None, None, wire_log, f"B 端启动 EMQX 连接失败: {err}"

        paired = _wait_until(
            lambda: (
                svc_a.snapshot().state == "connected"
                and svc_b.snapshot().state == "connected"
                and svc_a.snapshot().peer_device_id == dev_b
                and svc_b.snapshot().peer_device_id == dev_a
            ),
            timeout_s=connect_timeout_s,
            step_s=0.05,
        )
        if not paired:
            sa = svc_a.snapshot()
            sb = svc_b.snapshot()
            with wire_lock:
                acl_denied_after = any(getattr(rc, "is_failure", False) for rc in sub_rcs)
            svc_b.stop()
            svc_a.stop()
            if acl_denied_after:
                return None, None, wire_log, "acl_denied"
            return (
                None,
                None,
                wire_log,
                f"EMQX 双端配对超时 (A={sa.state}/{sa.last_error}, B={sb.state}/{sb.last_error})",
            )
        return svc_a, svc_b, wire_log, "ok"
    except Exception as exc:
        if svc_b is not None:
            svc_b.stop()
        svc_a.stop()
        return None, None, wire_log, f"EMQX 连接异常: {type(exc).__name__}: {exc}"


def run_mode_b(
    sample_capture: CaptureSource,
    *,
    rules_source: Path | None,
    preset_override: str = "",
) -> dict[str, Any]:
    """Run real Cloud EMQX TLS 8883 end-to-end verification if valid preset is detected."""
    try:
        if preset_override:
            preset = load_preset_file(Path(preset_override), source="cli")
        else:
            preset = load_peer_sync_preset(app_paths(), app_base_dir=app_base_dir())
    except Exception as exc:
        return {
            "status": "SKIPPED",
            "reason": f"检测到预设文件但加载失败: {type(exc).__name__}",
        }
    if preset is None:
        return {
            "status": "SKIPPED",
            "reason": "本机未检测到 emqx_preset.json（已检查 GUANCE_EMQX_PRESET / local_data/config / config）",
        }
    if not preset.enabled:
        return {
            "status": "SKIPPED",
            "reason": "检测到 emqx_preset.json 但 enabled=false",
            "preset_redacted": redact_peer_sync_config(preset),
        }

    dev_a = f"evalverA{secrets.token_hex(12)}"
    dev_b = f"evalverB{secrets.token_hex(12)}"
    room_mode = "isolated_ephemeral_room"

    # First try isolated ephemeral room_tag so we never touch any live room.
    isolated_cfg = PeerSyncConfig(
        broker_host=preset.broker_host,
        broker_port=preset.broker_port,
        username=preset.username,
        password=preset.password,
        e2ee_secret=preset.e2ee_secret,
        room_tag=f"{preset.room_tag}-evalverify-{secrets.token_hex(4)}",
        enabled=True,
        ca_cert_path=preset.ca_cert_path,
        keepalive_s=preset.keepalive_s,
        connect_timeout_s=preset.connect_timeout_s,
        source=preset.source,
    )
    svc_a, svc_b, wire_log, conn_reason = _try_connect_emqx_pair(
        isolated_cfg, dev_a=dev_a, dev_b=dev_b, check_empty_room_first=False
    )
    active_cfg = isolated_cfg

    # If broker ACL pins guance/v1/{preset_room_id}/#, safely fall back ONLY if preset room is empty.
    if svc_a is None and conn_reason == "acl_denied":
        room_mode = "preset_room_verified_empty"
        active_cfg = preset
        svc_a, svc_b, wire_log, conn_reason = _try_connect_emqx_pair(
            preset, dev_a=dev_a, dev_b=dev_b, check_empty_room_first=True
        )

    if svc_a is None or svc_b is None:
        return {
            "status": "SKIPPED",
            "reason": conn_reason,
            "preset_redacted": redact_peer_sync_config(preset),
        }

    try:
        # 1. Measure baseline E2EE ping/pong RTT (3 rounds A->B + 1 round B->A).
        ping_rtts: list[float] = []
        for _ in range(3):
            ack_ab = svc_a.ping_peer(timeout_s=6.0)
            if ack_ab.ok and ack_ab.rtt_ms is not None:
                ping_rtts.append(float(ack_ab.rtt_ms))
        ack_ba = svc_b.ping_peer(timeout_s=6.0)
        if ack_ba.ok and ack_ba.rtt_ms is not None:
            ping_rtts.append(float(ack_ba.rtt_ms))

        # 2. Replay first 2 real games of sample_capture (covering deal, seat confirm,
        #    tribute/return exchange if present, plays, settlement & next-game clear) over TLS 8883.
        replay_res = _run_capture_replay(
            sample_capture,
            rules_source=rules_source,
            svc_a=svc_a,
            svc_b=svc_b,
            dev_a=dev_a,
            dev_b=dev_b,
            wire_log=wire_log,
            secrets_to_check=[active_cfg.e2ee_secret, active_cfg.password],
            enable_fault_injection=False,
            max_games=2,
            ack_timeout_s=4.0,
            initial_backoff_s=1.0,
            max_backoff_s=4.0,
            sync_wait_s=12.0,
        )
        return {
            "status": "PASSED" if replay_res.all_passed else "FAILED",
            "room_mode": room_mode,
            "preset_redacted": redact_peer_sync_config(active_cfg),
            "capture_used": replay_res.path,
            "frames_replayed": replay_res.frames_replayed,
            "games_covered": replay_res.games_covered,
            "exchange_hand_transitions": replay_res.exchange_hand_transitions,
            "ping_rtt": _summarize_rtts(ping_rtts),
            "eval_obs_rtt": _summarize_rtts(replay_res.eval_obs_rtts_ms),
            "eval_obs_wall_rtt": _summarize_rtts(replay_res.eval_obs_wall_rtts_ms),
            "stages": {k: v.to_dict() for k, v in replay_res.stages.items() if v.checked > 0},
            "wire_audit_ok": replay_res.wire_audit_ok,
            "wire_audit_packets": replay_res.wire_audit_packets,
            "wire_audit_failures": replay_res.wire_audit_failures,
            "diag_audit_ok": replay_res.diag_audit_ok,
            "diag_audit_failures": replay_res.diag_audit_failures,
            "isolation_checks_passed": replay_res.isolation_checks_passed,
            "isolation_failures": replay_res.isolation_failures,
            "controller_errors": replay_res.controller_errors,
            "elapsed_s": round(replay_res.elapsed_s, 2),
        }
    finally:
        svc_b.stop()
        svc_a.stop()


# ---------------------------------------------------------------------------
# CLI & Chinese summary formatter
# ---------------------------------------------------------------------------

def _aggregate_stages(results: list[CaptureReplayResult]) -> dict[str, StageCounter]:
    agg: dict[str, StageCounter] = {}
    for res in results:
        for name, sc in res.stages.items():
            dst = agg.setdefault(name, StageCounter())
            dst.checked += sc.checked
            dst.matched += sc.matched
            dst.mismatches.extend(sc.mismatches)
    return agg


def _print_report(
    mode_a_results: list[CaptureReplayResult],
    boundary: dict[str, Any],
    mode_b_summary: dict[str, Any],
) -> None:
    print("=" * 76)
    print("Guance 离线评测 E2EE 座位观测同步 — 真实历史抓包端到端验证报告")
    print("=" * 76)

    total_frames = sum(r.frames_replayed for r in mode_a_results)
    total_srv = sum(r.server_frames for r in mode_a_results)
    total_games = sum(r.games_covered for r in mode_a_results)
    all_seats = sorted({s for r in mode_a_results for s in r.observer_seats})
    all_exch = [e for r in mode_a_results for e in r.exchange_hand_transitions]

    print("\n【一、模式 A（离线确定性 FakeMqttBroker + 双完整 GuanceController）】")
    print(f"- 回放报文份数：{len(mode_a_results)} 份 | 总帧数：{total_frames}（服务端帧 {total_srv}）| 覆盖对局：{total_games} 局")
    print(f"- 覆盖观测座位：{all_seats} | 覆盖真实进还贡手牌变更：{len(all_exch)} 次 ({', '.join(all_exch) if all_exch else '无'})")
    print("\n  报文清单：")
    for r in mode_a_results:
        status = "PASS" if r.all_passed else "FAIL"
        exch_cnt = r.stages["exchange"].checked
        play_cnt = r.stages["play"].checked
        print(
            f"  - [{status}] {r.label:24s} | {r.frames_replayed:5d} 帧 | {r.games_covered:2d} 局 "
            f"| 座位={r.observer_seats} | 进还贡={exch_cnt} | 出牌校验={play_cnt:3d} "
            f"| 线缆包={r.wire_audit_packets:4d} | {r.elapsed_s:.2f}s"
        )
        print(f"      路径: {r.path}")

    agg = _aggregate_stages(mode_a_results)
    stage_names = [
        ("deal", "开局发牌（27 张）"),
        ("staggered_pre_deal", "错峰发牌预缓冲回填"),
        ("seat_confirm", "座位确认（seat=-1 -> 0..3）"),
        ("exchange", "进还贡手牌变更（27->26->27 / 27->28->27）"),
        ("start_play", "开局切入出牌态（deal -> playing）"),
        ("play", "每次出牌后剩余手牌变更"),
        ("settlement_reset", "结算与换局清零"),
        ("stale_game_rejection", "迟到旧局包防污染"),
        ("fault_ack_drop", "中途 ACK 丢包退避重试与幂等去重"),
        ("fault_disconnect_reconnect", "中途断线再重连自动补发"),
    ]
    print("\n  逐阶段逐张牌面比对一致率：")
    for key, title in stage_names:
        sc = agg.get(key, StageCounter())
        if sc.checked == 0:
            print(f"  - {title:36s}: 未触发 (0/0)")
        else:
            print(f"  - {title:36s}: {sc.matched}/{sc.checked} ({sc.rate:.2f}%)")
            for mm in sc.mismatches[:3]:
                print(f"      [MISMATCH] {mm}")

    wire_ok = all(r.wire_audit_ok for r in mode_a_results)
    diag_ok = all(r.diag_audit_ok for r in mode_a_results)
    iso_total = sum(r.isolation_checks_passed for r in mode_a_results)
    iso_fail = sum(len(r.isolation_failures) for r in mode_a_results)
    wire_pkts = sum(r.wire_audit_packets for r in mode_a_results)
    print("\n  脱敏、加密与隔离边界校验：")
    print(f"  - MQTT 线缆密文审计（无明文 match_id/cards/secret）：{'PASS' if wire_ok else 'FAIL'}（已扫描 {wire_pkts} 个加密报文）")
    print(f"  - DiagnosticLog 诊断 ZIP 导出零牌面泄露：{'PASS' if diag_ok else 'FAIL'}")
    print(f"  - 实盘视图隔离（snapshot/table/obs/v2 零对端暗牌）：{'PASS' if iso_fail == 0 else 'FAIL'}（通过 {iso_total} 次，失败 {iso_fail} 次）")
    print(
        f"  - game_id 编号错位自动对齐与负门控验证（A={boundary['a_game_id']} <-> B={boundary['b_initial_game_id']}）："
        f"{'PASS（同桌双向自动对齐，异局严格 fail-closed 零污染）' if boundary['ok'] else 'FAIL'}"
    )
    lwt_b_states = [r.lwt_same_boot_reconnect_b_state for r in mode_a_results if r.lwt_same_boot_reconnect_b_state]
    if lwt_b_states:
        b_st = lwt_b_states[0]
        note = (
            "PASS（双向恢复 connected）"
            if b_st == "connected"
            else f"BOUNDARY_FOUND（A->B 补发 100% 成功，但 B 端视角停留在 {b_st}：因同进程 LWT seq=1e9 > 重连 seq=2 被 _handle_presence 丢弃）"
        )
        print(f"  - 同进程断网触发 LWT 后重连对端视角检查：{note}")

    print("\n【二、模式 B（真实云端 EMQX TLS 8883 联调）】")
    b_status = mode_b_summary.get("status", "SKIPPED")
    print(f"- 执行状态：{b_status}")
    if b_status == "SKIPPED":
        print(f"- 跳过原因：{mode_b_summary.get('reason', 'unknown')}")
    else:
        meta = mode_b_summary.get("preset_redacted", {})
        print(
            f"- 连接摘要：port={meta.get('broker_port')} | room_id={meta.get('room_id')} "
            f"| host_hash={meta.get('broker_host_hash')} | room_mode={mode_b_summary.get('room_mode')}"
        )
        print(
            f"- 真实报文回放：{mode_b_summary.get('capture_used')} "
            f"（{mode_b_summary.get('frames_replayed')} 帧 / {mode_b_summary.get('games_covered')} 局 / "
            f"进还贡={mode_b_summary.get('exchange_hand_transitions')} / 耗时 {mode_b_summary.get('elapsed_s')}s）"
        )
        for label, key in (
            ("E2EE Ping/Pong RTT", "ping_rtt"),
            ("eval_obs ACK RTT（传输层）", "eval_obs_rtt"),
            ("eval_obs 端到端 RTT（含加密+往返）", "eval_obs_wall_rtt"),
        ):
            stat = mode_b_summary.get(key)
            if stat:
                print(
                    f"- {label}: n={stat['count']} | min={stat['min_ms']} ms | "
                    f"median={stat['median_ms']} ms | mean={stat['mean_ms']} ms | "
                    f"p95={stat['p95_ms']} ms | max={stat['max_ms']} ms"
                )
        print(
            f"- 真实线缆密文审计：{'PASS' if mode_b_summary.get('wire_audit_ok') else 'FAIL'} "
            f"（{mode_b_summary.get('wire_audit_packets')} 包） | "
            f"DiagnosticLog 导出脱敏：{'PASS' if mode_b_summary.get('diag_audit_ok') else 'FAIL'}"
        )
        for sk, sv in mode_b_summary.get("stages", {}).items():
            print(f"  · 阶段 {sk:20s}: {sv['matched']}/{sv['checked']} ({sv['rate_pct']}%)")
    print("=" * 76)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    os.environ["GUANCE_TRAINING_DATA"] = "0"
    logging.getLogger("guance.offline_eval_sync").setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(
        description="基于真实历史抓包报文端到端验证离线评测 E2EE 座位观测同步"
    )
    parser.add_argument(
        "captures",
        nargs="*",
        help="可选：显式指定一个或多个抓包路径（frames.jsonl / .mitm / 目录），不传则自动扫描项目样本",
    )
    parser.add_argument(
        "--include-local-latest",
        type=int,
        default=1,
        help="自动扫描时额外纳入 local_data/debug/captures/ 中最新的干净样本数量（默认 1）",
    )
    parser.add_argument(
        "--skip-emqx",
        action="store_true",
        help="跳过模式 B 真实云端 EMQX 联调",
    )
    parser.add_argument(
        "--preset",
        default="",
        help="可选：显式指定 emqx_preset.json 路径",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="可选：将结构化验证结果写入 JSON 文件",
    )
    args = parser.parse_args(argv)

    captures = discover_captures(args.captures, include_local_latest=max(0, int(args.include_local_latest)))
    if not captures:
        print("未找到可用的历史抓包文件。", file=sys.stderr)
        return 2

    rules_source = _discover_dev_rules_source(ROOT)
    mode_a_results, boundary = run_mode_a(captures, rules_source=rules_source)

    if args.skip_emqx:
        mode_b_summary: dict[str, Any] = {"status": "SKIPPED", "reason": "命令行参数 --skip-emqx 指定跳过"}
    else:
        mode_b_summary = run_mode_b(captures[0], rules_source=rules_source, preset_override=args.preset)

    _print_report(mode_a_results, boundary, mode_b_summary)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "rules_source": str(rules_source) if rules_source else None,
            "mode_a": [
                {
                    "label": r.label,
                    "path": r.path,
                    "all_passed": r.all_passed,
                    "frames_replayed": r.frames_replayed,
                    "server_frames": r.server_frames,
                    "games_covered": r.games_covered,
                    "game_ids": r.game_ids,
                    "observer_seats": r.observer_seats,
                    "exchange_hand_transitions": r.exchange_hand_transitions,
                    "stages": {k: v.to_dict() for k, v in r.stages.items()},
                    "isolation_checks_passed": r.isolation_checks_passed,
                    "isolation_failures": r.isolation_failures,
                    "wire_audit_ok": r.wire_audit_ok,
                    "wire_audit_packets": r.wire_audit_packets,
                    "wire_audit_failures": r.wire_audit_failures,
                    "diag_audit_ok": r.diag_audit_ok,
                    "diag_audit_failures": r.diag_audit_failures,
                    "controller_errors": r.controller_errors,
                    "lwt_same_boot_reconnect_b_state": r.lwt_same_boot_reconnect_b_state,
                    "elapsed_s": round(r.elapsed_s, 3),
                }
                for r in mode_a_results
            ],
            "game_id_offset_boundary": boundary,
            "mode_b": mode_b_summary,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    mode_a_ok = all(r.all_passed for r in mode_a_results) and bool(boundary.get("ok"))
    mode_b_ok = mode_b_summary.get("status") in {"PASSED", "SKIPPED"}
    return 0 if (mode_a_ok and mode_b_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
