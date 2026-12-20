"""Tests for offline evaluation E2EE seat observation sync, reliable retry/resync, and controller/state loop."""
from __future__ import annotations

import logging
from pathlib import Path
import threading
import time
from typing import Any
import zipfile

import pytest

from guance import bootstrap
from guance.application.controller import GuanceController
from guance.application.offline_eval_sync import (
    DEFAULT_EVAL_ACK_TIMEOUT_S,
    DEFAULT_INITIAL_BACKOFF_S,
    DEFAULT_MAX_BACKOFF_S,
    EvalObsSnapshot,
    OfflineEvalSyncCoordinator,
)
from guance.application.peer_sync_service import PeerSyncService
from guance.contracts import SourceFrame
from guance.domain.cards import full_deck
from guance.domain.events import (
    ActionEvent,
    DealEvent,
    ExchangeResolvedObserved,
    OwnSeatCandidateEvent,
    PhaseObserved,
    SettlementEvent,
    StartEvent,
)
from guance.domain.state import GameState, StateError
from guance.infrastructure.model.catalog import ModelCatalog
from guance.infrastructure.protocol.live import GAME_HOST
from guance.infrastructure.sync.emqx_mqtt import EmqxMqttTransport
from guance.infrastructure.sync.preset_store import (
    DEFAULT_PRESET_FILENAME,
    save_peer_sync_preset,
)
from guance.ports.peer_sync import (
    EVAL_OBS_MSG_TYPE,
    FORBIDDEN_PAYLOAD_KEYS,
    OFFLINE_EVAL_HOST_ENV_VAR,
    OFFLINE_EVAL_MESSAGE_TYPES,
    OFFLINE_EVAL_SYNC_ENV_VAR,
    PeerAck,
    PeerCommand,
    PeerPayloadRejectedError,
    PeerPresence,
    PeerSyncConfig,
    PeerSyncError,
    PeerSyncSnapshot,
    SECRET_FORBIDDEN_PAYLOAD_KEYS,
    TRANSPORT_MESSAGE_TYPES,
)
from guance.public_state_contract import ExchangeTransfer
from tests.infrastructure.test_peer_sync_mqtt import FakeMqttBroker, FakeMqttClient

_SECRET = "Offline-Eval-E2EE-Shared-Secret-2026!!"
_DEV_A = "aaaa1111aaaa1111aaaa1111aaaa1111"
_DEV_B = "bbbb2222bbbb2222bbbb2222bbbb2222"


def _make_config() -> PeerSyncConfig:
    return PeerSyncConfig(
        broker_host="eval-demo.ala.cn-hangzhou.emqxsl.cn",
        broker_port=8883,
        username="guance_eval_pair",
        password="StrongEvalPassword!2026",
        e2ee_secret=_SECRET,
        room_tag="offline-eval-room",
        enabled=True,
    )


def _make_eval_peer(
        broker: FakeMqttBroker,
        device_id: str,
        device_name: str,
        *,
        offline_eval: bool = True,
        clients_out: dict[str, FakeMqttClient] | None = None,
) -> tuple[PeerSyncService, EmqxMqttTransport]:
    def _factory(cid: str, _cfg: PeerSyncConfig, lwt_t: str, lwt_p: bytes) -> FakeMqttClient:
        cli = FakeMqttClient(broker, cid, lwt_t, lwt_p)
        if clients_out is not None:
            clients_out[device_id] = cli
        return cli

    transport = EmqxMqttTransport(
        _make_config(),
        device_id=device_id,
        device_name=device_name,
        app_version="0.1.0",
        allowed_types=OFFLINE_EVAL_MESSAGE_TYPES if offline_eval else TRANSPORT_MESSAGE_TYPES,
        forbidden_keys=SECRET_FORBIDDEN_PAYLOAD_KEYS if offline_eval else FORBIDDEN_PAYLOAD_KEYS,
        mqtt_client_factory=_factory,
    )
    return PeerSyncService(transport), transport


def _wait_until(predicate, *, timeout_s: float = 3.0, step_s: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step_s)
    return bool(predicate())


class _FakeSignal:
    def __init__(self) -> None:
        self._slots: list[Any] = []

    def connect(self, fn: Any) -> None:
        self._slots.append(fn)


class _HeadlessViewModel:
    """Minimal Qt-free ViewModel double for deterministic controller E2E tests."""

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
        self.statuses: list[dict[str, Any]] = []
        self.tables: list[dict[str, Any]] = []
        self.observations: list[dict[str, Any]] = []
        self.peer_sync_snapshots: list[dict[str, Any]] = []
        self.logs: list[dict[str, Any]] = []
        self.diagnostics: list[dict[str, Any]] = []
        self.phase = "idle"
        self.statusTitle = ""
        self.statusDetail = ""
        self.lastError = ""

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


def _make_paths(root: Path) -> dict[str, Path]:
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


def test_bootstrap_policy_gate_keeps_default_strict_and_enables_only_for_offline_eval_host(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GUANCE_TRAINING_DATA", "0")
    broker = FakeMqttBroker()

    def _cli_factory(cid: str, _cfg: PeerSyncConfig, lwt_t: str, lwt_p: bytes) -> FakeMqttClient:
        return FakeMqttClient(broker, cid, lwt_t, lwt_p)

    # Prepare an untracked local preset file under tmp_path.
    paths = _make_paths(tmp_path / "inst")
    save_peer_sync_preset(paths["config_dir"] / DEFAULT_PRESET_FILENAME, _make_config(), protection="plain")

    # Case 1: Explicit GUANCE_OFFLINE_EVAL_SYNC=0 keeps strictly original transport-only policy.
    vm_disabled = _HeadlessViewModel()
    ctrl_disabled = GuanceController(vm_disabled, paths=paths, accepted_host=GAME_HOST)
    svc_disabled = bootstrap._install_peer_sync(
        vm_disabled,
        paths,
        ctrl_disabled,
        env={OFFLINE_EVAL_SYNC_ENV_VAR: "0"},
        mqtt_client_factory=_cli_factory,
    )
    try:
        assert svc_disabled is not None
        transport = svc_disabled._transport
        assert transport.allowed_types == TRANSPORT_MESSAGE_TYPES
        assert transport.forbidden_keys == FORBIDDEN_PAYLOAD_KEYS
        assert ctrl_disabled._offline_eval_sync is None
        assert GAME_HOST in ctrl_disabled._mode_options().allowed_hosts
    finally:
        if svc_disabled is not None:
            svc_disabled.close()
        ctrl_disabled.close()

    # Case 1b: Default startup (env unset) enables eval sync automatically when preset exists.
    vm_default = _HeadlessViewModel()
    ctrl_default = GuanceController(vm_default, paths=paths, accepted_host=GAME_HOST)
    svc_default = bootstrap._install_peer_sync(
        vm_default,
        paths,
        ctrl_default,
        env={},
        mqtt_client_factory=_cli_factory,
    )
    try:
        assert svc_default is not None
        transport = svc_default._transport
        assert transport.allowed_types == OFFLINE_EVAL_MESSAGE_TYPES
        assert transport.forbidden_keys == SECRET_FORBIDDEN_PAYLOAD_KEYS
        assert ctrl_default._offline_eval_sync is not None
        assert GAME_HOST in ctrl_default._mode_options().allowed_hosts
    finally:
        if svc_default is not None:
            svc_default.close()
        ctrl_default.close()

        # Case 2: GUANCE_OFFLINE_EVAL_SYNC=1 with default GAME_HOST enables eval sync
        # while keeping all 4 default capture hosts intact.
        vm_game_eval = _HeadlessViewModel()
        ctrl_game_eval = GuanceController(vm_game_eval, paths=paths, accepted_host=GAME_HOST)
        svc_game_eval = bootstrap._install_peer_sync(
            vm_game_eval,
            paths,
            ctrl_game_eval,
            env={OFFLINE_EVAL_SYNC_ENV_VAR: "1"},
            mqtt_client_factory=_cli_factory,
        )
        try:
            assert svc_game_eval is not None
            transport = svc_game_eval._transport
            assert transport.allowed_types == OFFLINE_EVAL_MESSAGE_TYPES
            assert transport.forbidden_keys == SECRET_FORBIDDEN_PAYLOAD_KEYS
            assert ctrl_game_eval._offline_eval_sync is not None
            allowed = ctrl_game_eval._mode_options().allowed_hosts
            assert GAME_HOST in allowed and len(allowed) == 4
        finally:
            if svc_game_eval is not None:
                svc_game_eval.close()
            ctrl_game_eval.close()

        # Case 2b: Invalid/malformed host still fails closed even with GUANCE_OFFLINE_EVAL_SYNC=1.
        vm_bad_host = _HeadlessViewModel()
        ctrl_bad_host = GuanceController(vm_bad_host, paths=paths, accepted_host="bad/host")
        svc_bad_host = bootstrap._install_peer_sync(
            vm_bad_host,
            paths,
            ctrl_bad_host,
            env={OFFLINE_EVAL_SYNC_ENV_VAR: "1"},
            mqtt_client_factory=_cli_factory,
        )
        try:
            assert svc_bad_host is not None
            transport = svc_bad_host._transport
            assert transport.allowed_types == TRANSPORT_MESSAGE_TYPES
            assert transport.forbidden_keys == FORBIDDEN_PAYLOAD_KEYS
            assert ctrl_bad_host._offline_eval_sync is None
            assert any(item.get("event") == "peer_sync_offline_eval_blocked" for item in ctrl_bad_host.log.recent)
        finally:
            if svc_bad_host is not None:
                svc_bad_host.close()
            ctrl_bad_host.close()

        # Verify _resolve_offline_eval_host accepts valid hosts and rejects malformed host strings.
        assert bootstrap._resolve_offline_eval_host({
            OFFLINE_EVAL_SYNC_ENV_VAR: "1",
            OFFLINE_EVAL_HOST_ENV_VAR: GAME_HOST,
        }) == GAME_HOST
        assert bootstrap._resolve_offline_eval_host({
            OFFLINE_EVAL_SYNC_ENV_VAR: "1",
            OFFLINE_EVAL_HOST_ENV_VAR: "250930.xyz",
        }) == "250930.xyz"
        assert bootstrap._resolve_offline_eval_host({
            OFFLINE_EVAL_SYNC_ENV_VAR: "1",
            OFFLINE_EVAL_HOST_ENV_VAR: "250930.xyz/guance/v1",
        }) is None
        assert bootstrap._resolve_offline_eval_host({
            OFFLINE_EVAL_SYNC_ENV_VAR: "1",
            OFFLINE_EVAL_HOST_ENV_VAR: "127.0.0.1",
        }) == "127.0.0.1"

    # Case 3: Explicit GUANCE_OFFLINE_EVAL_SYNC=1 + offline eval host -> enables offline eval policy.
    vm_eval = _HeadlessViewModel()
    ctrl_eval = GuanceController(vm_eval, paths=paths, accepted_host="127.0.0.1")
    svc_eval = bootstrap._install_peer_sync(
        vm_eval,
        paths,
        ctrl_eval,
        env={
            OFFLINE_EVAL_SYNC_ENV_VAR: "1",
            OFFLINE_EVAL_HOST_ENV_VAR: "127.0.0.1",
        },
        mqtt_client_factory=_cli_factory,
    )
    try:
        assert svc_eval is not None
        transport = svc_eval._transport
        assert transport.allowed_types == OFFLINE_EVAL_MESSAGE_TYPES
        assert transport.forbidden_keys == SECRET_FORBIDDEN_PAYLOAD_KEYS
        assert ctrl_eval._offline_eval_sync is not None
        # Capture proxy is strictly locked to the offline eval host (never live Tencent hosts).
        assert ctrl_eval._mode_options().allowed_hosts == ("127.0.0.1",)
    finally:
        if svc_eval is not None:
            svc_eval.close()
        ctrl_eval.close()


def test_offline_eval_mqtt_allows_eval_obs_and_blocks_secrets_and_default_peer_rejects() -> None:
    broker = FakeMqttBroker()
    svc_a, _ = _make_eval_peer(broker, _DEV_A, "Eval-A", offline_eval=True)
    svc_b, _ = _make_eval_peer(broker, _DEV_B, "Eval-B", offline_eval=True)
    received: list[PeerCommand] = []

    def _on_eval(cmd: PeerCommand) -> tuple[bool, str]:
        received.append(cmd)
        return (True, "ok")

    svc_b.register_command_handler(EVAL_OBS_MSG_TYPE, _on_eval)
    try:
        svc_a.start()
        svc_b.start()

        hand = list(full_deck()[:27])
        payload = {"match_id": "game-0001", "seat": 0, "phase": "deal", "rev": 1, "cards": hand}
        ack = svc_a.send_command(EVAL_OBS_MSG_TYPE, payload, wait_ack=True, timeout_s=2.0)
        assert ack is not None and ack.ok is True and ack.reason == "ok"
        assert len(received) == 1
        assert received[0].payload["cards"] == hand

        # Broker must never observe plaintext match_id or cards key.
        all_wire = b"\n".join(raw for _t, raw, _r in broker.published_log)
        assert b"game-0001" not in all_wire
        assert b'"cards"' not in all_wire

        # Secret/credential keys are STILL strictly rejected in offline eval mode.
        for bad_key in ("password", "cookie", "secret", "private_key", "authorization", "e2ee_secret"):
            with pytest.raises(PeerPayloadRejectedError, match="forbidden payload key"):
                svc_a.send_command(EVAL_OBS_MSG_TYPE, {**payload, bad_key: "top-secret"}, wait_ack=True)
    finally:
        svc_b.stop()
        svc_a.stop()

    # Default-mode peer refuses eval_obs outright.
    broker_def = FakeMqttBroker()
    def_a, _ = _make_eval_peer(broker_def, _DEV_A, "Live-A", offline_eval=False)
    def_b, _ = _make_eval_peer(broker_def, _DEV_B, "Live-B", offline_eval=False)
    try:
        def_a.start()
        def_b.start()
        with pytest.raises(PeerPayloadRejectedError, match="disallowed peer message type"):
            def_a.send_command(EVAL_OBS_MSG_TYPE, {"match_id": "g1", "cards": [0x11]}, wait_ack=True)
    finally:
        def_b.stop()
        def_a.stop()


def test_coordinator_delayed_peer_disconnect_reconnect_resync_and_latest_rev_overwrite() -> None:
    broker = FakeMqttBroker()
    clients: dict[str, FakeMqttClient] = {}
    svc_a, _ = _make_eval_peer(broker, _DEV_A, "Eval-A", offline_eval=True, clients_out=clients)
    svc_b, _ = _make_eval_peer(broker, _DEV_B, "Eval-B", offline_eval=True, clients_out=clients)

    b_received: list[EvalObsSnapshot] = []
    coord_a = OfflineEvalSyncCoordinator(
        svc_a,
        ack_timeout_s=0.5,
        initial_backoff_s=0.03,
        max_backoff_s=0.12,
    )
    coord_b = OfflineEvalSyncCoordinator(
        svc_b,
        on_peer_observation=b_received.append,
        ack_timeout_s=0.5,
        initial_backoff_s=0.03,
        max_backoff_s=0.12,
    )
    deck = full_deck()
    try:
        # 1. Start A alone (peer B not yet online) and publish rev=1 then rev=2 rapidly.
        svc_a.start()
        t0 = time.monotonic()
        s1 = coord_a.publish_snapshot(
            match_id="game-0001", seat=0, phase="deal", cards=deck[:27]
        )
        s2 = coord_a.publish_snapshot(
            match_id="game-0001", seat=0, phase="playing", cards=deck[:25]
        )
        elapsed = time.monotonic() - t0
        assert s1 is not None and s1.rev == 1
        assert s2 is not None and s2.rev == 2
        assert elapsed < 0.2  # strictly non-blocking on caller thread

        # Let A hit at least one retry while B is still offline.
        assert _wait_until(lambda: coord_a.stats()["retry_count"] >= 1, timeout_s=1.0)
        assert b_received == []

        # 2. B comes online late -> A transitions to connected -> immediate auto-resync delivers ONLY latest rev=2!
        svc_b.start()
        assert _wait_until(lambda: len(b_received) == 1, timeout_s=2.0)
        assert b_received[0].match_id == "game-0001"
        assert b_received[0].rev == 2
        assert b_received[0].cards == tuple(sorted(deck[:25]))
        assert _wait_until(lambda: coord_a.stats()["last_acked"] == ("game-0001", 2), timeout_s=1.0)

        # Ensure RTT snapshot updates from ACK do NOT cause an infinite resend loop!
        time.sleep(0.15)
        attempts_after_settle = coord_a.stats()["send_attempts"]
        time.sleep(0.15)
        assert coord_a.stats()["send_attempts"] == attempts_after_settle

        # 3. B crashes and restarts with a brand-new process (empty in-memory state).
        clients[_DEV_B].crash_disconnect()
        coord_b.close()
        svc_b.stop()
        assert svc_a.snapshot().state == "waiting_peer"

        svc_b2, _ = _make_eval_peer(broker, _DEV_B, "Eval-B-Restarted", offline_eval=True, clients_out=clients)
        b2_received: list[EvalObsSnapshot] = []
        coord_b2 = OfflineEvalSyncCoordinator(
            svc_b2,
            on_peer_observation=b2_received.append,
            ack_timeout_s=0.5,
            initial_backoff_s=0.03,
            max_backoff_s=0.12,
        )
        try:
            svc_b2.start()
            # A automatically detects connected transition and resyncs active rev=2 to restarted B!
            assert _wait_until(lambda: len(b2_received) == 1, timeout_s=2.0)
            assert b2_received[0].match_id == "game-0001"
            assert b2_received[0].rev == 2
            assert b2_received[0].cards == tuple(sorted(deck[:25]))
            assert coord_a.stats()["reconnect_resync_count"] >= 2
        finally:
            coord_b2.close()
            svc_b2.stop()

        # 4. Out-of-order older packet (rev=1) or duplicate (rev=2) is idempotently ignored and still ACKs ok.
        coord_b3 = OfflineEvalSyncCoordinator(svc_b, on_peer_observation=b_received.append)
        try:
            cmd_rev2 = PeerCommand("m2", _DEV_A, _DEV_B, EVAL_OBS_MSG_TYPE, s2.to_payload(), time.time())
            cmd_rev1 = PeerCommand("m1", _DEV_A, _DEV_B, EVAL_OBS_MSG_TYPE, s1.to_payload(), time.time())
            assert coord_b3._handle_eval_obs(cmd_rev2) == (True, "ok")
            count_before = len(b_received)
            assert coord_b3._handle_eval_obs(cmd_rev2) == (True, "ok")  # duplicate
            assert coord_b3._handle_eval_obs(cmd_rev1) == (True, "ok")  # out-of-order old rev
            assert len(b_received) == count_before
            assert coord_b3.stats()["rx_ignored_stale_count"] == 2
        finally:
            coord_b3.close()
    finally:
        coord_b.close()
        coord_a.close()
        svc_b.stop()
        svc_a.stop()


def test_coordinator_backoff_schedule_timeout_retry_and_idempotent_duplicate_ack() -> None:
    """Verify 1s->2s->4s->8s->10s backoff cap, timeout recovery, and match-end retry termination."""
    assert DEFAULT_EVAL_ACK_TIMEOUT_S == 3.0
    assert DEFAULT_INITIAL_BACKOFF_S == 1.0
    assert DEFAULT_MAX_BACKOFF_S == 10.0

    class _FlakyPeerSync:
        def __init__(self, outcomes: list[Any]) -> None:
            self._outcomes = list(outcomes)
            self._lock = threading.Lock()
            self.calls: list[tuple[str, dict[str, Any], bool, float]] = []
            self._listeners: list[Any] = []
            self._handlers: dict[str, Any] = {}
            self._snap = PeerSyncSnapshot(
                configured=True,
                enabled=True,
                state="connected",
                self_device_id=_DEV_A,
                peer_device_id=_DEV_B,
                online_peer_count=1,
                active_peers=(PeerPresence(_DEV_B, "B", True, boot_id="b1"),),
            )

        def snapshot(self) -> PeerSyncSnapshot:
            return self._snap

        def register_command_handler(self, msg_type: str, handler: Any) -> None:
            self._handlers[msg_type] = handler

        def unregister_command_handler(self, msg_type: str) -> None:
            self._handlers.pop(msg_type, None)

        def add_snapshot_listener(self, cb: Any) -> None:
            self._listeners.append(cb)

        def remove_snapshot_listener(self, cb: Any) -> None:
            if cb in self._listeners:
                self._listeners.remove(cb)

        def emit_snapshot(self, snap: PeerSyncSnapshot) -> None:
            self._snap = snap
            for cb in list(self._listeners):
                cb(snap)

        def send_command(
                self,
                msg_type: str,
                payload: dict[str, Any],
                *,
                target_device_id: str | None = None,
                wait_ack: bool = False,
                timeout_s: float = 5.0,
        ) -> PeerAck | None:
            _ = target_device_id
            with self._lock:
                self.calls.append((msg_type, dict(payload), wait_ack, timeout_s))
                outcome = self._outcomes.pop(0) if self._outcomes else PeerAck("ok", _DEV_B, True, "ok")
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    # Simulate: transport_offline -> no_active_peer -> timeout -> timeout -> timeout -> ok
    # Using scaled 0.01s -> 0.02s -> 0.04s -> 0.08s -> 0.10s (exact 1:2:4:8:10 ratio) so test runs fast.
    flaky = _FlakyPeerSync([
        PeerSyncError("transport_offline"),
        PeerSyncError("no_active_peer"),
        PeerAck("m3", _DEV_B, False, "timeout"),
        PeerAck("m4", _DEV_B, False, "timeout"),
        PeerAck("m5", _DEV_B, False, "timeout"),
        PeerAck("m6", _DEV_B, True, "ok"),
    ])
    coord = OfflineEvalSyncCoordinator(
        flaky,
        ack_timeout_s=3.0,
        initial_backoff_s=0.01,
        max_backoff_s=0.10,
    )
    deck = full_deck()
    try:
        coord.publish_snapshot(match_id="m-backoff", seat=1, phase="deal", cards=deck[:27])
        assert _wait_until(lambda: coord.stats()["sent_ok_count"] == 1, timeout_s=3.0)
        st = coord.stats()
        assert st["last_acked"] == ("m-backoff", 1)
        assert len(st["retry_delays"]) == 5
        assert [round(d, 4) for d in st["retry_delays"]] == [0.01, 0.02, 0.04, 0.08, 0.10]
        # Verify send_command called with wait_ack=True and timeout_s=3.0.
        assert all(
            msg_type == EVAL_OBS_MSG_TYPE and wait_ack is True and timeout_s == 3.0
            for msg_type, _p, wait_ack, timeout_s in flaky.calls
        )

        # Verify end_match cancels ongoing retries when offline and does not resync on reconnect.
        flaky._outcomes = [PeerSyncError("transport_offline")] * 20
        flaky.emit_snapshot(PeerSyncSnapshot(configured=True, enabled=True, state="offline"))
        coord.publish_snapshot(match_id="m-end-stop", seat=1, phase="deal", cards=deck[:27])
        assert _wait_until(lambda: coord.stats()["send_attempts"] >= 7, timeout_s=1.0)
        coord.end_match("m-end-stop", seat=1)
        assert _wait_until(lambda: coord.stats()["pending_rev"] == 0, timeout_s=1.0)
        attempts_after_end = coord.stats()["send_attempts"]
        flaky.emit_snapshot(
            PeerSyncSnapshot(
                configured=True,
                enabled=True,
                state="connected",
                self_device_id=_DEV_A,
                peer_device_id=_DEV_B,
                online_peer_count=1,
                active_peers=(PeerPresence(_DEV_B, "B", True, boot_id="b2"),),
            )
        )
        time.sleep(0.1)
        # Reconnecting after match end must NOT resend the ended match.
        assert coord.stats()["send_attempts"] == attempts_after_end
        assert coord.stats()["active_match_id"] == ""
    finally:
        coord.close()


def test_end_to_end_controller_and_state_deal_exchange_play_new_game_reset_and_live_isolation(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
) -> None:
    """Full dual-instance closed loop: deal -> seat confirm -> exchange -> play -> end -> new game."""
    monkeypatch.setenv("GUANCE_TRAINING_DATA", "0")
    caplog.set_level(logging.INFO, logger="guance.offline_eval_sync")

    broker = FakeMqttBroker()
    svc_a, _ = _make_eval_peer(broker, _DEV_A, "Eval-Seat0", offline_eval=True)
    svc_b, _ = _make_eval_peer(broker, _DEV_B, "Eval-Seat2", offline_eval=True)
    coord_a = OfflineEvalSyncCoordinator(svc_a, ack_timeout_s=1.0, initial_backoff_s=0.02, max_backoff_s=0.1)
    coord_b = OfflineEvalSyncCoordinator(svc_b, ack_timeout_s=1.0, initial_backoff_s=0.02, max_backoff_s=0.1)

    events_a: dict[bytes, tuple[object, ...]] = {}
    events_b: dict[bytes, tuple[object, ...]] = {}

    vm_a = _HeadlessViewModel()
    vm_b = _HeadlessViewModel()
    paths_a = _make_paths(tmp_path / "node_a")
    paths_b = _make_paths(tmp_path / "node_b")
    ctrl_a = GuanceController(
        vm_a,
        paths=paths_a,
        aggregate_parser=lambda payload, _meta: events_a[payload],
        accepted_host="127.0.0.1",
        catalog=ModelCatalog(paths_a["models_dir"] / "catalog", paths_a["models_dir"] / "active.json",
                             root=paths_a["models_dir"]),
        offline_eval_sync=coord_a,
    )
    ctrl_b = GuanceController(
        vm_b,
        paths=paths_b,
        aggregate_parser=lambda payload, _meta: events_b[payload],
        accepted_host="127.0.0.1",
        catalog=ModelCatalog(paths_b["models_dir"] / "catalog", paths_b["models_dir"] / "active.json",
                             root=paths_b["models_dir"]),
        offline_eval_sync=coord_b,
    )

    deck = full_deck()
    hand_a = tuple(deck[0:27])
    hand_s1 = tuple(deck[27:54])
    hand_b = tuple(deck[54:81])
    hand_s3 = tuple(deck[81:108])

    seq_a = 0
    seq_b = 0

    def _feed(ctrl: GuanceController, store: dict[bytes, tuple[object, ...]], tag: bytes, evs: tuple[object, ...],
              is_a: bool) -> None:
        nonlocal seq_a, seq_b
        store[tag] = evs
        if is_a:
            seq = seq_a
            seq_a += 1
        else:
            seq = seq_b
            seq_b += 1
        ctrl._on_frame(
            SourceFrame(
                host="127.0.0.1",
                payload=tag,
                received_at=1_700_000_000.0 + seq,
                connection_id="eval-conn-1",
                sequence=seq,
                direction="server",
            )
        )

    try:
        svc_a.start()
        svc_b.start()
        assert svc_a.snapshot().state == "connected"
        assert svc_b.snapshot().state == "connected"

        # 1. Opening deal (intentionally stagger: A deals BEFORE B deals to verify pre-deal buffering!).
        _feed(ctrl_a, events_a, b"g1-deal-a", (DealEvent(my_seat=-1, level=2, hand=hand_a),), True)
        assert _wait_until(lambda: coord_a.stats()["last_acked"] == ("game-0001", 1), timeout_s=2.0)
        # B hasn't dealt yet, so A's deal is safely buffered in B's controller until B deals game-0001.
        _feed(ctrl_b, events_b, b"g1-deal-b", (DealEvent(my_seat=-1, level=2, hand=hand_b),), False)

        assert _wait_until(
            lambda: (
                    _DEV_A in ctrl_b.offline_eval_peer_observations()
                    and _DEV_B in ctrl_a.offline_eval_peer_observations()
            ),
            timeout_s=2.0,
        )
        assert ctrl_b.session.state is not None
        assert ctrl_a.session.state is not None
        assert ctrl_b.session.state.offline_eval_peer_observations[_DEV_A].cards == tuple(sorted(hand_a))
        assert ctrl_b.session.state.offline_eval_peer_observations[_DEV_A].phase == "deal"
        assert ctrl_a.session.state.offline_eval_peer_observations[_DEV_B].cards == tuple(sorted(hand_b))

        # 2. Confirm seats (A=seat 0, B=seat 2) via OwnSeatCandidateEvent.
        _feed(
            ctrl_a,
            events_a,
            b"g1-seat-a",
            (OwnSeatCandidateEvent(candidate_seat=0, candidate_seat_present=True, referenced_cards=hand_a),),
            True,
        )
        _feed(
            ctrl_b,
            events_b,
            b"g1-seat-b",
            (OwnSeatCandidateEvent(candidate_seat=2, candidate_seat_present=True, referenced_cards=hand_b),),
            False,
        )
        assert _wait_until(
            lambda: (
                    0 in ctrl_b.session.state.offline_eval_peer_hands_by_seat
                    and 2 in ctrl_a.session.state.offline_eval_peer_hands_by_seat
            ),
            timeout_s=2.0,
        )
        assert ctrl_b.session.state.offline_eval_peer_hands_by_seat[0] == tuple(sorted(hand_a))
        assert ctrl_a.session.state.offline_eval_peer_hands_by_seat[2] == tuple(sorted(hand_b))

        # 3. Tribute / Return exchange mutates A's hand: A tributes hand_a[0] -> seat 1 and receives hand_s1[0].
        tribute_card = hand_a[0]
        return_card = hand_s1[0]
        _feed(
            ctrl_a,
            events_a,
            b"g1-exch-a",
            (
                PhaseObserved(phase="TRIBUTE", active_seat=0),
                ExchangeResolvedObserved(
                    tribute_donors=(0,),
                    tribute_order=(0,),
                    anti_tribute=False,
                    return_obligations=((1, 0),),
                    transfers=(ExchangeTransfer(kind="tribute", source_seat=0, target_seat=1, card=tribute_card),),
                ),
                PhaseObserved(phase="RETURN", active_seat=1),
                ExchangeResolvedObserved(
                    transfers=(ExchangeTransfer(kind="return", source_seat=1, target_seat=0, card=return_card),),
                ),
            ),
            True,
        )
        expected_a_after_exchange = tuple(sorted((set(hand_a) - {tribute_card}) | {return_card}))
        assert _wait_until(
            lambda: ctrl_b.session.state.offline_eval_peer_hands_by_seat.get(0) == expected_a_after_exchange,
            timeout_s=2.0,
        )

        # 4. Start play and A plays 2 cards -> B observes A's remaining 25 cards in phase="playing".
        _feed(ctrl_a, events_a, b"g1-start-a", (StartEvent(first_seat=0),), True)
        _feed(ctrl_b, events_b, b"g1-start-b", (StartEvent(first_seat=0),), False)

        played_a = (expected_a_after_exchange[0], expected_a_after_exchange[1])
        expected_a_after_play = tuple(sorted(set(expected_a_after_exchange) - set(played_a)))
        play_ev = ActionEvent(
            player=0,
            kind="play",
            cards=played_a,
            combo_type=2,
            next_player=3,
            remaining_after=25,
            action_index=1,
            expected_trick=0,
        )
        _feed(ctrl_a, events_a, b"g1-play-a", (play_ev,), True)
        _feed(ctrl_b, events_b, b"g1-play-b", (play_ev,), False)

        assert _wait_until(
            lambda: (
                    ctrl_b.session.state.offline_eval_peer_observations.get(_DEV_A) is not None
                    and ctrl_b.session.state.offline_eval_peer_observations[_DEV_A].phase == "playing"
                    and ctrl_b.session.state.offline_eval_peer_hands_by_seat.get(0) == expected_a_after_play
            ),
            timeout_s=2.0,
        )

        # 5. Verify strict live-persistence / diagnostics isolation!
        # Neither snapshot(), table_snapshot(), observation(), public_state_v2(),
        # nor exported diagnostics ZIP may contain peer hands.
        state_b = ctrl_b.session.state
        assert not hasattr(state_b.snapshot(), "offline_eval_peer_observations")
        table_b = state_b.table_snapshot(ctrl_b.session.session_id, 100.0)
        assert "offline_eval_peer_observations" not in table_b
        assert str(expected_a_after_play[0]) not in str(table_b["hand"])
        obs_b = state_b.observation(ctrl_b.session.session_id, 100.0)
        assert obs_b is not None and not hasattr(obs_b, "offline_eval_peer_observations")
        v2_b = state_b.public_state_v2(ctrl_b.session.session_id).to_dict()
        assert "offline_eval" not in str(v2_b)

        diag_zip = tmp_path / "diag_export.zip"
        ctrl_b.log.export(diag_zip, status=ctrl_b._diagnostic_snapshot())
        with zipfile.ZipFile(diag_zip, "r") as zf:
            exported_text = zf.read("manifest.json").decode("utf-8") + zf.read("recent.jsonl").decode("utf-8")
        # Diagnostic export must not leak raw peer cards list/codes.
        assert '"cards"' not in exported_text
        assert "offline_eval_peer_observations" not in exported_text

        # Verify clear debug logs were emitted for bidirectional TX/RX inspection.
        log_text = "\n".join(rec.getMessage() for rec in caplog.records)
        assert "[offline_eval_sync] TX queued match_id=game-0001" in log_text
        assert "[offline_eval_sync] RX accepted" in log_text

        # 6. End game 1 -> both instances clear peer caches; start game 2 -> fresh hands synced cleanly!
        # Directly finish game-0001 cleanly on both states via terminal action + settlement.
        for ctrl, store, is_a, my_cards, s0_cards, s1_cards, s2_cards, s3_cards in (
                (ctrl_a, events_a, True, expected_a_after_play, expected_a_after_play,
                 tuple(sorted((set(hand_s1) - {return_card}) | {tribute_card})), hand_b, hand_s3),
                (ctrl_b, events_b, False, hand_b, expected_a_after_play,
                 tuple(sorted((set(hand_s1) - {return_card}) | {tribute_card})), hand_b, hand_s3),
        ):
            st = ctrl.session.state
            assert st is not None
            # Advance to terminal state cleanly via valid settlement after game end
            st.phase = "ended"
            st.current_seat = None
            st.remaining = [0, 0, 0, 0]
            st.hand = set()
            st._played_by_seat = [list(deck[0:27]), list(deck[27:54]), list(deck[54:81]), list(deck[81:108])]
            st._played_public = set(deck)
            st._finished = [0, 2, 1, 3]
            _feed(
                ctrl,
                store,
                b"g1-settle",
                (SettlementEvent(ranks_by_seat=(1, 3, 2, 4), remaining_hands=((), (), (), ())),),
                is_a,
            )

        assert _wait_until(
            lambda: (
                    ctrl_a.offline_eval_peer_observations() == {}
                    and ctrl_b.offline_eval_peer_observations() == {}
            ),
            timeout_s=2.0,
        )

        # Start game 2 with rotated hands (A gets deck[81:108], B gets deck[27:54]).
        g2_hand_a = tuple(deck[81:108])
        g2_hand_b = tuple(deck[27:54])
        _feed(ctrl_a, events_a, b"g2-deal-a", (DealEvent(my_seat=-1, level=3, hand=g2_hand_a),), True)
        _feed(ctrl_b, events_b, b"g2-deal-b", (DealEvent(my_seat=-1, level=3, hand=g2_hand_b),), False)

        assert _wait_until(
            lambda: (
                    ctrl_b.session.state is not None
                    and ctrl_b.session.state.game_id == "game-0002"
                    and ctrl_b.session.state.offline_eval_peer_observations.get(_DEV_A) is not None
                    and ctrl_a.session.state is not None
                    and ctrl_a.session.state.game_id == "game-0002"
                    and ctrl_a.session.state.offline_eval_peer_observations.get(_DEV_B) is not None
            ),
            timeout_s=2.0,
        )
        assert ctrl_b.session.state.offline_eval_peer_observations[_DEV_A].cards == tuple(sorted(g2_hand_a))
        assert ctrl_a.session.state.offline_eval_peer_observations[_DEV_B].cards == tuple(sorted(g2_hand_b))

        # Late stray game-0001 packet must be ignored and must NEVER contaminate game-0002!
        ctrl_b._on_offline_eval_peer_observation(
            EvalObsSnapshot(
                match_id="game-0001",
                sender_id=_DEV_A,
                seat=0,
                phase="playing",
                rev=99,
                cards=expected_a_after_play,
            )
        )
        assert ctrl_b.session.state.offline_eval_peer_observations[_DEV_A].match_id == "game-0002"
        assert ctrl_b.session.state.offline_eval_peer_observations[_DEV_A].cards == tuple(sorted(g2_hand_a))
    finally:
        ctrl_a.close()
        ctrl_b.close()
        svc_a.stop()
        svc_b.stop()


def test_game_state_offline_eval_peer_observation_validation_and_monotonic_rev() -> None:
    deck = full_deck()
    state = GameState("game-0001")
    state.apply_deal(DealEvent(my_seat=-1, level=2, hand=tuple(deck[:27])))

    assert state.apply_offline_eval_peer_observation(
        match_id="game-0001",
        sender_id=_DEV_A,
        seat=0,
        phase="deal",
        rev=2,
        cards=deck[27:54],
    ) is True
    assert state.offline_eval_peer_hands_by_seat == {0: tuple(sorted(deck[27:54]))}
    # State version and live state must never be mutated by peer observations.
    assert state.state_version == 1

    # Stale rev <= 2 ignored idempotently.
    assert state.apply_offline_eval_peer_observation(
        match_id="game-0001",
        sender_id=_DEV_A,
        seat=0,
        phase="deal",
        rev=1,
        cards=deck[54:81],
    ) is False
    assert state.offline_eval_peer_hands_by_seat == {0: tuple(sorted(deck[27:54]))}

    # Mismatched match_id fails closed.
    with pytest.raises(StateError, match="match_id mismatch"):
        state.apply_offline_eval_peer_observation(
            match_id="game-9999",
            sender_id=_DEV_A,
            seat=0,
            phase="deal",
            rev=3,
            cards=deck[27:54],
        )

    # Ended phase clears peer cache cleanly.
    assert state.apply_offline_eval_peer_observation(
        match_id="game-0001",
        sender_id=_DEV_A,
        seat=0,
        phase="ended",
        rev=3,
        cards=(),
    ) is True
    assert state.offline_eval_peer_observations == {}


def test_real_mqtt_ack_drop_timeout_retry_idempotent_duplicate_and_local_disconnect_reconnect() -> None:
    """Drop ACKs and simulate local broker drop on FakeMqttBroker to verify end-to-end reliability."""

    class _AckDroppingBroker(FakeMqttBroker):
        def __init__(self, drop_acks: int) -> None:
            super().__init__()
            self.drop_acks_remaining = drop_acks

        def publish(self, topic: str, payload: bytes, *, qos: int = 1, retain: bool = False) -> None:
            if "/ack/" in topic and self.drop_acks_remaining > 0:
                self.drop_acks_remaining -= 1
                with self._lock:
                    self.published_log.append((topic, bytes(payload), bool(retain)))
                return  # drop ACK in transit -> forces real sender timeout & retry!
            super().publish(topic, payload, qos=qos, retain=retain)

    broker = _AckDroppingBroker(drop_acks=2)
    clients: dict[str, FakeMqttClient] = {}
    svc_a, _ = _make_eval_peer(broker, _DEV_A, "Eval-A", offline_eval=True, clients_out=clients)
    svc_b, _ = _make_eval_peer(broker, _DEV_B, "Eval-B", offline_eval=True, clients_out=clients)

    b_received: list[EvalObsSnapshot] = []
    coord_a = OfflineEvalSyncCoordinator(
        svc_a,
        ack_timeout_s=0.12,
        initial_backoff_s=0.03,
        max_backoff_s=0.12,
    )
    coord_b = OfflineEvalSyncCoordinator(
        svc_b,
        on_peer_observation=b_received.append,
        ack_timeout_s=0.12,
        initial_backoff_s=0.03,
        max_backoff_s=0.12,
    )
    deck = full_deck()
    try:
        svc_a.start()
        svc_b.start()
        assert svc_a.snapshot().state == "connected"

        # 1. First 2 ACKs are dropped in transit -> A times out twice, retries with backoff,
        # B receives 3 packets of rev=1 but applies ONLY ONCE (idempotent!) and 3rd ACK succeeds.
        coord_a.publish_snapshot(match_id="m-ack-drop", seat=0, phase="deal", cards=deck[:27])
        assert _wait_until(lambda: coord_a.stats()["last_acked"] == ("m-ack-drop", 1), timeout_s=3.0)
        assert len(b_received) == 1
        assert coord_b.stats()["rx_accepted_count"] == 1
        assert coord_b.stats()["rx_ignored_stale_count"] == 2
        assert coord_a.stats()["retry_count"] == 2

        # 2. Local machine A drops network (offline) and reconnects -> auto-resync triggers cleanly.
        resync_before = coord_a.stats()["reconnect_resync_count"]
        clients[_DEV_A].crash_disconnect()
        assert svc_a.snapshot().state == "offline"
        clients[_DEV_A].loop_start()  # reconnects to broker, receives retained presence of B -> connected!
        assert _wait_until(
            lambda: coord_a.stats()["reconnect_resync_count"] >= resync_before + 1,
            timeout_s=2.0,
        )
        assert _wait_until(
            lambda: coord_b.stats()["rx_ignored_stale_count"] >= 3,
            timeout_s=2.0,
        )
        # B still applied rev=1 only once (idempotent on reconnect resync).
        assert len(b_received) == 1

        # 3. Malformed eval_obs payloads are cleanly rejected with ok=False ACK.
        for bad_payload in (
                {"match_id": "", "seat": 0, "phase": "deal", "rev": 1, "cards": []},
                {"match_id": "m-bad", "seat": 0, "phase": "deal", "rev": 0, "cards": []},
                {"match_id": "m-bad", "seat": 9, "phase": "deal", "rev": 1, "cards": []},
                {"match_id": "m-bad", "seat": 0, "phase": "bogus", "rev": 1, "cards": []},
                {"match_id": "m-bad", "seat": 0, "phase": "deal", "rev": 1, "cards": [deck[0], deck[0]]},
                {"match_id": "m-bad", "seat": 0, "phase": "deal", "rev": 1, "cards": [999999]},
        ):
            ack = svc_a.send_command(EVAL_OBS_MSG_TYPE, bad_payload, wait_ack=True, timeout_s=1.0)
            assert ack is not None and ack.ok is False and ack.reason.startswith("invalid_eval_obs:")
    finally:
        coord_b.close()
        coord_a.close()
        svc_b.stop()
        svc_a.stop()


def test_same_process_lwt_reconnect_restores_reverse_b_to_a_ping_and_eval_obs_repeatedly() -> None:
    """Same-process LWT disconnect + reconnect must restore B->A ping and eval_obs across repeated cycles."""
    broker = FakeMqttBroker()
    clients: dict[str, FakeMqttClient] = {}
    svc_a, _ = _make_eval_peer(broker, _DEV_A, "Eval-A", offline_eval=True, clients_out=clients)
    svc_b, _ = _make_eval_peer(broker, _DEV_B, "Eval-B", offline_eval=True, clients_out=clients)

    a_received: list[EvalObsSnapshot] = []
    b_received: list[EvalObsSnapshot] = []
    coord_a = OfflineEvalSyncCoordinator(
        svc_a,
        on_peer_observation=a_received.append,
        ack_timeout_s=0.5,
        initial_backoff_s=0.02,
        max_backoff_s=0.1,
    )
    coord_b = OfflineEvalSyncCoordinator(
        svc_b,
        on_peer_observation=b_received.append,
        ack_timeout_s=0.5,
        initial_backoff_s=0.02,
        max_backoff_s=0.1,
    )
    deck = full_deck()
    try:
        svc_a.start()
        svc_b.start()
        assert svc_a.snapshot().state == "connected"
        assert svc_b.snapshot().state == "connected"

        # Cycle 1: A hits transient disconnect (LWT) and reconnects in the same process.
        clients[_DEV_A].crash_disconnect()
        assert svc_a.snapshot().state == "offline"
        assert svc_b.snapshot().state == "waiting_peer"

        clients[_DEV_A].loop_start()
        assert svc_a.snapshot().state == "connected"
        assert svc_b.snapshot().state == "connected"
        assert svc_b.snapshot().peer_device_id == _DEV_A

        # Reverse B -> A ping and eval_obs must succeed immediately with ok ACK.
        ping_1 = svc_b.ping_peer(timeout_s=2.0)
        assert ping_1.ok is True and ping_1.reason == "pong"
        hand_b_1 = tuple(sorted(deck[27:54]))
        coord_b.publish_snapshot(match_id="m-lwt-bi", seat=2, phase="deal", cards=hand_b_1)
        assert _wait_until(lambda: coord_b.stats()["last_acked"] == ("m-lwt-bi", 1), timeout_s=2.0)
        assert len(a_received) == 1 and a_received[0].cards == hand_b_1

        # Cycle 2: A hits a second LWT disconnect and reconnects again in the same process.
        clients[_DEV_A].crash_disconnect()
        assert svc_b.snapshot().state == "waiting_peer"

        clients[_DEV_A].loop_start()
        assert svc_a.snapshot().state == "connected"
        assert svc_b.snapshot().state == "connected"

        ping_2 = svc_b.ping_peer(timeout_s=2.0)
        assert ping_2.ok is True and ping_2.reason == "pong"
        hand_b_2 = tuple(sorted(deck[27:52]))
        coord_b.publish_snapshot(match_id="m-lwt-bi", seat=2, phase="playing", cards=hand_b_2)
        assert _wait_until(lambda: coord_b.stats()["last_acked"] == ("m-lwt-bi", 2), timeout_s=2.0)
        assert len(a_received) == 2 and a_received[1].cards == hand_b_2 and a_received[1].phase == "playing"

        # Forward A -> B eval_obs continues to work seamlessly as well.
        hand_a_1 = tuple(sorted(deck[:25]))
        coord_a.publish_snapshot(match_id="m-lwt-bi", seat=0, phase="playing", cards=hand_a_1)
        assert _wait_until(lambda: coord_a.stats()["last_acked"] == ("m-lwt-bi", 1), timeout_s=2.0)
        assert len(b_received) == 1 and b_received[0].cards == hand_a_1
    finally:
        coord_b.close()
        coord_a.close()
        svc_b.stop()
        svc_a.stop()


def test_peer_process_restart_new_boot_id_accepts_rev1_while_same_boot_rejects_stale(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Restarted peer with fresh boot_id must be accepted at rev=1 for the same match_id."""
    monkeypatch.setenv("GUANCE_TRAINING_DATA", "0")
    broker = FakeMqttBroker()
    clients: dict[str, FakeMqttClient] = {}
    svc_a1, _ = _make_eval_peer(broker, _DEV_A, "Eval-A-Boot1", offline_eval=True, clients_out=clients)
    svc_b, _ = _make_eval_peer(broker, _DEV_B, "Eval-B", offline_eval=True, clients_out=clients)
    coord_a1 = OfflineEvalSyncCoordinator(svc_a1, ack_timeout_s=0.5, initial_backoff_s=0.02, max_backoff_s=0.1)
    coord_b = OfflineEvalSyncCoordinator(svc_b, ack_timeout_s=0.5, initial_backoff_s=0.02, max_backoff_s=0.1)
    ev_b: dict[bytes, tuple[object, ...]] = {}
    paths_b = _make_paths(tmp_path / "node_b")
    ctrl_b = GuanceController(
        _HeadlessViewModel(),
        paths=paths_b,
        aggregate_parser=lambda p, _m: ev_b[p],
        accepted_host="127.0.0.1",
        catalog=ModelCatalog(paths_b["models_dir"] / "catalog", paths_b["models_dir"] / "active.json",
                             root=paths_b["models_dir"]),
        offline_eval_sync=coord_b,
    )
    deck = full_deck()
    hand_b = tuple(deck[54:81])
    svc_a2: PeerSyncService | None = None
    coord_a2: OfflineEvalSyncCoordinator | None = None
    try:
        svc_a1.start()
        svc_b.start()
        ev_b[b"b-deal"] = (DealEvent(my_seat=-1, level=4, hand=hand_b),)
        ctrl_b._on_frame(SourceFrame("127.0.0.1", b"b-deal", 1_700_000_000.0, "c1", 0, "server"))

        # Boot 1 sends rev=1, rev=2, rev=3.
        hand_a_r1 = tuple(sorted(deck[:27]))
        hand_a_r2 = tuple(sorted(deck[:26]))
        hand_a_r3 = tuple(sorted(deck[:25]))
        coord_a1.publish_snapshot(match_id="game-0001", seat=0, phase="deal", cards=hand_a_r1, level=4)
        assert _wait_until(lambda: coord_a1.stats()["last_acked"] == ("game-0001", 1), timeout_s=2.0)
        coord_a1.publish_snapshot(match_id="game-0001", seat=0, phase="playing", cards=hand_a_r2, level=4)
        assert _wait_until(lambda: coord_a1.stats()["last_acked"] == ("game-0001", 2), timeout_s=2.0)
        coord_a1.publish_snapshot(match_id="game-0001", seat=0, phase="playing", cards=hand_a_r3, level=4)
        assert _wait_until(lambda: coord_a1.stats()["last_acked"] == ("game-0001", 3), timeout_s=2.0)
        assert ctrl_b.session.state is not None
        assert ctrl_b.session.state.offline_eval_peer_hands_by_seat[0] == hand_a_r3
        boot1 = ctrl_b.session.state.offline_eval_peer_observations[_DEV_A].sender_boot_id
        assert boot1 != ""

        # Same boot_id stale rev=2 must still be ignored idempotently.
        stale_cmd = PeerCommand(
            "stale-b1", _DEV_A, _DEV_B, EVAL_OBS_MSG_TYPE,
            {"match_id": "game-0001", "seat": 0, "phase": "playing", "rev": 2, "cards": list(hand_a_r2)},
            time.time(),
            sender_boot_id=boot1,
        )
        assert coord_b._handle_eval_obs(stale_cmd) == (True, "ok")
        assert ctrl_b.session.state.offline_eval_peer_hands_by_seat[0] == hand_a_r3

        # Simulate A process restart -> brand new transport/boot_id -> starts fresh at rev=1!
        clients[_DEV_A].crash_disconnect()
        coord_a1.close()
        svc_a1.stop()

        svc_a2, _ = _make_eval_peer(broker, _DEV_A, "Eval-A-Boot2", offline_eval=True, clients_out=clients)
        coord_a2 = OfflineEvalSyncCoordinator(svc_a2, ack_timeout_s=0.5, initial_backoff_s=0.02, max_backoff_s=0.1)
        svc_a2.start()
        assert svc_b.snapshot().state == "connected"

        hand_a_restarted = tuple(sorted(deck[:24]))
        coord_a2.publish_snapshot(match_id="game-0001", seat=0, phase="playing", cards=hand_a_restarted, level=4)
        assert _wait_until(lambda: coord_a2.stats()["last_acked"] == ("game-0001", 1), timeout_s=2.0)
        assert _wait_until(
            lambda: ctrl_b.session.state.offline_eval_peer_hands_by_seat.get(0) == hand_a_restarted,
            timeout_s=2.0,
        )
        obs_after = ctrl_b.session.state.offline_eval_peer_observations[_DEV_A]
        assert obs_after.rev == 1 and obs_after.sender_boot_id != boot1
    finally:
        ctrl_b.close()
        if coord_a2 is not None:
            coord_a2.close()
        coord_a1.close()
        coord_b.close()
        if svc_a2 is not None:
            svc_a2.stop()
        svc_b.stop()
        svc_a1.stop()


def test_controller_error_pause_invalidates_offline_eval_snapshot_and_recovers_on_next_deal(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Game-scoped protocol/state error must clear peer hand, stop reconnect resend, and recover next deal."""
    monkeypatch.setenv("GUANCE_TRAINING_DATA", "0")
    broker = FakeMqttBroker()
    clients: dict[str, FakeMqttClient] = {}
    svc_a, _ = _make_eval_peer(broker, _DEV_A, "Eval-A", offline_eval=True, clients_out=clients)
    svc_b, _ = _make_eval_peer(broker, _DEV_B, "Eval-B", offline_eval=True, clients_out=clients)
    coord_a = OfflineEvalSyncCoordinator(svc_a, ack_timeout_s=0.5, initial_backoff_s=0.02, max_backoff_s=0.1)
    coord_b = OfflineEvalSyncCoordinator(svc_b, ack_timeout_s=0.5, initial_backoff_s=0.02, max_backoff_s=0.1)
    ev_a: dict[bytes, tuple[object, ...]] = {}
    ev_b: dict[bytes, tuple[object, ...]] = {}

    def _parse_a(payload: bytes, _meta: Any) -> tuple[object, ...]:
        if payload == b"bad-frame":
            raise ValueError("corrupted protocol payload")
        return ev_a[payload]

    paths_a = _make_paths(tmp_path / "node_a")
    paths_b = _make_paths(tmp_path / "node_b")
    ctrl_a = GuanceController(
        _HeadlessViewModel(), paths=paths_a, aggregate_parser=_parse_a, accepted_host="127.0.0.1",
        catalog=ModelCatalog(paths_a["models_dir"] / "catalog", paths_a["models_dir"] / "active.json",
                             root=paths_a["models_dir"]),
        recover_paused_on_next_deal=True, offline_eval_sync=coord_a,
    )
    ctrl_b = GuanceController(
        _HeadlessViewModel(), paths=paths_b, aggregate_parser=lambda p, _m: ev_b[p], accepted_host="127.0.0.1",
        catalog=ModelCatalog(paths_b["models_dir"] / "catalog", paths_b["models_dir"] / "active.json",
                             root=paths_b["models_dir"]),
        recover_paused_on_next_deal=True, offline_eval_sync=coord_b,
    )
    deck = full_deck()
    hand_a1 = tuple(deck[0:27])
    hand_b1 = tuple(deck[54:81])
    hand_a2 = tuple(deck[27:54])
    hand_b2 = tuple(deck[81:108])
    try:
        svc_a.start()
        svc_b.start()

        # Deal game-0001 on both sides.
        ev_a[b"g1-deal-a"] = (
            DealEvent(my_seat=-1, level=3, hand=hand_a1),
            OwnSeatCandidateEvent(candidate_seat=0, candidate_seat_present=True, referenced_cards=hand_a1),
        )
        ev_b[b"g1-deal-b"] = (
            DealEvent(my_seat=-1, level=3, hand=hand_b1),
            OwnSeatCandidateEvent(candidate_seat=2, candidate_seat_present=True, referenced_cards=hand_b1),
        )
        ctrl_a._on_frame(SourceFrame("127.0.0.1", b"g1-deal-a", 1_700_000_001.0, "c1", 0, "server"))
        ctrl_b._on_frame(SourceFrame("127.0.0.1", b"g1-deal-b", 1_700_000_001.0, "c1", 0, "server"))
        assert _wait_until(
            lambda: ctrl_b.session.state is not None
                    and ctrl_b.session.state.offline_eval_peer_hands_by_seat.get(0) == tuple(sorted(hand_a1)),
            timeout_s=2.0,
        )

        # Corrupt frame on A pauses game-0001 -> A must immediately invalidate active snapshot and clear B!
        ctrl_a._on_frame(SourceFrame("127.0.0.1", b"bad-frame", 1_700_000_002.0, "c1", 1, "server"))
        assert ctrl_a.session.paused is True
        assert coord_a.stats()["active_match_id"] == ""
        assert _wait_until(
            lambda: ctrl_b.session.state is not None and ctrl_b.session.state.offline_eval_peer_observations == {},
            timeout_s=2.0,
        )

        # Reconnecting MQTT while paused must NOT resend frozen broken game-0001 hand to B.
        clients[_DEV_A].crash_disconnect()
        clients[_DEV_A].loop_start()
        time.sleep(0.12)
        assert ctrl_b.session.state.offline_eval_peer_observations == {}

        # Next fresh deal auto-recovers A (game-0002) and syncs cleanly with B (game-0002)!
        ev_a[b"g2-deal-a"] = (
            DealEvent(my_seat=-1, level=4, hand=hand_a2),
            OwnSeatCandidateEvent(candidate_seat=0, candidate_seat_present=True, referenced_cards=hand_a2),
        )
        ctrl_a._on_frame(SourceFrame("127.0.0.1", b"g2-deal-a", 1_700_000_010.0, "c1", 2, "server"))

        st_b = ctrl_b.session.state
        st_b.phase = "ended"
        st_b.current_seat = None
        st_b.remaining = [0, 0, 0, 0]
        st_b.hand = set()
        st_b._played_by_seat = [list(deck[0:27]), list(deck[27:54]), list(deck[54:81]), list(deck[81:108])]
        st_b._played_public = set(deck)
        st_b._finished = [0, 2, 1, 3]
        ev_b[b"g1-settle-b"] = (SettlementEvent(ranks_by_seat=(1, 3, 2, 4), remaining_hands=((), (), (), ())),)
        ctrl_b._on_frame(SourceFrame("127.0.0.1", b"g1-settle-b", 1_700_000_009.0, "c1", 1, "server"))

        ev_b[b"g2-deal-b"] = (
            DealEvent(my_seat=-1, level=4, hand=hand_b2),
            OwnSeatCandidateEvent(candidate_seat=2, candidate_seat_present=True, referenced_cards=hand_b2),
        )
        ctrl_b._on_frame(SourceFrame("127.0.0.1", b"g2-deal-b", 1_700_000_010.0, "c1", 2, "server"))

        assert _wait_until(
            lambda: ctrl_b.session.state is not None
                    and ctrl_b.session.state.game_id == "game-0002"
                    and ctrl_b.session.state.offline_eval_peer_hands_by_seat.get(0) == tuple(sorted(hand_a2))
                    and ctrl_a.session.state is not None
                    and ctrl_a.session.state.game_id == "game-0002"
                    and ctrl_a.session.state.offline_eval_peer_hands_by_seat.get(2) == tuple(sorted(hand_b2)),
            timeout_s=2.0,
        )
    finally:
        ctrl_a.close()
        ctrl_b.close()
        coord_a.close()
        coord_b.close()
        svc_b.stop()
        svc_a.stop()


def test_cross_pc_match_id_offset_bidirectional_auto_alignment_restart_and_fail_closed_gates(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offset local game counters (A=game-0002 vs B=game-0001) align bidirectionally under 6 hard gates."""
    monkeypatch.setenv("GUANCE_TRAINING_DATA", "0")
    broker = FakeMqttBroker()
    clients: dict[str, FakeMqttClient] = {}
    svc_a, _ = _make_eval_peer(broker, _DEV_A, "Eval-A", offline_eval=True, clients_out=clients)
    svc_b, _ = _make_eval_peer(broker, _DEV_B, "Eval-B", offline_eval=True, clients_out=clients)
    coord_a = OfflineEvalSyncCoordinator(svc_a, ack_timeout_s=0.5, initial_backoff_s=0.02, max_backoff_s=0.1)
    coord_b = OfflineEvalSyncCoordinator(svc_b, ack_timeout_s=0.5, initial_backoff_s=0.02, max_backoff_s=0.1)
    ev_a: dict[bytes, tuple[object, ...]] = {}
    ev_b: dict[bytes, tuple[object, ...]] = {}
    paths_a = _make_paths(tmp_path / "node_a")
    paths_b = _make_paths(tmp_path / "node_b")
    ctrl_a = GuanceController(
        _HeadlessViewModel(), paths=paths_a, aggregate_parser=lambda p, _m: ev_a[p], accepted_host="127.0.0.1",
        catalog=ModelCatalog(paths_a["models_dir"] / "catalog", paths_a["models_dir"] / "active.json",
                             root=paths_a["models_dir"]),
        offline_eval_sync=coord_a,
    )
    ctrl_b = GuanceController(
        _HeadlessViewModel(), paths=paths_b, aggregate_parser=lambda p, _m: ev_b[p], accepted_host="127.0.0.1",
        catalog=ModelCatalog(paths_b["models_dir"] / "catalog", paths_b["models_dir"] / "active.json",
                             root=paths_b["models_dir"]),
        offline_eval_sync=coord_b,
    )
    deck = full_deck()
    seq_a = [0]
    seq_b = [0]

    def _feed(ctrl: GuanceController, store: dict[bytes, tuple[object, ...]], seq_box: list[int], tag: bytes,
              evs: tuple[object, ...]) -> None:
        store[tag] = evs
        s = seq_box[0]
        seq_box[0] += 1
        ctrl._on_frame(SourceFrame("127.0.0.1", tag, 1_700_000_000.0 + s, "c1", s, "server"))

    def _settle(ctrl: GuanceController, store: dict[bytes, tuple[object, ...]], seq_box: list[int], tag: bytes) -> None:
        st = ctrl.session.state
        assert st is not None
        st.phase = "ended"
        st.current_seat = None
        st.remaining = [0, 0, 0, 0]
        st.hand = set()
        st._played_by_seat = [list(deck[0:27]), list(deck[27:54]), list(deck[54:81]), list(deck[81:108])]
        st._played_public = set(deck)
        st._finished = [0, 2, 1, 3]
        _feed(ctrl, store, seq_box, tag,
              (SettlementEvent(ranks_by_seat=(1, 3, 2, 4), remaining_hands=((), (), (), ())),))

    svc_a2: PeerSyncService | None = None
    coord_a2: OfflineEvalSyncCoordinator | None = None
    ctrl_a2: GuanceController | None = None
    try:
        svc_a.start()
        # 1. A plays and settles game-0001 ALONE before B even starts -> A will be 1 game ahead!
        _feed(ctrl_a, ev_a, seq_a, b"a-g1", (
            DealEvent(my_seat=-1, level=2, hand=tuple(deck[0:27])),
            OwnSeatCandidateEvent(candidate_seat=0, candidate_seat_present=True, referenced_cards=tuple(deck[0:27])),
        ))
        _settle(ctrl_a, ev_a, seq_a, b"a-g1-end")

        # 2. B comes online; A deals game-0002 BEFORE B deals game-0001 (staggered + offset!).
        svc_b.start()
        assert svc_a.snapshot().state == "connected" and svc_b.snapshot().state == "connected"

        hand_a2 = tuple(deck[0:27])
        hand_b1 = tuple(deck[54:81])
        _feed(ctrl_a, ev_a, seq_a, b"a-g2", (
            DealEvent(my_seat=-1, level=5, hand=hand_a2),
            OwnSeatCandidateEvent(candidate_seat=0, candidate_seat_present=True, referenced_cards=hand_a2),
        ))
        assert _wait_until(lambda: coord_a.stats()["last_acked"] == ("game-0002", 2), timeout_s=2.0)

        # Now B deals its first game (game-0001) at same level=5 with disjoint hand -> bidirectional auto-alignment!
        _feed(ctrl_b, ev_b, seq_b, b"b-g1", (
            DealEvent(my_seat=-1, level=5, hand=hand_b1),
            OwnSeatCandidateEvent(candidate_seat=2, candidate_seat_present=True, referenced_cards=hand_b1),
        ))
        assert _wait_until(
            lambda: ctrl_b.session.state is not None
                    and ctrl_b.session.state.game_id == "game-0001"
                    and ctrl_b.session.state.offline_eval_peer_hands_by_seat.get(0) == tuple(sorted(hand_a2))
                    and ctrl_a.session.state is not None
                    and ctrl_a.session.state.game_id == "game-0002"
                    and ctrl_a.session.state.offline_eval_peer_hands_by_seat.get(2) == tuple(sorted(hand_b1)),
            timeout_s=2.0,
        )
        assert any(rec.get("event") == "offline_eval_match_aligned" for rec in ctrl_b.log.recent)
        assert any(rec.get("event") == "offline_eval_match_aligned" for rec in ctrl_a.log.recent)

        # Start play and A plays 2 cards -> aliased B updates accurately to 25 cards!
        _feed(ctrl_a, ev_a, seq_a, b"a-g2-start", (StartEvent(first_seat=0),))
        _feed(ctrl_b, ev_b, seq_b, b"b-g1-start", (StartEvent(first_seat=0),))
        played = (hand_a2[0], hand_a2[1])
        expected_rem = tuple(sorted(set(hand_a2) - set(played)))
        act = ActionEvent(player=0, kind="play", cards=played, combo_type=2, next_player=3,
                          remaining_after=25, action_index=1, expected_trick=0)
        _feed(ctrl_a, ev_a, seq_a, b"a-g2-play", (act,))
        _feed(ctrl_b, ev_b, seq_b, b"b-g1-play", (act,))
        assert _wait_until(
            lambda: ctrl_b.session.state.offline_eval_peer_hands_by_seat.get(0) == expected_rem,
            timeout_s=2.0,
        )

        # Settlement clears both sides AND closes aliased remotes cleanly.
        _settle(ctrl_a, ev_a, seq_a, b"a-g2-end")
        assert _wait_until(lambda: ctrl_b.session.state.offline_eval_peer_observations == {}, timeout_s=2.0)
        _settle(ctrl_b, ev_b, seq_b, b"b-g1-end")

        # 3. A restarts as brand-new process (new boot_id, resets to game-0001) while B advances to game-0002!
        ctrl_a.close()
        coord_a.close()
        svc_a.stop()

        svc_a2, _ = _make_eval_peer(broker, _DEV_A, "Eval-A-Restarted", offline_eval=True, clients_out=clients)
        coord_a2 = OfflineEvalSyncCoordinator(svc_a2, ack_timeout_s=0.5, initial_backoff_s=0.02, max_backoff_s=0.1)
        ev_a2: dict[bytes, tuple[object, ...]] = {}
        seq_a2 = [0]
        paths_a2 = _make_paths(tmp_path / "node_a2")
        ctrl_a2 = GuanceController(
            _HeadlessViewModel(), paths=paths_a2, aggregate_parser=lambda p, _m: ev_a2[p], accepted_host="127.0.0.1",
            catalog=ModelCatalog(paths_a2["models_dir"] / "catalog", paths_a2["models_dir"] / "active.json",
                                 root=paths_a2["models_dir"]),
            offline_eval_sync=coord_a2,
        )
        svc_a2.start()
        assert svc_b.snapshot().state == "connected"

        hand_a_new = tuple(deck[27:54])
        hand_b2 = tuple(deck[81:108])
        _feed(ctrl_b, ev_b, seq_b, b"b-g2", (
            DealEvent(my_seat=-1, level=7, hand=hand_b2),
            OwnSeatCandidateEvent(candidate_seat=2, candidate_seat_present=True, referenced_cards=hand_b2),
        ))
        _feed(ctrl_a2, ev_a2, seq_a2, b"a2-g1", (
            DealEvent(my_seat=-1, level=7, hand=hand_a_new),
            OwnSeatCandidateEvent(candidate_seat=0, candidate_seat_present=True, referenced_cards=hand_a_new),
        ))
        assert _wait_until(
            lambda: ctrl_b.session.state is not None
                    and ctrl_b.session.state.game_id == "game-0002"
                    and ctrl_b.session.state.offline_eval_peer_hands_by_seat.get(0) == tuple(sorted(hand_a_new))
                    and ctrl_a2.session.state is not None
                    and ctrl_a2.session.state.game_id == "game-0001"
                    and ctrl_a2.session.state.offline_eval_peer_hands_by_seat.get(2) == tuple(sorted(hand_b2)),
            timeout_s=2.0,
        )

        # 4. Fail-closed negative gates on a fresh unbound game-0003 on B (level=7, seat=2, hand=deck[81:108]).
        _settle(ctrl_a2, ev_a2, seq_a2, b"a2-g1-end")
        _settle(ctrl_b, ev_b, seq_b, b"b-g2-end")
        _feed(ctrl_b, ev_b, seq_b, b"b-g3", (
            DealEvent(my_seat=-1, level=7, hand=hand_b2),
            OwnSeatCandidateEvent(candidate_seat=2, candidate_seat_present=True, referenced_cards=hand_b2),
        ))
        now = time.time()
        # Gate 3: wrong level -> rejected.
        ctrl_b._on_offline_eval_peer_observation(EvalObsSnapshot(
            match_id="game-0091", sender_id=_DEV_A, sender_boot_id="boot-neg",
            seat=0, phase="deal", rev=1, cards=tuple(sorted(deck[0:27])), level=9, deal_ts=now,
        ))
        # Gate 4a: overlapping physical card -> rejected.
        ctrl_b._on_offline_eval_peer_observation(EvalObsSnapshot(
            match_id="game-0092", sender_id=_DEV_A, sender_boot_id="boot-neg",
            seat=0, phase="deal", rev=1, cards=tuple(sorted(deck[0:26] + (hand_b2[0],))), level=7, deal_ts=now,
        ))
        # Gate 4b: same confirmed seat (2 == 2) -> rejected.
        ctrl_b._on_offline_eval_peer_observation(EvalObsSnapshot(
            match_id="game-0093", sender_id=_DEV_A, sender_boot_id="boot-neg",
            seat=2, phase="deal", rev=1, cards=tuple(sorted(deck[0:27])), level=7, deal_ts=now,
        ))
        # Gate 5: stale deal_ts (>60s old) -> rejected.
        ctrl_b._on_offline_eval_peer_observation(EvalObsSnapshot(
            match_id="game-0094", sender_id=_DEV_A, sender_boot_id="boot-neg",
            seat=0, phase="deal", rev=1, cards=tuple(sorted(deck[0:27])), level=7, deal_ts=now - 120.0,
        ))
        assert ctrl_b.session.state.offline_eval_peer_observations == {}
    finally:
        if ctrl_a2 is not None:
            ctrl_a2.close()
        ctrl_a.close()
        ctrl_b.close()
        if coord_a2 is not None:
            coord_a2.close()
        coord_a.close()
        coord_b.close()
        if svc_a2 is not None:
            svc_a2.stop()
        svc_b.stop()
        svc_a.stop()


def test_bootstrap_clock_skew_writes_secret_free_diagnostic_log(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bootstrap peer sync hook must record card/secret-free clock_skew warning in DiagnosticLog."""
    monkeypatch.setenv("GUANCE_TRAINING_DATA", "0")
    broker = FakeMqttBroker()
    paths = _make_paths(tmp_path / "inst_skew")
    save_peer_sync_preset(paths["config_dir"] / DEFAULT_PRESET_FILENAME, _make_config(), protection="plain")

    vm = _HeadlessViewModel()
    ctrl = GuanceController(vm, paths=paths, accepted_host="127.0.0.1")
    svc = bootstrap._install_peer_sync(
        vm,
        paths,
        ctrl,
        env={OFFLINE_EVAL_SYNC_ENV_VAR: "1", OFFLINE_EVAL_HOST_ENV_VAR: "127.0.0.1"},
        mqtt_client_factory=lambda cid, _c, lt, lp: FakeMqttClient(broker, cid, lt, lp),
    )
    try:
        assert svc is not None
        svc._transport._record_clock_skew("cmd", 125.0)
        skew_logs = [item for item in ctrl.log.recent if item.get("event") == "peer_sync_clock_skew_suspected"]
        assert len(skew_logs) == 1
        assert skew_logs[0].get("detail") == "clock_skew:125s"
        assert _SECRET not in str(skew_logs[0])
    finally:
        if svc is not None:
            svc.close()
        ctrl.close()


def test_bootstrap_missing_preset_logs_not_configured_and_updates_vm(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing emqx_preset.json must leave explicit diagnostic proof instead of silent None."""
    monkeypatch.setenv("GUANCE_TRAINING_DATA", "0")
    monkeypatch.setattr(bootstrap, "app_base_dir", lambda: tmp_path / "app_base")
    paths = _make_paths(tmp_path / "inst_missing")
    vm = _HeadlessViewModel()
    ctrl = GuanceController(vm, paths=paths, accepted_host="127.0.0.1")
    try:
        svc = bootstrap._install_peer_sync(vm, paths, ctrl, env={})
        assert svc is None
        events = [item.get("event") for item in ctrl.log.recent]
        assert "peer_sync_not_configured" in events
        assert vm.peer_sync_snapshots
        assert vm.peer_sync_snapshots[-1].get("configured") is False
        assert vm.peer_sync_snapshots[-1].get("state") == "disabled"
    finally:
        ctrl.close()


def test_diagnostics_export_peer_sync_stats_and_ephemeral_partner_hand_ui_projection(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Diagnostics manifest includes redacted peer_sync/offline_eval stats without leaking cards;
    controller projects ephemeral partner hand to ViewModel and clears it on settlement."""
    monkeypatch.setenv("GUANCE_TRAINING_DATA", "0")
    broker = FakeMqttBroker()
    cfg = _make_config()

    class _PartnerTrackingViewModel(_HeadlessViewModel):
        def __init__(self) -> None:
            super().__init__()
            self.partner_hand_updates: list[dict[str, Any]] = []

        def apply_partner_hand(self, data: dict[str, Any]) -> None:
            self.partner_hand_updates.append(dict(data))

    vm_a = _PartnerTrackingViewModel()
    vm_b = _PartnerTrackingViewModel()
    paths_a = _make_paths(tmp_path / "proj_a")
    paths_b = _make_paths(tmp_path / "proj_b")
    events_a: dict[bytes, tuple[Any, ...]] = {}
    events_b: dict[bytes, tuple[Any, ...]] = {}

    ctrl_a = GuanceController(
        vm_a, paths=paths_a, aggregate_parser=lambda p, _m: events_a[p], accepted_host="127.0.0.1"
    )
    ctrl_b = GuanceController(
        vm_b, paths=paths_b, aggregate_parser=lambda p, _m: events_b[p], accepted_host="127.0.0.1"
    )
    svc_a, _ = _make_eval_peer(broker, _DEV_A, "PC-A", offline_eval=True)
    svc_b, _ = _make_eval_peer(broker, _DEV_B, "PC-B", offline_eval=True)
    coord_a = OfflineEvalSyncCoordinator(svc_a, ack_timeout_s=0.5, initial_backoff_s=0.05, max_backoff_s=0.2)
    coord_b = OfflineEvalSyncCoordinator(svc_b, ack_timeout_s=0.5, initial_backoff_s=0.05, max_backoff_s=0.2)
    ctrl_a.attach_peer_sync(svc_a)
    ctrl_b.attach_peer_sync(svc_b)
    ctrl_a.attach_offline_eval_sync(coord_a)
    ctrl_b.attach_offline_eval_sync(coord_b)
    seq_by_ctrl: dict[int, int] = {}

    def _feed_local(ctrl: GuanceController, store: dict[bytes, tuple[Any, ...]], tag: bytes, evs: tuple[Any, ...]) -> None:
        cur = seq_by_ctrl.get(id(ctrl), 0)
        seq_by_ctrl[id(ctrl)] = cur + 1
        store[tag] = evs
        ctrl._on_frame(
            SourceFrame(
                host="127.0.0.1",
                direction="server",
                sequence=cur,
                received_at=1_700_000_000.0 + cur,
                payload=tag,
                connection_id="c-proj",
            )
        )

    try:
        svc_a.start()
        svc_b.start()
        assert _wait_until(
            lambda: svc_a.snapshot().state == "connected" and svc_b.snapshot().state == "connected",
            timeout_s=2.0,
        )

        deck = full_deck()
        hand_a = tuple(sorted(deck[0:27]))
        hand_b = tuple(sorted(deck[54:81]))
        _feed_local(ctrl_a, events_a, b"deal-a", (DealEvent(level=5, my_seat=-1, hand=hand_a),))
        _feed_local(ctrl_b, events_b, b"deal-b", (DealEvent(level=5, my_seat=-1, hand=hand_b),))
        _feed_local(ctrl_a, events_a, b"seat-a", (OwnSeatCandidateEvent(candidate_seat=0, candidate_seat_present=True, referenced_cards=hand_a),))
        _feed_local(ctrl_b, events_b, b"seat-b", (OwnSeatCandidateEvent(candidate_seat=2, candidate_seat_present=True, referenced_cards=hand_b),))

        assert _wait_until(
            lambda: bool(vm_b.partner_hand_updates)
            and vm_b.partner_hand_updates[-1].get("synced") is True
            and tuple(sorted(vm_b.partner_hand_updates[-1].get("cards", ()))) == hand_a,
            timeout_s=2.0,
        )
        assert vm_b.partner_hand_updates[-1]["visible"] is True
        assert vm_b.partner_hand_updates[-1]["count"] == 27

        # Export diagnostics ZIP: must expose redacted peer_sync & offline_eval_sync metadata,
        # while strictly containing ZERO raw cards or secrets.
        import json

        diag_zip = tmp_path / "diag_with_sync.zip"
        ctrl_b.log.export(diag_zip, status=ctrl_b._diagnostic_snapshot())
        with zipfile.ZipFile(diag_zip, "r") as zf:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            raw_text = zf.read("manifest.json").decode("utf-8") + zf.read("recent.jsonl").decode("utf-8")
        assert manifest["status"]["peer_sync"]["configured"] is True
        assert manifest["status"]["peer_sync"]["state"] == "connected"
        assert manifest["status"]["peer_sync"]["peer_short_id"] == _DEV_A[:8]
        assert manifest["status"]["offline_eval_sync"]["enabled"] is True
        assert manifest["status"]["offline_eval_sync"]["rx_accepted_count"] >= 1
        assert '"cards"' not in raw_text
        assert _SECRET not in raw_text

        # Settlement clears partner hand in ViewModel cleanly.
        st_b = ctrl_b.session.state
        assert st_b is not None
        st_b.phase = "ended"
        st_b.current_seat = None
        st_b.remaining = [0, 0, 0, 0]
        st_b.hand = set()
        st_b._played_by_seat = [list(deck[0:27]), list(deck[27:54]), list(deck[54:81]), list(deck[81:108])]
        st_b._played_public = set(deck)
        st_b._finished = [0, 2, 1, 3]
        _feed_local(
            ctrl_b,
            events_b,
            b"settle-b",
            (SettlementEvent(ranks_by_seat=(1, 3, 2, 4), remaining_hands=((), (), (), ())),),
        )
        assert vm_b.partner_hand_updates[-1]["visible"] is False
        assert vm_b.partner_hand_updates[-1]["cards"] == []
    finally:
        coord_a.close()
        coord_b.close()
        svc_a.stop()
        svc_b.stop()
        ctrl_a.close()
        ctrl_b.close()


def test_bootstrap_peer_sync_room_hot_switch_persists_clears_stale_partner_and_diagnostic_log_survives_restart(
    tmp_path: Path,
) -> None:
    import json
    import zipfile
    from guance.bootstrap import _install_peer_sync
    from guance.config import load_preferences
    from guance.diagnostics import DiagnosticLog
    from guance.infrastructure.sync.e2ee import derive_room_id
    from guance.infrastructure.sync.preset_store import save_peer_sync_preset

    broker = FakeMqttBroker()

    def _client_factory(cid: str, _cfg: PeerSyncConfig, lwt_t: str, lwt_p: bytes) -> FakeMqttClient:
        return FakeMqttClient(broker, cid, lwt_t, lwt_p)

    # 1. DiagnosticLog preloads prior run's tail across restart so post-restart export keeps history.
    restart_logs = tmp_path / "restart_logs"
    log1 = DiagnosticLog(restart_logs)
    log1.write("autoplay_paused", level="WARNING", reason="ack_timeout", authorization="Bearer secret-token")
    log1.write("peer_sync_started", message="room=abc123")
    log1.close()

    log2 = DiagnosticLog(restart_logs)
    export_zip = tmp_path / "post_restart_diag.zip"
    log2.export(export_zip, status={"phase": "idle"})
    log2.close()
    with zipfile.ZipFile(export_zip) as zf:
        recent_lines = [
            json.loads(line)
            for line in zf.read("recent.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]
    assert any(item.get("event") == "autoplay_paused" and item.get("reason") == "ack_timeout" for item in recent_lines)
    assert all("secret-token" not in json.dumps(item, ensure_ascii=False) for item in recent_lines)

    # 2. Bootstrap room hot-switch persists preference, preserves Room 1 backward compatibility,
    #    supports Room 2 pairing & solo 'off', and rejects invalid room names cleanly.
    class _RoomTrackingViewModel(_HeadlessViewModel):
        def __init__(self) -> None:
            super().__init__()
            self.peer_sync_updates: list[dict[str, Any]] = []
            self.partner_hand_updates: list[dict[str, Any]] = []

        def apply_peer_sync(self, data: dict[str, Any]) -> None:
            self.peer_sync_updates.append(dict(data))

        def apply_partner_hand(self, data: dict[str, Any]) -> None:
            self.partner_hand_updates.append(dict(data))

    vm_a = _RoomTrackingViewModel()
    vm_b = _RoomTrackingViewModel()
    paths_a = _make_paths(tmp_path / "pc_a")
    paths_b = _make_paths(tmp_path / "pc_b")
    ctrl_a = GuanceController(vm_a, paths=paths_a, accepted_host="127.0.0.1")
    ctrl_b = GuanceController(vm_b, paths=paths_b, accepted_host="127.0.0.1")
    preset_cfg = _make_config()
    save_peer_sync_preset(ctrl_a.paths["config_dir"] / "emqx_preset.json", preset_cfg, protection="plain")
    save_peer_sync_preset(ctrl_b.paths["config_dir"] / "emqx_preset.json", preset_cfg, protection="plain")

    env = {"GUANCE_OFFLINE_EVAL_SYNC": "1"}
    svc_a = _install_peer_sync(vm_a, ctrl_a.paths, ctrl_a, env=env, mqtt_client_factory=_client_factory)
    svc_b = _install_peer_sync(vm_b, ctrl_b.paths, ctrl_b, env=env, mqtt_client_factory=_client_factory)
    assert svc_a is not None and svc_b is not None
    try:
        # Default Room 1 keeps original preset room_tag (backward compatible).
        expected_room1 = derive_room_id(preset_cfg.e2ee_secret, preset_cfg.room_tag)
        assert svc_a.snapshot().room_id == expected_room1
        assert svc_a.snapshot().state == "connected"
        assert vm_a.peer_sync_updates[-1]["room_choice"] == "1"
        assert vm_a.peer_sync_updates[-1]["room_label"] == "1房"

        # Invalid room tag rejected without dropping current connection.
        assert svc_a.switch_room("bad room!") is False
        assert vm_a.peer_sync_updates[-1].get("room_error")
        assert svc_a.snapshot().state == "connected"

        # Switch both A and B to Room 2 -> persists preference & reconnects in Room 2.
        assert svc_a.switch_room("2") is True
        assert load_preferences(ctrl_a.paths)["peer_sync_room"] == "2"
        assert svc_a.snapshot().room_id == derive_room_id(preset_cfg.e2ee_secret, "2")
        assert svc_a.snapshot().state == "waiting_peer"

        assert svc_b.switch_room("2") is True
        assert svc_a.snapshot().state == "connected"
        assert svc_b.snapshot().state == "connected"
        assert vm_a.peer_sync_updates[-1]["room_choice"] == "2"
        assert vm_a.peer_sync_updates[-1]["room_label"] == "2房"

        # Switch A to 'off' -> enters solo mode, disconnects cleanly, hides partner hand.
        assert svc_a.switch_room("off") is True
        assert load_preferences(ctrl_a.paths)["peer_sync_room"] == "off"
        assert svc_a.configured is False
        assert vm_a.peer_sync_updates[-1]["room_choice"] == "off"
        assert vm_a.peer_sync_updates[-1]["room_label"] == "单机"
        assert vm_a.peer_sync_updates[-1]["configured"] is True
        assert svc_b.snapshot().state == "waiting_peer"
    finally:
        svc_a.stop()
        svc_b.stop()
        ctrl_a.close()
        ctrl_b.close()
