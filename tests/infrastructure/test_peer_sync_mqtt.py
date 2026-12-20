"""End-to-end tests for EMQX MQTT 5.0 TLS transport, dynamic A/B->C/D swap, LWT, and 48 KiB chunking."""
from __future__ import annotations

from dataclasses import dataclass
import ssl
import threading
import time
from typing import Any

import paho.mqtt.client as paho_mqtt
import pytest

from guance.application.peer_sync_service import PeerSyncService
from guance.infrastructure.sync.emqx_mqtt import (
    EmqxMqttTransport,
    _create_default_paho_client,
)
from guance.ports.peer_sync import (
    MAX_CHUNK_RAW_BYTES,
    PeerBlob,
    PeerSyncConfig,
    PeerSyncError,
    PeerSyncSnapshot,
)

_SECRET = "EMQX-Serverless-Duo-Shared-Secret-2026!!"
_DEV_A = "aaaa1111aaaa1111aaaa1111aaaa1111"
_DEV_B = "bbbb2222bbbb2222bbbb2222bbbb2222"
_DEV_C = "cccc3333cccc3333cccc3333cccc3333"
_DEV_D = "dddd4444dddd4444dddd4444dddd4444"


def _topic_matches(pattern: str, topic: str) -> bool:
    p_parts = pattern.split("/")
    t_parts = topic.split("/")
    for idx, part in enumerate(p_parts):
        if part == "#":
            return True
        if idx >= len(t_parts):
            return False
        if part != "+" and part != t_parts[idx]:
            return False
    return len(p_parts) == len(t_parts)


@dataclass
class _FakeMessage:
    topic: str
    payload: bytes
    qos: int = 1
    retain: bool = False


class _FakePublishInfo:
    def wait_for_publish(self, timeout: float | None = None) -> None:
        _ = timeout


class FakeMqttBroker:
    """In-process MQTT broker supporting subscriptions, retained messages, and LWT."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: dict[str, FakeMqttClient] = {}
        self._retained: dict[str, bytes] = {}
        self.published_log: list[tuple[str, bytes, bool]] = []
        self.connected_client_ids: list[str] = []

    def register(self, client: FakeMqttClient) -> None:
        with self._lock:
            existing = self._clients.get(client.client_id)
            if existing is not None and existing is not client:
                existing._force_kick()
            self._clients[client.client_id] = client
            self.connected_client_ids.append(client.client_id)

    def unregister(self, client: FakeMqttClient, *, fire_lwt: bool) -> None:
        lwt_topic = ""
        lwt_payload = b""
        with self._lock:
            if self._clients.get(client.client_id) is client:
                self._clients.pop(client.client_id, None)
            if fire_lwt and client._lwt_topic:
                lwt_topic = client._lwt_topic
                lwt_payload = client._lwt_payload
        if fire_lwt and lwt_topic:
            self.publish(lwt_topic, lwt_payload, qos=1, retain=True)

    def subscribe(self, client: FakeMqttClient, topics: list[tuple[str, int]]) -> None:
        retained_to_deliver: list[tuple[str, bytes]] = []
        with self._lock:
            for pattern, _qos in topics:
                client.subscriptions.add(pattern)
            for topic, payload in list(self._retained.items()):
                if any(_topic_matches(pat, topic) for pat, _ in topics):
                    retained_to_deliver.append((topic, payload))
        for topic, payload in retained_to_deliver:
            client._deliver(_FakeMessage(topic=topic, payload=payload, retain=True))

    def publish(self, topic: str, payload: bytes, *, qos: int = 1, retain: bool = False) -> None:
        targets: list[FakeMqttClient] = []
        with self._lock:
            self.published_log.append((topic, bytes(payload), bool(retain)))
            if retain:
                self._retained[topic] = bytes(payload)
            for cli in list(self._clients.values()):
                if any(_topic_matches(pat, topic) for pat in cli.subscriptions):
                    targets.append(cli)
        for cli in targets:
            cli._deliver(_FakeMessage(topic=topic, payload=bytes(payload), qos=qos, retain=retain))


class FakeMqttClient:
    """In-process paho-mqtt v2 double connected to ``FakeMqttBroker``."""

    def __init__(
        self,
        broker: FakeMqttBroker,
        client_id: str,
        lwt_topic: str,
        lwt_payload: bytes,
    ) -> None:
        self._broker = broker
        self.client_id = client_id
        self._lwt_topic = lwt_topic
        self._lwt_payload = bytes(lwt_payload)
        self.subscriptions: set[str] = set()
        self.on_connect: Any = None
        self.on_disconnect: Any = None
        self.on_message: Any = None
        self._connected = False

    def connect_async(self, host: str, port: int, keepalive: int = 30) -> None:
        _ = (host, port, keepalive)

    def loop_start(self) -> None:
        self._connected = True
        self._broker.register(self)
        if callable(self.on_connect):
            self.on_connect(self, None, None, 0, None)

    def subscribe(self, topics: list[tuple[str, int]]) -> None:
        self._broker.subscribe(self, topics)

    def publish(self, topic: str, payload: bytes, qos: int = 1, retain: bool = False) -> _FakePublishInfo:
        self._broker.publish(topic, bytes(payload), qos=qos, retain=retain)
        return _FakePublishInfo()

    def disconnect(self) -> None:
        was = self._connected
        self._connected = False
        self._broker.unregister(self, fire_lwt=False)
        if was and callable(self.on_disconnect):
            self.on_disconnect(self, None, None, 0, None)

    def loop_stop(self) -> None:
        pass

    def crash_disconnect(self) -> None:
        """Simulate power loss / network drop -> Broker publishes LWT offline."""
        was = self._connected
        self._connected = False
        self._broker.unregister(self, fire_lwt=True)
        if was and callable(self.on_disconnect):
            self.on_disconnect(self, None, None, 1, None)

    def _force_kick(self) -> None:
        self._connected = False
        if callable(self.on_disconnect):
            self.on_disconnect(self, None, None, 142, None)

    def _deliver(self, msg: _FakeMessage) -> None:
        if self._connected and callable(self.on_message):
            self.on_message(self, None, msg)


def _make_config() -> PeerSyncConfig:
    return PeerSyncConfig(
        broker_host="demo1234.ala.cn-hangzhou.emqxsl.cn",
        broker_port=8883,
        username="guance_pair",
        password="SharedLowPrivilegePassword!123",
        e2ee_secret=_SECRET,
        room_tag="duo-default",
        enabled=True,
    )


def _make_peer(
    broker: FakeMqttBroker,
    device_id: str,
    device_name: str,
    *,
    clients_out: dict[str, FakeMqttClient] | None = None,
) -> PeerSyncService:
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
        mqtt_client_factory=_factory,
    )
    return PeerSyncService(transport)


def test_ab_discovery_bidirectional_ping_and_zero_broker_plaintext() -> None:
    broker = FakeMqttBroker()
    svc_a = _make_peer(broker, _DEV_A, "PC-Alpha")
    svc_b = _make_peer(broker, _DEV_B, "PC-Beta")

    try:
        assert svc_a.start() is True
        assert svc_a.snapshot().state == "waiting_peer"

        assert svc_b.start() is True
        snap_a = svc_a.snapshot()
        snap_b = svc_b.snapshot()
        assert snap_a.state == "connected" and snap_a.peer_device_id == _DEV_B
        assert snap_a.peer_device_name == "PC-Beta"
        assert snap_b.state == "connected" and snap_b.peer_device_id == _DEV_A
        assert snap_b.peer_device_name == "PC-Alpha"

        # Bidirectional E2EE ping/pong works anytime in both directions!
        ack_ab = svc_a.ping_peer(timeout_s=2.0)
        assert ack_ab.ok is True and ack_ab.reason == "pong" and ack_ab.rtt_ms is not None
        ack_ba = svc_b.ping_peer(timeout_s=2.0)
        assert ack_ba.ok is True and ack_ba.reason == "pong" and ack_ba.rtt_ms is not None

        # Broker NEVER sees plaintext device names, secrets, or ping/pong payload body.
        all_wire = b"\n".join(raw for _t, raw, _r in broker.published_log)
        assert b"PC-Alpha" not in all_wire
        assert b"PC-Beta" not in all_wire
        assert b"pong" not in all_wire
        assert _SECRET.encode() not in all_wire
        # Distinct ClientIDs prevented kick-outs despite sharing one EMQX username.
        assert len(set(broker.connected_client_ids)) == 2
    finally:
        svc_b.stop()
        svc_a.stop()


def test_dynamic_swap_b_to_c_and_a_to_d_including_lwt_crash_zero_config_change() -> None:
    broker = FakeMqttBroker()
    clients: dict[str, FakeMqttClient] = {}
    svc_a = _make_peer(broker, _DEV_A, "PC-A", clients_out=clients)
    svc_b = _make_peer(broker, _DEV_B, "PC-B", clients_out=clients)
    svc_c = _make_peer(broker, _DEV_C, "PC-C", clients_out=clients)
    svc_d = _make_peer(broker, _DEV_D, "PC-D", clients_out=clients)

    try:
        # Phase 1: A + B online
        svc_a.start()
        svc_b.start()
        assert svc_a.snapshot().peer_device_id == _DEV_B
        assert svc_a.ping_peer(timeout_s=2.0).ok is True

        # Phase 2: Replace B -> C (zero config/code change)
        svc_b.stop()
        assert svc_a.snapshot().state == "waiting_peer"
        svc_c.start()
        assert svc_a.snapshot().state == "connected"
        assert svc_a.snapshot().peer_device_id == _DEV_C
        assert svc_c.snapshot().peer_device_id == _DEV_A
        assert svc_a.ping_peer(timeout_s=2.0).ok is True
        assert svc_c.ping_peer(timeout_s=2.0).ok is True

        # Phase 3: A crashes unexpectedly -> Broker publishes LWT -> C detects offline immediately!
        clients[_DEV_A].crash_disconnect()
        assert svc_c.snapshot().state == "waiting_peer"

        # Phase 4: Replace A -> D -> C + D auto-pair and communicate seamlessly!
        svc_d.start()
        assert svc_c.snapshot().state == "connected"
        assert svc_c.snapshot().peer_device_id == _DEV_D
        assert svc_d.snapshot().peer_device_id == _DEV_C
        assert svc_c.ping_peer(timeout_s=2.0).ok is True
        assert svc_d.ping_peer(timeout_s=2.0).ok is True
    finally:
        svc_d.stop()
        svc_c.stop()
        svc_b.stop()
        svc_a.stop()


def test_three_machines_online_triggers_conflict_and_recovers() -> None:
    broker = FakeMqttBroker()
    svc_a = _make_peer(broker, _DEV_A, "PC-A")
    svc_b = _make_peer(broker, _DEV_B, "PC-B")
    svc_c = _make_peer(broker, _DEV_C, "PC-C")

    try:
        svc_a.start()
        svc_b.start()
        assert svc_a.snapshot().state == "connected"

        # 3rd machine joins -> all machines enter conflict protection!
        svc_c.start()
        assert svc_a.snapshot().state == "conflict"
        assert svc_b.snapshot().state == "conflict"
        assert svc_c.snapshot().state == "conflict"
        assert "3 台" in svc_a.snapshot().status_text

        ping_blocked = svc_a.ping_peer(timeout_s=1.0)
        assert ping_blocked.ok is False and "conflict" in ping_blocked.reason
        with pytest.raises(PeerSyncError, match="conflict"):
            svc_a.send_blob("test", b"hello")

        # Shutting down B automatically restores A <-> C!
        svc_b.stop()
        assert svc_a.snapshot().state == "connected" and svc_a.snapshot().peer_device_id == _DEV_C
        assert svc_c.snapshot().state == "connected" and svc_c.snapshot().peer_device_id == _DEV_A
        assert svc_a.ping_peer(timeout_s=2.0).ok is True
    finally:
        svc_c.stop()
        svc_b.stop()
        svc_a.stop()


def test_e2ee_48kb_chunked_blob_transfer_and_sha256_verification() -> None:
    broker = FakeMqttBroker()
    svc_a = _make_peer(broker, _DEV_A, "PC-A")
    svc_b = _make_peer(broker, _DEV_B, "PC-B")
    received: list[PeerBlob] = []
    svc_b.register_blob_handler("sync_test", received.append)

    try:
        svc_a.start()
        svc_b.start()

        # 160 KiB payload -> 4 chunks (3 x 48 KiB + 16 KiB)
        payload = bytes((i * 37) % 256 for i in range(3 * MAX_CHUNK_RAW_BYTES + 16_384))
        ack = svc_a.send_blob("sync_test", payload, wait_ack=True, timeout_s=5.0)
        assert ack is not None and ack.ok is True and ack.reason == "blob_ok"
        assert len(received) == 1
        assert received[0].data == payload
        assert received[0].sender_id == _DEV_A
        assert received[0].kind == "sync_test"

        # 0-byte blob also works cleanly.
        ack_empty = svc_a.send_blob("sync_test", b"", wait_ack=True, timeout_s=2.0)
        assert ack_empty is not None and ack_empty.ok is True
        assert len(received) == 2 and received[1].data == b""

        # Confirm every single chunk wire packet stayed well under 256 KiB.
        assert max(len(raw) for _t, raw, _r in broker.published_log) < 96 * 1024
    finally:
        svc_b.stop()
        svc_a.stop()


def test_unconfigured_peer_sync_service_is_inert_and_sends_nothing() -> None:
    snapshots: list[PeerSyncSnapshot] = []
    svc = PeerSyncService(None, on_snapshot=snapshots.append)
    assert svc.configured is False
    assert svc.start() is False
    assert svc.snapshot().state == "disabled"
    assert svc.ping_peer().ok is False
    assert svc.ping_peer().reason == "not_configured"
    svc.stop()


def test_default_paho_client_uses_direct_tcp_tls_no_proxy_and_lwt() -> None:
    cfg = _make_config()
    lwt_topic = "guance/v1/0123456789abcdef/presence/aaaa1111aaaa1111"
    cli = _create_default_paho_client("guance-aaaa1111", cfg, lwt_topic, b'{"v":1}')
    assert cli._transport == "tcp"
    assert cli._protocol == paho_mqtt.MQTTv5
    assert not getattr(cli, "_proxy", None)
    assert cli._ssl_context is not None
    assert cli._ssl_context.verify_mode == ssl.CERT_REQUIRED
    assert cli._ssl_context.check_hostname is True
    assert cli._will is True
    assert cli._will_topic == lwt_topic.encode("utf-8")
    assert cli._will_retain is True


def test_same_process_lwt_reconnect_twice_recovers_bidirectional_and_blocks_stale_presence() -> None:
    broker = FakeMqttBroker()
    clients: dict[str, FakeMqttClient] = {}
    svc_a = _make_peer(broker, _DEV_A, "PC-A", clients_out=clients)
    svc_b = _make_peer(broker, _DEV_B, "PC-B", clients_out=clients)

    try:
        svc_a.start()
        svc_b.start()
        assert svc_a.snapshot().state == "connected"
        assert svc_b.snapshot().state == "connected"

        # Capture A's initial online presence (seq=1) to replay out-of-order after LWT.
        tr_a = svc_a._transport
        pres_topic_a = f"guance/v1/{tr_a.room_id}/presence/{_DEV_A}"
        seq1_wire = [raw for topic, raw, _ret in broker.published_log if topic == pres_topic_a][-1]

        # 1st transient disconnect -> broker fires LWT -> B observes waiting_peer.
        clients[_DEV_A].crash_disconnect()
        assert svc_a.snapshot().state == "offline"
        assert svc_b.snapshot().state == "waiting_peer"

        # Out-of-order stale online packet (seq=1 <= last_online_seq=1) must stay blocked.
        broker.publish(pres_topic_a, seq1_wire, qos=1, retain=False)
        assert svc_b.snapshot().state == "waiting_peer"

        # Anomalous future-seq online packet with ts < LWT prev_ts must also stay blocked.
        prev_lwt_ts = svc_b._transport._peer_versions[_DEV_A][2]
        stale_ts_wire, _ = tr_a._codec.encrypt(
            pres_topic_a,
            _DEV_A,
            "presence",
            {"online": True, "device_name": "PC-A", "app_version": "0.1.0"},
            seq=2,
            timestamp=prev_lwt_ts - 1.0,
        )
        broker.publish(pres_topic_a, stale_ts_wire, qos=1, retain=False)
        assert svc_b.snapshot().state == "waiting_peer"

        # Same-process reconnect #1 (same boot_id, seq=2) restores bidirectional connected.
        clients[_DEV_A].loop_start()
        assert svc_a.snapshot().state == "connected"
        assert svc_b.snapshot().state == "connected"
        assert svc_b.snapshot().peer_device_id == _DEV_A
        ack_ba_1 = svc_b.ping_peer(timeout_s=2.0)
        ack_ab_1 = svc_a.ping_peer(timeout_s=2.0)
        assert ack_ba_1.ok is True and ack_ba_1.reason == "pong"
        assert ack_ab_1.ok is True and ack_ab_1.reason == "pong"

        seq2_wire = [raw for topic, raw, _ret in broker.published_log if topic == pres_topic_a][-1]

        # 2nd transient disconnect in the same process -> LWT still marks B waiting_peer.
        clients[_DEV_A].crash_disconnect()
        assert svc_a.snapshot().state == "offline"
        assert svc_b.snapshot().state == "waiting_peer"

        # Both stale seq=1 and stale seq=2 (<= last_online_seq=2) must stay blocked.
        broker.publish(pres_topic_a, seq1_wire, qos=1, retain=False)
        broker.publish(pres_topic_a, seq2_wire, qos=1, retain=False)
        assert svc_b.snapshot().state == "waiting_peer"

        # Same-process reconnect #2 (same boot_id, seq=3) recovers bidirectional again.
        clients[_DEV_A].loop_start()
        assert svc_a.snapshot().state == "connected"
        assert svc_b.snapshot().state == "connected"
        assert svc_b.snapshot().peer_device_id == _DEV_A
        ack_ba_2 = svc_b.ping_peer(timeout_s=2.0)
        ack_ab_2 = svc_a.ping_peer(timeout_s=2.0)
        assert ack_ba_2.ok is True and ack_ba_2.reason == "pong"
        assert ack_ab_2.ok is True and ack_ab_2.reason == "pong"

        # Clean shutdown (_CLEAN_OFFLINE_SEQ) must NOT be overridden by same boot_id packets.
        svc_a.stop()
        assert svc_b.snapshot().state == "waiting_peer"
        post_stop_wire, _ = tr_a._codec.encrypt(
            pres_topic_a,
            _DEV_A,
            "presence",
            {"online": True, "device_name": "PC-A", "app_version": "0.1.0"},
            seq=4,
            timestamp=time.time() + 1.0,
        )
        broker.publish(pres_topic_a, post_stop_wire, qos=1, retain=False)
        assert svc_b.snapshot().state == "waiting_peer"
    finally:
        svc_b.stop()
        svc_a.stop()


def test_concurrent_send_command_threads_preserve_monotonic_seq_without_deadlock() -> None:
    """Interleaved multi-thread cmd sends in both directions must never reorder seq or deadlock."""
    broker = FakeMqttBroker()
    svc_a = _make_peer(broker, _DEV_A, "PC-A")
    svc_b = _make_peer(broker, _DEV_B, "PC-B")

    try:
        svc_a.start()
        svc_b.start()
        assert svc_a.snapshot().state == "connected"
        assert svc_b.snapshot().state == "connected"

        errors: list[str] = []
        err_lock = threading.Lock()
        barrier = threading.Barrier(6)

        def _worker(idx: int) -> None:
            barrier.wait()
            for step in range(15):
                svc = svc_a if idx % 2 == 0 else svc_b
                ack = svc.ping_peer(timeout_s=2.0)
                if not ack.ok or ack.reason != "pong":
                    with err_lock:
                        errors.append(f"w{idx}-s{step}:{ack.reason}")

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "concurrent send_command thread deadlocked"

        assert errors == []
    finally:
        svc_b.stop()
        svc_a.stop()


def test_clock_skew_exceeding_replay_window_surfaces_warning_and_recovers_when_synced(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Clocks skewed >60s stay fail-closed, surface warning snapshot/log, and auto-clear once synced."""
    import logging

    caplog.set_level(logging.WARNING, logger="guance.peer_sync")
    broker = FakeMqttBroker()
    clock_a = [1_700_000_000.0]
    clock_b = [1_700_000_180.0]  # +180s skew

    def _make_clocked(dev_id: str, name: str, clk: list[float]) -> PeerSyncService:
        tr = EmqxMqttTransport(
            _make_config(),
            device_id=dev_id,
            device_name=name,
            app_version="0.1.0",
            mqtt_client_factory=lambda cid, _c, lt, lp: FakeMqttClient(broker, cid, lt, lp),
            clock=lambda: clk[0],
        )
        return PeerSyncService(tr)

    svc_a = _make_clocked(_DEV_A, "PC-A", clock_a)
    svc_b = _make_clocked(_DEV_B, "PC-B", clock_b)
    try:
        svc_a.start()
        svc_b.start()
        assert svc_a.snapshot().state == "connected"
        assert svc_b.snapshot().state == "connected"

        # Ping fails closed (timeout because B drops out-of-window cmd) and B surfaces clock_skew warning.
        ack_skewed = svc_a.ping_peer(timeout_s=0.25)
        assert ack_skewed.ok is False and ack_skewed.reason == "timeout"

        snap_b = svc_b.snapshot()
        assert snap_b.last_error == "clock_skew:180s"
        assert snap_b.tone == "warning"
        assert "时钟偏差" in snap_b.status_text
        assert any("clock_skew_suspected" in rec.getMessage() for rec in caplog.records)

        # Synchronize clocks -> next ping succeeds and clears the warning automatically.
        clock_b[0] = clock_a[0] + 0.5
        ack_ok = svc_a.ping_peer(timeout_s=2.0)
        assert ack_ok.ok is True and ack_ok.reason == "pong"
        snap_b_after = svc_b.snapshot()
        assert snap_b_after.last_error == ""
        assert snap_b_after.tone == "success"
    finally:
        svc_b.stop()
        svc_a.stop()


def test_duplicate_client_id_session_taken_over_142_surfaces_actionable_hint_and_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """MQTT v5 rc=142 / Session taken over must surface duplicate device.json hint in snapshot and log."""
    import logging

    caplog.set_level(logging.WARNING, logger="guance.peer_sync")
    broker = FakeMqttBroker()
    clients: dict[str, FakeMqttClient] = {}
    svc_a = _make_peer(broker, _DEV_A, "PC-A", clients_out=clients)
    svc_dup = _make_peer(broker, _DEV_A, "PC-A-Copied", clients_out=clients)

    expected_hint = (
        "检测到同 ClientID 互踢（可能两台电脑复制了同一份 "
        "local_data/config/device.json，请删除其中一台的 device.json 后重启）"
    )

    class _PahoReason142:
        value = 142
        is_failure = True

        def __str__(self) -> str:
            return "Session taken over"

    try:
        svc_a.start()
        assert svc_a.snapshot().state == "waiting_peer"

        # 1. Second client with identical device_id -> broker kicks svc_a with rc=142.
        svc_dup.start()
        snap_a = svc_a.snapshot()
        assert snap_a.state == "offline"
        assert snap_a.tone == "warning"
        assert expected_hint in snap_a.status_text
        assert expected_hint in snap_a.last_error
        assert "142" in snap_a.last_error
        assert any(
            "session_taken_over" in rec.getMessage() and expected_hint in rec.getMessage()
            for rec in caplog.records
        )
        # Redacted log must never contain password or E2EE secret.
        full_log = "\n".join(rec.getMessage() for rec in caplog.records)
        assert _SECRET not in full_log
        assert "SharedLowPrivilegePassword!123" not in full_log

        # 2. Also verify paho-mqtt v2 ReasonCode("Session taken over") object handling directly.
        svc_dup._transport._on_disconnect(None, None, None, _PahoReason142(), None)
        snap_dup = svc_dup.snapshot()
        assert snap_dup.state == "offline"
        assert snap_dup.tone == "warning"
        assert expected_hint in snap_dup.status_text
        assert expected_hint in snap_dup.last_error
    finally:
        svc_dup.stop()
        svc_a.stop()


def test_four_pcs_room_conflict_resolves_via_hot_switch_replace_transport_and_solo_off() -> None:
    from dataclasses import replace as dc_replace
    from guance.ports.peer_sync import (
        PEER_SYNC_ROOM_DEFAULT,
        PEER_SYNC_ROOM_OFF,
        format_peer_sync_room_label,
        normalize_peer_sync_room,
        resolve_effective_room_tag,
    )

    assert normalize_peer_sync_room("") == PEER_SYNC_ROOM_DEFAULT
    assert normalize_peer_sync_room("default") == PEER_SYNC_ROOM_DEFAULT
    assert normalize_peer_sync_room("2") == "2"
    assert normalize_peer_sync_room("teamA") == "teamA"
    assert normalize_peer_sync_room("solo") == PEER_SYNC_ROOM_OFF
    with pytest.raises(PeerSyncError):
        normalize_peer_sync_room("bad room!")

    assert resolve_effective_room_tag("default", "1") == "default"
    assert resolve_effective_room_tag("custom_base", "1") == "custom_base"
    assert resolve_effective_room_tag("default", "2") == "2"
    assert format_peer_sync_room_label("1") == "1房"
    assert format_peer_sync_room_label("2") == "2房"
    assert format_peer_sync_room_label("off") == "单机"
    assert format_peer_sync_room_label("teamA") == "teamA"

    broker = FakeMqttBroker()
    base_cfg = _make_config()

    def _make_transport(dev_id: str, name: str, room_choice: str) -> EmqxMqttTransport:
        cfg = dc_replace(base_cfg, room_tag=resolve_effective_room_tag(base_cfg.room_tag, room_choice))

        def _factory(cid: str, _c: PeerSyncConfig, lwt_t: str, lwt_p: bytes) -> FakeMqttClient:
            return FakeMqttClient(broker, cid, lwt_t, lwt_p)

        return EmqxMqttTransport(cfg, device_id=dev_id, device_name=name, mqtt_client_factory=_factory)

    svc_a = PeerSyncService(_make_transport("aaaa1111aaaa1111", "PC-A", "1"))
    svc_b = PeerSyncService(_make_transport("bbbb2222bbbb2222", "PC-B", "1"))
    svc_c = PeerSyncService(_make_transport("cccc3333cccc3333", "PC-C", "1"))
    svc_d = PeerSyncService(_make_transport("dddd4444dddd4444", "PC-D", "1"))
    svc_e = PeerSyncService(_make_transport("eeee5555eeee5555", "PC-E", "1"))
    try:
        for svc in (svc_a, svc_b, svc_c, svc_d):
            assert svc.start() is True
        # All 4 PCs in Room 1 collide -> fail-closed conflict on every peer.
        for svc in (svc_a, svc_b, svc_c, svc_d):
            snap = svc.snapshot()
            assert snap.state == "conflict"
            assert snap.online_peer_count == 3
            with pytest.raises(PeerSyncError, match="conflict"):
                svc.send_command("ping", {"probe": "blocked"})

        # Hot-switch C and D to Room 2: both rooms recover independently with distinct room_ids.
        assert svc_c.replace_transport(_make_transport("cccc3333cccc3333", "PC-C", "2")) is True
        assert svc_d.replace_transport(_make_transport("dddd4444dddd4444", "PC-D", "2")) is True

        snap_a, snap_b = svc_a.snapshot(), svc_b.snapshot()
        snap_c, snap_d = svc_c.snapshot(), svc_d.snapshot()
        assert snap_a.state == "connected" and snap_a.peer_device_id == "bbbb2222bbbb2222"
        assert snap_b.state == "connected" and snap_b.peer_device_id == "aaaa1111aaaa1111"
        assert snap_c.state == "connected" and snap_c.peer_device_id == "dddd4444dddd4444"
        assert snap_d.state == "connected" and snap_d.peer_device_id == "cccc3333cccc3333"
        assert snap_a.room_id != snap_c.room_id

        assert svc_a.ping_peer(timeout_s=2.0).ok is True
        assert svc_c.ping_peer(timeout_s=2.0).ok is True

        # 5th PC E enters Room 1 -> triggers conflict -> switches to solo ('off') -> Room 1 recovers.
        assert svc_e.start() is True
        assert svc_a.snapshot().state == "conflict"
        assert svc_e.replace_transport(None) is False
        assert svc_e.configured is False
        assert svc_a.snapshot().state == "connected"
        assert svc_b.snapshot().state == "connected"
    finally:
        for svc in (svc_a, svc_b, svc_c, svc_d, svc_e):
            svc.stop()


def test_emqx_transport_stop_is_bounded_when_loop_stop_blocks() -> None:
    from dataclasses import replace as dc_replace
    import socket
    import threading
    import time

    sock_closed = threading.Event()
    unblock_loop = threading.Event()

    class _FakeSocket:
        def close(self) -> None:
            sock_closed.set()
            unblock_loop.set()

    class _HangingMqttClient:
        def __init__(self) -> None:
            self.on_connect = None
            self.on_disconnect = None
            self.on_message = None
            self._sock = _FakeSocket()

        def connect_async(self, host: str, port: int, keepalive: int = 30) -> None:
            _ = (host, port, keepalive)

        def loop_start(self) -> None:
            pass

        def disconnect(self) -> None:
            pass

        def socket(self) -> _FakeSocket:
            return self._sock

        def loop_stop(self) -> None:
            unblock_loop.wait(timeout=10.0)

    cfg = _make_config()
    transport = EmqxMqttTransport(
        cfg,
        device_id="aaaa1111aaaa1111",
        device_name="PC-Hang",
        mqtt_client_factory=lambda *_args: _HangingMqttClient(),
    )
    assert transport.start() is True
    t0 = time.monotonic()
    transport.stop()
    elapsed = time.monotonic() - t0
    assert elapsed < 2.5
    assert sock_closed.is_set()

    # Also verify real paho-mqtt against a local TCP listener that accepts and stalls TLS handshake.
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    port = srv.getsockname()[1]
    accepted: list[socket.socket] = []

    def _stall_accept() -> None:
        try:
            conn, _ = srv.accept()
            accepted.append(conn)
        except OSError:
            pass

    threading.Thread(target=_stall_accept, daemon=True).start()
    try:
        real_cfg = dc_replace(cfg, broker_host="127.0.0.1", broker_port=port)
        real_transport = EmqxMqttTransport(
            real_cfg,
            device_id="bbbb2222bbbb2222",
            device_name="PC-RealHang",
        )
        assert real_transport.start() is True
        time.sleep(0.25)
        t1 = time.monotonic()
        real_transport.stop()
        assert time.monotonic() - t1 < 2.8
    finally:
        for conn in accepted:
            try:
                conn.close()
            except OSError:
                pass
        srv.close()
