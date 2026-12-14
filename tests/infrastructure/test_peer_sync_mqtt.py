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
