"""End-to-end E2EE loopback tests for dual-machine settled win-stats auto-sync (Module 3)."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pytest

from guance.application.peer_sync_service import PeerSyncService
from guance.application.peer_win_stats_sync import (
    MAX_WIN_STATS_SYNC_BLOB_BYTES,
    PeerWinStatsSyncCoordinator,
    WIN_STATS_SYNC_BLOB_KIND,
    WIN_STATS_SYNC_SCHEMA,
)
from guance.application.stats_telemetry_coordinator import StatsTelemetryCoordinator
from guance.infrastructure.storage.win_stats_repository import SqliteWinStatsStore
from guance.infrastructure.sync.emqx_mqtt import EmqxMqttTransport
from guance.ports.peer_sync import (
    FORBIDDEN_PAYLOAD_KEYS,
    PeerBlob,
    PeerPayloadRejectedError,
    PeerSyncConfig,
    SECRET_FORBIDDEN_PAYLOAD_KEYS,
    TRANSPORT_MESSAGE_TYPES,
)
from tests.infrastructure.test_peer_sync_mqtt import FakeMqttBroker, FakeMqttClient

_SECRET = "WinStats-Realtime-E2EE-Secret-2026!!"
_DEV_A = "aaaa1111aaaa1111aaaa1111aaaa1111"
_DEV_B = "bbbb2222bbbb2222bbbb2222bbbb2222"
_DEV_SPOOF = "cccc3333cccc3333cccc3333cccc3333"
_MODEL_ID = "danks-v5-hq1-b05-s1-20261225"


class _DummyLog:
    def __init__(self) -> None:
        self.records: list[tuple[str, dict[str, Any]]] = []

    def write(self, code: str, **kwargs: Any) -> None:
        self.records.append((code, kwargs))


class _DummyViewModel:
    demoMode = False

    def __init__(self) -> None:
        self.last_win_stats: dict[str, Any] = {}
        self.publish_count = 0

    def apply_win_stats(self, snap: dict[str, Any]) -> None:
        self.last_win_stats = dict(snap)
        self.publish_count += 1


def _make_config() -> PeerSyncConfig:
    return PeerSyncConfig(
        broker_host="winstats-demo.ala.cn-hangzhou.emqxsl.cn",
        broker_port=8883,
        username="guance_stats_pair",
        password="StrongStatsPassword!2026",
        e2ee_secret=_SECRET,
        room_tag="duo-stats-1",
        enabled=True,
    )


def _make_standard_peer(
    broker: FakeMqttBroker,
    device_id: str,
    device_name: str,
    clients_out: dict[str, FakeMqttClient],
) -> PeerSyncService:
    def _factory(cid: str, _cfg: PeerSyncConfig, lwt_t: str, lwt_p: bytes) -> FakeMqttClient:
        cli = FakeMqttClient(broker, cid, lwt_t, lwt_p)
        clients_out[device_id] = cli
        return cli

    transport = EmqxMqttTransport(
        _make_config(),
        device_id=device_id,
        device_name=device_name,
        app_version="0.1.0",
        allowed_types=TRANSPORT_MESSAGE_TYPES,
        forbidden_keys=FORBIDDEN_PAYLOAD_KEYS,
        mqtt_client_factory=_factory,
    )
    return PeerSyncService(transport)


def _settled_table(
    session_id: str,
    game_id: str,
    *,
    phase: str = "settled",
    level: int = 5,
    my_seat: int = 0,
    finish_ranks: tuple[int, int, int, int] = (1, 3, 2, 4),
    bean_deltas: tuple[int, int, int, int] | None = (9600, -4800, 9600, -4800),
    room_ticket: int = 600,
    room_base_score: int = 4000,
) -> dict[str, Any]:
    s_metrics: dict[str, Any] = {
        "seat_double_multipliers": [2, 1, 1, 1],
    }
    if bean_deltas is not None:
        s_metrics["seat_bean_deltas"] = list(bean_deltas)
    tbl: dict[str, Any] = {
        "session_id": session_id,
        "game_id": game_id,
        "phase": phase,
        "level": level,
        "my_seat": my_seat,
        "first_seat": 0,
        "trick": 14,
        "finish_ranks_by_seat": list(finish_ranks),
        "room_ticket": room_ticket,
        "room_base_score": room_base_score,
        "room_cap": 70000,
        "settlement_metrics": s_metrics,
    }
    return tbl


def _wait_until(predicate, *, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.015)
    return bool(predicate())


def test_ports_peer_sync_transport_allowlist_remains_strictly_unmodified() -> None:
    assert TRANSPORT_MESSAGE_TYPES == frozenset({
        "presence",
        "ping",
        "pong",
        "ack",
        "chunk_meta",
        "chunk_data",
        "chunk_ack",
    })
    assert WIN_STATS_SYNC_BLOB_KIND not in TRANSPORT_MESSAGE_TYPES
    assert {"hand", "cards", "candidates", "cookie", "authorization"} <= FORBIDDEN_PAYLOAD_KEYS


def test_realtime_settle_push_idempotency_and_offline_reconnect_catchup(
    tmp_path: Path,
) -> None:
    broker = FakeMqttBroker()
    clients: dict[str, FakeMqttClient] = {}

    store_a = SqliteWinStatsStore(
        tmp_path / "a" / "guance.db", device_id=_DEV_A, device_name="主机A"
    )
    store_b = SqliteWinStatsStore(
        tmp_path / "b" / "guance.db", device_id=_DEV_B, device_name="副机B"
    )
    store_a.register_session("desktop-a-sess", app_version="0.1.0")
    store_b.register_session("desktop-b-sess", app_version="0.1.0")

    vm_a, vm_b = _DummyViewModel(), _DummyViewModel()
    log_a, log_b = _DummyLog(), _DummyLog()
    stats_a = StatsTelemetryCoordinator(
        store=store_a,
        viewmodel=vm_a,
        log=log_a,
        exports_dir=tmp_path / "a" / "exports",
        model_identity_provider=lambda: (_MODEL_ID, "v5-hq1", "abcd1234"),
    )
    stats_b = StatsTelemetryCoordinator(
        store=store_b,
        viewmodel=vm_b,
        log=log_b,
        exports_dir=tmp_path / "b" / "exports",
        model_identity_provider=lambda: (_MODEL_ID, "v5-hq1", "abcd1234"),
    )
    stats_b.set_device_filter("all")

    peer_a = _make_standard_peer(broker, _DEV_A, "主机A", clients)
    peer_b = _make_standard_peer(broker, _DEV_B, "副机B", clients)

    sync_a = PeerWinStatsSyncCoordinator(
        peer_a, store_a, on_remote_merged=lambda _n: stats_a.publish(), log=log_a
    )
    sync_b = PeerWinStatsSyncCoordinator(
        peer_b, store_b, on_remote_merged=lambda _n: stats_b.publish(), log=log_b
    )
    stats_a.attach_peer_win_stats_sync(sync_a)
    stats_b.attach_peer_win_stats_sync(sync_b)

    try:
        assert peer_a.start() is True
        assert peer_b.start() is True
        assert _wait_until(lambda: peer_a.snapshot().state == "connected" and peer_b.snapshot().state == "connected")

        # 1. Machine A finishes game-0001 at 'ended' (no bean delta yet), then enriches at 'settled'.
        rec = stats_a.record_from_table(
            _settled_table("desktop-a-sess", "game-0001", phase="ended", bean_deltas=None),
            started_at="2026-12-26T10:00:00+00:00",
            model_id=_MODEL_ID,
            model_version="v5-hq1",
            model_sha256="abcd1234",
            autoplay_used=True,
            autoplay_plays=18,
            autoplay_passes=7,
            autoplay_no_double=0,
            autoplay_double=1,
            autoplay_pauses=0,
            deferred_turns=0,
            capture_rel_path="debug/captures/local_only_secret_path",
            replay_rel_path="replays/desktop-a-sess/game-0001.json",
        )
        assert rec is not None
        stats_a.record_from_table(
            _settled_table("desktop-a-sess", "game-0001", phase="settled", bean_deltas=(9600, -4800, 9600, -4800)),
            started_at="2026-12-26T10:00:00+00:00",
            model_id=_MODEL_ID,
            model_version="v5-hq1",
            model_sha256="abcd1234",
            autoplay_used=True,
            autoplay_plays=18,
            autoplay_passes=7,
            autoplay_no_double=0,
            autoplay_double=1,
            autoplay_pauses=0,
            deferred_turns=0,
        )
        assert sync_a.wait_idle()

        assert _wait_until(
            lambda: store_b.snapshot(device_filter="all")["beans_summary"]["beans_net"] == 9000
        )
        # Machine B's default 'local' filter stays isolated (0 local games on B yet), while 'all' has A's game!
        assert store_b.snapshot(device_filter="local")["total"]["games"] == 0
        snap_b_all = store_b.snapshot(device_filter="all")
        assert snap_b_all["total"]["games"] == 1
        assert snap_b_all["total"]["wins"] == 1
        assert snap_b_all["beans_summary"]["beans_net"] == 9000
        assert vm_b.last_win_stats["total"]["games"] == 1

        # Local disk paths MUST be stripped from synced remote rows, and imported_from tagged cleanly.
        b_row = store_b.database.conn.execute(
            "SELECT capture_rel_path, replay_rel_path, imported_from, device_id "
            "FROM matches WHERE session_id = 'desktop-a-sess' AND game_id = 'game-0001'"
        ).fetchone()
        assert b_row["capture_rel_path"] == ""
        assert b_row["replay_rel_path"] == ""
        assert b_row["imported_from"] == f"peer_sync:{_DEV_A}"
        assert b_row["device_id"] == _DEV_A

        # 2. Duplicate push must be 100% idempotent (0 extra games, 0 doubled beans).
        exported_once = store_a.export_local_settled_matches(
            session_id="desktop-a-sess", game_id="game-0001"
        )
        assert exported_once is not None
        assert store_b.merge_peer_settled_matches(_DEV_A, exported_once) == 0
        assert store_b.snapshot(device_filter="all")["total"]["games"] == 1
        assert store_b.snapshot(device_filter="all")["beans_summary"]["beans_net"] == 9000

        # 3. Disconnect B, settle 3 games on A while offline, then reconnect B -> automatic catch-up!
        clients[_DEV_B].crash_disconnect()
        assert _wait_until(lambda: peer_a.snapshot().state != "connected")

        for idx in (2, 3, 4):
            stats_a.record_from_table(
                _settled_table(
                    "desktop-a-sess",
                    f"game-000{idx}",
                    phase="settled",
                    finish_ranks=(1, 2, 3, 4) if idx % 2 == 0 else (3, 1, 4, 2),
                    bean_deltas=(6600, 6600, -6600, -6600) if idx % 2 == 0 else (-4400, 4400, -4400, 4400),
                ),
                started_at=f"2026-12-26T10:{10 + idx:02d}:00+00:00",
                model_id=_MODEL_ID,
                model_version="v5-hq1",
                model_sha256="abcd1234",
                autoplay_used=True,
                autoplay_plays=15,
                autoplay_passes=5,
                autoplay_no_double=1,
                autoplay_pauses=0,
                deferred_turns=0,
            )
        assert store_b.snapshot(device_filter="all")["total"]["games"] == 1

        # Reconnect B -> entering 'connected' triggers catch-up push of latest 50 matches
        clients[_DEV_B].loop_start()
        assert _wait_until(lambda: peer_a.snapshot().state == "connected" and peer_b.snapshot().state == "connected")
        assert _wait_until(lambda: store_b.snapshot(device_filter="all")["total"]["games"] == 4)
    finally:
        sync_a.close()
        sync_b.close()
        peer_a.close()
        peer_b.close()
        store_a.close()
        store_b.close()


def test_fail_closed_rejects_spoofed_device_id_forbidden_keys_and_oversized_payloads(
    tmp_path: Path,
) -> None:
    store_a = SqliteWinStatsStore(
        tmp_path / "a" / "guance.db", device_id=_DEV_A, device_name="主机A"
    )
    store_b = SqliteWinStatsStore(
        tmp_path / "b" / "guance.db", device_id=_DEV_B, device_name="副机B"
    )
    store_a.register_session("desktop-a-sec")
    store_a.record_from_table(
        _settled_table("desktop-a-sec", "game-0001"),
        model_id=_MODEL_ID,
        autoplay_used=True,
    )
    valid_doc = store_a.export_local_settled_matches()
    assert valid_doc is not None

    try:
        # 1. Sender matching local device_id -> rejected
        with pytest.raises(PeerPayloadRejectedError):
            store_b.merge_peer_settled_matches(_DEV_B, valid_doc)

        # 2. Envelope sender_id != payload["sender_device_id"] -> rejected
        with pytest.raises(PeerPayloadRejectedError):
            store_b.merge_peer_settled_matches(_DEV_SPOOF, valid_doc)

        # 3. Record inside matches has spoofed device_id != sender_id -> rejected atomically
        spoof_row_doc = json.loads(json.dumps(valid_doc))
        spoof_row_doc["matches"][0]["device_id"] = _DEV_SPOOF
        with pytest.raises(PeerPayloadRejectedError):
            store_b.merge_peer_settled_matches(_DEV_A, spoof_row_doc)

        # 4. Forbidden privacy / credential / local-path keys -> rejected
        for bad_key in (
            "hand",
            "cards",
            "candidates",
            "cookie",
            "authorization",
            "private_key",
            "capture_rel_path",
            "replay_rel_path",
        ):
            poisoned = json.loads(json.dumps(valid_doc))
            poisoned["matches"][0][bad_key] = "leaked"
            with pytest.raises(PeerPayloadRejectedError):
                store_b.merge_peer_settled_matches(_DEV_A, poisoned)

        # 5. Secret PEM marker smuggled inside string column -> rejected
        pem_doc = json.loads(json.dumps(valid_doc))
        pem_doc["matches"][0]["strategy_snapshot"] = "-----BEGIN PRIVATE KEY-----abc"
        with pytest.raises(PeerPayloadRejectedError):
            store_b.merge_peer_settled_matches(_DEV_A, pem_doc)

        # 6. Oversized > 256 KiB payload -> rejected
        huge_bytes = b'{"schema":"' + WIN_STATS_SYNC_SCHEMA.encode() + b'","pad":"' + (b"x" * (MAX_WIN_STATS_SYNC_BLOB_BYTES + 128)) + b'"}'
        with pytest.raises(PeerPayloadRejectedError):
            store_b.merge_peer_settled_matches(_DEV_A, huge_bytes)

        # Also verify coordinator inbound blob handler rejects oversized/poisoned blobs cleanly with 0 rows merged
        class _StubPeer:
            def __init__(self) -> None:
                self.handler = None

            def register_blob_handler(self, _k: str, fn) -> None:
                self.handler = fn

            def add_snapshot_listener(self, _fn) -> None:
                pass

            def snapshot(self):
                return None

        stub = _StubPeer()
        coord = PeerWinStatsSyncCoordinator(stub, store_b)
        assert stub.handler is not None
        stub.handler(
            PeerBlob(
                transfer_id="t-huge",
                sender_id=_DEV_A,
                kind=WIN_STATS_SYNC_BLOB_KIND,
                data=huge_bytes,
                sha256="",
                received_at=1.0,
            )
        )
        poisoned_cookie = json.loads(json.dumps(valid_doc))
        poisoned_cookie["cookie"] = "SID=secret"
        stub.handler(
            PeerBlob(
                transfer_id="t-cookie",
                sender_id=_DEV_A,
                kind=WIN_STATS_SYNC_BLOB_KIND,
                data=json.dumps(poisoned_cookie).encode("utf-8"),
                sha256="",
                received_at=1.0,
            )
        )
        assert coord.stats["rx_rejected_count"] == 2
        assert store_b.snapshot(device_filter="all")["total"]["games"] == 0
        coord.close()
    finally:
        store_a.close()
        store_b.close()
