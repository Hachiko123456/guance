"""Unit tests for peer_sync port contracts, AES-256-GCM E2EE codec, and 0-config presets."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import sys

import pytest

from guance.infrastructure.storage import data_transfer
from guance.infrastructure.sync.e2ee import E2EECodec, derive_room_id
from guance.infrastructure.sync.preset_store import (
    DEFAULT_PRESET_FILENAME,
    PRESET_ENV_VAR,
    load_peer_sync_preset,
    load_preset_file,
    redact_peer_sync_config,
    save_peer_sync_preset,
    write_portable_preset,
)
from guance.ports.peer_sync import (
    EVAL_OBS_MSG_TYPE,
    FORBIDDEN_PAYLOAD_KEYS,
    OFFLINE_EVAL_MESSAGE_TYPES,
    PeerCryptoError,
    PeerPayloadRejectedError,
    PeerSyncConfig,
    PeerSyncError,
    SECRET_FORBIDDEN_PAYLOAD_KEYS,
    TRANSPORT_MESSAGE_TYPES,
    is_offline_eval_host,
    validate_peer_payload,
)

_SECRET_A = "S3cr3t-EMQX-E2EE-Key-For-Testing-2026!"
_SECRET_B = "Different-E2EE-Key-That-Must-Fail-2026!"
_DEV_A = "aaaa1111bbbb2222cccc3333dddd4444"
_DEV_B = "eeee5555ffff66667777888899990000"


def test_e2ee_roundtrip_aad_binding_and_tamper_rejection() -> None:
    now = [1_700_000_000.0]
    room_id = derive_room_id(_SECRET_A, "team-room")
    tx = E2EECodec(_SECRET_A, room_id, boot_id="boot-tx-1", clock=lambda: now[0])
    rx = E2EECodec(_SECRET_A, room_id, boot_id="boot-rx-1", clock=lambda: now[0])
    topic = f"guance/v1/{room_id}/cmd/{_DEV_B}"

    wire, msg_id = tx.encrypt(topic, _DEV_A, "ping", {"probe": "rtt"})
    # Broker must never see plaintext payload fields.
    assert b"probe" not in wire and b"rtt" not in wire and _SECRET_A.encode() not in wire

    dec = rx.decrypt(topic, wire)
    assert dec["id"] == msg_id
    assert dec["sender"] == _DEV_A
    assert dec["type"] == "ping"
    assert dec["body"] == {"probe": "rtt"}

    # Replaying exact ciphertext on a DIFFERENT topic MUST fail AAD authentication.
    wire2, _ = tx.encrypt(topic, _DEV_A, "ping", {"probe": "rtt2"})
    other_topic = f"guance/v1/{room_id}/cmd/{_DEV_A}"
    with pytest.raises(PeerCryptoError, match="authentication tag"):
        rx.decrypt(other_topic, wire2)

    # Tampering ciphertext byte MUST fail authentication.
    parsed = json.loads(wire2.decode("utf-8"))
    ct_bytes = bytearray(base64.b64decode(parsed["ct"]))
    ct_bytes[0] ^= 0xFF
    parsed["ct"] = base64.b64encode(bytes(ct_bytes)).decode("ascii")
    with pytest.raises(PeerCryptoError, match="authentication tag"):
        rx.decrypt(topic, json.dumps(parsed).encode("utf-8"))

    # Tampering outer sender MUST fail AAD authentication.
    parsed_sender = json.loads(wire2.decode("utf-8"))
    parsed_sender["sender"] = _DEV_B
    with pytest.raises(PeerCryptoError, match="authentication tag"):
        rx.decrypt(topic, json.dumps(parsed_sender).encode("utf-8"))


def test_e2ee_wrong_secret_or_room_tag_fails_closed() -> None:
    room_a = derive_room_id(_SECRET_A, "default")
    room_other_tag = derive_room_id(_SECRET_A, "other")
    assert room_a != room_other_tag

    tx = E2EECodec(_SECRET_A, room_a)
    rx_wrong_secret = E2EECodec(_SECRET_B, room_a)
    topic = f"guance/v1/{room_a}/cmd/{_DEV_B}"
    wire, _ = tx.encrypt(topic, _DEV_A, "ping", {"probe": "1"})
    with pytest.raises(PeerCryptoError, match="authentication tag"):
        rx_wrong_secret.decrypt(topic, wire)


def test_e2ee_replay_window_monotonic_seq_and_peer_restart() -> None:
    now = [1_700_000_000.0]
    room_id = derive_room_id(_SECRET_A)
    tx1 = E2EECodec(_SECRET_A, room_id, boot_id="boot-1", clock=lambda: now[0])
    rx = E2EECodec(_SECRET_A, room_id, boot_id="boot-rx", clock=lambda: now[0])
    topic = f"guance/v1/{room_id}/cmd/{_DEV_B}"

    w1, _ = tx1.encrypt(topic, _DEV_A, "ping", {"n": 1})
    w2, _ = tx1.encrypt(topic, _DEV_A, "ping", {"n": 2})

    assert rx.decrypt(topic, w2)["seq"] == 2
    # Exact replay rejected.
    with pytest.raises(PeerCryptoError, match="replayed message id"):
        rx.decrypt(topic, w2)
    # Out-of-order lower seq within same boot_id rejected.
    with pytest.raises(PeerCryptoError, match="non-monotonic"):
        rx.decrypt(topic, w1)

    # Stale timestamp outside ±60s rejected for commands, allowed for retained presence.
    w_old, _ = tx1.encrypt(topic, _DEV_A, "ping", {"n": 3}, timestamp=now[0] - 120.0)
    with pytest.raises(PeerCryptoError, match="replay window"):
        rx.decrypt(topic, w_old)

    pres_topic = f"guance/v1/{room_id}/presence/{_DEV_A}"
    w_old_pres, _ = tx1.encrypt(
        pres_topic, _DEV_A, "presence", {"online": True}, timestamp=now[0] - 7200.0
    )
    dec_pres = rx.decrypt(pres_topic, w_old_pres, enforce_replay=False, allow_retained_age=True)
    assert dec_pres["body"]["online"] is True

    # Peer restarts with fresh boot_id -> seq=1 accepted cleanly without false replay rejection.
    tx2 = E2EECodec(_SECRET_A, room_id, boot_id="boot-2", clock=lambda: now[0])
    w_restarted, _ = tx2.encrypt(topic, _DEV_A, "ping", {"n": 1})
    assert rx.decrypt(topic, w_restarted)["seq"] == 1


def test_payload_validator_blocks_forbidden_keys_and_disallowed_types() -> None:
    assert validate_peer_payload("ping", {"probe": "rtt"}) == {"probe": "rtt"}

    # Gameplay/private message types are strictly blocked in transport-only mode.
    for bad_type in ("hand_share", "game_state", "advice", "play_action"):
        with pytest.raises(PeerPayloadRejectedError, match="disallowed peer message type"):
            validate_peer_payload(bad_type, {})

    # Forbidden privacy/card/credential keys blocked even when deeply nested.
    for bad_key in (
            "hand",
            "cards",
            "opening_hand",
            "private_hand",
            "candidates",
            "cookie",
            "authorization",
            "password",
            "e2ee_secret",
            "private_key",
    ):
        with pytest.raises(PeerPayloadRejectedError, match="forbidden payload key"):
            validate_peer_payload("ping", {"nested": [{"ok": 1, bad_key: [1, 2, 3]}]})


def test_preset_store_portable_dpapi_redaction_and_search_order(tmp_path: Path) -> None:
    cfg = PeerSyncConfig(
        broker_host="test1234.ala.cn-hangzhou.emqxsl.cn",
        broker_port=8883,
        username="guance_pair",
        password="SuperStrongEMQXPassword!99",
        e2ee_secret=_SECRET_A,
        room_tag="duo-alpha",
        enabled=True,
    )

    # 1. Portable preset seals secrets (never plaintext on disk) and roundtrips cleanly.
    portable_path = tmp_path / "bundled" / "config" / DEFAULT_PRESET_FILENAME
    write_portable_preset(portable_path, cfg)
    raw_text = portable_path.read_text(encoding="utf-8")
    assert cfg.password not in raw_text
    assert cfg.e2ee_secret not in raw_text
    assert cfg.broker_host not in raw_text

    loaded_portable = load_preset_file(portable_path, source="bundled_preset")
    assert loaded_portable.broker_host == cfg.broker_host
    assert loaded_portable.password == cfg.password
    assert loaded_portable.e2ee_secret == cfg.e2ee_secret
    assert loaded_portable.room_tag == "duo-alpha"

    # Tampered portable ciphertext fails closed.
    bad_doc = json.loads(raw_text)
    ct = bytearray(base64.b64decode(bad_doc["ct_b64"]))
    ct[0] ^= 0x01
    bad_doc["ct_b64"] = base64.b64encode(bytes(ct)).decode("ascii")
    bad_path = tmp_path / "tampered.json"
    bad_path.write_text(json.dumps(bad_doc), encoding="utf-8")
    with pytest.raises(PeerSyncError, match="failed to unlock portable preset"):
        load_preset_file(bad_path)

    # 2. DPAPI protection roundtrip on Windows.
    if sys.platform == "win32":
        dpapi_path = tmp_path / "local" / "config" / DEFAULT_PRESET_FILENAME
        save_peer_sync_preset(dpapi_path, cfg, protection="dpapi")
        dpapi_text = dpapi_path.read_text(encoding="utf-8")
        assert cfg.password not in dpapi_text and cfg.e2ee_secret not in dpapi_text
        loaded_dpapi = load_preset_file(dpapi_path, source="local_config")
        assert loaded_dpapi.password == cfg.password
        assert loaded_dpapi.e2ee_secret == cfg.e2ee_secret

    # 3. Search order: GUANCE_EMQX_PRESET > data_dir/config > app_base_dir/config
    data_cfg = tmp_path / "data" / "config"
    app_base = tmp_path / "bundled"
    paths = {"config_dir": data_cfg}
    # Falls back to bundled_preset when local_config does not exist.
    found_bundled = load_peer_sync_preset(paths, env={}, app_base_dir=app_base)
    assert found_bundled is not None and found_bundled.source == "bundled_preset"

    # Local config overrides bundled preset.
    local_cfg = PeerSyncConfig(
        broker_host="local.emqxsl.cn",
        username="u2",
        password="p2",
        e2ee_secret=_SECRET_B,
        room_tag="local-room",
    )
    save_peer_sync_preset(data_cfg / DEFAULT_PRESET_FILENAME, local_cfg, protection="portable_v1")
    found_local = load_peer_sync_preset(paths, env={}, app_base_dir=app_base)
    assert found_local is not None and found_local.source == "local_config"
    assert found_local.broker_host == "local.emqxsl.cn"

    # Env override wins over both.
    env_path = tmp_path / "override.json"
    save_peer_sync_preset(env_path, cfg, protection="plain")
    found_env = load_peer_sync_preset(paths, env={PRESET_ENV_VAR: str(env_path)}, app_base_dir=app_base)
    assert found_env is not None and found_env.source == "env"
    assert found_env.broker_host == cfg.broker_host

    # 4. Redaction never exposes secrets, username, or raw hostname.
    redacted = redact_peer_sync_config(cfg)
    redacted_str = json.dumps(redacted)
    assert cfg.password not in redacted_str
    assert cfg.e2ee_secret not in redacted_str
    assert cfg.username not in redacted_str
    assert cfg.broker_host not in redacted_str
    assert redacted["room_id"] == derive_room_id(cfg.e2ee_secret, cfg.room_tag)

    # 5. Data transfer credential firewall blocks preset filenames.
    assert "emqx_preset.json" in data_transfer._FORBIDDEN_PATH_TOKENS
    assert "peer_sync.json" in data_transfer._FORBIDDEN_PATH_TOKENS


def test_default_policy_rejects_eval_obs_and_cards_while_offline_eval_policy_blocks_secrets() -> None:
    # Default constants remain strictly unchanged.
    assert EVAL_OBS_MSG_TYPE not in TRANSPORT_MESSAGE_TYPES
    assert EVAL_OBS_MSG_TYPE in OFFLINE_EVAL_MESSAGE_TYPES
    assert "cards" in FORBIDDEN_PAYLOAD_KEYS
    assert "hand" in FORBIDDEN_PAYLOAD_KEYS
    assert "cards" not in SECRET_FORBIDDEN_PAYLOAD_KEYS
    assert SECRET_FORBIDDEN_PAYLOAD_KEYS <= FORBIDDEN_PAYLOAD_KEYS

    sample_obs = {
        "match_id": "game-0001",
        "seat": 0,
        "phase": "deal",
        "rev": 1,
        "cards": [0x11, 0x12, 0x13],
    }

    # 1. Default mode strictly rejects eval_obs AND hand/cards keys.
    with pytest.raises(PeerPayloadRejectedError, match="disallowed peer message type"):
        validate_peer_payload("eval_obs", sample_obs)
    with pytest.raises(PeerPayloadRejectedError, match="forbidden payload key"):
        validate_peer_payload("ping", {"cards": [0x11]})

    room_id = derive_room_id(_SECRET_A, "eval-policy")
    topic = f"guance/v1/{room_id}/cmd/{_DEV_B}"
    default_tx = E2EECodec(_SECRET_A, room_id, boot_id="def-tx")
    default_rx = E2EECodec(_SECRET_A, room_id, boot_id="def-rx")
    with pytest.raises(PeerPayloadRejectedError, match="disallowed peer message type"):
        default_tx.encrypt(topic, _DEV_A, "eval_obs", sample_obs)

    # 2. Offline eval policy allows E2EE eval_obs with cards, hiding plaintext on the wire.
    eval_tx = E2EECodec(
        _SECRET_A,
        room_id,
        boot_id="eval-tx",
        allowed_types=OFFLINE_EVAL_MESSAGE_TYPES,
        forbidden_keys=SECRET_FORBIDDEN_PAYLOAD_KEYS,
    )
    eval_rx = E2EECodec(
        _SECRET_A,
        room_id,
        boot_id="eval-rx",
        allowed_types=OFFLINE_EVAL_MESSAGE_TYPES,
        forbidden_keys=SECRET_FORBIDDEN_PAYLOAD_KEYS,
    )
    wire, msg_id = eval_tx.encrypt(topic, _DEV_A, "eval_obs", sample_obs)
    assert b"game-0001" not in wire and b"cards" not in wire
    dec = eval_rx.decrypt(topic, wire)
    assert dec["id"] == msg_id
    assert dec["type"] == "eval_obs"
    assert dec["body"] == sample_obs

    # A default-mode receiver MUST still reject eval_obs packets encrypted by an offline-eval sender.
    with pytest.raises(PeerCryptoError, match="disallowed outer message type"):
        default_rx.decrypt(topic, wire)

    # 3. Offline eval policy STILL strictly blocks all secret/credential keys (even nested).
    for secret_key in (
            "cookie",
            "cookies",
            "authorization",
            "password",
            "e2ee_secret",
            "secret",
            "private_key",
            "ca_key",
            "hand_case_key",
    ):
        with pytest.raises(PeerPayloadRejectedError, match="forbidden payload key"):
            validate_peer_payload(
                "eval_obs",
                {**sample_obs, "meta": {secret_key: "leaked"}},
                allowed_types=OFFLINE_EVAL_MESSAGE_TYPES,
                forbidden_keys=SECRET_FORBIDDEN_PAYLOAD_KEYS,
            )
        with pytest.raises(PeerPayloadRejectedError, match="forbidden payload key"):
            eval_tx.encrypt(topic, _DEV_A, "eval_obs", {**sample_obs, secret_key: "leaked"})

        # 4. Eval host validator accepts valid hostnames/IPs (including authorized test domains)
        # and rejects empty or malformed host strings.
        for ok_host in (
                "127.0.0.1",
                "localhost",
                "::1",
                "192.168.1.50",
                "10.0.0.9",
                "250930.xyz",
                "hlxyxws.huanle.qq.com",
                "rlcard-guandan.local",
        ):
            assert is_offline_eval_host(ok_host) is True, ok_host
        for bad_host in (
                "",
                "   ",
                "250930.xyz/guance/v1",
                "bad host",
                "https://250930.xyz",
        ):
            assert is_offline_eval_host(bad_host) is False, bad_host
