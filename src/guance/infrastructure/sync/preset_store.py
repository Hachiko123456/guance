"""Zero-config EMQX preset loading, local DPAPI protection, and safe redaction.

Credentials are NEVER committed to Git. Runtime discovery checks only external,
untracked locations:
  1. Explicit ``GUANCE_EMQX_PRESET`` environment variable (dev/test override)
  2. ``<data_dir>/config/emqx_preset.json`` (local user override in ``local_data/``)
  3. ``<app_base_dir>/config/emqx_preset.json`` (0-config portable release preset)
"""
from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from guance.ports.peer_sync import DEFAULT_MQTT_TLS_PORT, PeerSyncConfig, PeerSyncError
from .e2ee import derive_room_id

DEFAULT_PRESET_FILENAME = "emqx_preset.json"
PRESET_ENV_VAR = "GUANCE_EMQX_PRESET"
_PRESET_SCHEMA_VERSION = 1
_MAX_PRESET_BYTES = 64 * 1024
_PORTABLE_KEY_MATERIAL = b"guance-portable-emqx-preset-envelope-v1::not-for-git-secrets"
_PORTABLE_AAD = b"guance-emqx-preset-portable-v1"
_DPAPI_ENTROPY = b"guance-peer-sync-dpapi-v1"


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi_protect(plaintext: bytes) -> bytes:
    if sys.platform != "win32":
        raise PeerSyncError("Windows DPAPI protection is only available on win32")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    in_buf = ctypes.create_string_buffer(plaintext, len(plaintext))
    ent_buf = ctypes.create_string_buffer(_DPAPI_ENTROPY, len(_DPAPI_ENTROPY))
    in_blob = _DataBlob(len(plaintext), in_buf)
    ent_blob = _DataBlob(len(_DPAPI_ENTROPY), ent_buf)
    out_blob = _DataBlob()
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "GuancePeerSync",
        ctypes.byref(ent_blob),
        None,
        None,
        0x01,  # CRYPTPROTECT_UI_FORBIDDEN
        ctypes.byref(out_blob),
    )
    if not ok:
        raise PeerSyncError(f"CryptProtectData failed (winerr={ctypes.get_last_error()})")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(ciphertext: bytes) -> bytes:
    if sys.platform != "win32":
        raise PeerSyncError("Windows DPAPI decryption is only available on win32")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    in_buf = ctypes.create_string_buffer(ciphertext, len(ciphertext))
    ent_buf = ctypes.create_string_buffer(_DPAPI_ENTROPY, len(_DPAPI_ENTROPY))
    in_blob = _DataBlob(len(ciphertext), in_buf)
    ent_blob = _DataBlob(len(_DPAPI_ENTROPY), ent_buf)
    out_blob = _DataBlob()
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        0x01,  # CRYPTPROTECT_UI_FORBIDDEN
        ctypes.byref(out_blob),
    )
    if not ok:
        raise PeerSyncError(f"CryptUnprotectData failed (winerr={ctypes.get_last_error()})")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _portable_aead(salt: bytes) -> AESGCM:
    key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=b"guance-portable-preset-aes256gcm-v1",
    ).derive(_PORTABLE_KEY_MATERIAL)
    return AESGCM(key)


def _config_to_payload(config: PeerSyncConfig) -> dict[str, Any]:
    config.validate()
    return {
        "broker_host": str(config.broker_host).strip(),
        "broker_port": int(config.broker_port),
        "username": str(config.username).strip(),
        "password": str(config.password),
        "e2ee_secret": str(config.e2ee_secret),
        "room_tag": str(config.room_tag).strip() or "default",
        "enabled": bool(config.enabled),
        "ca_cert_path": str(config.ca_cert_path or "").strip(),
        "keepalive_s": int(config.keepalive_s),
        "connect_timeout_s": float(config.connect_timeout_s),
    }


def _payload_to_config(
    raw: Mapping[str, Any], *, source: str, preset_dir: Path | None = None
) -> PeerSyncConfig:
    if not isinstance(raw, Mapping):
        raise PeerSyncError("preset payload must be a JSON object")
    ca_path = str(raw.get("ca_cert_path", "") or "").strip()
    if ca_path and preset_dir is not None and not Path(ca_path).is_absolute():
        candidate = (preset_dir / ca_path).resolve()
        if candidate.is_file():
            ca_path = str(candidate)
    cfg = PeerSyncConfig(
        broker_host=str(raw.get("broker_host", "") or "").strip(),
        broker_port=int(raw.get("broker_port", DEFAULT_MQTT_TLS_PORT)),
        username=str(raw.get("username", "") or "").strip(),
        password=str(raw.get("password", "") or ""),
        e2ee_secret=str(raw.get("e2ee_secret", "") or ""),
        room_tag=str(raw.get("room_tag", "default") or "default").strip() or "default",
        enabled=bool(raw.get("enabled", True)),
        ca_cert_path=ca_path,
        keepalive_s=int(raw.get("keepalive_s", 30)),
        connect_timeout_s=float(raw.get("connect_timeout_s", 10.0)),
        source=source,
    )
    cfg.validate()
    return cfg


def _atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def save_peer_sync_preset(
    path: Path | str,
    config: PeerSyncConfig,
    *,
    protection: str = "dpapi",
) -> Path:
    """Persist an EMQX preset atomically using DPAPI (local) or portable envelope."""
    target = Path(path)
    payload = _config_to_payload(config)
    mode = str(protection or "dpapi").strip().lower()
    if mode == "dpapi" and sys.platform != "win32":
        mode = "portable_v1"

    if mode == "dpapi":
        blob = _dpapi_protect(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        doc: dict[str, Any] = {
            "schema_version": _PRESET_SCHEMA_VERSION,
            "protection": "dpapi",
            "dpapi_b64": base64.b64encode(blob).decode("ascii"),
        }
    elif mode == "portable_v1":
        salt = os.urandom(16)
        nonce = os.urandom(12)
        plaintext = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ct = _portable_aead(salt).encrypt(nonce, plaintext, _PORTABLE_AAD)
        doc = {
            "schema_version": _PRESET_SCHEMA_VERSION,
            "protection": "portable_v1",
            "salt_b64": base64.b64encode(salt).decode("ascii"),
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
            "ct_b64": base64.b64encode(ct).decode("ascii"),
        }
    elif mode == "plain":
        doc = {
            "schema_version": _PRESET_SCHEMA_VERSION,
            "protection": "plain",
            **payload,
        }
    else:
        raise PeerSyncError(f"unsupported preset protection mode: {protection!r}")

    _atomic_write_json(target, doc)
    return target


def write_portable_preset(path: Path | str, config: PeerSyncConfig) -> Path:
    """Write a 0-config portable preset sealed for cross-machine release packaging."""
    return save_peer_sync_preset(path, config, protection="portable_v1")


def load_preset_file(path: Path | str, *, source: str = "preset") -> PeerSyncConfig:
    """Load and validate one EMQX preset JSON file (plain, DPAPI, or portable_v1)."""
    target = Path(path)
    if not target.is_file():
        raise PeerSyncError(f"preset file does not exist: {target}")
    if target.is_symlink():
        raise PeerSyncError(f"refusing symlinked preset file: {target}")
    size = target.stat().st_size
    if size <= 0 or size > _MAX_PRESET_BYTES:
        raise PeerSyncError(f"preset file size out of range: {size} bytes")
    try:
        doc = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PeerSyncError(f"invalid preset JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise PeerSyncError("preset root must be a JSON object")

    protection = str(doc.get("protection", "plain") or "plain").strip().lower()
    if protection == "dpapi":
        try:
            blob = base64.b64decode(str(doc.get("dpapi_b64") or ""), validate=True)
            inner = json.loads(_dpapi_unprotect(blob).decode("utf-8"))
        except (ValueError, TypeError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PeerSyncError(f"failed to unlock DPAPI preset: {exc}") from exc
        return _payload_to_config(inner, source=source, preset_dir=target.parent)
    if protection == "portable_v1":
        try:
            salt = base64.b64decode(str(doc.get("salt_b64") or ""), validate=True)
            nonce = base64.b64decode(str(doc.get("nonce_b64") or ""), validate=True)
            ct = base64.b64decode(str(doc.get("ct_b64") or ""), validate=True)
            plaintext = _portable_aead(salt).decrypt(nonce, ct, _PORTABLE_AAD)
            inner = json.loads(plaintext.decode("utf-8"))
        except (ValueError, TypeError, InvalidTag, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PeerSyncError(f"failed to unlock portable preset: {exc}") from exc
        return _payload_to_config(inner, source=source, preset_dir=target.parent)
    if protection == "plain":
        return _payload_to_config(doc, source=source, preset_dir=target.parent)
    raise PeerSyncError(f"unsupported preset protection: {protection!r}")


def candidate_preset_paths(
    paths: Mapping[str, Path],
    *,
    env: Mapping[str, str] | None = None,
    app_base_dir: Path | None = None,
) -> list[tuple[str, Path]]:
    """Return ordered external locations searched for 0-config EMQX preset files."""
    env_map = os.environ if env is None else env
    candidates: list[tuple[str, Path]] = []
    override = str(env_map.get(PRESET_ENV_VAR, "") or "").strip()
    if override:
        candidates.append(("env", Path(override)))
    config_dir = paths.get("config_dir")
    if config_dir is not None:
        candidates.append(("local_config", Path(config_dir) / DEFAULT_PRESET_FILENAME))
    if app_base_dir is not None:
        base_candidate = Path(app_base_dir) / "config" / DEFAULT_PRESET_FILENAME
        if all(base_candidate != existing for _, existing in candidates):
            candidates.append(("bundled_preset", base_candidate))
    return candidates


def load_peer_sync_preset(
    paths: Mapping[str, Path],
    *,
    env: Mapping[str, str] | None = None,
    app_base_dir: Path | None = None,
) -> PeerSyncConfig | None:
    """Return the first valid EMQX preset found in untracked locations, or None."""
    for source, path in candidate_preset_paths(paths, env=env, app_base_dir=app_base_dir):
        if not path.is_file():
            continue
        return load_preset_file(path, source=source)
    return None


def redact_peer_sync_config(config: PeerSyncConfig | None) -> dict[str, Any]:
    """Return a strictly secret-free diagnostic summary of a preset configuration."""
    if config is None:
        return {"configured": False}
    host = str(config.broker_host or "").strip()
    host_hash = hashlib.sha256(host.encode("utf-8")).hexdigest()[:10] if host else ""
    try:
        room_id = derive_room_id(config.e2ee_secret, config.room_tag)
    except PeerSyncError:
        room_id = ""
    return {
        "configured": True,
        "enabled": bool(config.enabled),
        "broker_port": int(config.broker_port),
        "broker_host_hash": host_hash,
        "room_id": room_id,
        "keepalive_s": int(config.keepalive_s),
        "has_custom_ca": bool(str(config.ca_cert_path or "").strip()),
        "source": str(config.source or "preset"),
    }


__all__ = [
    "DEFAULT_PRESET_FILENAME",
    "PRESET_ENV_VAR",
    "candidate_preset_paths",
    "load_peer_sync_preset",
    "load_preset_file",
    "redact_peer_sync_config",
    "save_peer_sync_preset",
    "write_portable_preset",
]
