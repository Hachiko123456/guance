"""Zero-config remote model hub preset loading, sealing, and safe redaction.

Credentials (bearer tokens) are NEVER committed to Git or exported to logs.
Runtime discovery mirrors ``emqx_preset.json`` strictly across untracked paths:
  1. Explicit ``GUANCE_MODEL_HUB_CONFIG`` environment variable
  2. ``<data_dir>/config/model_hub.json`` (local user override)
  3. ``<app_base_dir>/config/model_hub.json`` (portable release preset)
"""
from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from guance.ports.model_hub import (
    DEFAULT_MODEL_HUB_FILENAME,
    DEFAULT_MODELSCOPE_REVISION,
    MODEL_HUB_ENV_VAR,
    ModelHubConfig,
    ModelHubError,
    sanitize_hub_endpoint,
)

_SCHEMA_VERSION = 1
_MAX_CONFIG_BYTES = 64 * 1024
_PORTABLE_KEY_MATERIAL = b"guance-portable-model-hub-preset-envelope-v1::not-for-git-secrets"
_PORTABLE_AAD = b"guance-model-hub-preset-portable-v1"
_DPAPI_ENTROPY = b"guance-model-hub-dpapi-v1"


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi_protect(plaintext: bytes) -> bytes:
    if sys.platform != "win32":
        raise ModelHubError("HUB_DPAPI_UNAVAILABLE", "DPAPI is only available on win32")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    in_buf = ctypes.create_string_buffer(plaintext, len(plaintext))
    ent_buf = ctypes.create_string_buffer(_DPAPI_ENTROPY, len(_DPAPI_ENTROPY))
    in_blob = _DataBlob(len(plaintext), in_buf)
    ent_blob = _DataBlob(len(_DPAPI_ENTROPY), ent_buf)
    out_blob = _DataBlob()
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "GuanceModelHub",
        ctypes.byref(ent_blob),
        None,
        None,
        0x01,  # CRYPTPROTECT_UI_FORBIDDEN
        ctypes.byref(out_blob),
    )
    if not ok:
        raise ModelHubError("HUB_DPAPI_FAILED", f"CryptProtectData failed (winerr={ctypes.get_last_error()})")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(ciphertext: bytes) -> bytes:
    if sys.platform != "win32":
        raise ModelHubError("HUB_DPAPI_UNAVAILABLE", "DPAPI is only available on win32")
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
        raise ModelHubError("HUB_DPAPI_FAILED", f"CryptUnprotectData failed (winerr={ctypes.get_last_error()})")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _portable_aead(salt: bytes) -> AESGCM:
    key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=b"guance-portable-model-hub-aes256gcm-v1",
    ).derive(_PORTABLE_KEY_MATERIAL)
    return AESGCM(key)


def _config_to_payload(config: ModelHubConfig) -> dict[str, Any]:
    config.validate()
    return {
        "provider": str(config.provider).strip(),
        "base_url": str(config.base_url or "").strip(),
        "repo_id": str(config.repo_id or "").strip(),
        "revision": str(config.revision or DEFAULT_MODELSCOPE_REVISION).strip() or DEFAULT_MODELSCOPE_REVISION,
        "index_path": str(config.index_path or "index.json").strip() or "index.json",
        "bearer_token": str(config.bearer_token or ""),
        "ca_cert_path": str(config.ca_cert_path or "").strip(),
        "enabled": bool(config.enabled),
        "auto_check_on_startup": bool(config.auto_check_on_startup),
        "auto_apply_latest": bool(config.auto_apply_latest),
        "allow_insecure_http": bool(config.allow_insecure_http),
        "timeout_s": float(config.timeout_s),
    }


def _payload_to_config(
    raw: Mapping[str, Any], *, source: str, preset_dir: Path | None = None
) -> ModelHubConfig:
    if not isinstance(raw, Mapping):
        raise ModelHubError("HUB_CONFIG_INVALID", "model hub payload must be a JSON object")
    ca_path = str(raw.get("ca_cert_path", "") or "").strip()
    if ca_path and preset_dir is not None and not Path(ca_path).is_absolute():
        candidate = (preset_dir / ca_path).resolve()
        if candidate.is_file():
            ca_path = str(candidate)
    provider = str(raw.get("provider", "") or "").strip().lower()
    if not provider:
        provider = "modelscope" if str(raw.get("repo_id", "") or "").strip() else "generic_http"
    cfg = ModelHubConfig(
        provider=provider,
        base_url=str(raw.get("base_url", "") or "").strip(),
        repo_id=str(raw.get("repo_id", "") or "").strip(),
        revision=str(raw.get("revision", DEFAULT_MODELSCOPE_REVISION) or DEFAULT_MODELSCOPE_REVISION).strip(),
        index_path=str(raw.get("index_path", "index.json") or "index.json").strip(),
        bearer_token=str(raw.get("bearer_token", "") or ""),
        ca_cert_path=ca_path,
        enabled=bool(raw.get("enabled", True)),
        auto_check_on_startup=bool(raw.get("auto_check_on_startup", True)),
        auto_apply_latest=bool(raw.get("auto_apply_latest", True)),
        allow_insecure_http=bool(raw.get("allow_insecure_http", False)),
        timeout_s=float(raw.get("timeout_s", 20.0)),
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


def save_model_hub_preset(
    path: Path | str,
    config: ModelHubConfig,
    *,
    protection: str = "portable_v1",
) -> Path:
    """Persist a remote model hub config atomically (portable_v1, dpapi, or plain)."""
    target = Path(path)
    payload = _config_to_payload(config)
    mode = str(protection or "portable_v1").strip().lower()
    if mode == "dpapi" and sys.platform != "win32":
        mode = "portable_v1"

    if mode == "plain":
        doc: dict[str, Any] = {"schema_version": _SCHEMA_VERSION, **payload}
    elif mode == "dpapi":
        plaintext = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        blob = _dpapi_protect(plaintext)
        doc = {
            "schema_version": _SCHEMA_VERSION,
            "protection": "dpapi",
            "ciphertext_b64": base64.b64encode(blob).decode("ascii"),
        }
    elif mode == "portable_v1":
        plaintext = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        salt = os.urandom(16)
        nonce = os.urandom(12)
        ct = _portable_aead(salt).encrypt(nonce, plaintext, _PORTABLE_AAD)
        doc = {
            "schema_version": _SCHEMA_VERSION,
            "protection": "portable_v1",
            "salt_b64": base64.b64encode(salt).decode("ascii"),
            "nonce_b64": base64.b64encode(nonce).decode("ascii"),
            "ciphertext_b64": base64.b64encode(ct).decode("ascii"),
        }
    else:
        raise ModelHubError("HUB_CONFIG_INVALID", f"unsupported protection mode: {protection!r}")
    _atomic_write_json(target, doc)
    return target


def write_portable_model_hub_preset(path: Path | str, config: ModelHubConfig) -> Path:
    """Seal a portable ``config/model_hub.json`` for release packaging (never plaintext token)."""
    return save_model_hub_preset(path, config, protection="portable_v1")


def load_model_hub_preset_file(path: Path | str, *, source: str = "file") -> ModelHubConfig:
    """Read and validate one ``model_hub.json`` (plain, DPAPI, or portable_v1 envelope)."""
    target = Path(path)
    try:
        raw_bytes = target.read_bytes()
    except OSError as exc:
        raise ModelHubError("HUB_CONFIG_UNREADABLE", f"unable to read model hub config: {exc}") from exc
    if len(raw_bytes) > _MAX_CONFIG_BYTES:
        raise ModelHubError("HUB_CONFIG_INVALID", "model hub config exceeds size limit")
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelHubError("HUB_CONFIG_INVALID", "model hub config is not valid JSON") from exc
    if not isinstance(doc, Mapping):
        raise ModelHubError("HUB_CONFIG_INVALID", "model hub config must be a JSON object")

    protection = str(doc.get("protection") or "").strip().lower()
    if protection == "dpapi":
        try:
            ct = base64.b64decode(str(doc.get("ciphertext_b64") or ""), validate=True)
            plaintext = _dpapi_unprotect(ct)
            payload = json.loads(plaintext.decode("utf-8"))
        except ModelHubError:
            raise
        except Exception as exc:
            raise ModelHubError("HUB_CONFIG_DECRYPT_FAILED", f"DPAPI decrypt failed: {type(exc).__name__}") from exc
    elif protection == "portable_v1":
        try:
            salt = base64.b64decode(str(doc.get("salt_b64") or ""), validate=True)
            nonce = base64.b64decode(str(doc.get("nonce_b64") or ""), validate=True)
            ct = base64.b64decode(str(doc.get("ciphertext_b64") or ""), validate=True)
            plaintext = _portable_aead(salt).decrypt(nonce, ct, _PORTABLE_AAD)
            payload = json.loads(plaintext.decode("utf-8"))
        except (InvalidTag, ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ModelHubError("HUB_CONFIG_DECRYPT_FAILED", "portable envelope decrypt failed") from exc
    elif not protection:
        payload = doc
    else:
        raise ModelHubError("HUB_CONFIG_INVALID", f"unsupported protection envelope: {protection!r}")
    return _payload_to_config(payload, source=source, preset_dir=target.parent)


def load_model_hub_preset(
    paths: Mapping[str, Path],
    *,
    env: Mapping[str, str] | None = None,
    app_base_dir: Path | None = None,
) -> ModelHubConfig | None:
    """Discover and load the highest-priority untracked ``model_hub.json`` preset."""
    env_map = os.environ if env is None else env
    explicit = str(env_map.get(MODEL_HUB_ENV_VAR, "") or "").strip()
    if explicit:
        candidate = Path(explicit).expanduser().resolve()
        if not candidate.is_file():
            raise ModelHubError("HUB_CONFIG_MISSING", f"{MODEL_HUB_ENV_VAR} target not found")
        return load_model_hub_preset_file(candidate, source="env")

    candidates: list[tuple[str, Path]] = []
    config_dir = paths.get("config_dir")
    if isinstance(config_dir, Path):
        candidates.append(("local_config", config_dir / DEFAULT_MODEL_HUB_FILENAME))
    if isinstance(app_base_dir, Path):
        candidates.append(("bundled_preset", app_base_dir / "config" / DEFAULT_MODEL_HUB_FILENAME))

    seen: set[Path] = set()
    for source_label, candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return load_model_hub_preset_file(resolved, source=source_label)
    return None


def redact_model_hub_config(config: ModelHubConfig) -> dict[str, Any]:
    """Return a strictly secret-free summary suitable for logs and diagnostics."""
    return {
        "provider": config.provider,
        "endpoint": sanitize_hub_endpoint(config.resolved_base_url()),
        "repo_id": config.repo_id,
        "revision": config.revision,
        "index_path": config.index_path,
        "has_token": bool(config.bearer_token),
        "has_ca_cert": bool(config.ca_cert_path),
        "enabled": bool(config.enabled),
        "auto_check_on_startup": bool(config.auto_check_on_startup),
        "auto_apply_latest": bool(config.auto_apply_latest),
        "source": config.source,
    }


__all__ = [
    "DEFAULT_MODEL_HUB_FILENAME",
    "MODEL_HUB_ENV_VAR",
    "load_model_hub_preset",
    "load_model_hub_preset_file",
    "redact_model_hub_config",
    "save_model_hub_preset",
    "write_portable_model_hub_preset",
]
