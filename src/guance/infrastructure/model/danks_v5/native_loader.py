"""Verified optional loader for local DanKS v5 C++20 native extension (`_danks_v5_cpp`).

Guance keeps the Git source tree strictly pure Python (zero ``.pyd`` binaries
tracked in source control). When a verified ``cp312-win_amd64`` extension is
placed in ``runtime/local/danks_native/`` (or supplied via
``GUANCE_DANKS_NATIVE_DIR`` / frozen ``danks_runtime/native``), this loader
verifies ABI, reparse-point safety, byte size, exact SHA-256 against
``vendor/vendor_manifest.json["optional_native_binaries"]["_danks_v5_cpp"]``,
and exported C++ ``SCHEMA_SHA256`` / ``SCHEMA_VERSION`` constants before
exposing ``FastTable``.

Controls:
- ``GUANCE_DANKS_NATIVE=auto`` (default): use native when present and verified;
  otherwise return ``None`` cleanly (15ms single-step ``M20`` fallback).
- ``GUANCE_DANKS_NATIVE=0``: disable native extension even when present locally.
- ``GUANCE_DANKS_NATIVE=1``: require verified native extension and fail closed
  (:class:`DanksV5NativeError`) if missing, tampered, or unsupported.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import threading
from types import ModuleType
from typing import Any

from ..selection import is_reparse_point

NATIVE_MODE_ENV = "GUANCE_DANKS_NATIVE"
NATIVE_DIR_ENV = "GUANCE_DANKS_NATIVE_DIR"
EXTENSION_NAME = "_danks_v5_cpp"
Q15M_EXTENSION_NAME = "_danks_cline_q15m_cpp"
OPTIONAL_V5_EXTENSIONS: tuple[str, ...] = (EXTENSION_NAME, Q15M_EXTENSION_NAME)
EXPECTED_ABI = "cp312-win_amd64"
EXPECTED_SCHEMA_VERSION = "danks_v5_schema_v3"
EXPECTED_SCHEMA_SHA256 = "8a1edd3c6aa144435dceee3e28a4414e0c1fb32c2aa0f40e8ccdb7210d2df133"
EXPECTED_DUAL_NATIVE_SCHEMA_VERSION = "danks_v5_dual_native_v2"
EXPECTED_DUAL_NATIVE_SCHEMA_SHA256 = (
    "91cd08929d04ae03e39cf81e0e1d239b3652909d1e755dea30bfbdfd997a7914"
)
EXPECTED_DUAL_NATIVE_STATE_DIM = 184
EXPECTED_DUAL_NATIVE_ACTION_DIM = 52
EXPECTED_PHYS_V3_STATE_DIM = 48
EXPECTED_PHYS_V3_ACTION_DIM = 28

_REQUIRED_DUAL_NATIVE_EXPORTS: tuple[str, ...] = (
    "batch_encode_tables",
    "batch_step_tables",
    "batch_advance_forced",
    "encode_dual_native_into",
    "encode_dual_native_raw_into",
)

PACKAGE_ROOT = Path(__file__).resolve().parent
VENDOR_MANIFEST_PATH = PACKAGE_ROOT / "vendor" / "vendor_manifest.json"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_AUTO_VALUES = frozenset({"", "auto"})

_LOCK = threading.RLock()
_LOADED_MODULES: dict[tuple[str, str, str], ModuleType] = {}
_VERIFIED_STATS: dict[str, tuple[int, int, str]] = {}
_READY_CACHE: dict[tuple[str, str, str], ModuleType] = {}
_MANIFEST_CACHE: dict[str, dict[str, Any]] | None = None


class DanksV5NativeError(RuntimeError):
    """Fail-closed native loader violation; carries a stable error code."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


def native_mode() -> str:
    """Return normalized mode: ``'0'``, ``'1'``, or ``'auto'``."""
    raw = os.environ.get(NATIVE_MODE_ENV, "").strip().lower()
    if raw in _AUTO_VALUES:
        return "auto"
    if raw in _FALSE_VALUES:
        return "0"
    if raw in _TRUE_VALUES:
        return "1"
    raise DanksV5NativeError(
        "NATIVE_MODE_INVALID",
        f"unsupported {NATIVE_MODE_ENV}={raw!r}; expected auto, 0, or 1",
    )


def abi_supported() -> bool:
    return (
        sys.platform == "win32"
        and sys.version_info[:2] == (3, 12)
        and struct.calcsize("P") == 8
    )


def expected_native_specs() -> dict[str, dict[str, Any]]:
    """Return ``vendor_manifest.json["optional_native_binaries"]`` specs."""
    global _MANIFEST_CACHE
    with _LOCK:
        if _MANIFEST_CACHE is None:
            if not VENDOR_MANIFEST_PATH.is_file():
                _MANIFEST_CACHE = {}
            else:
                manifest = json.loads(VENDOR_MANIFEST_PATH.read_text(encoding="utf-8"))
                raw = manifest.get("optional_native_binaries")
                if not isinstance(raw, dict):
                    _MANIFEST_CACHE = {}
                else:
                    _MANIFEST_CACHE = {
                        str(key): dict(value)
                        for key, value in raw.items()
                        if isinstance(value, dict)
                    }
        return {k: dict(v) for k, v in _MANIFEST_CACHE.items()}


def reset_loader_cache() -> None:
    """Clear manifest, verified-stat, and hot ready-module caches (does not unload OS DLLs)."""
    global _MANIFEST_CACHE
    with _LOCK:
        _MANIFEST_CACHE = None
        _VERIFIED_STATS.clear()
        _READY_CACHE.clear()


def resolve_native_dir() -> Path:
    """Resolve the local directory holding optional verified DanKS native ``.pyd`` binaries.

    Priority:
    1. Explicit ``GUANCE_DANKS_NATIVE_DIR`` environment override;
    2. Frozen package ``<sys._MEIPASS>/danks_runtime/native``;
    3. Source checkout ``<repo_root>/runtime/local/danks_native``.
    """
    override = os.environ.get(NATIVE_DIR_ENV, "").strip()
    if override:
        return Path(override).resolve()
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if isinstance(meipass, str) and meipass:
            return (Path(meipass) / "danks_runtime" / "native").resolve()
    repo_root = PACKAGE_ROOT.parents[3].parent
    return (repo_root / "runtime" / "local" / "danks_native").resolve()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_binary(
    native_dir: Path,
    *,
    ext_name: str = EXTENSION_NAME,
    expected_schema_sha: str | None = EXPECTED_SCHEMA_SHA256,
) -> tuple[Path, str, str, str]:
    """Verify ABI, reparse safety, presence, size, and SHA-256 of one optional DanKS v5 ``.pyd``."""
    if not abi_supported():
        raise DanksV5NativeError(
            "NATIVE_ABI_UNSUPPORTED",
            f"DanKS v5 native extension requires {EXPECTED_ABI} (win32 x64 Python 3.12)",
        )
    spec = expected_native_specs().get(ext_name)
    if not spec:
        raise DanksV5NativeError(
            "NATIVE_MANIFEST_INCOMPLETE",
            f"missing manifest spec for native extension {ext_name}",
        )
    filename = str(spec.get("filename") or "")
    expected_sha = str(spec.get("sha256") or "")
    expected_bytes = int(spec.get("bytes") or 0)
    expected_abi = str(spec.get("abi") or EXPECTED_ABI)
    expected_schema_ver = str(spec.get("schema_version") or "")
    spec_schema_sha = str(spec.get("schema_sha256") or "")

    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or len(expected_sha) != 64
        or expected_bytes <= 0
        or expected_abi != EXPECTED_ABI
        or (expected_schema_sha is not None and spec_schema_sha != expected_schema_sha)
    ):
        raise DanksV5NativeError(
            "NATIVE_MANIFEST_INVALID",
            f"invalid manifest spec for native extension {ext_name}",
        )

    if native_dir.is_symlink() or is_reparse_point(native_dir):
        raise DanksV5NativeError(
            "NATIVE_PATH_INVALID",
            f"native directory must not be a symlink or reparse point: {native_dir}",
        )

    raw_candidate = native_dir / filename
    if raw_candidate.is_symlink() or is_reparse_point(raw_candidate):
        raise DanksV5NativeError(
            "NATIVE_PATH_INVALID",
            f"native extension must not be a symlink or reparse point: {raw_candidate}",
        )
    candidate = raw_candidate.resolve()
    if not candidate.is_file():
        raise DanksV5NativeError(
            "NATIVE_BINARY_MISSING",
            f"native extension not found: {candidate}",
        )
    stat = candidate.stat()
    actual_bytes = stat.st_size
    if actual_bytes != expected_bytes:
        raise DanksV5NativeError(
            "NATIVE_BINARY_SIZE_MISMATCH",
            f"native extension size mismatch for {filename}: {actual_bytes} != {expected_bytes}",
        )

    cand_key = str(candidate)
    cached_stat = _VERIFIED_STATS.get(cand_key)
    if (
        cached_stat is not None
        and cached_stat[0] == actual_bytes
        and cached_stat[1] == stat.st_mtime_ns
        and cached_stat[2] == expected_sha
    ):
        actual_sha = cached_stat[2]
    else:
        actual_sha = _sha256_file(candidate)
        if actual_sha != expected_sha:
            _VERIFIED_STATS.pop(cand_key, None)
            raise DanksV5NativeError(
                "NATIVE_BINARY_HASH_MISMATCH",
                f"native extension SHA-256 mismatch for {filename}",
            )
        _VERIFIED_STATS[cand_key] = (actual_bytes, stat.st_mtime_ns, actual_sha)

    return candidate, expected_sha, expected_schema_ver or EXPECTED_SCHEMA_VERSION, spec_schema_sha


def _load_pyd_isolated(
    ext_name: str,
    path: Path,
    expected_sha: str,
    expected_schema_ver: str,
    expected_schema_sha: str,
) -> ModuleType:
    """Load a verified native ``.pyd`` without polluting ``sys.modules`` and verify its contract."""
    cache_key = (ext_name, str(path), expected_sha)
    with _LOCK:
        cached = _LOADED_MODULES.get(cache_key)
        if cached is not None:
            return cached
        spec = importlib.util.spec_from_file_location(ext_name, str(path))
        if spec is None or spec.loader is None:
            raise DanksV5NativeError(
                "NATIVE_LOAD_FAILED",
                f"cannot create import spec for {path.name}",
            )
        previous = sys.modules.get(ext_name)
        try:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as exc:
            raise DanksV5NativeError(
                "NATIVE_LOAD_FAILED",
                f"failed to load native extension {path.name}: {exc}",
            ) from exc
        finally:
            if previous is None:
                sys.modules.pop(ext_name, None)
            else:
                sys.modules[ext_name] = previous

        if ext_name == EXTENSION_NAME:
            cpp_ver = getattr(module, "SCHEMA_VERSION", None)
            cpp_sha = getattr(module, "SCHEMA_SHA256", None)
            if cpp_ver != expected_schema_ver or cpp_sha != expected_schema_sha:
                raise DanksV5NativeError(
                    "NATIVE_SCHEMA_MISMATCH",
                    f"native extension schema mismatch: ({cpp_ver!r}, {cpp_sha!r}) != "
                    f"({expected_schema_ver!r}, {expected_schema_sha!r})",
                )
            if not hasattr(module, "FastTable"):
                raise DanksV5NativeError(
                    "NATIVE_SCHEMA_MISMATCH",
                    f"native extension {path.name} missing FastTable export",
                )
        elif ext_name == Q15M_EXTENSION_NAME:
            s_dim = getattr(module, "PHYS_V3_STATE_DIM", None)
            a_dim = getattr(module, "PHYS_V3_ACTION_DIM", None)
            if s_dim != EXPECTED_PHYS_V3_STATE_DIM or a_dim != EXPECTED_PHYS_V3_ACTION_DIM:
                raise DanksV5NativeError(
                    "NATIVE_SCHEMA_MISMATCH",
                    f"q15m native dims mismatch: ({s_dim!r}, {a_dim!r}) != "
                    f"({EXPECTED_PHYS_V3_STATE_DIM}, {EXPECTED_PHYS_V3_ACTION_DIM})",
                )
            if not callable(getattr(module, "encode_phys_v3_raw_into", None)):
                raise DanksV5NativeError(
                    "NATIVE_SCHEMA_MISMATCH",
                    f"native extension {path.name} missing encode_phys_v3_raw_into export",
                )
        _LOADED_MODULES[cache_key] = module
        return module


def verify_dual_native_extension(module: ModuleType) -> None:
    """Verify ``_danks_v5_cpp`` exposes the DualNative v2 schema & S1 batch/raw exports."""
    dn_ver = getattr(module, "DUAL_NATIVE_SCHEMA_VERSION", None)
    dn_sha = getattr(module, "DUAL_NATIVE_SCHEMA_SHA256", None)
    dn_sd = getattr(module, "DUAL_NATIVE_STATE_DIM", None)
    dn_ad = getattr(module, "DUAL_NATIVE_ACTION_DIM", None)
    if (
        dn_ver != EXPECTED_DUAL_NATIVE_SCHEMA_VERSION
        or dn_sha != EXPECTED_DUAL_NATIVE_SCHEMA_SHA256
        or dn_sd != EXPECTED_DUAL_NATIVE_STATE_DIM
        or dn_ad != EXPECTED_DUAL_NATIVE_ACTION_DIM
    ):
        raise DanksV5NativeError(
            "NATIVE_SCHEMA_MISMATCH",
            f"DualNative C++20 schema mismatch: ({dn_ver!r}, {dn_sha!r}, {dn_sd!r}, {dn_ad!r})",
        )
    missing = [name for name in _REQUIRED_DUAL_NATIVE_EXPORTS if not callable(getattr(module, name, None))]
    if missing:
        raise DanksV5NativeError(
            "NATIVE_SCHEMA_MISMATCH",
            f"_danks_v5_cpp missing DualNative/S1 exports: {missing}",
        )


def _load_optional_extension(
    ext_name: str,
    *,
    expected_schema_sha: str | None,
) -> ModuleType | None:
    mode = native_mode()
    if mode == "0":
        return None
    raw_dir = os.environ.get(NATIVE_DIR_ENV, "").strip()
    ready_key = (ext_name, mode, raw_dir)
    cached_ready = _READY_CACHE.get(ready_key)
    if cached_ready is not None:
        return cached_ready
    with _LOCK:
        cached_ready = _READY_CACHE.get(ready_key)
        if cached_ready is not None:
            return cached_ready
        native_dir = resolve_native_dir()
        try:
            path, digest, exp_ver, exp_sha = _verify_binary(
                native_dir,
                ext_name=ext_name,
                expected_schema_sha=expected_schema_sha,
            )
            loaded = _load_pyd_isolated(ext_name, path, digest, exp_ver, exp_sha)
            _READY_CACHE[ready_key] = loaded
            return loaded
        except DanksV5NativeError:
            if mode == "1":
                raise
            return None


def load_native_extension() -> ModuleType | None:
    """Return the verified ``_danks_v5_cpp`` module or ``None`` according to ``GUANCE_DANKS_NATIVE``."""
    return _load_optional_extension(EXTENSION_NAME, expected_schema_sha=EXPECTED_SCHEMA_SHA256)


def load_q15m_native_extension() -> ModuleType | None:
    """Return the verified ``_danks_cline_q15m_cpp`` module or ``None`` per ``GUANCE_DANKS_NATIVE``."""
    return _load_optional_extension(Q15M_EXTENSION_NAME, expected_schema_sha=None)


def _single_native_status(ext_name: str, *, expected_schema_sha: str | None) -> dict[str, Any]:
    try:
        mode = native_mode()
    except DanksV5NativeError as exc:
        return {"mode": "invalid", "active": False, "reason": exc.code}
    if mode == "0":
        return {"mode": "0", "active": False, "reason": "disabled_by_env"}
    native_dir = resolve_native_dir()
    try:
        _verify_binary(native_dir, ext_name=ext_name, expected_schema_sha=expected_schema_sha)
    except DanksV5NativeError as exc:
        return {"mode": mode, "active": False, "reason": exc.code}
    return {"mode": mode, "active": True, "reason": "verified"}


def native_status() -> dict[str, Any]:
    """Return bounded, secret-free diagnostic status of the optional v5 native backend."""
    return _single_native_status(EXTENSION_NAME, expected_schema_sha=EXPECTED_SCHEMA_SHA256)


def q15m_native_status() -> dict[str, Any]:
    """Return bounded, secret-free diagnostic status of the optional q15m phys_v3 native backend."""
    return _single_native_status(Q15M_EXTENSION_NAME, expected_schema_sha=None)


__all__ = [
    "EXPECTED_ABI",
    "EXPECTED_DUAL_NATIVE_ACTION_DIM",
    "EXPECTED_DUAL_NATIVE_SCHEMA_SHA256",
    "EXPECTED_DUAL_NATIVE_SCHEMA_VERSION",
    "EXPECTED_DUAL_NATIVE_STATE_DIM",
    "EXPECTED_PHYS_V3_ACTION_DIM",
    "EXPECTED_PHYS_V3_STATE_DIM",
    "EXPECTED_SCHEMA_SHA256",
    "EXPECTED_SCHEMA_VERSION",
    "EXTENSION_NAME",
    "NATIVE_DIR_ENV",
    "NATIVE_MODE_ENV",
    "OPTIONAL_V5_EXTENSIONS",
    "Q15M_EXTENSION_NAME",
    "DanksV5NativeError",
    "abi_supported",
    "expected_native_specs",
    "load_native_extension",
    "load_q15m_native_extension",
    "native_mode",
    "native_status",
    "q15m_native_status",
    "reset_loader_cache",
    "resolve_native_dir",
    "verify_dual_native_extension",
]
