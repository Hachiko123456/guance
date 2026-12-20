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
EXPECTED_ABI = "cp312-win_amd64"
EXPECTED_SCHEMA_VERSION = "danks_v5_schema_v3"
EXPECTED_SCHEMA_SHA256 = "8a1edd3c6aa144435dceee3e28a4414e0c1fb32c2aa0f40e8ccdb7210d2df133"

PACKAGE_ROOT = Path(__file__).resolve().parent
VENDOR_MANIFEST_PATH = PACKAGE_ROOT / "vendor" / "vendor_manifest.json"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_AUTO_VALUES = frozenset({"", "auto"})

_LOCK = threading.RLock()
_LOADED_MODULES: dict[tuple[str, str], ModuleType] = {}
_VERIFIED_STATS: dict[str, tuple[int, int, str]] = {}
_READY_CACHE: dict[tuple[str, str], ModuleType] = {}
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


def _verify_binary(native_dir: Path) -> tuple[Path, str, str, str]:
    """Verify ABI, reparse safety, presence, size, and SHA-256 of ``_danks_v5_cpp``."""
    if not abi_supported():
        raise DanksV5NativeError(
            "NATIVE_ABI_UNSUPPORTED",
            f"DanKS v5 native extension requires {EXPECTED_ABI} (win32 x64 Python 3.12)",
        )
    spec = expected_native_specs().get(EXTENSION_NAME)
    if not spec:
        raise DanksV5NativeError(
            "NATIVE_MANIFEST_INCOMPLETE",
            f"missing manifest spec for native extension {EXTENSION_NAME}",
        )
    filename = str(spec.get("filename") or "")
    expected_sha = str(spec.get("sha256") or "")
    expected_bytes = int(spec.get("bytes") or 0)
    expected_abi = str(spec.get("abi") or EXPECTED_ABI)
    expected_schema_ver = str(spec.get("schema_version") or EXPECTED_SCHEMA_VERSION)
    expected_schema_sha = str(spec.get("schema_sha256") or EXPECTED_SCHEMA_SHA256)

    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or len(expected_sha) != 64
        or expected_bytes <= 0
        or expected_abi != EXPECTED_ABI
        or expected_schema_sha != EXPECTED_SCHEMA_SHA256
    ):
        raise DanksV5NativeError(
            "NATIVE_MANIFEST_INVALID",
            f"invalid manifest spec for native extension {EXTENSION_NAME}",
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

    return candidate, expected_sha, expected_schema_ver, expected_schema_sha


def _load_pyd_isolated(
    path: Path,
    expected_sha: str,
    expected_schema_ver: str,
    expected_schema_sha: str,
) -> ModuleType:
    """Load verified ``_danks_v5_cpp`` without polluting ``sys.modules`` and verify exported schema."""
    cache_key = (str(path), expected_sha)
    with _LOCK:
        cached = _LOADED_MODULES.get(cache_key)
        if cached is not None:
            return cached
        spec = importlib.util.spec_from_file_location(EXTENSION_NAME, str(path))
        if spec is None or spec.loader is None:
            raise DanksV5NativeError(
                "NATIVE_LOAD_FAILED",
                f"cannot create import spec for {path.name}",
            )
        previous = sys.modules.get(EXTENSION_NAME)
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
                sys.modules.pop(EXTENSION_NAME, None)
            else:
                sys.modules[EXTENSION_NAME] = previous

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
        _LOADED_MODULES[cache_key] = module
        return module


def load_native_extension() -> ModuleType | None:
    """Return the verified ``_danks_v5_cpp`` module or ``None`` according to ``GUANCE_DANKS_NATIVE``."""
    mode = native_mode()
    if mode == "0":
        return None
    raw_dir = os.environ.get(NATIVE_DIR_ENV, "").strip()
    ready_key = (mode, raw_dir)
    cached_ready = _READY_CACHE.get(ready_key)
    if cached_ready is not None:
        return cached_ready
    with _LOCK:
        cached_ready = _READY_CACHE.get(ready_key)
        if cached_ready is not None:
            return cached_ready
        native_dir = resolve_native_dir()
        try:
            path, digest, exp_ver, exp_sha = _verify_binary(native_dir)
            loaded = _load_pyd_isolated(path, digest, exp_ver, exp_sha)
            _READY_CACHE[ready_key] = loaded
            return loaded
        except DanksV5NativeError:
            if mode == "1":
                raise
            return None


def native_status() -> dict[str, Any]:
    """Return bounded, secret-free diagnostic status of the optional v5 native backend."""
    try:
        mode = native_mode()
    except DanksV5NativeError as exc:
        return {"mode": "invalid", "active": False, "reason": exc.code}
    if mode == "0":
        return {"mode": "0", "active": False, "reason": "disabled_by_env"}
    native_dir = resolve_native_dir()
    try:
        _verify_binary(native_dir)
    except DanksV5NativeError as exc:
        return {"mode": mode, "active": False, "reason": exc.code}
    return {"mode": mode, "active": True, "reason": "verified"}


__all__ = [
    "EXPECTED_ABI",
    "EXPECTED_SCHEMA_SHA256",
    "EXPECTED_SCHEMA_VERSION",
    "EXTENSION_NAME",
    "NATIVE_DIR_ENV",
    "NATIVE_MODE_ENV",
    "DanksV5NativeError",
    "abi_supported",
    "expected_native_specs",
    "load_native_extension",
    "native_mode",
    "native_status",
    "reset_loader_cache",
    "resolve_native_dir",
]
