"""Verified optional loader for local DanKS V3 C++ retrieval extensions (B1).

Guance keeps the Git source tree strictly pure Python (zero ``.pyd`` binaries
tracked in source control).  When verified ``cp312-win_amd64`` extensions are
prepared in the local runtime directory (or supplied via
``GUANCE_DANKS_NATIVE_DIR`` / a frozen package's ``danks_runtime/native``),
this loader verifies ABI, byte size, and exact SHA-256 against
``vendor/vendor_manifest.json["optional_native_binaries"]`` for BOTH extensions
atomically before calling ``LoadLibrary`` via ``importlib``.

Controls:
- ``GUANCE_DANKS_NATIVE=auto`` (default): use native when both binaries exist
  and pass ABI + SHA-256 verification; otherwise fall back cleanly to pure
  Python.
- ``GUANCE_DANKS_NATIVE=0``: force pure Python even if local binaries exist
  (inherited by Windows ``spawn`` workers).
- ``GUANCE_DANKS_NATIVE=1``: require native acceleration and fail closed
  (``DanksV3NativeError``) if binaries are missing, tampered, or unsupported.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import struct
import sys
import threading
from types import ModuleType
from typing import Any

from .source_identity import PACKAGE_ROOT, load_manifest

NATIVE_MODE_ENV = "GUANCE_DANKS_NATIVE"
NATIVE_DIR_ENV = "GUANCE_DANKS_NATIVE_DIR"
REQUIRED_EXTENSIONS = ("danks_cover", "danks_actor_core")
EXPECTED_ABI = "cp312-win_amd64"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_AUTO_VALUES = frozenset({"", "auto"})

_LOCK = threading.RLock()
_LOADED_MODULES: dict[tuple[str, str, str], ModuleType] = {}
_VERIFIED_STATS: dict[str, tuple[int, int, str]] = {}
_READY_CACHE: dict[tuple[str, str], dict[str, ModuleType]] = {}
_MANIFEST_CACHE: dict[str, dict[str, Any]] | None = None


class DanksV3NativeError(RuntimeError):
    """Fail-closed native loader violation; carries a stable code."""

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
    raise DanksV3NativeError(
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
    """Return the manifest's ``optional_native_binaries`` specs."""
    global _MANIFEST_CACHE
    with _LOCK:
        if _MANIFEST_CACHE is None:
            manifest = load_manifest()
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
    """Resolve the local directory that may hold optional verified ``.pyd``s.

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


def _verify_all_binaries(native_dir: Path) -> dict[str, tuple[Path, str]]:
    """Verify ABI, presence, size, and SHA-256 of every required binary."""
    if not abi_supported():
        raise DanksV3NativeError(
            "NATIVE_ABI_UNSUPPORTED",
            f"DanKS native kernels require {EXPECTED_ABI} (win32 x64 Python 3.12)",
        )
    specs = expected_native_specs()
    verified: dict[str, tuple[Path, str]] = {}
    for ext_name in REQUIRED_EXTENSIONS:
        spec = specs.get(ext_name)
        if not spec:
            raise DanksV3NativeError(
                "NATIVE_MANIFEST_INCOMPLETE",
                f"missing manifest spec for native extension {ext_name}",
            )
        filename = str(spec.get("filename") or "")
        expected_sha = str(spec.get("sha256") or "")
        expected_bytes = int(spec.get("bytes") or 0)
        if not filename or len(expected_sha) != 64 or expected_bytes <= 0:
            raise DanksV3NativeError(
                "NATIVE_MANIFEST_INVALID",
                f"invalid manifest spec for native extension {ext_name}",
            )
        candidate = (native_dir / filename).resolve()
        if not candidate.is_file():
            raise DanksV3NativeError(
                "NATIVE_BINARY_MISSING",
                f"native extension not found: {candidate}",
            )
        stat = candidate.stat()
        actual_bytes = stat.st_size
        if actual_bytes != expected_bytes:
            raise DanksV3NativeError(
                "NATIVE_BINARY_SIZE_MISMATCH",
                f"native extension size mismatch for {filename}: "
                f"{actual_bytes} != {expected_bytes}",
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
                raise DanksV3NativeError(
                    "NATIVE_BINARY_HASH_MISMATCH",
                    f"native extension SHA-256 mismatch for {filename}",
                )
            _VERIFIED_STATS[cand_key] = (actual_bytes, stat.st_mtime_ns, actual_sha)
        verified[ext_name] = (candidate, expected_sha)
    return verified


def _load_pyd_isolated(ext_name: str, path: Path, expected_sha: str) -> ModuleType:
    """Load one verified ``.pyd`` using its exact PyInit name without polluting sys.modules."""
    cache_key = (ext_name, str(path), expected_sha)
    with _LOCK:
        cached = _LOADED_MODULES.get(cache_key)
        if cached is not None:
            return cached
        spec = importlib.util.spec_from_file_location(ext_name, str(path))
        if spec is None or spec.loader is None:
            raise DanksV3NativeError(
                "NATIVE_LOAD_FAILED",
                f"cannot create import spec for {path.name}",
            )
        previous = sys.modules.get(ext_name)
        try:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except Exception as exc:
            raise DanksV3NativeError(
                "NATIVE_LOAD_FAILED",
                f"failed to load native extension {path.name}: {exc}",
            ) from exc
        finally:
            if previous is None:
                sys.modules.pop(ext_name, None)
            else:
                sys.modules[ext_name] = previous
        _LOADED_MODULES[cache_key] = module
        return module


def load_native_extension(ext_name: str) -> ModuleType | None:
    """Return the verified native module or ``None`` according to ``GUANCE_DANKS_NATIVE``.

    Both required extensions are verified atomically so half-native states never
    occur.  Under ``GUANCE_DANKS_NATIVE=1``, any missing/corrupt/unsupported
    binary raises :class:`DanksV3NativeError`.
    """
    if ext_name not in REQUIRED_EXTENSIONS:
        raise DanksV3NativeError(
            "NATIVE_EXTENSION_UNKNOWN", f"unknown native extension: {ext_name}"
        )
    mode = native_mode()
    if mode == "0":
        return None
    raw_dir = os.environ.get(NATIVE_DIR_ENV, "").strip()
    ready_key = (mode, raw_dir)
    cached_ready = _READY_CACHE.get(ready_key)
    if cached_ready is not None:
        return cached_ready[ext_name]
    with _LOCK:
        cached_ready = _READY_CACHE.get(ready_key)
        if cached_ready is not None:
            return cached_ready[ext_name]
        native_dir = resolve_native_dir()
        try:
            verified = _verify_all_binaries(native_dir)
            # Load both extensions atomically so partial load failures never split
            # cover vs actor_core across native/python.
            loaded: dict[str, ModuleType] = {}
            for name in REQUIRED_EXTENSIONS:
                path, digest = verified[name]
                loaded[name] = _load_pyd_isolated(name, path, digest)
            _READY_CACHE[ready_key] = loaded
            return loaded[ext_name]
        except DanksV3NativeError:
            if mode == "1":
                raise
            return None


def ensure_native_ready() -> str:
    """Probe/initialize native status for advisor load; returns ``'native'`` or ``'python'``."""
    mode = native_mode()
    if mode == "0":
        return "python"
    cover = load_native_extension("danks_cover")
    actor = load_native_extension("danks_actor_core")
    if cover is not None and actor is not None:
        return "native"
    if mode == "1":
        raise DanksV3NativeError(
            "NATIVE_UNAVAILABLE", "forced native mode could not initialize extensions"
        )
    return "python"


def native_status() -> dict[str, Any]:
    """Return bounded, secret-free diagnostic status of the optional native backend."""
    try:
        mode = native_mode()
    except DanksV3NativeError as exc:
        return {"mode": "invalid", "active": False, "reason": exc.code}
    if mode == "0":
        return {"mode": "0", "active": False, "reason": "disabled_by_env"}
    native_dir = resolve_native_dir()
    try:
        _verify_all_binaries(native_dir)
    except DanksV3NativeError as exc:
        return {"mode": mode, "active": False, "reason": exc.code}
    return {"mode": mode, "active": True, "reason": "verified"}
