"""Local storage lifecycle governance, startup quota maintenance, and manual pruning.

Safety invariants:
1. Hard Protected Set — NEVER modified or deleted by automatic or manual cleanup:
   - ``data/`` (including ``guance.db``, ``-wal``, ``-shm``, backups) and any
     top-level ``*.db*`` / ``*.sqlite*`` / ``win_stats.json*`` files;
   - ``replays/``, ``training_data/``, ``hand-cases/``, ``config/`` (including
     ``config/mitmproxy/`` CA private keys and JSON configs), ``exports/``;
   - Any symbolic link or Windows reparse point (checked via ``is_symlink()``
     and ``is_reparse_point()`` to prevent directory escape);
   - Currently active log files (``logs/guance.jsonl`` and any caller-bound log),
     current active ``session_id`` / capture folder, or any capture modified
     within the last 15 minutes (``900s``);
   - Model bundles: ALWAYS keeps both (a) the active selected model directory
     (from ``active_model.json`` and controller runtime state) AND (b) at least
     1 newest runnable fallback model directory besides active (if total local
     runnable models ``<= 2``, ``reclaimable_models_bytes == 0`` and 0 models
     are deleted).
2. Startup silent maintenance (``run_startup_maintenance``) NEVER touches
   ``model_hub_repos`` or any model bundles; it performs gentle age/size quota
   rotation only on inactive ``debug/captures`` (> 7 days or > 128 MiB),
   non-active rolled historical logs (> 32 MiB), ``diagnostics/autoplay_incidents``
   (> 14 days or > 32 MiB), and ``.hub_staging`` entries older than 24 hours.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
import importlib.util
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any

from guance.infrastructure.model.catalog import ModelCatalog, bundle_updated_timestamp
from guance.infrastructure.model.selection import is_reparse_point

MIB = 1024 * 1024
ACTIVE_CAPTURE_GRACE_SECONDS = 15 * 60.0  # 15 minutes
STAGING_EXPIRE_SECONDS = 24 * 3600.0  # 24 hours
STARTUP_CAPTURE_MAX_AGE_SECONDS = 7 * 86400.0  # 7 days
STARTUP_CAPTURE_QUOTA_BYTES = 128 * MIB  # 128 MiB
STARTUP_LOGS_QUOTA_BYTES = 32 * MIB  # 32 MiB
INCIDENTS_MAX_AGE_SECONDS = 14 * 86400.0  # 14 days
INCIDENTS_QUOTA_BYTES = 32 * MIB  # 32 MiB

HARD_PROTECTED_TOP_DIRS: frozenset[str] = frozenset({
    "data",
    "replays",
    "training_data",
    "hand-cases",
    "config",
    "exports",
})
_PROTECTED_TOP_FILE_PREFIXES: tuple[str, ...] = (
    "guance.db",
    "rematch.sqlite",
    "win_stats.json",
)
_PROTECTED_TOP_FILE_SUFFIXES: tuple[str, ...] = (
    ".db",
    ".db-wal",
    ".db-shm",
    ".sqlite",
    ".sqlite-wal",
    ".sqlite-shm",
    ".sqlite3",
)
_DEFAULT_ACTIVE_LOG_NAMES: frozenset[str] = frozenset({
    "guance.jsonl",
})


def format_storage_bytes(num_bytes: int | float | None) -> str:
    """Format byte count into human-readable units (B / KB / MB / GB)."""
    val = max(0, int(num_bytes or 0))
    if val < 1024:
        return f"{val} B"
    if val < MIB:
        return f"{val / 1024.0:.1f} KB"
    gib = 1024 * MIB
    if val < gib:
        return f"{val / float(MIB):.1f} MB"
    return f"{val / float(gib):.2f} GB"


def _is_link_or_reparse(path: Path) -> bool:
    try:
        return bool(path.is_symlink() or is_reparse_point(path))
    except OSError:
        return True


def _tree_contains_link_or_reparse(root: Path) -> bool:
    """Return True if ``root`` or any descendant is a symlink / Windows reparse point."""
    if _is_link_or_reparse(root):
        return True
    try:
        if not root.is_dir():
            return False
    except OSError:
        return True
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    p = Path(entry.path)
                    if _is_link_or_reparse(p):
                        return True
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(p)
                    except OSError:
                        return True
        except OSError:
            return True
    return False


def _safe_path_stats(target: Path) -> tuple[int, float]:
    """Return ``(total_bytes, latest_mtime)`` without following symlinks or reparse points."""
    if _is_link_or_reparse(target):
        return (0, 0.0)
    try:
        st = target.lstat()
    except OSError:
        return (0, 0.0)
    try:
        is_dir = target.is_dir()
    except OSError:
        return (0, 0.0)
    if not is_dir:
        return (max(0, int(st.st_size)), float(st.st_mtime))

    total_bytes = 0
    latest_mtime = float(st.st_mtime)
    stack = [target]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    p = Path(entry.path)
                    if _is_link_or_reparse(p):
                        continue
                    try:
                        est = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if float(est.st_mtime) > latest_mtime:
                        latest_mtime = float(est.st_mtime)
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(p)
                        elif entry.is_file(follow_symlinks=False):
                            total_bytes += max(0, int(est.st_size))
                    except OSError:
                        continue
        except OSError:
            continue
    return (total_bytes, latest_mtime)


def _is_top_protected_file(name: str) -> bool:
    lowered = name.lower()
    if any(lowered.startswith(prefix) for prefix in _PROTECTED_TOP_FILE_PREFIXES):
        return True
    return any(lowered.endswith(suffix) for suffix in _PROTECTED_TOP_FILE_SUFFIXES)


def _is_backend_runnable(backend: str | None) -> bool:
    if backend == "torch":
        try:
            return importlib.util.find_spec("torch") is not None
        except (ImportError, ValueError):
            return False
    if backend == "onnx":
        try:
            return importlib.util.find_spec("onnxruntime") is not None
        except (ImportError, ValueError):
            return False
    return True


def _safe_delete_path(target: Path, *, boundary_root: Path) -> int:
    """Safely remove a non-reparse file or directory strictly inside ``boundary_root``."""
    if _tree_contains_link_or_reparse(target):
        return 0
    try:
        resolved_root = boundary_root.resolve()
        resolved_target = target.resolve()
    except OSError:
        return 0
    if resolved_target == resolved_root or resolved_root not in resolved_target.parents:
        return 0
    rel_parts = resolved_target.relative_to(resolved_root).parts
    if not rel_parts or rel_parts[0].lower() in HARD_PROTECTED_TOP_DIRS:
        return 0
    if len(rel_parts) == 1 and _is_top_protected_file(rel_parts[0]):
        return 0

    size_before, _ = _safe_path_stats(target)
    try:
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        else:
            return 0
    except OSError:
        size_after, _ = _safe_path_stats(target)
        return max(0, size_before - size_after)
    return size_before


def _resolve_paths(
    data_dir: Path | str,
    *,
    models_dir: Path | str | None = None,
    catalog_dir: Path | str | None = None,
    active_model_file: Path | str | None = None,
    logs_dir: Path | str | None = None,
) -> dict[str, Path]:
    base = Path(data_dir)
    m_dir = Path(models_dir) if models_dir is not None else (base / "models")
    c_dir = Path(catalog_dir) if catalog_dir is not None else (m_dir / "catalog")
    a_file = Path(active_model_file) if active_model_file is not None else (m_dir / "active_model.json")
    l_dir = Path(logs_dir) if logs_dir is not None else (base / "logs")
    return {
        "data_dir": base,
        "models_dir": m_dir,
        "catalog_dir": c_dir,
        "active_model_file": a_file,
        "logs_dir": l_dir,
    }


def _read_raw_active_selection_Hints(active_model_file: Path) -> tuple[set[str], set[str], bool]:
    """Read model_id and directory hints from active_model.json without failing open."""
    model_ids: set[str] = set()
    dir_names: set[str] = set()
    file_corrupt = False
    if not active_model_file.exists():
        return (model_ids, dir_names, False)
    if _is_link_or_reparse(active_model_file):
        return (model_ids, dir_names, True)
    try:
        doc = json.loads(active_model_file.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping):
            return (model_ids, dir_names, True)
        mid = str(doc.get("model_id") or "").strip()
        bundle = str(doc.get("bundle") or doc.get("directory") or "").strip()
        raw_path = str(doc.get("path") or "").strip()
        if mid:
            model_ids.add(mid)
            dir_names.add(mid)
        if bundle:
            dir_names.add(Path(bundle).name)
        if raw_path:
            dir_names.add(Path(raw_path).name)
    except (OSError, ValueError):
        file_corrupt = True
    return (model_ids, dir_names, file_corrupt)


def _plan_model_retention(
    paths: Mapping[str, Path],
    *,
    catalog: ModelCatalog | None = None,
    extra_protected_model_ids: Iterable[str] = (),
    extra_protected_dirs: Iterable[Path | str] = (),
    backend_checker: Callable[[str | None], bool] = _is_backend_runnable,
) -> dict[str, Any]:
    """Classify catalog bundles into kept (active + >=1 fallback) vs retired."""
    catalog_dir = paths["catalog_dir"]
    models_dir = paths["models_dir"]
    active_file = paths["active_model_file"]

    if not catalog_dir.is_dir() or _is_link_or_reparse(catalog_dir):
        return {
            "kept_dirs": [],
            "kept_labels": [],
            "kept_bytes": 0,
            "retired": [],
            "reclaimable_bytes": 0,
            "runnable_count": 0,
        }

    cat = catalog or ModelCatalog(catalog_dir, active_file, root=models_dir)
    hint_ids, hint_dirs, active_corrupt = _read_raw_active_selection_Hints(active_file)
    for mid in extra_protected_model_ids:
        clean = str(mid or "").strip()
        if clean:
            hint_ids.add(clean)
            hint_dirs.add(clean)
    for d in extra_protected_dirs:
        if d:
            p = Path(d)
            if p.name:
                hint_dirs.add(p.name)

    try:
        active_doc = cat.load_active()
    except Exception:
        active_doc = None
        if active_file.exists():
            active_corrupt = True
    if active_doc is not None:
        if getattr(active_doc, "model_id", None):
            hint_ids.add(str(active_doc.model_id))
        if getattr(active_doc, "bundle", None):
            hint_dirs.add(str(active_doc.bundle))
        if getattr(active_doc, "path", None):
            hint_dirs.add(Path(str(active_doc.path)).name)

    try:
        scan = cat.scan()
        ordered_entries = list(cat.order_newest_first(scan.entries))
    except Exception:
        # Fail closed on any catalog scan error: never delete any model directory.
        all_dirs = [
            p for p in sorted(catalog_dir.iterdir(), key=lambda x: x.name)
            if not p.name.startswith(".") and p.is_dir() and not _is_link_or_reparse(p)
        ]
        kept_bytes = sum(_safe_path_stats(p)[0] for p in all_dirs)
        return {
            "kept_dirs": all_dirs,
            "kept_labels": [p.name for p in all_dirs],
            "kept_bytes": kept_bytes,
            "retired": [],
            "reclaimable_bytes": 0,
            "runnable_count": len(all_dirs),
        }

    runnable_entries = [e for e in ordered_entries if backend_checker(e.backend)]
    entry_by_dir = {e.directory: e for e in ordered_entries}

    non_dot_dirs = [
        p
        for p in sorted(catalog_dir.iterdir(), key=lambda x: x.name)
        if not p.name.startswith(".") and p.is_dir() and not _is_link_or_reparse(p)
    ]

    # Fail-closed guard: if active_model.json is unreadable/corrupt OR local runnable
    # models <= 2, keep all model directories and report 0 reclaimable model bytes.
    if active_corrupt or len(runnable_entries) <= 2:
        kept_bytes = sum(_safe_path_stats(p)[0] for p in non_dot_dirs)
        kept_labels = [
            entry_by_dir[p.name].model_id if p.name in entry_by_dir else p.name
            for p in non_dot_dirs
        ]
        return {
            "kept_dirs": non_dot_dirs,
            "kept_labels": kept_labels,
            "kept_bytes": kept_bytes,
            "retired": [],
            "reclaimable_bytes": 0,
            "runnable_count": len(runnable_entries),
        }

    protected_dir_names: set[str] = set()
    # 1. Protect active model(s)
    for entry in ordered_entries:
        if entry.model_id in hint_ids or entry.directory in hint_dirs:
            protected_dir_names.add(entry.directory)
    for p in non_dot_dirs:
        if p.name in hint_dirs:
            protected_dir_names.add(p.name)

    # 2. Protect at least 1 newest runnable fallback model besides active, AND ensure
    #    at least 2 runnable models total remain protected.
    fallback_added = 0
    kept_runnable_count = sum(
        1 for e in runnable_entries if e.directory in protected_dir_names
    )
    for entry in runnable_entries:
        if entry.directory in protected_dir_names:
            continue
        if fallback_added < 1 or kept_runnable_count < 2:
            protected_dir_names.add(entry.directory)
            fallback_added += 1
            kept_runnable_count += 1
        if fallback_added >= 1 and kept_runnable_count >= 2:
            break

    # 3. Protect any unrecognized/non-catalog directories that contain symlinks/reparse
    #    points; only retire verified catalog entries (or broken non-active dirs? No: keep
    #    broken dirs out of silent deletion unless they are valid catalog entries, or wait:
    #    all catalog bundles under catalog_dir with manifest.json are retired candidates).
    kept_dirs: list[Path] = []
    kept_labels: list[str] = []
    kept_bytes = 0
    retired_items: list[dict[str, Any]] = []
    reclaimable_bytes = 0

    for p in non_dot_dirs:
        size_b, _ = _safe_path_stats(p)
        entry = entry_by_dir.get(p.name)
        if p.name in protected_dir_names or _tree_contains_link_or_reparse(p) or entry is None:
            kept_dirs.append(p)
            kept_labels.append(entry.model_id if entry is not None else p.name)
            kept_bytes += size_b
        else:
            ts = bundle_updated_timestamp(p)
            retired_items.append({
                "model_id": entry.model_id,
                "directory": p.name,
                "path": p,
                "bytes": size_b,
                "size_text": format_storage_bytes(size_b),
                "updated_ts": ts,
            })
            reclaimable_bytes += size_b

    retired_items.sort(key=lambda item: (float(item["updated_ts"]), str(item["directory"])))
    return {
        "kept_dirs": kept_dirs,
        "kept_labels": kept_labels,
        "kept_bytes": kept_bytes,
        "retired": retired_items,
        "reclaimable_bytes": reclaimable_bytes,
        "runnable_count": len(runnable_entries),
    }


def _collect_inactive_captures(
    data_dir: Path,
    *,
    now: float,
    active_session_id: str = "",
    active_capture_dir: Path | None = None,
    grace_seconds: float = ACTIVE_CAPTURE_GRACE_SECONDS,
) -> list[tuple[Path, int, float]]:
    """Return ``(path, size_bytes, latest_mtime)`` for inactive capture entries oldest-first."""
    captures_root = data_dir / "debug" / "captures"
    if not captures_root.is_dir() or _is_link_or_reparse(captures_root):
        return []
    clean_sid = str(active_session_id or "").strip()
    active_resolved: Path | None = None
    if active_capture_dir is not None:
        try:
            active_resolved = Path(active_capture_dir).resolve()
        except OSError:
            active_resolved = None

    candidates: list[tuple[Path, int, float]] = []
    try:
        children = list(captures_root.iterdir())
    except OSError:
        return []
    for child in children:
        if _tree_contains_link_or_reparse(child):
            continue
        if clean_sid and (child.name == clean_sid or child.name.startswith(f"{clean_sid}_") or f"_{clean_sid}" in child.name or clean_sid in child.name):
            continue
        if active_resolved is not None:
            try:
                if child.resolve() == active_resolved:
                    continue
            except OSError:
                continue
        size_b, latest_mtime = _safe_path_stats(child)
        if (now - latest_mtime) < max(0.0, float(grace_seconds)):
            continue
        candidates.append((child, size_b, latest_mtime))
    candidates.sort(key=lambda item: (item[2], item[0].name))
    return candidates


def _collect_expired_hub_staging(
    paths: Mapping[str, Path],
    *,
    now: float,
    max_age_seconds: float = STAGING_EXPIRE_SECONDS,
) -> list[tuple[Path, int, float]]:
    out: list[tuple[Path, int, float]] = []
    seen: set[Path] = set()
    for base in (paths["catalog_dir"], paths["models_dir"]):
        staging_root = base / ".hub_staging"
        if not staging_root.is_dir() or _is_link_or_reparse(staging_root):
            continue
        try:
            resolved_staging = staging_root.resolve()
        except OSError:
            continue
        if resolved_staging in seen:
            continue
        seen.add(resolved_staging)
        try:
            children = list(staging_root.iterdir())
        except OSError:
            continue
        for child in children:
            if _tree_contains_link_or_reparse(child):
                continue
            size_b, latest_mtime = _safe_path_stats(child)
            if (now - latest_mtime) >= max(0.0, float(max_age_seconds)):
                out.append((child, size_b, latest_mtime))
    out.sort(key=lambda item: (item[2], item[0].name))
    return out


def _collect_inactive_logs(
    logs_dir: Path,
    *,
    active_log_paths: Iterable[Path | str] = (),
) -> tuple[int, list[tuple[Path, int, float]]]:
    """Return ``(active_bytes, inactive_rolled_logs_oldest_first)``."""
    if not logs_dir.is_dir() or _is_link_or_reparse(logs_dir):
        return (0, [])
    protected_resolved: set[Path] = set()
    for p in active_log_paths:
        if p:
            try:
                protected_resolved.add(Path(p).resolve())
            except OSError:
                pass
    for name in _DEFAULT_ACTIVE_LOG_NAMES:
        try:
            protected_resolved.add((logs_dir / name).resolve())
        except OSError:
            pass

    active_bytes = 0
    rolled: list[tuple[Path, int, float]] = []
    try:
        children = list(logs_dir.iterdir())
    except OSError:
        return (0, [])
    for child in children:
        if _is_link_or_reparse(child):
            continue
        try:
            if not child.is_file():
                continue
            resolved = child.resolve()
        except OSError:
            continue
        size_b, mtime = _safe_path_stats(child)
        if resolved in protected_resolved or child.name in _DEFAULT_ACTIVE_LOG_NAMES:
            active_bytes += size_b
        else:
            rolled.append((child, size_b, mtime))
    rolled.sort(key=lambda item: (item[2], item[0].name))
    return (active_bytes, rolled)


def _select_over_quota_or_expired(
    entries_oldest_first: list[tuple[Path, int, float]],
    *,
    now: float,
    max_age_seconds: float | None,
    quota_bytes: int,
    base_retained_bytes: int = 0,
) -> list[tuple[Path, int, float]]:
    """Select entries exceeding age threshold or causing total bytes to exceed quota."""
    to_remove: list[tuple[Path, int, float]] = []
    kept: list[tuple[Path, int, float]] = []
    for item in entries_oldest_first:
        _path, _sz, mtime = item
        if max_age_seconds is not None and (now - mtime) >= float(max_age_seconds):
            to_remove.append(item)
        else:
            kept.append(item)
    remaining_bytes = int(base_retained_bytes) + sum(it[1] for it in kept)
    idx = 0
    while remaining_bytes > int(quota_bytes) and idx < len(kept):
        victim = kept[idx]
        to_remove.append(victim)
        remaining_bytes -= victim[1]
        idx += 1
    return to_remove


def _collect_reclaimable_incidents(
    data_dir: Path,
    *,
    now: float,
    max_age_seconds: float = INCIDENTS_MAX_AGE_SECONDS,
    quota_bytes: int = INCIDENTS_QUOTA_BYTES,
) -> list[tuple[Path, int, float]]:
    inc_root = data_dir / "diagnostics" / "autoplay_incidents"
    if not inc_root.is_dir() or _is_link_or_reparse(inc_root):
        return []
    entries: list[tuple[Path, int, float]] = []
    try:
        children = list(inc_root.iterdir())
    except OSError:
        return []
    for child in children:
        if _tree_contains_link_or_reparse(child):
            continue
        size_b, mtime = _safe_path_stats(child)
        entries.append((child, size_b, mtime))
    entries.sort(key=lambda item: (item[2], item[0].name))
    return _select_over_quota_or_expired(
        entries,
        now=now,
        max_age_seconds=max_age_seconds,
        quota_bytes=quota_bytes,
    )


def scan_storage_usage(
    data_dir: Path | str,
    *,
    models_dir: Path | str | None = None,
    catalog_dir: Path | str | None = None,
    active_model_file: Path | str | None = None,
    logs_dir: Path | str | None = None,
    catalog: ModelCatalog | None = None,
    active_session_id: str = "",
    active_capture_dir: Path | None = None,
    active_log_paths: Iterable[Path | str] = (),
    extra_protected_model_ids: Iterable[str] = (),
    extra_protected_dirs: Iterable[Path | str] = (),
    backend_checker: Callable[[str | None], bool] = _is_backend_runnable,
    now: float | None = None,
) -> dict[str, Any]:
    """Non-destructively scan ``data_dir`` and return categorized storage metrics."""
    ts_now = time.time() if now is None else float(now)
    paths = _resolve_paths(
        data_dir,
        models_dir=models_dir,
        catalog_dir=catalog_dir,
        active_model_file=active_model_file,
        logs_dir=logs_dir,
    )
    root = paths["data_dir"]
    if not root.is_dir() or _is_link_or_reparse(root):
        return {
            "available": True,
            "busy": False,
            "total_bytes": 0,
            "total_text": "0 B",
            "protected_bytes": 0,
            "protected_text": "0 B",
            "kept_models_bytes": 0,
            "kept_models_text": "0 B",
            "kept_models": [],
            "kept_models_label": "暂无本地模型",
            "reclaimable_temp_bytes": 0,
            "reclaimable_temp_text": "0 B",
            "reclaimable_models_bytes": 0,
            "reclaimable_models_text": "0 B",
            "reclaimable_total_bytes": 0,
            "reclaimable_total_text": "0 B",
            "retired_models": [],
            "retired_models_count": 0,
            "temp_breakdown": {
                "captures_bytes": 0,
                "hub_repos_bytes": 0,
                "staging_bytes": 0,
                "logs_bytes": 0,
                "incidents_bytes": 0,
            },
        }

    total_bytes, _ = _safe_path_stats(root)
    # Include external models_dir/logs_dir if configured outside data_dir
    for key in ("models_dir", "logs_dir"):
        ext = paths[key]
        if ext.exists() and not _is_link_or_reparse(ext):
            try:
                if root.resolve() not in ext.resolve().parents and ext.resolve() != root.resolve():
                    total_bytes += _safe_path_stats(ext)[0]
            except OSError:
                pass

    protected_bytes = 0
    for dirname in HARD_PROTECTED_TOP_DIRS:
        p = root / dirname
        if p.exists() and not _is_link_or_reparse(p):
            protected_bytes += _safe_path_stats(p)[0]
    try:
        for top_item in root.iterdir():
            if _is_link_or_reparse(top_item):
                continue
            try:
                if top_item.is_file() and _is_top_protected_file(top_item.name):
                    protected_bytes += _safe_path_stats(top_item)[0]
            except OSError:
                continue
    except OSError:
        pass

    model_plan = _plan_model_retention(
        paths,
        catalog=catalog,
        extra_protected_model_ids=extra_protected_model_ids,
        extra_protected_dirs=extra_protected_dirs,
        backend_checker=backend_checker,
    )

    inactive_captures = _collect_inactive_captures(
        root,
        now=ts_now,
        active_session_id=active_session_id,
        active_capture_dir=active_capture_dir,
    )
    captures_bytes = sum(it[1] for it in inactive_captures)

    hub_repos_dir = root / "model_hub_repos"
    hub_repos_bytes = (
        _safe_path_stats(hub_repos_dir)[0]
        if hub_repos_dir.exists() and not _tree_contains_link_or_reparse(hub_repos_dir)
        else 0
    )

    expired_staging = _collect_expired_hub_staging(paths, now=ts_now)
    staging_bytes = sum(it[1] for it in expired_staging)

    _active_log_b, rolled_logs = _collect_inactive_logs(
        paths["logs_dir"],
        active_log_paths=active_log_paths,
    )
    logs_bytes = sum(it[1] for it in rolled_logs)

    reclaimable_incidents = _collect_reclaimable_incidents(root, now=ts_now)
    incidents_bytes = sum(it[1] for it in reclaimable_incidents)

    reclaimable_temp_bytes = (
        captures_bytes + hub_repos_bytes + staging_bytes + logs_bytes + incidents_bytes
    )
    reclaimable_models_bytes = int(model_plan["reclaimable_bytes"])
    reclaimable_total_bytes = reclaimable_temp_bytes + reclaimable_models_bytes

    kept_models = list(model_plan["kept_labels"])
    if not kept_models:
        kept_label = "暂无本地模型"
    elif len(kept_models) == 1:
        kept_label = f"保留 1 套（{kept_models[0][:24]}）"
    else:
        kept_label = f"保留 {len(kept_models)} 套（当前 + 备用）"

    retired_public = [
        {
            "model_id": item["model_id"],
            "directory": item["directory"],
            "bytes": item["bytes"],
            "size_text": item["size_text"],
        }
        for item in model_plan["retired"]
    ]

    return {
        "available": True,
        "busy": False,
        "total_bytes": total_bytes,
        "total_text": format_storage_bytes(total_bytes),
        "protected_bytes": protected_bytes,
        "protected_text": format_storage_bytes(protected_bytes),
        "kept_models_bytes": int(model_plan["kept_bytes"]),
        "kept_models_text": format_storage_bytes(int(model_plan["kept_bytes"])),
        "kept_models": kept_models,
        "kept_models_label": kept_label,
        "reclaimable_temp_bytes": reclaimable_temp_bytes,
        "reclaimable_temp_text": format_storage_bytes(reclaimable_temp_bytes),
        "reclaimable_models_bytes": reclaimable_models_bytes,
        "reclaimable_models_text": format_storage_bytes(reclaimable_models_bytes),
        "reclaimable_total_bytes": reclaimable_total_bytes,
        "reclaimable_total_text": format_storage_bytes(reclaimable_total_bytes),
        "retired_models": retired_public,
        "retired_models_count": len(retired_public),
        "temp_breakdown": {
            "captures_bytes": captures_bytes,
            "hub_repos_bytes": hub_repos_bytes,
            "staging_bytes": staging_bytes,
            "logs_bytes": logs_bytes,
            "incidents_bytes": incidents_bytes,
        },
    }


def run_startup_maintenance(
    data_dir: Path | str,
    *,
    models_dir: Path | str | None = None,
    catalog_dir: Path | str | None = None,
    active_model_file: Path | str | None = None,
    logs_dir: Path | str | None = None,
    active_session_id: str = "",
    active_capture_dir: Path | None = None,
    active_log_paths: Iterable[Path | str] = (),
    capture_max_age_seconds: float = STARTUP_CAPTURE_MAX_AGE_SECONDS,
    capture_quota_bytes: int = STARTUP_CAPTURE_QUOTA_BYTES,
    logs_quota_bytes: int = STARTUP_LOGS_QUOTA_BYTES,
    incidents_max_age_seconds: float = INCIDENTS_MAX_AGE_SECONDS,
    incidents_quota_bytes: int = INCIDENTS_QUOTA_BYTES,
    staging_expire_seconds: float = STAGING_EXPIRE_SECONDS,
    now: float | None = None,
) -> dict[str, Any]:
    """Perform gentle startup quota rotation (NEVER touches model_hub_repos or models)."""
    ts_now = time.time() if now is None else float(now)
    paths = _resolve_paths(
        data_dir,
        models_dir=models_dir,
        catalog_dir=catalog_dir,
        active_model_file=active_model_file,
        logs_dir=logs_dir,
    )
    root = paths["data_dir"]
    if not root.is_dir() or _is_link_or_reparse(root):
        return {
            "reclaimed_bytes": 0,
            "reclaimed_text": "0 B",
            "captures_removed": 0,
            "logs_removed": 0,
            "incidents_removed": 0,
            "staging_removed": 0,
        }

    # Account for protected active/recent (<15 min) captures against the 128 MiB cap
    captures_root = root / "debug" / "captures"
    total_captures_bytes = (
        _safe_path_stats(captures_root)[0]
        if captures_root.is_dir() and not _is_link_or_reparse(captures_root)
        else 0
    )
    inactive_captures = _collect_inactive_captures(
        root,
        now=ts_now,
        active_session_id=active_session_id,
        active_capture_dir=active_capture_dir,
    )
    protected_captures_bytes = max(
        0, total_captures_bytes - sum(it[1] for it in inactive_captures)
    )
    capture_victims = _select_over_quota_or_expired(
        inactive_captures,
        now=ts_now,
        max_age_seconds=capture_max_age_seconds,
        quota_bytes=capture_quota_bytes,
        base_retained_bytes=protected_captures_bytes,
    )

    active_log_bytes, rolled_logs = _collect_inactive_logs(
        paths["logs_dir"],
        active_log_paths=active_log_paths,
    )
    log_victims = _select_over_quota_or_expired(
        rolled_logs,
        now=ts_now,
        max_age_seconds=None,
        quota_bytes=logs_quota_bytes,
        base_retained_bytes=active_log_bytes,
    )

    incident_victims = _collect_reclaimable_incidents(
        root,
        now=ts_now,
        max_age_seconds=incidents_max_age_seconds,
        quota_bytes=incidents_quota_bytes,
    )

    staging_victims = _collect_expired_hub_staging(
        paths,
        now=ts_now,
        max_age_seconds=staging_expire_seconds,
    )

    reclaimed = 0
    captures_removed = 0
    for victim_path, _sz, _mt in capture_victims:
        freed = _safe_delete_path(victim_path, boundary_root=root)
        if freed > 0 or not victim_path.exists():
            reclaimed += freed
            captures_removed += 1

    logs_boundary = paths["logs_dir"] if root not in paths["logs_dir"].resolve().parents else root
    logs_removed = 0
    for victim_path, _sz, _mt in log_victims:
        freed = _safe_delete_path(victim_path, boundary_root=logs_boundary)
        if freed > 0 or not victim_path.exists():
            reclaimed += freed
            logs_removed += 1

    incidents_removed = 0
    for victim_path, _sz, _mt in incident_victims:
        freed = _safe_delete_path(victim_path, boundary_root=root)
        if freed > 0 or not victim_path.exists():
            reclaimed += freed
            incidents_removed += 1

    staging_removed = 0
    for victim_path, _sz, _mt in staging_victims:
        boundary = (
            root
            if root.resolve() in victim_path.resolve().parents
            else paths["models_dir"]
        )
        freed = _safe_delete_path(victim_path, boundary_root=boundary)
        if freed > 0 or not victim_path.exists():
            reclaimed += freed
            staging_removed += 1

    return {
        "reclaimed_bytes": reclaimed,
        "reclaimed_text": format_storage_bytes(reclaimed),
        "captures_removed": captures_removed,
        "logs_removed": logs_removed,
        "incidents_removed": incidents_removed,
        "staging_removed": staging_removed,
    }


def clean_temp_storage(
    data_dir: Path | str,
    *,
    models_dir: Path | str | None = None,
    catalog_dir: Path | str | None = None,
    active_model_file: Path | str | None = None,
    logs_dir: Path | str | None = None,
    active_session_id: str = "",
    active_capture_dir: Path | None = None,
    active_log_paths: Iterable[Path | str] = (),
    now: float | None = None,
) -> dict[str, Any]:
    """Manually clean inactive debug captures, model_hub_repos, expired staging, and old logs/incidents."""
    ts_now = time.time() if now is None else float(now)
    paths = _resolve_paths(
        data_dir,
        models_dir=models_dir,
        catalog_dir=catalog_dir,
        active_model_file=active_model_file,
        logs_dir=logs_dir,
    )
    root = paths["data_dir"]
    if not root.is_dir() or _is_link_or_reparse(root):
        return {
            "reclaimed_bytes": 0,
            "reclaimed_text": "0 B",
            "items_removed": 0,
            "message": "暂无可清理的调试与临时缓存",
        }

    reclaimed = 0
    items_removed = 0

    for victim_path, _sz, _mt in _collect_inactive_captures(
        root,
        now=ts_now,
        active_session_id=active_session_id,
        active_capture_dir=active_capture_dir,
    ):
        freed = _safe_delete_path(victim_path, boundary_root=root)
        if freed > 0 or not victim_path.exists():
            reclaimed += freed
            items_removed += 1

    hub_repos_dir = root / "model_hub_repos"
    if hub_repos_dir.exists() and not _tree_contains_link_or_reparse(hub_repos_dir):
        freed = _safe_delete_path(hub_repos_dir, boundary_root=root)
        if freed > 0 or not hub_repos_dir.exists():
            reclaimed += freed
            items_removed += 1

    for victim_path, _sz, _mt in _collect_expired_hub_staging(paths, now=ts_now):
        boundary = (
            root
            if root.resolve() in victim_path.resolve().parents
            else paths["models_dir"]
        )
        freed = _safe_delete_path(victim_path, boundary_root=boundary)
        if freed > 0 or not victim_path.exists():
            reclaimed += freed
            items_removed += 1

    _active_log_b, rolled_logs = _collect_inactive_logs(
        paths["logs_dir"],
        active_log_paths=active_log_paths,
    )
    logs_boundary = paths["logs_dir"] if root.resolve() not in paths["logs_dir"].resolve().parents else root
    for victim_path, _sz, _mt in rolled_logs:
        freed = _safe_delete_path(victim_path, boundary_root=logs_boundary)
        if freed > 0 or not victim_path.exists():
            reclaimed += freed
            items_removed += 1

    for victim_path, _sz, _mt in _collect_reclaimable_incidents(root, now=ts_now):
        freed = _safe_delete_path(victim_path, boundary_root=root)
        if freed > 0 or not victim_path.exists():
            reclaimed += freed
            items_removed += 1

    if reclaimed > 0:
        msg = f"已清理调试与临时缓存，释放 {format_storage_bytes(reclaimed)}（核心战绩与配置受保护）"
    else:
        msg = "当前没有可清理的冗余调试与临时缓存"
    return {
        "reclaimed_bytes": reclaimed,
        "reclaimed_text": format_storage_bytes(reclaimed),
        "items_removed": items_removed,
        "message": msg,
    }


def prune_retired_models(
    data_dir: Path | str,
    *,
    models_dir: Path | str | None = None,
    catalog_dir: Path | str | None = None,
    active_model_file: Path | str | None = None,
    catalog: ModelCatalog | None = None,
    extra_protected_model_ids: Iterable[str] = (),
    extra_protected_dirs: Iterable[Path | str] = (),
    backend_checker: Callable[[str | None], bool] = _is_backend_runnable,
    on_catalog_changed: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Prune retired model directories while keeping active + >=1 newest runnable fallback."""
    paths = _resolve_paths(
        data_dir,
        models_dir=models_dir,
        catalog_dir=catalog_dir,
        active_model_file=active_model_file,
    )
    plan = _plan_model_retention(
        paths,
        catalog=catalog,
        extra_protected_model_ids=extra_protected_model_ids,
        extra_protected_dirs=extra_protected_dirs,
        backend_checker=backend_checker,
    )
    retired = list(plan["retired"])
    if not retired:
        return {
            "reclaimed_bytes": 0,
            "reclaimed_text": "0 B",
            "pruned_models": [],
            "kept_models": list(plan["kept_labels"]),
            "message": "无可清理退役模型（系统始终保留当前模型与至少 1 套最新备用模型）",
        }

    boundary = (
        paths["data_dir"]
        if paths["data_dir"].resolve() in paths["catalog_dir"].resolve().parents
        else paths["models_dir"]
    )
    reclaimed = 0
    pruned_ids: list[str] = []
    for item in retired:
        target: Path = item["path"]
        freed = _safe_delete_path(target, boundary_root=boundary)
        if freed > 0 or not target.exists():
            reclaimed += freed
            pruned_ids.append(str(item["model_id"]))

    if pruned_ids and callable(on_catalog_changed):
        try:
            on_catalog_changed()
        except Exception:
            pass

    if pruned_ids:
        msg = (
            f"已清理 {len(pruned_ids)} 套退役模型，释放 {format_storage_bytes(reclaimed)}"
            f"（已保留 {len(plan['kept_labels'])} 套当前与备用模型）"
        )
    else:
        msg = "未删除任何模型（当前与备用模型均处于受保护状态）"
    return {
        "reclaimed_bytes": reclaimed,
        "reclaimed_text": format_storage_bytes(reclaimed),
        "pruned_models": pruned_ids,
        "kept_models": list(plan["kept_labels"]),
        "message": msg,
    }


class StorageLifecycleService:
    """Thread-safe coordinator binding app paths, catalog, and runtime protection hooks."""

    def __init__(
        self,
        paths: Mapping[str, Path],
        *,
        catalog: ModelCatalog | None = None,
        backend_checker: Callable[[str | None], bool] = _is_backend_runnable,
    ) -> None:
        self._data_dir = Path(paths["data_dir"])
        self._models_dir = Path(paths.get("models_dir", self._data_dir / "models"))
        self._catalog_dir = Path(paths.get("catalog_dir", self._models_dir / "catalog"))
        self._active_model_file = Path(
            paths.get("active_model_file", self._models_dir / "active_model.json")
        )
        self._logs_dir = Path(paths.get("logs_dir", self._data_dir / "logs"))
        self._catalog = catalog
        self._backend_checker = backend_checker
        self._lock = threading.Lock()

        self._active_session_id = ""
        self._active_capture_dir_provider: Callable[[], Path | None] | None = None
        self._protected_models_provider: Callable[[], tuple[Iterable[str], Iterable[Path | str]]] | None = None
        self._active_log_paths: tuple[Path, ...] = ()

    def bind_runtime_context(
        self,
        *,
        active_session_id: str = "",
        active_capture_dir_provider: Callable[[], Path | None] | None = None,
        protected_models_provider: Callable[[], tuple[Iterable[str], Iterable[Path | str]]] | None = None,
        active_log_paths: Iterable[Path | str] = (),
    ) -> None:
        self._active_session_id = str(active_session_id or "").strip()
        self._active_capture_dir_provider = active_capture_dir_provider
        self._protected_models_provider = protected_models_provider
        self._active_log_paths = tuple(Path(p) for p in active_log_paths if p)

    def _current_capture_dir(self) -> Path | None:
        prov = self._active_capture_dir_provider
        if not callable(prov):
            return None
        try:
            return prov()
        except Exception:
            return None

    def _current_protected_models(self) -> tuple[list[str], list[Path | str]]:
        prov = self._protected_models_provider
        if not callable(prov):
            return ([], [])
        try:
            ids, dirs = prov()
            return (list(ids), list(dirs))
        except Exception:
            return ([], [])

    def scan_storage_usage(self, *, now: float | None = None) -> dict[str, Any]:
        extra_ids, extra_dirs = self._current_protected_models()
        return scan_storage_usage(
            self._data_dir,
            models_dir=self._models_dir,
            catalog_dir=self._catalog_dir,
            active_model_file=self._active_model_file,
            logs_dir=self._logs_dir,
            catalog=self._catalog,
            active_session_id=self._active_session_id,
            active_capture_dir=self._current_capture_dir(),
            active_log_paths=self._active_log_paths,
            extra_protected_model_ids=extra_ids,
            extra_protected_dirs=extra_dirs,
            backend_checker=self._backend_checker,
            now=now,
        )

    def run_startup_maintenance(self, *, now: float | None = None) -> dict[str, Any]:
        with self._lock:
            return run_startup_maintenance(
                self._data_dir,
                models_dir=self._models_dir,
                catalog_dir=self._catalog_dir,
                active_model_file=self._active_model_file,
                logs_dir=self._logs_dir,
                active_session_id=self._active_session_id,
                active_capture_dir=self._current_capture_dir(),
                active_log_paths=self._active_log_paths,
                now=now,
            )

    def clean_temp_storage(self, *, now: float | None = None) -> dict[str, Any]:
        with self._lock:
            return clean_temp_storage(
                self._data_dir,
                models_dir=self._models_dir,
                catalog_dir=self._catalog_dir,
                active_model_file=self._active_model_file,
                logs_dir=self._logs_dir,
                active_session_id=self._active_session_id,
                active_capture_dir=self._current_capture_dir(),
                active_log_paths=self._active_log_paths,
                now=now,
            )

    def prune_retired_models(
        self,
        *,
        on_catalog_changed: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            extra_ids, extra_dirs = self._current_protected_models()
            return prune_retired_models(
                self._data_dir,
                models_dir=self._models_dir,
                catalog_dir=self._catalog_dir,
                active_model_file=self._active_model_file,
                catalog=self._catalog,
                extra_protected_model_ids=extra_ids,
                extra_protected_dirs=extra_dirs,
                backend_checker=self._backend_checker,
                on_catalog_changed=on_catalog_changed,
            )


__all__ = [
    "ACTIVE_CAPTURE_GRACE_SECONDS",
    "HARD_PROTECTED_TOP_DIRS",
    "INCIDENTS_MAX_AGE_SECONDS",
    "INCIDENTS_QUOTA_BYTES",
    "STAGING_EXPIRE_SECONDS",
    "STARTUP_CAPTURE_MAX_AGE_SECONDS",
    "STARTUP_CAPTURE_QUOTA_BYTES",
    "STARTUP_LOGS_QUOTA_BYTES",
    "StorageLifecycleService",
    "clean_temp_storage",
    "format_storage_bytes",
    "prune_retired_models",
    "run_startup_maintenance",
    "scan_storage_usage",
]
