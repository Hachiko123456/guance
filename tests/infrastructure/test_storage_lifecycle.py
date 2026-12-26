"""Sandbox unit tests for local storage lifecycle governance (Module 1).

All tests operate strictly inside pytest's ``tmp_path`` sandbox and never touch
``local_data/``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import pytest

from guance.application.controller import GuanceController
from guance.infrastructure.model.catalog import ModelCatalog
from guance.infrastructure.model.selection import save_active_selection
from guance.infrastructure.storage.lifecycle import (
    MIB,
    StorageLifecycleService,
    clean_temp_storage,
    prune_retired_models,
    run_startup_maintenance,
    scan_storage_usage,
)
from guance.ports.model import ActiveSelectionDTO
from guance.presentation.viewmodel import GuanceViewModel
from tests.model.model_bundle_factory import write_bundle


def _set_mtime(target: Path, mtime: float) -> None:
    if target.is_dir():
        for root, dirs, files in os.walk(target):
            rp = Path(root)
            for fn in files:
                os.utime(rp / fn, (mtime, mtime))
            for dn in dirs:
                os.utime(rp / dn, (mtime, mtime))
    os.utime(target, (mtime, mtime))


def _build_sandbox(root: Path, *, now: float) -> dict[str, Path]:
    paths = {
        "data_dir": root,
        "config_dir": root / "config",
        "logs_dir": root / "logs",
        "cert_dir": root / "config" / "mitmproxy",
        "runtime_dir": root / "runtime",
        "exports_dir": root / "exports",
        "models_dir": root / "models",
        "catalog_dir": root / "models" / "catalog",
        "active_model_file": root / "models" / "active_model.json",
        "root_dir": root,
    }
    for key, p in paths.items():
        if key != "active_model_file":
            p.mkdir(parents=True, exist_ok=True)

    # Hard-protected files that must NEVER be deleted
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "data" / "guance.db").write_bytes(b"SQLITE_CORE_DB" * 128)
    (root / "data" / "guance.db-wal").write_bytes(b"WAL_DATA" * 64)
    (root / "guance.db").write_bytes(b"TOP_LEVEL_DB")
    (root / "rematch.sqlite").write_bytes(b"TOP_REMATCH_DB")
    (root / "replays").mkdir(parents=True, exist_ok=True)
    (root / "replays" / "match-001.json").write_text('{"ok": true}', encoding="utf-8")
    (root / "training_data").mkdir(parents=True, exist_ok=True)
    (root / "training_data" / "ep-001.npz").write_bytes(b"TRAIN" * 50)
    (root / "hand-cases").mkdir(parents=True, exist_ok=True)
    (root / "hand-cases" / "case-1.zip").write_bytes(b"PK\x03\x04CASE")
    (root / "config" / "mitmproxy" / "mitmproxy-ca.pem").write_text(
        "CA_PRIVATE_KEY_PLACEHOLDER_PROTECTED", encoding="utf-8"
    )
    (root / "config" / "preferences.json").write_text('{"theme": "dark"}', encoding="utf-8")
    (root / "exports" / "bundle-1.zip").write_bytes(b"EXPORT_ZIP" * 40)

    # Active log vs rolled historical logs
    active_log = paths["logs_dir"] / "guance.jsonl"
    active_log.write_text('{"event": "live"}\n', encoding="utf-8")
    _set_mtime(active_log, now - 86400 * 30)  # Even if old mtime, active log name is protected!

    rolled_1 = paths["logs_dir"] / "guance.jsonl.1"
    rolled_1.write_bytes(b"L" * (20 * MIB))
    _set_mtime(rolled_1, now - 86400 * 10)
    rolled_2 = paths["logs_dir"] / "guance.jsonl.2"
    rolled_2.write_bytes(b"L" * (18 * MIB))
    _set_mtime(rolled_2, now - 86400 * 20)

    # Captures: active session, recent (<15m), 3-day inactive, 10-day expired
    cap_root = root / "debug" / "captures"
    cap_root.mkdir(parents=True, exist_ok=True)

    cap_active = cap_root / "desktop-active-sess_20261226"
    cap_active.mkdir()
    (cap_active / "frames.jsonl").write_bytes(b"A" * 4096)
    _set_mtime(cap_active, now - 7200)  # Older than 15m, but matches active_session_id!

    cap_recent = cap_root / "recent_5min_ago"
    cap_recent.mkdir()
    (cap_recent / "frames.jsonl").write_bytes(b"R" * 4096)
    _set_mtime(cap_recent, now - 300)  # 5 minutes ago (< 15m grace) -> protected!

    cap_3d = cap_root / "inactive_3days"
    cap_3d.mkdir()
    (cap_3d / "frames.jsonl").write_bytes(b"C" * (40 * MIB))
    _set_mtime(cap_3d, now - 3 * 86400)

    cap_10d = cap_root / "expired_10days"
    cap_10d.mkdir()
    (cap_10d / "frames.jsonl").write_bytes(b"E" * (10 * MIB))
    _set_mtime(cap_10d, now - 10 * 86400)

    # Legacy model_hub_repos & .hub_staging (expired >24h vs fresh <24h)
    hub_repos = root / "model_hub_repos" / "mirror"
    hub_repos.mkdir(parents=True)
    (hub_repos / "pack.bin").write_bytes(b"H" * (8 * MIB))
    _set_mtime(root / "model_hub_repos", now - 20 * 86400)

    staging = paths["catalog_dir"] / ".hub_staging"
    staging.mkdir(parents=True, exist_ok=True)
    stg_old = staging / "stale-tmp-bundle"
    stg_old.mkdir()
    (stg_old / "part.onnx").write_bytes(b"S" * 8192)
    _set_mtime(stg_old, now - 30 * 3600)  # 30h old -> expired!

    stg_fresh = staging / "fresh-tmp-bundle"
    stg_fresh.mkdir()
    (stg_fresh / "part.onnx").write_bytes(b"F" * 8192)
    _set_mtime(stg_fresh, now - 2 * 3600)  # 2h old -> protected!

    # Autoplay incidents: expired (>14d) vs recent (<14d)
    inc_dir = root / "diagnostics" / "autoplay_incidents"
    inc_dir.mkdir(parents=True, exist_ok=True)
    inc_old = inc_dir / "old_incident.jpg"
    inc_old.write_bytes(b"\xff\xd8OLD" * 1024)
    _set_mtime(inc_old, now - 20 * 86400)
    inc_recent = inc_dir / "recent_incident.jpg"
    inc_recent.write_bytes(b"\xff\xd8NEW" * 1024)
    _set_mtime(inc_recent, now - 1 * 86400)

    return paths


def _seed_models(
    paths: dict[str, Path],
    count: int,
    *,
    active_index: int,
    base_now: float,
) -> list[str]:
    model_ids: list[str] = []
    for idx in range(1, count + 1):
        mid = f"fabledan-gen-{idx:02d}"
        bdir = paths["catalog_dir"] / mid
        write_bundle(bdir, model_id=mid, artifact=b"M" * (4096 * idx))
        _set_mtime(bdir, base_now - (count - idx + 1) * 86400)
        model_ids.append(mid)
    chosen = model_ids[active_index]
    save_active_selection(
        paths["active_model_file"],
        ActiveSelectionDTO(
            kind="catalog",
            selected_at="2026-12-26T00:00:00Z",
            model_id=chosen,
            bundle=chosen,
        ),
    )
    return model_ids


def test_hard_protected_set_symlinks_and_manual_temp_cleanup(tmp_path: Path) -> None:
    now = 1_800_000_000.0
    sandbox_root = tmp_path / "sandbox_data"
    outside_sentinel = tmp_path / "outside_secret"
    outside_sentinel.mkdir()
    outside_file = outside_sentinel / "must_survive.txt"
    outside_file.write_text("DO_NOT_DELETE", encoding="utf-8")

    paths = _build_sandbox(sandbox_root, now=now)
    _seed_models(paths, 3, active_index=0, base_now=now)

    # Attempt directory escape via symlink/junction inside debug/captures if OS permits
    symlink_created = False
    escape_link = sandbox_root / "debug" / "captures" / "old_escape_link"
    try:
        os.symlink(outside_sentinel, escape_link, target_is_directory=True)
        symlink_created = True
    except OSError:
        if os.name == "nt":
            import subprocess

            res = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(escape_link), str(outside_sentinel)],
                capture_output=True,
                check=False,
            )
            symlink_created = res.returncode == 0

    usage_before = scan_storage_usage(
        sandbox_root,
        active_session_id="desktop-active-sess",
        active_log_paths=[paths["logs_dir"] / "guance.jsonl"],
        now=now,
    )
    assert usage_before["protected_bytes"] > 0
    assert usage_before["reclaimable_temp_bytes"] > 50 * MIB
    assert usage_before["retired_models_count"] == 1

    cleaned = clean_temp_storage(
        sandbox_root,
        active_session_id="desktop-active-sess",
        active_log_paths=[paths["logs_dir"] / "guance.jsonl"],
        now=now,
    )
    assert cleaned["reclaimed_bytes"] > 50 * MIB

    # Inactive temp items removed:
    assert not (sandbox_root / "debug" / "captures" / "inactive_3days").exists()
    assert not (sandbox_root / "debug" / "captures" / "expired_10days").exists()
    assert not (sandbox_root / "model_hub_repos").exists()
    assert not (paths["catalog_dir"] / ".hub_staging" / "stale-tmp-bundle").exists()
    assert not (paths["logs_dir"] / "guance.jsonl.1").exists()
    assert not (paths["logs_dir"] / "guance.jsonl.2").exists()
    assert not (sandbox_root / "diagnostics" / "autoplay_incidents" / "old_incident.jpg").exists()

    # Protected items 100% intact:
    assert (sandbox_root / "data" / "guance.db").is_file()
    assert (sandbox_root / "data" / "guance.db-wal").is_file()
    assert (sandbox_root / "guance.db").is_file()
    assert (sandbox_root / "rematch.sqlite").is_file()
    assert (sandbox_root / "replays" / "match-001.json").is_file()
    assert (sandbox_root / "training_data" / "ep-001.npz").is_file()
    assert (sandbox_root / "hand-cases" / "case-1.zip").is_file()
    assert (sandbox_root / "config" / "mitmproxy" / "mitmproxy-ca.pem").is_file()
    assert (sandbox_root / "exports" / "bundle-1.zip").is_file()
    assert (paths["logs_dir"] / "guance.jsonl").is_file()
    assert (sandbox_root / "debug" / "captures" / "desktop-active-sess_20261226").is_dir()
    assert (sandbox_root / "debug" / "captures" / "recent_5min_ago").is_dir()
    assert (paths["catalog_dir"] / ".hub_staging" / "fresh-tmp-bundle").is_dir()
    assert (sandbox_root / "diagnostics" / "autoplay_incidents" / "recent_incident.jpg").is_file()
    assert outside_file.read_text(encoding="utf-8") == "DO_NOT_DELETE"
    if symlink_created:
        assert escape_link.exists()


def test_startup_maintenance_enforces_quotas_without_touching_hub_repos_or_models(
    tmp_path: Path,
) -> None:
    now = 1_800_000_000.0
    root = tmp_path / "startup_sandbox"
    paths = _build_sandbox(root, now=now)
    # Add two extra 60 MiB 2-day-old captures so inactive captures exceed 128 MiB quota (40+60+60 = 160 MiB)
    cap_root = root / "debug" / "captures"
    cap_2d_older = cap_root / "inactive_2d_a"
    cap_2d_older.mkdir()
    (cap_2d_older / "frames.jsonl").write_bytes(b"X" * (60 * MIB))
    _set_mtime(cap_2d_older, now - 2 * 86400)

    cap_1d_newer = cap_root / "inactive_1d_b"
    cap_1d_newer.mkdir()
    (cap_1d_newer / "frames.jsonl").write_bytes(b"Y" * (60 * MIB))
    _set_mtime(cap_1d_newer, now - 1 * 86400)

    model_ids = _seed_models(paths, 5, active_index=1, base_now=now)

    res = run_startup_maintenance(
        root,
        active_session_id="desktop-active-sess",
        active_log_paths=[paths["logs_dir"] / "guance.jsonl"],
        now=now,
    )
    assert res["reclaimed_bytes"] > 0
    assert res["captures_removed"] == 2  # 10d expired + oldest 3d (40 MiB) trimmed so 60+60=120 <= 128 MiB!
    assert not (cap_root / "expired_10days").exists()
    assert not (cap_root / "inactive_3days").exists()
    assert cap_2d_older.is_dir()
    assert cap_1d_newer.is_dir()

    # Rolled logs exceeded 32 MiB (20 + 18 = 38 MiB): oldest rolled_2 (18 MiB) removed, rolled_1 + active kept!
    assert res["logs_removed"] == 1
    assert not (paths["logs_dir"] / "guance.jsonl.2").exists()
    assert (paths["logs_dir"] / "guance.jsonl.1").is_file()
    assert (paths["logs_dir"] / "guance.jsonl").is_file()

    # Startup maintenance MUST NEVER touch model_hub_repos or any model bundles!
    assert (root / "model_hub_repos" / "mirror" / "pack.bin").is_file()
    for mid in model_ids:
        assert (paths["catalog_dir"] / mid).is_dir()


def test_prune_retired_models_keeps_active_plus_newest_backup_and_noop_when_le_two(
    tmp_path: Path,
) -> None:
    now = 1_800_000_000.0
    # Case 1: 5 runnable models; active is model #2 (fabledan-gen-02), newest is #5 (fabledan-gen-05).
    root5 = tmp_path / "five_models"
    paths5 = _build_sandbox(root5, now=now)
    m5 = _seed_models(paths5, 5, active_index=1, base_now=now)
    assert m5[1] == "fabledan-gen-02"
    assert m5[-1] == "fabledan-gen-05"

    refreshed: list[bool] = []
    res5 = prune_retired_models(
        root5,
        on_catalog_changed=lambda: refreshed.append(True),
    )
    assert refreshed == [True]
    assert sorted(res5["kept_models"]) == ["fabledan-gen-02", "fabledan-gen-05"]
    assert sorted(res5["pruned_models"]) == [
        "fabledan-gen-01",
        "fabledan-gen-03",
        "fabledan-gen-04",
    ]
    assert (paths5["catalog_dir"] / "fabledan-gen-02").is_dir()
    assert (paths5["catalog_dir"] / "fabledan-gen-05").is_dir()
    for removed in ("fabledan-gen-01", "fabledan-gen-03", "fabledan-gen-04"):
        assert not (paths5["catalog_dir"] / removed).exists()

    # After pruning down to 2 models, scanning & pruning again must report 0 reclaimable & 0 deleted!
    after_scan = scan_storage_usage(root5, now=now)
    assert after_scan["reclaimable_models_bytes"] == 0
    assert after_scan["retired_models_count"] == 0
    res_again = prune_retired_models(root5)
    assert res_again["reclaimed_bytes"] == 0
    assert res_again["pruned_models"] == []

    # Case 2: Fresh directory with <= 2 models (2 models and 1 model) -> 0 deleted!
    for n_models in (2, 1):
        sub = tmp_path / f"only_{n_models}"
        sub_paths = _build_sandbox(sub, now=now)
        seeded = _seed_models(sub_paths, n_models, active_index=0, base_now=now)
        scan = scan_storage_usage(sub, now=now)
        assert scan["reclaimable_models_bytes"] == 0
        pruned = prune_retired_models(sub)
        assert pruned["reclaimed_bytes"] == 0
        assert pruned["pruned_models"] == []
        for mid in seeded:
            assert (sub_paths["catalog_dir"] / mid).is_dir()


def test_controller_blocks_cleanup_when_running_and_navigating_diagnostics_refreshes(
    tmp_path: Path,
) -> None:
    from PySide6.QtGui import QGuiApplication

    qapp = QGuiApplication.instance() or QGuiApplication([])
    now = time.time()
    root = tmp_path / "ctrl_storage"
    paths = _build_sandbox(root, now=now)
    _seed_models(paths, 4, active_index=0, base_now=now)

    catalog = ModelCatalog(paths["catalog_dir"], paths["active_model_file"], root=paths["models_dir"])
    svc = StorageLifecycleService(paths, catalog=catalog)
    vm = GuanceViewModel()
    controller = GuanceController(
        vm,
        paths=paths,
        catalog=catalog,
        storage_lifecycle_service=svc,
    )
    try:
        # Navigating to diagnostics automatically triggers a background scan
        vm.navigate("diagnostics")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            qapp.processEvents()
            if vm.storageSummary.get("available") is True and not vm.storageSummary.get("busy"):
                break
            time.sleep(0.02)
        assert vm.storageSummary["available"] is True
        assert vm.storageSummary["reclaimable_temp_bytes"] > 0
        assert vm.storageSummary["reclaimable_models_bytes"] > 0

        # When capture is running, destructive cleanup requests are blocked fail-closed!
        vm.apply_status({"running": True, "phase": "ready"})
        qapp.processEvents()
        vm.request_clean_temp_storage()
        qapp.processEvents()
        assert "停止采集" in vm.storageSummary["feedback"]
        assert (root / "model_hub_repos").is_dir()

        controller.prune_retired_models()
        qapp.processEvents()
        assert "停止采集" in vm.storageSummary["feedback"]
        assert len([p for p in paths["catalog_dir"].iterdir() if not p.name.startswith(".")]) == 4
    finally:
        controller.close()
