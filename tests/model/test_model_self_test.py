"""Automated tests for headless `--self-test-model` (8GB secondary PC anti-degradation check)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from guance.contracts import (
    AdviceCandidate,
    CanonicalAdviceResult,
    ModelLifecycleState,
    ModelMetadata,
    ModelStatusSnapshot,
)
from guance.infrastructure.model.danks_v5 import native_loader
from guance import model_self_test as mst

ROOT = Path(__file__).resolve().parents[2]
S1_LOCAL_BUNDLE = ROOT / "local_data" / "models" / "catalog" / mst.EXPECTED_S1_MODEL_ID


def test_parse_s1_runtime_profile_normal_and_low_ram_8gb() -> None:
    normal = mst.parse_s1_runtime_profile({
        "device_evidence": "danks.v5.dual_native_s1.cpu.m6",
        "device_reason": "cpu_ort_s1_m6.ram_23.9gb.b8_22.5ms",
        "capabilities": {"search": True, "native_available": True},
    })
    assert normal["slow_cpu_adapted"] is False
    assert normal["slow_cpu_reason"] == "none"
    assert normal["startup_b8_ms"] == pytest.approx(22.5)
    assert normal["free_lead_soft_fuse_ms"] == 2450.0
    assert normal["free_lead_hard_fuse_ms"] == 2800.0
    assert normal["follow_soft_fuse_ms"] == 2150.0
    assert normal["follow_hard_fuse_ms"] == 2450.0

    low_ram = mst.parse_s1_runtime_profile({
        "device_evidence": "danks.v5.dual_native_s1.cpu.m6.slow_cpu",
        "device_reason": "cpu_ort_s1_m6.low_ram_le_10gb.ram_7.8gb.b8_31.4ms",
        "capabilities": {
            "search": True,
            "native_available": True,
            "slow_cpu_adapted": True,
            "slow_cpu_low_ram": True,
        },
    })
    assert low_ram["slow_cpu_adapted"] is True
    assert low_ram["slow_cpu_reason"] == "low_ram_le_10gb"
    assert low_ram["startup_b8_ms"] == pytest.approx(31.4)
    assert low_ram["free_lead_soft_fuse_ms"] == 4600.0
    assert low_ram["free_lead_hard_fuse_ms"] == 5100.0
    assert low_ram["follow_soft_fuse_ms"] == 4150.0
    assert low_ram["follow_hard_fuse_ms"] == 4650.0


def test_resolve_self_test_bundle_priority_and_readonly_packaged_fallback(tmp_path: Path) -> None:
    if not S1_LOCAL_BUNDLE.is_dir():
        pytest.skip("local S1 bundle not present")

    # Explicit bundle takes top priority
    p_explicit, src_explicit = mst.resolve_self_test_bundle(explicit_bundle=S1_LOCAL_BUNDLE)
    assert p_explicit == S1_LOCAL_BUNDLE.resolve()
    assert src_explicit == "explicit_arg"

    # When local_data does NOT exist yet (freshly extracted 8GB PC), falls back read-only
    # to packaged root_dir/data/models/catalog without creating local_data!
    fake_data = tmp_path / "local_data"
    fake_root = tmp_path / "packaged_root"
    pkg_bundle = fake_root / "data" / "models" / "catalog" / mst.EXPECTED_S1_MODEL_ID
    pkg_bundle.parent.mkdir(parents=True)
    # Symlink/junction is rejected by catalog scanner; copy manifest/sums + tiny or real?
    # Use a synthetic valid v5 S1 manifest & checksums? Or copy the real bundle's files?
    # Avoid copying 56 MB in unit test: point root_dir directly to local_data's parent layout!
    fake_paths = {
        "data_dir": fake_data,
        "config_dir": fake_data / "config",
        "models_dir": fake_data / "models",
        "catalog_dir": fake_data / "models" / "catalog",
        "active_model_file": fake_data / "models" / "active_model.json",
        "root_dir": fake_root,
    }
    # Write a minimal valid fabledan/danks_v5 catalog bundle for read-only discovery check
    import hashlib

    weights = pkg_bundle / "weights" / "hq1_b05_merged_fp32.onnx"
    weights.parent.mkdir(parents=True, exist_ok=True)
    raw = b"synthetic-s1-readonly-check"
    weights.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    manifest = json.loads((S1_LOCAL_BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    manifest["artifact_sha256"] = digest
    manifest["artifact_bytes"] = len(raw)
    (pkg_bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (pkg_bundle / "SHA256SUMS").write_text(f"{digest}  weights/hq1_b05_merged_fp32.onnx\n", encoding="utf-8")

    found, src = mst.resolve_self_test_bundle(paths=fake_paths)
    assert found == pkg_bundle.resolve()
    assert src == "packaged_catalog_readonly"
    assert not fake_data.exists()


def test_self_test_fail_closed_gates_and_skip_unconfigured_emqx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not S1_LOCAL_BUNDLE.is_dir():
        pytest.skip("local S1 bundle not present")
    if native_loader.load_native_extension() is None or native_loader.load_q15m_native_extension() is None:
        pytest.skip("local dual .pyd binaries not present")

    def _make_fake_client_factory(
        *,
        worker_native: bool = True,
        degrade_first: bool = False,
        hard_fuse_first: bool = False,
        shared_false_first: bool = False,
        ft_false_first: bool = False,
    ):
        class _FakeClient:
            worker_pid = os.getpid()

            def __init__(self, source, *, on_result, on_status, **_kwargs):
                self._on_result = on_result
                self._on_status = on_status
                self._count = 0

            def start(self) -> None:
                self._on_status(ModelStatusSnapshot(
                    state=ModelLifecycleState.READY,
                    metadata=ModelMetadata(
                        status="loaded",
                        provider="danks_v5",
                        backend="onnx",
                        runtime="onnx",
                        runtime_contract=mst.EXPECTED_S1_CONTRACT,
                        model_version="danks_v5_dual_native_v2-hq1-b05-s1-20261225",
                        model_sha256=mst.EXPECTED_S1_SHA256,
                        device_evidence="danks.v5.dual_native_s1.cpu.m6",
                        device_reason="cpu_ort_s1_m6.ram_23.9gb.b8_20.0ms",
                        capabilities={"recommend": True, "search": True, "native_available": worker_native},
                    ),
                ))

            def submit(self, req, **_kwargs) -> str:
                idx = self._count
                self._count += 1
                spec = mst.SELF_TEST_SCENARIOS[idx]
                view = req.view
                # Return a guaranteed legal 1-card single (or pass if follow)
                card = view.hand[0]
                if view.free_lead:
                    cand = AdviceCandidate(
                        cards=(card,), kind="single", label="单张",
                        score=1.0, score_kind="danks_v5_policy_logit", rank=1,
                    )
                else:
                    cand = AdviceCandidate(
                        cards=(), kind="pass", label="不出",
                        score=1.0, score_kind="danks_v5_policy_logit", rank=1,
                    )
                route = "degraded_zero_search" if (degrade_first and idx == 0) else spec.expected_route
                res = CanonicalAdviceResult(
                    status="ready",
                    request_id=f"fake-{idx}",
                    session_id=view.session_id,
                    game_id=view.game_id,
                    state_version=view.state_version,
                    provider="danks_v5",
                    model_version="danks_v5_dual_native_v2-hq1-b05-s1-20261225",
                    score_kind="danks_v5_policy_logit",
                    candidates=(cand,),
                    metadata={
                        "route": route,
                        "gate_kind": "opp_urgent_defense" if route == "s1_4p_guard" else (
                            "3p_exact_endgame" if route == "s1_3p_rolling_1ply" else "none"
                        ),
                        "use_shared_model": not (shared_false_first and idx == 0),
                        "fast_table_ok": not (ft_false_first and idx == 0),
                        "search_triggered": route != "b05_zero_search",
                        "soft_fuse_tripped": bool(hard_fuse_first and idx == 0),
                        "hard_fuse_tripped": bool(hard_fuse_first and idx == 0),
                        "rollouts": 24 if route == "s1_4p_guard" else (8 if route == "s1_3p_rolling_1ply" else 0),
                        "ort_calls": 10 if route != "b05_zero_search" else 1,
                    },
                )
                self._on_result(res)
                return res.request_id

            def close(self) -> None:
                pass

        return _FakeClient

    empty_paths = {
        "data_dir": tmp_path / "nodata",
        "config_dir": tmp_path / "nodata" / "config",
        "models_dir": tmp_path / "nodata" / "models",
        "catalog_dir": tmp_path / "nodata" / "models" / "catalog",
        "active_model_file": tmp_path / "nodata" / "models" / "active_model.json",
        "root_dir": tmp_path / "noroot",
    }

    # Happy path with unconfigured EMQX -> SKIP in section D, overall PASS
    ok_rep = mst.execute_model_self_test(
        bundle_override=S1_LOCAL_BUNDLE,
        paths=empty_paths,
        base_dir=tmp_path / "nobase",
        client_factory=_make_fake_client_factory(),
        skip_network_probe=False,
    )
    assert ok_rep["passed"] is True, ok_rep["failures"]
    assert ok_rep["peer_sync_check"]["status"] == "skip"
    assert ok_rep["stress"]["use_shared_model_true"] == 10
    assert ok_rep["stress"]["fast_table_ok_true"] == 10
    assert ok_rep["stress"]["degraded_count"] == 0
    assert ok_rep["stress"]["hard_fuse_tripped_count"] == 0
    text = mst.format_self_test_report(ok_rep)
    assert "体检结论：PASS" in text
    assert "SKIP" in text

    # Each fail-closed gate MUST mark passed=False
    for kw, expected_substr in (
        ({"worker_native": False}, "native_available=False"),
        ({"degrade_first": True}, "降级"),
        ({"hard_fuse_first": True}, "硬保险丝"),
        ({"shared_false_first": True}, "use_shared_model"),
        ({"ft_false_first": True}, "fast_table_ok"),
    ):
        bad_rep = mst.execute_model_self_test(
            bundle_override=S1_LOCAL_BUNDLE,
            paths=empty_paths,
            base_dir=tmp_path / "nobase",
            client_factory=_make_fake_client_factory(**kw),
            skip_network_probe=True,
        )
        assert bad_rep["passed"] is False, kw
        assert any(expected_substr in f for f in bad_rep["failures"]), (kw, bad_rep["failures"])


def test_cli_self_test_model_end_to_end_and_8gb_slow_cpu_mode(tmp_path: Path) -> None:
    if not S1_LOCAL_BUNDLE.is_dir():
        pytest.skip("local S1 bundle not present")
    if native_loader.load_native_extension() is None or native_loader.load_q15m_native_extension() is None:
        pytest.skip("local dual .pyd binaries not present")

    report_json = tmp_path / "selftest_8gb.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Simulate an 8GB RAM machine by raising the low-RAM threshold above host RAM
    env["GUANCE_DANKS_V5_SLOW_CPU_RAM_GB"] = "64"
    proc = subprocess.run(
        [
            sys.executable, "-B", "-m", "guance",
            "--self-test-model",
            "--self-test-report", str(report_json),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    assert "体检结论：PASS" in proc.stdout
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    assert rep["passed"] is True
    assert rep["runtime_profile"]["slow_cpu_adapted"] is True
    assert rep["runtime_profile"]["slow_cpu_reason"] in ("low_ram_le_10gb", "low_ram_and_slow_bench")
    assert rep["runtime_profile"]["free_lead_hard_fuse_ms"] == 5100.0
    assert rep["contract_check"]["actual_model_id"] == mst.EXPECTED_S1_MODEL_ID
    assert rep["contract_check"]["actual_contract"] == mst.EXPECTED_S1_CONTRACT
    assert rep["contract_check"]["native_available"] is True
    assert rep["stress"]["completed"] == 10
    assert rep["stress"]["use_shared_model_true"] == 10
    assert rep["stress"]["fast_table_ok_true"] == 10
    assert rep["stress"]["degraded_count"] == 0
    assert rep["stress"]["hard_fuse_tripped_count"] == 0
    assert rep["stress"]["route_counts"].get("s1_4p_guard", 0) == 5
    assert rep["stress"]["route_counts"].get("s1_3p_rolling_1ply", 0) == 3
    assert rep["worker_peak_rss_mb"] is not None and rep["worker_peak_rss_mb"] > 0

    # With GUANCE_DANKS_NATIVE=0, self-test MUST fail closed with exit code 1
    env_no_nat = dict(env)
    env_no_nat["GUANCE_DANKS_NATIVE"] = "0"
    fail_proc = subprocess.run(
        [sys.executable, "-B", "-m", "guance", "--self-test-model"],
        cwd=ROOT,
        env=env_no_nat,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert fail_proc.returncode == 1
    assert "体检结论：FAIL" in fail_proc.stdout
