"""Automated tests for scripts/pack_pt_release.py and scripts/pack_pt_release.bat."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "pack_pt_release.py"
BAT_PATH = ROOT / "scripts" / "pack_pt_release.bat"


def _load_pack_module():
    spec = importlib.util.spec_from_file_location("pack_pt_release_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


pack = _load_pack_module()


def _make_fake_v4_payload(
    *,
    schema_version: str = "danks_v4_schema_v2",
    deploy_only: bool = True,
    arch_version: str = "v45",
    include_oracle: bool = False,
) -> dict[str, Any]:
    import torch

    state_dict: dict[str, Any] = {"actor.weight": torch.zeros((2, 2), dtype=torch.float32)}
    if include_oracle:
        state_dict["oracle_critic.head.weight"] = torch.zeros((1, 2), dtype=torch.float32)
    return {
        "checkpoint_format": "danks_v4_deploy_v1",
        "schema_version": schema_version,
        "deploy_only": deploy_only,
        "config": {
            "schema_version": schema_version,
            "arch_version": arch_version,
            "state_dim": 582,
            "action_dim": 128,
            "history_len": 64,
            "history_dim": 38,
            "use_belief_in_actor": True,
            "use_card_conv": True,
            "history_encoder_type": "transformer",
        },
        "state_dict": state_dict,
        "metadata": {
            "update_step": 399,
            "games_collected": 202752,
            "eval_wr": 0.506,
            "composite_score": 0.5924,
        },
    }


def _make_fake_v3_payload() -> dict[str, Any]:
    import torch

    return {
        "action_support": "structured_topk",
        "candidate_capacity": 10,
        "candidate_dim": 121,
        "feature_version": "top10_selector_v12_calibrated_tactics1",
        "history_event_dim": 61,
        "history_event_semantics": "actual_public_actions_compact_v2",
        "history_length": 15,
        "history_protocol": "public_action_history_v2_15x61",
        "kind": "top10_ppo_phase2",
        "model_config": {"hidden_dim": 256, "candidate_hidden_dim": 192},
        "model_state_dict": {"w": torch.zeros((2, 2), dtype=torch.float32)},
        "model_type": "top10_selector_v12_calibrated_tactics1",
        "state_dim": 444,
        "team_belief_protocol": "candidate_hidden_response_quality_v3",
        "metadata": {"update": 20},
        "optimizer_continuity": "adamw_sidecar_v1",
        "training_state_file": "model_trainer.pt",
    }


def test_choose_pt_path_cli_gui_fallback_and_cancel(tmp_path: Path) -> None:
    pt_a = tmp_path / "a.pt"
    pt_b = tmp_path / "b.pt"
    pt_a.write_bytes(b"a")
    pt_b.write_bytes(b"b")

    assert pack.choose_pt_path(pt_arg=pt_a, pt_positional=None) == pt_a.resolve()
    assert pack.choose_pt_path(pt_arg=None, pt_positional=pt_a) == pt_a.resolve()
    assert pack.choose_pt_path(pt_arg=pt_a, pt_positional=pt_a) == pt_a.resolve()

    with pytest.raises(pack.PackError, match="不同的文件"):
        pack.choose_pt_path(pt_arg=pt_a, pt_positional=pt_b)

    # GUI picker happy path and cancel
    assert (
        pack.choose_pt_path(
            pt_arg=None,
            pt_positional=None,
            gui_picker=lambda _init: pt_a,
            cli_prompter=lambda: pytest.fail("should not fallback when GUI succeeded"),
        )
        == pt_a.resolve()
    )
    assert (
        pack.choose_pt_path(
            pt_arg=None,
            pt_positional=None,
            gui_picker=lambda _init: None,
            cli_prompter=lambda: pytest.fail("cancel should not fallback"),
        )
        is None
    )

    # GUI failure falls back to CLI prompter (stripping quotes from Explorer drag-and-drop)
    def _boom(_init: Path) -> Path | None:
        raise RuntimeError("no display")

    picked = pack.choose_pt_path(
        pt_arg=None,
        pt_positional=None,
        gui_picker=_boom,
        cli_prompter=lambda: pack._prompt_pt_path_cli(lambda _prompt: f'  "{pt_b}"  '),
    )
    assert picked == pt_b.resolve()

    # --no-gui skips GUI picker completely
    picked_no_gui = pack.choose_pt_path(
        pt_arg=None,
        pt_positional=None,
        no_gui=True,
        gui_picker=lambda _init: pytest.fail("GUI should be skipped when no_gui=True"),
        cli_prompter=lambda: pt_a,
    )
    assert picked_no_gui == pt_a.resolve()


def test_derive_bundle_identity_handles_generic_chinese_and_guards(tmp_path: Path) -> None:
    pt_generic = tmp_path / "v45_phase3_u399_eval" / "best_deploy.pt"
    info_v4 = pack.PtCheckpointInfo(
        path=pt_generic,
        sha256="a" * 64,
        size_bytes=1234,
        provider="danks_v4",
        family_label="DanKS v4",
        schema_version="danks_v4_schema_v2",
        arch_version="v45",
        update_step=399,
    )
    ident = pack.derive_bundle_identity(info_v4, catalog_root=tmp_path / "catalog")
    assert ident.model_id == "danks-v4-v45-phase3-u399-eval-best-deploy-onnx"
    assert ident.artifact_name == "best_deploy.onnx"
    assert ident.training_version == "v45-u399"
    assert ident.model_version == "danks_v4_schema_v2"

    # Chinese/space/parentheses filename -> valid ASCII identifier + safe .onnx filename
    pt_cn = tmp_path / "测试模型 (1).pt"
    info_cn = pack.PtCheckpointInfo(
        path=pt_cn,
        sha256="b" * 64,
        size_bytes=5678,
        provider="danks_v3",
        family_label="DanKS v3",
        schema_version="top10_selector_v12_calibrated_tactics1",
        arch_version="top10_selector_v12_calibrated_tactics1",
        update_step=20,
    )
    ident_cn = pack.derive_bundle_identity(info_cn, catalog_root=tmp_path / "catalog")
    assert pack._MANIFEST_IDENTIFIER_RE.fullmatch(ident_cn.model_id)
    assert ident_cn.model_id.startswith("danks-v3-")
    assert ident_cn.model_id.endswith("-onnx")
    assert ident_cn.artifact_name.endswith(".onnx")
    assert "/" not in ident_cn.artifact_name and "\\" not in ident_cn.artifact_name
    assert ident_cn.training_version == "v3-u20"

    # Refuses tracked data/models/catalog/
    with pytest.raises(pack.PackError, match="受追踪目录"):
        pack.derive_bundle_identity(
            info_v4,
            output_dir=ROOT / "data" / "models" / "catalog" / "should-not-write",
        )

    # Rejects invalid model_id and non-.onnx artifact_name
    with pytest.raises(pack.PackError, match="--model-id"):
        pack.derive_bundle_identity(info_v4, model_id="bad model id!")
    with pytest.raises(pack.PackError, match="--artifact-name"):
        pack.derive_bundle_identity(info_v4, artifact_name="bad.pt")


def test_inspect_pt_checkpoint_detects_v4_v3_and_rejects_invalid(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    v4_pt = tmp_path / "v45_u399_best_deploy.pt"
    torch.save(_make_fake_v4_payload(), v4_pt)
    info_v4 = pack.inspect_pt_checkpoint(v4_pt)
    assert info_v4.provider == "danks_v4"
    assert info_v4.sha256 == hashlib.sha256(v4_pt.read_bytes()).hexdigest()
    assert info_v4.update_step == 399
    assert info_v4.games_collected == 202752
    assert info_v4.eval_wr == pytest.approx(0.506)

    v3_pt = tmp_path / "stage3_u20.pt"
    torch.save(_make_fake_v3_payload(), v3_pt)
    info_v3 = pack.inspect_pt_checkpoint(v3_pt)
    assert info_v3.provider == "danks_v3"
    assert info_v3.update_step == 20

    # Reject schema_v1
    v4_s1 = tmp_path / "v4_schema_v1.pt"
    torch.save(_make_fake_v4_payload(schema_version="danks_v4_schema_v1"), v4_s1)
    with pytest.raises(pack.PackError, match="danks_v4_schema_v1"):
        pack.inspect_pt_checkpoint(v4_s1)

    # Reject oracle_critic keys
    v4_oracle = tmp_path / "v4_oracle.pt"
    torch.save(_make_fake_v4_payload(include_oracle=True), v4_oracle)
    with pytest.raises(pack.PackError, match="oracle_critic"):
        pack.inspect_pt_checkpoint(v4_oracle)

    # Reject non-deploy checkpoint
    v4_nondeploy = tmp_path / "v4_train.pt"
    torch.save(_make_fake_v4_payload(deploy_only=False), v4_nondeploy)
    with pytest.raises(pack.PackError, match="deploy_only"):
        pack.inspect_pt_checkpoint(v4_nondeploy)

    # Reject unknown dict keys
    unknown = tmp_path / "unknown.pt"
    torch.save({"foo": 1, "bar": 2}, unknown)
    with pytest.raises(pack.PackError, match="无法识别"):
        pack.inspect_pt_checkpoint(unknown)

    # Reject non-.pt and missing files
    wrong_ext = tmp_path / "model.onnx"
    wrong_ext.write_bytes(b"123")
    with pytest.raises(pack.PackError, match="仅支持 .pt"):
        pack.inspect_pt_checkpoint(wrong_ext)
    with pytest.raises(pack.PackError, match="找不到"):
        pack.inspect_pt_checkpoint(tmp_path / "missing.pt")


def test_discover_rules_source_skips_overlapping_dist(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_root = tmp_path / "repo"
    dist_rules = fake_root / "release" / "Guance" / "_internal" / "danks_runtime" / "rules"
    good_rules = fake_root / "build" / "acceptance" / "run1" / "rules-source"
    dist_rules.mkdir(parents=True)
    good_rules.mkdir(parents=True)

    monkeypatch.delenv("GUANCE_MARVEL_V2_SOURCE", raising=False)
    monkeypatch.setattr(pack, "verified_rules_files", lambda p: [Path("dummy.py")] if p.is_dir() else [])

    # When dist is default release/, dist_rules overlaps dist so good_rules must be chosen
    found = pack.discover_rules_source(None, root=fake_root)
    assert found == good_rules.resolve()

    # Explicit overlapping rules source fails closed
    with pytest.raises(pack.PackError, match="重叠"):
        pack.discover_rules_source(dist_rules, root=fake_root)


def test_build_commands_and_export_step_error_propagation(tmp_path: Path) -> None:
    pt = tmp_path / "v45_u399_best_deploy.pt"
    pt.write_bytes(b"fake")
    info_v4 = pack.PtCheckpointInfo(
        path=pt,
        sha256="c" * 64,
        size_bytes=4,
        provider="danks_v4",
        family_label="DanKS v4",
        schema_version="danks_v4_schema_v2",
        arch_version="v45",
        update_step=399,
    )
    bundle_dir = tmp_path / "catalog" / "danks-v4-v45-u399-best-deploy-onnx"
    extra_dir = tmp_path / "catalog" / "danks-v3-extra-onnx"
    extra_dir.mkdir(parents=True)
    rules_dir = tmp_path / "rules-source"
    rules_dir.mkdir()
    v4_root = tmp_path / "danks_v4_src"

    ident = pack.derive_bundle_identity(info_v4, output_dir=bundle_dir)
    export_cmd = pack.build_export_command(
        info=info_v4,
        identity=ident,
        overwrite=True,
        danks_v4_root=v4_root,
        no_fixtures=True,
    )
    assert "export_danks_v4_onnx.py" in export_cmd[2]
    assert "--expected-sha256" in export_cmd and "c" * 64 in export_cmd
    assert "--danks-v4-root" in export_cmd and str(v4_root) in export_cmd
    assert "--overwrite" in export_cmd
    assert "--no-fixtures" in export_cmd

    rel_cmd, eff_dist, arc_path = pack.build_release_command(
        bundle_dir=bundle_dir,
        model_id=ident.model_id,
        extra_catalog_bundles=[bundle_dir, extra_dir],
        rules_source=rules_dir,
        dist_archive="7z",
    )
    assert "--profile" in rel_cmd and "danks-onnx" in rel_cmd
    assert rel_cmd.count("--catalog-bundle") == 2  # deduplicated bundle_dir + extra_dir
    assert "--exclude-legacy-model" in rel_cmd
    assert "--danks-rules-source" in rel_cmd
    assert eff_dist == (ROOT / "release").resolve()
    assert arc_path is not None
    assert re.search(rf"-{re.escape(ident.model_id)}-\d{{8}}-\d{{4}}-win64\.7z\Z", arc_path.name)
    dated_arc = pack.default_archive_path(
        dist_dir=tmp_path,
        model_id="danks-v5-p3-2-dual-shared-blade-20261220",
        archive_fmt="7z",
        build_timestamp="1340",
    )
    assert dated_arc is not None
    assert dated_arc.name.endswith("-danks-v5-p3-2-dual-shared-blade-20261220-1340-win64.7z")

    # Exclude capture runtime & no archive
    rel_no_cap, _, arc_none = pack.build_release_command(
        bundle_dir=bundle_dir,
        model_id=ident.model_id,
        exclude_capture_runtime=True,
        dist_archive="none",
    )
    assert "--exclude-capture-runtime" in rel_no_cap
    assert "--danks-rules-source" not in rel_no_cap
    assert "--dist-output" not in rel_no_cap
    assert arc_none is None

    # Trailing JSON parsing with leading log lines
    parsed = pack._parse_trailing_json('some torch log\n{\n  "top1_matches": 63\n}\n')
    assert parsed == {"top1_matches": 63}

    # Export failure propagates as PackError
    def _fail_runner(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="parity mismatch boom")

    with pytest.raises(pack.PackError, match="ONNX 导出失败"):
        pack.run_export_step(
            info=info_v4,
            identity=ident,
            overwrite=True,
            danks_v4_root=v4_root,
            no_fixtures=False,
            runner=_fail_runner,
        )


def test_run_frozen_smoke_checks_happy_and_failure(tmp_path: Path) -> None:
    pkg = tmp_path / "Guance"
    bundle = pkg / "_internal" / "data" / "models" / "catalog" / "danks-v4-test-onnx"
    bundle.mkdir(parents=True)
    (pkg / "Guance.exe").write_bytes(b"MZ")

    calls: list[list[str]] = []

    def _ok_runner(cmd, **kwargs):
        calls.append(list(cmd))
        env = kwargs.get("env") or {}
        assert env.get("QT_QPA_PLATFORM") == "offscreen"
        assert "GUANCE_DATA_DIR" in env
        assert "GUANCE_APP_DIR" in env
        assert env["GUANCE_DATA_DIR"] == env["GUANCE_APP_DIR"]
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="0.1.0\n", stderr="")
        if "--frozen-smoke" in cmd:
            report_idx = cmd.index("--smoke-report") + 1
            Path(cmd[report_idx]).write_text(json.dumps({"status": "passed"}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if "--model-worker" in cmd:
            assert kwargs.get("input") == ""
            loaded = {
                "type": "loaded",
                "metadata": {
                    "model_id": "danks-v4-test-onnx",
                    "provider": "danks_v4",
                    "runtime": "onnx",
                },
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(loaded) + "\n", stderr="")
        raise AssertionError(f"unexpected cmd: {cmd}")

    res = pack.run_frozen_smoke_checks(
        package_dir=pkg,
        packaged_bundle_name="danks-v4-test-onnx",
        expected_model_id="danks-v4-test-onnx",
        expected_provider="danks_v4",
        runner=_ok_runner,
    )
    assert len(calls) == 3
    assert res.version == "0.1.0"
    assert res.frozen_smoke_status == "passed"
    assert res.worker_provider == "danks_v4"
    assert res.worker_runtime == "onnx"

    # Provider mismatch fails closed
    def _bad_provider_runner(cmd, **kwargs):
        if "--model-worker" in cmd:
            loaded = {
                "type": "loaded",
                "metadata": {"model_id": "x", "provider": "danks_v3", "runtime": "onnx"},
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(loaded) + "\n", stderr="")
        return _ok_runner(cmd, **kwargs)

    with pytest.raises(pack.PackError, match="加载元数据不匹配"):
        pack.run_frozen_smoke_checks(
            package_dir=pkg,
            packaged_bundle_name="danks-v4-test-onnx",
            expected_model_id="danks-v4-test-onnx",
            expected_provider="danks_v4",
            runner=_bad_provider_runner,
        )


def test_activate_local_bundle_commits_transaction_and_skips_outside(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    catalog_dir = models_root / "catalog"
    active_file = models_root / "active_model.json"
    bundle_dir = catalog_dir / "danks-v4-test-onnx"
    weights_dir = bundle_dir / "weights"
    weights_dir.mkdir(parents=True)

    artifact = weights_dir / "model.onnx"
    raw = b"dummy-onnx-bytes-for-catalog-activation-test"
    artifact.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    manifest = {
        "schema_version": 2,
        "protocol_version": 1,
        "model_id": "danks-v4-test-onnx",
        "backend": "onnx",
        "provider": "danks_v4",
        "artifact": "weights/model.onnx",
        "artifact_format": "onnx",
        "artifact_sha256": digest,
        "artifact_bytes": len(raw),
        "input_contract": "CanonicalPublicGameView.v1",
        "output_contract": "CanonicalAdviceResult.v1",
        "runtime_contract": "danks.declared-facts.v1",
        "model_version": "danks_v4_schema_v2",
        "training_version": "v45-u1",
        "rules_version": "danks.gd-rules.c618f537.v1",
        "action_version": "danks_v4.action.v1",
        "environment_version": "danks_v4.environment.v1",
        "encoding_version": "danks_v4_schema_v2",
        "algorithm": "danks-v4-full-action-set",
        "architecture": "DanKSv4Net-v45",
        "runtime": "onnx",
        "classification": "experimental",
        "readiness": {"experimental": True, "production_ready": False, "strength_claim": False},
        "capabilities": {
            "beam_search": False,
            "belief": True,
            "complete_action": False,
            "confirmed_decision": False,
            "next_token_policy": False,
            "public_plus_self": True,
            "recommend": True,
            "search": False,
            "top_n": True,
        },
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (bundle_dir / "SHA256SUMS").write_text(f"{digest} *weights/model.onnx\n", encoding="utf-8")

    # Outside catalog returns False without touching active_model.json
    outside = tmp_path / "other" / "danks-v4-test-onnx"
    outside.mkdir(parents=True)
    assert (
        pack.activate_local_bundle(
            outside,
            catalog_dir=catalog_dir,
            active_file=active_file,
            models_root=models_root,
        )
        is False
    )
    assert not active_file.exists()

    # Inside catalog commits official staged + committed active selection
    assert (
        pack.activate_local_bundle(
            bundle_dir,
            catalog_dir=catalog_dir,
            active_file=active_file,
            models_root=models_root,
        )
        is True
    )
    loaded = pack.ModelCatalog(catalog_dir, active_file, root=models_root).load_active()
    assert loaded is not None
    assert loaded.kind == "catalog"
    assert loaded.model_id == "danks-v4-test-onnx"
    assert loaded.bundle == "danks-v4-test-onnx"


def test_pack_pt_release_bat_launcher_contract() -> None:
    assert BAT_PATH.is_file()
    content = BAT_PATH.read_text(encoding="utf-8")
    assert "chcp 65001" in content
    assert "PYTHONUTF8=1" in content
    assert "GUANCE_PAUSE_IF_STANDALONE_CONSOLE=1" in content
    assert "pack_pt_release.py" in content
    assert "py -3.12" in content
    assert "%*" in content


def test_pack_release_bat_launcher_contract() -> None:
    bat = ROOT / "scripts" / "pack_release.bat"
    assert bat.is_file()
    content = bat.read_text(encoding="utf-8")
    assert "chcp 65001" in content
    assert "PYTHONUTF8=1" in content
    assert "GUANCE_PAUSE_IF_STANDALONE_CONSOLE=1" in content
    assert "pack_pt_release.py" in content
    assert 'set "DEFAULT_ARGS=--no-bundled-models"' in content
    assert 'set "DEFAULT_ARGS=--no-bundled-models --open-output"' in content
    assert "py -3.12" in content
    assert "%*" in content

    if sys.platform == "win32":
        env = {"GUANCE_NO_PAUSE": "1", **__import__("os").environ}
        proc_default = subprocess.run(
            ["cmd.exe", "/c", str(bat), "--dry-run", "--exclude-capture-runtime"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc_default.returncode == 0, proc_default.stderr or proc_default.stdout
        plan_default = pack._parse_trailing_json(proc_default.stdout)
        assert plan_default is not None
        assert plan_default["mode"] == "thin_no_bundled_models"
        assert plan_default["no_bundled_models"] is True
        assert plan_default["bundle_dir"] is None
        assert "--no-bundled-models" in plan_default["build_command"]
        assert "--catalog-bundle" not in plan_default["build_command"]

        if pack.DEFAULT_ACTIVE_MODEL_FILE.is_file():
            proc_full = subprocess.run(
                ["cmd.exe", "/c", str(bat), "--use-active", "--dry-run", "--exclude-capture-runtime"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            assert proc_full.returncode == 0, proc_full.stderr or proc_full.stdout
            plan_full = pack._parse_trailing_json(proc_full.stdout)
            assert plan_full is not None
            assert plan_full["mode"] == "active_onnx"
            assert plan_full["no_bundled_models"] is False


def test_run_frozen_smoke_checks_verifies_capture_helper_and_rejects_local_data_pollution(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "Guance"
    bundle = pkg / "_internal" / "data" / "models" / "catalog" / "danks-v4-test-onnx"
    cap_dir = pkg / "_internal" / "runtime" / "capture"
    bundle.mkdir(parents=True)
    cap_dir.mkdir(parents=True)
    (pkg / "Guance.exe").write_bytes(b"MZ")
    (cap_dir / "guance-capture.exe").write_bytes(b"MZ")

    def _ok_with_cap(cmd, **kwargs):
        exe_name = Path(cmd[0]).name.lower()
        if exe_name == "guance-capture.exe":
            return subprocess.CompletedProcess(cmd, 0, stdout="guance-capture 1.0.0\n", stderr="")
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="0.1.0\n", stderr="")
        if "--frozen-smoke" in cmd:
            report_idx = cmd.index("--smoke-report") + 1
            Path(cmd[report_idx]).write_text(json.dumps({"status": "passed"}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
        if "--model-worker" in cmd:
            loaded = {
                "type": "loaded",
                "metadata": {
                    "model_id": "danks-v4-test-onnx",
                    "provider": "danks_v4",
                    "runtime": "onnx",
                },
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(loaded) + "\n", stderr="")
        raise AssertionError(f"unexpected cmd: {cmd}")

    res = pack.run_frozen_smoke_checks(
        package_dir=pkg,
        packaged_bundle_name="danks-v4-test-onnx",
        expected_model_id="danks-v4-test-onnx",
        expected_provider="danks_v4",
        capture_runtime=True,
        capture_backend="go",
        runner=_ok_with_cap,
    )
    assert res.capture_helper_version == "guance-capture 1.0.0"

    # Polluting package_dir/local_data during smoke must fail closed
    def _polluting_runner(cmd, **kwargs):
        if "--frozen-smoke" in cmd:
            (pkg / "local_data").mkdir(exist_ok=True)
        return _ok_with_cap(cmd, **kwargs)

    with pytest.raises(pack.PackError, match="意外污染"):
        pack.run_frozen_smoke_checks(
            package_dir=pkg,
            packaged_bundle_name="danks-v4-test-onnx",
            expected_model_id="danks-v4-test-onnx",
            expected_provider="danks_v4",
            capture_runtime=True,
            capture_backend="go",
            runner=_polluting_runner,
        )


def test_inspect_and_resolve_active_onnx_bundle_and_direct_cli_modes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    models_root = tmp_path / "models"
    catalog_dir = models_root / "catalog"
    active_file = models_root / "active_model.json"
    bundle_dir = catalog_dir / "danks-v4-direct-onnx"
    weights_dir = bundle_dir / "weights"
    weights_dir.mkdir(parents=True)

    artifact = weights_dir / "model.onnx"
    raw = b"dummy-onnx-direct-bundle-bytes"
    artifact.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    manifest = {
        "schema_version": 2,
        "protocol_version": 1,
        "model_id": "danks-v4-direct-onnx",
        "backend": "onnx",
        "provider": "danks_v4",
        "artifact": "weights/model.onnx",
        "artifact_format": "onnx",
        "artifact_sha256": digest,
        "artifact_bytes": len(raw),
        "input_contract": "CanonicalPublicGameView.v1",
        "output_contract": "CanonicalAdviceResult.v1",
        "runtime_contract": "danks.declared-facts.v1",
        "model_version": "danks_v4_schema_v2",
        "training_version": "v45-u1",
        "rules_version": "danks.gd-rules.c618f537.v1",
        "action_version": "danks_v4.action.v1",
        "environment_version": "danks_v4.environment.v1",
        "encoding_version": "danks_v4_schema_v2",
        "algorithm": "danks-v4-full-action-set",
        "architecture": "DanKSv4Net-v45",
        "runtime": "onnx",
        "classification": "experimental",
        "readiness": {"experimental": True, "production_ready": False, "strength_claim": False},
        "capabilities": {
            "beam_search": False, "belief": True, "complete_action": False,
            "confirmed_decision": False, "next_token_policy": False,
            "public_plus_self": True, "recommend": True, "search": False, "top_n": True,
        },
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (bundle_dir / "SHA256SUMS").write_text(f"{digest} *weights/model.onnx\n", encoding="utf-8")

    # Mock ONNX runtime load (proving zero torch dependency)
    import guance.infrastructure.model.danks_v4.onnx_runtime as v4_ort

    monkeypatch.setattr(v4_ort, "load_onnx_v4_model", lambda *_a, **_kw: object())

    res_dir, prov, label = pack.inspect_onnx_bundle(bundle_dir)
    assert res_dir.model_id == "danks-v4-direct-onnx"
    assert res_dir.reused is True
    assert prov == "danks_v4"
    assert "DanKS v4 ONNX" in label

    res_man, _, _ = pack.inspect_onnx_bundle(bundle_dir / "manifest.json")
    assert res_man.bundle_dir == bundle_dir.resolve()

    # Missing active_model.json fails closed
    with pytest.raises(pack.PackError, match="未找到本地激活模型"):
        pack.resolve_active_onnx_bundle(
            catalog_dir=catalog_dir, active_file=active_file, models_root=models_root
        )

    # Activate then resolve_active_onnx_bundle succeeds
    assert pack.activate_local_bundle(
        bundle_dir, catalog_dir=catalog_dir, active_file=active_file, models_root=models_root
    )
    res_active, prov_active, _ = pack.resolve_active_onnx_bundle(
        catalog_dir=catalog_dir, active_file=active_file, models_root=models_root
    )
    assert res_active.model_id == "danks-v4-direct-onnx"
    assert prov_active == "danks_v4"

    # CLI --onnx-bundle & positional folder drag both work cleanly in --dry-run
    rc1 = pack.main(["--onnx-bundle", str(bundle_dir), "--exclude-capture-runtime", "--dry-run"])
    assert rc1 == 0
    plan1 = pack._parse_trailing_json(capsys.readouterr().out)
    assert plan1 is not None and plan1["mode"] == "onnx_bundle" and plan1["pt_info"] is None

    rc2 = pack.main([str(bundle_dir), "--exclude-capture-runtime", "--dry-run"])
    assert rc2 == 0
    plan2 = pack._parse_trailing_json(capsys.readouterr().out)
    assert plan2 is not None and plan2["mode"] == "onnx_bundle"

    # Conflicting flags fail closed
    assert pack.main(["--use-active", "--export-only"]) == 1
    assert pack.main(["--use-active", "--onnx-bundle", str(bundle_dir)]) == 1


def test_check_build_prerequisites_reports_missing_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(pack, "_find_7z_cli", lambda: None)
    monkeypatch.setattr(pack, "_find_go_cli", lambda: None)

    # Missing PyInstaller + onnxruntime + py7zr + go
    with pytest.raises(pack.PackError) as exc_info:
        pack.check_build_prerequisites(
            dist_archive="7z",
            capture_backend="go",
            exclude_capture_runtime=False,
            root=tmp_path,
            find_spec=lambda _name: None,
        )
    msg = str(exc_info.value)
    assert "PyInstaller" in msg and "onnxruntime" in msg and "py7zr" in msg and "Go" in msg

    # Passes when PyInstaller + onnxruntime + prebuilt guance-capture.exe exist and archive=zip
    prebuilt = tmp_path / "runtime" / "capture" / "guance-capture.exe"
    prebuilt.parent.mkdir(parents=True)
    prebuilt.write_bytes(b"MZ")
    pack.check_build_prerequisites(
        dist_archive="zip",
        capture_backend="go",
        exclude_capture_runtime=False,
        root=tmp_path,
        find_spec=lambda name: object() if name in {"PyInstaller", "onnxruntime"} else None,
    )


def test_dry_run_against_real_local_checkpoints_if_available(capsys: pytest.CaptureFixture[str]) -> None:
    if pack.DEFAULT_ACTIVE_MODEL_FILE.is_file():
        rc_active = pack.main(["--use-active", "--dry-run"])
        assert rc_active == 0
        plan_active = pack._parse_trailing_json(capsys.readouterr().out)
        assert plan_active is not None
        assert plan_active["mode"] == "active_onnx"
        assert plan_active["build_command"] is not None

    v45_pt = Path(r"D:\project\DanKS\runs\v45_phase3_100k_eval\v45_100k_best_deploy.pt")
    if v45_pt.is_file():
        rc = pack.main(["--pt", str(v45_pt), "--dry-run"])
        assert rc == 0
        out = capsys.readouterr().out
        plan = pack._parse_trailing_json(out)
        assert plan is not None
        assert plan["dry_run"] is True
        assert plan["pt_info"]["provider"] == "danks_v4"
        assert plan["build_command"] is not None

    schema_v1_pt = Path(r"D:\project\DanKS\runs\v4_phase3_v2_500k_eval\v4_v2_500k_best_deploy.pt")
    if schema_v1_pt.is_file():
        rc_bad = pack.main(["--pt", str(schema_v1_pt), "--dry-run"])
        assert rc_bad == 1
        err = capsys.readouterr().err
        assert "danks_v4_schema_v1" in err


def test_resolve_emqx_preset_auto_explicit_disabled_and_errors(tmp_path: Path) -> None:
    default_preset = tmp_path / "local_data" / "config" / "emqx_preset.json"
    explicit_preset = tmp_path / "custom_emqx.json"

    # 1. Missing default returns (None, "missing")
    path, mode = pack.resolve_emqx_preset(None, disable=False, default_path=default_preset)
    assert path is None and mode == "missing"

    # 2. Existing default auto-detects as ("auto")
    default_preset.parent.mkdir(parents=True, exist_ok=True)
    default_preset.write_text('{"enabled": true}\n', encoding="utf-8")
    path, mode = pack.resolve_emqx_preset(None, disable=False, default_path=default_preset)
    assert path == default_preset.resolve() and mode == "auto"

    # 3. --no-emqx-preset explicitly disables auto-detection
    path, mode = pack.resolve_emqx_preset(None, disable=True, default_path=default_preset)
    assert path is None and mode == "disabled"

    # 4. Explicit --emqx-preset takes precedence over default
    explicit_preset.write_text('{"enabled": true}\n', encoding="utf-8")
    path, mode = pack.resolve_emqx_preset(explicit_preset, disable=False, default_path=default_preset)
    assert path == explicit_preset.resolve() and mode == "explicit"

    # 5. Mutually exclusive flags or missing explicit file fail closed
    with pytest.raises(pack.PackError):
        pack.resolve_emqx_preset(explicit_preset, disable=True, default_path=default_preset)
    with pytest.raises(pack.PackError):
        pack.resolve_emqx_preset(tmp_path / "does_not_exist.json", disable=False, default_path=default_preset)


def test_no_bundled_models_thin_mode_and_resolve_model_hub_preset(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    default_hub = tmp_path / "local_data" / "config" / "model_hub.json"
    explicit_hub = tmp_path / "custom_hub.json"

    path, mode = pack.resolve_model_hub_preset(None, disable=False, default_path=default_hub)
    assert path is None and mode == "missing"

    default_hub.parent.mkdir(parents=True, exist_ok=True)
    default_hub.write_text('{"provider": "modelscope"}\n', encoding="utf-8")
    path, mode = pack.resolve_model_hub_preset(None, disable=False, default_path=default_hub)
    assert path == default_hub.resolve() and mode == "auto"

    path, mode = pack.resolve_model_hub_preset(None, disable=True, default_path=default_hub)
    assert path is None and mode == "disabled"

    explicit_hub.write_text('{"provider": "generic_http"}\n', encoding="utf-8")
    path, mode = pack.resolve_model_hub_preset(explicit_hub, disable=False, default_path=default_hub)
    assert path == explicit_hub.resolve() and mode == "explicit"

    with pytest.raises(pack.PackError):
        pack.resolve_model_hub_preset(explicit_hub, disable=True, default_path=default_hub)

    rules_dir = tmp_path / "rules"
    rules_dir.mkdir()
    cmd, _dist, archive = pack.build_release_command(
        bundle_dir=None,
        model_id="thin-remote",
        no_bundled_models=True,
        rules_source=rules_dir,
        model_hub_preset=explicit_hub,
        dist_dir=tmp_path / "dist",
    )
    assert "--no-bundled-models" in cmd
    assert "--catalog-bundle" not in cmd
    assert "--model-hub-preset" in cmd
    assert str(explicit_hub.resolve()) in cmd
    assert archive is not None and "thin-remote" in archive.name

    rc = pack.main(["--no-bundled-models", "--no-model-hub-preset", "--no-emqx-preset", "--exclude-capture-runtime", "--dry-run"])
    assert rc == 0
    plan = pack._parse_trailing_json(capsys.readouterr().out)
    assert plan is not None
    assert plan["mode"] == "thin_no_bundled_models"
    assert plan["no_bundled_models"] is True
    assert plan["bundle_dir"] is None
    assert "--no-bundled-models" in plan["build_command"]


def test_find_7z_cli_winreg_fallback_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    custom_dir = tmp_path / "Custom7Zip"
    custom_dir.mkdir()
    custom_exe = custom_dir / "7z.exe"
    custom_exe.write_bytes(b"MZ")

    monkeypatch.setattr(pack.shutil, "which", lambda _name: None)
    monkeypatch.setattr(pack.os, "name", "nt")
    orig_is_file = Path.is_file
    monkeypatch.setattr(
        Path,
        "is_file",
        lambda self: False if "Program Files" in str(self) else orig_is_file(self),
    )

    class _FakeKey:
        def __init__(self, values: dict[str, str]):
            self._values = values

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def _install(entries: dict[tuple[int, str], dict[str, str]], *, always_fail: bool = False) -> None:
        fake = types.SimpleNamespace(HKEY_LOCAL_MACHINE=1, HKEY_CURRENT_USER=2, KEY_READ=131097)

        def _open_key(hive, subkey, _reserved=0, _access=0):
            if always_fail or (hive, subkey) not in entries:
                raise OSError("missing")
            return _FakeKey(entries[(hive, subkey)])

        def _query_value_ex(key, value_name):
            if value_name not in key._values:
                raise OSError("missing")
            return key._values[value_name], 1

        fake.OpenKey = _open_key
        fake.QueryValueEx = _query_value_ex
        monkeypatch.setitem(sys.modules, "winreg", fake)

    _install({(1, r"SOFTWARE\WOW6432Node\7-Zip"): {"Path": str(custom_dir)}})
    assert pack._find_7z_cli() == str(custom_exe)

    _install({}, always_fail=True)
    assert pack._find_7z_cli() is None


def test_archive_level_forwarding_and_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cmd, _dist, _arc = pack.build_release_command(
        bundle_dir=None,
        model_id="thin-remote",
        no_bundled_models=True,
        exclude_capture_runtime=True,
        archive_level="fast",
        dist_dir=tmp_path / "dist",
    )
    idx = cmd.index("--archive-level")
    assert cmd[idx + 1] == "fast"

    with pytest.raises(pack.PackError, match="不支持的压缩级别"):
        pack.build_release_command(
            bundle_dir=None,
            model_id="thin-remote",
            no_bundled_models=True,
            exclude_capture_runtime=True,
            archive_level="bogus",
            dist_dir=tmp_path / "dist",
        )

    rc = pack.main([
        "--no-bundled-models",
        "--archive-level",
        "balanced",
        "--no-model-hub-preset",
        "--no-emqx-preset",
        "--exclude-capture-runtime",
        "--dry-run",
    ])
    assert rc == 0
    plan = pack._parse_trailing_json(capsys.readouterr().out)
    assert plan is not None
    assert plan["archive_level"] == "balanced"
    bcmd = plan["build_command"]
    assert bcmd[bcmd.index("--archive-level") + 1] == "balanced"

    with pytest.raises(SystemExit) as exc_info:
        pack.main(["--no-bundled-models", "--archive-level", "bogus", "--dry-run"])
    assert exc_info.value.code == 2
