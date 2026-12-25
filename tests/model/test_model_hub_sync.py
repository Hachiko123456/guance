"""Tests for remote Model Hub configuration, incremental SHA-256 sync, and safe hot-switch."""
from __future__ import annotations

from dataclasses import replace as dc_replace
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import threading
from typing import Any

import pytest

from guance.application.controller import GuanceController
from guance.infrastructure.model.catalog import ModelCatalog
from guance.infrastructure.model.hub_preset import (
    DEFAULT_MODEL_HUB_FILENAME,
    load_model_hub_preset,
    load_model_hub_preset_file,
    redact_model_hub_config,
    save_model_hub_preset,
)
from guance.infrastructure.model.hub_sync import ModelHubSyncService, RemoteModelHubClient
from guance.ports.model_hub import (
    MODEL_HUB_ENV_VAR,
    ModelHubConfig,
    ModelHubError,
    ModelHubIndex,
)

ROOT = Path(__file__).resolve().parents[2]


def _load_publish_module():
    script = ROOT / "scripts" / "publish_model_hub.py"
    spec = importlib.util.spec_from_file_location("publish_model_hub_mod", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_dual_blade_bundle(
    root_dir: Path,
    *,
    model_id: str,
    shared_bytes: bytes,
    enemy_bytes: bytes,
    belief_bytes: bytes,
) -> Path:
    bundle = root_dir / model_id
    weights = bundle / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    shared_p = weights / "shared.onnx"
    enemy_p = weights / "u0080_batched.onnx"
    belief_p = weights / "dual_belief_v2.onnx"
    shared_p.write_bytes(shared_bytes)
    enemy_p.write_bytes(enemy_bytes)
    belief_p.write_bytes(belief_bytes)

    sha_shared = hashlib.sha256(shared_bytes).hexdigest()
    sha_enemy = hashlib.sha256(enemy_bytes).hexdigest()
    sha_belief = hashlib.sha256(belief_bytes).hexdigest()

    manifest = {
        "schema_version": 2,
        "protocol_version": 1,
        "model_id": model_id,
        "backend": "onnx",
        "provider": "danks_v5",
        "artifact": "weights/shared.onnx",
        "artifact_format": "onnx",
        "artifact_bytes": len(shared_bytes),
        "artifact_sha256": sha_shared,
        "input_contract": "CanonicalPublicGameView.v1",
        "output_contract": "CanonicalAdviceResult.v1",
        "runtime_contract": "danks.v5.dual_shared_blade.v1",
        "model_version": "danks-v5-test",
        "training_version": "test-run",
        "rules_version": "danks.gd-rules.c618f537.v1",
        "action_version": "danks_v5.action.v1",
        "environment_version": "danks_v5.environment.v1",
        "encoding_version": "danks_v5_schema_v3",
        "algorithm": "danks-v5-full-action-set",
        "architecture": "DanKSv5Net-v50-dual-shared",
        "runtime": "onnx",
        "classification": "evaluation_only",
        "readiness": {
            "experimental": True,
            "production_ready": False,
            "strength_claim": False,
        },
        "capabilities": {
            "recommend": True,
            "top_n": True,
            "complete_action": True,
            "next_token_policy": False,
            "beam_search": False,
            "belief": True,
            "search": True,
            "public_plus_self": True,
        },
    }
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (bundle / "SHA256SUMS").write_text(
        f"{sha_shared}  weights/shared.onnx\n"
        f"{sha_enemy}  weights/u0080_batched.onnx\n"
        f"{sha_belief}  weights/dual_belief_v2.onnx\n",
        encoding="utf-8",
    )
    return bundle


def _start_auth_range_server(serve_root: Path, *, expected_token: str) -> tuple[ThreadingHTTPServer, str, list[tuple[str, str, int]]]:
    requests_log: list[tuple[str, str, int]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            auth = self.headers.get("Authorization", "")
            if expected_token and auth != f"Bearer {expected_token}":
                requests_log.append((self.path, self.headers.get("Range", ""), 403))
                self.send_error(403)
                return
            rel = self.path.lstrip("/").split("?", 1)[0]
            target = (serve_root / rel).resolve()
            if not target.is_relative_to(serve_root.resolve()) or not target.is_file():
                requests_log.append((self.path, self.headers.get("Range", ""), 404))
                self.send_error(404)
                return
            data = target.read_bytes()
            range_hdr = self.headers.get("Range", "")
            if range_hdr.startswith("bytes=") and range_hdr.endswith("-"):
                start = int(range_hdr[len("bytes=") : -1])
                if 0 <= start < len(data):
                    chunk = data[start:]
                    requests_log.append((self.path, range_hdr, 206))
                    self.send_response(206)
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
            requests_log.append((self.path, range_hdr, 200))
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_port
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    return server, f"http://127.0.0.1:{port}", requests_log


def test_model_hub_preset_discovery_sealing_and_zero_secret_redaction(tmp_path: Path) -> None:
    secret_token = "ms-secret-token-xyz-987654321"
    cfg_ms = ModelHubConfig(
        provider="modelscope",
        repo_id="guance_user/danks-v5-models",
        revision="master",
        bearer_token=secret_token,
    )
    cfg_ms.validate()
    assert cfg_ms.resolved_base_url() == "https://modelscope.cn/models/guance_user/danks-v5-models/resolve/master"

    # Reject non-loopback plain HTTP by default.
    with pytest.raises(ModelHubError, match="allow_insecure_http"):
        ModelHubConfig(provider="generic_http", base_url="http://example.com/models").validate()

    # Seal portable_v1 preset -> plaintext token must NOT appear on disk.
    bundled_dir = tmp_path / "app" / "config"
    local_dir = tmp_path / "data" / "config"
    env_file = tmp_path / "override.json"

    bundled_file = save_model_hub_preset(bundled_dir / DEFAULT_MODEL_HUB_FILENAME, cfg_ms, protection="portable_v1")
    raw_disk = bundled_file.read_text(encoding="utf-8")
    assert secret_token not in raw_disk
    assert '"protection": "portable_v1"' in raw_disk

    reloaded = load_model_hub_preset(
        {"config_dir": local_dir},
        env={},
        app_base_dir=tmp_path / "app",
    )
    assert reloaded is not None
    assert reloaded.source == "bundled_preset"
    assert reloaded.bearer_token == secret_token
    assert reloaded.repo_id == "guance_user/danks-v5-models"

    # local_config takes precedence over bundled_preset; env overrides both.
    local_cfg = dc_replace(cfg_ms, repo_id="guance_user/local-override")
    save_model_hub_preset(local_dir / DEFAULT_MODEL_HUB_FILENAME, local_cfg, protection="plain")
    reloaded_local = load_model_hub_preset({"config_dir": local_dir}, env={}, app_base_dir=tmp_path / "app")
    assert reloaded_local is not None and reloaded_local.source == "local_config"
    assert reloaded_local.repo_id == "guance_user/local-override"

    env_cfg = dc_replace(cfg_ms, repo_id="guance_user/env-override")
    save_model_hub_preset(env_file, env_cfg, protection="portable_v1")
    reloaded_env = load_model_hub_preset(
        {"config_dir": local_dir},
        env={MODEL_HUB_ENV_VAR: str(env_file)},
        app_base_dir=tmp_path / "app",
    )
    assert reloaded_env is not None and reloaded_env.source == "env"
    assert reloaded_env.repo_id == "guance_user/env-override"

    redacted = redact_model_hub_config(reloaded_env)
    assert secret_token not in json.dumps(redacted)
    assert redacted["has_token"] is True
    assert redacted["endpoint"] == "https://modelscope.cn/models/guance_user/env-override/resolve/master"


def test_model_hub_sync_full_incremental_sha256_reuse_range_resume_and_tamper_rejection(tmp_path: Path) -> None:
    publish = _load_publish_module()
    src_root = tmp_path / "src_bundles"
    remote_root = tmp_path / "remote_repo"
    catalog_dir = tmp_path / "client" / "models" / "catalog"
    token = "hub-test-token-42"

    shared_v1 = b"SHARED_V1_" * 4096
    shared_v2 = b"SHARED_V2_" * 4096
    enemy_same = b"ENEMY_COMMON_" * 8192
    belief_same = b"BELIEF_COMMON_" * 2048

    b1 = _make_dual_blade_bundle(
        src_root,
        model_id="danks-v5-test-v1",
        shared_bytes=shared_v1,
        enemy_bytes=enemy_same,
        belief_bytes=belief_same,
    )
    publish.stage_bundle_to_directory(b1, remote_root, notes="initial")

    server, base_url, req_log = _start_auth_range_server(remote_root, expected_token=token)
    try:
        cfg = ModelHubConfig(
            provider="generic_http",
            base_url=base_url,
            bearer_token=token,
            auto_apply_latest=True,
        )
        ready_calls: list[tuple[str, bool]] = []
        active_id = [""]

        def _on_ready(mid: str, auto_apply: bool) -> str:
            ready_calls.append((mid, auto_apply))
            active_id[0] = mid
            return "switched"

        svc = ModelHubSyncService(
            cfg,
            catalog_dir,
            on_bundle_ready=_on_ready,
            active_model_id_provider=lambda: active_id[0],
        )

        # Pass 1: fresh thin client downloads v1 completely.
        snap1 = svc.sync_once()
        assert snap1.state == "up_to_date"
        assert snap1.latest_model_id == "danks-v5-test-v1"
        assert snap1.reused_bytes == 0
        assert (catalog_dir / "danks-v5-test-v1" / "weights" / "shared.onnx").read_bytes() == shared_v1
        assert ready_calls == [("danks-v5-test-v1", True)]

        # Pass 2: publish v2 changing ONLY shared.onnx; pre-seed half .part to verify Range 206 resume.
        b2 = _make_dual_blade_bundle(
            src_root,
            model_id="danks-v5-test-v2",
            shared_bytes=shared_v2,
            enemy_bytes=enemy_same,
            belief_bytes=belief_same,
        )
        publish.stage_bundle_to_directory(b2, remote_root, notes="retrained shared")
        part_file = catalog_dir.parent / ".hub_staging" / "danks-v5-test-v2" / "weights" / "shared.onnx.part"
        part_file.parent.mkdir(parents=True, exist_ok=True)
        half = len(shared_v2) // 2
        part_file.write_bytes(shared_v2[:half])

        req_log.clear()
        snap2 = svc.sync_once()
        assert snap2.state == "up_to_date"
        assert snap2.latest_model_id == "danks-v5-test-v2"
        assert snap2.reused_bytes >= len(enemy_same) + len(belief_same)
        assert (catalog_dir / "danks-v5-test-v2" / "weights" / "shared.onnx").read_bytes() == shared_v2
        assert (catalog_dir / "danks-v5-test-v2" / "weights" / "u0080_batched.onnx").read_bytes() == enemy_same

        requested_paths = [p for p, _rng, _st in req_log]
        assert not any("u0080_batched.onnx" in p for p in requested_paths)
        assert not any("dual_belief_v2.onnx" in p for p in requested_paths)
        assert any(
            "danks-v5-test-v2/weights/shared.onnx" in p and rng == f"bytes={half}-" and st == 206
            for p, rng, st in req_log
        )

        # Pass 3: tamper remote weight bytes -> fail-closed HUB_HASH_MISMATCH, catalog untouched.
        b3 = _make_dual_blade_bundle(
            src_root,
            model_id="danks-v5-test-v3-tampered",
            shared_bytes=b"SHARED_V3_" * 2048,
            enemy_bytes=enemy_same,
            belief_bytes=belief_same,
        )
        publish.stage_bundle_to_directory(b3, remote_root)
        tampered_target = remote_root / "danks-v5-test-v3-tampered" / "weights" / "shared.onnx"
        tampered_target.write_bytes(b"TAMPERED!!" * 2048)

        snap3 = svc.sync_once()
        assert snap3.state == "error"
        assert snap3.last_error == "HUB_HASH_MISMATCH"
        assert not (catalog_dir / "danks-v5-test-v3-tampered").exists()

        # Pass 4: incompatible runtime_contract -> rejected BEFORE downloading any weight file.
        idx_path = remote_root / "index.json"
        idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
        idx_doc["models"][0]["model_id"] = "danks-v99-future"
        idx_doc["models"][0]["bundle_dir"] = "danks-v99-future"
        idx_doc["models"][0]["runtime_contract"] = "danks.v99.future.v1"
        idx_doc["latest_model_id"] = "danks-v99-future"
        idx_path.write_text(json.dumps(idx_doc, ensure_ascii=False, indent=2), encoding="utf-8")

        req_log.clear()
        snap4 = svc.sync_once()
        assert snap4.state == "error"
        assert snap4.last_error == "HUB_INCOMPATIBLE_CONTRACT"
        assert [p for p, _r, _s in req_log] == ["/index.json"]

        # Pass 5: wrong bearer token fails closed with HUB_AUTH_FAILED.
        bad_svc = ModelHubSyncService(dc_replace(cfg, bearer_token="wrong-token"), catalog_dir)
        snap5 = bad_svc.sync_once()
        assert snap5.state == "error"
        assert snap5.last_error == "HUB_AUTH_FAILED"
    finally:
        server.shutdown()
        server.server_close()


def test_controller_remote_model_ready_switches_idle_and_defers_while_running(tmp_path: Path) -> None:
    from guance.infrastructure.model.manifest import ModelBundle

    class _StubSignal:
        def connect(self, _cb: Any) -> None:
            pass

    class _FakeViewModel:
        def __init__(self) -> None:
            self.running = False
            self.demoMode = False
            self.statuses: list[dict[str, Any]] = []
            self.catalog_updates: list[tuple[Any, ...]] = []
            self._signals: dict[str, _StubSignal] = {}

        def __getattr__(self, name: str) -> Any:
            if name.endswith("Requested") or name.endswith("Changed"):
                return self._signals.setdefault(name, _StubSignal())
            if name.startswith(("set_", "restore_", "apply_")):
                return lambda *_a, **_kw: None
            raise AttributeError(name)

        def apply_status(self, data: dict[str, Any]) -> None:
            self.statuses.append(dict(data))

        def apply_table_state(self, _data: dict[str, Any]) -> None:
            pass

        def apply_observation(self, _data: dict[str, Any]) -> None:
            pass

        def apply_advice(self, _data: dict[str, Any]) -> None:
            pass

        def clear_advice(self, _reason: str = "", **_kw: Any) -> None:
            pass

        def append_log(self, _entry: dict[str, Any]) -> None:
            pass

        def set_model_selection_generation(self, _gen: int) -> None:
            pass

        def set_catalog(self, *args: Any, **kwargs: Any) -> None:
            self.catalog_updates.append((args, kwargs))

    class _FakeClient:
        def __init__(self, source: Any, *, on_status: Any, **_kw: Any) -> None:
            self.source = Path(source)
            self._on_status = on_status
            self.started = False
            self.closed = False

        def start(self) -> None:
            self.started = True
            self._on_status({"model_status": "ready", "message": "ok", "metadata": {"provider": "danks_v5"}})

        def invalidate(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    class _FakeRuntime:
        def __init__(self) -> None:
            self.running = False

        def stop(self) -> dict[str, Any]:
            self.running = False
            return {"ok": True, "state": "stopped"}

        def close(self) -> None:
            self.running = False

    models_dir = tmp_path / "models"
    catalog_dir = models_dir / "catalog"
    active_file = models_dir / "active_model.json"
    _make_dual_blade_bundle(
        catalog_dir,
        model_id="danks-v5-remote-v1",
        shared_bytes=b"S1" * 1024,
        enemy_bytes=b"E1" * 1024,
        belief_bytes=b"B1" * 512,
    )
    paths = {
        "data_dir": tmp_path,
        "config_dir": tmp_path / "config",
        "logs_dir": tmp_path / "logs",
        "cert_dir": tmp_path / "config" / "mitmproxy",
        "runtime_dir": tmp_path / "runtime",
        "exports_dir": tmp_path / "exports",
        "models_dir": models_dir,
        "catalog_dir": catalog_dir,
        "active_model_file": active_file,
        "root_dir": tmp_path,
    }
    for p in (paths["config_dir"], paths["logs_dir"], paths["exports_dir"], catalog_dir):
        p.mkdir(parents=True, exist_ok=True)

    catalog = ModelCatalog(catalog_dir, active_file, root=models_dir)
    vm = _FakeViewModel()
    runtime = _FakeRuntime()
    created: list[_FakeClient] = []

    def _client_factory(source: Any, **kw: Any) -> _FakeClient:
        cli = _FakeClient(source, **kw)
        created.append(cli)
        return cli

    controller = GuanceController(
        vm,
        paths=paths,
        runtime_factory=lambda *_a, **_kw: runtime,
        catalog=catalog,
        model_client_factory=_client_factory,
    )
    controller._runtime = runtime
    try:
        # 1) Thin client starts with no selection -> idle remote sync activates immediately.
        assert controller.active_catalog_model_id() == ""
        outcome_idle = controller.handle_remote_model_ready("danks-v5-remote-v1", auto_apply=True)
        assert outcome_idle == "switched"
        assert controller.active_catalog_model_id() == "danks-v5-remote-v1"
        assert any(cli.started for cli in created)

        # 2) While capture is running, v2 must NOT switch mid-game -> defers until post-game/stop.
        _make_dual_blade_bundle(
            catalog_dir,
            model_id="danks-v5-remote-v2",
            shared_bytes=b"S2" * 1024,
            enemy_bytes=b"E1" * 1024,
            belief_bytes=b"B1" * 512,
        )
        runtime.running = True
        vm.running = True
        notified: list[str] = []

        class _FakeHub:
            def notify_pending_switch_applied(self, model_id: str) -> None:
                notified.append(model_id)

        controller.attach_model_hub(_FakeHub())
        outcome_busy = controller.handle_remote_model_ready("danks-v5-remote-v2", auto_apply=True)
        assert outcome_busy == "deferred_after_game"
        assert controller.active_catalog_model_id() == "danks-v5-remote-v1"

        # Post-game switch applies cleanly and notifies hub.
        assert controller._apply_pending_hot_switch(async_run=False) is True
        assert controller.active_catalog_model_id() == "danks-v5-remote-v2"
        assert notified == ["danks-v5-remote-v2"]
    finally:
        controller.close()


def test_publish_model_hub_cli_init_config_never_prints_secret(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    publish = _load_publish_module()
    cfg_out = tmp_path / "model_hub.json"
    rc = publish.main([
        "--init-config",
        "--modelscope", "alice/guance-v5-models",
        "--token", "super-secret-ms-token-999",
        "--config-out", str(cfg_out),
    ])
    assert rc == 0
    captured = capsys.readouterr()
    assert "super-secret-ms-token-999" not in captured.out
    assert "super-secret-ms-token-999" not in cfg_out.read_text(encoding="utf-8")
    loaded = load_model_hub_preset_file(cfg_out)
    assert loaded.provider == "modelscope"
    assert loaded.repo_id == "alice/guance-v5-models"
    assert loaded.bearer_token == "super-secret-ms-token-999"


def test_one_click_publish_to_modelscope_public_generates_token_free_client_config(tmp_path: Path) -> None:
    import subprocess

    publish = _load_publish_module()
    bundle = _make_dual_blade_bundle(
        tmp_path / "src",
        model_id="danks-v5-public-v1",
        shared_bytes=b"PUB_SHARED_" * 1024,
        enemy_bytes=b"PUB_ENEMY_" * 1024,
        belief_bytes=b"PUB_BELIEF_" * 512,
    )
    cache_root = tmp_path / "cache"
    cfg_out = tmp_path / "client" / "model_hub.json"
    upload_token = "upload-only-secret-token-777"
    recorded_cmds: list[tuple[list[str], dict[str, str]]] = []

    def _fake_runner(cmd: list[str], *, cwd: Path, env: dict[str, str], **_kw: Any):
        recorded_cmds.append((list(cmd), dict(env)))
        if "clone" in cmd:
            target = Path(cmd[-1])
            (target / ".git").mkdir(parents=True, exist_ok=True)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "status" in cmd and "--porcelain" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="A index.json\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    res = publish.publish_to_modelscope(
        repo_id="myuser/guance-public-models",
        bundle_dir=bundle,
        token=upload_token,
        notes="public release v1",
        cache_root=cache_root,
        private_repo=False,
        config_out=cfg_out,
        runner=_fake_runner,
    )
    assert res["pushed"] is True
    assert res["private"] is False
    assert res["latest_model_id"] == "danks-v5-public-v1"

    # Upload token must NEVER appear in any git CLI argument (only in ephemeral GIT_ASKPASS env)
    network_cmds = [cmd for cmd, _env in recorded_cmds if "clone" in cmd or "push" in cmd]
    assert len(network_cmds) >= 2
    for cmd in network_cmds:
        assert cmd[:3] == ["git", "-c", "credential.helper="]
    for cmd, env in recorded_cmds:
        assert all(upload_token not in part for part in cmd)
        assert env.get("GIT_LFS_SKIP_SMUDGE") == "1"
        assert env.get("GCM_INTERACTIVE") == "never"
        assert env.get("GIT_ASKPASS")

    # .gitattributes tracks *.onnx in Git LFS and protects raw bytes of manifest.json / SHA256SUMS
    repo_dir = Path(res["cache_repo_dir"])
    attrs_text = (repo_dir / ".gitattributes").read_text(encoding="utf-8")
    assert "*.onnx filter=lfs" in attrs_text
    assert "manifest.json -text" in attrs_text
    assert "SHA256SUMS -text" in attrs_text
    assert any(cmd[-3:] == ["core.autocrlf", "false"] or cmd[-2:] == ["core.autocrlf", "false"] for cmd, _env in recorded_cmds)
    idx = ModelHubIndex.from_dict(json.loads((repo_dir / "index.json").read_text(encoding="utf-8")))
    assert idx.latest_model_id == "danks-v5-public-v1"
    # Staged manifest.json & SHA256SUMS must be canonical LF and match index.json sizes/hashes exactly
    staged_dir = repo_dir / "danks-v5-public-v1"
    for fname in ("manifest.json", "SHA256SUMS"):
        raw_bytes = (staged_dir / fname).read_bytes()
        assert b"\r\n" not in raw_bytes
        f_spec = next(f for f in idx.models[0].files if f.path == fname)
        assert f_spec.bytes == len(raw_bytes)
        assert f_spec.sha256 == hashlib.sha256(raw_bytes).hexdigest()

    # Public client config must contain ZERO upload token
    raw_client_cfg = cfg_out.read_text(encoding="utf-8")
    assert upload_token not in raw_client_cfg
    loaded = load_model_hub_preset_file(cfg_out)
    assert loaded.provider == "modelscope"
    assert loaded.repo_id == "myuser/guance-public-models"
    assert loaded.bearer_token == ""


def test_publisher_auth_dpapi_storage_and_saved_publish_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import subprocess
    import sys

    publish = _load_publish_module()

    # Default publisher auth path MUST reside strictly outside the repository tree.
    default_path = publish.default_publisher_auth_path().resolve()
    repo_root = Path(__file__).resolve().parents[2].resolve()
    assert not default_path.is_relative_to(repo_root)

    auth_file = tmp_path / "user_profile" / "modelscope.json"
    upload_token = "ms-write-token-secret-xyz-42"

    # 1. Save via CLI without printing or storing plaintext token on Windows.
    rc_save = publish.main([
        "--save-publisher-auth",
        "--modelscope", "Hachikoo/guandan-model",
        "--token", upload_token,
        "--auth-file", str(auth_file),
    ])
    assert rc_save == 0
    save_out = capsys.readouterr().out
    assert upload_token not in save_out
    assert auth_file.is_file()
    raw_auth_text = auth_file.read_text(encoding="utf-8")
    if sys.platform == "win32":
        assert upload_token not in raw_auth_text
        assert '"protection": "dpapi"' in raw_auth_text

    # 2. --show-publisher-auth returns redacted metadata only.
    rc_show = publish.main(["--show-publisher-auth", "--auth-file", str(auth_file)])
    assert rc_show == 0
    show_out = capsys.readouterr().out
    assert upload_token not in show_out
    show_doc = json.loads(show_out)
    assert show_doc["configured"] is True
    assert show_doc["repo_id"] == "Hachikoo/guandan-model"
    assert show_doc["has_token"] is True

    # 3. Bare --publish-modelscope loads saved repo_id + decrypted token automatically.
    bundle = _make_dual_blade_bundle(
        tmp_path / "src",
        model_id="danks-v5-saved-auth-v1",
        shared_bytes=b"SAVED_SHARED_" * 512,
        enemy_bytes=b"SAVED_ENEMY_" * 512,
        belief_bytes=b"SAVED_BELIEF_" * 256,
    )
    cfg_out = tmp_path / "client" / "model_hub.json"
    seen_tokens: list[str] = []

    def _fake_runner(cmd: list[str], *, cwd: Path, env: dict[str, str], **_kw: Any):
        seen_tokens.append(str(env.get("GUANCE_GIT_ASKPASS_TOKEN") or ""))
        if "clone" in cmd:
            target = Path(cmd[-1])
            (target / ".git").mkdir(parents=True, exist_ok=True)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "status" in cmd and "--porcelain" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="A index.json\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(publish.subprocess, "run", _fake_runner)
    monkeypatch.delenv("MODELSCOPE_API_TOKEN", raising=False)
    monkeypatch.delenv("GUANCE_MODEL_HUB_TOKEN", raising=False)

    rc_pub = publish.main([
        "--publish-modelscope",
        "--bundle", str(bundle),
        "--auth-file", str(auth_file),
        "--cache-root", str(tmp_path / "cache"),
        "--config-out", str(cfg_out),
    ])
    assert rc_pub == 0
    pub_out = capsys.readouterr().out
    assert upload_token not in pub_out
    pub_doc = json.loads(pub_out)
    assert pub_doc["repo_id"] == "Hachikoo/guandan-model"
    assert pub_doc["pushed"] is True
    assert seen_tokens and all(t == upload_token for t in seen_tokens)

    # Client config remains token-free for public repo.
    loaded_client = load_model_hub_preset_file(cfg_out)
    assert loaded_client.repo_id == "Hachikoo/guandan-model"
    assert loaded_client.bearer_token == ""

    # 4. --delete-publisher-auth cleans up cleanly.
    rc_del = publish.main(["--delete-publisher-auth", "--auth-file", str(auth_file)])
    assert rc_del == 0
    assert not auth_file.exists()
    capsys.readouterr()
    rc_show2 = publish.main(["--show-publisher-auth", "--auth-file", str(auth_file)])
    assert rc_show2 == 0
    assert json.loads(capsys.readouterr().out)["configured"] is False
