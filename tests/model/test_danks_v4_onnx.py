"""Tests for DanKS v4 (v45) pure-ONNX provider, adapter, security fail-closed gates, and worker IPC.

Zero PyTorch imports: every test in this file runs cleanly in strict Torch-blocked isolation.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from guance.contracts import (
    ADVICE_CONTRACT,
    CanonicalAdviceResult,
    CanonicalPublicGameView,
    CurrentWinningDeclarationFact,
    DeclaredFacts,
    PUBLIC_GAME_CONTRACT,
    PublicRecommendationRequestV2,
    RequestIdentity,
    validate_advice_for_view,
)
from guance.infrastructure.model.catalog import ModelCatalog, scan_catalog
from guance.infrastructure.model.client import InferenceClient
from guance.infrastructure.model.danks_v4.adapter import (
    WIRE_COMBO_TO_NAME,
    danks_seat,
    declaration_interpretations,
    infer_v4_rank_wire,
    is_red_wild_wire,
    prepare_v4_turn,
    validate_danks_history_provenance,
)
from guance.infrastructure.model.danks_v4.onnx_runtime import (
    DanksV4LoaderError,
    EXPECTED_SEMANTIC_METADATA,
    MAX_ONNX_V4_MODEL_BYTES,
    OnnxDanKSv4Model,
    load_onnx_v4_model,
    verify_v4_vendor_manifest,
)
from guance.infrastructure.model.danks_v4.provider import (
    DANKS_V4_ACTION_VERSION,
    DANKS_V4_ALGORITHM,
    DANKS_V4_ARCHITECTURE,
    DANKS_V4_ARTIFACT_FORMAT,
    DANKS_V4_BACKEND,
    DANKS_V4_ENCODING_VERSION,
    DANKS_V4_ENVIRONMENT_VERSION,
    DANKS_V4_EXPECTED_READINESS,
    DANKS_V4_FACTS_CONTRACT,
    DANKS_V4_INPUT_CONTRACT,
    DANKS_V4_PROVIDER,
    DANKS_V4_RULES_VERSION,
    DANKS_V4_RUNTIME,
    DANKS_V4_RUNTIME_CONTRACT,
    DANKS_V4_SCORE_KIND,
    DanksV4Advisor,
    DanksV4Provider,
    build_bundle,
)
from guance.infrastructure.model.danks_v4.vendor import schema
from guance.infrastructure.model.errors import ModelBackendError
from guance.infrastructure.model.manifest import ModelBundle, ModelManifest, load_bundle
from guance.infrastructure.model.package_assets import _validated_packaged_catalog_bundle
from guance.infrastructure.model.registry import default_registry
from guance.ports.model import DANKS_PROVIDERS
from guance.public_state_contract import PublicDeclaration

ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = ROOT / "tests" / "fixtures" / "danks_v3"
V45_LOCAL_BUNDLE = ROOT / "local_data" / "models" / "catalog" / "danks-v4-v45-phase3-100k-onnx"


def _sample_manifest_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": 2,
        "protocol_version": 1,
        "model_id": "danks-v4-test-onnx",
        "backend": DANKS_V4_BACKEND,
        "provider": DANKS_V4_PROVIDER,
        "artifact": "weights/v45.onnx",
        "artifact_format": DANKS_V4_ARTIFACT_FORMAT,
        "artifact_sha256": "a" * 64,
        "artifact_bytes": 1024,
        "input_contract": DANKS_V4_INPUT_CONTRACT,
        "output_contract": ADVICE_CONTRACT,
        "runtime_contract": DANKS_V4_FACTS_CONTRACT,
        "model_version": DANKS_V4_ENCODING_VERSION,
        "training_version": "v45-test",
        "rules_version": DANKS_V4_RULES_VERSION,
        "action_version": DANKS_V4_ACTION_VERSION,
        "environment_version": DANKS_V4_ENVIRONMENT_VERSION,
        "encoding_version": DANKS_V4_ENCODING_VERSION,
        "algorithm": DANKS_V4_ALGORITHM,
        "architecture": DANKS_V4_ARCHITECTURE,
        "runtime": DANKS_V4_RUNTIME,
        "classification": "experimental",
        "readiness": dict(DANKS_V4_EXPECTED_READINESS),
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
    base.update(overrides)
    return base


def _load_sample_views() -> list[tuple[str, CanonicalPublicGameView, DeclaredFacts]]:
    doc = json.loads((FIXTURES_DIR / "samples_32.json").read_text(encoding="utf-8"))
    out: list[tuple[str, CanonicalPublicGameView, DeclaredFacts]] = []
    for row in doc["samples"]:
        obs = row["observation"]
        view = CanonicalPublicGameView.from_dict(obs)
        cf = row.get("current_winning_declaration_fact") or {}
        if not obs["free_lead"] and cf.get("status") == "known":
            decl_fact = CurrentWinningDeclarationFact(
                status="known",
                declaration=PublicDeclaration.from_dict(cf["declaration"]),
            )
        else:
            decl_fact = CurrentWinningDeclarationFact(status="absent")
        facts = DeclaredFacts(
            schema="Guandan.DeclaredFacts.v2",
            current_winning_declaration=decl_fact,
            history_origin="synthetic_normal_entry",
            public_history_complete="known",
            history_complete_value=True,
            transport_contiguous="known",
            transport_value=True,
        )
        out.append((str(row["sample_id"]), view, facts))
    return out


# ---------------------------------------------------------------------------
# 1. Architecture, Vendor Manifest, and Registry Guards
# ---------------------------------------------------------------------------


def test_danks_v4_vendor_manifest_and_schema_fingerprint():
    info = verify_v4_vendor_manifest()
    assert info["files"] == 3
    assert info["schema_version"] == "danks_v4_schema_v2"
    assert info["schema_sha256"] == schema.SCHEMA_SHA256
    assert schema.STATE_DIM == 582
    assert schema.ACTION_DIM == 128
    assert schema.HISTORY_LEN == 64
    assert schema.HISTORY_DIM == 38


def test_danks_v4_provider_and_registry_import_without_numpy_torch_or_onnx():
    code = r"""
import builtins
blocked = {"numpy", "torch", "onnx", "onnxruntime"}
real_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.partition(".")[0] in blocked:
        raise AssertionError("heavy runtime imported eagerly: " + name)
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded
from guance.infrastructure.model.registry import default_registry
from guance.infrastructure.model.danks_v4 import DanksV4Provider
reg = default_registry()
assert "danks_v4" in reg._providers
assert isinstance(reg._providers["danks_v4"], DanksV4Provider)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_danks_providers_set_includes_v3_and_v4():
    assert "danks_v3" in DANKS_PROVIDERS
    assert "danks_v4" in DANKS_PROVIDERS
    reg = default_registry()
    assert "danks_v4" in reg._providers


# ---------------------------------------------------------------------------
# 2. Adapter Correctness (CCW->CW, Fixed Combo 10/11, Copy-Bit Red Wilds)
# ---------------------------------------------------------------------------


def test_adapter_wire_combo_mapping_and_red_wild_copy_bits():
    assert WIRE_COMBO_TO_NAME[8] == "Bomb"
    assert WIRE_COMBO_TO_NAME[9] == "StraightFlush"
    assert WIRE_COMBO_TO_NAME[10] == "Bomb"
    assert WIRE_COMBO_TO_NAME[11] == "FourKings"

    # Heart level=2: copy 0 = (0 << 8) | (2 << 4) | 2 = 0x22, copy 1 = (1 << 8) | (2 << 4) | 2 = 0x122
    heart_2_copy0 = (2 << 4) | 2
    heart_2_copy1 = (1 << 8) | (2 << 4) | 2
    spade_2_copy0 = (1 << 4) | 2
    assert is_red_wild_wire(heart_2_copy0, 2) is True
    assert is_red_wild_wire(heart_2_copy1, 2) is True
    assert is_red_wild_wire(spade_2_copy0, 2) is False

    # Rank inference for 6-card bomb (combo_type=10) with copy-1 wild + 5 naturals of rank 9
    cards_6bomb = [
        (1 << 4) | 9,
        (2 << 4) | 9,
        (3 << 4) | 9,
        (4 << 4) | 9,
        (1 << 8) | (1 << 4) | 9,
        heart_2_copy1,
    ]
    assert infer_v4_rank_wire(10, cards_6bomb, 2) == "9"
    # Rank inference for FourKings (combo_type=11)
    assert infer_v4_rank_wire(11, [14, 270, 15, 271], 2) == "RJ"


def test_adapter_seat_reflection_matches_relative_order():
    for my_wire in range(4):
        my_cw = danks_seat(my_wire)
        for rel_off in range(4):
            wire_target = (my_wire - rel_off) % 4
            cw_target = (my_cw + rel_off) % 4
            assert danks_seat(wire_target) == cw_target


# ---------------------------------------------------------------------------
# 3. Manifest Validation & Security Fail-Closed Tests
# ---------------------------------------------------------------------------


def test_provider_validate_accepts_valid_manifest_and_rejects_bad_contracts():
    provider = DanksV4Provider()
    valid = ModelManifest.from_dict(_sample_manifest_dict())
    provider.validate(valid)
    provider.validate_discovery(valid)

    valid_v4_contract = ModelManifest.from_dict(
        _sample_manifest_dict(runtime_contract=DANKS_V4_RUNTIME_CONTRACT)
    )
    provider.validate(valid_v4_contract)

    # Reject wrong backend/runtime/format/claims/version
    with pytest.raises(ModelBackendError) as exc:
        provider.validate(ModelManifest.from_dict(_sample_manifest_dict(backend="torch", runtime="torch")))
    assert exc.value.code == "BACKEND_UNSUPPORTED"

    with pytest.raises(ModelBackendError) as exc:
        provider.validate(ModelManifest.from_dict(_sample_manifest_dict(runtime="torch")))
    assert exc.value.code == "RUNTIME_UNSUPPORTED"

    with pytest.raises(ModelBackendError) as exc:
        provider.validate(ModelManifest.from_dict(_sample_manifest_dict(artifact_format="pt")))
    assert exc.value.code == "MODEL_VERSION_UNSUPPORTED"

    with pytest.raises(ModelBackendError) as exc:
        provider.validate(ModelManifest.from_dict(_sample_manifest_dict(classification="production")))
    assert exc.value.code == "CLAIM_UNSUPPORTED"

    with pytest.raises(ModelBackendError) as exc:
        provider.validate(
            ModelManifest.from_dict(
                _sample_manifest_dict(
                    readiness={"experimental": True, "production_ready": True, "strength_claim": False}
                )
            )
        )
    assert exc.value.code == "CLAIM_UNSUPPORTED"

    with pytest.raises(ModelBackendError) as exc:
        provider.validate(ModelManifest.from_dict(_sample_manifest_dict(architecture="WrongArch")))
    assert exc.value.code == "MODEL_VERSION_UNSUPPORTED"


def test_onnx_v4_loader_security_and_contract_fail_closed(tmp_path: Path, monkeypatch):
    dummy = tmp_path / "model.onnx"
    payload = b"not-a-valid-onnx-protobuf"
    dummy.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    # 1. Reject cuda request
    with pytest.raises(DanksV4LoaderError) as exc:
        load_onnx_v4_model(dummy, expected_sha256=digest, requested_device="cuda")
    assert exc.value.code == "MODEL_UNAVAILABLE"

    # 2. Reject missing file
    with pytest.raises(DanksV4LoaderError) as exc:
        load_onnx_v4_model(tmp_path / "missing.onnx", expected_sha256=digest)
    assert exc.value.code == "MODEL_SOURCE_INVALID"

    # 3. Reject reparse point
    monkeypatch.setattr(
        "guance.infrastructure.model.danks_v4.onnx_runtime.is_reparse_point",
        lambda p: p == dummy,
    )
    with pytest.raises(DanksV4LoaderError) as exc:
        load_onnx_v4_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_SOURCE_INVALID"
    monkeypatch.undo()

    # 4. Reject empty file
    empty = tmp_path / "empty.onnx"
    empty.write_bytes(b"")
    with pytest.raises(DanksV4LoaderError) as exc:
        load_onnx_v4_model(empty, expected_sha256=hashlib.sha256(b"").hexdigest())
    assert exc.value.code == "MODEL_CHECKPOINT_INVALID"

    # 5. Reject oversized file (> MAX_ONNX_V4_MODEL_BYTES)
    monkeypatch.setattr(
        "guance.infrastructure.model.danks_v4.onnx_runtime.MAX_ONNX_V4_MODEL_BYTES",
        8,
    )
    with pytest.raises(DanksV4LoaderError) as exc:
        load_onnx_v4_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_CHECKPOINT_INVALID"
    monkeypatch.undo()

    # 6. Reject SHA-256 mismatch
    with pytest.raises(DanksV4LoaderError) as exc:
        load_onnx_v4_model(dummy, expected_sha256="0" * 64)
    assert exc.value.code == "MODEL_SOURCE_IDENTITY_MISMATCH"

    # 7. Reject corrupt ONNX protobuf payload
    with pytest.raises(DanksV4LoaderError) as exc:
        load_onnx_v4_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_CHECKPOINT_INVALID"


def test_onnx_v4_loader_rejects_tampered_metadata_and_bad_io(tmp_path: Path, monkeypatch):
    dummy = tmp_path / "fake.onnx"
    payload = b"fake-onnx-bytes"
    dummy.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    class _FakeSession:
        def __init__(self, meta_map, inputs, outputs, run_fn=None):
            self._meta_map = meta_map
            self._inputs = inputs
            self._outputs = outputs
            self._run_fn = run_fn

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map=self._meta_map)

        def get_inputs(self):
            return self._inputs

        def get_outputs(self):
            return self._outputs

        def run(self, names, feed):
            if self._run_fn is not None:
                return self._run_fn(names, feed)
            n = feed["flat_actions"].shape[0]
            return [np.zeros((n,), dtype=np.float32), np.zeros((1,), dtype=np.float32)]

    good_inputs = [
        SimpleNamespace(name="state_vec", type="tensor(float)", shape=[1, schema.STATE_DIM]),
        SimpleNamespace(name="history_seq", type="tensor(float)", shape=[1, schema.HISTORY_LEN, schema.HISTORY_DIM]),
        SimpleNamespace(name="flat_actions", type="tensor(float)", shape=["num_actions", schema.ACTION_DIM]),
    ]
    good_outputs = [
        SimpleNamespace(name="logits", type="tensor(float)", shape=["num_actions"]),
        SimpleNamespace(name="v_pub", type="tensor(float)", shape=[1]),
    ]

    def _install_fake_ort(session_obj):
        fake_ort = SimpleNamespace(
            __version__="1.32.0-test",
            ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0),
            GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99),
            SessionOptions=lambda: SimpleNamespace(),
            InferenceSession=lambda raw, sess_options=None, providers=None: session_obj,
        )
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    # Tampered schema_sha256 -> MODEL_VERSION_UNSUPPORTED
    bad_meta = {**EXPECTED_SEMANTIC_METADATA, "schema_sha256": "0" * 64}
    _install_fake_ort(_FakeSession(bad_meta, good_inputs, good_outputs))
    with pytest.raises(DanksV4LoaderError) as exc:
        load_onnx_v4_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_VERSION_UNSUPPORTED"

    # Bad I/O shape (static instead of dynamic num_actions) -> MODEL_CHECKPOINT_INVALID
    bad_inputs = [
        good_inputs[0],
        good_inputs[1],
        SimpleNamespace(name="flat_actions", type="tensor(float)", shape=[10, schema.ACTION_DIM]),
    ]
    _install_fake_ort(_FakeSession(EXPECTED_SEMANTIC_METADATA, bad_inputs, good_outputs))
    with pytest.raises(DanksV4LoaderError) as exc:
        load_onnx_v4_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_CHECKPOINT_INVALID"

    # Non-finite probe output -> MODEL_WEIGHTS_INVALID
    _install_fake_ort(
        _FakeSession(
            EXPECTED_SEMANTIC_METADATA,
            good_inputs,
            good_outputs,
            run_fn=lambda _names, feed: [
                np.full((feed["flat_actions"].shape[0],), np.nan, dtype=np.float32),
                np.zeros((1,), dtype=np.float32),
            ],
        )
    )
    with pytest.raises(DanksV4LoaderError) as exc:
        load_onnx_v4_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_WEIGHTS_INVALID"

    # Valid session rejects NaN inputs and N=0 actions in forward()
    _install_fake_ort(_FakeSession(EXPECTED_SEMANTIC_METADATA, good_inputs, good_outputs))
    model = load_onnx_v4_model(dummy, expected_sha256=digest)
    s = np.zeros((1, schema.STATE_DIM), dtype=np.float32)
    h = np.zeros((1, schema.HISTORY_LEN, schema.HISTORY_DIM), dtype=np.float32)
    a = np.zeros((2, schema.ACTION_DIM), dtype=np.float32)
    logits, v_pub = model.forward(s, h, a)
    assert logits.shape == (2,) and v_pub == 0.0

    with pytest.raises(ValueError, match="non-finite"):
        s_nan = s.copy()
        s_nan[0, 0] = np.nan
        model.forward(s_nan, h, a)

    with pytest.raises(ValueError, match="flat_actions shape"):
        model.forward(s, h, np.zeros((0, schema.ACTION_DIM), dtype=np.float32))


# ---------------------------------------------------------------------------
# 4. Packaging & Integration Contract Checks
# ---------------------------------------------------------------------------


def test_build_release_supports_danks_v4_onnx_profile(tmp_path: Path):
    sys.path.insert(0, str(ROOT))
    from scripts.build_release import (
        PROFILE_DANKS_CPU,
        PROFILE_DANKS_ONNX,
        bundle_provider_runtimes,
        is_skipped_catalog_bundle,
    )

    onnx_runtimes = bundle_provider_runtimes(PROFILE_DANKS_ONNX)
    assert onnx_runtimes["danks_v4"] == ("onnx", 2)
    assert onnx_runtimes["danks_v3"] == ("onnx", 2)

    cpu_runtimes = bundle_provider_runtimes(PROFILE_DANKS_CPU)
    assert "danks_v4" not in cpu_runtimes

    # A valid danks_v4/onnx bundle is skipped under danks-cpu and accepted under danks-onnx
    bdir = tmp_path / "v4_bundle"
    bdir.mkdir()
    (bdir / "manifest.json").write_text(
        json.dumps(_sample_manifest_dict()),
        encoding="utf-8",
    )
    assert is_skipped_catalog_bundle(bdir, profile=PROFILE_DANKS_CPU) is True
    assert is_skipped_catalog_bundle(bdir, profile=PROFILE_DANKS_ONNX) is False


# ---------------------------------------------------------------------------
# 5. Real Exported v45 ONNX Bundle End-to-End & Subprocess Worker Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (V45_LOCAL_BUNDLE / "manifest.json").is_file(),
    reason="local exported danks-v4-v45-phase3-100k-onnx bundle not present",
)
def test_real_v45_onnx_bundle_catalog_advisor_and_build_bundle(tmp_path: Path):
    # 1. Catalog discovery & package_assets validation
    scan = scan_catalog(V45_LOCAL_BUNDLE.parent)
    assert scan.problems == ()
    entry = next(e for e in scan.entries if e.model_id == "danks-v4-v45-phase3-100k-onnx")
    assert entry.provider == DANKS_V4_PROVIDER
    assert entry.backend == "onnx"
    assert len(_validated_packaged_catalog_bundle(V45_LOCAL_BUNDLE)) == 3

    # 2. Pure-ONNX build_bundle() round-trip (zero PyTorch)
    bundle = load_bundle(V45_LOCAL_BUNDLE)
    rebuilt = build_bundle(
        bundle.artifact_path,
        tmp_path / "rebuilt-v45-onnx",
        expected_sha256=bundle.manifest.artifact_sha256,
        model_id="danks-v4-rebuilt-test-onnx",
        model_version=bundle.manifest.model_version,
        training_version=bundle.manifest.training_version,
    )
    rebuilt.verify()

    # 3. End-to-end DanksV4Advisor on all 38 samples_32.json turns
    advisor = DanksV4Advisor(rebuilt, requested_device="cpu")
    meta = advisor.load()
    assert meta.provider == DANKS_V4_PROVIDER
    assert meta.backend == "onnx"
    assert meta.runtime == "onnx"
    assert meta.actual_device == "cpu"
    assert meta.device_evidence == "danks.v4.onnx.cpu"
    assert meta.score_kind == DANKS_V4_SCORE_KIND

    samples = _load_sample_views()
    assert len(samples) == 38
    try:
        for sample_id, view, facts in samples:
            result = advisor.recommend(view, f"test-{sample_id}", declared_facts=facts)
            assert result.status == "ready"
            assert result.provider == DANKS_V4_PROVIDER
            assert result.score_kind == DANKS_V4_SCORE_KIND
            assert 1 <= len(result.candidates) <= 5
            validate_advice_for_view(view, result, declared_facts=facts)
    finally:
        advisor.close()


@pytest.mark.skipif(
    not (V45_LOCAL_BUNDLE / "manifest.json").is_file(),
    reason="local exported danks-v4-v45-phase3-100k-onnx bundle not present",
)
def test_real_v45_onnx_subprocess_worker_roundtrip():
    statuses: queue.Queue[Any] = queue.Queue()
    results: queue.Queue[CanonicalAdviceResult] = queue.Queue()

    client = InferenceClient(
        V45_LOCAL_BUNDLE,
        on_result=results.put,
        on_status=statuses.put,
        timeout_seconds=10.0,
        threads=2,
        requested_device="cpu",
    )
    try:
        client.start()
        ready = None
        for _ in range(10):
            st = statuses.get(timeout=20.0)
            if st.get("model_status") == "ready":
                ready = st
                break
            if st.get("model_status") in ("error", "unavailable", "timeout"):
                pytest.fail(f"worker failed to load v45 ONNX: {st}")
        assert ready is not None
        assert ready.metadata.provider == DANKS_V4_PROVIDER
        assert ready.metadata.runtime == "onnx"
        assert ready.metadata.device_evidence == "danks.v4.onnx.cpu"

        samples = _load_sample_views()
        lead_sample = next((sid, v, f) for sid, v, f in samples if v.free_lead)
        follow_sample = next((sid, v, f) for sid, v, f in samples if not v.free_lead)

        for sid, view, facts in (lead_sample, follow_sample):
            req = PublicRecommendationRequestV2(
                RequestIdentity("", view.session_id, view.game_id, view.state_version),
                view,
                facts,
            )
            req_id = client.submit(req, timeout_seconds=10.0)
            assert isinstance(req_id, str) and req_id
            res = results.get(timeout=10.0)
            assert res.request_id == req_id
            assert res.status == "ready"
            assert res.provider == DANKS_V4_PROVIDER
            assert res.score_kind == DANKS_V4_SCORE_KIND
            assert res.candidates
            validate_advice_for_view(view, res, declared_facts=facts)

        # Verify per-turn failure (unverified provenance) degrades cleanly without killing worker
        _, bad_view, _ = lead_sample
        bad_facts = DeclaredFacts(
            schema="Guandan.DeclaredFacts.v2",
            current_winning_declaration=CurrentWinningDeclarationFact(status="absent"),
            history_origin="live_capture",
            public_history_complete="unsupported",
            history_complete_value=None,
            transport_contiguous="unsupported",
            transport_value=None,
        )
        bad_req = PublicRecommendationRequestV2(
            RequestIdentity("", bad_view.session_id, bad_view.game_id, bad_view.state_version),
            bad_view,
            bad_facts,
        )
        bad_id = client.submit(bad_req, timeout_seconds=10.0)
        bad_res = results.get(timeout=10.0)
        assert bad_res.request_id == bad_id
        assert bad_res.status == "unavailable"
        assert bad_res.error_code == "MODEL_INPUT_UNSUPPORTED"
        assert bad_res.provider == DANKS_V4_PROVIDER

        # Worker remains healthy on the next valid turn
        _, ok_view, ok_facts = follow_sample
        ok_req = PublicRecommendationRequestV2(
            RequestIdentity("", ok_view.session_id, ok_view.game_id, ok_view.state_version),
            ok_view,
            ok_facts,
        )
        ok_id = client.submit(ok_req, timeout_seconds=10.0)
        ok_res = results.get(timeout=10.0)
        assert ok_res.request_id == ok_id
        assert ok_res.status == "ready"
    finally:
        client.close()
