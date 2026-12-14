"""Tests for DanKS v5 (v50 / danks_v5_schema_v3) pure-ONNX provider, adapter, security gates,
golden PyTorch parity, real-capture Schema v3->v2 prefix parity, and worker IPC.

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
    PublicRecommendationRequestV2,
    RequestIdentity,
    validate_advice_for_view,
)
from guance.infrastructure.model.catalog import scan_catalog
from guance.infrastructure.model.client import InferenceClient
from guance.infrastructure.model.danks_v4.adapter import prepare_v4_turn
from guance.infrastructure.model.danks_v5.adapter import (
    WIRE_COMBO_TO_NAME,
    danks_seat,
    declaration_interpretations,
    infer_v5_rank_wire,
    is_red_wild_wire,
    prepare_v5_turn,
    validate_danks_history_provenance,
)
from guance.infrastructure.model.danks_v5.onnx_runtime import (
    DanksV5LoaderError,
    EXPECTED_SEMANTIC_METADATA,
    MAX_ONNX_V5_MODEL_BYTES,
    SCHEMA_SHA256,
    SCHEMA_VERSION,
    load_onnx_v5_model,
    verify_v5_vendor_manifest,
)
from guance.infrastructure.model.danks_v5.provider import (
    DANKS_V5_ACTION_VERSION,
    DANKS_V5_ALGORITHM,
    DANKS_V5_ARCHITECTURE,
    DANKS_V5_ARTIFACT_FORMAT,
    DANKS_V5_BACKEND,
    DANKS_V5_ENCODING_VERSION,
    DANKS_V5_ENVIRONMENT_VERSION,
    DANKS_V5_EXPECTED_READINESS,
    DANKS_V5_FACTS_CONTRACT,
    DANKS_V5_INPUT_CONTRACT,
    DANKS_V5_PROVIDER,
    DANKS_V5_RULES_VERSION,
    DANKS_V5_RUNTIME,
    DANKS_V5_RUNTIME_CONTRACT,
    DANKS_V5_SCORE_KIND,
    DanksV5Advisor,
    DanksV5Provider,
    build_bundle,
)
from guance.infrastructure.model.danks_v5.vendor import schema
from guance.infrastructure.model.errors import ModelBackendError
from guance.infrastructure.model.manifest import ModelManifest, load_bundle
from guance.infrastructure.model.package_assets import _validated_packaged_catalog_bundle
from guance.infrastructure.model.registry import default_registry
from guance.ports.model import DANKS_PROVIDERS
from guance.public_state_contract import PublicDeclaration

ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = ROOT / "tests" / "fixtures" / "danks_v3"
V50_LOCAL_BUNDLE = ROOT / "local_data" / "models" / "catalog" / "danks-v5-v50-r4-iter03-a100-onnx"
V50_EXPECTED_SHA256 = "566091a9f2dfcf7d9be817fd7acfdc10a70516d1f889875aa1115ef6525aa095"
GOLDEN_PARITY_FIXTURE = Path(
    r"D:\project\DanKS\runs\v50_onnx_delivery\danks-v5-v50-r4-iter03-a100-onnx\golden_parity_fixture.npz"
)
V51_DUAL_LOCAL_BUNDLE = ROOT / "local_data" / "models" / "catalog" / "danks-v5-v51-dual-u0080-onnx"
V51_DUAL_EXPECTED_SHA256 = "9c8d1013ec43fc83fb7e4662d68e8cbb619aeaea886a091bf90d1fc80b25d05a"
V51_DUAL_GOLDEN_PARITY_FIXTURE = Path(
    r"D:\project\DanKS\runs\v51_dual_onnx_delivery\danks-v5-v51-dual-u0080-onnx\golden_parity_fixture.npz"
)
LOCAL_CAPTURES_DIR = ROOT / "local_data" / "debug" / "captures"
LOCAL_RULES_DIR = ROOT / "release" / "Guance" / "_internal" / "danks_runtime" / "rules"
REAL_CAPTURE_IDS = (
    "20261201-091836",
    "20261201-133107",
    "20261122-130053",
    "20261122-142354",
    "20261128-001715",
)


def _sample_manifest_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": 2,
        "protocol_version": 1,
        "model_id": "danks-v5-test-onnx",
        "backend": DANKS_V5_BACKEND,
        "provider": DANKS_V5_PROVIDER,
        "artifact": "weights/v50.onnx",
        "artifact_format": DANKS_V5_ARTIFACT_FORMAT,
        "artifact_sha256": "a" * 64,
        "artifact_bytes": 1024,
        "input_contract": DANKS_V5_INPUT_CONTRACT,
        "output_contract": ADVICE_CONTRACT,
        "runtime_contract": DANKS_V5_FACTS_CONTRACT,
        "model_version": DANKS_V5_ENCODING_VERSION,
        "training_version": "v50-test",
        "rules_version": DANKS_V5_RULES_VERSION,
        "action_version": DANKS_V5_ACTION_VERSION,
        "environment_version": DANKS_V5_ENVIRONMENT_VERSION,
        "encoding_version": DANKS_V5_ENCODING_VERSION,
        "algorithm": DANKS_V5_ALGORITHM,
        "architecture": DANKS_V5_ARCHITECTURE,
        "runtime": DANKS_V5_RUNTIME,
        "classification": "experimental",
        "readiness": dict(DANKS_V5_EXPECTED_READINESS),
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
# 1. Acceptance #1: Vendor Manifest, Import Isolation, and Fail-Closed Security Gates
# ---------------------------------------------------------------------------


def test_danks_v5_vendor_manifest_and_schema_fingerprint():
    info = verify_v5_vendor_manifest()
    assert info["files"] == 3
    assert info["schema_version"] == "danks_v5_schema_v3"
    assert info["schema_sha256"] == SCHEMA_SHA256 == schema.SCHEMA_SHA256
    assert schema.SCHEMA_VERSION == SCHEMA_VERSION == "danks_v5_schema_v3"
    assert schema.STATE_DIM == 606
    assert schema.ACTION_DIM == 144
    assert schema.HISTORY_LEN == 128
    assert schema.HISTORY_DIM == 42
    assert schema.ACTION_KIND_DIM == 11
    assert schema.BELIEF_BOMB_DIM == 15
    assert len(EXPECTED_SEMANTIC_METADATA) == 14


def test_danks_v5_provider_runtime_and_registry_import_without_numpy_torch_or_onnx():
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
from guance.infrastructure.model.danks_v5 import DanksV5Provider
from guance.infrastructure.model.danks_v5 import onnx_runtime as v5_ort
assert len(v5_ort.EXPECTED_SEMANTIC_METADATA) == 14
reg = default_registry()
assert "danks_v3" in reg._providers
assert "danks_v4" in reg._providers
assert "danks_v5" in reg._providers
assert isinstance(reg._providers["danks_v5"], DanksV5Provider)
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


def test_danks_providers_set_includes_v3_v4_and_v5():
    assert {"danks_v3", "danks_v4", "danks_v5"} <= set(DANKS_PROVIDERS)
    reg = default_registry()
    assert {"danks_v3", "danks_v4", "danks_v5"} <= set(reg._providers)


def test_adapter_wire_combo_mapping_seat_reflection_and_free_lead_sentinel():
    assert WIRE_COMBO_TO_NAME[8] == "Bomb"
    assert WIRE_COMBO_TO_NAME[9] == "StraightFlush"
    assert WIRE_COMBO_TO_NAME[10] == "Bomb"
    assert WIRE_COMBO_TO_NAME[11] == "FourKings"

    heart_2_copy0 = (2 << 4) | 2
    heart_2_copy1 = (1 << 8) | (2 << 4) | 2
    spade_2_copy0 = (1 << 4) | 2
    assert is_red_wild_wire(heart_2_copy0, 2) is True
    assert is_red_wild_wire(heart_2_copy1, 2) is True
    assert is_red_wild_wire(spade_2_copy0, 2) is False
    assert infer_v5_rank_wire(11, [14, 270, 15, 271], 2) == "RJ"

    for my_wire in range(4):
        my_cw = danks_seat(my_wire)
        for rel_off in range(4):
            wire_target = (my_wire - rel_off) % 4
            cw_target = (my_cw + rel_off) % 4
            assert danks_seat(wire_target) == cw_target

    # Guardrail: Schema v3 schema.normalize_kind strictly rejects "Lead" and maps None -> "PASS".
    assert schema.normalize_kind(None) == "PASS"
    with pytest.raises(ValueError, match="invalid action kind"):
        schema.normalize_kind("Lead")


def test_provider_validate_accepts_valid_manifest_and_rejects_bad_contracts():
    provider = DanksV5Provider()
    valid = ModelManifest.from_dict(_sample_manifest_dict())
    provider.validate(valid)
    provider.validate_discovery(valid)

    valid_v5_contract = ModelManifest.from_dict(
        _sample_manifest_dict(runtime_contract=DANKS_V5_RUNTIME_CONTRACT)
    )
    provider.validate(valid_v5_contract)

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
        provider.validate(ModelManifest.from_dict(_sample_manifest_dict(architecture="DanKSv4Net-v45")))
    assert exc.value.code == "MODEL_VERSION_UNSUPPORTED"


def test_onnx_v5_loader_security_and_contract_fail_closed(tmp_path: Path, monkeypatch):
    dummy = tmp_path / "model.onnx"
    payload = b"not-a-valid-onnx-protobuf"
    dummy.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    # 1. Reject non-CPU device request
    for bad_device in ("cuda", "cuda:0", "dml", "gpu"):
        with pytest.raises(DanksV5LoaderError) as exc:
            load_onnx_v5_model(dummy, expected_sha256=digest, requested_device=bad_device)
        assert exc.value.code == "MODEL_UNAVAILABLE"

    # 2. Reject missing file
    with pytest.raises(DanksV5LoaderError) as exc:
        load_onnx_v5_model(tmp_path / "missing.onnx", expected_sha256=digest)
    assert exc.value.code == "MODEL_SOURCE_INVALID"

    # 3. Reject reparse point / symlink on file or parent
    monkeypatch.setattr(
        "guance.infrastructure.model.danks_v5.onnx_runtime.is_reparse_point",
        lambda p: p == dummy,
    )
    with pytest.raises(DanksV5LoaderError) as exc:
        load_onnx_v5_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_SOURCE_INVALID"
    monkeypatch.undo()

    monkeypatch.setattr(
        "guance.infrastructure.model.danks_v5.onnx_runtime.is_reparse_point",
        lambda p: p == dummy.parent,
    )
    with pytest.raises(DanksV5LoaderError) as exc:
        load_onnx_v5_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_SOURCE_INVALID"
    monkeypatch.undo()

    # 4. Reject empty file
    empty = tmp_path / "empty.onnx"
    empty.write_bytes(b"")
    with pytest.raises(DanksV5LoaderError) as exc:
        load_onnx_v5_model(empty, expected_sha256=hashlib.sha256(b"").hexdigest())
    assert exc.value.code == "MODEL_CHECKPOINT_INVALID"

    # 5. Reject oversized file (> MAX_ONNX_V5_MODEL_BYTES)
    assert MAX_ONNX_V5_MODEL_BYTES == 128 * 1024 * 1024
    monkeypatch.setattr(
        "guance.infrastructure.model.danks_v5.onnx_runtime.MAX_ONNX_V5_MODEL_BYTES",
        8,
    )
    with pytest.raises(DanksV5LoaderError) as exc:
        load_onnx_v5_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_CHECKPOINT_INVALID"
    monkeypatch.undo()

    # 6. Reject tampered SHA-256
    with pytest.raises(DanksV5LoaderError) as exc:
        load_onnx_v5_model(dummy, expected_sha256="0" * 64)
    assert exc.value.code == "MODEL_SOURCE_IDENTITY_MISMATCH"

    # 7. Reject corrupt ONNX protobuf payload
    with pytest.raises(DanksV5LoaderError) as exc:
        load_onnx_v5_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_CHECKPOINT_INVALID"


def test_onnx_v5_loader_rejects_all_14_tampered_metadata_bad_io_providers_and_nonfinite(
    tmp_path: Path, monkeypatch
):
    dummy = tmp_path / "fake.onnx"
    payload = b"fake-onnx-v5-bytes"
    dummy.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    class _FakeSession:
        def __init__(self, meta_map, inputs, outputs, providers=None, run_fn=None):
            self._meta_map = meta_map
            self._inputs = inputs
            self._outputs = outputs
            self._providers = ["CPUExecutionProvider"] if providers is None else providers
            self._run_fn = run_fn

        def get_providers(self):
            return list(self._providers)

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
        SimpleNamespace(
            name="history_seq",
            type="tensor(float)",
            shape=[1, schema.HISTORY_LEN, schema.HISTORY_DIM],
        ),
        SimpleNamespace(
            name="flat_actions",
            type="tensor(float)",
            shape=["num_actions", schema.ACTION_DIM],
        ),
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

    # Non-CPU execution provider returned by ORT -> MODEL_UNAVAILABLE
    _install_fake_ort(
        _FakeSession(
            EXPECTED_SEMANTIC_METADATA,
            good_inputs,
            good_outputs,
            providers=["CUDAExecutionProvider"],
        )
    )
    with pytest.raises(DanksV5LoaderError) as exc:
        load_onnx_v5_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_UNAVAILABLE"

    # Every single one of the 14 semantic metadata keys fails closed when tampered or omitted
    for key in EXPECTED_SEMANTIC_METADATA:
        tampered = {**EXPECTED_SEMANTIC_METADATA, key: "TAMPERED_VALUE"}
        _install_fake_ort(_FakeSession(tampered, good_inputs, good_outputs))
        with pytest.raises(DanksV5LoaderError) as exc:
            load_onnx_v5_model(dummy, expected_sha256=digest)
        assert exc.value.code == "MODEL_VERSION_UNSUPPORTED", f"failed to reject tampered {key}"

        missing = {k: v for k, v in EXPECTED_SEMANTIC_METADATA.items() if k != key}
        _install_fake_ort(_FakeSession(missing, good_inputs, good_outputs))
        with pytest.raises(DanksV5LoaderError) as exc:
            load_onnx_v5_model(dummy, expected_sha256=digest)
        assert exc.value.code == "MODEL_VERSION_UNSUPPORTED", f"failed to reject missing {key}"

    # Static instead of dynamic num_actions -> MODEL_CHECKPOINT_INVALID
    bad_inputs = [
        good_inputs[0],
        good_inputs[1],
        SimpleNamespace(name="flat_actions", type="tensor(float)", shape=[10, schema.ACTION_DIM]),
    ]
    _install_fake_ort(_FakeSession(EXPECTED_SEMANTIC_METADATA, bad_inputs, good_outputs))
    with pytest.raises(DanksV5LoaderError) as exc:
        load_onnx_v5_model(dummy, expected_sha256=digest)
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
    with pytest.raises(DanksV5LoaderError) as exc:
        load_onnx_v5_model(dummy, expected_sha256=digest)
    assert exc.value.code == "MODEL_WEIGHTS_INVALID"

    # Valid session rejects NaN/Inf inputs and N=0 actions in forward()
    _install_fake_ort(_FakeSession(EXPECTED_SEMANTIC_METADATA, good_inputs, good_outputs))
    model = load_onnx_v5_model(dummy, expected_sha256=digest)
    s = np.zeros((1, schema.STATE_DIM), dtype=np.float32)
    h = np.zeros((1, schema.HISTORY_LEN, schema.HISTORY_DIM), dtype=np.float32)
    a = np.zeros((2, schema.ACTION_DIM), dtype=np.float32)
    logits, v_pub = model.forward(s, h, a)
    assert logits.shape == (2,) and v_pub == 0.0

    with pytest.raises(ValueError, match="non-finite"):
        s_nan = s.copy()
        s_nan[0, 0] = np.nan
        model.forward(s_nan, h, a)

    with pytest.raises(ValueError, match="non-finite"):
        h_inf = h.copy()
        h_inf[0, 0, 0] = np.inf
        model.forward(s, h_inf, a)

    with pytest.raises(ValueError, match="non-finite"):
        a_nan = a.copy()
        a_nan[0, 0] = np.nan
        model.forward(s, h, a_nan)

    with pytest.raises(ValueError, match="flat_actions shape"):
        model.forward(s, h, np.zeros((0, schema.ACTION_DIM), dtype=np.float32))


# ---------------------------------------------------------------------------
# 2. Packaging & Release Profile Contract Checks
# ---------------------------------------------------------------------------


def test_build_release_supports_danks_v5_onnx_profile(tmp_path: Path):
    sys.path.insert(0, str(ROOT))
    from scripts.build_release import (
        DANKS_V5_VENDOR_MANIFEST,
        PROFILE_DANKS_CPU,
        PROFILE_DANKS_ONNX,
        bundle_provider_runtimes,
        is_skipped_catalog_bundle,
    )

    assert (ROOT / "src" / DANKS_V5_VENDOR_MANIFEST).is_file()
    onnx_runtimes = bundle_provider_runtimes(PROFILE_DANKS_ONNX)
    assert onnx_runtimes["danks_v5"] == ("onnx", 2)
    assert onnx_runtimes["danks_v4"] == ("onnx", 2)
    assert onnx_runtimes["danks_v3"] == ("onnx", 2)

    cpu_runtimes = bundle_provider_runtimes(PROFILE_DANKS_CPU)
    assert "danks_v5" not in cpu_runtimes

    bdir = tmp_path / "v5_bundle"
    bdir.mkdir()
    (bdir / "manifest.json").write_text(
        json.dumps(_sample_manifest_dict()),
        encoding="utf-8",
    )
    assert is_skipped_catalog_bundle(bdir, profile=PROFILE_DANKS_CPU) is True
    assert is_skipped_catalog_bundle(bdir, profile=PROFILE_DANKS_ONNX) is False


# ---------------------------------------------------------------------------
# 3. Acceptance #2: Golden PyTorch-vs-ORT Parity (All 12 Cases)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (V50_LOCAL_BUNDLE / "manifest.json").is_file() or not GOLDEN_PARITY_FIXTURE.is_file(),
    reason="local danks-v5-v50-r4-iter03-a100-onnx bundle or golden_parity_fixture.npz not present",
)
def test_golden_parity_all_12_cases_against_pytorch():
    bundle = load_bundle(V50_LOCAL_BUNDLE)
    assert bundle.manifest.artifact_sha256 == V50_EXPECTED_SHA256
    model = load_onnx_v5_model(
        bundle.artifact_path,
        expected_sha256=V50_EXPECTED_SHA256,
        requested_device="cpu",
        threads=2,
    )

    fixture = np.load(GOLDEN_PARITY_FIXTURE)
    top1_matches = 0
    max_logit_diff = 0.0
    max_vpub_diff = 0.0
    total_actions = 0

    for idx in range(12):
        state_vec = fixture[f"case_{idx}_state_vec"]
        history_seq = fixture[f"case_{idx}_history_seq"]
        flat_actions = fixture[f"case_{idx}_flat_actions"]
        pt_logits = np.asarray(fixture[f"case_{idx}_pt_logits"], dtype=np.float32).reshape(-1)
        pt_v_pub = float(np.asarray(fixture[f"case_{idx}_pt_v_pub"], dtype=np.float32).reshape(-1)[0])

        ort_logits, ort_v_pub = model.forward(state_vec, history_seq, flat_actions)
        assert ort_logits.shape == pt_logits.shape

        logit_diff = float(np.max(np.abs(ort_logits - pt_logits)))
        vpub_diff = abs(float(ort_v_pub) - pt_v_pub)
        top1_ok = int(np.argmax(ort_logits)) == int(np.argmax(pt_logits))

        top1_matches += int(top1_ok)
        max_logit_diff = max(max_logit_diff, logit_diff)
        max_vpub_diff = max(max_vpub_diff, vpub_diff)
        total_actions += int(pt_logits.shape[0])

    print(
        f"\n[GOLDEN_PARITY] cases=12 total_actions={total_actions} "
        f"top1={top1_matches}/12 ({100.0 * top1_matches / 12.0:.1f}%) "
        f"max_logit_diff={max_logit_diff:.3e} max_vpub_diff={max_vpub_diff:.3e}"
    )
    assert top1_matches == 12
    assert max_logit_diff < 1e-4
    assert max_vpub_diff < 1e-4


# ---------------------------------------------------------------------------
# 4. Acceptance #3: Real Captures Schema v3 -> v2 Bit-Level Prefix Parity + E2E Latency
# ---------------------------------------------------------------------------


def _replay_real_capture_games() -> list[tuple[str, list[tuple[CanonicalPublicGameView, DeclaredFacts]]]]:
    from guance.application.trusted_replay import project_trusted_replay_facts
    from guance.domain.session import SessionEngine
    from guance.infrastructure.capture.live_subset import NormalExchangeLiveSubsetProvider
    from guance.infrastructure.capture.offline_replay import iter_debug_frames
    from guance.infrastructure.protocol import live

    games_out: list[tuple[str, list[tuple[CanonicalPublicGameView, DeclaredFacts]]]] = []
    for cid in REAL_CAPTURE_IDS:
        frames_path = LOCAL_CAPTURES_DIR / cid / "frames.jsonl"
        if not frames_path.is_file():
            continue
        provider = NormalExchangeLiveSubsetProvider(
            LOCAL_RULES_DIR,
            allow_danks_opening=True,
            strongest_wild_declaration=True,
        )
        provider.bind_capture(cid)
        engine = SessionEngine(
            f"v5-parity-{cid}",
            aggregate_parser=live.parse_aggregate,
            accepted_host=live.GAME_HOST,
            event_adapter=provider.adapt_event,
            event_observer=provider.observe_applied,
            reset_observer=provider.reset_session,
        )
        seen_keys: set[tuple[str, str, int]] = set()
        by_game: dict[str, list[tuple[CanonicalPublicGameView, DeclaredFacts]]] = {}
        for frame in iter_debug_frames(frames_path):
            engine.feed(frame.frame)
            obs = engine.latest_observation
            if obs is not None and not engine.paused and obs.current_seat == obs.my_seat:
                key = (obs.session_id, obs.game_id, obs.state_version)
                if key not in seen_keys:
                    verified = project_trusted_replay_facts(obs, provider)
                    if verified is not None:
                        seen_keys.add(key)
                        view, facts = verified
                        by_game.setdefault(view.game_id, []).append((view, facts))
            provider.drain_decisions()
        for gid, turns in by_game.items():
            if turns:
                games_out.append((f"{cid}/{gid}", turns))
    return games_out


@pytest.mark.skipif(
    not (V50_LOCAL_BUNDLE / "manifest.json").is_file()
    or not LOCAL_CAPTURES_DIR.is_dir()
    or not LOCAL_RULES_DIR.is_dir()
    or not all((LOCAL_CAPTURES_DIR / cid / "frames.jsonl").is_file() for cid in REAL_CAPTURE_IDS),
    reason="local danks-v5 bundle, rules dir, or real captures not present",
)
def test_real_capture_schema_v3_to_v2_prefix_parity_and_advisor_latency():
    games = _replay_real_capture_games()
    assert len(games) >= 5, f"expected >= 5 verified real games, got {len(games)}"

    bundle = load_bundle(V50_LOCAL_BUNDLE)
    advisor = DanksV5Advisor(bundle, requested_device="cpu")
    advisor.load()

    total_turns = 0
    free_lead_turns = 0
    follow_turns = 0
    gt64_turns = 0
    max_hist_len = 0
    max_state_diff = 0.0
    max_hist_diff = 0.0
    max_act_diff = 0.0
    v3_last_player_active_turns = 0
    latencies_ms: list[float] = []

    try:
        # One warm-up inference before collecting latency measurements.
        first_view, first_facts = games[0][1][0]
        warm_res = advisor.recommend(first_view, "warmup", declared_facts=first_facts)
        validate_advice_for_view(first_view, warm_res, declared_facts=first_facts)

        for game_label, turns in games:
            for turn_idx, (view, facts) in enumerate(turns):
                replay = validate_danks_history_provenance(view, facts)
                target_decl = advisor._resolve_target(view, facts, declaration_interpretations)

                prep4 = prepare_v4_turn(view, target_decl, facts, replay)
                prep5 = prepare_v5_turn(view, target_decl, facts, replay)

                assert len(prep5.canonical_actions) == len(prep4.canonical_actions), (
                    f"{game_label} turn={turn_idx}: action count drift"
                )
                assert [a.key for a in prep5.canonical_actions] == [
                    a.key for a in prep4.canonical_actions
                ], f"{game_label} turn={turn_idx}: canonical action key order drift"

                assert prep5.state_vec.shape == (schema.STATE_DIM,)
                assert prep5.history_mat.shape == (schema.HISTORY_LEN, schema.HISTORY_DIM)
                assert prep5.action_mat.shape == (len(prep5.canonical_actions), schema.ACTION_DIM)

                s_diff = float(np.max(np.abs(prep5.state_vec[:582] - prep4.state_vec)))
                h_diff = float(np.max(np.abs(prep5.history_mat[-64:, :38] - prep4.history_mat)))
                a_diff = float(np.max(np.abs(prep5.action_mat[:, :128] - prep4.action_mat)))
                assert s_diff < 1e-5, f"{game_label} turn={turn_idx}: state prefix diff={s_diff}"
                assert h_diff < 1e-5, f"{game_label} turn={turn_idx}: history prefix diff={h_diff}"
                assert a_diff < 1e-5, f"{game_label} turn={turn_idx}: action prefix diff={a_diff}"

                max_state_diff = max(max_state_diff, s_diff)
                max_hist_diff = max(max_hist_diff, h_diff)
                max_act_diff = max(max_act_diff, a_diff)

                hist_len = len(view.public_history)
                max_hist_len = max(max_hist_len, hist_len)
                if view.free_lead or target_decl is None:
                    free_lead_turns += 1
                else:
                    follow_turns += 1
                    if float(prep5.action_mat[:, 135:143].max()) > 0.0:
                        v3_last_player_active_turns += 1

                if hist_len > 64:
                    gt64_turns += 1
                    assert prep5.state_vec[schema.STATE_COL_EVENTS_GT64] == 1.0
                    # Ensure pre-64 history slots are actually populated (no 64-step truncation).
                    assert float(prep5.history_mat[:64, schema.HIST_COL_IS_VALID_EVENT].sum()) > 0.0

                result = advisor.recommend(
                    view,
                    f"real-{game_label.replace('/', '-')}-{turn_idx}",
                    declared_facts=facts,
                )
                assert result.status == "ready"
                assert result.provider == DANKS_V5_PROVIDER
                assert result.score_kind == DANKS_V5_SCORE_KIND
                assert 1 <= len(result.candidates) <= 5
                validate_advice_for_view(view, result, declared_facts=facts)
                latencies_ms.append(float(result.elapsed_ms))
                total_turns += 1
    finally:
        advisor.close()

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat_arr))
    p50_ms = float(np.percentile(lat_arr, 50))
    p95_ms = float(np.percentile(lat_arr, 95))
    max_ms = float(np.max(lat_arr))
    print(
        f"\n[REAL_CAPTURE_PARITY] games={len(games)} total_turns={total_turns} "
        f"(lead={free_lead_turns}, follow={follow_turns}, gt64_turns={gt64_turns}, max_hist={max_hist_len}, "
        f"v3_lp_active={v3_last_player_active_turns}) "
        f"max_state_diff={max_state_diff:.3e} max_hist_diff={max_hist_diff:.3e} max_act_diff={max_act_diff:.3e} "
        f"latency_ms(mean={mean_ms:.2f}, p50={p50_ms:.2f}, p95={p95_ms:.2f}, max={max_ms:.2f})"
    )
    assert gt64_turns > 0, "expected at least one >64-step decision turn in real captures"
    assert free_lead_turns > 0 and follow_turns > 0
    assert v3_last_player_active_turns > 0, "expected Schema v3 last_player_rel features to fire on follow turns"
    assert mean_ms < 25.0 and p50_ms < 25.0 and p95_ms < 25.0


# ---------------------------------------------------------------------------
# 5. Catalog, Bundle Round-Trip, samples_32.json, pack_pt_release, and Subprocess Worker
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (V50_LOCAL_BUNDLE / "manifest.json").is_file(),
    reason="local danks-v5-v50-r4-iter03-a100-onnx bundle not present",
)
def test_real_v50_onnx_bundle_catalog_advisor_and_build_bundle(tmp_path: Path):
    # 1. Real catalog discovery finds v50 cleanly with zero problems
    scan = scan_catalog(V50_LOCAL_BUNDLE.parent)
    assert scan.problems == ()
    entry = next(e for e in scan.entries if e.model_id == "danks-v5-v50-r4-iter03-a100-onnx")
    assert entry.provider == DANKS_V5_PROVIDER
    assert entry.backend == "onnx"
    assert len(_validated_packaged_catalog_bundle(V50_LOCAL_BUNDLE)) == 3

    # 1b. Synthetic multi-family catalog verifies danks_v3 + danks_v4 + danks_v5 coexist cleanly
    multi_root = tmp_path / "multi_catalog"
    for dir_name, manifest_data in (
        (
            "danks-v3-synth-onnx",
            {
                "schema_version": 2,
                "protocol_version": 1,
                "model_id": "danks-v3-synth-onnx",
                "backend": "onnx",
                "provider": "danks_v3",
                "artifact": "weights/v3.onnx",
                "artifact_format": "onnx",
                "input_contract": DANKS_V5_INPUT_CONTRACT,
                "output_contract": ADVICE_CONTRACT,
                "runtime_contract": DANKS_V5_FACTS_CONTRACT,
                "model_version": "top10_selector_v12_calibrated_tactics1",
                "training_version": "v3-synth",
                "rules_version": DANKS_V5_RULES_VERSION,
                "action_version": "danks.action.v1",
                "environment_version": "danks.environment.v1",
                "encoding_version": "danks.encoding.v1",
                "algorithm": "structured-topk-selector",
                "architecture": "Top10SelectorNet",
                "runtime": "onnx",
                "classification": "experimental",
                "readiness": dict(DANKS_V5_EXPECTED_READINESS),
                "capabilities": {"recommend": True, "top_n": True},
            },
        ),
        (
            "danks-v4-synth-onnx",
            {
                "schema_version": 2,
                "protocol_version": 1,
                "model_id": "danks-v4-synth-onnx",
                "backend": "onnx",
                "provider": "danks_v4",
                "artifact": "weights/v4.onnx",
                "artifact_format": "onnx",
                "input_contract": DANKS_V5_INPUT_CONTRACT,
                "output_contract": ADVICE_CONTRACT,
                "runtime_contract": DANKS_V5_FACTS_CONTRACT,
                "model_version": "danks_v4_schema_v2",
                "training_version": "v4-synth",
                "rules_version": DANKS_V5_RULES_VERSION,
                "action_version": "danks_v4.action.v1",
                "environment_version": "danks_v4.environment.v1",
                "encoding_version": "danks_v4_schema_v2",
                "algorithm": "danks-v4-full-action-set",
                "architecture": "DanKSv4Net-v45",
                "runtime": "onnx",
                "classification": "experimental",
                "readiness": dict(DANKS_V5_EXPECTED_READINESS),
                "capabilities": {"recommend": True, "top_n": True},
            },
        ),
        (
            "danks-v5-synth-onnx",
            _sample_manifest_dict(model_id="danks-v5-synth-onnx", artifact="weights/v5.onnx"),
        ),
    ):
        bdir = multi_root / dir_name
        (bdir / "weights").mkdir(parents=True)
        payload = f"synth-{dir_name}".encode("utf-8")
        art_rel = manifest_data["artifact"]
        (bdir / art_rel).write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        manifest_data = {**manifest_data, "artifact_sha256": digest, "artifact_bytes": len(payload)}
        (bdir / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")
        (bdir / "SHA256SUMS").write_text(f"{digest} *{art_rel}\n", encoding="utf-8")
    multi_scan = scan_catalog(multi_root)
    assert multi_scan.problems == ()
    assert {e.provider for e in multi_scan.entries} == {"danks_v3", "danks_v4", "danks_v5"}

    # 2. pack_pt_release.inspect_onnx_bundle supports danks_v5 cleanly
    sys.path.insert(0, str(ROOT))
    from scripts.pack_pt_release import inspect_onnx_bundle

    inspected, prov, label = inspect_onnx_bundle(V50_LOCAL_BUNDLE)
    assert inspected.model_id == "danks-v5-v50-r4-iter03-a100-onnx"
    assert prov == DANKS_V5_PROVIDER
    assert "DanKS v5 ONNX" in label

    # 3. Pure-ONNX build_bundle() round-trip (zero PyTorch)
    bundle = load_bundle(V50_LOCAL_BUNDLE)
    rebuilt = build_bundle(
        bundle.artifact_path,
        tmp_path / "rebuilt-v50-onnx",
        expected_sha256=bundle.manifest.artifact_sha256,
        model_id="danks-v5-rebuilt-test-onnx",
        model_version=bundle.manifest.model_version,
        training_version=bundle.manifest.training_version,
    )
    rebuilt.verify()

    # 4. End-to-end DanksV5Advisor on all 38 samples_32.json turns
    advisor = DanksV5Advisor(rebuilt, requested_device="cpu")
    meta = advisor.load()
    assert meta.provider == DANKS_V5_PROVIDER
    assert meta.backend == "onnx"
    assert meta.runtime == "onnx"
    assert meta.actual_device == "cpu"
    assert meta.device_evidence == "danks.v5.onnx.cpu"
    assert meta.score_kind == DANKS_V5_SCORE_KIND

    samples = _load_sample_views()
    assert len(samples) == 38
    try:
        for sample_id, view, facts in samples:
            result = advisor.recommend(view, f"test-{sample_id}", declared_facts=facts)
            assert result.status == "ready"
            assert result.provider == DANKS_V5_PROVIDER
            assert result.score_kind == DANKS_V5_SCORE_KIND
            assert 1 <= len(result.candidates) <= 5
            validate_advice_for_view(view, result, declared_facts=facts)
    finally:
        advisor.close()


@pytest.mark.skipif(
    not (V50_LOCAL_BUNDLE / "manifest.json").is_file(),
    reason="local danks-v5-v50-r4-iter03-a100-onnx bundle not present",
)
def test_real_v50_onnx_subprocess_worker_roundtrip():
    statuses: queue.Queue[Any] = queue.Queue()
    results: queue.Queue[CanonicalAdviceResult] = queue.Queue()

    client = InferenceClient(
        V50_LOCAL_BUNDLE,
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
                pytest.fail(f"worker failed to load v50 ONNX: {st}")
        assert ready is not None
        assert ready.metadata.provider == DANKS_V5_PROVIDER
        assert ready.metadata.runtime == "onnx"
        assert ready.metadata.device_evidence == "danks.v5.onnx.cpu"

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
            assert res.provider == DANKS_V5_PROVIDER
            assert res.score_kind == DANKS_V5_SCORE_KIND
            assert res.candidates
            validate_advice_for_view(view, res, declared_facts=facts)

        # Verify per-turn failure degrades cleanly without killing worker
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
        assert bad_res.provider == DANKS_V5_PROVIDER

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


# ---------------------------------------------------------------------------
# 6. DanKS V5.1 Dual (u0080) Golden Parity, Coexistence, and Attribution Isolation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (V51_DUAL_LOCAL_BUNDLE / "manifest.json").is_file()
    or not V51_DUAL_GOLDEN_PARITY_FIXTURE.is_file(),
    reason="local danks-v5-v51-dual-u0080-onnx bundle or golden_parity_fixture.npz not present",
)
def test_v51_dual_golden_parity_all_12_cases_against_pytorch():
    bundle = load_bundle(V51_DUAL_LOCAL_BUNDLE)
    assert bundle.manifest.model_id == "danks-v5-v51-dual-u0080-onnx"
    assert bundle.manifest.model_version == "danks_v5_schema_v3-v51-dual-u0080"
    assert bundle.manifest.training_version == "v51-dual-ptie-ppo-50k-s1-u0080"
    assert bundle.manifest.artifact_bytes == 82446310
    assert bundle.manifest.artifact_sha256 == V51_DUAL_EXPECTED_SHA256

    model = load_onnx_v5_model(
        bundle.artifact_path,
        expected_sha256=V51_DUAL_EXPECTED_SHA256,
        requested_device="cpu",
        threads=2,
    )

    fixture = np.load(V51_DUAL_GOLDEN_PARITY_FIXTURE)
    top1_matches = 0
    max_logit_diff = 0.0
    max_vpub_diff = 0.0
    total_actions = 0

    for idx in range(12):
        state_vec = fixture[f"case{idx}_state_vec"]
        history_seq = fixture[f"case{idx}_history_seq"]
        flat_actions = fixture[f"case{idx}_flat_actions"]
        ref_logits = np.asarray(fixture[f"case{idx}_ref_logits"], dtype=np.float32).reshape(-1)
        ref_v_pub = float(np.asarray(fixture[f"case{idx}_ref_v_pub"], dtype=np.float32).reshape(-1)[0])

        ort_logits, ort_v_pub = model.forward(state_vec, history_seq, flat_actions)
        assert ort_logits.shape == ref_logits.shape

        logit_diff = float(np.max(np.abs(ort_logits - ref_logits)))
        vpub_diff = abs(float(ort_v_pub) - ref_v_pub)
        top1_ok = int(np.argmax(ort_logits)) == int(np.argmax(ref_logits))

        top1_matches += int(top1_ok)
        max_logit_diff = max(max_logit_diff, logit_diff)
        max_vpub_diff = max(max_vpub_diff, vpub_diff)
        total_actions += int(ref_logits.shape[0])

    print(
        f"\n[V51_DUAL_GOLDEN_PARITY] cases=12 total_actions={total_actions} "
        f"top1={top1_matches}/12 ({100.0 * top1_matches / 12.0:.1f}%) "
        f"max_logit_diff={max_logit_diff:.3e} max_vpub_diff={max_vpub_diff:.3e}"
    )
    assert top1_matches == 12
    assert max_logit_diff < 1e-4
    assert max_vpub_diff < 1e-4


@pytest.mark.skipif(
    not (V51_DUAL_LOCAL_BUNDLE / "manifest.json").is_file()
    or not (V50_LOCAL_BUNDLE / "manifest.json").is_file(),
    reason="local danks-v5-v51-dual-u0080-onnx and danks-v5-v50-r4-iter03-a100-onnx bundles not present",
)
def test_real_v51_dual_coexists_with_v50_catalog_advisor_and_worker():
    # 1. Both solo v50 and dual v51 bundles coexist in catalog with zero problems
    scan = scan_catalog(V51_DUAL_LOCAL_BUNDLE.parent)
    assert scan.problems == ()
    by_id = {e.model_id: e for e in scan.entries}
    assert "danks-v5-v50-r4-iter03-a100-onnx" in by_id
    assert "danks-v5-v51-dual-u0080-onnx" in by_id
    assert by_id["danks-v5-v50-r4-iter03-a100-onnx"].artifact_sha256 == V50_EXPECTED_SHA256
    assert by_id["danks-v5-v51-dual-u0080-onnx"].artifact_sha256 == V51_DUAL_EXPECTED_SHA256
    assert len(_validated_packaged_catalog_bundle(V51_DUAL_LOCAL_BUNDLE)) == 3

    # 2. pack_pt_release.inspect_onnx_bundle accepts the dual bundle cleanly
    sys.path.insert(0, str(ROOT))
    from scripts.pack_pt_release import inspect_onnx_bundle

    inspected, prov, label = inspect_onnx_bundle(V51_DUAL_LOCAL_BUNDLE)
    assert inspected.model_id == "danks-v5-v51-dual-u0080-onnx"
    assert prov == DANKS_V5_PROVIDER
    assert "danks_v5_schema_v3-v51-dual-u0080" in label

    # 3. Direct DanksV5Advisor smoke on all 38 samples_32.json turns
    bundle = load_bundle(V51_DUAL_LOCAL_BUNDLE)
    advisor = DanksV5Advisor(bundle, requested_device="cpu")
    meta = advisor.load()
    assert meta.provider == DANKS_V5_PROVIDER
    assert meta.model_version == "danks_v5_schema_v3-v51-dual-u0080"
    assert meta.model_sha256 == V51_DUAL_EXPECTED_SHA256
    assert meta.device_evidence == "danks.v5.onnx.cpu"

    samples = _load_sample_views()
    assert len(samples) == 38
    try:
        for sample_id, view, facts in samples:
            result = advisor.recommend(view, f"v51-dual-{sample_id}", declared_facts=facts)
            assert result.status == "ready"
            assert result.provider == DANKS_V5_PROVIDER
            assert result.model_version == "danks_v5_schema_v3-v51-dual-u0080"
            assert result.model_fingerprint == V51_DUAL_EXPECTED_SHA256
            assert result.score_kind == DANKS_V5_SCORE_KIND
            assert 1 <= len(result.candidates) <= 5
            validate_advice_for_view(view, result, declared_facts=facts)
    finally:
        advisor.close()

    # 4. Subprocess InferenceClient worker loads and serves the dual bundle
    statuses: queue.Queue[Any] = queue.Queue()
    results: queue.Queue[CanonicalAdviceResult] = queue.Queue()
    client = InferenceClient(
        V51_DUAL_LOCAL_BUNDLE,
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
                pytest.fail(f"worker failed to load v51 dual ONNX: {st}")
        assert ready is not None
        assert ready.metadata.provider == DANKS_V5_PROVIDER
        assert ready.metadata.model_version == "danks_v5_schema_v3-v51-dual-u0080"
        assert ready.metadata.model_sha256 == V51_DUAL_EXPECTED_SHA256

        _, view, facts = samples[0]
        req = PublicRecommendationRequestV2(
            RequestIdentity("", view.session_id, view.game_id, view.state_version),
            view,
            facts,
        )
        req_id = client.submit(req, timeout_seconds=10.0)
        res = results.get(timeout=10.0)
        assert res.request_id == req_id
        assert res.status == "ready"
        assert res.model_version == "danks_v5_schema_v3-v51-dual-u0080"
        validate_advice_for_view(view, res, declared_facts=facts)
    finally:
        client.close()


def test_v51_dual_and_v50_solo_win_stats_attribution_isolated(tmp_path: Path):
    import csv
    from guance.infrastructure.storage import SqliteWinStatsStore

    solo_id = "danks-v5-v50-r4-iter03-a100-onnx"
    solo_ver = "danks_v5_schema_v3-v50-r4-iter03-a100"
    dual_id = "danks-v5-v51-dual-u0080-onnx"
    dual_ver = "danks_v5_schema_v3-v51-dual-u0080"

    store = SqliteWinStatsStore(tmp_path / "data" / "guance.db")
    try:
        store.upsert_model_metadata(
            model_id=solo_id,
            provider="danks_v5",
            backend="onnx",
            runtime="onnx",
            model_version=solo_ver,
            training_version="v50-s2b-r4-cfpi-m1-mse-iter03-a100",
            encoding_version="danks_v5_schema_v3",
            algorithm="danks-v5-full-action-set",
            architecture="DanKSv5Net-v50",
            artifact_sha256=V50_EXPECTED_SHA256,
            artifact_bytes=82446153,
            classification="experimental",
        )
        store.upsert_model_metadata(
            model_id=dual_id,
            provider="danks_v5",
            backend="onnx",
            runtime="onnx",
            model_version=dual_ver,
            training_version="v51-dual-ptie-ppo-50k-s1-u0080",
            encoding_version="danks_v5_schema_v3",
            algorithm="danks-v5-full-action-set",
            architecture="DanKSv5Net-v50",
            artifact_sha256=V51_DUAL_EXPECTED_SHA256,
            artifact_bytes=82446310,
            classification="experimental",
        )

        # Solo model: 1 win (double_win, +3)
        store.record_from_table(
            {
                "phase": "settled",
                "session_id": "sess-solo",
                "game_id": "game-solo-1",
                "my_seat": 0,
                "level": 2,
                "finish_ranks_by_seat": [1, 3, 2, 4],
            },
            model_id=solo_id,
            model_version=solo_ver,
            model_sha256=V50_EXPECTED_SHA256,
            room_tag="classic_middle",
        )
        store.record_turn_telemetry(
            session_id="sess-solo",
            game_id="game-solo-1",
            state_version=1,
            model_id=solo_id,
            advice_status="ready",
            elapsed_ms=11.0,
            top1_kind="single",
        )

        # Dual model: 2 games (1 narrow_win +1, 1 single_loss -2 => net -1)
        store.record_from_table(
            {
                "phase": "settled",
                "session_id": "sess-dual",
                "game_id": "game-dual-1",
                "my_seat": 0,
                "level": 5,
                "finish_ranks_by_seat": [1, 2, 4, 3],
            },
            model_id=dual_id,
            model_version=dual_ver,
            model_sha256=V51_DUAL_EXPECTED_SHA256,
            room_tag="classic_middle",
        )
        store.record_from_table(
            {
                "phase": "settled",
                "session_id": "sess-dual",
                "game_id": "game-dual-2",
                "my_seat": 0,
                "level": 6,
                "finish_ranks_by_seat": [2, 1, 4, 3],
            },
            model_id=dual_id,
            model_version=dual_ver,
            model_sha256=V51_DUAL_EXPECTED_SHA256,
            room_tag="classic_middle",
        )
        store.record_turn_telemetry(
            session_id="sess-dual",
            game_id="game-dual-1",
            state_version=1,
            model_id=dual_id,
            advice_status="ready",
            elapsed_ms=13.5,
            top1_kind="pair",
        )

        # Verify distinct model_metadata rows
        meta_rows = {row["model_id"]: row for row in store.list_model_metadata()}
        assert set(meta_rows) == {solo_id, dual_id}
        assert meta_rows[solo_id]["model_version"] == solo_ver
        assert meta_rows[dual_id]["model_version"] == dual_ver
        assert meta_rows[solo_id]["artifact_sha256"] == V50_EXPECTED_SHA256
        assert meta_rows[dual_id]["artifact_sha256"] == V51_DUAL_EXPECTED_SHA256

        # Snapshot with dual_id active: zero mixing between solo and dual
        snap_dual = store.snapshot(current_model_id=dual_id)
        by_model = {row["model_id"]: row for row in snap_dual["by_model"]}
        assert set(by_model) == {solo_id, dual_id}
        assert by_model[solo_id]["games"] == 1 and by_model[solo_id]["wins"] == 1
        assert by_model[solo_id]["grade_sum"] == 3 and by_model[solo_id]["is_current"] is False
        assert by_model[dual_id]["games"] == 2 and by_model[dual_id]["wins"] == 1 and by_model[dual_id]["losses"] == 1
        assert by_model[dual_id]["grade_sum"] == -1 and by_model[dual_id]["is_current"] is True
        assert snap_dual["current_model"]["games"] == 2
        assert snap_dual["current_model"]["grade_sum"] == -1
        assert snap_dual["telemetry"]["decisions"] == 1

        # Snapshot with solo_id active: current_model flips cleanly to solo
        snap_solo = store.snapshot(current_model_id=solo_id)
        assert snap_solo["current_model"]["games"] == 1
        assert snap_solo["current_model"]["grade_sum"] == 3
        by_mr = {(r["model_id"], r["room_tag"]): r for r in snap_solo["by_model_room"]}
        assert by_mr[(solo_id, "classic_middle")]["games"] == 1
        assert by_mr[(dual_id, "classic_middle")]["games"] == 2

        # CSV export retains distinct model_id + model_version per match
        csv_path = store.export_csv(tmp_path / "exports" / "stats.csv")
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        by_game = {r["game_id"]: (r["model_id"], r["model_version"]) for r in rows}
        assert by_game == {
            "game-solo-1": (solo_id, solo_ver),
            "game-dual-1": (dual_id, dual_ver),
            "game-dual-2": (dual_id, dual_ver),
        }
    finally:
        store.close()
