"""Comprehensive Layer 1, 2, 3, 4 & mixed-catalog tests for DanKS V3 ONNX Runtime inference.

Designed to run both in standard developer environments (with PyTorch parity checks)
AND in strict ``sys.meta_path`` Torch-blocked subprocesses (zero ``torch`` import).
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from guance.application.model_catalog_coordinator import build_catalog_presentation
from guance.contracts import (
    CanonicalPublicGameView,
    CurrentWinningDeclarationFact,
    DeclaredFacts,
    validate_advice_for_view,
)
from guance.infrastructure.hand_cases import _META, _project
from guance.infrastructure.model import codec, worker
from guance.infrastructure.model.catalog import ModelCatalog, scan_catalog
from guance.infrastructure.model.danks_v3.adapter import legal_lead_candidates
from guance.infrastructure.model.danks_v3.core import (
    DanksV3CoreError,
    RecommendationEngine,
    normalize_engine_rows,
)
from guance.infrastructure.model.danks_v3.loader import (
    DanksV3LoaderError,
    load_onnx_selector,
    load_selector,
    load_torch_selector,
)
from guance.infrastructure.model.danks_v3.onnx_runtime import (
    EXPECTED_SEMANTIC_METADATA,
    MAX_ONNX_MODEL_BYTES,
    THREADS_ENV,
    load_onnx_model,
)
from guance.infrastructure.model.danks_v3.provider import (
    DANKS_V3_FACTS_CONTRACT,
    DANKS_V3_ONNX_RUNTIME_CONTRACT,
    DanksV3Advisor,
    DanksV3Provider,
    build_bundle,
)
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.context import build_context
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.models import ActionCandidate
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.ranker import (
    StructuralCandidateRanker,
)
from guance.infrastructure.model.danks_v3.vendor.danks.training import schema
from guance.infrastructure.model.danks_v3.vendor.danks.training.featurizer import (
    featurize_topk,
    history_features,
)
from guance.infrastructure.model.errors import ModelBackendError
from guance.infrastructure.model.manifest import ModelBundle, ModelManifest, load_bundle
from guance.infrastructure.model.package_assets import _validated_packaged_catalog_bundle
from guance.ports.model import MODEL_MESSAGES
from guance.presentation.presenters import localize_error
from guance.public_state_contract import PublicDeclaration

ROOT = Path(__file__).resolve().parents[2]
LOCAL_CATALOG = ROOT / "local_data" / "models" / "catalog"
FIXTURES_DIR = ROOT / "tests" / "fixtures" / "danks_v3"
BASELINE_SEED = FIXTURES_DIR / "baseline_opening_seed_20261120.json"
BASELINE_NEWRET_V3 = FIXTURES_DIR / "baseline_opening_newret_v3.json"
SAMPLES_PATH = FIXTURES_DIR / "samples_32.json"

HCO20_ONNX_DIR = LOCAL_CATALOG / "danks-v3-newretv3-hco-u000020-onnx"
HCO20_PT_DIR = LOCAL_CATALOG / "danks-v3-newretv3-hco-u000020"
TOP10_ONNX_DIR = LOCAL_CATALOG / "danks-v3-top10-v1-onnx"
TOP10_PT_DIR = LOCAL_CATALOG / "danks-v3-top10-v1"

EXPORTED_FIVE_ONNX = (
    ("danks-v3-newretv3-hco-u000020-onnx", "danks-v3-newretv3-hco-u000020-onnx"),
    ("danks-v3-newretv3-hco-u000050-onnx", "danks-v3-newretv3-hco-u000050-onnx"),
    ("danks-v3-retv2-armb-u000040-onnx", "danks-v3-retv2-armb-u000040-onnx"),
    ("danks-v3-top10-v1-onnx", "danks-v3-top10-selector-onnx"),
    ("danks-v3-phase2-s1-u000150-onnx", "danks-v3-phase2-s1-u000150-onnx"),
)

_THREAD_ENV_KEYS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
_QAPP_KEEPALIVE: Any = None


def _torch_available() -> bool:
    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


def _onnx_pkg_available() -> bool:
    try:
        return importlib.util.find_spec("onnx") is not None
    except (ImportError, ValueError):
        return False


def _ort_available() -> bool:
    try:
        return importlib.util.find_spec("onnxruntime") is not None
    except (ImportError, ValueError):
        return False


_require_hco20_onnx = pytest.mark.skipif(
    not (HCO20_ONNX_DIR / "manifest.json").is_file() or not _ort_available(),
    reason="exported hco-u000020 ONNX bundle or onnxruntime unavailable",
)
_require_top10_onnx = pytest.mark.skipif(
    not (TOP10_ONNX_DIR / "manifest.json").is_file() or not _ort_available(),
    reason="exported top10-v1 ONNX bundle or onnxruntime unavailable",
)
_require_all_five_onnx = pytest.mark.skipif(
    not _ort_available()
    or any(not (LOCAL_CATALOG / name / "manifest.json").is_file() for name, _ in EXPORTED_FIVE_ONNX),
    reason="all 5 exported ONNX bundles or onnxruntime unavailable",
)
_require_onnx_pkg = pytest.mark.skipif(
    not _onnx_pkg_available() or not _ort_available(),
    reason="onnx or onnxruntime package unavailable",
)


def _make_synthetic_valid_onnx(
    path: Path,
    *,
    metadata_overrides: dict[str, str | None] | None = None,
    input_names: tuple[str, str, str, str] = ("state", "candidates", "mask", "history"),
    output_name: str = "logits",
    state_shape: list[int] | None = None,
    output_shape: list[int] | None = None,
    state_elem_type: int | None = None,
    output_elem_type: int | None = None,
    external_location: str | None = None,
    output_nan: bool = False,
) -> tuple[Path, str]:
    """Build a minimal deterministic 4-in/1-out ONNX model without needing PyTorch."""
    import onnx
    from onnx import TensorProto, helper

    s_shape = state_shape or [1, schema.STATE_DIM]
    o_shape = output_shape or [1, schema.TOPK]
    s_dtype = TensorProto.FLOAT if state_elem_type is None else state_elem_type
    o_dtype = TensorProto.FLOAT if output_elem_type is None else output_elem_type

    inputs = [
        helper.make_tensor_value_info(input_names[0], s_dtype, s_shape),
        helper.make_tensor_value_info(input_names[1], TensorProto.FLOAT, [1, schema.TOPK, schema.CANDIDATE_DIM]),
        helper.make_tensor_value_info(input_names[2], TensorProto.FLOAT, [1, schema.TOPK]),
        helper.make_tensor_value_info(input_names[3], TensorProto.FLOAT, [1, schema.HISTORY_LENGTH, schema.HISTORY_EVENT_DIM]),
    ]
    outputs = [
        helper.make_tensor_value_info(output_name, o_dtype, o_shape),
    ]
    o_cols = int(o_shape[-1])
    fill_val = float("nan") if output_nan else 0.25
    bias = helper.make_tensor("bias", TensorProto.FLOAT, [1, o_cols], [fill_val] * o_cols)
    if external_location is not None:
        bias.ClearField("float_data")
        bias.ClearField("raw_data")
        bias.data_location = TensorProto.EXTERNAL
        loc = bias.external_data.add()
        loc.key = "location"
        loc.value = external_location
        length = bias.external_data.add()
        length.key = "length"
        length.value = str(o_cols * 4)

    zero = helper.make_tensor("zero_f", TensorProto.FLOAT, [1], [0.0])
    nodes = []
    if s_dtype != TensorProto.FLOAT:
        nodes.append(helper.make_node("Cast", [input_names[0]], ["s_f32"], to=TensorProto.FLOAT))
        s_ref = "s_f32"
    else:
        s_ref = input_names[0]
    nodes.extend([
        helper.make_node("ReduceSum", [s_ref], ["s_sum"], keepdims=0),
        helper.make_node("ReduceSum", [input_names[1]], ["c_sum"], keepdims=0),
        helper.make_node("ReduceSum", [input_names[3]], ["h_sum"], keepdims=0),
        helper.make_node("Add", ["s_sum", "c_sum"], ["sc_sum"]),
        helper.make_node("Add", ["sc_sum", "h_sum"], ["all_sum"]),
        helper.make_node("Mul", ["all_sum", "zero_f"], ["zero_term"]),
    ])
    if o_cols == schema.TOPK:
        nodes.append(helper.make_node("Add", [input_names[2], "bias"], ["mb"]))
    else:
        nodes.append(helper.make_node("ReduceSum", [input_names[2]], ["m_sum"], keepdims=0))
        nodes.append(helper.make_node("Mul", ["m_sum", "zero_f"], ["m_zero"]))
        nodes.append(helper.make_node("Add", ["bias", "m_zero"], ["mb"]))

    if o_dtype != TensorProto.FLOAT:
        nodes.append(helper.make_node("Add", ["mb", "zero_term"], ["out_f32"]))
        nodes.append(helper.make_node("Cast", ["out_f32"], [output_name], to=o_dtype))
    else:
        nodes.append(helper.make_node("Add", ["mb", "zero_term"], [output_name]))

    graph = helper.make_graph(nodes, "synthetic_danks_actor", inputs, outputs, [bias, zero])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])

    props = dict(EXPECTED_SEMANTIC_METADATA)
    if metadata_overrides:
        for k, v in metadata_overrides.items():
            if v is None:
                props.pop(k, None)
            else:
                props[k] = v
    for k in sorted(props):
        p = model.metadata_props.add()
        p.key = k
        p.value = props[k]

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = model.SerializeToString()
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def _onnx_manifest(**overrides: Any) -> ModelManifest:
    data: dict[str, Any] = {
        "schema_version": 2,
        "model_id": "danks-v3-synthetic-onnx",
        "backend": "onnx",
        "provider": "danks_v3",
        "artifact": "weights/actor.onnx",
        "artifact_format": "onnx",
        "artifact_sha256": "0" * 64,
        "artifact_bytes": 1,
        "input_contract": "CanonicalPublicGameView.v1",
        "output_contract": "CanonicalAdviceResult.v1",
        "runtime_contract": DANKS_V3_FACTS_CONTRACT,
        "model_version": schema.FEATURE_VERSION,
        "training_version": "synthetic-onnx",
        "rules_version": "danks.gd-rules.c618f537.v1",
        "action_version": "danks.action.v1",
        "environment_version": "danks.environment.v1",
        "encoding_version": schema.FEATURE_VERSION,
        "algorithm": "structured-topk-selector",
        "architecture": "EfficientTeamBeliefTop10Selector",
        "runtime": "onnx",
        "classification": "experimental",
        "readiness": {
            "experimental": True,
            "production_ready": False,
            "strength_claim": False,
        },
        "capabilities": {
            "recommend": True,
            "top_n": True,
            "complete_action": False,
            "next_token_policy": False,
            "confirmed_decision": False,
            "beam_search": False,
            "belief": False,
            "search": False,
            "public_plus_self": True,
        },
    }
    data.update(overrides)
    return ModelManifest.from_dict(data)


def _write_raw_onnx_bundle(bundle_dir: Path, onnx_path: Path, onnx_sha: str, **manifest_overrides: Any) -> Path:
    (bundle_dir / "weights").mkdir(parents=True, exist_ok=True)
    dst = bundle_dir / "weights" / onnx_path.name
    shutil.copy2(onnx_path, dst)
    manifest = _onnx_manifest(
        artifact=f"weights/{onnx_path.name}",
        artifact_sha256=onnx_sha,
        artifact_bytes=dst.stat().st_size,
        **manifest_overrides,
    )
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
    (bundle_dir / "SHA256SUMS").write_text(f"{onnx_sha} *weights/{onnx_path.name}\n", encoding="utf-8")
    return bundle_dir


def _facts_for_sample(row: dict[str, Any]) -> DeclaredFacts:
    obs = row["observation"]
    cf = row.get("current_winning_declaration_fact") or {}
    if not obs["free_lead"] and cf.get("status") == "known":
        decl = CurrentWinningDeclarationFact(
            status="known",
            declaration=PublicDeclaration.from_dict(cf["declaration"]),
        )
    else:
        decl = CurrentWinningDeclarationFact(status="absent")
    return DeclaredFacts(
        schema="Guandan.DeclaredFacts.v2",
        current_winning_declaration=decl,
        history_origin="synthetic_normal_entry",
        public_history_complete="known",
        history_complete_value=True,
        transport_contiguous="known",
        transport_value=True,
    )


def _worker_roundtrip(messages: list[dict[str, Any]], *, threads: int = 1) -> list[dict[str, Any]]:
    """Run worker.run() in-process over StringIO streams without leaking thread env vars."""
    saved = {k: os.environ.get(k) for k in _THREAD_ENV_KEYS}
    try:
        inp = io.StringIO("".join(codec.dumps(m) for m in messages))
        out = io.StringIO()
        worker.run(threads=threads, requested_device="cpu", input_stream=inp, output_stream=out)
        return [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _walk_onnx_graph_recursive(graph: Any) -> tuple[int, int]:
    """Recursively count (nonzero_nodes, external_tensors) across graph, subgraphs & attrs."""
    import onnx

    nonzero = 0
    external = 0
    for init in graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            external += 1
    for sparse in graph.sparse_initializer:
        if sparse.values.data_location == onnx.TensorProto.EXTERNAL:
            external += 1
        if sparse.indices.data_location == onnx.TensorProto.EXTERNAL:
            external += 1
    for node in graph.node:
        if node.op_type == "NonZero":
            nonzero += 1
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR:
                if attr.t.data_location == onnx.TensorProto.EXTERNAL:
                    external += 1
            elif attr.type == onnx.AttributeProto.TENSORS:
                for t in attr.tensors:
                    if t.data_location == onnx.TensorProto.EXTERNAL:
                        external += 1
            elif attr.type == onnx.AttributeProto.GRAPH:
                sub_nz, sub_ext = _walk_onnx_graph_recursive(attr.g)
                nonzero += sub_nz
                external += sub_ext
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sub_g in attr.graphs:
                    sub_nz, sub_ext = _walk_onnx_graph_recursive(sub_g)
                    nonzero += sub_nz
                    external += sub_ext
    return nonzero, external


# ---------------------------------------------------------------------------
# Layer 1: Static Graph, Metadata Props & Boundary Operator Verification
# ---------------------------------------------------------------------------


@_require_hco20_onnx
@_require_onnx_pkg
def test_layer1_exported_onnx_static_graph_and_metadata_contract():
    import onnx

    bundle = load_bundle(HCO20_ONNX_DIR)
    raw = bundle.artifact_path.read_bytes()
    proto = onnx.load_from_string(raw)
    onnx.checker.check_model(proto)

    nonzero_count, external_count = _walk_onnx_graph_recursive(proto.graph)
    assert nonzero_count == 0
    assert external_count == 0

    props = {p.key: p.value for p in proto.metadata_props}
    for key, val in EXPECTED_SEMANTIC_METADATA.items():
        assert props.get(key) == val
    for prov_key in ("source_pt_sha256", "export_opset", "exporter_version"):
        assert props.get(prov_key)
    assert props["export_opset"] == "18"


@_require_hco20_onnx
def test_layer1_boundary_operators_pass_slots_wsum05_tactics_and_parity():
    bundle = load_bundle(HCO20_ONNX_DIR)
    loaded_onnx = load_onnx_selector(
        bundle.artifact_path, expected_sha256=bundle.manifest.artifact_sha256
    )
    assert loaded_onnx.runtime == "onnx"
    assert loaded_onnx.runtime_version != ""

    ranker = StructuralCandidateRanker()
    cases: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    # 1. Forced all-PASS (teammate holds Straight -> special_yield + empty action tokens)
    hand_pass = ["S3", "H4", "C6", "D8", "ST"]
    ctx_pass_d = {
        "my_seat": 0, "curRank": "2", "current_kind": "Straight", "current_rank": "A",
        "last_player": 2, "known_hand_cards": {"0": hand_pass}, "public_counts": [5, 10, 8, 12],
        "history": [{"player": 2, "kind": "Straight", "cards": ["HT", "HJ", "CQ", "DK", "SA"], "remaining": 8}],
        "played_cards": ["HT", "HJ", "CQ", "DK", "SA"],
    }
    ctx_pass = build_context(dict(ctx_pass_d))
    r_pass = ranker.rank(hand_pass, [ActionCandidate(index=0, kind="PASS", cards=(), rank="PASS")], ctx_pass, top_k=10)
    st, cd, mk = featurize_topk(hand_pass, ctx_pass, r_pass, top_k=10)
    hi = history_features(ctx_pass_d["history"], my_seat=0)
    cases.append(("forced_all_pass", st[None], cd[None], mk[None], hi[None]))

    # 2. Empty hand + PASS (CardTokenEncoder all_empty on both hand & candidate)
    st_empty = st.copy()
    st_empty[:schema.CARD_DIM] = 0.0
    cases.append(("empty_hand_and_pass", st_empty[None], cd[None], mk[None], hi[None]))

    # 3. Single-card w_sum=0.5 (CardTokenEncoder denom clamp_min(1.0))
    hand_1 = ["S3"]
    ctx_1 = build_context({"my_seat": 0, "curRank": "2", "current_kind": "Lead", "known_hand_cards": {"0": hand_1}, "public_counts": [1, 4, 3, 5]})
    r_1 = ranker.rank(hand_1, [ActionCandidate(index=0, kind="Single", cards=("S3",), rank="3")], ctx_1, top_k=10)
    st1, cd1, mk1 = featurize_topk(hand_1, ctx_1, r_1, top_k=10)
    hi1 = history_features((), my_seat=0)
    cases.append(("single_wsum_0p5", st1[None], cd1[None], mk1[None], hi1[None]))

    # 4. Bomb interrupt (opponent holds StraightPair, Bomb + PASS)
    hand_b = ["S9", "H9", "C9", "D9", "S3", "C5"]
    ctx_bd = {
        "my_seat": 0, "curRank": "2", "current_kind": "StraightPair", "current_rank": "Q",
        "last_player": 1, "known_hand_cards": {"0": hand_b}, "public_counts": [6, 3, 9, 8],
        "history": [{"player": 1, "kind": "StraightPair", "cards": ["SQ", "HQ", "SK", "HK", "SA", "HA"], "remaining": 3}],
        "played_cards": ["SQ", "HQ", "SK", "HK", "SA", "HA"],
    }
    ctx_b = build_context(dict(ctx_bd))
    r_b = ranker.rank(hand_b, [
        ActionCandidate(index=0, kind="PASS", cards=(), rank="PASS"),
        ActionCandidate(index=1, kind="Bomb", cards=("S9", "H9", "C9", "D9"), rank="9"),
    ], ctx_b, top_k=10)
    stb, cdb, mkb = featurize_topk(hand_b, ctx_b, r_b, top_k=10)
    hib = history_features(ctx_bd["history"], my_seat=0)
    cases.append(("bomb_interrupt", stb[None], cdb[None], mkb[None], hib[None]))

    # 5. history=None default zero fill
    logits_none_hist = loaded_onnx.model.policy_forward(st1[None], cd1[None], mk1[None], None)
    logits_zero_hist = loaded_onnx.model.policy_forward(st1[None], cd1[None], mk1[None], hi1[None])
    assert np.array_equal(logits_none_hist, logits_zero_hist)

    loaded_torch = None
    if _torch_available() and (HCO20_PT_DIR / "manifest.json").is_file():
        pt_bundle = load_bundle(HCO20_PT_DIR)
        loaded_torch = load_torch_selector(
            pt_bundle.artifact_path, expected_sha256=pt_bundle.manifest.artifact_sha256
        )

    f32_min = np.finfo(np.float32).min
    for name, s_in, c_in, m_in, h_in in cases:
        o_logits = loaded_onnx.model.policy_forward(s_in, c_in, m_in, h_in)
        assert o_logits.shape == (1, schema.TOPK)
        assert np.isfinite(o_logits).all(), name
        inv = m_in <= 0
        if inv.any():
            assert np.array_equal(o_logits[inv], np.full(int(inv.sum()), f32_min, dtype=np.float32)), name

        if loaded_torch is not None:
            import torch

            with torch.inference_mode():
                t_logits = loaded_torch.model.policy_forward(
                    torch.from_numpy(s_in),
                    torch.from_numpy(c_in),
                    torch.from_numpy(m_in),
                    torch.from_numpy(h_in),
                ).numpy()
            val = m_in > 0
            assert np.allclose(o_logits[val], t_logits[val], atol=1e-5, rtol=1e-6), name
            o_top = int(np.argmax(np.where(val[0], o_logits[0], -np.inf)))
            t_top = int(np.argmax(np.where(val[0], t_logits[0], -np.inf)))
            assert o_top == t_top, name


# ---------------------------------------------------------------------------
# Layer 2: Multi-Weight Catalog & Full Golden Fixtures (Baseline + All 38 Samples)
# ---------------------------------------------------------------------------


@_require_all_five_onnx
def test_layer2_local_catalog_scan_clean_and_all_five_onnx_recommend():
    scan = scan_catalog(LOCAL_CATALOG)
    assert scan.problems == (), scan.problems
    by_dir = {entry.directory: entry for entry in scan.entries}
    for dname, expected_mid in EXPORTED_FIVE_ONNX:
        assert dname in by_dir
        entry = by_dir[dname]
        assert entry.model_id == expected_mid
        assert entry.provider == "danks_v3"
        assert entry.backend == "onnx"

    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))["samples"]
    sample = next(row for row in samples if row["sample_id"] == "danks-p1-wild-03")
    view = CanonicalPublicGameView.from_dict(sample["observation"])
    facts = _facts_for_sample(sample)

    for dname, _ in EXPORTED_FIVE_ONNX:
        bundle = load_bundle(LOCAL_CATALOG / dname)
        advisor = DanksV3Advisor(bundle, requested_device="cpu")
        try:
            meta = advisor.load()
            assert meta.status == "loaded"
            assert meta.backend == "onnx" and meta.runtime == "onnx"
            assert meta.device_evidence in {"danks.v3.cpu.native", "danks.v3.cpu.python"}
            result = advisor.recommend(view, f"req-{dname}", declared_facts=facts)
            validate_advice_for_view(view, result, declared_facts=facts)
            assert result.candidates
        finally:
            advisor.close()


@_require_top10_onnx
def test_layer2_top10_onnx_matches_baseline_opening_and_samples_32():
    """Verify baseline_opening_newret_v3.json AND all 38 samples in samples_32.json."""
    bundle = load_bundle(TOP10_ONNX_DIR)
    adv_onnx = DanksV3Advisor(bundle, requested_device="cpu")
    adv_onnx.load()
    try:
        # Part A: Golden opening baseline (baseline_opening_seed_20261120 + newret_v3)
        engine = RecommendationEngine(adv_onnx._loaded)
        baseline = json.loads(BASELINE_SEED.read_text(encoding="utf-8"))
        newret_v3 = json.loads(BASELINE_NEWRET_V3.read_text(encoding="utf-8"))
        hand = list(baseline["hand_danks_labels"])
        ctx = {
            "my_seat": 0, "curRank": "2", "current_kind": "Lead",
            "known_hand_cards": {"0": hand}, "public_counts": [27] * 4,
            "history": [], "played_cards": [],
        }
        legal = normalize_engine_rows(baseline["engine_raw_action_rows"])
        rec = engine.recommend(hand, ctx, legal)
        assert [rec.selected.kind, rec.selected.rank, sorted(rec.selected.cards)] == (
            newret_v3["selected_first_recommendation"]
        )
        assert np.allclose(
            np.asarray(rec.logits, dtype=np.float32),
            np.asarray(newret_v3["logits"], dtype=np.float32),
            atol=1e-5,
            rtol=1e-6,
        )

        # Part B: All 38 valid samples in samples_32.json through full DanksV3Advisor
        samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))["samples"]
        assert len(samples) == 38

        loaded_torch = None
        prev_threads = None
        if _torch_available() and (TOP10_PT_DIR / "manifest.json").is_file():
            import torch

            prev_threads = torch.get_num_threads()
            torch.set_num_threads(1)
            pt_bundle = load_bundle(TOP10_PT_DIR)
            loaded_torch = load_torch_selector(
                pt_bundle.artifact_path, expected_sha256=pt_bundle.manifest.artifact_sha256
            )

        captured_inputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        orig_forward = adv_onnx._loaded.model.policy_forward

        def spy_forward(s, c, m, h=None):
            out = orig_forward(s, c, m, h)
            captured_inputs["last"] = (s, c, m, h, out)
            return out

        adv_onnx._loaded.model.policy_forward = spy_forward
        try:
            for row in samples:
                view = CanonicalPublicGameView.from_dict(row["observation"])
                facts = _facts_for_sample(row)
                captured_inputs.clear()
                result = adv_onnx.recommend(view, row["sample_id"], declared_facts=facts)
                validate_advice_for_view(view, result, declared_facts=facts)
                assert result.candidates, row["sample_id"]
                assert "last" in captured_inputs
                s_in, c_in, m_in, h_in, o_logits = captured_inputs["last"]
                if loaded_torch is not None:
                    import torch

                    with torch.inference_mode():
                        t_logits = loaded_torch.model.policy_forward(
                            torch.from_numpy(s_in),
                            torch.from_numpy(c_in),
                            torch.from_numpy(m_in),
                            torch.from_numpy(h_in),
                        ).numpy()
                    valid = m_in > 0
                    assert np.allclose(o_logits[valid], t_logits[valid], atol=1e-5, rtol=1e-6), row["sample_id"]
                    o_top = int(np.argmax(np.where(valid[0], o_logits[0], -np.inf)))
                    t_top = int(np.argmax(np.where(valid[0], t_logits[0], -np.inf)))
                    assert o_top == t_top, row["sample_id"]
        finally:
            adv_onnx._loaded.model.policy_forward = orig_forward
            if prev_threads is not None:
                import torch

                torch.set_num_threads(prev_threads)
    finally:
        adv_onnx.close()


# ---------------------------------------------------------------------------
# Layer 3: Systematic High-Risk Matrix (Slots 1..10, PASS Pos, History 0..15, 4 Tactics)
# ---------------------------------------------------------------------------


@_require_hco20_onnx
def test_layer3_high_risk_matrix_slots_pass_history_and_tactics():
    """Verify slot counts 1..10, PASS at first/middle/last, history 0..15, and all 4 tactical branches."""
    bundle = load_bundle(HCO20_ONNX_DIR)
    loaded_onnx = load_onnx_selector(
        bundle.artifact_path, expected_sha256=bundle.manifest.artifact_sha256
    )
    loaded_torch = None
    prev_threads = None
    if _torch_available() and (HCO20_PT_DIR / "manifest.json").is_file():
        import torch

        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        pt_bundle = load_bundle(HCO20_PT_DIR)
        loaded_torch = load_torch_selector(
            pt_bundle.artifact_path, expected_sha256=pt_bundle.manifest.artifact_sha256
        )

    deck = [
        f"{suit}{rank}"
        for _ in range(2)
        for suit in ("S", "H", "C", "D")
        for rank in ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
    ] + ["BJ", "BJ", "RJ", "RJ"]
    ranker = StructuralCandidateRanker()
    rng = random.Random(20261207)

    slot_counts_seen: set[int] = set()
    pass_positions_seen: set[str] = set()
    hist_lengths_seen: set[int] = set()
    tactical_branches_seen: set[str] = set()
    cases: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    # Sweep ALL history lengths 0..15 and ALL slot counts 1..10 + PASS first/middle/last
    # Use a 14-card hand with 12+ distinct ranks so ranker produces a full 10 distinct actions.
    base_distinct_hand = [
        "S3", "H4", "C5", "D6", "S7", "H8", "C9", "DT", "SJ", "HQ", "CK", "DA", "BJ", "RJ",
    ]
    for h_len in range(schema.HISTORY_LENGTH + 1):  # 0..15 inclusive
        hand = list(base_distinct_hand)
        rem_deck = [c for c in deck if c not in hand]
        rng.shuffle(rem_deck)
        legal_all = legal_lead_candidates(hand, 2)
        k_target = (h_len % schema.TOPK) + 1  # covers 1..10 across 0..15

        hist_events = []
        for step in range(h_len):
            seat = (step + 1) % 4
            if step % 3 == 0:
                hist_events.append({"player": seat, "kind": "PASS", "cards": [], "remaining": max(1, 20 - step)})
            else:
                hist_events.append({"player": seat, "kind": "Single", "cards": [rem_deck[step]], "remaining": max(1, 20 - step)})

        ctx = build_context({
            "my_seat": 0, "curRank": "2", "current_kind": "Single", "current_rank": "7",
            "last_player": 2 if h_len % 2 == 0 else 1,
            "known_hand_cards": {"0": hand},
            "public_counts": [len(hand), 10, 4 if h_len % 2 == 0 else 12, 10],
            "history": hist_events,
            "played_cards": [c for ev in hist_events for c in ev["cards"]],
        })
        ranked_full = ranker.rank(
            hand,
            [ActionCandidate(index=0, kind="PASS", cards=(), rank="PASS"), *legal_all],
            ctx,
            top_k=schema.TOPK,
        )
        assert len(ranked_full) == schema.TOPK
        pass_rows = [row for row in ranked_full if row.action.kind == "PASS"]
        non_pass_rows = [row for row in ranked_full if row.action.kind != "PASS"]
        if k_target == 1:
            ranked = pass_rows[:1] if pass_rows else ranked_full[:1]
        elif pass_rows:
            non_pass_slice = non_pass_rows[: k_target - 1]
            if h_len % 3 == 0:
                ranked = [pass_rows[0], *non_pass_slice]
            elif h_len % 3 == 1 and k_target >= 3:
                mid = k_target // 2
                ranked = [*non_pass_slice[:mid], pass_rows[0], *non_pass_slice[mid:]]
            else:
                ranked = [*non_pass_slice, pass_rows[0]]
        else:
            ranked = ranked_full[:k_target]

        st, cd, mk = featurize_topk(hand, ctx, ranked, top_k=schema.TOPK)
        hi = history_features(hist_events, my_seat=0)

        k_actual = int(mk.sum())
        assert k_actual == k_target
        slot_counts_seen.add(k_actual)
        hist_lengths_seen.add(h_len)
        for slot_idx, row in enumerate(ranked):
            if row.action.kind == "PASS":
                if slot_idx == 0:
                    pass_positions_seen.add("first")
                elif slot_idx == k_actual - 1:
                    pass_positions_seen.add("last")
                else:
                    pass_positions_seen.add("middle")
        cases.append((f"sweep_k{k_actual}_h{h_len}", st[None], cd[None], mk[None], hi[None]))

    # Explicitly cover any remaining PASS slot position (middle) deterministically by swapping candidate rows
    if "middle" not in pass_positions_seen:
        s_ref, c_ref, m_ref, h_ref = cases[5][1], cases[5][2].copy(), cases[5][3], cases[5][4]
        pass_col = schema.CARD_DIM + schema.ACTION_KINDS.index("PASS")
        pass_rows = [i for i in range(int(m_ref.sum())) if c_ref[0, i, pass_col] > 0.5]
        if pass_rows and int(m_ref.sum()) >= 3:
            src_i = pass_rows[0]
            mid_i = int(m_ref.sum()) // 2
            c_ref[0, [src_i, mid_i]] = c_ref[0, [mid_i, src_i]]
            pass_positions_seen.add("middle")
            cases.append(("explicit_pass_middle", s_ref, c_ref, m_ref, h_ref))

    # Explicitly exercise all 4 _team_tactical_interactions branches:
    # 3 special_yield trick kinds (Straight / StraightPair / StraightTriple) with teammate holder + PASS
    for special_kind, trick_cards in (
        ("Straight", ["S5", "H6", "C7", "D8", "S9"]),
        ("StraightPair", ["S5", "H5", "C6", "D6", "S7", "H7"]),
        ("StraightTriple", ["S5", "H5", "C5", "D6", "S6", "H6"]),
    ):
        hand_t = ["S3", "H4", "C8", "DQ", "SK"]
        ctx_t = build_context({
            "my_seat": 0, "curRank": "2", "current_kind": special_kind, "current_rank": "7",
            "last_player": 2, "known_hand_cards": {"0": hand_t}, "public_counts": [5, 10, 2, 10],
            "history": [{"player": 2, "kind": special_kind, "cards": trick_cards, "remaining": 2}],
            "played_cards": trick_cards,
        })
        ranked_t = ranker.rank(hand_t, [ActionCandidate(index=0, kind="PASS", cards=(), rank="PASS")], ctx_t, top_k=10)
        st_t, cd_t, mk_t = featurize_topk(hand_t, ctx_t, ranked_t, top_k=10)
        hi_t = history_features([{"player": 2, "kind": special_kind, "cards": trick_cards, "remaining": 2}], my_seat=0)
        cases.append((f"tactic_special_yield_{special_kind}", st_t[None], cd_t[None], mk_t[None], hi_t[None]))
        tactical_branches_seen.add(f"special_yield_{special_kind}")

    # Bomb interrupt branch (opponent holds trick, Bomb + StraightFlush + FourKings + PASS with only_bomb_response=1.0)
    hand_bi = ["S9", "H9", "C9", "D9", "S3", "S4", "S5", "S6", "S7", "BJ", "BJ", "RJ", "RJ"]
    ctx_bi = build_context({
        "my_seat": 0, "curRank": "2", "current_kind": "StraightPair", "current_rank": "A",
        "last_player": 1, "known_hand_cards": {"0": hand_bi}, "public_counts": [len(hand_bi), 2, 10, 10],
        "history": [{"player": 1, "kind": "StraightPair", "cards": ["SQ", "HQ", "SK", "HK", "SA", "HA"], "remaining": 2}],
        "played_cards": ["SQ", "HQ", "SK", "HK", "SA", "HA"],
    })
    ranked_bi = ranker.rank(hand_bi, [
        ActionCandidate(index=0, kind="PASS", cards=(), rank="PASS"),
        ActionCandidate(index=1, kind="Bomb", cards=("S9", "H9", "C9", "D9"), rank="9"),
        ActionCandidate(index=2, kind="StraightFlush", cards=("S3", "S4", "S5", "S6", "S7"), rank="7"),
        ActionCandidate(index=3, kind="FourKings", cards=("BJ", "BJ", "RJ", "RJ"), rank="RJ"),
    ], ctx_bi, top_k=10)
    st_bi, cd_bi, mk_bi = featurize_topk(hand_bi, ctx_bi, ranked_bi, top_k=10)
    hi_bi = history_features([{"player": 1, "kind": "StraightPair", "cards": ["SQ", "HQ", "SK", "HK", "SA", "HA"], "remaining": 2}], my_seat=0)
    cases.append(("tactic_bomb_interrupt", st_bi[None], cd_bi[None], mk_bi[None], hi_bi[None]))
    tactical_branches_seen.add("bomb_interrupt")

    assert slot_counts_seen == set(range(1, schema.TOPK + 1)), slot_counts_seen
    assert hist_lengths_seen == set(range(0, schema.HISTORY_LENGTH + 1)), hist_lengths_seen
    assert pass_positions_seen == {"first", "middle", "last"}, pass_positions_seen
    assert tactical_branches_seen == {
        "special_yield_Straight", "special_yield_StraightPair",
        "special_yield_StraightTriple", "bomb_interrupt",
    }

    f32_min = np.finfo(np.float32).min
    try:
        for name, s_in, c_in, m_in, h_in in cases:
            o_logits = loaded_onnx.model.policy_forward(s_in, c_in, m_in, h_in)
            assert o_logits.shape == (1, schema.TOPK) and np.isfinite(o_logits).all(), name
            inv = m_in <= 0
            if inv.any():
                assert np.array_equal(o_logits[inv], np.full(int(inv.sum()), f32_min, dtype=np.float32)), name
            if loaded_torch is not None:
                import torch

                with torch.inference_mode():
                    t_logits = loaded_torch.model.policy_forward(
                        torch.from_numpy(s_in),
                        torch.from_numpy(c_in),
                        torch.from_numpy(m_in),
                        torch.from_numpy(h_in),
                    ).numpy()
                val = m_in > 0
                assert np.allclose(o_logits[val], t_logits[val], atol=1e-5, rtol=1e-6), name
                assert int(np.argmax(np.where(val[0], o_logits[0], -np.inf))) == (
                    int(np.argmax(np.where(val[0], t_logits[0], -np.inf)))
                ), name
    finally:
        if prev_threads is not None:
            import torch

            torch.set_num_threads(prev_threads)


# ---------------------------------------------------------------------------
# Layer 4: Security, Semantic Contract, Fail-Closed Negatives & Worker JSONL
# ---------------------------------------------------------------------------


@_require_onnx_pkg
def test_layer4_external_data_traversal_rejected_fail_closed(tmp_path: Path):
    """A malicious ONNX referencing TensorProto.EXTERNAL must fail closed with zero disk read."""
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"\x00\x00\x80\x3f" * 10)
    evil_dir = tmp_path / "bundle" / "weights"
    evil_path, evil_sha = _make_synthetic_valid_onnx(
        evil_dir / "evil.onnx",
        external_location="../../secret.bin",
    )
    with pytest.raises(DanksV3LoaderError) as excinfo:
        load_onnx_model(evil_path, expected_sha256=evil_sha)
    assert excinfo.value.code == "MODEL_CHECKPOINT_INVALID"

    bundle_dir = _write_raw_onnx_bundle(tmp_path / "evil_bundle", evil_path, evil_sha)
    advisor = DanksV3Advisor(load_bundle(bundle_dir), requested_device="cpu")
    with pytest.raises(ModelBackendError) as adv_exc:
        advisor.load()
    assert adv_exc.value.code == "MODEL_LOAD_FAILED"

    replies = _worker_roundtrip([
        codec.envelope("load", {"request_id": "r1"}, source=str(bundle_dir)),
        codec.envelope("close", {"request_id": "r2"}),
    ])
    err = next(m for m in replies if m["type"] == "error")
    assert err["error_code"] == "MODEL_LOAD_FAILED"
    assert err["error_code"] in MODEL_MESSAGES


@_require_onnx_pkg
def test_layer4_corrupt_truncated_oversized_and_hash_tamper_rejected(tmp_path: Path, monkeypatch):
    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"this_is_not_a_valid_onnx_protobuf_payload")
    corrupt_sha = hashlib.sha256(corrupt.read_bytes()).hexdigest()
    with pytest.raises(DanksV3LoaderError) as e_corrupt:
        load_onnx_model(corrupt, expected_sha256=corrupt_sha)
    assert e_corrupt.value.code == "MODEL_CHECKPOINT_INVALID"

    empty = tmp_path / "empty.onnx"
    empty.write_bytes(b"")
    with pytest.raises(DanksV3LoaderError) as e_empty:
        load_onnx_model(empty, expected_sha256=hashlib.sha256(b"").hexdigest())
    assert e_empty.value.code == "MODEL_CHECKPOINT_INVALID"

    good_path, _ = _make_synthetic_valid_onnx(tmp_path / "good.onnx")
    raw_good = good_path.read_bytes()
    trunc = tmp_path / "trunc.onnx"
    trunc.write_bytes(raw_good[: len(raw_good) // 2])
    with pytest.raises(DanksV3LoaderError) as e_trunc:
        load_onnx_model(trunc, expected_sha256=hashlib.sha256(trunc.read_bytes()).hexdigest())
    assert e_trunc.value.code == "MODEL_CHECKPOINT_INVALID"

    with pytest.raises(DanksV3LoaderError) as e_hash:
        load_onnx_model(good_path, expected_sha256="f" * 64)
    assert e_hash.value.code == "MODEL_SOURCE_IDENTITY_MISMATCH"

    real_stat = Path.stat

    class _FakeStat:
        def __init__(self, orig):
            self._orig = orig
            self.st_size = MAX_ONNX_MODEL_BYTES + 1
            self.st_mode = orig.st_mode

    monkeypatch.setattr(
        Path,
        "stat",
        lambda self, *a, **kw: _FakeStat(real_stat(self, *a, **kw)) if self == good_path else real_stat(self, *a, **kw),
    )
    with pytest.raises(DanksV3LoaderError) as e_big:
        load_onnx_model(good_path, expected_sha256=hashlib.sha256(raw_good).hexdigest())
    assert e_big.value.code == "MODEL_CHECKPOINT_INVALID"


@_require_onnx_pkg
@pytest.mark.parametrize("key", sorted(EXPECTED_SEMANTIC_METADATA.keys()))
def test_layer4_missing_or_tampered_metadata_prop_rejected(tmp_path: Path, key: str):
    p_miss, sha_miss = _make_synthetic_valid_onnx(
        tmp_path / f"miss_{key}.onnx", metadata_overrides={key: None}
    )
    with pytest.raises(DanksV3LoaderError) as exc_miss:
        load_onnx_model(p_miss, expected_sha256=sha_miss)
    assert exc_miss.value.code == "MODEL_VERSION_UNSUPPORTED"

    p_bad, sha_bad = _make_synthetic_valid_onnx(
        tmp_path / f"bad_{key}.onnx", metadata_overrides={key: "tampered_value"}
    )
    with pytest.raises(DanksV3LoaderError) as exc_bad:
        load_onnx_model(p_bad, expected_sha256=sha_bad)
    assert exc_bad.value.code == "MODEL_VERSION_UNSUPPORTED"


@_require_onnx_pkg
def test_layer4_wrong_io_names_shapes_dtypes_and_nan_probe_rejected(tmp_path: Path):
    from onnx import TensorProto

    bad_specs = [
        ("bad_in_name", {"input_names": ("state_wrong", "candidates", "mask", "history")}, "MODEL_CHECKPOINT_INVALID"),
        ("bad_in_shape", {"state_shape": [1, schema.STATE_DIM - 1]}, "MODEL_CHECKPOINT_INVALID"),
        ("bad_in_dtype_f64", {"state_elem_type": TensorProto.DOUBLE}, "MODEL_CHECKPOINT_INVALID"),
        ("bad_in_dtype_i64", {"state_elem_type": TensorProto.INT64}, "MODEL_CHECKPOINT_INVALID"),
        ("bad_out_name", {"output_name": "scores"}, "MODEL_CHECKPOINT_INVALID"),
        ("bad_out_shape", {"output_shape": [1, 5]}, "MODEL_CHECKPOINT_INVALID"),
        ("bad_out_dtype_f64", {"output_elem_type": TensorProto.DOUBLE}, "MODEL_CHECKPOINT_INVALID"),
        ("nan_out", {"output_nan": True}, "MODEL_WEIGHTS_INVALID"),
    ]
    for label, kwargs, expected_loader_code in bad_specs:
        p, sha = _make_synthetic_valid_onnx(tmp_path / f"{label}.onnx", **kwargs)
        with pytest.raises(DanksV3LoaderError) as exc_loader:
            load_onnx_model(p, expected_sha256=sha)
        assert exc_loader.value.code == expected_loader_code, label

        bdir = _write_raw_onnx_bundle(tmp_path / f"bundle_{label}", p, sha, model_id=f"danks-v3-{label}")
        adv = DanksV3Advisor(load_bundle(bdir), requested_device="cpu")
        with pytest.raises(ModelBackendError) as exc_adv:
            adv.load()
        assert exc_adv.value.code == "MODEL_LOAD_FAILED", label


@_require_onnx_pkg
def test_layer4_symlink_reparse_and_oversized_prehash_rejected(tmp_path: Path, monkeypatch):
    from guance.infrastructure.model.danks_v3 import onnx_runtime as ort_mod
    from guance.infrastructure.model.danks_v3 import provider as prov_mod
    from tests.model.windows_junction import make_junction

    good_path, good_sha = _make_synthetic_valid_onnx(tmp_path / "target_dir" / "good.onnx")

    # 1. Real Windows directory junction for bundle/weights -> rejected by DanksV3Advisor.load & load_onnx_model
    junc_bundle = tmp_path / "junc_bundle"
    junc_bundle.mkdir()
    make_junction(junc_bundle / "weights", good_path.parent)
    manifest = _onnx_manifest(
        artifact="weights/good.onnx",
        artifact_sha256=good_sha,
        artifact_bytes=good_path.stat().st_size,
    )
    (junc_bundle / "manifest.json").write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
    (junc_bundle / "SHA256SUMS").write_text(f"{good_sha} *weights/good.onnx\n", encoding="utf-8")

    adv = DanksV3Advisor(ModelBundle(manifest, junc_bundle), requested_device="cpu")
    with pytest.raises(ModelBackendError) as e_junc:
        adv.load()
    assert e_junc.value.code == "ARTIFACT_PATH_INVALID"

    with pytest.raises(DanksV3LoaderError) as e_ort_junc:
        load_onnx_model(junc_bundle / "weights" / "good.onnx", expected_sha256=good_sha)
    assert e_ort_junc.value.code == "MODEL_SOURCE_INVALID"

    # 2. File-level reparse point rejected BEFORE sha256_file runs in build_bundle
    sha_calls = []
    real_sha = prov_mod.sha256_file

    def spy_sha(p: Path) -> str:
        sha_calls.append(p)
        return real_sha(p)

    monkeypatch.setattr(prov_mod, "sha256_file", spy_sha)
    monkeypatch.setattr(prov_mod, "is_reparse_point", lambda p: Path(p) == good_path)
    monkeypatch.setattr(ort_mod, "is_reparse_point", lambda p: Path(p) == good_path)

    with pytest.raises(ModelBackendError) as e_build_rep:
        build_bundle(good_path, tmp_path / "b_rep", expected_sha256=good_sha, model_id="danks-v3-rep")
    assert e_build_rep.value.code == "MODEL_SOURCE_INVALID"
    assert sha_calls == []

    with pytest.raises(DanksV3LoaderError) as e_ort_rep:
        load_onnx_model(good_path, expected_sha256=good_sha)
    assert e_ort_rep.value.code == "MODEL_SOURCE_INVALID"

    # 3. Oversized ONNX rejected in build_bundle BEFORE sha256_file runs
    monkeypatch.setattr(prov_mod, "is_reparse_point", lambda _p: False)
    real_stat = Path.stat

    class _HugeStat:
        def __init__(self, orig):
            self.st_size = MAX_ONNX_MODEL_BYTES + 1
            self.st_mode = orig.st_mode

    monkeypatch.setattr(
        Path,
        "stat",
        lambda self, *a, **kw: _HugeStat(real_stat(self, *a, **kw)) if self == good_path else real_stat(self, *a, **kw),
    )
    with pytest.raises(ModelBackendError) as e_big_build:
        build_bundle(good_path, tmp_path / "b_big", expected_sha256=good_sha, model_id="danks-v3-big")
    assert e_big_build.value.code == "MODEL_LOAD_FAILED"
    assert sha_calls == []


@_require_onnx_pkg
def test_layer4_all_zero_mask_and_non_finite_all_inputs_blocked_before_session_run(tmp_path: Path, monkeypatch):
    good_path, good_sha = _make_synthetic_valid_onnx(tmp_path / "good.onnx")
    loaded = load_onnx_selector(good_path, expected_sha256=good_sha)
    model = loaded.model

    run_calls = 0
    real_run = model._session.run

    def spy_run(*args, **kwargs):
        nonlocal run_calls
        run_calls += 1
        return real_run(*args, **kwargs)

    monkeypatch.setattr(model._session, "run", spy_run)

    s = np.zeros((1, schema.STATE_DIM), dtype=np.float32)
    c = np.zeros((1, schema.TOPK, schema.CANDIDATE_DIM), dtype=np.float32)
    m_one = np.ones((1, schema.TOPK), dtype=np.float32)
    m_zero = np.zeros((1, schema.TOPK), dtype=np.float32)
    h = np.zeros((1, schema.HISTORY_LENGTH, schema.HISTORY_EVENT_DIM), dtype=np.float32)

    # All-zero mask blocked before session.run
    with pytest.raises(ValueError, match="mask"):
        model.policy_forward(s, c, m_zero, h)
    assert run_calls == 0

    # Non-finite values (NaN and Inf) in ALL 4 inputs blocked before session.run
    for bad_val in (np.nan, np.inf, -np.inf):
        s_bad = s.copy(); s_bad[0, 0] = bad_val
        c_bad = c.copy(); c_bad[0, 0, 0] = bad_val
        m_bad = m_one.copy(); m_bad[0, 0] = bad_val
        h_bad = h.copy(); h_bad[0, 0, 0] = bad_val
        for args in ((s_bad, c, m_one, h), (s, c_bad, m_one, h), (s, c, m_bad, h), (s, c, m_one, h_bad)):
            with pytest.raises(ValueError, match="non-finite"):
                model.policy_forward(*args)
            assert run_calls == 0

    # RecommendationEngine.recommend() also rejects all-zero mask before session.run
    from guance.infrastructure.model.danks_v3 import core as core_mod

    real_featurize = core_mod.featurize_topk

    def zero_mask_featurize(hand, ctx, ranked, *, top_k=10):
        st, cd, mk = real_featurize(hand, ctx, ranked, top_k=top_k)
        return st, cd, np.zeros_like(mk)

    monkeypatch.setattr(core_mod, "featurize_topk", zero_mask_featurize)
    engine = RecommendationEngine(loaded)
    hand = ["S3", "H3", "S4"]
    ctx = {"my_seat": 0, "curRank": "2", "current_kind": "Lead", "known_hand_cards": {"0": hand}, "public_counts": [27] * 4}
    legal = normalize_engine_rows([["Single", "3", ["S3"]]])
    with pytest.raises(DanksV3CoreError) as e_core:
        engine.recommend(hand, ctx, legal)
    assert e_core.value.code == "INFERENCE_MASK_EMPTY"
    assert run_calls == 0

    # Valid call invokes session.run exactly once
    out = model.policy_forward(s, c, m_one, h)
    assert out.shape == (1, schema.TOPK) and np.isfinite(out).all()
    assert run_calls == 1


def test_layer4_provider_rejects_mixed_manifests_and_extra_keys():
    provider = DanksV3Provider()
    for rc in (DANKS_V3_FACTS_CONTRACT, DANKS_V3_ONNX_RUNTIME_CONTRACT):
        m_ok = _onnx_manifest(runtime_contract=rc)
        provider.validate(m_ok)
        provider.validate_discovery(m_ok)

    for overrides in (
        {"backend": "onnx", "runtime": "onnx", "artifact_format": "pt"},
        {"backend": "onnx", "runtime": "torch", "artifact_format": "onnx"},
        {"backend": "torch", "runtime": "onnx", "artifact_format": "pt"},
        {"backend": "onnx", "runtime": "onnx", "runtime_contract": "danks.v3.torch.cpu.v1"},
        {"backend": "torch", "runtime": "torch", "artifact_format": "pt", "runtime_contract": DANKS_V3_ONNX_RUNTIME_CONTRACT},
    ):
        m_bad = _onnx_manifest(**overrides)
        with pytest.raises(ModelBackendError):
            provider.validate(m_bad)
        with pytest.raises(ModelBackendError):
            provider.validate_discovery(m_bad)

    raw = _onnx_manifest().to_dict()
    raw["custom_extra_key"] = "forbidden"
    with pytest.raises(ModelBackendError) as exc:
        ModelManifest.from_dict(raw)
    assert exc.value.code == "MANIFEST_INVALID"


@_require_onnx_pkg
def test_layer4_cuda_request_and_missing_runtimes_fail_closed_no_fallback(tmp_path: Path, monkeypatch):
    good_path, good_sha = _make_synthetic_valid_onnx(tmp_path / "good.onnx")
    bundle = build_bundle(
        good_path,
        tmp_path / "onnx-bundle",
        expected_sha256=good_sha,
        model_id="danks-v3-good-onnx",
    )
    assert bundle.manifest.backend == "onnx"
    assert bundle.manifest.runtime == "onnx"
    assert bundle.manifest.artifact_format == "onnx"

    adv_cuda = DanksV3Advisor(bundle, requested_device="cuda")
    with pytest.raises(ModelBackendError) as e_cuda:
        adv_cuda.load()
    assert e_cuda.value.code == "MODEL_UNAVAILABLE"

    import builtins
    real_import = builtins.__import__

    def block_ort(name, *a, **kw):
        if name == "onnxruntime" or name.startswith("onnxruntime."):
            raise ImportError("simulated missing onnxruntime")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", block_ort)
    adv_no_ort = DanksV3Advisor(bundle, requested_device="cpu")
    with pytest.raises(ModelBackendError) as e_no_ort:
        adv_no_ort.load()
    assert e_no_ort.value.code == "MODEL_UNAVAILABLE"

    replies = _worker_roundtrip([
        codec.envelope("load", {"request_id": "r1"}, source=str(bundle.root)),
        codec.envelope("close", {"request_id": "r2"}),
    ])
    err = next(m for m in replies if m["type"] == "error")
    assert err["error_code"] == "MODEL_UNAVAILABLE"
    monkeypatch.undo()

    bad_meta_path, bad_meta_sha = _make_synthetic_valid_onnx(
        tmp_path / "bad_meta.onnx", metadata_overrides={"history_protocol": "wrong_protocol"}
    )
    bad_meta_dir = _write_raw_onnx_bundle(tmp_path / "bad_meta_bundle", bad_meta_path, bad_meta_sha)
    replies_ver = _worker_roundtrip([
        codec.envelope("load", {"request_id": "r3"}, source=str(bad_meta_dir)),
        codec.envelope("close", {"request_id": "r4"}),
    ])
    err_ver = next(m for m in replies_ver if m["type"] == "error")
    assert err_ver["error_code"] == "MODEL_VERSION_UNSUPPORTED"

    pt_file = tmp_path / "dummy.pt"
    pt_file.write_bytes(b"placeholder_pt_bytes")
    pt_sha = hashlib.sha256(pt_file.read_bytes()).hexdigest()

    def block_torch(name, *a, **kw):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("simulated missing torch")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", block_torch)
    with pytest.raises(DanksV3LoaderError) as e_no_torch:
        load_torch_selector(pt_file, expected_sha256=pt_sha)
    assert e_no_torch.value.code == "MODEL_UNAVAILABLE"

    with pytest.raises(DanksV3LoaderError) as e_no_torch2:
        load_selector(pt_file, expected_sha256=pt_sha, runtime="torch")
    assert e_no_torch2.value.code == "MODEL_UNAVAILABLE"


@_require_onnx_pkg
def test_layer4_build_bundle_onnx_error_whitelist_and_no_torch(tmp_path: Path):
    bad_onnx = tmp_path / "broken.onnx"
    bad_onnx.write_bytes(b"corrupt")
    bad_sha = hashlib.sha256(b"corrupt").hexdigest()
    with pytest.raises(ModelBackendError) as e_bad:
        build_bundle(bad_onnx, tmp_path / "b1", expected_sha256=bad_sha, model_id="danks-v3-broken-onnx")
    assert e_bad.value.code == "MODEL_LOAD_FAILED"

    old_onnx, old_sha = _make_synthetic_valid_onnx(
        tmp_path / "old.onnx", metadata_overrides={"feature_version": "legacy_v1"}
    )
    with pytest.raises(ModelBackendError) as e_ver:
        build_bundle(old_onnx, tmp_path / "b2", expected_sha256=old_sha, model_id="danks-v3-old-onnx")
    assert e_ver.value.code == "MODEL_VERSION_UNSUPPORTED"

    good_onnx, good_sha = _make_synthetic_valid_onnx(tmp_path / "ok.onnx")
    with pytest.raises(ModelBackendError) as e_mis:
        build_bundle(good_onnx, tmp_path / "b3", expected_sha256=good_sha, model_id="danks-v3-mis", runtime="torch")
    assert e_mis.value.code == "MODEL_SOURCE_INVALID"

    bundle = build_bundle(good_onnx, tmp_path / "b4", expected_sha256=good_sha, model_id="danks-v3-ok-onnx")
    validated_files = _validated_packaged_catalog_bundle(bundle.root)
    assert len(validated_files) == 3
    projected = _project({"provider": "danks_v3", "backend": "onnx", "runtime": "onnx"}, _META, [100])
    assert projected == {"provider": "danks_v3", "backend": "onnx", "runtime": "onnx"}


@_require_onnx_pkg
def test_layer4_worker_threads_propagation_and_env_restore(tmp_path: Path, monkeypatch):
    """worker.run(threads=N) propagates N via OMP_NUM_THREADS to OnnxSelectorModel.intra_op_num_threads."""
    good_path, good_sha = _make_synthetic_valid_onnx(tmp_path / "good.onnx")
    bundle = build_bundle(good_path, tmp_path / "b_thr", expected_sha256=good_sha, model_id="danks-v3-thr-onnx")
    monkeypatch.delenv(THREADS_ENV, raising=False)

    from guance.infrastructure.model.danks_v3 import onnx_runtime as ort_mod

    observed_threads: list[int] = []
    real_load = ort_mod.load_onnx_model

    def spy_load(*args, **kwargs):
        model, sha, meta = real_load(*args, **kwargs)
        observed_threads.append(model.intra_op_num_threads)
        return model, sha, meta

    monkeypatch.setattr(ort_mod, "load_onnx_model", spy_load)
    before_env = {k: os.environ.get(k) for k in _THREAD_ENV_KEYS}

    for thr in (1, 2):
        replies = _worker_roundtrip(
            [
                codec.envelope("load", {"request_id": f"load-{thr}"}, source=str(bundle.root)),
                codec.envelope("close", {"request_id": f"close-{thr}"}),
            ],
            threads=thr,
        )
        assert any(m["type"] == "loaded" for m in replies), replies

    assert observed_threads == [1, 2]
    assert {k: os.environ.get(k) for k in _THREAD_ENV_KEYS} == before_env


def test_layer4_export_script_refuses_data_models_catalog(tmp_path: Path):
    """export_danks_onnx.py must refuse writing into data/models/catalog/ by default."""
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import export_danks_onnx as exporter

    forbidden_dir = ROOT / "data" / "models" / "catalog" / "should-never-be-created-onnx"
    with pytest.raises(ValueError, match="Refusing to write"):
        exporter.export_danks_onnx_bundle(
            pt_path=tmp_path / "unused.pt",
            expected_sha256="0" * 64,
            model_id="danks-v3-forbidden-onnx",
            output_dir=forbidden_dir,
            artifact_name="forbidden.onnx",
        )
    assert not forbidden_dir.exists()


def test_layer4_presenters_localize_model_unavailable_format_neutral_chinese():
    raw = MODEL_MESSAGES["MODEL_UNAVAILABLE"]
    assert raw.isascii()  # pure English so presenters.localize_error never bypasses localization
    localized = localize_error(raw, "MODEL_UNAVAILABLE")
    assert "The required model runtime" not in localized
    assert "严禁静默回退" in localized
    assert "[ONNX]" in localized and "[PT]" in localized


# ---------------------------------------------------------------------------
# Mixed Catalog Presentation & End-to-End Bootstrap Runtime Probing
# ---------------------------------------------------------------------------


@_require_onnx_pkg
def test_mixed_catalog_presentation_and_bootstrap_end_to_end_no_torch(tmp_path: Path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from guance import bootstrap
    from guance.presentation.viewmodel import GuanceViewModel
    from tests.integration.test_acceptance_runtime import controller_paths

    paths = controller_paths(tmp_path)
    catalog_root = paths["models_dir"] / "catalog"
    onnx_src, onnx_sha = _make_synthetic_valid_onnx(tmp_path / "a.onnx")
    onnx_bundle = build_bundle(
        onnx_src,
        catalog_root / "model-a-onnx",
        expected_sha256=onnx_sha,
        model_id="danks-v3-model-a-onnx",
    )
    pt_dir = catalog_root / "model-b-pt"
    (pt_dir / "weights").mkdir(parents=True)
    pt_bytes = b"synthetic-pt-placeholder"
    pt_sha = hashlib.sha256(pt_bytes).hexdigest()
    (pt_dir / "weights" / "b.pt").write_bytes(pt_bytes)
    pt_manifest = _onnx_manifest(
        model_id="danks-v3-model-b-pt",
        backend="torch",
        runtime="torch",
        artifact="weights/b.pt",
        artifact_format="pt",
        artifact_sha256=pt_sha,
        artifact_bytes=len(pt_bytes),
    )
    (pt_dir / "manifest.json").write_text(json.dumps(pt_manifest.to_dict()), encoding="utf-8")
    (pt_dir / "SHA256SUMS").write_text(f"{pt_sha} *weights/b.pt\n", encoding="utf-8")

    # Make PT strictly NEWER than ONNX
    for p in onnx_bundle.root.rglob("*"):
        os.utime(p, (1_700_000_000, 1_700_000_000))
    os.utime(onnx_bundle.root, (1_700_000_000, 1_700_000_000))
    for p in pt_dir.rglob("*"):
        os.utime(p, (1_760_000_000, 1_760_000_000))
    os.utime(pt_dir, (1_760_000_000, 1_760_000_000))

    # Also test corrupt/missing-backend manifest guard in bootstrap
    corrupt_dir = tmp_path / "corrupt_bundle"
    corrupt_dir.mkdir()
    (corrupt_dir / "manifest.json").write_text(json.dumps({"schema_version": 2}), encoding="utf-8")
    assert bootstrap._bundle_backend_runnable(corrupt_dir) is False
    bad_json_dir = tmp_path / "bad_json_bundle"
    bad_json_dir.mkdir()
    (bad_json_dir / "manifest.json").write_text("{not-json", encoding="utf-8")
    assert bootstrap._bundle_backend_runnable(bad_json_dir) is False

    catalog = ModelCatalog(catalog_root, paths["models_dir"] / "active_model.json", root=paths["models_dir"])
    assert catalog.scan().problems == ()

    real_find_spec = importlib.util.find_spec

    class _DummyClient:
        def __init__(self, source, *, on_status, on_result, **kw):
            self.source = Path(source)
        def start(self): pass
        def submit(self, *a, **kw): return None
        def invalidate(self): pass
        def close(self): pass

    global _QAPP_KEEPALIVE
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qapp = QApplication.instance()
    if qapp is None:
        qapp = QApplication([])
        _QAPP_KEEPALIVE = qapp
    monkeypatch.setenv("GUANCE_TRAINING_DATA", "0")
    monkeypatch.delenv("GUANCE_MODEL_PATH", raising=False)
    monkeypatch.delenv("GUANCE_MODEL_BUNDLE", raising=False)

    # Test BOTH find_spec("torch") returning None AND raising ModuleNotFoundError / ValueError
    for torch_behavior in ("none", "mod_not_found", "value_error"):
        def fake_find_spec(name: str, *a, _mode=torch_behavior, **kw):
            assert "." not in name, f"find_spec must only probe top-level names, got {name!r}"
            if name == "torch":
                if _mode == "none":
                    return None
                if _mode == "mod_not_found":
                    raise ModuleNotFoundError("torch blocked", name="torch")
                raise ValueError("torch.__spec__ is None")
            if name == "onnxruntime":
                return object()
            return real_find_spec(name, *a, **kw)

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

        pres = build_catalog_presentation(
            catalog,
            catalog_directory=catalog_root,
            active_catalog_id="",
            persisted_source=None,
            requested_source=onnx_bundle.root,
        )
        assert pres.latest_model_id == "danks-v3-model-a-onnx"
        by_id = {opt["model_id"]: opt for opt in pres.options}
        assert "[ONNX]" in by_id["danks-v3-model-a-onnx"]["label"]
        assert "最新" in by_id["danks-v3-model-a-onnx"]["label"]
        assert by_id["danks-v3-model-a-onnx"]["runtime_available"] is True
        assert "[PT]" in by_id["danks-v3-model-b-pt"]["label"]
        assert "最新" not in by_id["danks-v3-model-b-pt"]["label"]
        assert by_id["danks-v3-model-b-pt"]["runtime_available"] is False

        # End-to-end bootstrap.create_live_controller() selects runnable ONNX over newer PT
        vm = GuanceViewModel()
        controller = bootstrap.create_live_controller(vm, paths, model_client_factory=_DummyClient)
        try:
            assert controller.requested_source.resolve() == onnx_bundle.root.resolve()
        finally:
            controller.close()
            qapp.processEvents()

    # Clean subprocess proof: probing via bootstrap & coordinator NEVER imports torch or onnxruntime
    probe = (
        f"import sys; sys.path.insert(0, r'{ROOT / 'src'}'); "
        "from guance.bootstrap import _is_backend_available; "
        "from guance.application.model_catalog_coordinator import _is_backend_available as c_avail; "
        "_is_backend_available('torch'); _is_backend_available('onnx'); "
        "c_avail('torch'); c_avail('onnx'); "
        "assert 'torch' not in sys.modules, 'torch imported!'; "
        "assert 'onnxruntime' not in sys.modules, 'onnxruntime imported!'; "
        "print('METADATA_PROBE_CLEAN')"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "METADATA_PROBE_CLEAN" in proc.stdout
