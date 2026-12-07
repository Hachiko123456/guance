"""Offline dev-only exporter: DanKS V3 PyTorch (.pt) -> self-contained ONNX (.onnx) catalog bundle.

This script runs ONLY on a developer machine with PyTorch + onnx + onnxscript + onnxruntime
installed.  It is never imported by the frozen Guance runtime.

Key safety guarantees:
1. Loads the source .pt checkpoint through ``load_selector()`` so SHA-256, all 185 tensors
   (including Critic), ``isfinite``, and all 11 schema contract checks run before export.
2. Clones the loaded model and sets ``actor_phase_encoder.card_encoder.static_batch = True``
   without modifying any file under ``vendor/``.
3. Exports Actor-only ``policy_forward(state, candidates, mask, history) -> logits`` as a
   single-file static ONNX graph (opset 18, ``dynamo=True``, ``external_data=False``) and
   asserts zero ``NonZero`` nodes, zero ``TensorProto.EXTERNAL`` tensors, and exact 4-in / 1-out
   ``FLOAT`` tensor shapes.
4. Embeds all 11 semantic contract fields + 3 provenance fields into ``onnx_model.metadata_props``
   BEFORE running the parity gate and BEFORE computing ``artifact_sha256`` / ``artifact_bytes``.
5. Enforces strict PyTorch (unmodified ``static_batch=False``) vs ONNX Runtime parity across
   synthetic legal/edge cases, forced all-PASS, single-card ``w_sum=0.5``, all 4 tactical
   branches, and real repository fixtures (``atol=1e-5, rtol=1e-6`` on valid slots, exact
   ``np.finfo(np.float32).min`` on invalid slots, ``0 NaN / 0 Inf``, ``100%`` Top-1 argmax).
6. Defaults output strictly to ``local_data/models/catalog/`` (refusing ``data/models/catalog/``
   by default) and finalizes the Schema v2 bundle atomically only after every check passes.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from guance.contracts import (
    ADVICE_CONTRACT,
    CanonicalPublicGameView,
    CurrentWinningDeclarationFact,
    DeclaredFacts,
)
from guance.infrastructure.model.danks_v3.adapter import (
    declaration_interpretations,
    legal_follow_candidates,
    legal_lead_candidates,
    observation_context,
    wire_cards_to_labels,
)
from guance.infrastructure.model.danks_v3.core import normalize_engine_rows
from guance.infrastructure.model.danks_v3.loader import load_selector
from guance.infrastructure.model.danks_v3.provider import (
    DANKS_V3_ACTION_VERSION,
    DANKS_V3_ALGORITHM,
    DANKS_V3_ARCHITECTURE,
    DANKS_V3_ENVIRONMENT_VERSION,
    DANKS_V3_FACTS_CONTRACT,
    DANKS_V3_INPUT_CONTRACT,
    DANKS_V3_PROVIDER,
    DANKS_V3_RULES_VERSION,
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
from guance.infrastructure.model.manifest import ModelBundle, ModelManifest
from guance.public_state_contract import PublicDeclaration

EXPORT_OPSET = 18
EXPORTER_VERSION = "danks_onnx_exporter.v1"
PARITY_ATOL = 1e-5
PARITY_RTOL = 1e-6
FLOAT32_MIN = float(np.finfo(np.float32).min)
DEFAULT_CATALOG_ROOT = ROOT / "local_data" / "models" / "catalog"
FORBIDDEN_DEFAULT_CATALOG_ROOT = (ROOT / "data" / "models" / "catalog").resolve()
DEFAULT_FIXTURES_DIR = ROOT / "tests" / "fixtures" / "danks_v3"

EXPECTED_INPUT_SPECS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("state", (1, schema.STATE_DIM)),
    ("candidates", (1, schema.TOPK, schema.CANDIDATE_DIM)),
    ("mask", (1, schema.TOPK)),
    ("history", (1, schema.HISTORY_LENGTH, schema.HISTORY_EVENT_DIM)),
)
EXPECTED_OUTPUT_SPECS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("logits", (1, schema.TOPK)),
)

DEFAULT_CAPABILITIES: dict[str, bool] = {
    "beam_search": False,
    "belief": False,
    "complete_action": False,
    "confirmed_decision": False,
    "next_token_policy": False,
    "public_plus_self": True,
    "recommend": True,
    "search": False,
    "top_n": True,
}
DEFAULT_READINESS: dict[str, bool] = {
    "experimental": True,
    "production_ready": False,
    "strength_claim": False,
}


@dataclass(frozen=True)
class ParityCase:
    name: str
    state: np.ndarray
    candidates: np.ndarray
    mask: np.ndarray
    history: np.ndarray


@dataclass(frozen=True)
class ExportReport:
    bundle_dir: str
    model_id: str
    artifact_rel: str
    artifact_bytes: int
    artifact_mb: float
    artifact_sha256: str
    source_pt_sha256: str
    opset: int
    node_count: int
    nonzero_nodes: int
    external_tensors: int
    metadata_props_count: int
    parity_cases: int
    parity_valid_slots: int
    parity_invalid_slots: int
    invalid_slot_exact_matches: int
    top1_matches: int
    top1_total: int
    abs_diff_p50: float
    abs_diff_p99: float
    abs_diff_max: float
    rel_diff_p50: float
    rel_diff_p99: float
    rel_diff_max: float
    baseline_top1_matches_fixture: bool | None


def semantic_contract_metadata() -> dict[str, str]:
    """Return the exact 11 semantic contract key/value pairs aligned with loader.py."""
    return {
        "state_dim": str(schema.STATE_DIM),
        "candidate_dim": str(schema.CANDIDATE_DIM),
        "history_length": str(schema.HISTORY_LENGTH),
        "history_event_dim": str(schema.HISTORY_EVENT_DIM),
        "candidate_capacity": str(schema.TOPK),
        "feature_version": str(schema.FEATURE_VERSION),
        "model_type": str(schema.FEATURE_VERSION),
        "history_protocol": str(schema.HISTORY_PROTOCOL),
        "history_event_semantics": str(schema.HISTORY_EVENT_SEMANTICS),
        "action_support": str(schema.STRUCTURED_TOPK),
        "team_belief_protocol": str(schema.TEAM_BELIEF_PROTOCOL),
    }


def _provenance_metadata(source_pt_sha256: str) -> dict[str, str]:
    return {
        "source_pt_sha256": str(source_pt_sha256),
        "export_opset": str(EXPORT_OPSET),
        "exporter_version": EXPORTER_VERSION,
    }


def _build_actor_wrapper(selector: Any) -> Any:
    import torch
    from torch import nn

    class ActorExportWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self,
            state: torch.Tensor,
            candidates: torch.Tensor,
            mask: torch.Tensor,
            history: torch.Tensor,
        ) -> torch.Tensor:
            return self.inner.policy_forward(state, candidates, mask, history)

    return ActorExportWrapper(selector).eval()


def _walk_graph_nodes_and_tensors(graph: Any) -> tuple[int, int, int]:
    """Return (total_nodes, nonzero_nodes, external_tensors) recursively over graph & subgraphs."""
    import onnx

    total_nodes = 0
    nonzero_nodes = 0
    external_tensors = 0

    for init in graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            external_tensors += 1
    for sparse in graph.sparse_initializer:
        if sparse.values.data_location == onnx.TensorProto.EXTERNAL:
            external_tensors += 1
        if sparse.indices.data_location == onnx.TensorProto.EXTERNAL:
            external_tensors += 1

    for node in graph.node:
        total_nodes += 1
        if node.op_type == "NonZero":
            nonzero_nodes += 1
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.TENSOR:
                if attr.t.data_location == onnx.TensorProto.EXTERNAL:
                    external_tensors += 1
            elif attr.type == onnx.AttributeProto.TENSORS:
                for tensor in attr.tensors:
                    if tensor.data_location == onnx.TensorProto.EXTERNAL:
                        external_tensors += 1
            elif attr.type == onnx.AttributeProto.GRAPH:
                sub_nodes, sub_nz, sub_ext = _walk_graph_nodes_and_tensors(attr.g)
                total_nodes += sub_nodes
                nonzero_nodes += sub_nz
                external_tensors += sub_ext
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sub in attr.graphs:
                    sub_nodes, sub_nz, sub_ext = _walk_graph_nodes_and_tensors(sub)
                    total_nodes += sub_nodes
                    nonzero_nodes += sub_nz
                    external_tensors += sub_ext
    return total_nodes, nonzero_nodes, external_tensors


def _extract_tensor_io(value_info: Any) -> tuple[str, int, tuple[int | None, ...]]:
    tensor_type = value_info.type.tensor_type
    dims: list[int | None] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        else:
            dims.append(None)
    return value_info.name, int(tensor_type.elem_type), tuple(dims)


def _validate_onnx_graph(onnx_model: Any) -> tuple[int, int, int]:
    """Validate static single-file ONNX structure and return (nodes, nonzero, external)."""
    import onnx

    onnx.checker.check_model(onnx_model)
    total_nodes, nonzero_nodes, external_tensors = _walk_graph_nodes_and_tensors(onnx_model.graph)
    if nonzero_nodes != 0:
        raise RuntimeError(f"exported ONNX graph contains {nonzero_nodes} NonZero node(s)")
    if external_tensors != 0:
        raise RuntimeError(f"exported ONNX graph references {external_tensors} EXTERNAL tensor(s)")

    initializer_names = {init.name for init in onnx_model.graph.initializer}
    actual_inputs = [
        _extract_tensor_io(inp)
        for inp in onnx_model.graph.input
        if inp.name not in initializer_names
    ]
    actual_outputs = [_extract_tensor_io(out) for out in onnx_model.graph.output]

    expected_inputs = [
        (name, int(onnx.TensorProto.FLOAT), shape) for name, shape in EXPECTED_INPUT_SPECS
    ]
    expected_outputs = [
        (name, int(onnx.TensorProto.FLOAT), shape) for name, shape in EXPECTED_OUTPUT_SPECS
    ]
    if actual_inputs != expected_inputs:
        raise RuntimeError(
            f"ONNX input contract mismatch: actual={actual_inputs} expected={expected_inputs}"
        )
    if actual_outputs != expected_outputs:
        raise RuntimeError(
            f"ONNX output contract mismatch: actual={actual_outputs} expected={expected_outputs}"
        )
    return total_nodes, nonzero_nodes, external_tensors


def _embed_metadata_props(onnx_model: Any, props: dict[str, str]) -> None:
    existing = {entry.key: entry.value for entry in onnx_model.metadata_props}
    existing.update(props)
    del onnx_model.metadata_props[:]
    for key in sorted(existing):
        item = onnx_model.metadata_props.add()
        item.key = str(key)
        item.value = str(existing[key])


def _make_batch_case(
    name: str,
    state_1d: np.ndarray,
    candidates_2d: np.ndarray,
    mask_1d: np.ndarray,
    history_2d: np.ndarray,
) -> ParityCase:
    return ParityCase(
        name=name,
        state=np.ascontiguousarray(state_1d[None, :], dtype=np.float32),
        candidates=np.ascontiguousarray(candidates_2d[None, :, :], dtype=np.float32),
        mask=np.ascontiguousarray(mask_1d[None, :], dtype=np.float32),
        history=np.ascontiguousarray(history_2d[None, :, :], dtype=np.float32),
    )


def _build_synthetic_parity_cases() -> list[ParityCase]:
    """Construct 24 deterministic legally-featurized synthetic & edge cases.

    All cases pass through the production ``build_context`` -> ``StructuralCandidateRanker`` ->
    ``featurize_topk`` + ``history_features`` pipeline so feature distributions and invariants
    match real gameplay while systematically covering:
    - valid slot counts 1..10 and history lengths 0..15;
    - PASS placed in first, middle, and last valid slots;
    - forced all-PASS (only slot 0 valid, all-zero action card counts);
    - empty hand + PASS (CardTokenEncoder all_empty branch on both hand & candidate);
    - single-card ``w_sum=0.5`` (CardTokenEncoder ``clamp_min(1.0)`` branch);
    - all 4 ``_team_tactical_interactions`` branches (teammate Straight/StraightPair/
      StraightTriple ``special_yield``, opponent ``bomb_interrupt`` with ``only_bomb_response``).
    """
    try:
        from guance.infrastructure.model.danks_v3.native_loader import ensure_native_ready

        ensure_native_ready()
    except Exception:
        pass

    deck = [
        f"{suit}{rank}"
        for _ in range(2)
        for suit in ("S", "H", "C", "D")
        for rank in ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
    ] + ["BJ", "BJ", "RJ", "RJ"]
    level_label = {2: "2", 5: "5", 9: "9", 13: "K", 14: "A"}

    ranker = StructuralCandidateRanker()
    rng = random.Random(20261206)
    cases: list[ParityCase] = []

    # (b1) Forced all-PASS: teammate holds Straight, only PASS is legal.
    hand_pass = ["S3", "H4", "C6", "D8", "ST"]
    ctx_pass_d = {
        "my_seat": 0,
        "curRank": "2",
        "current_kind": "Straight",
        "current_rank": "A",
        "last_player": 2,
        "known_hand_cards": {"0": hand_pass},
        "public_counts": [5, 10, 8, 12],
        "history": [
            {"player": 2, "kind": "Straight", "cards": ["HT", "HJ", "CQ", "DK", "SA"], "remaining": 8}
        ],
        "played_cards": ["HT", "HJ", "CQ", "DK", "SA"],
    }
    ctx_pass = build_context(dict(ctx_pass_d))
    r_pass = ranker.rank(
        hand_pass,
        [ActionCandidate(index=0, kind="PASS", cards=(), rank="PASS")],
        ctx_pass,
        top_k=schema.TOPK,
    )
    st, cd, mk = featurize_topk(hand_pass, ctx_pass, r_pass, top_k=schema.TOPK)
    hi = history_features(ctx_pass_d["history"], my_seat=0)
    cases.append(_make_batch_case("edge_forced_all_pass", st, cd, mk, hi))

    # (b2) Empty hand tokens + PASS candidate (exercises CardTokenEncoder all_empty on BOTH paths)
    st_empty_hand = st.copy()
    st_empty_hand[:schema.CARD_DIM] = 0.0
    cases.append(_make_batch_case("edge_empty_hand_and_pass", st_empty_hand, cd, mk, hi))

    # (c) Single-card w_sum=0.5 (exercises CardTokenEncoder denom = weights.sum().clamp_min(1.0))
    hand_one = ["S3"]
    ctx_one_d = {
        "my_seat": 0,
        "curRank": "2",
        "current_kind": "Lead",
        "known_hand_cards": {"0": hand_one},
        "public_counts": [1, 4, 3, 5],
        "history": [],
        "played_cards": [],
    }
    ctx_one = build_context(dict(ctx_one_d))
    r_one = ranker.rank(
        hand_one,
        [ActionCandidate(index=0, kind="Single", cards=("S3",), rank="3")],
        ctx_one,
        top_k=schema.TOPK,
    )
    st1, cd1, mk1 = featurize_topk(hand_one, ctx_one, r_one, top_k=schema.TOPK)
    hi1 = history_features((), my_seat=0)
    cases.append(_make_batch_case("edge_single_card_wsum_0p5", st1, cd1, mk1, hi1))

    # (d) Bomb interrupt tactical branch: opponent holds high StraightPair, only Bomb/PASS legal.
    hand_bomb = ["S9", "H9", "C9", "D9", "S3", "C5"]
    ctx_bomb_d = {
        "my_seat": 0,
        "curRank": "2",
        "current_kind": "StraightPair",
        "current_rank": "Q",
        "last_player": 1,
        "known_hand_cards": {"0": hand_bomb},
        "public_counts": [6, 3, 9, 8],
        "history": [
            {
                "player": 1,
                "kind": "StraightPair",
                "cards": ["SQ", "HQ", "SK", "HK", "SA", "HA"],
                "remaining": 3,
            }
        ],
        "played_cards": ["SQ", "HQ", "SK", "HK", "SA", "HA"],
    }
    ctx_bomb = build_context(dict(ctx_bomb_d))
    r_bomb = ranker.rank(
        hand_bomb,
        [
            ActionCandidate(index=0, kind="PASS", cards=(), rank="PASS"),
            ActionCandidate(index=1, kind="Bomb", cards=("S9", "H9", "C9", "D9"), rank="9"),
        ],
        ctx_bomb,
        top_k=schema.TOPK,
    )
    stb, cdb, mkb = featurize_topk(hand_bomb, ctx_bomb, r_bomb, top_k=schema.TOPK)
    hib = history_features(ctx_bomb_d["history"], my_seat=0)
    cases.append(_make_batch_case("edge_bomb_interrupt_tactical", stb, cdb, mkb, hib))

    # (a) 20 diverse legally-featurized hands spanning slot counts 1..10, history 0..15,
    # PASS in first/middle/last slot, wildcards, and all tactical state combinations.
    history_lengths = [0, 1, 2, 3, 5, 7, 10, 12, 14, 15, 0, 4, 8, 13, 15, 1, 6, 11, 14, 15]
    for idx in range(20):
        deck_copy = list(deck)
        rng.shuffle(deck_copy)
        hand_size = rng.choice([2, 3, 4, 5, 6, 8, 10, 12, 14])
        lvl_int = rng.choice([2, 5, 9, 13, 14])
        lvl_str = level_label[lvl_int]
        hand = deck_copy[:hand_size]
        rem_deck = deck_copy[hand_size:]

        legal_all = legal_lead_candidates(hand, lvl_int)
        k_cap = (idx % schema.TOPK) + 1  # spans 1..10 twice
        chosen_legal = legal_all[: max(1, min(len(legal_all), k_cap))]
        if idx % 3 == 1:
            chosen_legal = [ActionCandidate(index=0, kind="PASS", cards=(), rank="PASS")] + chosen_legal[
                : max(0, k_cap - 1)
            ]
        elif idx % 3 == 2 and len(chosen_legal) >= 2:
            chosen_legal = chosen_legal[: k_cap - 1] + [
                ActionCandidate(index=999, kind="PASS", cards=(), rank="PASS")
            ]

        hist_len = history_lengths[idx]
        hist_events: list[dict[str, Any]] = []
        pos = 0
        for step in range(hist_len):
            seat = (step + 1) % 4
            if step % 3 == 0:
                hist_events.append({"player": seat, "kind": "PASS", "cards": [], "remaining": max(1, 20 - step)})
            else:
                card = rem_deck[pos]
                pos += 1
                hist_events.append({"player": seat, "kind": "Single", "cards": [card], "remaining": max(1, 20 - step)})

        if idx % 4 == 0:
            cur_kind, cur_rank, last_player = "Lead", None, None
        elif idx % 4 == 1:
            cur_kind = ("Straight", "StraightPair", "StraightTriple")[idx % 3]
            cur_rank, last_player = "7", 2  # teammate
        elif idx % 4 == 2:
            cur_kind, cur_rank, last_player = "Single", "K", 1  # left opponent
        else:
            cur_kind, cur_rank, last_player = "Pair", "9", 3  # right opponent

        ctx_dict = {
            "my_seat": 0,
            "curRank": lvl_str,
            "current_kind": cur_kind,
            "current_rank": cur_rank,
            "last_player": last_player,
            "known_hand_cards": {"0": hand},
            "public_counts": [len(hand), rng.randint(1, 27), rng.randint(1, 27), rng.randint(1, 27)],
            "history": hist_events,
            "played_cards": [c for ev in hist_events for c in ev["cards"]],
        }
        ctx = build_context(dict(ctx_dict))
        ranked = ranker.rank(hand, chosen_legal, ctx, top_k=schema.TOPK)
        s_arr, c_arr, m_arr = featurize_topk(hand, ctx, ranked, top_k=schema.TOPK)
        h_arr = history_features(hist_events, my_seat=0)
        cases.append(
            _make_batch_case(
                f"synth_{idx:02d}_k{int(m_arr.sum())}_h{hist_len}",
                s_arr,
                c_arr,
                m_arr,
                h_arr,
            )
        )

    return cases


def _build_fixture_parity_cases(fixtures_dir: Path | None) -> tuple[list[ParityCase], dict[str, Any] | None]:
    """Load real fixture inputs from baseline_opening_seed_20261120.json and samples_32.json."""
    if fixtures_dir is None or not fixtures_dir.is_dir():
        return [], None

    # Best-effort B1 native init so ranking 38 samples completes in <1s when staged.
    try:
        from guance.infrastructure.model.danks_v3.native_loader import ensure_native_ready

        ensure_native_ready()
    except Exception:
        pass

    ranker = StructuralCandidateRanker()
    cases: list[ParityCase] = []
    baseline_ref: dict[str, Any] | None = None

    baseline_seed_path = fixtures_dir / "baseline_opening_seed_20261120.json"
    baseline_v3_path = fixtures_dir / "baseline_opening_newret_v3.json"
    if baseline_seed_path.is_file():
        seed_data = json.loads(baseline_seed_path.read_text(encoding="utf-8"))
        hand = list(seed_data["hand_danks_labels"])
        ctx_state = {
            "my_seat": 0,
            "curRank": str(seed_data.get("level", "2")),
            "current_kind": "Lead",
            "known_hand_cards": {"0": hand},
            "public_counts": [27, 27, 27, 27],
            "history": [],
            "played_cards": [],
        }
        legal = normalize_engine_rows(seed_data["engine_raw_action_rows"])
        ctx = build_context(dict(ctx_state))
        ranked = ranker.rank(hand, legal, ctx, top_k=schema.TOPK)
        state, candidates, mask = featurize_topk(hand, ctx, ranked, top_k=schema.TOPK)
        history = history_features((), my_seat=0)
        cases.append(_make_batch_case("fixture_baseline_opening_newret_v3", state, candidates, mask, history))
        if baseline_v3_path.is_file():
            baseline_ref = {
                "data": json.loads(baseline_v3_path.read_text(encoding="utf-8")),
                "ranked": ranked,
            }

    samples_path = fixtures_dir / "samples_32.json"
    if samples_path.is_file():
        samples_doc = json.loads(samples_path.read_text(encoding="utf-8"))
        for row in samples_doc.get("samples", []):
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
            if view.free_lead:
                target_decl = None
            elif decl_fact.status == "known":
                target_decl = decl_fact.declaration
            else:
                interps = declaration_interpretations(tuple(view.lead_action.cards), view.level)
                if len(interps) != 1:
                    continue
                target_decl = interps[0]
            hand_labels = wire_cards_to_labels(view.hand)
            ctx_dict = observation_context(view, target_decl, facts)
            if target_decl is None:
                legal = legal_lead_candidates(hand_labels, view.level)
            else:
                legal = legal_follow_candidates(hand_labels, view.level, target_decl)
            ctx = build_context(dict(ctx_dict))
            ranked = ranker.rank(hand_labels, legal, ctx, top_k=schema.TOPK)
            state, candidates, mask = featurize_topk(hand_labels, ctx, ranked, top_k=schema.TOPK)
            history = history_features(
                ctx_dict.get("history") or (),
                my_seat=int(ctx_dict.get("my_seat", 0)),
            )
            cases.append(
                _make_batch_case(
                    f"fixture_sample_{row['sample_id']}",
                    state,
                    candidates,
                    mask,
                    history,
                )
            )
    return cases, baseline_ref


def _run_parity_gate(
    *,
    raw_onnx: bytes,
    torch_model: Any,
    expected_metadata: dict[str, str],
    cases: list[ParityCase],
    baseline_ref: dict[str, Any] | None,
    source_pt_sha256: str,
) -> dict[str, Any]:
    import onnxruntime as ort
    import torch

    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3

    session = ort.InferenceSession(
        raw_onnx,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"unexpected ORT providers: {session.get_providers()}")

    actual_meta = dict(session.get_modelmeta().custom_metadata_map)
    for key, expected_val in expected_metadata.items():
        if actual_meta.get(key) != expected_val:
            raise RuntimeError(
                f"ORT metadata_props mismatch for {key!r}: "
                f"actual={actual_meta.get(key)!r} expected={expected_val!r}"
            )

    ort_inputs = [(item.name, item.type, tuple(item.shape)) for item in session.get_inputs()]
    expected_ort_inputs = [(name, "tensor(float)", shape) for name, shape in EXPECTED_INPUT_SPECS]
    if ort_inputs != expected_ort_inputs:
        raise RuntimeError(f"ORT inputs mismatch: actual={ort_inputs} expected={expected_ort_inputs}")

    ort_outputs = [(item.name, item.type, tuple(item.shape)) for item in session.get_outputs()]
    expected_ort_outputs = [(name, "tensor(float)", shape) for name, shape in EXPECTED_OUTPUT_SPECS]
    if ort_outputs != expected_ort_outputs:
        raise RuntimeError(f"ORT outputs mismatch: actual={ort_outputs} expected={expected_ort_outputs}")

    abs_diffs: list[np.ndarray] = []
    rel_diffs: list[np.ndarray] = []
    valid_total = 0
    invalid_total = 0
    invalid_exact = 0
    top1_matches = 0
    baseline_top1_ok: bool | None = None

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for case in cases:
            with torch.inference_mode():
                torch_out = torch_model.policy_forward(
                    torch.from_numpy(case.state),
                    torch.from_numpy(case.candidates),
                    torch.from_numpy(case.mask),
                    torch.from_numpy(case.history),
                ).detach().cpu().numpy()

            ort_out = session.run(
                ["logits"],
                {
                    "state": case.state,
                    "candidates": case.candidates,
                    "mask": case.mask,
                    "history": case.history,
                },
            )[0]

            if ort_out.shape != (1, schema.TOPK) or ort_out.dtype != np.float32:
                raise RuntimeError(
                    f"case {case.name}: unexpected ORT output shape/dtype {ort_out.shape}/{ort_out.dtype}"
                )
            if not np.isfinite(torch_out).all() or not np.isfinite(ort_out).all():
                raise RuntimeError(f"case {case.name}: non-finite logits detected")

            valid_mask = case.mask > 0
            if not valid_mask.any():
                raise RuntimeError(f"case {case.name}: test case has zero valid slots")

            t_valid = torch_out[valid_mask]
            o_valid = ort_out[valid_mask]
            diff = np.abs(o_valid - t_valid)
            rel = diff / np.maximum(np.abs(t_valid), 1e-12)
            abs_diffs.append(diff)
            rel_diffs.append(rel)
            valid_total += int(valid_mask.sum())

            if not np.allclose(o_valid, t_valid, atol=PARITY_ATOL, rtol=PARITY_RTOL):
                max_abs = float(diff.max())
                max_rel = float(rel.max())
                raise RuntimeError(
                    f"PARITY GATE FAILED on case {case.name}: "
                    f"max_abs={max_abs:.3e}, max_rel={max_rel:.3e} "
                    f"(gate atol={PARITY_ATOL}, rtol={PARITY_RTOL}); "
                    f"torch={t_valid.tolist()}, onnx={o_valid.tolist()}"
                )

            invalid_mask = ~valid_mask
            if invalid_mask.any():
                inv_count = int(invalid_mask.sum())
                invalid_total += inv_count
                o_inv = ort_out[invalid_mask]
                t_inv = torch_out[invalid_mask]
                expected_fill = np.full(inv_count, np.finfo(np.float32).min, dtype=np.float32)
                if not np.array_equal(o_inv, expected_fill) or not np.array_equal(t_inv, expected_fill):
                    raise RuntimeError(
                        f"INVALID SLOT FILL FAILED on case {case.name}: "
                        f"onnx={o_inv.tolist()} torch={t_inv.tolist()} expected={FLOAT32_MIN}"
                    )
                invalid_exact += inv_count

            t_masked = np.where(valid_mask[0], torch_out[0], -np.inf)
            o_masked = np.where(valid_mask[0], ort_out[0], -np.inf)
            t_top1 = int(np.argmax(t_masked))
            o_top1 = int(np.argmax(o_masked))
            if t_top1 != o_top1:
                raise RuntimeError(
                    f"TOP-1 ARGMAX MISMATCH on case {case.name}: "
                    f"torch_slot={t_top1} ({float(torch_out[0, t_top1]):.6f}) != "
                    f"onnx_slot={o_top1} ({float(ort_out[0, o_top1]):.6f})"
                )
            top1_matches += 1

            if (
                case.name == "fixture_baseline_opening_newret_v3"
                and baseline_ref is not None
                and baseline_ref["data"].get("checkpoint_sha256") == source_pt_sha256
            ):
                ranked = baseline_ref["ranked"]
                selected_row = ranked[o_top1].action
                actual_rec = (selected_row.kind, selected_row.rank, tuple(sorted(selected_row.cards)))
                expected_raw = baseline_ref["data"]["selected_first_recommendation"]
                expected_rec = (expected_raw[0], expected_raw[1], tuple(sorted(expected_raw[2])))
                baseline_top1_ok = actual_rec == expected_rec
                if not baseline_top1_ok:
                    raise RuntimeError(
                        f"BASELINE FIXTURE TOP-1 MISMATCH: actual={actual_rec} expected={expected_rec}"
                    )
    finally:
        torch.set_num_threads(prev_threads)

    all_abs = np.concatenate(abs_diffs)
    all_rel = np.concatenate(rel_diffs)
    return {
        "parity_cases": len(cases),
        "parity_valid_slots": valid_total,
        "parity_invalid_slots": invalid_total,
        "invalid_slot_exact_matches": invalid_exact,
        "top1_matches": top1_matches,
        "top1_total": len(cases),
        "abs_diff_p50": float(np.percentile(all_abs, 50)),
        "abs_diff_p99": float(np.percentile(all_abs, 99)),
        "abs_diff_max": float(all_abs.max()),
        "rel_diff_p50": float(np.percentile(all_rel, 50)),
        "rel_diff_p99": float(np.percentile(all_rel, 99)),
        "rel_diff_max": float(all_rel.max()),
        "baseline_top1_matches_fixture": baseline_top1_ok,
    }


def _atomic_publish_dir(stage_dir: Path, target_dir: Path, *, overwrite: bool) -> None:
    if target_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"output bundle already exists (pass --overwrite to replace): {target_dir}"
            )
        backup_dir = target_dir.parent / f".{target_dir.name}.bak.{os.getpid()}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        target_dir.rename(backup_dir)
        try:
            stage_dir.rename(target_dir)
        except Exception:
            if not target_dir.exists() and backup_dir.exists():
                backup_dir.rename(target_dir)
            raise
        shutil.rmtree(backup_dir, ignore_errors=True)
    else:
        stage_dir.rename(target_dir)


def export_danks_onnx_bundle(
    *,
    pt_path: Path,
    expected_sha256: str,
    model_id: str,
    output_dir: Path,
    artifact_name: str,
    model_version: str = schema.FEATURE_VERSION,
    training_version: str = "unknown",
    classification: str = "experimental",
    readiness: dict[str, bool] | None = None,
    capabilities: dict[str, bool] | None = None,
    fixtures_dir: Path | None = DEFAULT_FIXTURES_DIR,
    precomputed_cases: tuple[list[ParityCase], dict[str, Any] | None] | None = None,
    overwrite: bool = False,
    allow_data_catalog: bool = False,
) -> ExportReport:
    resolved_output = output_dir.resolve()
    if not allow_data_catalog and (
        resolved_output == FORBIDDEN_DEFAULT_CATALOG_ROOT
        or resolved_output.is_relative_to(FORBIDDEN_DEFAULT_CATALOG_ROOT)
    ):
        raise ValueError(
            f"Refusing to write .onnx bundle into {FORBIDDEN_DEFAULT_CATALOG_ROOT}; "
            f"export into {DEFAULT_CATALOG_ROOT} instead."
        )
    if resolved_output.exists() and not overwrite:
        raise FileExistsError(
            f"output bundle already exists (pass --overwrite to replace): {resolved_output}"
        )
    if not artifact_name.endswith(".onnx") or "/" in artifact_name or "\\" in artifact_name:
        raise ValueError(f"artifact_name must be a plain .onnx filename, got {artifact_name!r}")

    import onnx
    import torch

    # Step 1: Strict source .pt verification via existing load_selector()
    loaded = load_selector(pt_path, expected_sha256=expected_sha256)

    # Step 2: Clone and enable static_batch=True ONLY on actor_phase_encoder.card_encoder
    export_model = copy.deepcopy(loaded.model).eval()
    if not (
        hasattr(export_model, "actor_phase_encoder")
        and hasattr(export_model.actor_phase_encoder, "card_encoder")
    ):
        raise RuntimeError("loaded selector lacks actor_phase_encoder.card_encoder")
    export_model.actor_phase_encoder.card_encoder.static_batch = True
    wrapper = _build_actor_wrapper(export_model)

    # Non-trivial dummy inputs exercising both active and empty card rows
    dummy_state = torch.zeros((1, schema.STATE_DIM), dtype=torch.float32)
    dummy_state[0, [0, 3, 10, 25]] = 0.5
    dummy_candidates = torch.zeros((1, schema.TOPK, schema.CANDIDATE_DIM), dtype=torch.float32)
    dummy_candidates[0, 0, [0, 3]] = 0.5
    dummy_candidates[0, 1, [10]] = 0.5
    dummy_mask = torch.zeros((1, schema.TOPK), dtype=torch.float32)
    dummy_mask[0, :3] = 1.0  # slot 2 is valid PASS (all-zero cards)
    dummy_history = torch.zeros(
        (1, schema.HISTORY_LENGTH, schema.HISTORY_EVENT_DIM), dtype=torch.float32
    )

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".{resolved_output.name}.stage.", dir=resolved_output.parent)
    )
    published = False
    try:
        work_dir = Path(tempfile.mkdtemp(prefix="danks_onnx_work_"))
        try:
            tmp_raw_onnx = work_dir / "raw_actor.onnx"
            with torch.inference_mode():
                torch.onnx.export(
                    wrapper,
                    (dummy_state, dummy_candidates, dummy_mask, dummy_history),
                    str(tmp_raw_onnx),
                    input_names=("state", "candidates", "mask", "history"),
                    output_names=("logits",),
                    opset_version=EXPORT_OPSET,
                    dynamo=True,
                    external_data=False,
                    optimize=True,
                    report=False,
                    verify=False,
                )

            extra_sidecars = [
                p for p in work_dir.iterdir() if p.is_file() and p.name != tmp_raw_onnx.name
            ]
            if extra_sidecars:
                raise RuntimeError(
                    f"torch.onnx.export emitted unexpected external sidecar file(s): "
                    f"{[p.name for p in extra_sidecars]}"
                )

            # Step 3: Load & inspect ONNX graph, embed 11 semantic contract + 3 provenance props
            onnx_model = onnx.load(str(tmp_raw_onnx), load_external_data=False)
            node_count, nonzero_nodes, external_tensors = _validate_onnx_graph(onnx_model)

            all_props = {
                **semantic_contract_metadata(),
                **_provenance_metadata(loaded.checkpoint_sha256),
            }
            _embed_metadata_props(onnx_model, all_props)

            weights_dir = stage_dir / "weights"
            weights_dir.mkdir(parents=True, exist_ok=True)
            staged_onnx_path = weights_dir / artifact_name
            onnx.save(onnx_model, str(staged_onnx_path), save_as_external_data=False)

            # Reload final bytes from disk and re-validate graph + external_data absence
            raw_final_onnx = staged_onnx_path.read_bytes()
            reloaded_proto = onnx.load_from_string(raw_final_onnx)
            node_count, nonzero_nodes, external_tensors = _validate_onnx_graph(reloaded_proto)
            embedded_props = {p.key: p.value for p in reloaded_proto.metadata_props}
            for key, val in all_props.items():
                if embedded_props.get(key) != val:
                    raise RuntimeError(
                        f"reloaded metadata_props mismatch for {key!r}: "
                        f"actual={embedded_props.get(key)!r} expected={val!r}"
                    )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

        # Step 4: Mandatory parity gate vs unmodified loaded.model (static_batch=False)
        if precomputed_cases is not None:
            all_cases, baseline_ref = precomputed_cases
        else:
            synthetic_cases = _build_synthetic_parity_cases()
            fixture_cases, baseline_ref = _build_fixture_parity_cases(fixtures_dir)
            all_cases = [*synthetic_cases, *fixture_cases]
        parity = _run_parity_gate(
            raw_onnx=raw_final_onnx,
            torch_model=loaded.model,
            expected_metadata=all_props,
            cases=all_cases,
            baseline_ref=baseline_ref,
            source_pt_sha256=loaded.checkpoint_sha256,
        )

        # Step 5: ONLY AFTER metadata_props embedded AND parity passed, compute final sha256 & bytes
        artifact_sha256 = hashlib.sha256(raw_final_onnx).hexdigest()
        artifact_bytes = len(raw_final_onnx)
        artifact_rel = f"weights/{artifact_name}"

        manifest_dict = {
            "schema_version": 2,
            "protocol_version": 1,
            "model_id": model_id,
            "backend": "onnx",
            "provider": DANKS_V3_PROVIDER,
            "artifact": artifact_rel,
            "artifact_format": "onnx",
            "artifact_sha256": artifact_sha256,
            "artifact_bytes": artifact_bytes,
            "input_contract": DANKS_V3_INPUT_CONTRACT,
            "output_contract": ADVICE_CONTRACT,
            "runtime_contract": DANKS_V3_FACTS_CONTRACT,
            "model_version": model_version,
            "training_version": training_version,
            "rules_version": DANKS_V3_RULES_VERSION,
            "action_version": DANKS_V3_ACTION_VERSION,
            "environment_version": DANKS_V3_ENVIRONMENT_VERSION,
            "encoding_version": schema.FEATURE_VERSION,
            "algorithm": DANKS_V3_ALGORITHM,
            "architecture": DANKS_V3_ARCHITECTURE,
            "runtime": "onnx",
            "classification": classification,
            "readiness": dict(readiness if readiness is not None else DEFAULT_READINESS),
            "capabilities": dict(capabilities if capabilities is not None else DEFAULT_CAPABILITIES),
        }
        manifest = ModelManifest.from_dict(manifest_dict)

        (stage_dir / "SHA256SUMS").write_text(
            f"{artifact_sha256} *{artifact_rel}\n",
            encoding="utf-8",
        )
        (stage_dir / "manifest.json").write_text(
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        ModelBundle(manifest, stage_dir).verify()
        _atomic_publish_dir(stage_dir, resolved_output, overwrite=overwrite)
        published = True
        ModelBundle(manifest, resolved_output).verify()

        return ExportReport(
            bundle_dir=resolved_output.as_posix(),
            model_id=model_id,
            artifact_rel=artifact_rel,
            artifact_bytes=artifact_bytes,
            artifact_mb=round(artifact_bytes / 1048576.0, 2),
            artifact_sha256=artifact_sha256,
            source_pt_sha256=loaded.checkpoint_sha256,
            opset=EXPORT_OPSET,
            node_count=node_count,
            nonzero_nodes=nonzero_nodes,
            external_tensors=external_tensors,
            metadata_props_count=len(all_props),
            parity_cases=parity["parity_cases"],
            parity_valid_slots=parity["parity_valid_slots"],
            parity_invalid_slots=parity["parity_invalid_slots"],
            invalid_slot_exact_matches=parity["invalid_slot_exact_matches"],
            top1_matches=parity["top1_matches"],
            top1_total=parity["top1_total"],
            abs_diff_p50=parity["abs_diff_p50"],
            abs_diff_p99=parity["abs_diff_p99"],
            abs_diff_max=parity["abs_diff_max"],
            rel_diff_p50=parity["rel_diff_p50"],
            rel_diff_p99=parity["rel_diff_p99"],
            rel_diff_max=parity["rel_diff_max"],
            baseline_top1_matches_fixture=parity["baseline_top1_matches_fixture"],
        )
    finally:
        if not published and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def _resolve_source_bundle_args(bundle_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    bundle_dir = Path(bundle_path).resolve()
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"source bundle manifest.json not found: {manifest_path}")
    src_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if src_manifest.get("provider") != DANKS_V3_PROVIDER or src_manifest.get("runtime") != "torch":
        raise ValueError(
            f"source bundle must be danks_v3/torch, got "
            f"{src_manifest.get('provider')}/{src_manifest.get('runtime')}"
        )
    pt_path = (bundle_dir / Path(*Path(src_manifest["artifact"]).parts)).resolve()
    expected_sha256 = args.expected_sha256 or str(src_manifest["artifact_sha256"])
    src_model_id = str(src_manifest["model_id"])
    model_id = args.model_id or (
        src_model_id if src_model_id.endswith("-onnx") else f"{src_model_id}-onnx"
    )
    default_dir_name = (
        bundle_dir.name if bundle_dir.name.endswith("-onnx") else f"{bundle_dir.name}-onnx"
    )
    output_dir = Path(args.output_dir) if args.output_dir else (DEFAULT_CATALOG_ROOT / default_dir_name)
    artifact_name = args.artifact_name or f"{pt_path.stem}.onnx"
    return {
        "pt_path": pt_path,
        "expected_sha256": expected_sha256,
        "model_id": model_id,
        "output_dir": output_dir,
        "artifact_name": artifact_name,
        "model_version": args.model_version or str(src_manifest["model_version"]),
        "training_version": args.training_version or str(src_manifest["training_version"]),
        "classification": args.classification or str(src_manifest.get("classification", "experimental")),
        "readiness": dict(src_manifest.get("readiness") or DEFAULT_READINESS),
        "capabilities": dict(src_manifest.get("capabilities") or DEFAULT_CAPABILITIES),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a verified DanKS V3 .pt checkpoint into a Schema v2 .onnx catalog bundle.",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--source-bundle",
        type=Path,
        action="append",
        help="Path to an existing verified DanKS V3 .pt catalog bundle directory (repeatable).",
    )
    src.add_argument(
        "--pt",
        type=Path,
        help="Standalone path to a DanKS V3 .pt checkpoint file.",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Expected SHA-256 of the source .pt checkpoint (required with --pt).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Target ONNX bundle model_id (required with --pt; defaults to <src_model_id>-onnx).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Output catalog bundle directory (defaults under {DEFAULT_CATALOG_ROOT}).",
    )
    parser.add_argument(
        "--artifact-name",
        type=str,
        default=None,
        help="Target .onnx filename inside weights/ (defaults to <pt_stem>.onnx).",
    )
    parser.add_argument("--model-version", type=str, default=None)
    parser.add_argument("--training-version", type=str, default=None)
    parser.add_argument("--classification", type=str, default=None)
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=DEFAULT_FIXTURES_DIR,
        help="Directory containing baseline_opening_seed_20261120.json and samples_32.json.",
    )
    parser.add_argument(
        "--no-fixtures",
        action="store_true",
        help="Skip repository fixture parity cases (synthetic + edge cases still run).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace an existing output bundle directory.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    fixtures_dir = None if args.no_fixtures else args.fixtures_dir
    if args.source_bundle is not None:
        bundles = list(args.source_bundle)
        if len(bundles) > 1 and any(
            v is not None for v in (args.expected_sha256, args.model_id, args.output_dir, args.artifact_name)
        ):
            raise SystemExit(
                "per-bundle overrides (--expected-sha256/--model-id/--output-dir/--artifact-name) "
                "cannot be combined with multiple --source-bundle arguments"
            )
        precomputed: tuple[list[ParityCase], dict[str, Any] | None] | None = None
        if len(bundles) > 1:
            synthetic_cases = _build_synthetic_parity_cases()
            fixture_cases, baseline_ref = _build_fixture_parity_cases(fixtures_dir)
            precomputed = ([*synthetic_cases, *fixture_cases], baseline_ref)
        reports = []
        for bundle_path in bundles:
            cfg = _resolve_source_bundle_args(bundle_path, args)
            reports.append(
                export_danks_onnx_bundle(
                    **cfg,
                    fixtures_dir=fixtures_dir,
                    precomputed_cases=precomputed,
                    overwrite=bool(args.overwrite),
                )
            )
        payload = asdict(reports[0]) if len(reports) == 1 else [asdict(r) for r in reports]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    if not args.expected_sha256:
        raise SystemExit("--expected-sha256 is required when using --pt")
    if not args.model_id:
        raise SystemExit("--model-id is required when using --pt")
    pt_path = Path(args.pt).resolve()
    cfg = {
        "pt_path": pt_path,
        "expected_sha256": args.expected_sha256,
        "model_id": args.model_id,
        "output_dir": Path(args.output_dir)
        if args.output_dir
        else (DEFAULT_CATALOG_ROOT / args.model_id),
        "artifact_name": args.artifact_name or f"{pt_path.stem}.onnx",
        "model_version": args.model_version or schema.FEATURE_VERSION,
        "training_version": args.training_version or "unknown",
        "classification": args.classification or "experimental",
        "readiness": dict(DEFAULT_READINESS),
        "capabilities": dict(DEFAULT_CAPABILITIES),
    }
    report = export_danks_onnx_bundle(
        **cfg,
        fixtures_dir=fixtures_dir,
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
