"""Offline dev-only exporter: DanKS v4 (v45) deploy .pt -> self-contained ONNX catalog bundle.

This script runs ONLY on a developer machine with PyTorch + onnx + onnxscript + onnxruntime
installed and access to the upstream ``DanKS_v4`` model source (``versions/v4``). It is never
imported by the frozen Guance runtime.

Key safety & parity guarantees:
1. Verifies source .pt SHA-256 (when supplied), loads strictly via ``weights_only=True``,
   checks ``checkpoint_format == "danks_v4_deploy_v1"``, ``deploy_only == True``,
   ``schema_version == "danks_v4_schema_v2"``, zero ``oracle_critic.*`` keys, and all
   tensors finite before instantiating ``DanKSv4Net(config, deploy_only=True)`` with
   ``strict=True``.
2. Wraps the loaded model in a single-step (``B=1``) dynamic-``N`` export wrapper using
   ``ScatterElements(reduction='max')`` for exact ``O(N)`` kind-balanced pooling and a
   NaN-proof turn-0 history transformer mask (zero mutations to upstream DanKS sources).
3. Exports single-file ONNX opset 18 (``dynamo=True``, ``external_data=False``,
   ``optimize=True``) and asserts zero external sidecars, zero ``NonZero`` nodes, zero
   ``TensorProto.EXTERNAL`` tensors, and exact 3-input / 2-output ``FLOAT`` signatures.
4. Embeds all 12 semantic contract metadata fields (including ``schema_sha256``) +
   provenance metadata into ``onnx_model.metadata_props`` BEFORE running the parity gate
   and BEFORE computing ``artifact_sha256`` / ``artifact_bytes``.
5. Enforces strict PyTorch (unmodified ``DanKSv4Net.forward_public``) vs ONNX Runtime
   parity across synthetic/edge cases (``N=1``, turn-0 empty history, full 64-step history,
   all 13 levels, double-wildcard opening lead ``N~2000``), frozen ``canary_9_cases.json``,
   and Guance ``samples_32.json`` (38 turns, also verifying ``validate_advice_for_view``).
6. Defaults output strictly to ``local_data/models/catalog/`` (refusing
   ``data/models/catalog/`` by default) and publishes atomically only after every gate passes.
"""
from __future__ import annotations

import argparse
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
    validate_advice_for_view,
)
from guance.infrastructure.model.danks_v4.adapter import (
    declaration_interpretations,
    prepare_v4_turn,
    validate_danks_history_provenance,
)
from guance.infrastructure.model.danks_v4.onnx_runtime import (
    EXPECTED_SEMANTIC_METADATA,
    load_onnx_v4_model,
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
    DanksV4Advisor,
    DanksV4Provider,
)
from guance.infrastructure.model.danks_v4.vendor import schema
from guance.infrastructure.model.danks_v4.vendor.canonical import deduplicate_legal_actions
from guance.infrastructure.model.danks_v4.vendor.features import (
    encode_actions_vectorized,
    encode_public_state,
)
from guance.infrastructure.model.danks_v3.vendor.guandan.engine.moves import Moves
from guance.infrastructure.model.manifest import ModelBundle, ModelManifest
from guance.infrastructure.model.selection import is_reparse_point
from guance.public_state_contract import PublicDeclaration

EXPORT_OPSET = 18
EXPORTER_VERSION = "danks_v4_onnx_exporter.v1"
PARITY_ATOL = 1e-5
PARITY_RTOL = 1e-5
DEFAULT_CATALOG_ROOT = ROOT / "local_data" / "models" / "catalog"
FORBIDDEN_DEFAULT_CATALOG_ROOT = (ROOT / "data" / "models" / "catalog").resolve()
DEFAULT_FIXTURES_DIR = ROOT / "tests" / "fixtures" / "danks_v3"
DEFAULT_DANKS_V4_ROOT = Path(r"D:\project\DanKS\versions\v4")

DEFAULT_CAPABILITIES: dict[str, bool] = {
    "beam_search": False,
    "belief": True,
    "complete_action": False,
    "confirmed_decision": False,
    "next_token_policy": False,
    "public_plus_self": True,
    "recommend": True,
    "search": False,
    "top_n": True,
}


@dataclass(frozen=True)
class ParityCaseV4:
    name: str
    state_vec: np.ndarray     # [1, 582]
    history_seq: np.ndarray   # [1, 64, 38]
    flat_actions: np.ndarray  # [N, 128]


@dataclass(frozen=True)
class ExportV4Report:
    bundle_dir: str
    model_id: str
    artifact_rel: str
    artifact_bytes: int
    artifact_mb: float
    artifact_sha256: str
    source_pt_sha256: str
    source_pt_bytes: int
    opset: int
    node_count: int
    nonzero_nodes: int
    external_tensors: int
    metadata_props_count: int
    parity_cases: int
    parity_total_actions: int
    top1_matches: int
    top1_total: int
    logits_abs_diff_p50: float
    logits_abs_diff_p99: float
    logits_abs_diff_max: float
    vpub_abs_diff_max: float
    guance_samples_validated: int
    canary_cases_checked: int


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
                sn, sz, se = _walk_graph_nodes_and_tensors(attr.g)
                total_nodes += sn
                nonzero_nodes += sz
                external_tensors += se
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sub in attr.graphs:
                    sn, sz, se = _walk_graph_nodes_and_tensors(sub)
                    total_nodes += sn
                    nonzero_nodes += sz
                    external_tensors += se
    return total_nodes, nonzero_nodes, external_tensors


def _extract_tensor_io(value_info: Any) -> tuple[str, int, tuple[int | str | None, ...]]:
    tensor_type = value_info.type.tensor_type
    dims: list[int | str | None] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param"):
            dims.append(str(dim.dim_param))
        else:
            dims.append(None)
    return value_info.name, int(tensor_type.elem_type), tuple(dims)


def _validate_onnx_graph(onnx_model: Any) -> tuple[int, int, int]:
    """Validate single-file dynamic-N DanKS v4 ONNX graph structure."""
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

    f32 = int(onnx.TensorProto.FLOAT)
    if len(actual_inputs) != 3 or len(actual_outputs) != 2:
        raise RuntimeError(
            f"ONNX I/O count mismatch: inputs={actual_inputs} outputs={actual_outputs}"
        )
    i0, i1, i2 = actual_inputs
    if (
        i0 != ("state_vec", f32, (1, schema.STATE_DIM))
        or i1 != ("history_seq", f32, (1, schema.HISTORY_LEN, schema.HISTORY_DIM))
        or i2[0] != "flat_actions"
        or i2[1] != f32
        or len(i2[2]) != 2
        or not isinstance(i2[2][0], str)
        or i2[2][1] != schema.ACTION_DIM
    ):
        raise RuntimeError(f"ONNX input contract mismatch: actual={actual_inputs}")

    o0, o1 = actual_outputs
    if (
        o0[0] != "logits"
        or o0[1] != f32
        or len(o0[2]) != 1
        or not isinstance(o0[2][0], str)
        or o1 != ("v_pub", f32, (1,))
    ):
        raise RuntimeError(f"ONNX output contract mismatch: actual={actual_outputs}")

    return total_nodes, nonzero_nodes, external_tensors


def _embed_metadata_props(onnx_model: Any, props: dict[str, str]) -> None:
    existing = {entry.key: entry.value for entry in onnx_model.metadata_props}
    existing.update(props)
    del onnx_model.metadata_props[:]
    for key in sorted(existing):
        item = onnx_model.metadata_props.add()
        item.key = str(key)
        item.value = str(existing[key])


def _load_danks_v4_torch_deploy(
    pt_path: Path,
    *,
    expected_sha256: str | None,
    danks_v4_root: Path,
) -> tuple[Any, dict[str, Any], str, int]:
    """Strictly verify and load a DanKS v4 deploy checkpoint via weights_only=True."""
    import torch

    if pt_path.is_symlink() or is_reparse_point(pt_path):
        raise ValueError(f"source .pt must not be a symlink/reparse point: {pt_path}")
    if not pt_path.is_file():
        raise FileNotFoundError(f"source .pt not found: {pt_path}")

    raw_bytes = pt_path.read_bytes()
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    actual_bytes = len(raw_bytes)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"source .pt SHA-256 mismatch: actual={actual_sha256} expected={expected_sha256}"
        )

    payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"deploy checkpoint must be a dict, got {type(payload).__name__}")
    if payload.get("checkpoint_format") != "danks_v4_deploy_v1":
        raise ValueError(f"unexpected checkpoint_format: {payload.get('checkpoint_format')!r}")
    if payload.get("deploy_only") is not True:
        raise ValueError("checkpoint must have deploy_only=True")
    if payload.get("schema_version") != schema.SCHEMA_VERSION:
        raise ValueError(
            f"schema_version mismatch: {payload.get('schema_version')!r} != {schema.SCHEMA_VERSION!r}"
        )

    cfg = payload.get("config")
    if not isinstance(cfg, dict):
        raise ValueError("checkpoint missing config dict")
    for k, expected_v in (
        ("arch_version", "v45"),
        ("state_dim", schema.STATE_DIM),
        ("action_dim", schema.ACTION_DIM),
        ("history_len", schema.HISTORY_LEN),
        ("history_dim", schema.HISTORY_DIM),
        ("use_belief_in_actor", True),
        ("use_card_conv", True),
        ("history_encoder_type", "transformer"),
    ):
        if cfg.get(k) != expected_v:
            raise ValueError(f"unsupported config.{k}={cfg.get(k)!r} (expected {expected_v!r})")

    sd = payload.get("state_dict")
    if not isinstance(sd, dict) or not sd:
        raise ValueError("checkpoint missing state_dict")
    forbidden = [k for k in sd if str(k).startswith("oracle_critic.")]
    if forbidden:
        raise ValueError(f"deploy checkpoint contains forbidden oracle_critic keys: {forbidden[:5]}")
    for k, t in sd.items():
        if not isinstance(t, torch.Tensor) or not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"non-finite or invalid tensor in state_dict: {k!r}")

    v4_root_resolved = danks_v4_root.resolve()
    if not (v4_root_resolved / "DanKS_v4" / "model" / "network.py").is_file():
        raise FileNotFoundError(
            f"DanKS_v4 source tree not found under {v4_root_resolved}; pass --danks-v4-root"
        )
    if str(v4_root_resolved) not in sys.path:
        sys.path.insert(0, str(v4_root_resolved))

    from DanKS_v4.model.network import load_deploy_checkpoint

    model, meta = load_deploy_checkpoint(pt_path, map_location="cpu")
    model.eval()
    return model, meta, actual_sha256, actual_bytes


def _build_export_wrapper(net: Any) -> Any:
    import torch
    from torch import nn
    import torch.nn.functional as F

    class DanKSv4OnnxExportWrapper(nn.Module):
        """Exact B=1 dynamic-N single-step wrapper for DanKSv4Net (zero NonZero, O(N) pooling)."""

        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.net = inner
            self.register_buffer(
                "last_pos_mask",
                (torch.arange(schema.HISTORY_LEN, dtype=torch.long) == (schema.HISTORY_LEN - 1)).unsqueeze(0),
                persistent=False,
            )

        def _encode_history(self, history_seq: torch.Tensor) -> torch.Tensor:
            he = self.net.state_encoder.history_encoder
            valid = history_seq[:, :, schema.HIST_COL_IS_VALID_EVENT] > 0.5  # [1, 64]
            has_any = valid.any(dim=1, keepdim=True)  # [1, 1]
            safe_valid = valid | (self.last_pos_mask & (~has_any))  # [1, 64]
            attn_mask = safe_valid.unsqueeze(1).unsqueeze(2)  # [1, 1, 1, 64] bool

            x = he.in_norm(he.in_proj(history_seq)) + he.pos_emb
            for layer in he.layers:
                x = layer(x, attn_mask)
            x = he.final_norm(x)

            valid_f = valid.to(dtype=x.dtype).unsqueeze(-1)
            valid_cnt = valid_f.sum(dim=1).clamp(min=1.0)
            mean_pool = (x * valid_f).sum(dim=1) / valid_cnt

            neg_one = torch.full_like(he._pos_idx, -1)
            last_idx = torch.where(valid, he._pos_idx, neg_one).amax(dim=1).clamp(min=0)
            last_tok = torch.gather(
                x,
                1,
                last_idx.view(1, 1, 1).expand(1, 1, he.d_model),
            ).squeeze(1)

            pooled = he.readout_norm(he.readout_proj(torch.cat([mean_pool, last_tok], dim=-1)))
            return pooled * has_any.to(dtype=pooled.dtype)

        def _encode_state(self, state_vec: torch.Tensor, history_seq: torch.Tensor) -> torch.Tensor:
            se = self.net.state_encoder
            x = se.state_act(se.state_in_norm(se.state_in(state_vec)))
            for blk in se.state_blocks:
                x = blk(x)
            h_hist = self._encode_history(history_seq)
            h_card = se._encode_card_grid(state_vec)
            fused = se.fuse_act(se.fuse_norm(se.fuse_proj(torch.cat([x, h_card, h_hist], dim=-1))))
            for blk in se.fuse_blocks:
                fused = blk(fused)
            return fused

        def _expand_actions(
            self,
            state_vec: torch.Tensor,
            flat_actions: torch.Tensor,
        ) -> torch.Tensor:
            exp = self.net.action_expander
            my_hand_nat = state_vec[
                :, schema.STATE_OFFSET_MY_HAND_NAT : schema.STATE_OFFSET_MY_HAND_NAT + schema.CARD_DIM
            ]
            unseen_lvl = state_vec[
                :, schema.STATE_OFFSET_UNSEEN_LVL : schema.STATE_OFFSET_UNSEEN_LVL + schema.CARD_DIM
            ]
            lvl_idx = state_vec[
                :, schema.STATE_OFFSET_LEVEL_OH : schema.STATE_OFFSET_LEVEL_OH + schema.NUM_LEVELS
            ].argmax(dim=-1)
            played_nat = flat_actions[
                :, schema.ACTION_OFFSET_PLAYED_NAT : schema.ACTION_OFFSET_PLAYED_NAT + schema.CARD_DIM
            ]

            unseen_rank_raw = torch.cat(
                [unseen_lvl[:, :52].view(1, 4, 13).sum(dim=1) * 2.0, unseen_lvl[:, 52:54] * 2.0],
                dim=-1,
            )
            higher_unseen_by_state = torch.matmul(unseen_rank_raw, exp.upper_tri_15.transpose(0, 1))
            rank_oh_15 = flat_actions[
                :, schema.ACTION_OFFSET_RANK_LVL_OH : schema.ACTION_OFFSET_RANK_LVL_OH + 15
            ]

            after_nat = (my_hand_nat - played_nat).clamp(min=0.0, max=1.0)
            perm_1 = exp.level_perms[lvl_idx[0]]
            played_lvl = played_nat.index_select(1, perm_1)
            after_lvl = after_nat.index_select(1, perm_1)
            higher_unseen_cnt = (higher_unseen_by_state * rank_oh_15).sum(dim=-1, keepdim=True)

            after_52 = after_lvl[:, :52].view(-1, 4, 13)
            played_52 = played_lvl[:, :52].view(-1, 4, 13)
            after_rank_lvl = torch.cat([after_52.sum(dim=1) * 0.25, after_lvl[:, 52:54]], dim=-1)
            played_rank_lvl = torch.cat([played_52.sum(dim=1) * 0.25, played_lvl[:, 52:54]], dim=-1)
            after_suit_cnt = after_52.sum(dim=2) * (2.0 / 13.0)

            higher_unseen_norm = (higher_unseen_cnt / 16.0).clamp(min=0.0, max=2.0)
            is_pass = flat_actions[:, schema.ACTION_COL_IS_PASS : schema.ACTION_COL_IS_PASS + 1]
            is_bomb = flat_actions[
                :, schema.ACTION_COL_IS_BOMB_FAMILY : schema.ACTION_COL_IS_BOMB_FAMILY + 1
            ]
            is_highest_unseen_nonbomb = (
                (1.0 - is_pass)
                * (1.0 - is_bomb)
                * (higher_unseen_cnt < 0.5).to(dtype=flat_actions.dtype)
            )
            return torch.cat(
                [
                    flat_actions,
                    played_lvl,
                    after_nat,
                    after_lvl,
                    after_rank_lvl,
                    played_rank_lvl,
                    after_suit_cnt,
                    higher_unseen_norm,
                    is_highest_unseen_nonbomb,
                ],
                dim=-1,
            )

        def _kind_balanced_pool(
            self,
            u: torch.Tensor,
            kind_oh: torch.Tensor,
            kind_idx: torch.Tensor,
        ) -> torch.Tensor:
            present = kind_oh.sum(dim=0) > 0.5
            present_f = present.to(dtype=u.dtype)
            num_present = present_f.sum().clamp(min=1.0)
            init_val = torch.full(
                (schema.ACTION_KIND_DIM, u.shape[1]),
                float("-inf"),
                dtype=u.dtype,
                device=u.device,
            )
            kind_max = init_val.scatter_reduce(
                0,
                kind_idx.unsqueeze(-1).expand(-1, u.shape[1]),
                u,
                reduce="amax",
                include_self=True,
            )
            kind_max = torch.where(present.unsqueeze(-1), kind_max, torch.zeros_like(kind_max))
            return kind_max.sum(dim=0, keepdim=True) / num_present

        def forward(
            self,
            state_vec: torch.Tensor,
            history_seq: torch.Tensor,
            flat_actions: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            h_s = self._encode_state(state_vec, history_seq)
            b_dist, b_bomb = self.net.belief_head(h_s)
            b_probs = torch.cat(
                [F.softmax(b_dist, dim=1).reshape(1, -1), torch.sigmoid(b_bomb)],
                dim=-1,
            )
            h_s_actor = h_s + self.net.belief_actor_proj(b_probs)

            expanded = self._expand_actions(state_vec, flat_actions)
            kind_oh = flat_actions[
                :, schema.ACTION_OFFSET_KIND_OH : schema.ACTION_OFFSET_KIND_OH + schema.ACTION_KIND_DIM
            ]
            kind_idx = kind_oh.argmax(dim=-1)

            u = self.net.action_encoder(expanded)
            for rnd in self.net.interaction.rounds:
                gamma, beta = rnd.film_fc2(rnd.film_act(rnd.film_fc1(h_s_actor))).chunk(2, dim=-1)
                u = rnd.film_norm(u * (1.0 + gamma) + beta)
                pool_mean = u.mean(dim=0, keepdim=True)
                pool_max = u.amax(dim=0, keepdim=True)
                pool_kind_bal = self._kind_balanced_pool(u, kind_oh, kind_idx)

                ap = rnd.attn_pool
                q = ap.q_proj(h_s_actor).view(1, ap.num_queries, ap.query_dim)
                k, v = ap.kv_proj(u).chunk(2, dim=-1)
                attn_scores = (q * k.unsqueeze(1)).sum(dim=-1) * ap.scale
                attn_weights = torch.softmax(attn_scores, dim=0)
                pooled_w = torch.matmul(attn_weights.transpose(0, 1), v).reshape(
                    1, ap.num_queries * ap.query_dim
                )
                pool_attn = ap.out_proj(pooled_w)

                ctx_in = torch.cat([pool_mean, pool_max, pool_kind_bal, pool_attn, h_s_actor], dim=-1)
                ctx_add, ctx_gate = rnd.ctx_fc2(rnd.ctx_act(rnd.ctx_fc1(rnd.ctx_norm(ctx_in)))).chunk(
                    2, dim=-1
                )
                rel_feat = torch.cat(
                    [u, u - pool_max, u * torch.sigmoid(ctx_gate), ctx_add.expand_as(u)],
                    dim=-1,
                )
                u = u + rnd.rel_norm(rnd.rel_proj(rel_feat))
                u = rnd.post_block(u)

            logits = self.net.policy_head(u)
            v_pub = self.net.v_pub_head(h_s)
            return logits, v_pub

    return DanKSv4OnnxExportWrapper(net).eval()


def _build_synthetic_parity_cases() -> list[ParityCaseV4]:
    """Build deterministic edge & stress parity cases covering N=1..~2000, all 13 levels, history 0..64."""
    cases: list[ParityCaseV4] = []
    rng = random.Random(20261209)
    full_deck_eng = [
        f"{s}{r}" for _ in range(2) for s in ("S", "H", "C", "D") for r in schema.NATURAL_RANKS
    ] + ["SB", "SB", "HR", "HR"]

    # 1. Forced singleton PASS (N=1) with empty turn-0 history
    hand_pass = ["S3", "H4", "C6", "D8", "ST"]
    played_rel = np.zeros((4, schema.CARD_DIM), dtype=np.float32)
    for card in ("HT", "HJ", "CQ", "DK", "SA"):
        played_rel[2, schema.CARD_TO_IDX[card]] += 1.0
    sv, hm = encode_public_state(
        0, "2", hand_pass, [5, 10, 8, 12], played_rel,
        "Straight", "A", 5, ["HT", "HJ", "CQ", "DK", "SA"], 2,
        [],
        first_finisher_rel=-1,
    )
    ca_pass = deduplicate_legal_actions(hand_pass, "2", [["PASS", "PASS", "PASS"]])
    am_pass = encode_actions_vectorized(hand_pass, "2", ca_pass, [5, 10, 8, 12], "Straight")
    cases.append(ParityCaseV4("edge_forced_singleton_pass_h0", sv[None, :], hm[None, :, :], am_pass))

    # 2. Singleton last-card lead (N=1) with full 64-step history & first_finisher_rel=2
    hist_64: list[dict[str, Any]] = []
    played_64 = np.zeros((4, schema.CARD_DIM), dtype=np.float32)
    pool_64 = [schema.normalize_card(c) for c in full_deck_eng if schema.normalize_card(c) != "S3"]
    rng.shuffle(pool_64)
    p_idx = 0
    for step in range(68):  # >64 to test truncation window
        actor = step % 4
        if step % 3 == 2:
            hist_64.append({"player": actor, "kind": "PASS", "rank": None, "cards": []})
        else:
            card = pool_64[p_idx]
            p_idx += 1
            played_64[actor, schema.CARD_TO_IDX[card]] += 1.0
            hist_64.append({"player": actor, "kind": "Single", "rank": card if card in ("BJ", "RJ") else card[1], "cards": [card]})
    sv64, hm64 = encode_public_state(
        0, "A", ["S3"], [1, 5, 0, 7], played_64,
        "Lead", None, 0, None, None, hist_64,
        first_finisher_rel=2,
    )
    ca_one = deduplicate_legal_actions(["S3"], "A", [["Single", "3", ["S3"]]])
    am_one = encode_actions_vectorized(["S3"], "A", ca_one, [1, 5, 0, 7], "Lead")
    cases.append(ParityCaseV4("edge_singleton_lead_h64_ff2", sv64[None, :], hm64[None, :, :], am_one))

    # 3. All 13 levels with varied hand sizes and history lengths
    for lvl_idx, lvl in enumerate(schema.NATURAL_RANKS):
        d = list(full_deck_eng)
        rng.shuffle(d)
        hand_eng = d[: rng.choice([4, 7, 10, 14])]
        hand_canon = [schema.normalize_card(c) for c in hand_eng]
        mv = Moves()
        mv.parse_first_action(hand_eng, hand_eng.count(f"H{lvl}"), lvl)
        ca = deduplicate_legal_actions(hand_canon, lvl, mv.action_list)
        rem_pool = [schema.normalize_card(c) for c in d[len(hand_eng) :]]
        hist_len = [0, 1, 2, 5, 10, 15, 25, 40, 63, 64, 3, 12, 30][lvl_idx]
        played_r = np.zeros((4, schema.CARD_DIM), dtype=np.float32)
        h_ev: list[dict[str, Any]] = []
        pos = 0
        for step in range(hist_len):
            s_cw = (step + 1) % 4
            if step % 3 == 0:
                h_ev.append({"player": s_cw, "kind": "PASS", "rank": None, "cards": []})
            else:
                c = rem_pool[pos]
                pos += 1
                played_r[s_cw, schema.CARD_TO_IDX[c]] += 1.0
                h_ev.append({"player": s_cw, "kind": "Single", "rank": c if c in ("BJ", "RJ") else c[1], "cards": [c]})
        pub_cnt = [len(hand_canon), 12, 9, 14]
        sv_l, hm_l = encode_public_state(
            0, lvl, hand_canon, pub_cnt, played_r, "Lead", None, 0, None, None, h_ev, first_finisher_rel=-1
        )
        am_l = encode_actions_vectorized(hand_canon, lvl, ca, pub_cnt, "Lead")
        cases.append(ParityCaseV4(f"synth_lvl_{lvl}_n{len(ca)}_h{hist_len}", sv_l[None, :], hm_l[None, :, :], am_l))

    # 4. Worst-case 27-card opening hand with 2 red-heart wilds (large dynamic N)
    d2 = list(full_deck_eng)
    rng.shuffle(d2)
    d2.remove("H2")
    d2.remove("H2")
    hand_2w_eng = ["H2", "H2"] + d2[:25]
    hand_2w = [schema.normalize_card(c) for c in hand_2w_eng]
    mv2 = Moves()
    mv2.parse_first_action(hand_2w_eng, 2, "2")
    ca2 = deduplicate_legal_actions(hand_2w, "2", mv2.action_list)
    sv2, hm2 = encode_public_state(
        0, "2", hand_2w, [27, 27, 27, 27], np.zeros((4, schema.CARD_DIM), dtype=np.float32),
        "Lead", None, 0, None, None, [], first_finisher_rel=-1,
    )
    am2 = encode_actions_vectorized(hand_2w, "2", ca2, [27, 27, 27, 27], "Lead")
    cases.append(ParityCaseV4(f"stress_27card_2wild_n{len(ca2)}", sv2[None, :], hm2[None, :, :], am2))

    return cases


def _build_canary_parity_cases(canary_path: Path | None) -> list[ParityCaseV4]:
    if canary_path is None or not canary_path.is_file():
        return []
    doc = json.loads(canary_path.read_text(encoding="utf-8"))
    out: list[ParityCaseV4] = []
    for c in doc.get("cases", []):
        seat = int(c["danks_seat"])
        lvl = str(c["level_label"])
        hand = [schema.normalize_card(x) for x in c["hand_cards"]]
        pub_counts_rel = [int(x) for x in c["public_counts"]]
        history = list(c["history"])
        played_by_seat = np.zeros((4, schema.CARD_DIM), dtype=np.float32)
        last_cards: list[str] | None = None
        for h in history:
            hc = h.get("cards") or ()
            if hc:
                pos = int(h["pos"])
                nhc = [schema.normalize_card(x) for x in hc]
                for card in nhc:
                    played_by_seat[pos, schema.CARD_TO_IDX[card]] += 1.0
                last_cards = nhc
        played_rel = played_by_seat[[(seat + off) % 4 for off in range(4)]]
        cur_cards = None if bool(c["is_free_lead"]) else last_cards
        sv, hm = encode_public_state(
            seat, lvl, hand, pub_counts_rel, played_rel,
            c["current_kind"], c["current_rank"], int(c["current_size"]),
            cur_cards, c["last_player_rel"], history,
        )
        ca = deduplicate_legal_actions(hand, lvl, c["legal_actions"])
        am = encode_actions_vectorized(hand, lvl, ca, pub_counts_rel, c["current_kind"])
        out.append(ParityCaseV4(f"canary_{c['case_id']}", sv[None, :], hm[None, :, :], am))
    return out


def _build_guance_sample_cases(
    fixtures_dir: Path | None,
) -> tuple[list[ParityCaseV4], list[tuple[CanonicalPublicGameView, DeclaredFacts]]]:
    if fixtures_dir is None or not fixtures_dir.is_dir():
        return [], []
    samples_path = fixtures_dir / "samples_32.json"
    if not samples_path.is_file():
        return [], []
    doc = json.loads(samples_path.read_text(encoding="utf-8"))
    cases: list[ParityCaseV4] = []
    views: list[tuple[CanonicalPublicGameView, DeclaredFacts]] = []
    for row in doc.get("samples", []):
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
            assert view.lead_action is not None
            interps = declaration_interpretations(tuple(view.lead_action.cards), view.level)
            if len(interps) != 1:
                continue
            target_decl = interps[0]
        replay = validate_danks_history_provenance(view, facts)
        prepared = prepare_v4_turn(view, target_decl, facts, replay)
        cases.append(
            ParityCaseV4(
                f"guance_sample_{row['sample_id']}",
                prepared.state_vec[None, :],
                prepared.history_mat[None, :, :],
                prepared.action_mat,
            )
        )
        views.append((view, facts))
    return cases, views


def _run_parity_gate(
    *,
    raw_onnx: bytes,
    torch_model: Any,
    expected_metadata: dict[str, str],
    cases: list[ParityCaseV4],
) -> dict[str, Any]:
    import onnxruntime as ort
    import torch

    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3

    session = ort.InferenceSession(raw_onnx, sess_options=opts, providers=["CPUExecutionProvider"])
    if list(session.get_providers()) != ["CPUExecutionProvider"]:
        raise RuntimeError(f"unexpected ORT providers: {session.get_providers()}")

    actual_meta = dict(session.get_modelmeta().custom_metadata_map)
    for key, expected_val in expected_metadata.items():
        if actual_meta.get(key) != expected_val:
            raise RuntimeError(
                f"ORT metadata_props mismatch for {key!r}: "
                f"actual={actual_meta.get(key)!r} expected={expected_val!r}"
            )

    abs_diffs: list[np.ndarray] = []
    vpub_diffs: list[float] = []
    total_actions = 0
    top1_matches = 0

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for case in cases:
            n_act = int(case.flat_actions.shape[0])
            with torch.inference_mode():
                t_out = torch_model.forward_public(
                    torch.from_numpy(case.state_vec),
                    torch.from_numpy(case.history_seq),
                    torch.from_numpy(case.flat_actions),
                    torch.tensor([0, n_act], dtype=torch.int64),
                    return_belief=False,
                )
                t_logits = t_out.flat_logits.detach().cpu().numpy()
                t_vpub = t_out.v_pub.detach().cpu().numpy()

            o_logits, o_vpub = session.run(
                ["logits", "v_pub"],
                {
                    "state_vec": case.state_vec,
                    "history_seq": case.history_seq,
                    "flat_actions": case.flat_actions,
                },
            )
            if o_logits.shape != (n_act,) or o_logits.dtype != np.float32:
                raise RuntimeError(f"case {case.name}: unexpected logits shape/dtype {o_logits.shape}/{o_logits.dtype}")
            if o_vpub.shape != (1,) or o_vpub.dtype != np.float32:
                raise RuntimeError(f"case {case.name}: unexpected v_pub shape/dtype {o_vpub.shape}/{o_vpub.dtype}")
            if not (np.isfinite(t_logits).all() and np.isfinite(o_logits).all() and np.isfinite(o_vpub).all()):
                raise RuntimeError(f"case {case.name}: non-finite outputs detected")

            diff = np.abs(o_logits - t_logits)
            vdiff = float(np.abs(o_vpub - t_vpub).max())
            abs_diffs.append(diff)
            vpub_diffs.append(vdiff)
            total_actions += n_act

            if not np.allclose(o_logits, t_logits, atol=PARITY_ATOL, rtol=PARITY_RTOL):
                raise RuntimeError(
                    f"PARITY GATE FAILED (logits) on case {case.name}: "
                    f"max_abs={float(diff.max()):.3e} (atol={PARITY_ATOL}, rtol={PARITY_RTOL})"
                )
            if not np.allclose(o_vpub, t_vpub, atol=PARITY_ATOL, rtol=PARITY_RTOL):
                raise RuntimeError(
                    f"PARITY GATE FAILED (v_pub) on case {case.name}: "
                    f"max_abs={vdiff:.3e} (atol={PARITY_ATOL}, rtol={PARITY_RTOL})"
                )

            t_top1 = int(np.argmax(t_logits))
            o_top1 = int(np.argmax(o_logits))
            if t_top1 != o_top1:
                raise RuntimeError(
                    f"TOP-1 MISMATCH on case {case.name}: "
                    f"torch={t_top1} ({float(t_logits[t_top1]):.6f}) != onnx={o_top1} ({float(o_logits[o_top1]):.6f})"
                )
            top1_matches += 1
    finally:
        torch.set_num_threads(prev_threads)

    all_abs = np.concatenate(abs_diffs)
    return {
        "parity_cases": len(cases),
        "parity_total_actions": total_actions,
        "top1_matches": top1_matches,
        "top1_total": len(cases),
        "logits_abs_diff_p50": float(np.percentile(all_abs, 50)),
        "logits_abs_diff_p99": float(np.percentile(all_abs, 99)),
        "logits_abs_diff_max": float(all_abs.max()),
        "vpub_abs_diff_max": float(max(vpub_diffs)) if vpub_diffs else 0.0,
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


def export_danks_v4_onnx_bundle(
    *,
    pt_path: Path,
    model_id: str,
    output_dir: Path,
    artifact_name: str,
    expected_sha256: str | None = None,
    model_version: str = DANKS_V4_ENCODING_VERSION,
    training_version: str = "v45-unknown",
    classification: str = "experimental",
    danks_v4_root: Path = DEFAULT_DANKS_V4_ROOT,
    fixtures_dir: Path | None = DEFAULT_FIXTURES_DIR,
    canary_path: Path | None = None,
    overwrite: bool = False,
    allow_data_catalog: bool = False,
) -> ExportV4Report:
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

    # Step 1: Strictly verify & load DanKS v4 deploy checkpoint
    model, ckpt_meta, source_pt_sha256, source_pt_bytes = _load_danks_v4_torch_deploy(
        pt_path,
        expected_sha256=expected_sha256,
        danks_v4_root=danks_v4_root,
    )

    # Step 2: Export dynamic-N single-step ONNX opset 18 graph
    wrapper = _build_export_wrapper(model)
    dummy_state = torch.zeros((1, schema.STATE_DIM), dtype=torch.float32)
    dummy_state[0, schema.STATE_OFFSET_LEVEL_OH] = 1.0
    dummy_hist = torch.zeros((1, schema.HISTORY_LEN, schema.HISTORY_DIM), dtype=torch.float32)
    dummy_act = torch.zeros((7, schema.ACTION_DIM), dtype=torch.float32)
    dummy_act[:, schema.ACTION_OFFSET_KIND_OH + 1] = 1.0
    dummy_act[0, schema.ACTION_OFFSET_KIND_OH + 1] = 0.0
    dummy_act[0, schema.ACTION_OFFSET_KIND_OH + 0] = 1.0

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(prefix=f".{resolved_output.name}.stage.", dir=resolved_output.parent)
    )
    published = False
    try:
        work_dir = Path(tempfile.mkdtemp(prefix="danks_v4_onnx_work_"))
        try:
            tmp_raw_onnx = work_dir / "raw_v45.onnx"
            with torch.inference_mode():
                torch.onnx.export(
                    wrapper,
                    (dummy_state, dummy_hist, dummy_act),
                    str(tmp_raw_onnx),
                    input_names=("state_vec", "history_seq", "flat_actions"),
                    output_names=("logits", "v_pub"),
                    dynamic_shapes={
                        "state_vec": {},
                        "history_seq": {},
                        "flat_actions": {0: torch.export.Dim("num_actions", min=1)},
                    },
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

            # Step 3: Validate graph & embed 12 semantic + provenance metadata_props
            onnx_model = onnx.load(str(tmp_raw_onnx), load_external_data=False)
            node_count, nonzero_nodes, external_tensors = _validate_onnx_graph(onnx_model)

            provenance: dict[str, str] = {
                "source_pt_sha256": source_pt_sha256,
                "source_pt_bytes": str(source_pt_bytes),
                "export_opset": str(EXPORT_OPSET),
                "exporter_version": EXPORTER_VERSION,
            }
            if "update_step" in ckpt_meta:
                provenance["checkpoint_update_step"] = str(ckpt_meta["update_step"])
            if "games_collected" in ckpt_meta:
                provenance["checkpoint_games_collected"] = str(ckpt_meta["games_collected"])

            all_props = {**EXPECTED_SEMANTIC_METADATA, **provenance}
            _embed_metadata_props(onnx_model, all_props)

            weights_dir = stage_dir / "weights"
            weights_dir.mkdir(parents=True, exist_ok=True)
            staged_onnx_path = weights_dir / artifact_name
            onnx.save(onnx_model, str(staged_onnx_path), save_as_external_data=False)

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

        # Step 4: Mandatory parity gate vs unmodified DanKSv4Net
        eff_canary = canary_path or (danks_v4_root / "data_clean" / "canary_9_cases.json")
        synthetic_cases = _build_synthetic_parity_cases()
        canary_cases = _build_canary_parity_cases(eff_canary)
        guance_cases, guance_views = _build_guance_sample_cases(fixtures_dir)
        all_cases = [*synthetic_cases, *canary_cases, *guance_cases]

        parity = _run_parity_gate(
            raw_onnx=raw_final_onnx,
            torch_model=model,
            expected_metadata=all_props,
            cases=all_cases,
        )

        # Step 5: Compute final sha256/bytes & materialize Schema v2 bundle
        artifact_sha256 = hashlib.sha256(raw_final_onnx).hexdigest()
        artifact_bytes = len(raw_final_onnx)
        artifact_rel = f"weights/{artifact_name}"

        manifest_dict = {
            "schema_version": 2,
            "protocol_version": 1,
            "model_id": model_id,
            "backend": DANKS_V4_BACKEND,
            "provider": DANKS_V4_PROVIDER,
            "artifact": artifact_rel,
            "artifact_format": DANKS_V4_ARTIFACT_FORMAT,
            "artifact_sha256": artifact_sha256,
            "artifact_bytes": artifact_bytes,
            "input_contract": DANKS_V4_INPUT_CONTRACT,
            "output_contract": ADVICE_CONTRACT,
            "runtime_contract": DANKS_V4_FACTS_CONTRACT,
            "model_version": model_version,
            "training_version": training_version,
            "rules_version": DANKS_V4_RULES_VERSION,
            "action_version": DANKS_V4_ACTION_VERSION,
            "environment_version": DANKS_V4_ENVIRONMENT_VERSION,
            "encoding_version": DANKS_V4_ENCODING_VERSION,
            "algorithm": DANKS_V4_ALGORITHM,
            "architecture": DANKS_V4_ARCHITECTURE,
            "runtime": DANKS_V4_RUNTIME,
            "classification": classification,
            "readiness": dict(DANKS_V4_EXPECTED_READINESS),
            "capabilities": dict(DEFAULT_CAPABILITIES),
        }
        manifest = ModelManifest.from_dict(manifest_dict)
        DanksV4Provider().validate(manifest)

        (stage_dir / "SHA256SUMS").write_text(
            f"{artifact_sha256} *{artifact_rel}\n",
            encoding="utf-8",
        )
        (stage_dir / "manifest.json").write_text(
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        staged_bundle = ModelBundle(manifest, stage_dir)
        staged_bundle.verify()
        load_onnx_v4_model(staged_bundle.artifact_path, expected_sha256=artifact_sha256)

        # Validate end-to-end DanksV4Advisor on all Guance sample turns before publish
        advisor = DanksV4Advisor(staged_bundle, requested_device="cpu")
        advisor.load()
        try:
            for idx, (view, facts) in enumerate(guance_views):
                res = advisor.recommend(view, f"export-gate-{idx}", declared_facts=facts)
                validate_advice_for_view(view, res, declared_facts=facts)
        finally:
            advisor.close()

        _atomic_publish_dir(stage_dir, resolved_output, overwrite=overwrite)
        published = True
        ModelBundle(manifest, resolved_output).verify()

        return ExportV4Report(
            bundle_dir=resolved_output.as_posix(),
            model_id=model_id,
            artifact_rel=artifact_rel,
            artifact_bytes=artifact_bytes,
            artifact_mb=round(artifact_bytes / 1048576.0, 2),
            artifact_sha256=artifact_sha256,
            source_pt_sha256=source_pt_sha256,
            source_pt_bytes=source_pt_bytes,
            opset=EXPORT_OPSET,
            node_count=node_count,
            nonzero_nodes=nonzero_nodes,
            external_tensors=external_tensors,
            metadata_props_count=len(all_props),
            parity_cases=parity["parity_cases"],
            parity_total_actions=parity["parity_total_actions"],
            top1_matches=parity["top1_matches"],
            top1_total=parity["top1_total"],
            logits_abs_diff_p50=parity["logits_abs_diff_p50"],
            logits_abs_diff_p99=parity["logits_abs_diff_p99"],
            logits_abs_diff_max=parity["logits_abs_diff_max"],
            vpub_abs_diff_max=parity["vpub_abs_diff_max"],
            guance_samples_validated=len(guance_views),
            canary_cases_checked=len(canary_cases),
        )
    finally:
        if not published and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a DanKS v4 (v45) deploy .pt checkpoint into a Schema v2 .onnx catalog bundle.",
    )
    parser.add_argument("--pt", type=Path, required=True, help="Path to DanKS v4 deploy .pt file.")
    parser.add_argument("--expected-sha256", type=str, default=None, help="Optional expected SHA-256 of source .pt.")
    parser.add_argument("--model-id", type=str, required=True, help="Target catalog model_id.")
    parser.add_argument("--output-dir", type=Path, default=None, help=f"Output bundle dir (default under {DEFAULT_CATALOG_ROOT}).")
    parser.add_argument("--artifact-name", type=str, default=None, help="Target .onnx filename inside weights/.")
    parser.add_argument("--model-version", type=str, default=DANKS_V4_ENCODING_VERSION)
    parser.add_argument("--training-version", type=str, default="v45-unknown")
    parser.add_argument("--classification", type=str, default="experimental")
    parser.add_argument("--danks-v4-root", type=Path, default=DEFAULT_DANKS_V4_ROOT)
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_FIXTURES_DIR)
    parser.add_argument("--canary-path", type=Path, default=None)
    parser.add_argument("--no-fixtures", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    pt_path = Path(args.pt).resolve()
    output_dir = Path(args.output_dir) if args.output_dir else (DEFAULT_CATALOG_ROOT / args.model_id)
    artifact_name = args.artifact_name or f"{pt_path.stem}.onnx"
    report = export_danks_v4_onnx_bundle(
        pt_path=pt_path,
        model_id=args.model_id,
        output_dir=output_dir,
        artifact_name=artifact_name,
        expected_sha256=args.expected_sha256,
        model_version=args.model_version,
        training_version=args.training_version,
        classification=args.classification,
        danks_v4_root=args.danks_v4_root,
        fixtures_dir=None if args.no_fixtures else args.fixtures_dir,
        canary_path=args.canary_path,
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
