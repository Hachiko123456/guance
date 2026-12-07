"""Offline inference core for the DanKS V3 top10 selector (D02).

Implements the phase 1 frozen action path exactly:

1. raw engine rows (``[kind, rank, cards]`` in engine label space, produced
   by the vendored ``Moves``/``python_rules``) are normalized row-by-row into
   ``ActionCandidate`` objects - a non-pass row that normalizes to PASS, a
   missing rank, missing cards or an empty list are hard errors;
2. the non-empty engine legal list is what reaches ``ranker.rank`` - the
   ranker's internal ``ActionGenerator`` is never a legal source here (the
   deployment never passes ``None``/empty, which would trigger it);
3. ``featurize_topk`` + ``history_features`` encode the frozen 444/121/15x61
   inputs; the policy forward runs under ``torch.inference_mode`` with a
   finiteness check;
4. the final action is the argmax-ranked candidate; scores are retrieval
   ranks and raw logits, never win rates, and never comparable across
   models.

Card labels are the DanKS label space (``S3``..``SK``/``SA``/``S2`` per suit
plus ``BJ``/``RJ``); wire-code translation is a later-phase adapter concern.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import os
import time
from typing import Any, Iterable

import numpy as np

from .vendor.danks.retrieval.budget import RetrievalBudget
from .vendor.danks.retrieval.cards import normalize_cards
from .vendor.danks.retrieval.context import build_context
from .vendor.danks.retrieval.models import ActionCandidate
from .vendor.danks.retrieval.ranker import StructuralCandidateRanker
from .vendor.danks.retrieval.rules import normalize_kind, normalize_rank
from .vendor.danks.training.featurizer import featurize_topk, history_features
from .vendor.danks.training.schema import (
    CANDIDATE_DIM, FEATURE_VERSION, HISTORY_EVENT_DIM, HISTORY_LENGTH,
    STATE_DIM, TOPK,
)

# Engine card-label space uses SB (black) / HR (red) for jokers; DanKS uses
# BJ/RJ (python_rules emits SB/HR; cf. train_online._ENGINE_CARD).
ENGINE_TO_DANKS_JOKER = {"SB": "BJ", "HR": "RJ"}
DANKS_TO_ENGINE_JOKER = {"BJ": "SB", "RJ": "HR"}


class DanksV3CoreError(ValueError):
    """Core-path violation; carries a stable code, never echoes inputs."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


@dataclass(frozen=True)
class RankedCandidate:
    index: int  # slot in the Top10
    kind: str
    rank: str
    cards: tuple[str, ...]  # DanKS labels, original action order
    retrieval_score: float


@dataclass(frozen=True)
class Recommendation:
    hand: tuple[str, ...]
    legal_action_count: int
    top10: tuple[RankedCandidate, ...]
    selected: RankedCandidate
    logits: tuple[float, ...]
    feature_shapes: tuple[tuple[int, ...], ...]
    feature_sha256: tuple[str, ...]
    rank_ms: float
    featurize_ms: float
    forward_ms: float
    first_query: bool = False
    details: dict[str, Any] = field(default_factory=dict)


def engine_label(card: str) -> str:
    """DanKS label -> engine label (jokers only)."""
    return DANKS_TO_ENGINE_JOKER.get(card, card)


def to_danks_label(card: str) -> str:
    """Engine label -> DanKS label (jokers only)."""
    return ENGINE_TO_DANKS_JOKER.get(card, card)


def normalize_engine_rows(raw_rows: Iterable[Iterable[Any]]) -> list[ActionCandidate]:
    """Normalize raw engine action rows (phase 1 frozen semantics).

    Each row is ``[kind, rank, cards]`` from the vendored engine
    (``Moves.action_list``).  Mirrors ``_engine_legal_actions``: a PASS row
    stays a PASS candidate; a non-pass row that normalizes to PASS, a missing
    rank, empty cards or an empty row list are hard errors.  Card order is
    preserved as produced by the engine; the three-field comparison key is a
    caller-side projection (``three_field_key``).
    """
    rows = list(raw_rows)
    if not rows:
        raise DanksV3CoreError("LEGAL_ACTIONS_EMPTY",
                               "engine legal action list is empty")
    candidates: list[ActionCandidate] = []
    for index, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise DanksV3CoreError("LEGAL_ACTION_ROW_INVALID",
                                   f"illegal engine action row at {index}")
        kind_raw, rank_raw, cards_raw = row
        if str(kind_raw) == "PASS":
            candidates.append(ActionCandidate(index=index, kind="PASS",
                                              cards=(), rank="PASS"))
            continue
        kind = normalize_kind(str(kind_raw))
        if kind == "PASS":
            raise DanksV3CoreError("LEGAL_ACTION_ROW_INVALID",
                                   f"non-pass row normalized to PASS at {index}")
        rank = normalize_rank(rank_raw)
        if rank is None:
            raise DanksV3CoreError("LEGAL_ACTION_ROW_INVALID",
                                   f"engine action has no rank at {index}")
        try:
            cards = tuple(normalize_cards(
                to_danks_label(str(card)) for card in cards_raw))
        except ValueError as exc:
            raise DanksV3CoreError("LEGAL_ACTION_ROW_INVALID",
                                   f"unnormalized card label at {index}") from exc
        if not cards:
            raise DanksV3CoreError("LEGAL_ACTION_ROW_INVALID",
                                   f"engine action has no cards at {index}")
        candidates.append(ActionCandidate(index=index, kind=kind,
                                          cards=cards, rank=rank))
    return candidates


def three_field_key(action: ActionCandidate) -> tuple[str, str, tuple[str, ...]]:
    """Phase 1 comparison identity: kind, rank and sorted card labels.

    This key deliberately drops wildcard assignment identity and intra-action
    card order; callers that need the full action identity use ``cards`` and
    a declaration-side comparison instead.
    """
    return (action.kind, action.rank, tuple(sorted(action.cards)))


class RecommendationEngine:
    """One loaded model plus its retrieval ranker; CPU, eval, inference_mode."""

    def __init__(self, loaded: Any, *, top_k: int = TOPK) -> None:
        self._model = loaded.model
        self._loaded = loaded
        if loaded.feature_version != FEATURE_VERSION or \
                loaded.state_dim != STATE_DIM or \
                loaded.candidate_dim != CANDIDATE_DIM or \
                loaded.history_length != HISTORY_LENGTH or \
                loaded.history_event_dim != HISTORY_EVENT_DIM:
            raise DanksV3CoreError("MODEL_VERSION_UNSUPPORTED",
                                   "loaded contract differs from vendored schema")
        self._ranker = StructuralCandidateRanker()
        self._top_k = top_k
        self._warmed = False
        # Deployment-side reversible optimization (受限 A): parallel partition
        # precompute around the vendor ranker; identical outputs by
        # construction, vendor serial path stays the fallback.
        from .optimizations import install_parallel_partitions
        install_parallel_partitions(self._ranker)

    def clear_caches(self) -> None:
        """Drop per-game partition/ranking memo caches to keep overnight RSS bounded."""
        partitioner = getattr(self._ranker, "partitioner", None)
        if partitioner is not None:
            clear_fn = getattr(partitioner, "clear_cache", None)
            if callable(clear_fn):
                clear_fn()
            min_eff = getattr(partitioner, "_minimum_effective_group_cache", None)
            if hasattr(min_eff, "clear"):
                min_eff.clear()
        for attr in (
            "_exact_best_cache",
            "_break_penalty_cache",
            "_flat_score_entry_cache",
            "_native_selected_input_cache",
            "_stable_search_hands",
        ):
            cache = getattr(self._ranker, attr, None)
            if hasattr(cache, "clear"):
                cache.clear()

    def recommend(self, hand_labels: Iterable[str],
                  context_state: dict[str, Any],
                  legal_actions: list[ActionCandidate] | None,
                  *,
                  budget: RetrievalBudget | None = None) -> Recommendation:
        hand = normalize_cards(hand_labels)
        # Fail-closed on the action source: None or empty would make the
        # ranker fall back to its internal ActionGenerator, which is a
        # different action source than the deployment contract allows.
        if legal_actions is None:
            raise DanksV3CoreError(
                "LEGAL_ACTIONS_MISSING",
                "engine legal action list is required; internal generation "
                "is not a permitted source")
        if not legal_actions:
            raise DanksV3CoreError("LEGAL_ACTIONS_EMPTY",
                                   "engine legal action list is empty")
        for candidate in legal_actions:
            if not isinstance(candidate, ActionCandidate):
                raise DanksV3CoreError("LEGAL_ACTION_ROW_INVALID",
                                       "legal list must contain ActionCandidate")
            if any(card not in set(hand) for card in candidate.cards):
                raise DanksV3CoreError(
                    "LEGAL_ACTION_NOT_IN_HAND",
                    "legal action uses cards outside the hand")
        ctx = build_context(dict(context_state))
        started = time.perf_counter()
        if budget is not None:
            ranked = self._ranker.rank(
                hand, list(legal_actions), ctx, top_k=self._top_k, budget=budget,
            )
        else:
            ranked = self._ranker.rank(hand, list(legal_actions), ctx, top_k=self._top_k)
        rank_ms = (time.perf_counter() - started) * 1000
        if not ranked:
            raise DanksV3CoreError("RANKER_EMPTY", "ranker returned no candidates")
        if len(ranked) > self._top_k:
            raise DanksV3CoreError("RANKER_OVERFLOW",
                                   f"ranker returned {len(ranked)} rows")
        started = time.perf_counter()
        state, candidates, mask = featurize_topk(hand, ctx, ranked,
                                                 top_k=self._top_k)
        history = history_features(context_state.get("history") or (),
                                   my_seat=int(context_state.get("my_seat", 0)))
        featurize_ms = (time.perf_counter() - started) * 1000
        shapes = tuple(tuple(value.shape) for value in (state, candidates, mask,
                                                        history))
        if shapes != ((STATE_DIM,), (self._top_k, CANDIDATE_DIM),
                      (self._top_k,), (HISTORY_LENGTH, HISTORY_EVENT_DIM)):
            raise DanksV3CoreError("FEATURE_SHAPE_INVALID",
                                   f"unexpected feature shapes {shapes}")
        for feature_name, value in (
            ("state", state),
            ("candidates", candidates),
            ("mask", mask),
            ("history", history),
        ):
            if not bool(np.isfinite(value).all()):
                raise DanksV3CoreError(
                    "INFERENCE_NON_FINITE",
                    f"non-finite feature tensor: {feature_name}",
                )
        if not bool(np.any(mask > 0)):
            raise DanksV3CoreError(
                "INFERENCE_MASK_EMPTY",
                "candidate mask has no valid slot",
            )
        runtime = str(getattr(self._loaded, "runtime", "torch") or "torch")
        started = time.perf_counter()
        if runtime == "onnx":
            try:
                logits_arr = self._model.policy_forward(
                    state[None, :],
                    candidates[None, :, :],
                    mask[None, :],
                    history[None, :, :],
                )
            except ValueError as exc:
                raise DanksV3CoreError("INFERENCE_NON_FINITE", str(exc)) from exc
            forward_ms = (time.perf_counter() - started) * 1000
            if (
                logits_arr.shape != (1, self._top_k)
                or not bool(np.isfinite(logits_arr).all())
            ):
                raise DanksV3CoreError(
                    "INFERENCE_NON_FINITE",
                    "policy forward produced non-finite logits",
                )
            raw_logits_1d = np.asarray(logits_arr[0], dtype=np.float32)
        elif runtime == "torch":
            import torch

            with torch.inference_mode():
                logits = self._model.policy_forward(
                    *(torch.from_numpy(value).unsqueeze(0)
                      for value in (state, candidates, mask, history)))
            forward_ms = (time.perf_counter() - started) * 1000
            if not torch.isfinite(logits).all().item():
                raise DanksV3CoreError("INFERENCE_NON_FINITE",
                                       "policy forward produced non-finite logits")
            raw_logits_1d = logits[0].detach().cpu().numpy()
        else:
            raise DanksV3CoreError(
                "MODEL_VERSION_UNSUPPORTED",
                f"unsupported selector runtime {runtime!r}",
            )
        selected_index, vote_split_info = _select_slot_with_vote_split_guard(
            raw_logits_1d, mask, ranked, ctx
        )
        if budget is not None or self._ranker.budget is not None:
            rank_stats = getattr(self._ranker, "last_rank_stats", None)
            if isinstance(rank_stats, dict):
                vote_split_info = {
                    **vote_split_info,
                    "retrieval_budget_sec": rank_stats.get("time_budget_sec"),
                    "degradation_stage": rank_stats.get("degradation_stage"),
                    "approximated_actions": bool(rank_stats.get("approximated_actions", False)),
                }
        top = tuple(
            RankedCandidate(index=slot, kind=row.action.kind,
                            rank=row.action.rank, cards=tuple(row.action.cards),
                            retrieval_score=float(row.score))
            for slot, row in enumerate(ranked, 1))
        hashes = tuple(
            hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
            for value in (state, candidates, mask, history))
        first_query = not self._warmed
        self._warmed = True
        return Recommendation(
            hand=tuple(hand), legal_action_count=len(legal_actions), top10=top,
            selected=top[selected_index],
            logits=tuple(float(value) for value in raw_logits_1d.tolist()),
            feature_shapes=shapes, feature_sha256=hashes,
            rank_ms=rank_ms, featurize_ms=featurize_ms, forward_ms=forward_ms,
            first_query=first_query,
            details=vote_split_info,
        )


def _vote_split_guard_enabled() -> bool:
    return os.environ.get("GUANCE_DANKS_VOTE_SPLIT_GUARD", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _select_slot_with_vote_split_guard(
    logits_1d: np.ndarray,
    mask_1d: np.ndarray,
    ranked: list[Any],
    ctx: Any,
) -> tuple[int, dict[str, Any]]:
    """Optional endgame-only same-kind vote-split guard (default-off).

    By default ``GUANCE_DANKS_VOTE_SPLIT_GUARD=0`` strictly trusts the policy
    network's ``raw_argmax_slot`` without summing mutually exclusive action
    probabilities across heterogeneous kinds.  When explicitly enabled, it only
    activates on opponent tricks in critical endgame (minimum active opponent
    card count <= 5) and aggregates probabilities strictly within identical
    ``action.kind`` buckets before comparing against ``P(PASS)``.
    """
    valid = np.asarray(mask_1d, dtype=np.float32) > 0.5
    n_ranked = len(ranked)
    valid[n_ranked:] = False
    masked = np.where(valid, np.asarray(logits_1d, dtype=np.float32), -1e9)
    raw_idx = int(masked.argmax())
    info: dict[str, Any] = {"vote_split_override": False, "raw_argmax_slot": raw_idx}
    if not _vote_split_guard_enabled() or n_ranked <= 1:
        return raw_idx, info

    m_max = float(masked.max())
    ex = np.where(valid, np.exp(np.clip(masked - m_max, -80.0, 0.0)), 0.0)
    probs = ex / max(float(ex.sum()), 1e-12)
    pass_slots = [i for i, row in enumerate(ranked) if row.action.kind == "PASS" and valid[i]]
    if not pass_slots or raw_idx not in pass_slots:
        return raw_idx, info

    teammate = (int(ctx.my_seat) + 2) % 4
    is_partner_trick = ctx.last_player is not None and int(ctx.last_player) == teammate
    if is_partner_trick:
        return raw_idx, info

    # Strict critical-endgame gate: never override PASS in early/midgame when
    # every active opponent still holds > 5 cards.
    counts = getattr(ctx, "public_counts", None)
    if not counts or len(counts) < 4:
        return raw_idx, info
    active_opp_counts = [int(counts[i]) for i in (1, 3) if int(counts[i]) > 0]
    if not active_opp_counts or min(active_opp_counts) > 5:
        return raw_idx, info

    p_pass = float(sum(float(probs[i]) for i in pass_slots))

    # Aggregate strictly within identical action.kind buckets (never mix
    # heterogeneous kinds such as Single + Bomb).
    kind_slots: dict[str, list[int]] = {}
    for i, row in enumerate(ranked):
        if valid[i] and i not in pass_slots:
            kind_slots.setdefault(str(row.action.kind), []).append(i)

    best_kind: str | None = None
    best_p_kind = p_pass
    best_slot = -1
    best_slot_logit = float("-inf")
    for kind, slots in kind_slots.items():
        if len(slots) < 2:
            continue
        p_kind = float(sum(float(probs[i]) for i in slots))
        if p_kind <= p_pass:
            continue
        top_slot = max(slots, key=lambda i: float(masked[i]))
        top_logit = float(masked[top_slot])
        if (
            best_kind is None
            or p_kind > best_p_kind + 1e-9
            or (abs(p_kind - best_p_kind) <= 1e-9 and top_logit > best_slot_logit)
        ):
            best_kind = kind
            best_p_kind = p_kind
            best_slot = top_slot
            best_slot_logit = top_logit

    if best_kind is not None:
        info.update({
            "vote_split_override": True,
            "vote_split_reason": "endgame_same_kind_gt_pass",
            "vote_split_kind": best_kind,
            "p_pass": round(p_pass, 4),
            "p_kind": round(best_p_kind, 4),
            "chosen_slot": best_slot,
        })
        return best_slot, info
    return raw_idx, info
