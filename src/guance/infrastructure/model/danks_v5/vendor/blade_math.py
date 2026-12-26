"""Pure-NumPy / Zero-PyTorch Blade Micro-Rollout Mathematics, Mid-Game FastTable
Reconstruction, and Wave-2 Cauchy-Pruned ORT Execution Engine for DanKS v5 (`P3-2`).

Strictly zero top-level ``torch``, ``onnx``, or ``onnxruntime`` dependencies so it
can be vendored cleanly into PyTorch-free Guance deployments and imported under
strict Torch-blocked isolation.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import hashlib
import math
import time
from typing import Any

import numpy as np

from guance.infrastructure.model.danks_v5.vendor.belief_sir import (
    build_fast_table_with_enemy_hands,
    sample_mixture_posterior_enemy_hands,
)
from guance.infrastructure.model.danks_v5.vendor.canonical import CanonicalAction, infer_action_rank, is_missing_rank
from guance.infrastructure.model.danks_v5.vendor.schema import (
    ACTION_COL_BOMB_TIER_NORM,
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_FREE_LEAD_CTX,
    ACTION_COL_IS_PASS,
    ACTION_COL_NORM_STRENGTH,
    ACTION_DIM,
    ACTION_KINDS,
    ACTION_KIND_TO_IDX,
    ALL_RANKS,
    ALL_RANK_TO_IDX,
    CARD_DIM,
    CARD_TO_IDX,
    HIST_COL_IS_VALID_EVENT,
    HISTORY_DIM,
    HISTORY_LEN,
    IDX_TO_CARD,
    KIND_BOMB_IDX,
    KIND_PASS_IDX,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_STATE_DIM,
    PARTNER_STATE_OFFSET_HAND_NAT,
    PARTNER_SYNERGY_DIM,
    PASS_RANK_IDX,
    STATE_DIM,
    STATE_OFFSET_UNSEEN_NAT,
    SYN_COL_BOMB_PARTNER_CHEAPER,
    SYN_COL_OPP_HIGHER_NORM,
    SYN_COL_PARTNER_FINISH_1T_NB,
    level_to_idx,
    normalize_card,
    normalize_kind,
    normalize_level,
    normalize_rank,
    wild_card_idx,
)

# ---------------------------------------------------------------------------
# Blade Policy Constants & Adaptive Hardware Thresholds
# ---------------------------------------------------------------------------

DEFAULT_HARD_FUSE_MS: float = 3200.0
DEFAULT_GPU_M_WORLDS: int = 6
DEFAULT_CPU_M_WORLDS: int = 4
DEFAULT_GPU_ARM: str = "Arm3_Core3_Plus_SoloClose"
DEFAULT_CPU_ARM: str = "Arm3_Core3_Plus_SoloClose"
MIN_DISCRETE_GPU_VRAM_GB: float = 2.0

P3_1_ARM_NAMES: tuple[str, ...] = (
    "Arm0_ZeroSearch",
    "Arm1_Light_3P_Feed1T",
    "Arm2_Core3Blades",
    "Arm3_Core3_Plus_SoloClose",
)

P3_1_BLADE_KEYS: tuple[str, ...] = (
    "3p_perfect_info",
    "feed_1t_stratified",
    "opp_urgent_le5",
    "solo_close",
)

C1_ARM_NAME: str = "Arm4_Core3_SoloClose_Plus_C1_D04D05"
C1_BLADE_KEYS: tuple[str, ...] = ("c1_d04_bomb", "c1_d05_break")
C1_MAX_CANDS: int = 2
URGENT_POSTGATE_BLADE_KEYS: frozenset[str] = frozenset({"opp_urgent_le5", "solo_close"})
DEFAULT_POSTGATE_DELTA: float = 0.75
DEFAULT_POSTGATE_T_MIN: float = 1.00

P3_1_ARM_ALLOWED_BLADES: dict[str, frozenset[str]] = {
    "Arm0_ZeroSearch": frozenset(),
    "Arm1_Light_3P_Feed1T": frozenset({"3p_perfect_info", "feed_1t_stratified"}),
    "Arm2_Core3Blades": frozenset({"3p_perfect_info", "feed_1t_stratified", "opp_urgent_le5"}),
    "Arm3_Core3_Plus_SoloClose": frozenset(
        {"3p_perfect_info", "feed_1t_stratified", "opp_urgent_le5", "solo_close"}
    ),
    C1_ARM_NAME: frozenset(
        {
            "3p_perfect_info",
            "feed_1t_stratified",
            "opp_urgent_le5",
            "solo_close",
            "c1_d04_bomb",
            "c1_d05_break",
        }
    ),
}

_INTEGRATED_GPU_TOKENS: tuple[str, ...] = (
    "intel",
    "uhd",
    "iris",
    "hd graphics",
    "radeon(tm) graphics",
    "integrated",
)


def is_integrated_gpu_name(name: str) -> bool:
    """Return True if a GPU device name indicates an integrated GPU."""
    low = str(name or "").lower()
    return any(tok in low for tok in _INTEGRATED_GPU_TOKENS)


# ---------------------------------------------------------------------------
# Payoff, Candidate Selection, Blade Trigger, Seed & Gate (Pure Python/NumPy)
# ---------------------------------------------------------------------------


def actor_signed_g(finish_order: Sequence[int], actor_seat: int) -> float:
    """Canonical DanKS v5 signed `4:2:1` payoff from `actor_seat`'s team perspective."""
    order = [int(x) for x in finish_order]
    t0_ranks = sorted(order.index(s) + 1 for s in (0, 2))
    if t0_ranks == [1, 2]:
        g_t0 = 4.0
    elif t0_ranks == [1, 3]:
        g_t0 = 2.0
    elif t0_ranks == [1, 4]:
        g_t0 = 1.0
    elif t0_ranks == [2, 3]:
        g_t0 = -1.0
    elif t0_ranks == [2, 4]:
        g_t0 = -2.0
    else:
        g_t0 = -4.0
    return float(g_t0 if int(actor_seat) in (0, 2) else -g_t0)


def derive_blade_world_seed(
    *,
    deal_seed: int,
    mirror_id: int,
    step_count: int,
    seat: int,
    world_idx: int,
) -> int:
    """Strictly deterministic 63-bit world seed derived ONLY from public identifiers."""
    raw = (
        f"p31:{int(deal_seed)}:{int(mirror_id)}:{int(step_count)}:{int(seat)}:{int(world_idx)}"
    ).encode("ascii")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little") & 0x7FFF_FFFF_FFFF_FFFF


def select_p3_0_self_candidates(
    *,
    m20_logits: np.ndarray,
    a_arr: np.ndarray,
    syn_arr: np.ndarray,
    feed_mask_nb: np.ndarray,
    max_cands: int = 5,
) -> list[int]:
    """Strictly zero-peeking candidate selector driven ONLY by `M20` + public/partner observables."""
    n_act = int(m20_logits.shape[0])
    cap = min(int(max_cands), n_act)
    order = [int(i) for i in np.argsort(-m20_logits, kind="stable")]
    if n_act <= cap:
        return order

    cands: list[int] = []
    seen: set[int] = set()

    def _add(idx: int) -> None:
        if 0 <= idx < n_act and idx not in seen and len(cands) < cap:
            seen.add(idx)
            cands.append(idx)

    _add(order[0])

    feed_idxs = np.flatnonzero(feed_mask_nb)
    if feed_idxs.size > 0:
        best_feed = min(
            (int(i) for i in feed_idxs.tolist()),
            key=lambda i: (float(syn_arr[i, SYN_COL_OPP_HIGHER_NORM]), -float(m20_logits[i])),
        )
        _add(best_feed)

    is_pass = a_arr[:, ACTION_COL_IS_PASS] > 0.5
    pass_idxs = np.flatnonzero(is_pass)
    if pass_idxs.size > 0:
        _add(int(pass_idxs[0]))

    is_free = float(a_arr[0, ACTION_COL_IS_FREE_LEAD_CTX]) > 0.5
    is_bomb = a_arr[:, ACTION_COL_IS_BOMB_FAMILY] > 0.5
    if not is_free:
        nb_idxs = np.flatnonzero((~is_pass) & (~is_bomb))
        if nb_idxs.size > 0:
            min_nb = min(
                (int(i) for i in nb_idxs.tolist()),
                key=lambda i: (float(a_arr[i, ACTION_COL_NORM_STRENGTH]), -float(m20_logits[i])),
            )
            _add(min_nb)

    bomb_idxs = np.flatnonzero(is_bomb)
    if bomb_idxs.size > 0:
        min_bomb = min(
            (int(i) for i in bomb_idxs.tolist()),
            key=lambda i: (
                float(a_arr[i, ACTION_COL_BOMB_TIER_NORM]),
                float(a_arr[i, ACTION_COL_NORM_STRENGTH]),
                -float(m20_logits[i]),
            ),
        )
        _add(min_bomb)

    for idx in order[1:]:
        if len(cands) >= cap:
            break
        _add(idx)
    return cands


# 10 consecutive StraightFlush windows in natural rank space (2=0..A=12; A2345 = {12,0,1,2,3})
_C1_SF_WINDOWS: tuple[tuple[int, ...], ...] = (
    (12, 0, 1, 2, 3),
    (0, 1, 2, 3, 4),
    (1, 2, 3, 4, 5),
    (2, 3, 4, 5, 6),
    (3, 4, 5, 6, 7),
    (4, 5, 6, 7, 8),
    (5, 6, 7, 8, 9),
    (6, 7, 8, 9, 10),
    (7, 8, 9, 10, 11),
    (8, 9, 10, 11, 12),
)


def detect_natural_structures_54(hand_54: np.ndarray, lvl_idx: int) -> tuple[set[int], set[int]]:
    """Return ``(nat_bomb_ranks, nat_sf_card_ids)`` purely from own hand (zero peeking)."""
    w_idx = wild_card_idx(int(lvl_idx))
    nat_bomb_ranks: set[int] = set()
    for r in range(13):
        tot = 0
        for s in range(4):
            cid = s * 13 + r
            if cid != w_idx:
                tot += int(hand_54[cid])
        if tot >= 4:
            nat_bomb_ranks.add(r)

    nat_sf_cids: set[int] = set()
    for s in range(4):
        base = s * 13
        for win in _C1_SF_WINDOWS:
            cids = [base + r for r in win]
            if all(cid != w_idx and int(hand_54[cid]) > 0 for cid in cids):
                nat_sf_cids.update(cids)
    return nat_bomb_ranks, nat_sf_cids


def action_breaks_natural_structure(
    hand_54: np.ndarray,
    lvl_idx: int,
    nat_bomb_ranks: set[int],
    nat_sf_cids: set[int],
    kind_idx: int,
    card_ids: Sequence[int],
) -> bool:
    """True iff a non-bomb, non-pass play breaks a natural 4+ bomb or natural StraightFlush."""
    if int(kind_idx) == KIND_PASS_IDX or int(kind_idx) >= KIND_BOMB_IDX or not card_ids:
        return False
    w_idx = wild_card_idx(int(lvl_idx))
    if nat_bomb_ranks:
        rank_removed: Counter[int] = Counter()
        for c in card_ids:
            ci = int(c)
            if ci < 52 and ci != w_idx:
                rank_removed[ci % 13] += 1
        for r, rem_cnt in rank_removed.items():
            if r in nat_bomb_ranks:
                cur_cnt = sum(int(hand_54[s * 13 + r]) for s in range(4) if (s * 13 + r) != w_idx)
                if cur_cnt - rem_cnt < 4:
                    return True
    if nat_sf_cids:
        for c in card_ids:
            ci = int(c)
            if ci in nat_sf_cids and int(hand_54[ci]) == 1:
                return True
    return False


def select_c1_safe_candidates(
    *,
    blade: str,
    m20_logits: np.ndarray,
    a_arr: np.ndarray,
    action_meta: np.ndarray,
    action_card_lists: Sequence[Sequence[int]],
    hand_54: np.ndarray,
    level_idx: int,
    max_cands: int = C1_MAX_CANDS,
) -> list[int]:
    """Zero-peeking C1 candidate selector: ``cand[0] = M20 Top-1`` + best safe alternative(s)."""
    n_act = int(m20_logits.shape[0])
    cap = min(int(max_cands), n_act)
    order = [int(i) for i in np.argsort(-m20_logits, kind="stable")]
    if not order:
        return []
    cands: list[int] = [order[0]]
    seen: set[int] = {order[0]}
    is_pass = a_arr[:, ACTION_COL_IS_PASS] > 0.5
    is_bomb = a_arr[:, ACTION_COL_IS_BOMB_FAMILY] > 0.5

    def _add(i: int) -> None:
        if 0 <= i < n_act and i not in seen and len(cands) < cap:
            seen.add(i)
            cands.append(i)

    if blade == "c1_d04_bomb":
        pass_idxs = np.flatnonzero(is_pass)
        if pass_idxs.size > 0:
            _add(int(pass_idxs[0]))
        for idx in order[1:]:
            if (not is_bomb[idx]) and (not is_pass[idx]):
                _add(idx)
                break
        for idx in order[1:]:
            if not is_bomb[idx]:
                _add(idx)
    elif blade == "c1_d05_break":
        nat_br, nat_sf = detect_natural_structures_54(hand_54, int(level_idx))
        has_pass = bool(np.any(is_pass))
        for idx in order[1:]:
            if (not is_bomb[idx]) and (not is_pass[idx]):
                if not action_breaks_natural_structure(
                    hand_54,
                    int(level_idx),
                    nat_br,
                    nat_sf,
                    int(action_meta[idx, 0]),
                    action_card_lists[idx],
                ):
                    _add(idx)
                    if len(cands) >= cap - (1 if has_pass else 0):
                        break
        pass_idxs = np.flatnonzero(is_pass)
        if pass_idxs.size > 0:
            _add(int(pass_idxs[0]))
        for idx in order[1:]:
            if not action_breaks_natural_structure(
                hand_54,
                int(level_idx),
                nat_br,
                nat_sf,
                int(action_meta[idx, 0]),
                action_card_lists[idx],
            ):
                _add(idx)

    return cands


def classify_blade_trigger(
    *,
    arm_name: str,
    public_counts: tuple[int, int, int, int],
    seat: int,
    a_arr: np.ndarray,
    syn_arr: np.ndarray,
    action_meta: np.ndarray,
    m20_top1: int,
    m_worlds_4p: int = 6,
    step_count: int | None = None,
    hand_54: np.ndarray | None = None,
    level_idx: int | None = None,
    action_card_lists: Sequence[Sequence[int]] | None = None,
) -> tuple[str | None, int, int, np.ndarray]:
    """Three-gate trigger classifier (strictly public + partner observables, 0.0 enemy-hand dependence).

    Returns `(blade_key_or_none, alive_enemies, m_eff, feed_mask_nb)`.
    """
    n_act = int(a_arr.shape[0])
    feed_mask_nb = np.zeros((n_act,), dtype=np.bool_)
    allowed = P3_1_ARM_ALLOWED_BLADES.get(arm_name)
    if allowed is None:
        raise ValueError(f"Unknown P3-1 arm: {arm_name!r}")
    if not allowed or n_act <= 1:
        return None, 0, 0, feed_mask_nb

    my_c = int(public_counts[seat])
    part_c = int(public_counts[(seat + 2) % 4])
    next_c = int(public_counts[(seat + 1) % 4])
    prev_c = int(public_counts[(seat + 3) % 4])
    alive_e = int(next_c > 0) + int(prev_c > 0)
    if alive_e <= 0:
        return None, alive_e, 0, feed_mask_nb

    is_free = float(a_arr[0, ACTION_COL_IS_FREE_LEAD_CTX]) > 0.5
    if is_free and part_c > 0:
        feed_mask_nb = (
            (syn_arr[:, SYN_COL_PARTNER_FINISH_1T_NB] > 0.5)
            & (action_meta[:, 2] < my_c)
            & (action_meta[:, 0] != KIND_PASS_IDX)
            & (action_meta[:, 0] < KIND_BOMB_IDX)
        )

    # Skip Gate: if self can finish in 1 move (`my_cards == action_cards`) with no tactical divergence
    is_fin = (action_meta[:, 2] == my_c) & (action_meta[:, 0] != KIND_PASS_IDX)
    if bool(np.any(is_fin)):
        fin_cnt = int(is_fin.sum())
        top1_is_fin = bool(is_fin[int(m20_top1)])
        if part_c == 0 and top1_is_fin:
            return None, alive_e, 0, feed_mask_nb
        if fin_cnt == 1 and top1_is_fin and not bool(np.any(feed_mask_nb)):
            return None, alive_e, 0, feed_mask_nb

    # Priority 1: 3p_perfect_info (partner > 0 & alive_e == 1, M=1 exact transparent world)
    if part_c > 0 and alive_e == 1:
        if "3p_perfect_info" in allowed:
            return "3p_perfect_info", 1, 1, feed_mask_nb
        return None, 1, 0, feed_mask_nb

    # Priority 2: feed_1t_stratified (partner > 0 & alive_e == 2 & free_lead & any(feed_1t_nb), M=m_worlds_4p)
    if part_c > 0 and alive_e == 2 and is_free and bool(np.any(feed_mask_nb)):
        if "feed_1t_stratified" in allowed:
            return "feed_1t_stratified", 2, int(m_worlds_4p), feed_mask_nb

    # Priority 3: opp_urgent_le5 (partner > 0 & alive_e == 2 & any_opp <= 5, M=m_worlds_4p)
    if part_c > 0 and alive_e == 2 and (next_c <= 5 or prev_c <= 5):
        if "opp_urgent_le5" in allowed:
            return "opp_urgent_le5", 2, int(m_worlds_4p), feed_mask_nb

    # Priority 4: solo_close (partner == 0 & alive_e == 2 & (my_cards <= 6 or any_opp <= 5), M=m_worlds_4p)
    if part_c == 0 and alive_e == 2 and (my_c <= 6 or next_c <= 5 or prev_c <= 5):
        if "solo_close" in allowed:
            return "solo_close", 2, int(m_worlds_4p), feed_mask_nb

    # Priority 5 & 6 (Arm4 C1 ONLY): incremental D04 early/redundant bomb & D05 natural-structure break
    if part_c > 0 and alive_e == 2:
        top1_i = int(m20_top1)
        top1_is_bomb = float(a_arr[top1_i, ACTION_COL_IS_BOMB_FAMILY]) > 0.5
        if "c1_d04_bomb" in allowed and (not is_free) and top1_is_bomb:
            min_opp = min(next_c, prev_c)
            early_b4 = (
                step_count is not None
                and int(step_count) < 30
                and min_opp >= 12
                and int(action_meta[top1_i, 0]) == KIND_BOMB_IDX
                and int(action_meta[top1_i, 2]) == 4
            )
            redundant_b = float(syn_arr[top1_i, SYN_COL_BOMB_PARTNER_CHEAPER]) > 0.5
            if early_b4 or redundant_b:
                return "c1_d04_bomb", 2, int(m_worlds_4p), feed_mask_nb

        if (
            "c1_d05_break" in allowed
            and (not top1_is_bomb)
            and int(action_meta[top1_i, 0]) != KIND_PASS_IDX
            and hand_54 is not None
            and level_idx is not None
            and action_card_lists is not None
        ):
            nat_br, nat_sf = detect_natural_structures_54(hand_54, int(level_idx))
            if (nat_br or nat_sf) and action_breaks_natural_structure(
                hand_54,
                int(level_idx),
                nat_br,
                nat_sf,
                int(action_meta[top1_i, 0]),
                action_card_lists[top1_i],
            ):
                return "c1_d05_break", 2, int(m_worlds_4p), feed_mask_nb

    return None, alive_e, 0, feed_mask_nb


def select_blade_action_from_g_mat(
    *,
    cand_idxs: list[int],
    g_mat: np.ndarray,
    alive_enemies: int,
    delta_min_3p: float = 0.50,
    delta_min_4p: float = 0.30,
    t_min_4p: float = 1.60,
) -> dict[str, Any]:
    """Apply CRN paired override gate (`cand[0]` = `M20` Top-1 default)."""
    m_eff, k_c = int(g_mat.shape[0]), int(g_mat.shape[1])
    assert k_c == len(cand_idxs) and k_c >= 1
    q_means = g_mat.mean(axis=0).astype(np.float64)
    diff_mat = g_mat.astype(np.float64) - g_mat[:, 0:1].astype(np.float64)
    deltas = diff_mat.mean(axis=0).astype(np.float64)
    t_stats = np.zeros((k_c,), dtype=np.float64)

    if int(alive_enemies) == 1 or m_eff == 1:
        for k in range(1, k_c):
            t_stats[k] = 1e6 if deltas[k] > 0.0 else (-1e6 if deltas[k] < 0.0 else 0.0)
        best_k = 0
        best_d = 0.0
        for k in range(1, k_c):
            if deltas[k] >= float(delta_min_3p) and deltas[k] > best_d:
                best_d = float(deltas[k])
                best_k = k
    else:
        ses = diff_mat.std(axis=0, ddof=1) / math.sqrt(float(m_eff))
        for k in range(1, k_c):
            if ses[k] > 1e-9:
                t_stats[k] = deltas[k] / ses[k]
            else:
                t_stats[k] = 1e6 if deltas[k] > 0.0 else (-1e6 if deltas[k] < 0.0 else 0.0)
        best_k = 0
        best_d = 0.0
        for k in range(1, k_c):
            if deltas[k] >= float(delta_min_4p) and t_stats[k] >= float(t_min_4p) and deltas[k] > best_d:
                best_d = float(deltas[k])
                best_k = k

    return {
        "chosen_action": int(cand_idxs[best_k]),
        "chosen_cand_pos": int(best_k),
        "overridden": bool(best_k != 0),
        "chosen_delta": float(deltas[best_k]),
        "q_means": q_means,
        "deltas": deltas,
        "t_stats": t_stats,
    }


def select_blade_action_with_postgate(
    *,
    cand_idxs: list[int],
    g_mat: np.ndarray,
    alive_enemies: int,
    blade_key: str,
    delta_min_3p: float = 0.50,
    delta_min_4p: float = 0.30,
    t_min_4p: float = 1.60,
    use_postgate: bool = False,
    postgate_delta: float = DEFAULT_POSTGATE_DELTA,
    postgate_t_min: float = DEFAULT_POSTGATE_T_MIN,
) -> dict[str, Any]:
    """CRN paired override gate with optional high-delta PostGate ONLY on urgent 4P blades."""
    base = select_blade_action_from_g_mat(
        cand_idxs=cand_idxs,
        g_mat=g_mat,
        alive_enemies=alive_enemies,
        delta_min_3p=delta_min_3p,
        delta_min_4p=delta_min_4p,
        t_min_4p=t_min_4p,
    )
    if (
        (not use_postgate)
        or int(alive_enemies) == 1
        or int(g_mat.shape[0]) <= 1
        or str(blade_key) not in URGENT_POSTGATE_BLADE_KEYS
    ):
        return base

    deltas = base["deltas"]
    t_stats = base["t_stats"]
    best_k = 0
    best_d = 0.0
    for k in range(1, len(cand_idxs)):
        passes_std = (deltas[k] >= float(delta_min_4p)) and (t_stats[k] >= float(t_min_4p))
        passes_pg = (deltas[k] >= float(postgate_delta)) and (t_stats[k] >= float(postgate_t_min))
        if (passes_std or passes_pg) and deltas[k] > best_d:
            best_d = float(deltas[k])
            best_k = k
    return {
        "chosen_action": int(cand_idxs[best_k]),
        "chosen_cand_pos": int(best_k),
        "overridden": bool(best_k != 0),
        "chosen_delta": float(deltas[best_k]),
        "q_means": base["q_means"],
        "deltas": deltas,
        "t_stats": t_stats,
    }


# ---------------------------------------------------------------------------
# History Prefix Trimmer, Batched Padded Action Packer & Cauchy-Schwarz Bound
# ---------------------------------------------------------------------------


def trim_history_batch(history_seq: np.ndarray) -> np.ndarray:
    """Slice off leading all-zero padding columns shared across a right-aligned `[B, 128, 42]` batch.

    Always retains at least the rightmost 1 slot (`L_hist >= 1`) for NaN-proof turn-0 safety.
    """
    if history_seq.ndim != 3:
        raise ValueError(f"Expected 3D history_seq [B, L, 42], got shape {history_seq.shape}")
    if history_seq.shape[0] == 0 or history_seq.shape[1] <= 1:
        return np.ascontiguousarray(history_seq, dtype=np.float32)
    any_col = (history_seq[:, :, HIST_COL_IS_VALID_EVENT] > 0.5).any(axis=0)
    if bool(any_col.any()):
        first_valid = int(np.argmax(any_col))
        return np.ascontiguousarray(history_seq[:, first_valid:, :], dtype=np.float32)
    return np.ascontiguousarray(history_seq[:, -1:, :], dtype=np.float32)


def pack_padded_actions_batch(
    act_list: list[np.ndarray],
    syn_list: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Pack ragged per-table action matrices into contiguous `[B, N_max, 144]`, `action_mask [B, N_max]`,
    and optional `[B, N_max, 16]` action_synergy arrays."""
    bsz = len(act_list)
    n_max = max(1, max(int(a.shape[0]) for a in act_list))
    a_pad = np.zeros((bsz, n_max, ACTION_DIM), dtype=np.float32)
    mask = np.zeros((bsz, n_max), dtype=np.float32)
    syn_pad = (
        np.zeros((bsz, n_max, PARTNER_SYNERGY_DIM), dtype=np.float32)
        if syn_list is not None
        else None
    )
    for i, a in enumerate(act_list):
        na = int(a.shape[0])
        a_pad[i, :na, :] = a
        mask[i, :na] = 1.0
        if syn_pad is not None and syn_list is not None:
            syn_pad[i, :na, :] = syn_list[i]
    return a_pad, mask, syn_pad


def cauchy_max_feasible_t_stat(
    d_obs: np.ndarray | list[float],
    m_total: int,
    *,
    delta_min: float = 0.30,
    bound: float = 8.0,
) -> dict[str, float | bool]:
    """Exact global supremum of `(mean(d, x), paired_t(d, x))` over remaining `r = M - m` bounded worlds."""
    arr = np.asarray(d_obs, dtype=np.float64).reshape(-1)
    m = int(arr.size)
    M = int(m_total)
    if m <= 0 or M <= 1:
        return {
            "mean_feasible": True,
            "max_possible_mean": float(bound),
            "sup_t_stat": 1e6,
            "u_star": float(bound),
        }

    r = M - m
    s1 = float(arr.sum())
    d_bar_obs = s1 / float(m)
    ssd_obs = float(np.sum((arr - d_bar_obs) ** 2))
    s2 = float(np.sum(arr * arr))

    if r <= 0:
        mean_all = s1 / float(M)
        if ssd_obs <= 1e-18:
            t_val = 1e6 if mean_all > 0.0 else (-1e6 if mean_all < 0.0 else 0.0)
        else:
            se = math.sqrt(ssd_obs / float(M * (M - 1)))
            t_val = mean_all / se
        return {
            "mean_feasible": bool(mean_all >= float(delta_min) - 1e-9),
            "max_possible_mean": mean_all,
            "sup_t_stat": t_val,
            "u_star": d_bar_obs,
        }

    max_possible_mean = (s1 + float(r) * float(bound)) / float(M)
    if max_possible_mean < float(delta_min) - 1e-9:
        return {
            "mean_feasible": False,
            "max_possible_mean": max_possible_mean,
            "sup_t_stat": -1e6,
            "u_star": float(bound),
        }

    u_req = (float(M) * float(delta_min) - s1) / float(r)
    u_lo = max(-float(bound), u_req)
    u_hi = float(bound)

    cand_u = [u_lo, u_hi]
    if s1 > 1e-12:
        u_crit = s2 / s1
        if u_lo < u_crit < u_hi:
            cand_u.append(u_crit)

    best_t = -1e9
    best_u = u_hi
    scale_fac = float(m * r) / float(M)
    denom_div = float(M * (M - 1))
    for u in cand_u:
        mean_u = (s1 + float(r) * u) / float(M)
        ssd_min = max(0.0, ssd_obs + scale_fac * ((u - d_bar_obs) ** 2))
        if ssd_min <= 1e-18:
            t_u = 1e6 if mean_u > 0.0 else (-1e6 if mean_u < 0.0 else 0.0)
        else:
            t_u = mean_u / math.sqrt(ssd_min / denom_div)
        if t_u > best_t:
            best_t = t_u
            best_u = u

    return {
        "mean_feasible": True,
        "max_possible_mean": max_possible_mean,
        "sup_t_stat": float(best_t),
        "u_star": float(best_u),
    }


def cauchy_can_candidate_still_pass(
    d_obs: np.ndarray | list[float],
    m_total: int,
    *,
    delta_min: float = 0.30,
    t_min: float = 1.60,
    bound: float = 8.0,
    eps: float = 1e-6,
) -> tuple[bool, float, float]:
    """Return `(can_still_pass, max_possible_mean, sup_t_stat)` with provably 0.00% false pruning."""
    info = cauchy_max_feasible_t_stat(d_obs, m_total, delta_min=delta_min, bound=bound)
    if not bool(info["mean_feasible"]):
        return False, float(info["max_possible_mean"]), float(info["sup_t_stat"])
    sup_t = float(info["sup_t_stat"])
    can_pass = sup_t >= float(t_min) - float(eps)
    return can_pass, float(info["max_possible_mean"]), sup_t


# ---------------------------------------------------------------------------
# Realistic Wave Startup Micro-Benchmark Tensors (Batch=8, N_max=24, L_hist=48)
# ---------------------------------------------------------------------------


def make_startup_bench_tensors(
    *,
    batch_size: int = 8,
    n_act: int = 24,
    hist_len: int = 48,
) -> dict[str, np.ndarray]:
    """Build realistic Wave-2 micro-rollout benchmark tensors (`Batch=8, N_max=24, L_hist=48`)."""
    bsz = max(1, int(batch_size))
    na = max(1, int(n_act))
    lh = max(1, min(int(hist_len), HISTORY_LEN))
    rng = np.random.default_rng(20261217)

    s = np.zeros((bsz, STATE_DIM), dtype=np.float32)
    s[:, :54] = rng.choice([0.0, 0.5, 1.0], size=(bsz, 54), p=[0.7, 0.25, 0.05]).astype(np.float32)
    s[:, 108:162] = np.clip(1.0 - s[:, :54], 0.0, 1.0)
    s[:, 162:216] = s[:, 108:162]
    s[:, 490] = 1.0
    s[:, 466:470] = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)

    h = np.zeros((bsz, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    h[:, -lh:, :37] = rng.normal(0.0, 0.15, size=(bsz, lh, 37)).astype(np.float32)
    h[:, -lh:, HIST_COL_IS_VALID_EVENT] = 1.0

    a = np.zeros((bsz, na, ACTION_DIM), dtype=np.float32)
    ks = rng.integers(0, 11, size=(bsz, na))
    rs = rng.integers(0, 15, size=(bsz, na))
    for bi in range(bsz):
        a[bi, np.arange(na), 54 + ks[bi]] = 1.0
        a[bi, np.arange(na), 65 + rs[bi]] = 1.0
    a[:, :, 85] = (ks == 0).astype(np.float32)
    a[:, :, 86] = np.isin(ks, [8, 9, 10]).astype(np.float32)

    m = np.ones((bsz, na), dtype=np.float32)
    ps = np.zeros((bsz, PARTNER_STATE_DIM), dtype=np.float32)
    ps[:, 131] = 1.0
    pb = np.zeros((bsz, PARTNER_BELIEF_GT_DIM), dtype=np.float32)
    sy = np.zeros((bsz, na, PARTNER_SYNERGY_DIM), dtype=np.float32)
    return {
        "state_vec": np.ascontiguousarray(s),
        "history_seq_full": np.ascontiguousarray(h),
        "history_seq_trim": trim_history_batch(h),
        "flat_actions": np.ascontiguousarray(a),
        "action_mask": np.ascontiguousarray(m),
        "partner_state": np.ascontiguousarray(ps),
        "partner_belief_gt": np.ascontiguousarray(pb),
        "action_synergy": np.ascontiguousarray(sy),
    }


# ---------------------------------------------------------------------------
# Mid-Game Exact C++ FastTable Reconstruction & Canonical Action Mapping
# ---------------------------------------------------------------------------


def canonical_actions_to_meta(canonical_actions: Sequence[CanonicalAction]) -> np.ndarray:
    """Build `[N, 3] uint8` action metadata `(kind_idx, rank_idx, n_cards)` matching C++ `legal_actions_arrays()[0]`."""
    n_act = len(canonical_actions)
    meta = np.empty((n_act, 3), dtype=np.uint8)
    for i, act in enumerate(canonical_actions):
        meta[i, 0] = ACTION_KIND_TO_IDX[act.kind]
        meta[i, 1] = ALL_RANK_TO_IDX[act.rank]
        meta[i, 2] = len(act.cards)
    return meta


def _expand_54_to_card_ids(vec_54: np.ndarray) -> list[int]:
    out: list[int] = []
    for cid in range(CARD_DIM):
        cnt = int(vec_54[cid])
        if cnt > 0:
            out.extend([cid] * cnt)
    return out


def _extract_event_abs_seat_cw(ev: dict[str, Any], my_seat: int) -> int:
    if "player" in ev:
        return int(ev["player"])
    if "seat" in ev:
        return int(ev["seat"])
    if "rel_seat" in ev:
        return (int(my_seat) + int(ev["rel_seat"])) % 4
    raise ValueError("history event missing player/seat/rel_seat")


def _parse_played_abs_4x54(
    played_by_rel_seat: np.ndarray | Sequence[Any],
    *,
    my_seat: int,
    played_by_self: Sequence[str] | np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Return `(played_abs_4x54_int16, has_self_row)` in absolute DanKS CW seat order."""
    played_abs = np.zeros((4, CARD_DIM), dtype=np.int16)
    has_self = False

    def _to_vec(raw: Any) -> np.ndarray:
        if isinstance(raw, np.ndarray):
            if raw.shape != (CARD_DIM,):
                raise ValueError(f"bad played card vec shape: {raw.shape}")
            return np.rint(raw).astype(np.int16)
        v = np.zeros(CARD_DIM, dtype=np.int16)
        for c in raw:
            idx = CARD_TO_IDX.get(c)
            if idx is None:
                idx = CARD_TO_IDX[normalize_card(c)]
            v[idx] += 1
        return v

    if isinstance(played_by_rel_seat, np.ndarray):
        if played_by_rel_seat.shape == (4, CARD_DIM):
            rel = np.rint(played_by_rel_seat).astype(np.int16)
            for off in range(4):
                played_abs[(my_seat + off) % 4] = rel[off]
            has_self = True
        elif played_by_rel_seat.shape == (3, CARD_DIM):
            rel = np.rint(played_by_rel_seat).astype(np.int16)
            for idx, off in enumerate((1, 2, 3)):
                played_abs[(my_seat + off) % 4] = rel[idx]
            if played_by_self is not None:
                played_abs[my_seat] = _to_vec(played_by_self)
                has_self = True
        else:
            raise ValueError(f"unsupported played_by_rel_seat shape: {played_by_rel_seat.shape}")
    else:
        rows = list(played_by_rel_seat)
        if len(rows) == 4:
            for off in range(4):
                played_abs[(my_seat + off) % 4] = _to_vec(rows[off])
            has_self = True
        elif len(rows) == 3:
            for idx, off in enumerate((1, 2, 3)):
                played_abs[(my_seat + off) % 4] = _to_vec(rows[idx])
            if played_by_self is not None:
                played_abs[my_seat] = _to_vec(played_by_self)
                has_self = True
        else:
            raise ValueError(f"unsupported played_by_rel_seat len: {len(rows)}")
    return played_abs, has_self


def _card_shadows_played(cid: int, played_54: np.ndarray, w_idx: int) -> bool:
    """Return True if holding `cid` shadows a higher-suit same-rank card in `played_54`."""
    if cid >= 52 or cid == w_idx:
        return False
    suit = cid // 13
    rk = cid % 13
    for hi_suit in range(suit + 1, 4):
        if int(played_54[hi_suit * 13 + rk]) > 0:
            return True
    return False


def _split_unknown_enemy_pool(
    u_pool_54: np.ndarray,
    *,
    rem_e1: int,
    rem_e2: int,
    e1_played_54: np.ndarray,
    e2_played_54: np.ndarray,
    w_idx: int,
) -> tuple[list[int], list[int]]:
    """Suit-shadow-aware initial split of unknown enemy pool `U` into `(dummy_e1_rem, dummy_e2_rem)`."""
    prefer_e1: list[int] = []
    neutral: list[int] = []
    both_shadow: list[int] = []
    prefer_e2: list[int] = []
    for cid in _expand_54_to_card_ids(u_pool_54):
        se1 = _card_shadows_played(cid, e1_played_54, w_idx)
        se2 = _card_shadows_played(cid, e2_played_54, w_idx)
        if se2 and not se1:
            prefer_e1.append(cid)
        elif se1 and not se2:
            prefer_e2.append(cid)
        elif se1 and se2:
            both_shadow.append(cid)
        else:
            neutral.append(cid)
    ordered = prefer_e1 + neutral + both_shadow + prefer_e2
    return list(ordered[:rem_e1]), list(ordered[rem_e1 : rem_e1 + rem_e2])


def _set_reconstruct_diag(
    diag_out: dict[str, Any] | None,
    *,
    ok: bool,
    fail_code: str,
    replay_mode: str = "",
) -> None:
    if diag_out is not None:
        diag_out["ok"] = bool(ok)
        diag_out["fail_code"] = str(fail_code)
        if replay_mode:
            diag_out["replay_mode"] = str(replay_mode)


def reconstruct_midgame_fast_table(
    *,
    fast_table_cls: Any,
    my_seat: int,
    level: str,
    my_hand_54: np.ndarray,
    partner_hand_54: np.ndarray,
    public_counts_rel: Sequence[int],
    played_by_rel_seat: np.ndarray | Sequence[Any],
    history_events: Sequence[dict[str, Any]],
    current_kind: str | None,
    current_rank: str | None,
    current_size: int,
    local_first_seat: int | None = None,
    played_by_self: Sequence[str] | np.ndarray | None = None,
    max_steps: int = 512,
    diag_out: dict[str, Any] | None = None,
) -> Any | None:
    """Reconstruct an exact mid-game C++ ``FastTable`` via 108-card conservation + history replay.

    When ``FastTable.step_explicit_cards`` is available (native L0 exact-replay path), replays
    the exact physical cards recorded in ``history_events`` in a single pass without canonical
    suit drift, then calls ``refresh_legal_actions()`` once at the decision point. Falls back
    to the legacy canonical-action swap loop if an older ``FastTable`` binary lacks
    ``step_explicit_cards``.

    Immediately afterwards, ``sample_consistent_2enemy_world(my_seat, det_seed)`` resamples
    and overwrites both enemy hands from the exact unseen enemy pool (zero information leak).
    Returns ``None`` on any conservation, history, or action-replay discrepancy so callers
    can safely fall back to 15ms ``M20`` Top-1 (populating bounded secret-free ``diag_out``
    when provided).
    """
    try:
        seat = int(my_seat)
        if not (0 <= seat <= 3) or len(public_counts_rel) != 4:
            _set_reconstruct_diag(diag_out, ok=False, fail_code="invalid_inputs")
            return None
        lvl_str = normalize_level(level)
        lvl_idx = level_to_idx(lvl_str)
        w_idx = wild_card_idx(lvl_idx)

        s_my = seat
        s_e1 = (seat + 1) % 4
        s_part = (seat + 2) % 4
        s_e2 = (seat + 3) % 4

        my_54 = np.rint(my_hand_54).astype(np.int16)
        part_54 = np.rint(partner_hand_54).astype(np.int16)
        if my_54.shape != (CARD_DIM,) or part_54.shape != (CARD_DIM,):
            _set_reconstruct_diag(diag_out, ok=False, fail_code="invalid_inputs")
            return None
        if int(my_54.min()) < 0 or int(part_54.min()) < 0:
            _set_reconstruct_diag(diag_out, ok=False, fail_code="invalid_inputs")
            return None

        played_abs, has_self = _parse_played_abs_4x54(
            played_by_rel_seat, my_seat=seat, played_by_self=played_by_self
        )
        if int(played_abs.min()) < 0:
            _set_reconstruct_diag(diag_out, ok=False, fail_code="invalid_inputs")
            return None

        # Pre-parse all history events and verify history played totals match played_abs
        parsed_events: list[tuple[int, int, int, tuple[int, ...]]] = []
        hist_played_abs = np.zeros((4, CARD_DIM), dtype=np.int16)
        for ev in history_events:
            actor_cw = _extract_event_abs_seat_cw(ev, seat)
            if not (0 <= actor_cw <= 3):
                _set_reconstruct_diag(diag_out, ok=False, fail_code="history_parse_error")
                return None
            raw_k = ev["combo_name"] if "combo_name" in ev else ev.get("kind")
            kind_str = normalize_kind(raw_k)
            kind_idx = ACTION_KIND_TO_IDX[kind_str]
            if kind_idx == KIND_PASS_IDX:
                parsed_events.append((actor_cw, KIND_PASS_IDX, PASS_RANK_IDX, ()))
                continue
            raw_cards = ev.get("cards") or ()
            if not raw_cards:
                _set_reconstruct_diag(diag_out, ok=False, fail_code="history_parse_error")
                return None
            card_labels = [normalize_card(str(c)) for c in raw_cards]
            card_ids = tuple(sorted(CARD_TO_IDX[c] for c in card_labels))
            for cid in card_ids:
                hist_played_abs[actor_cw, cid] += 1
            raw_rk = ev.get("rank")
            if is_missing_rank(raw_rk):
                rk_str = infer_action_rank(kind_str, card_labels, lvl_str)
            else:
                rk_str = normalize_rank(raw_rk)
            rank_idx = ALL_RANK_TO_IDX[rk_str]
            parsed_events.append((actor_cw, kind_idx, rank_idx, card_ids))

        if has_self:
            if not np.array_equal(played_abs, hist_played_abs):
                _set_reconstruct_diag(diag_out, ok=False, fail_code="played_history_mismatch")
                return None
        else:
            for s_chk in (s_e1, s_part, s_e2):
                if not np.array_equal(played_abs[s_chk], hist_played_abs[s_chk]):
                    _set_reconstruct_diag(diag_out, ok=False, fail_code="played_history_mismatch")
                    return None
            played_abs[s_my] = hist_played_abs[s_my]

        # 108-card conservation: my_init, partner_init, and unknown enemy pool U
        my_init = my_54 + played_abs[s_my]
        part_init = part_54 + played_abs[s_part]
        if (
            int(my_init.sum()) != 27
            or int(part_init.sum()) != 27
            or int(my_init.max()) > 2
            or int(part_init.max()) > 2
        ):
            _set_reconstruct_diag(diag_out, ok=False, fail_code="conservation_mismatch")
            return None

        rem_my = int(public_counts_rel[0])
        rem_e1 = int(public_counts_rel[1])
        rem_part = int(public_counts_rel[2])
        rem_e2 = int(public_counts_rel[3])
        if (
            rem_my != int(my_54.sum())
            or rem_part != int(part_54.sum())
            or rem_e1 + int(played_abs[s_e1].sum()) != 27
            or rem_e2 + int(played_abs[s_e2].sum()) != 27
        ):
            _set_reconstruct_diag(diag_out, ok=False, fail_code="conservation_mismatch")
            return None

        u_pool = 2 - (my_init + part_init + played_abs[s_e1] + played_abs[s_e2])
        if int(u_pool.min()) < 0 or int(u_pool.max()) > 2 or int(u_pool.sum()) != rem_e1 + rem_e2:
            _set_reconstruct_diag(diag_out, ok=False, fail_code="conservation_mismatch")
            return None

        dummy_e1_rem, dummy_e2_rem = _split_unknown_enemy_pool(
            u_pool,
            rem_e1=rem_e1,
            rem_e2=rem_e2,
            e1_played_54=played_abs[s_e1],
            e2_played_54=played_abs[s_e2],
            w_idx=w_idx,
        )
        my_init_ids = _expand_54_to_card_ids(my_init)
        part_init_ids = _expand_54_to_card_ids(part_init)
        e1_played_ids = _expand_54_to_card_ids(played_abs[s_e1])
        e2_played_ids = _expand_54_to_card_ids(played_abs[s_e2])
        if not (
            len(my_init_ids) == 27
            and len(part_init_ids) == 27
            and len(e1_played_ids) + len(dummy_e1_rem) == 27
            and len(e2_played_ids) + len(dummy_e2_rem) == 27
        ):
            _set_reconstruct_diag(diag_out, ok=False, fail_code="conservation_mismatch")
            return None

        if parsed_events:
            first_actor_cw = parsed_events[0][0]
            if local_first_seat is not None and int(local_first_seat) != first_actor_cw:
                _set_reconstruct_diag(diag_out, ok=False, fail_code="first_seat_mismatch")
                return None
        else:
            first_actor_cw = int(local_first_seat) if local_first_seat is not None else seat

        exp_abs_counts = [0, 0, 0, 0]
        for off in range(4):
            exp_abs_counts[(seat + off) % 4] = int(public_counts_rel[off])
        exp_abs_tuple = tuple(exp_abs_counts)
        norm_ck = normalize_kind(current_kind)
        is_free = (norm_ck == "PASS") or (int(current_size or 0) <= 0)
        exp_trick_kind = ACTION_KIND_TO_IDX[norm_ck] if not is_free else KIND_PASS_IDX

        cap_steps = max(int(max_steps), len(parsed_events) + 128)
        dealt_4x27 = np.empty((4, 27), dtype=np.uint8)
        dealt_4x27[s_my] = my_init_ids
        dealt_4x27[s_part] = part_init_ids

        def _maybe_record_pass_raw(
            tbl_obj: Any,
            kind_idx_step: int,
            out_list: list[tuple[int, int, int, int, int, int, int]],
        ) -> None:
            if kind_idx_step != KIND_PASS_IDX:
                return
            fl_now = (
                bool(tbl_obj.is_free_lead)
                or int(tbl_obj.trick_kind) == 0
                or int(tbl_obj.trick_size) == 0
            )
            if fl_now:
                return
            gp = int(tbl_obj.trick_greater_pos)
            if gp >= 0:
                st_now = int(tbl_obj.current_seat)
                pc_now = tbl_obj.public_counts
                out_list.append(
                    (
                        st_now,
                        int(tbl_obj.trick_kind),
                        int(tbl_obj.trick_rank),
                        int(tbl_obj.trick_size),
                        gp,
                        int(pc_now[gp]),
                        int(pc_now[st_now]),
                    )
                )

        def _verify_post_invariants(
            tbl_obj: Any,
            replay_mode: str,
            recorded_pass_events: list[tuple[int, int, int, int, int, int, int]],
        ) -> Any | None:
            if tbl_obj.done or int(tbl_obj.current_seat) != seat:
                _set_reconstruct_diag(
                    diag_out, ok=False, fail_code="post_done_or_seat_mismatch", replay_mode=replay_mode
                )
                return None
            if tuple(int(x) for x in tbl_obj.public_counts) != exp_abs_tuple:
                _set_reconstruct_diag(
                    diag_out, ok=False, fail_code="post_counts_mismatch", replay_mode=replay_mode
                )
                return None
            if bool(tbl_obj.is_free_lead) != is_free:
                _set_reconstruct_diag(
                    diag_out, ok=False, fail_code="post_trick_mismatch", replay_mode=replay_mode
                )
                return None
            if not is_free:
                if int(tbl_obj.trick_kind) != exp_trick_kind or int(tbl_obj.trick_size) != int(current_size):
                    _set_reconstruct_diag(
                        diag_out, ok=False, fail_code="post_trick_mismatch", replay_mode=replay_mode
                    )
                    return None
            hands_now = np.asarray(tbl_obj.hands_54(), dtype=np.int16)
            if not (np.array_equal(hands_now[s_my], my_54) and np.array_equal(hands_now[s_part], part_54)):
                _set_reconstruct_diag(
                    diag_out, ok=False, fail_code="post_hands_mismatch", replay_mode=replay_mode
                )
                return None
            played_now = np.asarray(tbl_obj.played_by_seat(), dtype=np.int16)
            if not np.array_equal(played_now, played_abs):
                _set_reconstruct_diag(
                    diag_out, ok=False, fail_code="post_played_mismatch", replay_mode=replay_mode
                )
                return None
            _set_reconstruct_diag(diag_out, ok=True, fail_code="", replay_mode=replay_mode)
            if diag_out is not None:
                diag_out["history_steps"] = [
                    (int(k_i), int(r_i), [int(c) for c in cids])
                    for (_ac, k_i, r_i, cids) in parsed_events
                ]
                diag_out["pass_events_raw"] = list(recorded_pass_events)
            return tbl_obj

        # Preferred L0 exact physical-card replay path (zero suit drift, single pass)
        probe_tbl = fast_table_cls(cap_steps)
        if hasattr(probe_tbl, "step_explicit_cards") and hasattr(probe_tbl, "refresh_legal_actions"):
            dealt_4x27[s_e1] = e1_played_ids + dummy_e1_rem
            dealt_4x27[s_e2] = e2_played_ids + dummy_e2_rem
            probe_tbl.reset_from_hands(int(lvl_idx), int(first_actor_cw), dealt_4x27, 0)
            explicit_pass_events: list[tuple[int, int, int, int, int, int, int]] = []
            for actor_cw, kind_idx, rank_idx, card_ids in parsed_events:
                if probe_tbl.done or int(probe_tbl.current_seat) != actor_cw:
                    _set_reconstruct_diag(
                        diag_out, ok=False, fail_code="seat_desync", replay_mode="explicit_cards"
                    )
                    return None
                _maybe_record_pass_raw(probe_tbl, kind_idx, explicit_pass_events)
                try:
                    probe_tbl.step_explicit_cards(kind_idx, rank_idx, card_ids, False)
                except Exception:
                    _set_reconstruct_diag(
                        diag_out, ok=False, fail_code="explicit_step_error", replay_mode="explicit_cards"
                    )
                    return None
            if parsed_events:
                probe_tbl.refresh_legal_actions()
            return _verify_post_invariants(probe_tbl, "explicit_cards", explicit_pass_events)

        # Legacy fallback when an older native binary or test stub lacks step_explicit_cards
        locked_e1: set[int] = set()
        locked_e2: set[int] = set()
        for attempt in range(12):
            dealt_4x27[s_e1] = e1_played_ids + dummy_e1_rem
            dealt_4x27[s_e2] = e2_played_ids + dummy_e2_rem

            tbl = probe_tbl if attempt == 0 else fast_table_cls(cap_steps)
            tbl.reset_from_hands(int(lvl_idx), int(first_actor_cw), dealt_4x27, 0)

            conflict: tuple[int, tuple[int, ...], list[tuple[int, ...]]] | None = None
            attempt_pass_events: list[tuple[int, int, int, int, int, int, int]] = []
            for actor_cw, kind_idx, rank_idx, card_ids in parsed_events:
                if tbl.done or int(tbl.current_seat) != actor_cw:
                    _set_reconstruct_diag(
                        diag_out, ok=False, fail_code="seat_desync", replay_mode="canonical_fallback"
                    )
                    return None
                meta, cards_flat, card_offs = tbl.legal_actions_arrays()
                n_legal = int(meta.shape[0])
                matched_idx: int | None = None
                same_kr_cands: list[tuple[int, ...]] = []
                if kind_idx == KIND_PASS_IDX:
                    for i in range(n_legal):
                        if int(meta[i, 0]) == KIND_PASS_IDX:
                            matched_idx = i
                            break
                else:
                    n_cards = len(card_ids)
                    cards_only_matches: list[int] = []
                    for i in range(n_legal):
                        if int(meta[i, 0]) != kind_idx or int(meta[i, 2]) != n_cards:
                            continue
                        lo = int(card_offs[i])
                        hi = int(card_offs[i + 1])
                        cand_ids = tuple(sorted(int(cards_flat[j]) for j in range(lo, hi)))
                        if cand_ids == card_ids:
                            if int(meta[i, 1]) == rank_idx:
                                matched_idx = i
                                break
                            cards_only_matches.append(i)
                        elif int(meta[i, 1]) == rank_idx:
                            same_kr_cands.append(cand_ids)
                    if matched_idx is None and len(cards_only_matches) == 1:
                        matched_idx = cards_only_matches[0]
                if matched_idx is None:
                    conflict = (actor_cw, card_ids, same_kr_cands)
                    break
                _maybe_record_pass_raw(tbl, kind_idx, attempt_pass_events)
                tbl.step(matched_idx)

            if conflict is None:
                return _verify_post_invariants(tbl, "canonical_fallback", attempt_pass_events)

            # Conflict-driven enemy dummy-card swap
            c_actor, c_card_ids, c_same_kr = conflict
            if c_actor not in (s_e1, s_e2) or not c_same_kr or not dummy_e1_rem or not dummy_e2_rem:
                _set_reconstruct_diag(
                    diag_out, ok=False, fail_code="canonical_conflict", replay_mode="canonical_fallback"
                )
                return None
            src = dummy_e1_rem if c_actor == s_e1 else dummy_e2_rem
            dst = dummy_e2_rem if c_actor == s_e1 else dummy_e1_rem
            src_locked = locked_e1 if c_actor == s_e1 else locked_e2
            dst_locked = locked_e2 if c_actor == s_e1 else locked_e1
            src_pl = played_abs[c_actor]
            c_set = set(c_card_ids)

            blockers = [c for cc in c_same_kr for c in cc if c not in c_set and c in src]
            swapped = False
            if blockers:
                for blk in blockers:
                    if blk not in src:
                        continue
                    idx_src = src.index(blk)
                    cand_dst = [
                        j
                        for j, dc in enumerate(dst)
                        if dc != blk and dc not in dst_locked and not _card_shadows_played(dc, src_pl, w_idx)
                    ]
                    if not cand_dst:
                        cand_dst = [j for j, dc in enumerate(dst) if dc != blk and dc not in dst_locked]
                    if not cand_dst:
                        continue
                    j = cand_dst[0]
                    dst_locked.add(blk)
                    src[idx_src], dst[j] = dst[j], src[idx_src]
                    swapped = True
            else:
                # Extra card lives in actor's played pile -> pull a same-suit or wild card from dst
                # to restore StraightFlush protection on that suit.
                extra_suits = {c // 13 for cc in c_same_kr for c in cc if c not in c_set and c < 52}
                cand_dst = [
                    j
                    for j, dc in enumerate(dst)
                    if dc not in dst_locked and (dc == w_idx or (dc < 52 and (dc // 13) in extra_suits))
                ]
                cand_src = [
                    i
                    for i, sc in enumerate(src)
                    if sc not in src_locked and not (sc == w_idx or (sc < 52 and (sc // 13) in extra_suits))
                ]
                if cand_dst and cand_src:
                    i0, j0 = cand_src[0], cand_dst[0]
                    src_locked.add(dst[j0])
                    src[i0], dst[j0] = dst[j0], src[i0]
                    swapped = True

            if not swapped:
                _set_reconstruct_diag(
                    diag_out, ok=False, fail_code="canonical_conflict", replay_mode="canonical_fallback"
                )
                return None

        _set_reconstruct_diag(
            diag_out, ok=False, fail_code="canonical_conflict", replay_mode="canonical_fallback"
        )
        return None
    except Exception:
        _set_reconstruct_diag(diag_out, ok=False, fail_code="exception")
        return None


def map_fast_table_action_to_canonical_idx(
    tbl: Any,
    tbl_action_idx: int,
    canonical_actions: Sequence[CanonicalAction],
) -> int | None:
    """Map a C++ ``FastTable`` legal action index back to ``canonical_actions`` via ``(kind, rank, Counter(cards))``."""
    meta, cards_flat, card_offs = tbl.legal_actions_arrays()
    idx = int(tbl_action_idx)
    if idx < 0 or idx >= int(meta.shape[0]):
        return None
    kind_str = ACTION_KINDS[int(meta[idx, 0])]
    rank_str = ALL_RANKS[int(meta[idx, 1])]
    lo = int(card_offs[idx])
    hi = int(card_offs[idx + 1])
    target_counter = Counter(IDX_TO_CARD[int(cards_flat[j])] for j in range(lo, hi))

    fallback_matches: list[int] = []
    for ci, act in enumerate(canonical_actions):
        if act.kind != kind_str:
            continue
        if Counter(act.cards) != target_counter:
            continue
        if act.rank == rank_str:
            return ci
        fallback_matches.append(ci)
    if len(fallback_matches) == 1:
        return fallback_matches[0]
    return None


def align_fast_table_to_canonical(
    tbl: Any,
    canonical_actions: Sequence[CanonicalAction],
) -> list[int] | None:
    """Return ``perm`` (`perm[tbl_idx] == canon_idx`) iff ``tbl`` and ``canonical_actions`` are a 1-to-1 bijection."""
    n_tbl = int(tbl.num_legal_actions)
    if n_tbl != len(canonical_actions):
        return None
    meta, cards_flat, card_offs = tbl.legal_actions_arrays()
    by_exact: dict[tuple[str, str, tuple[str, ...]], int] = {}
    by_kind_cards: dict[tuple[str, tuple[str, ...]], list[int]] = {}
    for ci, act in enumerate(canonical_actions):
        sorted_c = tuple(sorted(act.cards))
        by_exact[(act.kind, act.rank, sorted_c)] = ci
        by_kind_cards.setdefault((act.kind, sorted_c), []).append(ci)

    perm: list[int] = []
    used: set[int] = set()
    for ti in range(n_tbl):
        k_str = ACTION_KINDS[int(meta[ti, 0])]
        r_str = ALL_RANKS[int(meta[ti, 1])]
        lo = int(card_offs[ti])
        hi = int(card_offs[ti + 1])
        sorted_c = tuple(sorted(IDX_TO_CARD[int(cards_flat[j])] for j in range(lo, hi)))
        ci = by_exact.get((k_str, r_str, sorted_c))
        if ci is None:
            cands = by_kind_cards.get((k_str, sorted_c))
            if cands and len(cands) == 1:
                ci = cands[0]
        if ci is None or ci in used:
            return None
        used.add(ci)
        perm.append(ci)
    return perm


# ---------------------------------------------------------------------------
# Wave-2 Batched Padded + History-Trimmed + Cauchy-Pruned ORT Rollout Engine
# ---------------------------------------------------------------------------


def run_ort_batched_wave_rollouts(
    *,
    tables: list[Any],
    actor_seats: list[int],
    sess_shared_batched: Any,
    sess_enemy_batched: Any,
    t0: float,
    hard_fuse_ms: float | None,
) -> tuple[np.ndarray, bool, int, int]:
    """Advance ALL active rollout tables in one wave concurrently via batched padded + history-trimmed ORT.

    Returns ``(g_out, fuse_tripped, ort_calls, ort_table_evals)``.
    Works identically with CPU ORT or CUDA ORT InferenceSessions.
    """
    n_tot = len(tables)
    g_out = np.zeros((n_tot,), dtype=np.float32)
    if n_tot == 0:
        return g_out, False, 0, 0

    ort_calls = 0
    ort_table_evals = 0
    done_flags = [False] * n_tot

    s_buf = np.empty((n_tot, STATE_DIM), dtype=np.float32)
    h_buf = np.empty((n_tot, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    ps_buf = np.empty((n_tot, PARTNER_STATE_DIM), dtype=np.float32)
    pb_buf = np.empty((n_tot, PARTNER_BELIEF_GT_DIM), dtype=np.float32)

    def _step_group(items: list[tuple[int, int]], is_shared: bool) -> None:
        nonlocal ort_calls, ort_table_evals
        bsz = len(items)
        act_list: list[np.ndarray] = []
        syn_list: list[np.ndarray] | None = [] if is_shared else None
        for bi, (ti, cs) in enumerate(items):
            tb = tables[ti]
            na = int(tb.num_legal_actions)
            ar = np.empty((na, ACTION_DIM), dtype=np.float32)
            tb.encode_public_state_into(cs, s_buf[bi], h_buf[bi])
            tb.encode_actions_into(cs, ar)
            act_list.append(ar)
            if is_shared and syn_list is not None:
                syr = np.empty((na, PARTNER_SYNERGY_DIM), dtype=np.float32)
                tb.encode_shared_partner_into(cs, ps_buf[bi], pb_buf[bi], syr)
                syn_list.append(syr)

        h_trim = trim_history_batch(h_buf[:bsz])
        a_pad, a_mask, syn_pad = pack_padded_actions_batch(act_list, syn_list)
        if is_shared:
            assert syn_pad is not None
            l_mat, _ = sess_shared_batched.run(
                ["logits", "v_pub"],
                {
                    "state_vec": np.ascontiguousarray(s_buf[:bsz]),
                    "history_seq": h_trim,
                    "flat_actions": a_pad,
                    "action_mask": a_mask,
                    "partner_state": np.ascontiguousarray(ps_buf[:bsz]),
                    "partner_belief_gt": np.ascontiguousarray(pb_buf[:bsz]),
                    "action_synergy": syn_pad,
                },
            )
        else:
            l_mat, _ = sess_enemy_batched.run(
                ["logits", "v_pub"],
                {
                    "state_vec": np.ascontiguousarray(s_buf[:bsz]),
                    "history_seq": h_trim,
                    "flat_actions": a_pad,
                    "action_mask": a_mask,
                },
            )
        ort_calls += 1
        ort_table_evals += bsz
        for bi, (ti, _) in enumerate(items):
            na = int(act_list[bi].shape[0])
            chosen = int(np.argmax(l_mat[bi, :na]))
            tables[ti].step(chosen)

    while True:
        our_items: list[tuple[int, int]] = []
        opp_items: list[tuple[int, int]] = []
        any_alive = False
        for ti in range(n_tot):
            if done_flags[ti]:
                continue
            tb = tables[ti]
            while (not tb.done) and int(tb.num_legal_actions) == 1:
                tb.step(0)
            if tb.done:
                g_out[ti] = actor_signed_g([int(x) for x in tb.finish_order], int(actor_seats[ti]))
                done_flags[ti] = True
                continue
            any_alive = True
            cs = int(tb.current_seat)
            a_seat = int(actor_seats[ti])
            if cs == a_seat or cs == ((a_seat + 2) % 4):
                our_items.append((ti, cs))
            else:
                opp_items.append((ti, cs))

        if not any_alive:
            return g_out, False, ort_calls, ort_table_evals

        if hard_fuse_ms is not None and (time.perf_counter() - t0) * 1000.0 >= float(hard_fuse_ms):
            return g_out, True, ort_calls, ort_table_evals

        if our_items:
            _step_group(our_items, is_shared=True)
            if hard_fuse_ms is not None and (time.perf_counter() - t0) * 1000.0 >= float(hard_fuse_ms):
                return g_out, True, ort_calls, ort_table_evals
        if opp_items:
            _step_group(opp_items, is_shared=False)


def run_wave_pruned_blade_decision_ort(
    *,
    tbl: Any,
    seat: int,
    arm_name: str,
    deal_seed: int,
    mirror_id: int,
    sess_shared_batched: Any,
    sess_enemy_batched: Any,
    max_cands: int = 4,
    m_worlds_4p: int = 4,
    wave_size: int = 2,
    hard_fuse_ms: float | None = DEFAULT_HARD_FUSE_MS,
    delta_min_3p: float = 0.50,
    delta_min_4p: float = 0.30,
    t_min_4p: float = 1.60,
    t0_override: float | None = None,
    precomputed_step0: dict[str, Any] | None = None,
    sess_belief: Any | None = None,
    belief_meta: dict[str, Any] | None = None,
    native_mod: Any | None = None,
    history_steps: list[tuple[int, int, list[int]]] | None = None,
    use_postgate: bool = False,
    postgate_delta: float = DEFAULT_POSTGATE_DELTA,
    postgate_t_min: float = DEFAULT_POSTGATE_T_MIN,
) -> dict[str, Any]:
    """100% Mathematically Lossless Wave-2 Batched + HistoryTrim + Cauchy-Pruned ORT decision."""
    t0 = time.perf_counter() if t0_override is None else float(t0_override)
    n_act = int(tbl.num_legal_actions)
    if n_act <= 1:
        return {
            "chosen_action": 0,
            "triggered": False,
            "overridden": False,
            "blade": None,
            "cands": [0],
            "m_eff": 0,
            "m_completed": 0,
            "rollouts": 0,
            "ort_calls": 0,
            "ort_table_evals": 0,
            "fuse_tripped": False,
            "pruned_candidates": [],
            "early_stopped_all_pruned": False,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    ort_calls = 0
    ort_table_evals = 0
    if precomputed_step0 is not None:
        l_m20 = np.asarray(precomputed_step0["logits"], dtype=np.float32)
        v_pub_val = float(precomputed_step0["v_pub"])
        a = precomputed_step0["a_arr"]
        sy = precomputed_step0["syn_arr"]
        meta = precomputed_step0["action_meta"]
    else:
        s = np.empty((1, STATE_DIM), dtype=np.float32)
        h = np.empty((1, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
        a = np.empty((n_act, ACTION_DIM), dtype=np.float32)
        ps = np.empty((1, PARTNER_STATE_DIM), dtype=np.float32)
        pb = np.empty((1, PARTNER_BELIEF_GT_DIM), dtype=np.float32)
        sy = np.empty((n_act, PARTNER_SYNERGY_DIM), dtype=np.float32)
        tbl.encode_public_state_into(seat, s[0], h[0])
        tbl.encode_actions_into(seat, a)
        tbl.encode_shared_partner_into(seat, ps[0], pb[0], sy)
        meta = tbl.legal_actions_arrays()[0]
        h_trim = trim_history_batch(h)
        a_mask = np.ones((1, n_act), dtype=np.float32)
        l_mat, v_arr = sess_shared_batched.run(
            ["logits", "v_pub"],
            {
                "state_vec": s,
                "history_seq": h_trim,
                "flat_actions": a[None],
                "action_mask": a_mask,
                "partner_state": ps,
                "partner_belief_gt": pb,
                "action_synergy": sy[None],
            },
        )
        l_m20 = l_mat[0, :n_act].copy()
        v_pub_val = float(v_arr[0])
        ort_calls += 1
        ort_table_evals += 1

    top1 = int(np.argsort(-l_m20, kind="stable")[0])
    pc = tuple(int(x) for x in tbl.public_counts)
    step_cnt = int(tbl.step_count)
    allowed_here = P3_1_ARM_ALLOWED_BLADES.get(arm_name, frozenset())
    need_c1_ctx = ("c1_d04_bomb" in allowed_here) or ("c1_d05_break" in allowed_here)
    hand_54_here: np.ndarray | None = None
    lvl_idx_here: int | None = None
    card_lists_here: list[list[int]] | None = None
    if need_c1_ctx:
        hand_54_here = np.asarray(tbl.hands_54()[int(seat)], dtype=np.int16)
        lvl_idx_here = int(tbl.level_idx)
        _, cf_arr, co_arr = tbl.legal_actions_arrays()
        card_lists_here = [
            [int(cf_arr[j]) for j in range(int(co_arr[k]), int(co_arr[k + 1]))]
            for k in range(n_act)
        ]

    blade, alive_e, m_eff, fmask = classify_blade_trigger(
        arm_name=arm_name,
        public_counts=pc,  # type: ignore[arg-type]
        seat=seat,
        a_arr=a,
        syn_arr=sy,
        action_meta=meta,
        m20_top1=top1,
        m_worlds_4p=int(m_worlds_4p),
        step_count=step_cnt,
        hand_54=hand_54_here,
        level_idx=lvl_idx_here,
        action_card_lists=card_lists_here,
    )
    if blade is None:
        return {
            "chosen_action": top1,
            "logits": l_m20,
            "v_pub": v_pub_val,
            "triggered": False,
            "overridden": False,
            "blade": None,
            "cands": [top1],
            "m_eff": 0,
            "m_completed": 0,
            "rollouts": 0,
            "ort_calls": ort_calls,
            "ort_table_evals": ort_table_evals,
            "fuse_tripped": False,
            "pruned_candidates": [],
            "early_stopped_all_pruned": False,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    if blade in C1_BLADE_KEYS:
        assert hand_54_here is not None and lvl_idx_here is not None and card_lists_here is not None
        cands = select_c1_safe_candidates(
            blade=blade,
            m20_logits=l_m20,
            a_arr=a,
            action_meta=meta,
            action_card_lists=card_lists_here,
            hand_54=hand_54_here,
            level_idx=lvl_idx_here,
            max_cands=min(int(max_cands), C1_MAX_CANDS),
        )
    else:
        cands = select_p3_0_self_candidates(
            m20_logits=l_m20, a_arr=a, syn_arr=sy, feed_mask_nb=fmask, max_cands=int(max_cands)
        )
    if len(cands) < 2:
        return {
            "chosen_action": top1,
            "logits": l_m20,
            "v_pub": v_pub_val,
            "triggered": False,
            "overridden": False,
            "blade": blade,
            "cands": cands,
            "m_eff": 0,
            "m_completed": 0,
            "rollouts": 0,
            "ort_calls": ort_calls,
            "ort_table_evals": ort_table_evals,
            "fuse_tripped": False,
            "pruned_candidates": [],
            "early_stopped_all_pruned": False,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    k_total = len(cands)
    alive_k_pos: list[int] = list(range(1, k_total))
    pruned_records: list[dict[str, Any]] = []
    g_rows: list[np.ndarray] = []
    rollouts_done = 0
    fuse_tripped = False
    early_stopped_all_pruned = False
    eff_wave = 1 if int(alive_e) == 1 else max(1, int(wave_size))

    # Optional P3-3 DualBeliefNetV2 ORT + Pure-NumPy Bayesian Mixture Posterior world sampler.
    # Strictly zero-peeking (uses ONLY public + partner observables) and fail-safe to uniform.
    belief_used = False
    belief_k_1t = 0.0
    belief_p_1t = 0.0
    belief_pairs: list[tuple[np.ndarray, np.ndarray]] | None = None
    belief_h_all: np.ndarray | None = None
    belief_pl_all: np.ndarray | None = None
    if (
        int(alive_e) == 2
        and sess_belief is not None
        and native_mod is not None
        and history_steps is not None
    ):
        try:
            s_b = np.empty((1, STATE_DIM), dtype=np.float32)
            h_b = np.empty((1, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
            ps_b = np.empty((1, PARTNER_STATE_DIM), dtype=np.float32)
            tbl.encode_public_state_into(seat, s_b[0], h_b[0])
            tbl.encode_shared_partner_into(seat, ps_b[0], None, None)
            h_b_trim = trim_history_batch(h_b)
            co_b, th_b = sess_belief.run(
                ["card_owner_logits", "enemy_threat_logits"],
                {"state_vec": s_b, "partner_state": ps_b, "history_seq": h_b_trim},
            )
            co_1d = np.asarray(co_b[0], dtype=np.float64)
            th_1d = np.asarray(th_b[0], dtype=np.float64)
            if bool(np.isfinite(co_1d).all()) and bool(np.isfinite(th_1d).all()):
                eu_54 = np.rint(
                    np.clip(
                        s_b[0, STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + CARD_DIM]
                        - ps_b[0, PARTNER_STATE_OFFSET_HAND_NAT : PARTNER_STATE_OFFSET_HAND_NAT + CARD_DIM],
                        0.0,
                        1.0,
                    )
                    * 2.0
                ).astype(np.uint8)
                bmeta = belief_meta or {}
                pairs_cand, bdiag = sample_mixture_posterior_enemy_hands(
                    cpp=native_mod,
                    enemy_unseen_54=eu_54,
                    next_c=int(pc[(seat + 1) % 4]),
                    prev_c=int(pc[(seat + 3) % 4]),
                    lvl_idx=int(tbl.level_idx),
                    deal_seed=int(deal_seed),
                    mirror_id=int(mirror_id),
                    step_count=step_cnt,
                    seat=int(seat),
                    m_worlds=int(m_eff),
                    card_owner_logits_54=co_1d,
                    enemy_threat_logits_14=th_1d,
                    t_card=float(bmeta.get("t_card", 0.9)),
                    t_threat=float(bmeta.get("t_threat", 0.95)),
                    platt_1t_a=float(bmeta.get("platt_1t_a", 0.68034)),
                    platt_1t_b=float(bmeta.get("platt_1t_b", 0.26225)),
                )
                if len(pairs_cand) == int(m_eff):
                    belief_pairs = pairs_cand
                    belief_h_all = np.asarray(tbl.hands_54(), dtype=np.uint8)
                    belief_pl_all = np.asarray(tbl.played_by_seat(), dtype=np.uint8)
                    belief_used = True
                    belief_k_1t = float(bdiag.get("k_1t", 0.0))
                    belief_p_1t = float(bdiag.get("p_1t_short", 0.0))
        except Exception:
            belief_pairs = None
            belief_used = False

    eff_postgate = bool(use_postgate) and belief_used and (str(blade) in URGENT_POSTGATE_BLADE_KEYS)

    for w_start in range(0, int(m_eff), eff_wave):
        if not alive_k_pos:
            early_stopped_all_pruned = True
            break
        if hard_fuse_ms is not None and (time.perf_counter() - t0) * 1000.0 >= float(hard_fuse_ms):
            fuse_tripped = True
            break

        w_end = min(int(m_eff), w_start + eff_wave)
        wave_k = [0] + list(alive_k_pos)
        wave_tables: list[Any] = []
        wave_seats: list[int] = []
        for w_i in range(w_start, w_end):
            if (
                belief_used
                and belief_pairs is not None
                and belief_h_all is not None
                and belief_pl_all is not None
                and native_mod is not None
                and history_steps is not None
            ):
                nh_54, ph_54 = belief_pairs[w_i]
                w = build_fast_table_with_enemy_hands(
                    cpp=native_mod,
                    lvl_idx=int(tbl.level_idx),
                    first_player=int(tbl.first_player),
                    my_seat=int(seat),
                    hands_54=belief_h_all,
                    played_by_seat_54=belief_pl_all,
                    history_steps=history_steps,
                    next_hand_54=nh_54,
                    prev_hand_54=ph_54,
                )
            else:
                w_seed = derive_blade_world_seed(
                    deal_seed=deal_seed, mirror_id=mirror_id, step_count=step_cnt, seat=seat, world_idx=w_i
                )
                w = tbl.sample_consistent_2enemy_world(seat, w_seed)
            for k_pos in wave_k:
                tb = w.clone()
                tb.step(int(cands[k_pos]))
                wave_tables.append(tb)
                wave_seats.append(int(seat))

        g_wave, tripped, wc, wte = run_ort_batched_wave_rollouts(
            tables=wave_tables,
            actor_seats=wave_seats,
            sess_shared_batched=sess_shared_batched,
            sess_enemy_batched=sess_enemy_batched,
            t0=t0,
            hard_fuse_ms=hard_fuse_ms,
        )
        ort_calls += wc
        ort_table_evals += wte
        if tripped:
            fuse_tripped = True
            break

        rollouts_done += len(wave_tables)
        n_w_here = w_end - w_start
        g_wave_mat = g_wave.reshape(n_w_here, len(wave_k))
        for ri in range(n_w_here):
            row = np.full((k_total,), np.nan, dtype=np.float32)
            for col_i, k_pos in enumerate(wave_k):
                row[k_pos] = g_wave_mat[ri, col_i]
            g_rows.append(row)

        m_done = len(g_rows)
        if int(alive_e) == 2 and m_done < int(m_eff):
            next_alive: list[int] = []
            for k_pos in alive_k_pos:
                d_obs = np.array([float(r[k_pos] - r[0]) for r in g_rows], dtype=np.float64)
                can_pass, max_m, sup_t = cauchy_can_candidate_still_pass(
                    d_obs,
                    int(m_eff),
                    delta_min=delta_min_4p,
                    t_min=t_min_4p,
                    bound=8.0,
                )
                if (not can_pass) and eff_postgate:
                    can_pass_pg, max_m_pg, sup_t_pg = cauchy_can_candidate_still_pass(
                        d_obs,
                        int(m_eff),
                        delta_min=postgate_delta,
                        t_min=postgate_t_min,
                        bound=8.0,
                    )
                    if can_pass_pg:
                        can_pass, max_m, sup_t = True, max_m_pg, sup_t_pg
                if can_pass:
                    next_alive.append(k_pos)
                else:
                    pruned_records.append(
                        {
                            "cand_pos": int(k_pos),
                            "cand_action": int(cands[k_pos]),
                            "pruned_after_m": int(m_done),
                            "max_possible_mean": round(float(max_m), 5),
                            "sup_t_stat": round(float(sup_t), 5),
                        }
                    )
            alive_k_pos = next_alive
            if not alive_k_pos:
                early_stopped_all_pruned = True
                break

    m_completed = len(g_rows)
    chosen_action = int(cands[0])
    overridden = False
    chosen_delta = 0.0
    q_means_out = np.full((k_total,), np.nan, dtype=np.float64)

    if m_completed > 0:
        g_stack = np.stack(g_rows, axis=0)
        q_means_out[0] = float(g_stack[:, 0].mean())
        for kp in alive_k_pos:
            q_means_out[kp] = float(g_stack[:, kp].mean())

        if int(alive_e) == 1:
            if (not fuse_tripped) and m_completed >= 1:
                gate = select_blade_action_from_g_mat(
                    cand_idxs=cands,
                    g_mat=g_stack,
                    alive_enemies=1,
                    delta_min_3p=delta_min_3p,
                    delta_min_4p=delta_min_4p,
                    t_min_4p=t_min_4p,
                )
                chosen_action = int(gate["chosen_action"])
                overridden = bool(gate["overridden"])
                chosen_delta = float(gate["chosen_delta"])
        else:
            allow_override = (
                bool(alive_k_pos)
                and (m_completed >= 3 if fuse_tripped else m_completed == int(m_eff))
            )
            if allow_override:
                sub_pos = [0] + list(alive_k_pos)
                sub_cands = [cands[kp] for kp in sub_pos]
                sub_g = g_stack[:, sub_pos]
                gate = select_blade_action_with_postgate(
                    cand_idxs=sub_cands,
                    g_mat=sub_g,
                    alive_enemies=2,
                    blade_key=str(blade),
                    delta_min_3p=delta_min_3p,
                    delta_min_4p=delta_min_4p,
                    t_min_4p=t_min_4p,
                    use_postgate=eff_postgate,
                    postgate_delta=postgate_delta,
                    postgate_t_min=postgate_t_min,
                )
                chosen_action = int(gate["chosen_action"])
                overridden = bool(gate["overridden"])
                chosen_delta = float(gate["chosen_delta"])

    return {
        "chosen_action": chosen_action,
        "logits": l_m20,
        "v_pub": v_pub_val,
        "triggered": True,
        "overridden": overridden,
        "chosen_delta": chosen_delta,
        "blade": blade,
        "cands": cands,
        "m_eff": int(m_eff),
        "m_completed": int(m_completed),
        "rollouts": int(rollouts_done),
        "ort_calls": int(ort_calls),
        "ort_table_evals": int(ort_table_evals),
        "fuse_tripped": bool(fuse_tripped),
        "pruned_candidates": pruned_records,
        "early_stopped_all_pruned": bool(early_stopped_all_pruned),
        "q_means": q_means_out,
        "belief_used": bool(belief_used),
        "belief_k_1t": float(belief_k_1t),
        "belief_p_1t": float(belief_p_1t),
        "postgate_enabled": bool(eff_postgate),
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


__all__ = [
    "C1_ARM_NAME",
    "C1_BLADE_KEYS",
    "C1_MAX_CANDS",
    "DEFAULT_CPU_ARM",
    "DEFAULT_CPU_M_WORLDS",
    "DEFAULT_GPU_ARM",
    "DEFAULT_GPU_M_WORLDS",
    "DEFAULT_HARD_FUSE_MS",
    "DEFAULT_POSTGATE_DELTA",
    "DEFAULT_POSTGATE_T_MIN",
    "MIN_DISCRETE_GPU_VRAM_GB",
    "P3_1_ARM_ALLOWED_BLADES",
    "P3_1_ARM_NAMES",
    "P3_1_BLADE_KEYS",
    "URGENT_POSTGATE_BLADE_KEYS",
    "action_breaks_natural_structure",
    "actor_signed_g",
    "align_fast_table_to_canonical",
    "canonical_actions_to_meta",
    "cauchy_can_candidate_still_pass",
    "cauchy_max_feasible_t_stat",
    "classify_blade_trigger",
    "derive_blade_world_seed",
    "detect_natural_structures_54",
    "is_integrated_gpu_name",
    "make_startup_bench_tensors",
    "map_fast_table_action_to_canonical_idx",
    "pack_padded_actions_batch",
    "reconstruct_midgame_fast_table",
    "run_ort_batched_wave_rollouts",
    "run_wave_pruned_blade_decision_ort",
    "select_blade_action_from_g_mat",
    "select_blade_action_with_postgate",
    "select_c1_safe_candidates",
    "select_p3_0_self_candidates",
    "trim_history_batch",
]
