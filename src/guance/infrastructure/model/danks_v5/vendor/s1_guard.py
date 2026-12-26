"""Zero-PyTorch S1 guard, 3P predicate, candidate selectors, and `W_m2_struct` world sampler.

Faithful pure-Python/NumPy port from DanKS v5:
  - `joint_online_4p/world_samplers_4p.py` (`PublicPassEvent`, `PublicRootContext`,
    `build_verified_table_from_public_ctx`, `compute_exact_hand_threats_and_structure_vec`,
    `sample_w_m2_struct_worlds`)
  - `joint_online_4p/task_a_online_3p.py` (`is_3p_perfect_info`)
  - `joint_selective_guard/gate_and_lcb.py` (`check_4p_selective_guard_trigger`,
    `select_4p_guard_k4_candidates`, `select_action_paired_diff_lcb`)
  - `cline_q15m/crn_sampler.py` (`select_structured_wide_candidates`)
  - `data_bank/contracts.py` (`normalize_finish_order`, `compute_actor_signed_g_from_finish_order`,
    `compute_legal_actions_hash64`)

HARD ZERO-PEEKING GUARANTEE:
  `sample_w_m2_struct_worlds` derives `enemy_unseen_54` strictly from public conservation
  and never accesses hidden enemy hands.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import struct
from typing import Any

import numpy as np

from guance.infrastructure.model.danks_v5.vendor.belief_sir import build_fast_table_with_enemy_hands
from guance.infrastructure.model.danks_v5.vendor.schema import (
    BJ_CARD_IDX,
    CARD_DIM,
    KIND_BOMB_IDX,
    KIND_PASS_IDX,
    KIND_SINGLE_IDX,
    NUM_LEVELS,
    PASS_RANK_IDX,
    RJ_CARD_IDX,
    wild_card_idx,
)

_PAIR_RANKS_TO_G: dict[tuple[int, int], int] = {
    (1, 2): 4,
    (1, 3): 2,
    (1, 4): 1,
    (2, 3): -1,
    (2, 4): -2,
    (3, 4): -4,
}

_FLUSH_WINDOWS: tuple[tuple[int, int, int, int, int], ...] = (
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
_FLUSH_WINDOW_MAT = np.zeros((10, NUM_LEVELS), dtype=np.int32)
for _wi, _win in enumerate(_FLUSH_WINDOWS):
    for _r in _win:
        _FLUSH_WINDOW_MAT[_wi, _r] = 1


def normalize_finish_order(finish_order: Any) -> tuple[int, int, int, int]:
    """Ensure a 4-seat permutation [1st, 2nd, 3rd, 4th] from FastTable.finish_order."""
    fo = [int(x) for x in finish_order]
    for s in range(4):
        if s not in fo:
            fo.append(s)
    if len(fo) != 4 or set(fo) != {0, 1, 2, 3}:
        raise ValueError(f"Invalid finish_order: {finish_order!r}")
    return (fo[0], fo[1], fo[2], fo[3])


def compute_actor_signed_g_from_finish_order(finish_order: Any, actor_seat: int) -> int:
    """Return signed team outcome G in {-4, -2, -1, +1, +2, +4} from `actor_seat`'s perspective."""
    fo = normalize_finish_order(finish_order)
    t0_ranks = tuple(sorted(fo.index(s) + 1 for s in (0, 2)))
    g_team0 = _PAIR_RANKS_TO_G[t0_ranks]
    return g_team0 if (int(actor_seat) % 2 == 0) else (-g_team0)


def compute_legal_actions_hash64(meta: np.ndarray, cards_flat: np.ndarray, card_offs: np.ndarray) -> int:
    """Deterministic 64-bit hash over the full canonical legal-action list."""
    h = hashlib.blake2b(digest_size=8)
    h.update(struct.pack("<I", int(meta.shape[0])))
    h.update(np.ascontiguousarray(meta, dtype=np.uint8).tobytes())
    h.update(np.ascontiguousarray(cards_flat, dtype=np.uint8).tobytes())
    h.update(np.ascontiguousarray(card_offs, dtype=np.int32).tobytes())
    return int.from_bytes(h.digest(), "little")


def is_3p_perfect_info(tbl: Any, seat: int | None = None) -> tuple[bool, bool]:
    """Return `(is_3p_exact, is_2v1)` for `seat` (defaults to `tbl.current_seat`)."""
    st = int(tbl.current_seat) if seat is None else int(seat)
    pc = tbl.public_counts
    nx_c = int(pc[(st + 1) % 4])
    pt_c = int(pc[(st + 2) % 4])
    pv_c = int(pc[(st + 3) % 4])
    exact_3p = (nx_c == 0) != (pv_c == 0)
    return exact_3p, (exact_3p and pt_c > 0)


@dataclass(frozen=True)
class GateCheckResult:
    triggered: bool
    is_4p: bool
    is_feed_gate: bool
    is_urgent_gate: bool
    gate_kind: str
    use_partner_k2: bool
    is_sprint_gate: bool = False


def check_4p_selective_guard_trigger(
    public_counts: tuple[int, int, int, int],
    num_legal: int,
    pv3_a: np.ndarray,
    *,
    feed_partner_max_cards: int = 4,
) -> GateCheckResult:
    """Trigger on 4P `safe_vs_risky_feed`, `opp_urgent_defense`, or `self_sprint`."""
    my_c, nx_c, pt_c, pv_c = (int(x) for x in public_counts)
    is_4p = (nx_c > 0) and (pv_c > 0)
    if (not is_4p) or int(num_legal) < 2 or my_c <= 0:
        return GateCheckResult(False, is_4p, False, False, "none", False, False)

    has_feed_or_relay = bool(np.any(pv3_a[:, 16] > 0.5) or np.any(pv3_a[:, 14] > 0.5))
    is_feed_gate = bool(0 < pt_c <= 6 and has_feed_or_relay)
    is_urgent_gate = bool((0 < nx_c <= 6) or (0 < pv_c <= 6))
    is_sprint_gate = bool(0 < my_c <= 6)

    if is_sprint_gate:
        if is_feed_gate and is_urgent_gate:
            gkind = "feed_urgent_and_sprint"
        elif is_feed_gate:
            gkind = "feed_and_sprint"
        elif is_urgent_gate:
            gkind = "urgent_and_sprint"
        else:
            gkind = "self_sprint"
    else:
        if is_feed_gate and is_urgent_gate:
            gkind = "feed_and_urgent"
        elif is_feed_gate:
            gkind = "safe_vs_risky_feed"
        elif is_urgent_gate:
            gkind = "opp_urgent_defense"
        else:
            gkind = "none"

    triggered = is_feed_gate or is_urgent_gate or is_sprint_gate
    use_k2 = bool(is_feed_gate and (0 < pt_c <= int(feed_partner_max_cards)))
    return GateCheckResult(triggered, True, is_feed_gate, is_urgent_gate, gkind, use_k2, is_sprint_gate)


def _one_turn_finish_mask(
    meta: np.ndarray,
    pv3_a: np.ndarray,
    my_cards_rem: int | None = None,
) -> np.ndarray:
    """Boolean mask for legal non-PASS 1-turn finish actions."""
    non_pass = meta[:, 0] != KIND_PASS_IDX
    mask = non_pass & (pv3_a[:, 12] > 0.5)
    if my_cards_rem is not None and int(my_cards_rem) > 0:
        mask = mask | (non_pass & (meta[:, 2] == int(my_cards_rem)))
    return mask


def select_4p_guard_k4_candidates(
    b05_scores: np.ndarray,
    meta: np.ndarray,
    pv3_a: np.ndarray,
    *,
    k_max: int = 4,
    my_cards_rem: int | None = None,
) -> list[int]:
    """Select structured diverse `K=4` root candidates (`index 0 == B05 top-1`)."""
    sc = np.asarray(b05_scores, dtype=np.float64)
    na = int(sc.shape[0])
    if na <= 0:
        return []
    order = np.argsort(-sc, kind="mergesort")
    a0 = int(order[0])
    if na <= int(k_max):
        return [a0] + [int(i) for i in order[1:]]

    chosen: list[int] = [a0]

    def _add_best(mask: np.ndarray) -> bool:
        if len(chosen) >= int(k_max):
            return False
        for idx in order:
            ii = int(idx)
            if bool(mask[ii]) and ii not in chosen:
                chosen.append(ii)
                return True
        return False

    # Guarantee the highest-scoring legal non-PASS 1-turn finish action enters the pool
    # while keeping `index 0` strictly at B05 top-1.
    finish_mask = _one_turn_finish_mask(meta, pv3_a, my_cards_rem)
    for idx in order:
        ii = int(idx)
        if bool(finish_mask[ii]):
            if ii not in chosen and len(chosen) < int(k_max):
                chosen.append(ii)
            break

    if not _add_best(pv3_a[:, 16] > 0.5):
        if not _add_best(pv3_a[:, 14] > 0.5):
            _add_best(pv3_a[:, 27] > 0.5)

    if not _add_best(meta[:, 0] >= KIND_BOMB_IDX):
        _add_best((meta[:, 0] != KIND_PASS_IDX) & (meta[:, 1] >= 11))

    for idx in order:
        if len(chosen) >= int(k_max):
            break
        ii = int(idx)
        if ii not in chosen:
            chosen.append(ii)
    return chosen[: int(k_max)]


def select_structured_wide_candidates(
    prior_scores: np.ndarray,
    action_meta: np.ndarray,
    pv3_a: np.ndarray,
    *,
    k_target: int = 8,
    rng: np.random.Generator | None = None,
    my_cards_rem: int | None = None,
) -> list[int]:
    """Select up to `k_target` (default 8) diverse cooperative candidates for 3P Rolling 1-Ply."""
    n = int(prior_scores.shape[0])
    if n <= 0:
        return []
    order = np.argsort(-prior_scores, kind="mergesort")
    if n <= k_target:
        return [int(idx) for idx in order]

    picked: list[int] = []
    seen: set[int] = set()

    def _add(idx: int) -> None:
        if 0 <= idx < n and idx not in seen and len(picked) < k_target:
            seen.add(idx)
            picked.append(int(idx))

    _add(int(order[0]))
    finish_mask = _one_turn_finish_mask(action_meta, pv3_a, my_cards_rem)
    for idx in order:
        ii = int(idx)
        if bool(finish_mask[ii]):
            _add(ii)
            break

    for idx in order[1:4]:
        _add(int(idx))

    kinds = action_meta[:, 0]
    is_pass = kinds == KIND_PASS_IDX
    is_bomb = kinds >= KIND_BOMB_IDX
    is_nb = (~is_pass) & (~is_bomb)

    relay_score = (
        4.0 * pv3_a[:, 16]
        + 2.0 * pv3_a[:, 19]
        + 1.5 * pv3_a[:, 22]
        + 1.0 * pv3_a[:, 14]
        + 0.1 * (prior_scores - float(prior_scores.min())) / max(1e-4, float(prior_scores.max() - prior_scores.min()))
    )
    nb_indices = np.flatnonzero(is_nb)
    if nb_indices.size > 0:
        best_relay = int(nb_indices[int(np.argmax(relay_score[nb_indices]))])
        _add(best_relay)

    pass_indices = np.flatnonzero(is_pass)
    if pass_indices.size > 0:
        _add(int(pass_indices[0]))

    bomb_indices = np.flatnonzero(is_bomb)
    has_bomb_picked = any(int(kinds[i]) >= KIND_BOMB_IDX for i in picked)
    if bomb_indices.size > 0 and not has_bomb_picked:
        b_order = bomb_indices[np.argsort(-prior_scores[bomb_indices], kind="mergesort")]
        _add(int(b_order[0]))
    elif nb_indices.size > 0:
        for idx in order:
            if is_nb[idx] and int(idx) not in seen:
                _add(int(idx))
                break

    sac_indices = np.flatnonzero((pv3_a[:, 2] > 0.5) & is_nb)
    if sac_indices.size > 0:
        s_ord = sac_indices[np.argsort(-prior_scores[sac_indices], kind="mergesort")]
        for idx in s_ord:
            if int(idx) not in seen:
                _add(int(idx))
                break

    if len(picked) < k_target and n > k_target:
        tail_lo = min(n - 1, max(6, n // 3))
        tail_hi = min(n, max(tail_lo + 1, (3 * n) // 4))
        tail_pool = [int(order[pos]) for pos in range(tail_lo, tail_hi) if int(order[pos]) not in seen]
        if tail_pool:
            pick_t = int(rng.choice(tail_pool)) if rng is not None else tail_pool[len(tail_pool) // 2]
            _add(pick_t)

    for idx in order:
        if len(picked) >= k_target:
            break
        _add(int(idx))

    return picked


def select_action_paired_diff_lcb(
    g_matrix: np.ndarray,
    b05_cand_scores: np.ndarray,
    *,
    alpha_diff: float = 1.0,
    tau_diff: float = 0.15,
) -> dict[str, Any]:
    """Exact CRN Paired-Difference Lower Confidence Bound (`Paired-Diff LCB`) selection."""
    g = np.asarray(g_matrix, dtype=np.float64)
    sc = np.asarray(b05_cand_scores, dtype=np.float64)
    if g.ndim != 2:
        raise ValueError(f"g_matrix must be 2D [K, M], got shape {g.shape}")
    k_len, m = int(g.shape[0]), int(g.shape[1])
    if sc.shape[0] != k_len:
        raise ValueError(f"b05_cand_scores len {sc.shape[0]} != K={k_len}")
    if k_len <= 1 or m <= 0:
        return {
            "best_k": 0,
            "changed": False,
            "k_star_alt": 0,
            "mean_diff": [0.0] * k_len,
            "se_diff": [0.0] * k_len,
            "lcb_diff": [0.0] * k_len,
            "lcb_diff_star": 0.0,
            "mean_diff_star": 0.0,
            "se_diff_star": 0.0,
            "mean_g": np.mean(g, axis=1).tolist() if m > 0 else [0.0] * k_len,
        }

    diffs = g - g[0:1, :]
    mean_diff = np.mean(diffs, axis=1)
    se_diff = (np.std(diffs, axis=1, ddof=1) / math.sqrt(float(m))) if m >= 2 else np.zeros((k_len,), dtype=np.float64)
    lcb_diff = mean_diff - float(alpha_diff) * se_diff

    tie_scores = lcb_diff[1:] + 1e-5 * (sc[1:] - sc[0])
    k_star = 1 + int(np.argmax(tie_scores))
    lcb_star = float(lcb_diff[k_star])

    tau = float(tau_diff)
    should_switch = bool(lcb_star >= tau - 1e-12) if tau > 1e-9 else bool(lcb_star > max(tau, 1e-9))
    best_k = k_star if should_switch else 0
    return {
        "best_k": int(best_k),
        "changed": bool(best_k != 0),
        "k_star_alt": int(k_star),
        "mean_diff": mean_diff.tolist(),
        "se_diff": se_diff.tolist(),
        "lcb_diff": lcb_diff.tolist(),
        "lcb_diff_star": lcb_star,
        "mean_diff_star": float(mean_diff[k_star]),
        "se_diff_star": float(se_diff[k_star]),
        "mean_g": np.mean(g, axis=1).tolist(),
    }


@dataclass(frozen=True)
class PublicPassEvent:
    """Strictly public record of an enemy PASS on a non-free trick."""

    enemy_rel: int
    trick_kind: int
    trick_rank: int
    trick_size: int
    holder_is_our_team: bool
    holder_cards_rem: int
    enemy_cards_rem: int


@dataclass
class PublicRootContext:
    """100% strictly public + own-team observable root context (ZERO hidden enemy hands)."""

    actor_seat: int
    lvl_idx: int
    first_player: int
    my_hand_54: np.ndarray
    partner_hand_54: np.ndarray
    played_by_seat_54: np.ndarray
    enemy_unseen_54: np.ndarray
    next_c: int
    prev_c: int
    legal_hash64: int
    history_steps: list[tuple[int, int, list[int]]]
    enemy_pass_events: list[PublicPassEvent]


def _level_rank_strength_lut(lvl_idx: int) -> np.ndarray:
    lut = np.zeros((NUM_LEVELS,), dtype=np.int32)
    for r in range(NUM_LEVELS):
        if r == int(lvl_idx):
            lut[r] = 12
        else:
            lut[r] = r if r < int(lvl_idx) else (r - 1)
    return lut


def build_verified_table_from_public_ctx(
    cpp: Any,
    ctx: PublicRootContext,
    next_hand_54: np.ndarray,
    prev_hand_54: np.ndarray,
) -> Any:
    """Reconstruct exact `FastTable` strictly from `PublicRootContext` + candidate `(nh, ph)`."""
    nh = np.asarray(next_hand_54, dtype=np.uint8)
    ph = np.asarray(prev_hand_54, dtype=np.uint8)
    if int(nh.sum()) != ctx.next_c or int(ph.sum()) != ctx.prev_c:
        raise RuntimeError(
            f"FAIL-CLOSED COUNT VIOLATION: got ({int(nh.sum())},{int(ph.sum())}) != ({ctx.next_c},{ctx.prev_c})"
        )
    if not np.array_equal(nh.astype(np.int32) + ph.astype(np.int32), ctx.enemy_unseen_54.astype(np.int32)):
        raise RuntimeError("FAIL-CLOSED 2-ENEMY POOL CONSERVATION VIOLATION!")

    hands_4x54 = np.zeros((4, CARD_DIM), dtype=np.uint8)
    hands_4x54[ctx.actor_seat] = ctx.my_hand_54
    hands_4x54[(ctx.actor_seat + 2) % 4] = ctx.partner_hand_54
    hands_4x54[(ctx.actor_seat + 1) % 4] = nh
    hands_4x54[(ctx.actor_seat + 3) % 4] = ph

    wt = build_fast_table_with_enemy_hands(
        cpp=cpp,
        lvl_idx=ctx.lvl_idx,
        first_player=ctx.first_player,
        my_seat=ctx.actor_seat,
        hands_54=hands_4x54,
        played_by_seat_54=ctx.played_by_seat_54,
        history_steps=ctx.history_steps,
        next_hand_54=nh,
        prev_hand_54=ph,
    )
    h_chk = wt.hands_54()
    if (
        not np.array_equal(h_chk[ctx.actor_seat], ctx.my_hand_54)
        or not np.array_equal(h_chk[(ctx.actor_seat + 2) % 4], ctx.partner_hand_54)
        or not np.array_equal(h_chk[(ctx.actor_seat + 1) % 4], nh)
        or not np.array_equal(h_chk[(ctx.actor_seat + 3) % 4], ph)
    ):
        raise RuntimeError("FAIL-CLOSED RECONSTRUCTED HAND PARITY VIOLATION!")
    m_chk, cf_chk, co_chk = wt.legal_actions_arrays()
    if compute_legal_actions_hash64(m_chk, cf_chk, co_chk) != ctx.legal_hash64:
        raise RuntimeError("FAIL-CLOSED RECONSTRUCTED LEGAL HASH VIOLATION!")
    return wt


def compute_exact_hand_threats_and_structure_vec(
    hands_54: np.ndarray,
    lvl_idx: int,
) -> dict[str, np.ndarray]:
    """Compute bit-exact `feature_encoder.cpp` 5 threats + whole-hand structural metrics."""
    h = np.asarray(hands_54, dtype=np.uint8)
    if h.ndim == 1:
        h = h[None, :]
    p = int(h.shape[0])
    w_idx = int(wild_card_idx(int(lvl_idx)))

    wilds = h[:, w_idx].astype(np.int32)
    bj = h[:, BJ_CARD_IDX].astype(np.int32)
    rj = h[:, RJ_CARD_IDX].astype(np.int32)
    total_cards = h.sum(axis=1).astype(np.int32)

    suited = h[:, :52].copy()
    suited[:, w_idx] = 0
    suit_rc = suited.reshape(p, 4, NUM_LEVELS).astype(np.int32)
    rank_cnt = suit_rc.sum(axis=1)

    max_rc = rank_cnt.max(axis=1)
    has_rank_bomb = (max_rc + wilds) >= 4
    has_rank_5p = np.any((rank_cnt > 0) & ((rank_cnt + wilds[:, None]) >= 5), axis=1)
    has_fk = (bj == 2) & (rj == 2)

    suit_pres = (suit_rc > 0).astype(np.int32)
    sf_win_cnt = np.einsum("psr,wr->psw", suit_pres, _FLUSH_WINDOW_MAT)
    has_sf = np.any((sf_win_cnt + wilds[:, None, None]) >= 5, axis=(1, 2))

    has_bomb = has_rank_bomb | has_fk | has_sf
    has_big_bomb = has_rank_5p | has_sf | has_fk
    has_high_ctrl = (bj >= 1) | (rj >= 1) | ((rank_cnt[:, int(lvl_idx)] + wilds) >= 2)

    rank_pres = (rank_cnt > 0).astype(np.int32)
    str_win_cnt = rank_pres @ _FLUSH_WINDOW_MAT.T
    has_straight = np.any((str_win_cnt + wilds[:, None]) >= 5, axis=1)

    has_tp = np.zeros((p,), dtype=bool)
    need_tp_check = (~has_straight) & (total_cards >= 5)
    if np.any(need_tp_check):
        for pi in np.flatnonzero(need_tp_check):
            w = int(wilds[pi])
            rc = rank_cnt[pi]
            jp = (int(bj[pi]) == 2) or (int(rj[pi]) == 2)
            found = False
            for rt in range(NUM_LEVELS):
                ct = int(rc[rt])
                if ct == 0 and w < 3:
                    continue
                need_t = max(0, 3 - ct)
                if need_t > w:
                    continue
                rem_w = w - need_t
                if jp:
                    found = True
                    break
                for rp in range(NUM_LEVELS):
                    if rp == rt:
                        continue
                    cp = int(rc[rp])
                    if cp >= 2 or (cp >= 1 and rem_w >= 1) or rem_w >= 2:
                        found = True
                        break
                if found:
                    break
            has_tp[pi] = found
    has_5card_combo = has_straight | has_tp

    nat_bomb_cnt = (rank_cnt >= 4).sum(axis=1).astype(np.int32) + has_fk.astype(np.int32)
    near_bomb_3 = (rank_cnt == 3).sum(axis=1).astype(np.int32)
    extra_wild_bombs = np.minimum(wilds, near_bomb_3)
    est_bomb_cnt = nat_bomb_cnt + extra_wild_bombs + (has_sf & (nat_bomb_cnt == 0)).astype(np.int32)

    in_str_win = str_win_cnt >= 4
    rank_in_str = (in_str_win.astype(np.int32) @ _FLUSH_WINDOW_MAT) > 0
    cohesive_rank_cards = np.where((rank_cnt >= 2) | rank_in_str, rank_cnt, 0).sum(axis=1)
    ctrl_cards = bj + rj + wilds + rank_cnt[:, int(lvl_idx)]
    lvl_already = np.where((rank_cnt[:, int(lvl_idx)] >= 2) | rank_in_str[:, int(lvl_idx)], rank_cnt[:, int(lvl_idx)], 0)
    cohesive_cards = np.minimum(total_cards, cohesive_rank_cards + (ctrl_cards - lvl_already))
    meld_frac = cohesive_cards.astype(np.float64) / np.maximum(1.0, total_cards.astype(np.float64))

    str_lut = _level_rank_strength_lut(int(lvl_idx))
    is_low_rank = (str_lut < 8)[None, :]
    iso_low_singles = ((rank_cnt == 1) & is_low_rank & (~rank_in_str)).sum(axis=1).astype(np.float64)

    has_r = rank_cnt > 0
    max_nat_str = np.where(has_r, str_lut[None, :], -1).max(axis=1)
    if np.any(wilds > 0):
        max_nat_str = np.maximum(max_nat_str, np.where(wilds > 0, 12, -1))
    max_single_str = np.where(rj > 0, 14, np.where(bj > 0, 13, max_nat_str))

    return {
        "has_bomb": has_bomb.astype(np.float64),
        "has_sf": has_sf.astype(np.float64),
        "has_big_bomb": has_big_bomb.astype(np.float64),
        "has_high_ctrl": has_high_ctrl.astype(np.float64),
        "has_5card_combo": has_5card_combo.astype(np.float64),
        "est_bomb_cnt": est_bomb_cnt.astype(np.float64),
        "nat_bomb_cnt": nat_bomb_cnt.astype(np.float64),
        "meld_frac": meld_frac,
        "iso_low_singles": iso_low_singles,
        "max_single_str": max_single_str.astype(np.int32),
    }


def _check_exact_1t_vec(
    cpp: Any,
    hands_54: np.ndarray,
    lvl_idx: int,
    card_count: int,
) -> np.ndarray:
    p = int(hands_54.shape[0])
    if card_count <= 0:
        return np.zeros((p,), dtype=np.float64)
    if card_count == 1:
        return np.ones((p,), dtype=np.float64)
    if card_count > 6:
        return np.zeros((p,), dtype=np.float64)
    out = np.zeros((p,), dtype=np.float64)
    cache: dict[bytes, float] = {}
    for i in range(p):
        h = hands_54[i]
        sig = h.tobytes()
        v = cache.get(sig)
        if v is None:
            meta, _, _ = cpp.generate_canonical_actions(h, int(lvl_idx), True, KIND_PASS_IDX, PASS_RANK_IDX, 0)
            v = 1.0 if bool(np.any(meta[:, 2] == int(card_count))) else 0.0
            cache[sig] = v
        out[i] = v
    return out


def _draw_nested_gumbel_topk_distinct(
    log_weights: np.ndarray,
    cand_hashes: list[bytes],
    *,
    m_small: int,
    m_large: int,
    rng: np.random.Generator,
    temperature: float = 1.0,
) -> tuple[list[int], float]:
    n = int(log_weights.shape[0])
    logits = (np.asarray(log_weights, dtype=np.float64) - float(np.max(log_weights))) / max(0.05, float(temperature))
    w = np.exp(np.clip(logits, -50.0, 0.0))
    w /= max(1e-12, float(w.sum()))
    ess = float(1.0 / max(1e-12, float(np.sum(w * w))))

    def _pick_k(avail_idxs: list[int], k: int, seen_h: set[bytes]) -> list[int]:
        if k <= 0 or not avail_idxs:
            return []
        sub_l = logits[avail_idxs]
        u = np.clip(rng.uniform(size=len(avail_idxs)), 1e-12, 1.0 - 1e-12)
        keys = sub_l - np.log(-np.log(u))
        ord_sub = np.argsort(-keys)
        picked: list[int] = []
        for pos in ord_sub:
            gi = avail_idxs[int(pos)]
            h = cand_hashes[gi]
            if h not in seen_h:
                picked.append(gi)
                seen_h.add(h)
                if len(picked) >= k:
                    break
        if len(picked) < k:
            for pos in ord_sub:
                gi = avail_idxs[int(pos)]
                if gi not in picked:
                    picked.append(gi)
                    if len(picked) >= k:
                        break
        return picked

    seen_hashes: set[bytes] = set()
    first = _pick_k(list(range(n)), min(int(m_small), int(m_large)), seen_hashes)
    first_set = set(first)
    rem_pool = [i for i in range(n) if i not in first_set]
    extra = _pick_k(rem_pool, max(0, int(m_large) - len(first)), seen_hashes)
    sel = first + extra
    if len(sel) < int(m_large):
        for i in range(n):
            if i not in sel:
                sel.append(i)
                if len(sel) >= int(m_large):
                    break
    return sel[: int(m_large)], ess


def _sample_cohesive_2enemy_partition(
    enemy_unseen_54: np.ndarray,
    next_c: int,
    prev_c: int,
    lvl_idx: int,
    m2_owner_probs_54: np.ndarray,
    m2_threat_probs_14: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    rem_pool = enemy_unseen_54.astype(np.int32).copy()
    nh = np.zeros((CARD_DIM,), dtype=np.int32)
    ph = np.zeros((CARD_DIM,), dtype=np.int32)
    rem_n = int(next_c)
    rem_p = int(prev_c)

    p_own = np.clip(np.asarray(m2_owner_probs_54, dtype=np.float64), 0.05, 0.95)
    p_th = np.clip(np.asarray(m2_threat_probs_14, dtype=np.float64), 0.03, 0.97)
    w_idx = int(wild_card_idx(int(lvl_idx)))

    p_nx_b, p_pv_b = float(p_th[2]), float(p_th[9])
    p_nx_sf, p_pv_sf = float(p_th[3]), float(p_th[10])
    p_nx_bb, p_pv_bb = float(p_th[4]), float(p_th[11])
    p_nx_hc, p_pv_hc = float(p_th[5]), float(p_th[12])

    p_keep_bomb = float(rng.uniform(0.55, 0.96))
    p_keep_sf = float(rng.uniform(0.45, 0.92))
    p_keep_triple = float(rng.uniform(0.40, 0.88))
    p_keep_pair = float(rng.uniform(0.30, 0.82))
    p_keep_ctrl = float(rng.uniform(0.40, 0.88))

    def _assign_block(card_ids: list[int], bias_nx: float) -> bool:
        nonlocal rem_n, rem_p
        k = len(card_ids)
        if k <= 0:
            return False
        can_n = rem_n >= k
        can_p = rem_p >= k
        if not can_n and not can_p:
            return False
        if can_n and not can_p:
            to_n = True
        elif can_p and not can_n:
            to_n = False
        else:
            p_card = float(np.mean([p_own[c] for c in card_ids]))
            cap_prior = float(rem_n) / float(max(1, rem_n + rem_p))
            logit = (
                math.log(p_card / max(1e-6, 1.0 - p_card))
                + 0.45 * math.log(max(0.05, min(0.95, cap_prior)) / max(0.05, min(0.95, 1.0 - cap_prior)))
                + float(bias_nx)
            )
            prob_n = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, logit))))
            to_n = bool(rng.random() < prob_n)
        if to_n:
            for c in card_ids:
                nh[c] += 1
                rem_pool[c] -= 1
            rem_n -= k
        else:
            for c in card_ids:
                ph[c] += 1
                rem_pool[c] -= 1
            rem_p -= k
        return True

    if max(p_nx_sf, p_pv_sf) >= 0.12 and rng.random() < p_keep_sf:
        sf_cands: list[list[int]] = []
        for s in range(4):
            base = s * NUM_LEVELS
            for win in _FLUSH_WINDOWS:
                present = [base + r for r in win if (base + r != w_idx) and rem_pool[base + r] > 0]
                if len(present) >= 4:
                    sf_cands.append(present)
        if sf_cands:
            chosen_sf = sf_cands[int(rng.integers(0, len(sf_cands)))]
            bias_sf = math.log((p_nx_sf + 0.05) / (p_pv_sf + 0.05))
            _assign_block(chosen_sf, bias_sf)

    rank_order = rng.permutation(NUM_LEVELS).tolist()
    bias_b = math.log((p_nx_b + 0.08) / (p_pv_b + 0.08)) + 0.5 * math.log((p_nx_bb + 0.08) / (p_pv_bb + 0.08))
    bomb_prob_scale = max(0.25, min(1.0, 0.5 * (p_nx_b + p_pv_b) + 0.35))

    for r in rank_order:
        cids_r: list[int] = []
        for s in range(4):
            cid = s * NUM_LEVELS + int(r)
            if cid == w_idx:
                continue
            for _ in range(int(rem_pool[cid])):
                cids_r.append(cid)
        if len(cids_r) >= 4 and rng.random() < (p_keep_bomb * bomb_prob_scale):
            rng.shuffle(cids_r)
            take_k = len(cids_r) if (len(cids_r) <= 5 and rng.random() < 0.70) else 4
            _assign_block(cids_r[:take_k], bias_b)

    if int(rem_pool[BJ_CARD_IDX]) == 2 and int(rem_pool[RJ_CARD_IDX]) == 2 and rng.random() < (p_keep_bomb * 0.85):
        _assign_block([BJ_CARD_IDX, BJ_CARD_IDX, RJ_CARD_IDX, RJ_CARD_IDX], bias_b)
    else:
        bias_hc = math.log((p_nx_hc + 0.10) / (p_pv_hc + 0.10))
        if int(rem_pool[RJ_CARD_IDX]) == 2 and rng.random() < p_keep_ctrl:
            _assign_block([RJ_CARD_IDX, RJ_CARD_IDX], bias_hc)
        if int(rem_pool[BJ_CARD_IDX]) == 2 and rng.random() < p_keep_ctrl:
            _assign_block([BJ_CARD_IDX, BJ_CARD_IDX], bias_hc)

    if int(rem_pool[w_idx]) > 0 and rng.random() < p_keep_ctrl:
        wc = [w_idx] * int(rem_pool[w_idx])
        bias_w = math.log((p_nx_bb + 0.10) / (p_pv_bb + 0.10))
        if len(wc) == 2 and rng.random() < 0.65:
            _assign_block(wc, bias_w)
        else:
            for cid in wc:
                _assign_block([cid], bias_w)

    for r in rng.permutation(NUM_LEVELS).tolist():
        cids_r = []
        for s in range(4):
            cid = s * NUM_LEVELS + int(r)
            if cid == w_idx:
                continue
            for _ in range(int(rem_pool[cid])):
                cids_r.append(cid)
        if len(cids_r) == 3 and rng.random() < p_keep_triple:
            _assign_block(cids_r, 0.0)
        elif len(cids_r) == 2 and rng.random() < p_keep_pair:
            _assign_block(cids_r, 0.0)

    if rem_n > 0 or rem_p > 0:
        flat_rem = np.repeat(np.arange(CARD_DIM, dtype=np.int32), rem_pool)
        if int(flat_rem.size) != (rem_n + rem_p):
            raise RuntimeError(f"Internal cohesive block accounting error: {flat_rem.size} != {rem_n}+{rem_p}")
        perm = rng.permutation(flat_rem)
        if rem_n > 0:
            nh += np.bincount(perm[:rem_n], minlength=CARD_DIM).astype(np.int32)
        if rem_p > 0:
            ph += np.bincount(perm[rem_n:], minlength=CARD_DIM).astype(np.int32)

    nh_u8 = nh.astype(np.uint8)
    ph_u8 = ph.astype(np.uint8)
    assert int(nh_u8.sum()) == int(next_c) and int(ph_u8.sum()) == int(prev_c)
    assert np.array_equal(nh_u8.astype(np.int32) + ph_u8.astype(np.int32), enemy_unseen_54.astype(np.int32))
    return nh_u8, ph_u8


def _compute_public_history_consistency_vec(
    pass_events: list[PublicPassEvent],
    feat_nx: dict[str, np.ndarray],
    feat_pv: dict[str, np.ndarray],
    nx_1t: np.ndarray,
    pv_1t: np.ndarray,
    lvl_idx: int,
) -> np.ndarray:
    p = int(feat_nx["has_bomb"].shape[0])
    score = np.zeros((p,), dtype=np.float64)
    if not pass_events:
        return score

    str_lut = _level_rank_strength_lut(int(lvl_idx))
    pen_nx = np.zeros((p,), dtype=np.float64)
    pen_pv = np.zeros((p,), dtype=np.float64)

    for ev in pass_events:
        feat = feat_nx if ev.enemy_rel == 0 else feat_pv
        one_t = nx_1t if ev.enemy_rel == 0 else pv_1t
        pen = pen_nx if ev.enemy_rel == 0 else pen_pv

        if ev.holder_is_our_team and ev.trick_kind < KIND_BOMB_IDX and ev.holder_cards_rem <= 6 and ev.enemy_cards_rem >= 4:
            pen -= 0.75 * feat["has_bomb"]
            if ev.holder_cards_rem <= 3:
                pen -= 0.45 * feat["has_big_bomb"]

        if (
            ev.holder_is_our_team
            and ev.trick_kind == KIND_SINGLE_IDX
            and ev.enemy_cards_rem <= 6
            and ev.holder_cards_rem <= 8
        ):
            t_str = 13 if ev.trick_rank == 13 else (14 if ev.trick_rank == 14 else int(str_lut[min(12, max(0, ev.trick_rank))]))
            if t_str <= 9:
                pen -= 0.40 * (feat["max_single_str"] > t_str).astype(np.float64)

        if ev.holder_is_our_team and ev.trick_kind < KIND_BOMB_IDX and ev.enemy_cards_rem <= 5:
            pen -= 0.50 * one_t

    score += np.clip(pen_nx, -2.5, 0.0) + np.clip(pen_pv, -2.5, 0.0)
    return score


def _make_uniform_pool(
    enemy_unseen_54: np.ndarray,
    next_c: int,
    n_pool: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    flat_eu = np.repeat(np.arange(CARD_DIM, dtype=np.uint8), enemy_unseen_54)
    nh_pool = np.zeros((int(n_pool), CARD_DIM), dtype=np.uint8)
    for j in range(int(n_pool)):
        perm = rng.permutation(flat_eu)
        nh_pool[j] = np.bincount(perm[: int(next_c)], minlength=CARD_DIM).astype(np.uint8)
    ph_pool = (enemy_unseen_54[None, :] - nh_pool).astype(np.uint8)
    return nh_pool, ph_pool


def sample_w_m2_struct_worlds(
    cpp: Any,
    ctx: PublicRootContext,
    *,
    m2_owner_probs_54: np.ndarray,
    m2_threat_probs_14: np.ndarray,
    m_small: int = 4,
    m_large: int = 6,
    pool_size: int = 384,
    temp: float = 1.15,
    seed: int = 6_000_001,
) -> dict[str, Any]:
    """Bomb/structure-preserving + 14-dim M2 threat + public-history-consistent SIR (ZERO peeking)."""
    rng = np.random.default_rng(int(seed))
    p_tot = max(int(m_large) * 4, int(pool_size))
    n_unif = p_tot // 2
    n_coh = p_tot - n_unif

    nh_u, ph_u = _make_uniform_pool(ctx.enemy_unseen_54, ctx.next_c, n_unif, rng)
    nh_c = np.zeros((n_coh, CARD_DIM), dtype=np.uint8)
    ph_c = np.zeros((n_coh, CARD_DIM), dtype=np.uint8)
    for j in range(n_coh):
        nh_c[j], ph_c[j] = _sample_cohesive_2enemy_partition(
            ctx.enemy_unseen_54,
            ctx.next_c,
            ctx.prev_c,
            ctx.lvl_idx,
            m2_owner_probs_54,
            m2_threat_probs_14,
            rng,
        )

    nh_pool = np.concatenate([nh_u, nh_c], axis=0)
    ph_pool = np.concatenate([ph_u, ph_c], axis=0)

    p_own = np.clip(np.asarray(m2_owner_probs_54, dtype=np.float64), 0.03, 0.97)
    prior_logit = math.log((float(ctx.next_c) + 1e-4) / (float(ctx.prev_c) + 1e-4))
    co_res = np.clip(np.log(p_own / (1.0 - p_own)) - prior_logit, -3.5, 3.5)
    ll_card_raw = nh_pool.astype(np.float64) @ co_res
    ll_card = (ll_card_raw - float(np.mean(ll_card_raw))) / max(1.0, float(np.std(ll_card_raw)) + 1e-6)
    ll_card = np.clip(ll_card, -3.0, 3.0)

    feat_nx = compute_exact_hand_threats_and_structure_vec(nh_pool, ctx.lvl_idx)
    feat_pv = compute_exact_hand_threats_and_structure_vec(ph_pool, ctx.lvl_idx)
    p_th = np.clip(np.asarray(m2_threat_probs_14, dtype=np.float64), 0.03, 0.97)

    y10 = np.column_stack(
        [
            feat_nx["has_bomb"],
            feat_nx["has_sf"],
            feat_nx["has_big_bomb"],
            feat_nx["has_high_ctrl"],
            feat_nx["has_5card_combo"],
            feat_pv["has_bomb"],
            feat_pv["has_sf"],
            feat_pv["has_big_bomb"],
            feat_pv["has_high_ctrl"],
            feat_pv["has_5card_combo"],
        ]
    )
    p10 = np.array(
        [p_th[2], p_th[3], p_th[4], p_th[5], p_th[6], p_th[9], p_th[10], p_th[11], p_th[12], p_th[13]],
        dtype=np.float64,
    )
    w10 = np.array([1.7, 1.0, 1.4, 0.9, 0.8, 1.7, 1.0, 1.4, 0.9, 0.8], dtype=np.float64)
    ll_th10 = ((y10 * np.log(p10[None, :]) + (1.0 - y10) * np.log(1.0 - p10[None, :])) * w10[None, :]).sum(axis=1)

    nx_1t = _check_exact_1t_vec(cpp, nh_pool, ctx.lvl_idx, ctx.next_c)
    pv_1t = _check_exact_1t_vec(cpp, ph_pool, ctx.lvl_idx, ctx.prev_c)
    ll_1t = np.zeros((p_tot,), dtype=np.float64)
    if 1 <= ctx.next_c <= 6:
        ll_1t += 1.4 * (nx_1t * math.log(float(p_th[0])) + (1.0 - nx_1t) * math.log(1.0 - float(p_th[0])))
    if 1 <= ctx.prev_c <= 6:
        ll_1t += 1.4 * (pv_1t * math.log(float(p_th[7])) + (1.0 - pv_1t) * math.log(1.0 - float(p_th[7])))

    exp_tot_bombs = float(p_th[2] + p_th[9] + 0.55 * (p_th[4] + p_th[11]))
    tot_bombs = feat_nx["est_bomb_cnt"] + feat_pv["est_bomb_cnt"]
    bomb_cal_pen = -0.55 * np.square(tot_bombs - exp_tot_bombs)
    mean_meld = 0.5 * (feat_nx["meld_frac"] + feat_pv["meld_frac"])
    mean_iso = (feat_nx["iso_low_singles"] + feat_pv["iso_low_singles"]) / max(1.0, float(ctx.next_c + ctx.prev_c))
    ll_struct = bomb_cal_pen + 2.4 * mean_meld - 1.6 * mean_iso

    ll_hist = _compute_public_history_consistency_vec(
        ctx.enemy_pass_events, feat_nx, feat_pv, nx_1t, pv_1t, ctx.lvl_idx
    )

    total_log_w = 1.15 * ll_card + 0.85 * (ll_th10 + ll_1t) + 0.70 * ll_struct + 0.75 * ll_hist
    hashes = [nh_pool[j].tobytes() for j in range(p_tot)]

    sel_idxs, ess = _draw_nested_gumbel_topk_distinct(
        total_log_w, hashes, m_small=int(m_small), m_large=int(m_large), rng=rng, temperature=float(temp)
    )
    sel_nh = [nh_pool[i].copy() for i in sel_idxs]
    sel_ph = [ph_pool[i].copy() for i in sel_idxs]
    tables = [build_verified_table_from_public_ctx(cpp, ctx, nh, ph) for nh, ph in zip(sel_nh, sel_ph)]
    coh_frac = float(np.mean([1.0 if i >= n_unif else 0.0 for i in sel_idxs]))
    return {
        "sampler": "W_m2_struct",
        "tables": tables,
        "nh_list": sel_nh,
        "ph_list": sel_ph,
        "ess": round(ess, 2),
        "pool_size": int(p_tot),
        "selected_from_cohesive_proposal_frac": round(coh_frac, 4),
    }


__all__ = [
    "GateCheckResult",
    "PublicPassEvent",
    "PublicRootContext",
    "build_verified_table_from_public_ctx",
    "check_4p_selective_guard_trigger",
    "compute_actor_signed_g_from_finish_order",
    "compute_exact_hand_threats_and_structure_vec",
    "compute_legal_actions_hash64",
    "is_3p_perfect_info",
    "normalize_finish_order",
    "sample_w_m2_struct_worlds",
    "select_4p_guard_k4_candidates",
    "select_action_paired_diff_lcb",
    "select_structured_wide_candidates",
]
