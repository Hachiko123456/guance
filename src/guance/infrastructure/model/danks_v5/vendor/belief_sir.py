"""Pure-NumPy Bayesian Mixture Posterior World Sampler (Zero C++ Changes, Zero PyTorch).

Combines ``DualBeliefNetV1`` calibrated predictions:
  1. **Head 1 (54-Card Suit-Level Ownership Posterior)**:
     Weights candidate splits by exact card log-likelihood ratio ``H_next @ co_res``.
  2. **Head 2 (Calibrated 1-Turn Finish + Bomb/Control Threat Posterior)**:
     Solves the combinatorial support-collapse bug of uniform sampling (where random 5-card
     draws form a legal 1-turn finish only ~1.75% of the time vs ~58.5% in real Tencent play!)
     via **Exact Mixture Proposal Importance Sampling**:
       - Enumerates legal `short_c`-card 1-turn finish combos physically constructible from
         `enemy_unseen_54` (exact logical conditioning; if 0 exist, `P_exact(1t) = 0`).
       - Allocates `k_1t = round(M * P_cal(1t_finish))` stratified worlds drawn from those
         legal combos weighted by Head 1 card-ownership likelihood.
       - Allocates the remaining `M - k_1t` worlds via fast NumPy SIR weighted by Head 1
         card-ownership + Head 2 bomb/control threat likelihood.

Strictly Zero-Peeking:
  - Takes ONLY `enemy_unseen_54` (public unseen minus partner hand), public counts,
    `level_idx`, `DualBeliefNetV1` outputs, and public deterministic seed.
  - Strictly invariant to any hidden enemy hand permutation.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from guance.infrastructure.model.danks_v5.vendor.schema import (
    BJ_CARD_IDX,
    CARD_DIM,
    KIND_PASS_IDX,
    PASS_RANK_IDX,
    RJ_CARD_IDX,
    wild_card_idx,
)


def derive_mixture_seed(
    *,
    deal_seed: int,
    mirror_id: int,
    step_count: int,
    seat: int,
    salt: int = 0,
) -> int:
    """Strictly deterministic 63-bit seed derived ONLY from public identifiers."""
    raw = (
        f"mix_sir_v1:{int(deal_seed)}:{int(mirror_id)}:{int(step_count)}:{int(seat)}:{int(salt)}"
    ).encode("ascii")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little") & 0x7FFF_FFFF_FFFF_FFFF


def _fast_bomb_and_ctrl_flags_vec(hands_54: np.ndarray, lvl_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy `(has_bomb, has_big_bomb, has_high_ctrl)` for `[P, 54]` uint8 hands (<0.02ms)."""
    w_idx = wild_card_idx(int(lvl_idx))
    p = int(hands_54.shape[0])
    w_cnt = hands_54[:, w_idx].astype(np.int32)
    bj = hands_54[:, BJ_CARD_IDX].astype(np.int32)
    rj = hands_54[:, RJ_CARD_IDX].astype(np.int32)
    is_fk = (bj == 2) & (rj == 2)

    # Reshape 52 suited cards into [P, 4, 13], zero out wild slot so it isn't double-counted
    suited = hands_54[:, :52].copy()
    suited[:, w_idx] = 0
    rank_cnts = suited.reshape(p, 4, 13).sum(axis=1)  # [P, 13]
    max_r = rank_cnts.max(axis=1) + w_cnt  # max bomb length achievable with wilds
    has_bomb = (max_r >= 4) | is_fk
    has_big_bomb = (max_r >= 5) | is_fk
    lvl_plain = rank_cnts[:, int(lvl_idx)]
    has_high_ctrl = (bj + rj + w_cnt + lvl_plain) >= 2
    return has_bomb.astype(np.float64), has_big_bomb.astype(np.float64), has_high_ctrl.astype(np.float64)


def _stratified_select_distinct(weights: np.ndarray, k: int, u0_seed: int) -> list[int]:
    """Deterministic stratified systematic selection of `k` distinct indices from `weights`."""
    n = int(weights.shape[0])
    if k <= 0 or n == 0:
        return []
    k_eff = min(int(k), n)
    w = np.asarray(weights, dtype=np.float64)
    w_sum = float(w.sum())
    if not math.isfinite(w_sum) or w_sum <= 1e-12:
        w = np.full((n,), 1.0 / float(n), dtype=np.float64)
    else:
        w = w / w_sum

    order = np.argsort(-w, kind="mergesort")
    w_sorted = w[order]
    cdf = np.cumsum(w_sorted)
    cdf[-1] = 1.0

    u0 = ((int(u0_seed) % 10000) + 0.5) / (10000.0 * float(k_eff))
    chosen: list[int] = []
    used: set[int] = set()
    for i in range(k_eff):
        u = min(0.999999, u0 + float(i) / float(k_eff))
        pos = min(n - 1, max(0, int(np.searchsorted(cdf, u, side="left"))))
        cand = int(order[pos])
        if cand in used:
            best_alt = None
            for delta in range(1, n):
                for alt_p in (pos + delta, pos - delta):
                    if 0 <= alt_p < n:
                        alt_idx = int(order[alt_p])
                        if alt_idx not in used:
                            best_alt = alt_idx
                            break
                if best_alt is not None:
                    break
            if best_alt is not None:
                cand = best_alt
        used.add(cand)
        chosen.append(cand)
    return chosen


def sample_mixture_posterior_enemy_hands(
    *,
    cpp: Any,
    enemy_unseen_54: np.ndarray,
    next_c: int,
    prev_c: int,
    lvl_idx: int,
    deal_seed: int,
    mirror_id: int,
    step_count: int,
    seat: int,
    m_worlds: int,
    card_owner_logits_54: np.ndarray,
    enemy_threat_logits_14: np.ndarray,
    t_card: float = 1.25,
    t_threat: float = 1.35,
    platt_1t_a: float = 0.4662,
    platt_1t_b: float = 0.0057,
    beta_card: float = 0.65,
    beta_threat: float = 0.80,
    enable_1t_mixture: bool = True,
    max_1t_short_cards: int = 6,
    n_pool: int = 32,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, float]]:
    """Sample `m_worlds` conserved `(next_hand_54, prev_hand_54)` uint8 pairs from the
    calibrated Bayesian mixture posterior.
    """
    eu = np.asarray(enemy_unseen_54, dtype=np.uint8).reshape(CARD_DIM)
    nc = int(next_c)
    pc = int(prev_c)
    assert int(eu.sum()) == nc + pc, f"Conservation mismatch: unseen={int(eu.sum())} vs {nc}+{pc}"

    if nc <= 0:
        pair = (np.zeros(CARD_DIM, dtype=np.uint8), eu.copy())
        return [(pair[0].copy(), pair[1].copy()) for _ in range(max(1, int(m_worlds)))], {"k_1t": 0.0, "p_1t_short": 0.0}
    if pc <= 0:
        pair = (eu.copy(), np.zeros(CARD_DIM, dtype=np.uint8))
        return [(pair[0].copy(), pair[1].copy()) for _ in range(max(1, int(m_worlds)))], {"k_1t": 0.0, "p_1t_short": 0.0}

    prior_logit = math.log((float(nc) + 1e-4) / (float(pc) + 1e-4))
    co_raw = np.asarray(card_owner_logits_54, dtype=np.float64).reshape(CARD_DIM)
    co_res = np.clip((co_raw - prior_logit) / max(1e-4, float(t_card)), -3.5, 3.5)

    th_raw = np.asarray(enemy_threat_logits_14, dtype=np.float64).reshape(14)
    p_th = 1.0 / (1.0 + np.exp(-np.clip(th_raw / max(1e-4, float(t_threat)), -15.0, 15.0)))
    p_th = np.clip(p_th, 0.02, 0.98)

    p_1t_next = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, float(platt_1t_a) * float(th_raw[0]) + float(platt_1t_b)))))
    p_1t_prev = 1.0 / (1.0 + math.exp(-max(-15.0, min(15.0, float(platt_1t_a) * float(th_raw[7]) + float(platt_1t_b)))))

    results: list[tuple[np.ndarray, np.ndarray]] = []
    used_sigs: set[bytes] = set()

    # Step 1: Exact 1-Turn Finish Mixture Component when an opponent has 2..max_1t_short_cards cards
    short_is_next: bool | None = None
    short_c = min(nc, pc)
    p_1t_short = 0.0
    k_1t_target = 0
    n_legal_1t_combos = 0

    if enable_1t_mixture and 2 <= short_c <= int(max_1t_short_cards):
        if nc < pc:
            short_is_next = True
            p_1t_short = p_1t_next
        elif pc < nc:
            short_is_next = False
            p_1t_short = p_1t_prev
        else:
            short_is_next = bool(p_1t_next >= p_1t_prev)
            p_1t_short = p_1t_next if short_is_next else p_1t_prev

        meta_u, cf_u, co_u = cpp.generate_canonical_actions(
            eu, int(lvl_idx), True, KIND_PASS_IDX, PASS_RANK_IDX, 0
        )
        fin_idxs = np.flatnonzero(meta_u[:, 2] == short_c)
        if fin_idxs.size > 0:
            # Deduplicate legal `short_c`-card multisets
            unique_hands: list[np.ndarray] = []
            seen_h: set[bytes] = set()
            for fi in fin_idxs:
                lo, hi = int(co_u[fi]), int(co_u[fi + 1])
                h_cand = np.zeros(CARD_DIM, dtype=np.uint8)
                for j in range(lo, hi):
                    h_cand[int(cf_u[j])] += 1
                sig = h_cand.tobytes()
                if sig not in seen_h:
                    seen_h.add(sig)
                    unique_hands.append(h_cand)
            n_legal_1t_combos = len(unique_hands)
            k_1t_target = min(int(m_worlds), int(round(float(m_worlds) * p_1t_short)))
            if k_1t_target > 0:
                h_mat = np.stack(unique_hands, axis=0).astype(np.float64)
                sign_short = 1.0 if short_is_next else -1.0
                # Score each legal 1T combo purely by Head-1 card ownership log-likelihood!
                scores = float(beta_card) * (h_mat @ (sign_short * co_res))
                scores -= scores.max()
                w_combos = np.exp(np.clip(scores, -8.0, 0.0))
                w_combos /= max(1e-12, float(w_combos.sum()))
                if n_legal_1t_combos >= k_1t_target:
                    sel_c = _stratified_select_distinct(
                        w_combos,
                        k_1t_target,
                        derive_mixture_seed(deal_seed=deal_seed, mirror_id=mirror_id, step_count=step_count, seat=seat, salt=1),
                    )
                else:
                    # Preserve exact posterior mass `k_1t_target / M` via systematic quantiles with replacement
                    # when fewer than `k_1t_target` unique legal combos exist in `enemy_unseen`.
                    order_c = np.argsort(-w_combos, kind="mergesort")
                    cdf_c = np.cumsum(w_combos[order_c])
                    cdf_c[-1] = 1.0
                    u0_s = derive_mixture_seed(deal_seed=deal_seed, mirror_id=mirror_id, step_count=step_count, seat=seat, salt=1)
                    u0_c = ((u0_s % 10000) + 0.5) / (10000.0 * float(k_1t_target))
                    sel_c = [
                        int(order_c[min(n_legal_1t_combos - 1, max(0, int(np.searchsorted(cdf_c, min(0.999999, u0_c + i / float(k_1t_target)), side="left"))))])
                        for i in range(k_1t_target)
                    ]
                for ci in sel_c:
                    sh_54 = unique_hands[ci]
                    oh_54 = (eu - sh_54).astype(np.uint8)
                    nh_54, ph_54 = (sh_54, oh_54) if short_is_next else (oh_54, sh_54)
                    results.append((nh_54, ph_54))
                    used_sigs.add(nh_54.tobytes())

    # Step 2: Remaining `m_worlds - len(results)` worlds via Fast NumPy Card + Bomb-Threat SIR
    m_rem = int(m_worlds) - len(results)
    ess = float(n_pool)
    if m_rem > 0:
        flat_eu = np.repeat(np.arange(CARD_DIM, dtype=np.uint8), eu)
        pool_seed = derive_mixture_seed(
            deal_seed=deal_seed, mirror_id=mirror_id, step_count=step_count, seat=seat, salt=2
        )
        rng = np.random.default_rng(pool_seed)
        n_p = max(m_rem * 4, int(n_pool))
        h_next_pool = np.zeros((n_p, CARD_DIM), dtype=np.uint8)
        for j in range(n_p):
            perm = rng.permutation(flat_eu)
            h_next_pool[j] = np.bincount(perm[:nc], minlength=CARD_DIM).astype(np.uint8)
        h_prev_pool = (eu[None, :] - h_next_pool).astype(np.uint8)

        # Head-1 Card Ownership Log-Likelihood Ratio
        ll_card = h_next_pool.astype(np.float64) @ co_res
        ll_card -= ll_card.mean()
        ll_card = np.clip(ll_card, -3.5, 3.5)

        # Head-2 Fast Vectorized Bomb/Control Threat Log-Likelihood Ratio
        nb, nbb, nctrl = _fast_bomb_and_ctrl_flags_vec(h_next_pool, lvl_idx)
        pb, pbb, pctrl = _fast_bomb_and_ctrl_flags_vec(h_prev_pool, lvl_idx)
        th6 = np.column_stack([nb, nbb, nctrl, pb, pbb, pctrl])  # [P, 6]
        p6 = np.array([p_th[2], p_th[4], p_th[5], p_th[9], p_th[11], p_th[12]], dtype=np.float64)
        q6 = np.clip((th6.sum(axis=0) + 1.0) / (float(n_p) + 2.0), 0.02, 0.98)
        w6 = np.array([0.8, 0.9, 0.4, 0.8, 0.9, 0.4], dtype=np.float64)
        lr_pos = np.clip(np.log(p6 / q6), -2.0, 2.0)
        lr_neg = np.clip(np.log((1.0 - p6) / (1.0 - q6)), -2.0, 2.0)
        ll_th = ((th6 * lr_pos + (1.0 - th6) * lr_neg) * w6[None, :]).sum(axis=1)
        ll_th -= ll_th.mean()
        ll_th = np.clip(ll_th, -3.5, 3.5)

        log_w = float(beta_card) * ll_card + float(beta_threat) * ll_th
        log_w -= log_w.max()
        w_pool = np.exp(np.clip(log_w, -10.0, 0.0))
        w_pool /= max(1e-12, float(w_pool.sum()))
        ess = float(1.0 / max(1e-12, float(np.sum(w_pool * w_pool))))

        sel_p = _stratified_select_distinct(
            w_pool,
            m_rem,
            derive_mixture_seed(deal_seed=deal_seed, mirror_id=mirror_id, step_count=step_count, seat=seat, salt=3),
        )
        for pi in sel_p:
            nh_54 = h_next_pool[pi]
            ph_54 = h_prev_pool[pi]
            results.append((nh_54, ph_54))

    # Interleave 1T and non-1T worlds across Wave 1 (worlds 0..1) and Wave 2 (worlds 2..3)
    # so Wave-1 Cauchy pruning sees a balanced representative slice of the posterior!
    if 0 < k_1t_target < len(results) and len(results) >= 4:
        # e.g. [1t, non1t, 1t, non1t] when k=2; [1t, non1t, 1t, 1t] when k=3; [1t, non1t, non1t, non1t] when k=1
        part_1t = results[:k_1t_target]
        part_rem = results[k_1t_target:]
        interleaved: list[tuple[np.ndarray, np.ndarray]] = []
        i1, i2 = 0, 0
        while i1 < len(part_1t) or i2 < len(part_rem):
            if i1 < len(part_1t):
                interleaved.append(part_1t[i1])
                i1 += 1
            if i2 < len(part_rem):
                interleaved.append(part_rem[i2])
                i2 += 1
        results = interleaved

    diag = {
        "k_1t": float(k_1t_target),
        "n_legal_1t_combos": float(n_legal_1t_combos),
        "p_1t_short": round(float(p_1t_short), 4),
        "p_1t_next": round(float(p_1t_next), 4),
        "p_1t_prev": round(float(p_1t_prev), 4),
        "ess": round(float(ess), 2),
    }
    return results, diag


def build_fast_table_with_enemy_hands(
    *,
    cpp: Any,
    lvl_idx: int,
    first_player: int,
    my_seat: int,
    hands_54: np.ndarray,
    played_by_seat_54: np.ndarray,
    history_steps: list[tuple[int, int, list[int]]],
    next_hand_54: np.ndarray,
    prev_hand_54: np.ndarray,
) -> Any:
    """Reconstruct an exact C++ ``FastTable`` with custom conserved enemy hands (zero C++ edits, ~0.07ms)."""
    e1 = (int(my_seat) + 1) % 4
    e2 = (int(my_seat) + 3) % 4
    dealt = np.zeros((4, 27), dtype=np.uint8)
    for s in range(4):
        rem = next_hand_54 if s == e1 else (prev_hand_54 if s == e2 else hands_54[s])
        tot54 = rem.astype(np.int32) + played_by_seat_54[s].astype(np.int32)
        cards = np.repeat(np.arange(CARD_DIM, dtype=np.uint8), tot54)
        if len(cards) != 27:
            raise ValueError(f"Seat {s} reconstructed hand length {len(cards)} != 27")
        dealt[s] = cards
    w = cpp.FastTable()
    w.reset_from_hands(int(lvl_idx), int(first_player), dealt, 0)
    for k, r, cids in history_steps:
        w.step_explicit_cards(int(k), int(r), cids, False)
    w.refresh_legal_actions()
    return w


__all__ = [
    "build_fast_table_with_enemy_hands",
    "derive_mixture_seed",
    "sample_mixture_posterior_enemy_hands",
]
