"""Pure-Python / NumPy parity fallback & convenience helpers for DanKS-DualNative-9M (`danks_v5_dual_native_v2`).

Vendored from DanKS `versions/v5/DanKS_v5/core/dual_native_features.py` for zero-PyTorch ONNX
inference in Guance. Uses `native_loader.load_native_extension()` lazily inside `_exact_1t_2t_py`
and falls back cleanly to the vendored pure-Python `Moves` + `deduplicate_legal_actions` engine
when `GUANCE_DANKS_NATIVE=0`.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from guance.infrastructure.model.danks_v5.vendor.dual_native_schema import (
    DN_ACT_OFFSET_EXACT_3P_RESP,
    DN_ACT_OFFSET_PARTNER_COST,
    DN_ACT_OFFSET_POOL_BOUNDS,
    DN_ACT_OFFSET_TEAM_COMP,
    DN_STATE_COL_BOMB_ASYM,
    DN_STATE_COL_COMP_PT_ACTIVE,
    DN_STATE_COL_CTRL_ASYM,
    DN_STATE_COL_FLAG_ONE_ENEMY,
    DN_STATE_COL_FLAG_ONLY_NEXT,
    DN_STATE_COL_FLAG_ONLY_PREV,
    DN_STATE_COL_FLAG_PARTNER_ACTIVE,
    DN_STATE_COL_IS_ATTACKER,
    DN_STATE_COL_IS_SUPPORTER,
    DN_STATE_COL_RACE_ADV,
    DN_STATE_COL_ROLE_DIFF,
    DN_STATE_OFFSET_ENEMY_FEAS,
    DN_STATE_OFFSET_EXACT_3P_THREATS,
    DN_STATE_OFFSET_LANE_MATCH_7,
    DN_STATE_OFFSET_PARTNER_COMBO,
    DN_STATE_OFFSET_PARTNER_COV,
    DN_STATE_OFFSET_PT_DOM_7,
    DN_STATE_OFFSET_PT_VULN_7,
    DN_STATE_OFFSET_SELF_COMBO,
    DN_STATE_OFFSET_SELF_COV,
    DUAL_NATIVE_ACTION_DIM,
    DUAL_NATIVE_SCHEMA_SHA256,
    DUAL_NATIVE_SCHEMA_VERSION,
    DUAL_NATIVE_STATE_DIM,
)
from guance.infrastructure.model.danks_v5.vendor.features import estimate_hand_turns_batch
from guance.infrastructure.model.danks_v5.vendor.schema import (
    ACE_RANK_IDX,
    BJ_CARD_IDX,
    CARD_DIM,
    CARD_TO_IDX,
    HEART_SUIT_IDX,
    IDX_TO_CARD,
    IS_BOMB_KIND_LUT,
    KIND_BOMB_IDX,
    KIND_FOUR_KINGS_IDX,
    KIND_PAIR_IDX,
    KIND_PASS_IDX,
    KIND_SINGLE_IDX,
    KIND_STRAIGHT_FLUSH_IDX,
    KIND_STRAIGHT_IDX,
    KIND_STRAIGHT_PAIR_IDX,
    KIND_STRAIGHT_TRIPLE_IDX,
    KIND_TRIPLE_IDX,
    KIND_TRIPLE_PLUS_IDX,
    LEVEL_RANK_STRENGTH,
    NATURAL_RANKS,
    NUM_LEVELS,
    PASS_RANK_IDX,
    RJ_CARD_IDX,
    SEQUENCE_KIND_INDICES,
    STRAIGHT_WINDOWS_IDX,
)

_SP_WINS: tuple[tuple[int, int, int], ...] = (
    (12, 0, 1), (0, 1, 2), (1, 2, 3), (2, 3, 4),
    (3, 4, 5), (4, 5, 6), (5, 6, 7), (6, 7, 8),
    (7, 8, 9), (8, 9, 10), (9, 10, 11), (10, 11, 12),
)
_ST_WINS: tuple[tuple[int, int], ...] = (
    (12, 0), (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
    (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 12),
)
_FLUSH_WIN_MASKS: tuple[int, ...] = tuple(
    sum(1 << int(r) for r in win) for win in STRAIGHT_WINDOWS_IDX
)


def _decompose_hand(hand_54: np.ndarray, lvl_idx: int) -> tuple[np.ndarray, list[int], int, int, int, int]:
    w_idx = HEART_SUIT_IDX * NUM_LEVELS + int(lvl_idx)
    h = np.asarray(hand_54, dtype=np.int32).reshape(CARD_DIM)
    nat_rank_cnt = np.zeros((NUM_LEVELS,), dtype=np.int32)
    suit_mask = [0, 0, 0, 0]
    for s in range(4):
        sm = 0
        base = s * NUM_LEVELS
        for r in range(NUM_LEVELS):
            c = base + r
            n = int(h[c])
            if n > 0 and c != w_idx:
                nat_rank_cnt[r] += n
                sm |= 1 << r
        suit_mask[s] = sm
    wilds = int(h[w_idx])
    bj = int(h[BJ_CARD_IDX])
    rj = int(h[RJ_CARD_IDX])
    total = int(h.sum())
    return nat_rank_cnt, suit_mask, wilds, bj, rj, total


def _strict_higher_bits_15(mask: int, slot: int) -> int:
    if slot < 0 or slot >= 14:
        return 0
    return mask & (0x7FFF & ~((1 << (slot + 1)) - 1))


def _nonbomb_kind_masks_7_py(
    rank_nw: np.ndarray,
    bj: int,
    rj: int,
    wilds: int,
    total_cards: int,
    suit_mask: list[int] | None,
    lvl_idx: int,
    exclude_plain_sf: bool,
) -> list[int]:
    out = [0] * 7
    lvl_nw = [0] * NUM_LEVELS
    rank_pres = 0
    for r in range(NUM_LEVELS):
        c = int(rank_nw[r])
        lvl_nw[int(LEVEL_RANK_STRENGTH[lvl_idx, r])] = c
        if c > 0:
            rank_pres |= 1 << r

    m_s = m_p = m_t = 0
    for ls in range(12):
        c = lvl_nw[ls]
        if c >= 1:
            m_s |= 1 << ls
            if c + wilds >= 2:
                m_p |= 1 << ls
            if c + wilds >= 3:
                m_t |= 1 << ls
    c12 = lvl_nw[12] + wilds
    if c12 >= 1:
        m_s |= 1 << 12
    if c12 >= 2:
        m_p |= 1 << 12
    if c12 >= 3:
        m_t |= 1 << 12
    if bj >= 1:
        m_s |= 1 << 13
    if rj >= 1:
        m_s |= 1 << 14
    if bj >= 2:
        m_p |= 1 << 13
    if rj >= 2:
        m_p |= 1 << 14
    out[0], out[1], out[2] = m_s, m_p, m_t

    if total_cards >= 5:
        m_str = 0
        for w, wm in enumerate(_FLUSH_WIN_MASKS):
            hits = (rank_pres & wm).bit_count()
            if hits >= 2 and hits + wilds >= 5:
                ok = True
                if exclude_plain_sf and suit_mask is not None:
                    suits_in_win = sum(1 for s in range(4) if (suit_mask[s] & wm) != 0)
                    ok = suits_in_win >= 2
                if ok:
                    m_str |= 1 << (w + 3)
        out[3] = m_str

        has_jp = bj >= 2 or rj >= 2
        c_cap2 = [min(lvl_nw[ls], 2) for ls in range(NUM_LEVELS)]
        kicker_mask = 0
        for ls in range(NUM_LEVELS):
            if lvl_nw[ls] >= 1 and c_cap2[ls] + wilds >= 2:
                kicker_mask |= 1 << ls
        m_tp = 0
        for ls in range(NUM_LEVELS):
            c = lvl_nw[ls]
            if c < 1:
                continue
            ok = has_jp and (c + wilds >= 3)
            if not ok and c >= 3 and (kicker_mask & ~(1 << ls)) != 0:
                ok = True
            if not ok:
                for o in range(ls):
                    if lvl_nw[o] >= 1 and (c_cap2[ls] + c_cap2[o] + wilds >= 5):
                        ok = True
                        break
            if ok:
                m_tp |= 1 << ls
        out[4] = m_tp

    if total_cards >= 6:
        m_sp = 0
        for w, tup in enumerate(_SP_WINS):
            need = sum(max(0, 2 - int(rank_nw[r])) for r in tup)
            if need <= wilds:
                m_sp |= 1 << (w + 1)
        out[5] = m_sp

        m_st = 0
        for w, tup in enumerate(_ST_WINS):
            need = sum(max(0, 3 - int(rank_nw[r])) for r in tup)
            if need <= wilds:
                m_st |= 1 << w
        out[6] = m_st
    return out


def _est_turns_single(rank_nw: np.ndarray, bj: int, rj: int, wilds: int, total: int, lvl_idx: int) -> float:
    est, _, _ = estimate_hand_turns_batch(
        np.asarray(rank_nw, dtype=np.int32).reshape(1, NUM_LEVELS),
        np.asarray([bj], dtype=np.int32),
        np.asarray([rj], dtype=np.int32),
        np.asarray([wilds], dtype=np.int32),
        np.asarray([total], dtype=np.int32),
        int(lvl_idx),
    )
    return float(est[0])


def _hand_summary_py(
    rank_nw: np.ndarray, suit_mask: list[int], wilds: int, bj: int, rj: int, total: int, lvl_idx: int
) -> tuple[float, int, int]:
    if total == 0:
        return 0.0, 0, 0
    est = _est_turns_single(rank_nw, bj, rj, wilds, total, lvl_idx)
    nat4 = int(np.sum(rank_nw == 4))
    nat5 = int(np.sum(rank_nw == 5))
    nat6p = int(np.sum(rank_nw >= 6))
    has_w5 = bool(np.any((rank_nw > 0) & (rank_nw + wilds >= 5)))
    has_w4 = bool(np.any((rank_nw > 0) & (rank_nw + wilds >= 4)))
    has_fk = int(bj == 2 and rj == 2)
    feas_sf = sum(
        1 for s in range(4) for wm in _FLUSH_WIN_MASKS if ((suit_mask[s] & wm).bit_count() + wilds >= 5)
    )
    if has_fk:
        tier = 5
    elif nat6p > 0:
        tier = 4
    elif feas_sf > 0:
        tier = 3
    elif nat5 > 0 or has_w5:
        tier = 2
    elif nat4 > 0 or has_w4:
        tier = 1
    else:
        tier = 0
    total_bombs_sf = nat4 + nat5 + nat6p + has_fk + (1 if feas_sf > 0 else 0)
    return est, total_bombs_sf, tier


def _hand_cov_combo_py(
    rank_nw: np.ndarray, suit_mask: list[int], wilds: int, bj: int, rj: int, total: int, lvl_idx: int
) -> tuple[np.ndarray, np.ndarray]:
    cov = np.zeros((52,), dtype=np.float32)
    combo = np.zeros((12,), dtype=np.float32)
    if total == 0:
        return cov, combo
    nat_pres = 0
    skel_nat = 0
    singles = pairs = triples = bombs = 0
    for r in range(NUM_LEVELS):
        c = int(rank_nw[r])
        if c >= 1:
            nat_pres |= 1 << r
        if c == 1:
            singles += 1
        elif c == 2:
            pairs += 1
        elif c == 3:
            triples += 1
        elif c >= 4:
            bombs += 1
            skel_nat |= 1 << r

    str_cov_c = [0] * NUM_LEVELS
    str_feas_sum = 0
    for w, wm in enumerate(_FLUSH_WIN_MASKS):
        hits = (nat_pres & wm).bit_count()
        if hits >= 5:
            skel_nat |= wm
        if hits + wilds >= 5:
            str_feas_sum += 1
            for r in STRAIGHT_WINDOWS_IDX[w]:
                str_cov_c[int(r)] += 1

    sf_cov_c = [0] * NUM_LEVELS
    sf_feas_tot = 0
    for w, wm in enumerate(_FLUSH_WIN_MASKS):
        any_f = any_n = False
        for s in range(4):
            hits = (suit_mask[s] & wm).bit_count()
            if hits >= 5:
                any_n = True
            if hits + wilds >= 5:
                any_f = True
                sf_feas_tot += 1
        if any_n:
            skel_nat |= wm
        if any_f:
            for r in STRAIGHT_WINDOWS_IDX[w]:
                sf_cov_c[int(r)] += 1

    tube_cov_c = [0] * NUM_LEVELS
    tube_feas_sum = 0
    for tup in _SP_WINS:
        need = sum(max(0, 2 - int(rank_nw[r])) for r in tup)
        if need == 0:
            for r in tup:
                skel_nat |= 1 << r
        if need <= wilds:
            tube_feas_sum += 1
            for r in tup:
                tube_cov_c[r] += 1

    plate_cov_c = [0] * NUM_LEVELS
    plate_feas_sum = 0
    for tup in _ST_WINS:
        need = sum(max(0, 3 - int(rank_nw[r])) for r in tup)
        if need == 0:
            for r in tup:
                skel_nat |= 1 << r
        if need <= wilds:
            plate_feas_sum += 1
            for r in tup:
                plate_cov_c[r] += 1

    for r in range(NUM_LEVELS):
        cov[0 + r] = str_cov_c[r] / 5.0
        cov[13 + r] = sf_cov_c[r] / 5.0
        cov[26 + r] = tube_cov_c[r] / 3.0
        cov[39 + r] = plate_cov_c[r] / 2.0

    lvl_nw = [0] * NUM_LEVELS
    skel_lvl = [False] * NUM_LEVELS
    for r in range(NUM_LEVELS):
        ls = int(LEVEL_RANK_STRENGTH[lvl_idx, r])
        lvl_nw[ls] = int(rank_nw[r])
        skel_lvl[ls] = bool((skel_nat >> r) & 1)
    low_weak_s = sum(1 for ls in range(7) if not skel_lvl[ls] and lvl_nw[ls] == 1)
    low_weak_p = sum(1 for ls in range(7) if not skel_lvl[ls] and lvl_nw[ls] == 2)
    high_slots = (lvl_nw[11], lvl_nw[12] + wilds, bj, rj)
    high_ctrl_s = sum(1 for v in high_slots if v >= 1)
    high_ctrl_p = sum(1 for v in high_slots if v >= 2)

    combo[:] = [
        singles / 13.0,
        pairs / 13.0,
        triples / 13.0,
        bombs / 6.0,
        low_weak_s / 7.0,
        low_weak_p / 7.0,
        high_ctrl_s / 4.0,
        high_ctrl_p / 4.0,
        tube_feas_sum / 12.0,
        plate_feas_sum / 13.0,
        str_feas_sum / 10.0,
        sf_feas_tot / 10.0,
    ]
    return cov, combo


def _p24_rank_bk(sz: int, lvl_str: int) -> int:
    base = (70 + 20 * (sz - 6)) if sz >= 6 else (30 if sz == 5 else 10)
    return base + lvl_str


def _bomb_beat_key_py(kind: int, sz: int, rank: int, lvl_idx: int) -> int:
    if kind == KIND_FOUR_KINGS_IDX:
        return 100 << 16
    if kind == KIND_STRAIGHT_FLUSH_IDX:
        return (70 << 16) | rank
    ls = int(LEVEL_RANK_STRENGTH[lvl_idx, rank])
    if sz >= 6:
        tier = 80 + min(sz, 10)
        return (tier << 16) | (sz << 8) | ls
    if sz == 5:
        return (60 << 16) | (5 << 8) | ls
    return (50 << 16) | (sz << 8) | ls


def _canonical_free_lead_actions_py(hand_54_u8: np.ndarray, lvl_idx: int) -> list[tuple[int, ...]]:
    """Pure-Python fallback enumerator using vendored `Moves` + `deduplicate_legal_actions`."""
    from guance.infrastructure.model.danks_v3.vendor.guandan.engine.moves import Moves
    from guance.infrastructure.model.danks_v5.vendor.canonical import deduplicate_legal_actions

    lvl_label = NATURAL_RANKS[int(lvl_idx)]
    wild_label = f"H{lvl_label}"
    hand_labels: list[str] = []
    for cid in range(CARD_DIM):
        cnt = int(hand_54_u8[cid])
        if cnt > 0:
            lbl = IDX_TO_CARD[cid]
            hand_labels.extend([lbl] * cnt)
    if not hand_labels:
        return []
    hearts = sum(1 for c in hand_labels if c == wild_label)
    eng_hand = ["SB" if c == "BJ" else ("HR" if c == "RJ" else c) for c in hand_labels]
    moves = Moves()
    moves.parse_first_action(eng_hand, hearts, lvl_label)
    if not moves.action_list:
        return []
    canon = deduplicate_legal_actions(hand_labels, lvl_label, moves.action_list)
    return [tuple(CARD_TO_IDX[c] for c in act.cards) for act in canon if act.cards]


def _exact_1t_2t_py(hand_54_u8: np.ndarray, lvl_idx: int) -> tuple[bool, bool]:
    tot = int(np.sum(hand_54_u8))
    if tot <= 0 or tot > 10:
        return False, False
    if tot == 1:
        return True, True
    from guance.infrastructure.model.danks_v5.native_loader import load_native_extension

    cpp = load_native_extension()
    if cpp is not None:
        meta, cards_flat, card_offs = cpp.generate_canonical_actions(
            np.ascontiguousarray(hand_54_u8, dtype=np.uint8),
            int(lvl_idx),
            True,
            KIND_PASS_IDX,
            PASS_RANK_IDX,
            0,
        )
        if (meta[:, 2] == tot).any():
            return True, True
        if tot == 2:
            return False, True
        rem = hand_54_u8.astype(np.uint8, copy=True)
        for i in np.argsort(-meta[:, 2]):
            sz = int(meta[i, 2])
            if sz <= 0 or sz >= tot:
                continue
            rem_tot = tot - sz
            if rem_tot == 1:
                return False, True
            rem[:] = hand_54_u8
            for j in range(int(card_offs[i]), int(card_offs[i + 1])):
                rem[int(cards_flat[j])] -= 1
            m2, _, _ = cpp.generate_canonical_actions(rem, int(lvl_idx), True, KIND_PASS_IDX, PASS_RANK_IDX, 0)
            if (m2[:, 2] == rem_tot).any():
                return False, True
        return False, False

    acts = _canonical_free_lead_actions_py(hand_54_u8, int(lvl_idx))
    if any(len(cids) == tot for cids in acts):
        return True, True
    if tot == 2:
        return False, True
    for cids in sorted(acts, key=lambda x: -len(x)):
        sz = len(cids)
        if sz <= 0 or sz >= tot:
            continue
        rem_tot = tot - sz
        if rem_tot == 1:
            return False, True
        rem = hand_54_u8.astype(np.uint8, copy=True)
        for c in cids:
            rem[int(c)] -= 1
        a2 = _canonical_free_lead_actions_py(rem, int(lvl_idx))
        if any(len(x) == rem_tot for x in a2):
            return False, True
    return False, False


def encode_dual_native_features_py(
    my_hand_54_u8: np.ndarray,
    partner_hand_54_u8: np.ndarray,
    enemy_unseen_54_u8: np.ndarray,
    public_counts_rel_4: np.ndarray,
    lvl_idx: int,
    is_free_lead: bool,
    trick_kind: int,
    trick_rank: int,
    trick_size: int,
    last_player_rel: int,
    actions_meta_Nx3: np.ndarray,
    cards_flat_u8: np.ndarray,
    card_offsets_Np1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-Python/NumPy exact mirror of C++20 `encode_dual_native_features_raw` (< 1e-6 parity)."""
    lvl = int(lvl_idx)
    w_idx = HEART_SUIT_IDX * NUM_LEVELS + lvl
    my_h = np.asarray(my_hand_54_u8, dtype=np.uint8).reshape(CARD_DIM)
    pt_h = np.asarray(partner_hand_54_u8, dtype=np.uint8).reshape(CARD_DIM)
    en_h = np.asarray(enemy_unseen_54_u8, dtype=np.uint8).reshape(CARD_DIM)
    pub = [int(x) for x in np.asarray(public_counts_rel_4, dtype=np.int32).reshape(4)]
    my_c, nx_c, pt_c, pv_c = pub

    my_rc, my_sm, my_w, my_bj, my_rj, my_tot = _decompose_hand(my_h, lvl)
    pt_rc, pt_sm, pt_w, pt_bj, pt_rj, pt_tot = _decompose_hand(pt_h, lvl)
    en_rc, en_sm, en_w, en_bj, en_rj, en_tot = _decompose_hand(en_h, lvl)

    part_active = pt_tot > 0
    pt_act_f = 1.0 if part_active else 0.0
    only_next = nx_c > 0 and pv_c == 0
    only_prev = pv_c > 0 and nx_c == 0
    one_enemy = only_next or only_prev
    eff_free = bool(is_free_lead) or (int(trick_kind) == KIND_PASS_IDX) or (int(trick_size) == 0)
    trick_by_opp = (not eff_free) and (int(last_player_rel) in (1, 3))
    trick_by_partner = (not eff_free) and (int(last_player_rel) == 2)

    my_turns, my_bombs_raw, my_max_tier = _hand_summary_py(my_rc, my_sm, my_w, my_bj, my_rj, my_tot, lvl)
    pt_turns, pt_bombs_raw, pt_max_tier = _hand_summary_py(pt_rc, pt_sm, pt_w, pt_bj, pt_rj, pt_tot, lvl)

    my_m7 = _nonbomb_kind_masks_7_py(my_rc, my_bj, my_rj, my_w, my_tot, my_sm, lvl, False)
    pt_m7 = _nonbomb_kind_masks_7_py(pt_rc, pt_bj, pt_rj, pt_w, pt_tot, pt_sm, lvl, False) if part_active else [0] * 7
    en_m7 = _nonbomb_kind_masks_7_py(en_rc, en_bj, en_rj, en_w, en_tot, en_sm, lvl, False)

    my_cnt_7 = [min(2.0, m.bit_count() / 8.0) for m in my_m7]
    pt_cnt_7 = [min(2.0, m.bit_count() / 8.0) for m in pt_m7]
    pt_hi_7 = [min(1.5, (m & 0x7E00).bit_count() / 4.0) for m in pt_m7]
    en_hi_7 = [min(1.5, (m & 0x7E00).bit_count() / 5.0) for m in en_m7]
    pt_lo_7 = [min(1.5, (m & 0x003F).bit_count() / 4.0) for m in pt_m7]
    pt_dom_7 = [max(-1.5, min(1.5, pt_hi_7[k] - en_hi_7[k])) for k in range(7)]
    lane_match_7 = [min(my_cnt_7[k], 1.0) * min(pt_cnt_7[k], 1.0) for k in range(7)]
    pt_vuln_7 = [pt_lo_7[k] * (1.0 - min(pt_hi_7[k], 1.0)) for k in range(7)]

    role_diff = max(-2.0, min(2.0, (my_turns - pt_turns) / 6.0)) * pt_act_f
    is_supporter = (1.0 / (1.0 + math.exp(-((my_turns - pt_turns - 1.0) * 1.2)))) * pt_act_f
    is_attacker = (1.0 / (1.0 + math.exp(-((pt_turns - my_turns - 1.0) * 1.2)))) * pt_act_f
    my_b6 = float(min(my_bombs_raw, 6))
    pt_b6 = float(min(pt_bombs_raw, 6))
    bomb_asym = max(-2.0, min(2.0, (my_b6 - pt_b6) / 3.0)) * pt_act_f

    top_ord_r = (ACE_RANK_IDX - 1) if lvl == ACE_RANK_IDX else ACE_RANK_IDX
    my_ctrl = float(my_rc[top_ord_r] + my_rc[lvl] + my_w + my_bj + my_rj)
    pt_ctrl = float(pt_rc[top_ord_r] + pt_rc[lvl] + pt_w + pt_bj + pt_rj)
    ctrl_asym = max(-2.0, min(2.0, (my_ctrl - pt_ctrl) / 6.0)) * pt_act_f
    min_team_c = min(my_c, pt_c if pt_c > 0 else 27)
    min_opp_c = min(nx_c if nx_c > 0 else 27, pv_c if pv_c > 0 else 27)
    race_adv = max(-2.0, min(2.0, (min_opp_c - min_team_c) / 10.0))

    en_has_fk = en_bj >= 2 and en_rj >= 2
    en_nat_mask = sum((1 << r) for r in range(NUM_LEVELS) if int(en_rc[r]) >= 1)
    en_max_nat = int(np.max(en_rc))
    en_max_rb = max((int(en_rc[r]) + en_w for r in range(NUM_LEVELS) if int(en_rc[r]) >= 1), default=0)
    en_num_br = sum(1 for r in range(NUM_LEVELS) if int(en_rc[r]) >= 1 and int(en_rc[r]) + en_w >= 4)
    en_n_pairs = int(np.sum(en_rc >= 2))
    en_n_triples = int(np.sum(en_rc >= 3))
    en_n_b4 = int(np.sum(en_rc + en_w >= 4))
    en_n_b5 = int(np.sum(en_rc + en_w >= 5))
    en_str_feas = [1 if ((en_nat_mask & wm).bit_count() + en_w >= 5) else 0 for wm in _FLUSH_WIN_MASKS]
    en_sf_by_r = [0] * 10
    en_sf_cnt = 0
    for s in range(4):
        for w, wm in enumerate(_FLUSH_WIN_MASKS):
            if (en_sm[s] & wm).bit_count() + en_w >= 5:
                en_sf_cnt += 1
                en_sf_by_r[w] = 1

    out_s = np.zeros((DUAL_NATIVE_STATE_DIM,), dtype=np.float32)
    out_s[DN_STATE_OFFSET_PT_DOM_7 : DN_STATE_OFFSET_PT_DOM_7 + 7] = pt_dom_7
    out_s[DN_STATE_OFFSET_LANE_MATCH_7 : DN_STATE_OFFSET_LANE_MATCH_7 + 7] = lane_match_7
    out_s[DN_STATE_OFFSET_PT_VULN_7 : DN_STATE_OFFSET_PT_VULN_7 + 7] = pt_vuln_7
    out_s[DN_STATE_COL_ROLE_DIFF] = role_diff
    out_s[DN_STATE_COL_IS_SUPPORTER] = is_supporter
    out_s[DN_STATE_COL_IS_ATTACKER] = is_attacker
    out_s[DN_STATE_COL_BOMB_ASYM] = bomb_asym
    out_s[DN_STATE_COL_CTRL_ASYM] = ctrl_asym
    out_s[DN_STATE_COL_RACE_ADV] = race_adv
    out_s[DN_STATE_COL_COMP_PT_ACTIVE] = pt_act_f

    fh_feas = (
        (en_n_triples >= 1 and en_n_pairs >= 2)
        or (en_w >= 1 and en_n_pairs >= 2)
        or (en_w >= 2 and en_n_pairs >= 1)
    )
    en_tube_feas = any(sum(min(int(en_rc[r]), 2) for r in tup) + en_w >= 6 for tup in _SP_WINS)
    en_plate_feas = any(sum(min(int(en_rc[r]), 3) for r in tup) + en_w >= 6 for tup in _ST_WINS)
    out_s[DN_STATE_OFFSET_ENEMY_FEAS : DN_STATE_OFFSET_ENEMY_FEAS + 16] = [
        en_w * 0.5,
        en_bj * 0.5,
        en_rj * 0.5,
        1.0 if en_has_fk else 0.0,
        int(en_rc[lvl]) / 6.0,
        (en_max_nat + en_w) / 8.0,
        en_n_pairs / 13.0,
        en_n_triples / 13.0,
        min(en_n_b4 / 6.0, 1.0),
        min(en_n_b5 / 4.0, 1.0),
        sum(en_str_feas) / 10.0,
        min(en_sf_cnt / 10.0, 1.0),
        1.0 if fh_feas else 0.0,
        1.0 if en_tube_feas else 0.0,
        1.0 if en_plate_feas else 0.0,
        (nx_c + pv_c) / 54.0,
    ]

    self_cov, self_combo = _hand_cov_combo_py(my_rc, my_sm, my_w, my_bj, my_rj, my_tot, lvl)
    out_s[DN_STATE_OFFSET_SELF_COV : DN_STATE_OFFSET_SELF_COV + 52] = self_cov
    out_s[DN_STATE_OFFSET_SELF_COMBO : DN_STATE_OFFSET_SELF_COMBO + 12] = self_combo
    if part_active:
        pt_cov, pt_combo = _hand_cov_combo_py(pt_rc, pt_sm, pt_w, pt_bj, pt_rj, pt_tot, lvl)
        out_s[DN_STATE_OFFSET_PARTNER_COV : DN_STATE_OFFSET_PARTNER_COV + 52] = pt_cov
        out_s[DN_STATE_OFFSET_PARTNER_COMBO : DN_STATE_OFFSET_PARTNER_COMBO + 12] = pt_combo

    out_s[DN_STATE_COL_FLAG_ONE_ENEMY] = 1.0 if one_enemy else 0.0
    out_s[DN_STATE_COL_FLAG_ONLY_NEXT] = 1.0 if only_next else 0.0
    out_s[DN_STATE_COL_FLAG_ONLY_PREV] = 1.0 if only_prev else 0.0
    out_s[DN_STATE_COL_FLAG_PARTNER_ACTIVE] = pt_act_f

    if one_enemy:
        s1t, s2t = _exact_1t_2t_py(en_h, lvl)
        has_rb = any(int(en_rc[r]) + en_w >= 4 for r in range(NUM_LEVELS))
        has_r5 = any(int(en_rc[r]) > 0 and int(en_rc[r]) + en_w >= 5 for r in range(NUM_LEVELS))
        has_sf = en_sf_cnt > 0
        has_b = has_rb or en_has_fk or has_sf
        has_big = has_r5 or has_sf or en_has_fk
        has_hc = en_bj >= 1 or en_rj >= 1 or (int(en_rc[lvl]) + en_w >= 2)
        has_str = sum(en_str_feas) > 0
        has_tp = False
        if not has_str and en_tot >= 5:
            for rt in range(NUM_LEVELS):
                ct = int(en_rc[rt])
                if ct == 0 and en_w < 3:
                    continue
                need_t = max(0, 3 - ct)
                if need_t > en_w:
                    continue
                rem_w = en_w - need_t
                if en_bj == 2 or en_rj == 2:
                    has_tp = True
                    break
                for rp in range(NUM_LEVELS):
                    if rp == rt:
                        continue
                    cp = int(en_rc[rp])
                    if cp >= 2 or (cp >= 1 and rem_w >= 1) or rem_w >= 2:
                        has_tp = True
                        break
                if has_tp:
                    break
        sole_est = _est_turns_single(en_rc, en_bj, en_rj, en_w, en_tot, lvl)
        out_s[DN_STATE_OFFSET_EXACT_3P_THREATS : DN_STATE_OFFSET_EXACT_3P_THREATS + 8] = [
            1.0 if s1t else 0.0,
            1.0 if s2t else 0.0,
            1.0 if has_b else 0.0,
            1.0 if has_sf else 0.0,
            1.0 if has_big else 0.0,
            1.0 if has_hc else 0.0,
            1.0 if (has_str or has_tp) else 0.0,
            sole_est / 15.0,
        ]

    # Action matrix [N, 52]
    n_act = int(actions_meta_Nx3.shape[0])
    out_a = np.zeros((n_act, DUAL_NATIVE_ACTION_DIM), dtype=np.float32)
    if n_act == 0:
        return out_s, out_a

    en_lvl_cnt = [0] * 15
    en_lvl_nw = [0] * 15
    for r in range(NUM_LEVELS):
        ls = int(LEVEL_RANK_STRENGTH[lvl, r])
        en_lvl_nw[ls] = int(en_rc[r])
        en_lvl_cnt[ls] = int(en_rc[r]) + (en_w if ls == 12 else 0)
    en_lvl_nw[13] = en_lvl_cnt[13] = en_bj
    en_lvl_nw[14] = en_lvl_cnt[14] = en_rj

    eff_p = [0] * 15
    eff_t = [0] * 15
    for ls in range(12):
        if en_lvl_nw[ls] >= 1 and en_lvl_nw[ls] + en_w >= 2:
            eff_p[ls] = 1
        if en_lvl_nw[ls] >= 1 and en_lvl_nw[ls] + en_w >= 3:
            eff_t[ls] = 1
    if en_lvl_nw[12] + en_w >= 2:
        eff_p[12] = 1
    if en_lvl_nw[12] + en_w >= 3:
        eff_t[12] = 1
    if en_bj >= 2:
        eff_p[13] = 1
    if en_rj >= 2:
        eff_p[14] = 1

    hi_c = [0] * 16
    hi_p = [0] * 16
    hi_t = [0] * 16
    rc_s = rp_s = rt_s = 0
    for ls in range(14, -1, -1):
        hi_c[ls], hi_p[ls], hi_t[ls] = rc_s, rp_s, rt_s
        rc_s += en_lvl_cnt[ls]
        rp_s += eff_p[ls]
        rt_s += eff_t[ls]
    hi_str = [sum(en_str_feas[w] for w in range(10) if w + 3 > r) for r in range(NUM_LEVELS)]
    hi_sf = [sum(en_sf_by_r[w] for w in range(10) if w + 3 > r) for r in range(NUM_LEVELS)]

    pool_max_bt = 0.0
    if en_max_rb >= 4:
        pool_max_bt = 0.25
    if en_max_rb >= 5:
        pool_max_bt = 0.45
    if en_sf_cnt >= 1:
        pool_max_bt = max(pool_max_bt, 0.65)
    if en_max_rb >= 6:
        pool_max_bt = max(pool_max_bt, 0.85)
    if en_has_fk:
        pool_max_bt = 1.0

    opp_max_t5 = 5 if en_has_fk else (4 if en_max_rb >= 6 else (3 if en_sf_cnt > 0 else (2 if en_max_rb >= 5 else (1 if en_max_rb >= 4 else 0))))
    team_bt_margin = max(-1.0, min(1.0, max(my_max_tier / 5.0, pt_max_tier / 5.0) - opp_max_t5 / 5.0))
    team_bc_margin = max(-1.0, min(1.0, (my_b6 + pt_b6 - en_num_br) / 6.0))

    p_mask_clean = [0] * 7
    p_mask_wild_nb = [0] * 7
    p_mask_nowild = [0] * 7
    p_mask_any = [0] * 7
    p_mask_noseq = [0] * 7
    p_mask_trash = [0] * 7
    p_has_trash = [False] * 7
    p_has_rec = False
    p_tr_clean = p_tr_any = p_tr_bo = p_2t = False

    if part_active:
        p_has_fk = pt_bj >= 2 and pt_rj >= 2
        p_nat_sf_sr = [0] * 4
        for s in range(4):
            sf_r = 0
            for wm in _FLUSH_WIN_MASKS:
                if (pt_sm[s] & wm).bit_count() >= 5:
                    sf_r |= wm
            p_nat_sf_sr[s] = sf_r & pt_sm[s]
        p_clean_rc = np.zeros((NUM_LEVELS,), dtype=np.int32)
        p_clean_sm = [0] * 4
        for s in range(4):
            csm = 0
            for r in range(NUM_LEVELS):
                cid = s * NUM_LEVELS + r
                if cid == w_idx or int(pt_rc[r]) >= 4:
                    continue
                c = int(pt_h[cid])
                if ((p_nat_sf_sr[s] >> r) & 1) and c > 0:
                    c -= 1
                if c > 0:
                    p_clean_rc[r] += c
                    csm |= 1 << r
            p_clean_sm[s] = csm
        pc_bj = 0 if p_has_fk else pt_bj
        pc_rj = 0 if p_has_fk else pt_rj
        pc_tot = int(p_clean_rc.sum()) + pc_bj + pc_rj
        pc_pres = sum((1 << r) for r in range(NUM_LEVELS) if int(p_clean_rc[r]) >= 1)
        p_seq_res = [0] * NUM_LEVELS
        for w, wm in enumerate(_FLUSH_WIN_MASKS):
            if (pc_pres & wm) == wm:
                for r in STRAIGHT_WINDOWS_IDX[w]:
                    p_seq_res[int(r)] = max(p_seq_res[int(r)], 1)
        for tup in _SP_WINS:
            if all(int(p_clean_rc[r]) >= 2 for r in tup):
                for r in tup:
                    p_seq_res[r] = max(p_seq_res[r], 2)
        for tup in _ST_WINS:
            if all(int(p_clean_rc[r]) >= 3 for r in tup):
                for r in tup:
                    p_seq_res[r] = max(p_seq_res[r], 3)
        p_noseq_rc = np.maximum(0, p_clean_rc - np.asarray(p_seq_res, dtype=np.int32))
        p_noseq_tot = int(p_noseq_rc.sum()) + pc_bj + pc_rj

        p_mask_clean = _nonbomb_kind_masks_7_py(p_clean_rc, pc_bj, pc_rj, 0, pc_tot, p_clean_sm, lvl, True)
        p_mask_wild_nb = _nonbomb_kind_masks_7_py(p_clean_rc, pc_bj, pc_rj, pt_w, pc_tot + pt_w, p_clean_sm, lvl, True)
        p_mask_nowild = _nonbomb_kind_masks_7_py(pt_rc, pt_bj, pt_rj, 0, pt_tot - pt_w, pt_sm, lvl, True)
        p_mask_any = _nonbomb_kind_masks_7_py(pt_rc, pt_bj, pt_rj, pt_w, pt_tot, pt_sm, lvl, True)
        p_mask_noseq = _nonbomb_kind_masks_7_py(p_noseq_rc, pc_bj, pc_rj, 0, p_noseq_tot, None, lvl, True)

        iso_s = iso_p = iso_t = 0
        for r in range(NUM_LEVELS):
            ls = int(LEVEL_RANK_STRENGTH[lvl, r])
            if ls < 7:
                c = int(p_noseq_rc[r])
                if c == 1:
                    iso_s |= 1 << ls
                elif c == 2:
                    iso_p |= 1 << ls
                elif c == 3:
                    iso_t |= 1 << ls
        p_mask_trash = [
            iso_s, iso_p, iso_t,
            p_mask_clean[3] & 0x00FF,
            p_mask_clean[4] & 0x007F,
            p_mask_clean[5] & 0x00FF,
            p_mask_clean[6] & 0x00FF,
        ]
        p_has_trash = [m != 0 for m in p_mask_trash]
        p_has_rec = (pt_ctrl >= 0.5) or (pt_bombs_raw >= 1)
        if not eff_free and 1 <= int(trick_kind) <= 7:
            cur_cmp = int(trick_rank) if int(trick_kind) in SEQUENCE_KIND_INDICES else int(LEVEL_RANK_STRENGTH[lvl, int(trick_rank)])
            p_tr_clean = _strict_higher_bits_15(p_mask_clean[int(trick_kind) - 1], cur_cmp) != 0
            p_tr_any = _strict_higher_bits_15(p_mask_any[int(trick_kind) - 1], cur_cmp) != 0
        if trick_by_opp:
            pkm = [0] * 8
            pnm = 0
            p_max_bk = 0
            p_has_b = False
            for r in range(NUM_LEVELS):
                rc = int(pt_rc[r])
                ls = int(LEVEL_RANK_STRENGTH[lvl, r])
                if rc > 0:
                    pnm |= 1 << r
                    pkm[KIND_SINGLE_IDX] |= 1 << ls
                if rc + pt_w >= 2 and (rc > 0 or r == lvl):
                    pkm[KIND_PAIR_IDX] |= 1 << ls
                if rc + pt_w >= 3 and (rc > 0 or pt_w >= 3):
                    pkm[KIND_TRIPLE_IDX] |= 1 << ls
                    rem_w = pt_w - max(0, 3 - rc)
                    hk = pt_bj >= 2 or pt_rj >= 2 or any(
                        (int(pt_rc[rp]) >= 2 or (int(pt_rc[rp]) >= 1 and rem_w >= 1) or rem_w >= 2)
                        for rp in range(NUM_LEVELS) if rp != r
                    )
                    if hk:
                        pkm[KIND_TRIPLE_PLUS_IDX] |= 1 << ls
                if rc > 0 and rc + pt_w >= 4:
                    p_has_b = True
                    p_max_bk = max(p_max_bk, _bomb_beat_key_py(KIND_BOMB_IDX, min(10, rc + pt_w), r, lvl))
            if pt_w > 0:
                pkm[KIND_SINGLE_IDX] |= 1 << 12
            if pt_bj >= 1:
                pkm[KIND_SINGLE_IDX] |= 1 << 13
            if pt_rj >= 1:
                pkm[KIND_SINGLE_IDX] |= 1 << 14
            if pt_bj >= 2:
                pkm[KIND_PAIR_IDX] |= 1 << 13
            if pt_rj >= 2:
                pkm[KIND_PAIR_IDX] |= 1 << 14
            for w, wm in enumerate(_FLUSH_WIN_MASKS):
                if (pnm & wm).bit_count() + pt_w >= 5:
                    pkm[KIND_STRAIGHT_IDX] |= 1 << (w + 3)
            for w, tup in enumerate(_SP_WINS):
                if sum(max(0, 2 - int(pt_rc[r])) for r in tup) <= pt_w:
                    pkm[KIND_STRAIGHT_PAIR_IDX] |= 1 << (w + 1)
            for w, tup in enumerate(_ST_WINS):
                if sum(max(0, 3 - int(pt_rc[r])) for r in tup) <= pt_w:
                    pkm[KIND_STRAIGHT_TRIPLE_IDX] |= 1 << w
            for s in range(4):
                for w, wm in enumerate(_FLUSH_WIN_MASKS):
                    if (pt_sm[s] & wm).bit_count() + pt_w >= 5:
                        p_has_b = True
                        p_max_bk = max(p_max_bk, _bomb_beat_key_py(KIND_STRAIGHT_FLUSH_IDX, 5, w + 3, lvl))
            if pt_bj == 2 and pt_rj == 2:
                p_has_b = True
                p_max_bk = max(p_max_bk, _bomb_beat_key_py(KIND_FOUR_KINGS_IDX, 4, 14, lvl))
            beats_nb = False
            tk = int(trick_kind)
            if not bool(IS_BOMB_KIND_LUT[tk]):
                sz_ok = not (
                    (tk in (KIND_STRAIGHT_IDX, KIND_TRIPLE_PLUS_IDX) and int(trick_size) != 5)
                    or (tk in (KIND_STRAIGHT_PAIR_IDX, KIND_STRAIGHT_TRIPLE_IDX) and int(trick_size) != 6)
                )
                if sz_ok:
                    st = int(trick_rank) if tk in SEQUENCE_KIND_INDICES else int(LEVEL_RANK_STRENGTH[lvl, int(trick_rank)])
                    beats_nb = _strict_higher_bits_15(pkm[tk], st) != 0
            if not beats_nb and p_has_b:
                p_tr_bo = (not bool(IS_BOMB_KIND_LUT[tk])) or (p_max_bk > _bomb_beat_key_py(tk, int(trick_size), int(trick_rank), lvl))
        if trick_by_partner:
            p_2t = (pt_turns <= 2.0) or _exact_1t_2t_py(pt_h, lvl)[0]

    sole_mask_7 = [0] * 7
    sole_max_bk = 0
    sole_fin_bk = 0
    if one_enemy:
        sole_mask_7 = _nonbomb_kind_masks_7_py(en_rc, en_bj, en_rj, en_w, en_tot, en_sm, lvl, True)
        for r in range(NUM_LEVELS):
            rc = int(en_rc[r])
            if rc >= 1:
                avail = min(10, rc + en_w)
                if avail >= 4:
                    bk = _p24_rank_bk(avail, int(LEVEL_RANK_STRENGTH[lvl, r]))
                    sole_max_bk = max(sole_max_bk, bk)
                    if avail == en_tot and 4 <= en_tot <= 10:
                        sole_fin_bk = max(sole_fin_bk, bk)
        if en_tot >= 5:
            for w in range(10):
                if en_sf_by_r[w]:
                    bk = 53 + w
                    sole_max_bk = max(sole_max_bk, bk)
                    if en_tot == 5:
                        sole_fin_bk = max(sole_fin_bk, bk)
        if en_has_fk:
            sole_max_bk = max(sole_max_bk, 200)
            if en_tot == 4:
                sole_fin_bk = max(sole_fin_bk, 200)

    pb_const = [
        min(1.5, en_num_br / 6.0),
        min(1.0, en_w / 2.0),
        min(1.0, (en_bj + en_rj) / 4.0),
        1.0 if en_has_fk else 0.0,
        min(1.5, en_sf_cnt / 10.0),
        min(1.0, nx_c / 27.0),
        min(1.0, pv_c / 27.0),
        min(1.0, nx_c / max(1, nx_c + pv_c)),
    ]
    pt_near_win = (1.0 if pt_turns <= 3.2 else 0.0) * pt_act_f

    for i in range(n_act):
        kind = int(actions_meta_Nx3[i, 0])
        raw_r = int(actions_meta_Nx3[i, 1])
        sz = int(actions_meta_Nx3[i, 2])
        lvl_r = int(LEVEL_RANK_STRENGTH[lvl, raw_r]) if raw_r < 16 else 15
        is_pass = kind == KIND_PASS_IDX
        non_pass = not is_pass
        is_bomb = non_pass and bool(IS_BOMB_KIND_LUT[kind])
        is_nb = non_pass and not is_bomb
        is_sf = kind == KIND_STRAIGHT_FLUSH_IDX
        is_fk = kind == KIND_FOUR_KINGS_IDX
        is_rb = kind == KIND_BOMB_IDX
        is_fin = non_pass and sz == my_tot
        is_seq = kind in SEQUENCE_KIND_INDICES
        is_spt = kind in (KIND_SINGLE_IDX, KIND_PAIR_IDX, KIND_TRIPLE_IDX)

        if is_fin:
            my_ta = 0.0
        elif non_pass:
            rem_rc = my_rc.copy()
            rbj, rrj, rw = my_bj, my_rj, my_w
            lo, hi = int(card_offsets_Np1[i]), int(card_offsets_Np1[i + 1])
            for j in range(lo, hi):
                c = int(cards_flat_u8[j])
                if c == BJ_CARD_IDX:
                    rbj -= 1
                elif c == RJ_CARD_IDX:
                    rrj -= 1
                elif c == w_idx:
                    rw -= 1
                else:
                    rem_rc[c % NUM_LEVELS] -= 1
            my_ta = _est_turns_single(rem_rc, rbj, rrj, rw, my_tot - sz, lvl)
        else:
            my_ta = my_turns

        row = out_a[i]
        # [0:16] PoolBounds
        if non_pass:
            hc = hi_c[lvl_r]
            hp = hi_p[lvl_r]
            ht = hi_t[lvl_r]
            hs = hi_str[raw_r] if raw_r < NUM_LEVELS else 0
            hsf = hi_sf[raw_r] if raw_r < NUM_LEVELS else 0
            act_bt = (0.25 if sz <= 4 else (0.45 if sz == 5 else 0.85)) if is_rb else (0.65 if is_sf else (1.0 if is_fk else 0.0))
            if is_fk:
                pcb = 0.0
            elif is_sf:
                pcb = 1.0 if (pool_max_bt > 0.70 or hsf >= 1) else 0.0
            elif is_bomb:
                pcb = 1.0 if (pool_max_bt >= act_bt - 1e-4) else 0.0
            else:
                pcb = 1.0 if (pool_max_bt >= 0.20) else 0.0
            row[0] = 1.0 if hc >= 1 else 0.0
            row[1] = min(2.0, hc / 16.0)
            row[2] = min(1.0, hp / 15.0)
            row[3] = min(1.0, ht / 13.0)
            row[4] = min(1.0, (hsf if is_sf else hs) / 10.0)
            row[5] = pcb
            row[14] = 1.0 if (nx_c > 0 and sz <= nx_c) else 0.0
            row[15] = 1.0 if (pv_c > 0 and sz <= pv_c) else 0.0
        row[6:14] = pb_const

        # [16:32] PartnerCost
        k_nb = (kind - 1) if (1 <= kind <= 7) else -1
        cmp_slot = raw_r if is_seq else lvl_r
        pc_off = DN_ACT_OFFSET_PARTNER_COST
        if is_nb and k_nb >= 0:
            if part_active:
                hi_cl = _strict_higher_bits_15(p_mask_clean[k_nb], cmp_slot)
                can_cl = hi_cl != 0
                can_wnb = _strict_higher_bits_15(p_mask_wild_nb[k_nb], cmp_slot) != 0
                can_nw = _strict_higher_bits_15(p_mask_nowild[k_nb], cmp_slot) != 0
                can_any = _strict_higher_bits_15(p_mask_any[k_nb], cmp_slot) != 0
                can_ns = _strict_higher_bits_15(p_mask_noseq[k_nb], cmp_slot) != 0
                dir_tr = _strict_higher_bits_15(p_mask_trash[k_nb], cmp_slot) != 0
                row[pc_off + 0] = 1.0 if can_cl else 0.0
                if can_cl:
                    min_sp = (hi_cl & -hi_cl).bit_length() - 1
                    row[pc_off + 1] = (min_sp - cmp_slot) / 14.0
                else:
                    row[pc_off + 1] = 1.0
                row[pc_off + 2] = 1.0 if (can_any and not can_wnb) else 0.0
                row[pc_off + 3] = 1.0 if (can_any and not can_nw) else 0.0
                row[pc_off + 4] = 1.0 if (is_spt and can_cl and not can_ns) else 0.0
                row[pc_off + 5] = 1.0 if dir_tr else (0.5 if (p_has_trash[k_nb] and can_cl and p_has_rec) else 0.0)
                p_rem = max(0, pt_tot - sz)
                p_le1 = (p_rem <= 1 and can_any) or (2 <= p_rem <= 6 and pt_turns <= 2.05 and can_cl)
                row[pc_off + 6] = 1.0 if p_le1 else 0.0
            else:
                row[pc_off + 1] = 1.0
        if is_pass and trick_by_opp and part_active:
            row[pc_off + 7] = 1.0 if p_tr_clean else 0.0
            row[pc_off + 8] = 1.0 if (p_tr_any and not p_tr_clean) else 0.0
            row[pc_off + 9] = 1.0 if p_tr_bo else 0.0
            row[pc_off + 10] = 1.0 if (not p_tr_any and not p_tr_bo) else 0.0
        if trick_by_partner and part_active:
            my_te = my_turns if is_pass else my_ta
            row[pc_off + 11] = max(-1.0, min(1.0, (pt_turns - my_te) / 10.0))
            if p_2t:
                row[pc_off + 12] = 1.0 if is_pass else -1.0
        row[pc_off + 13] = pt_act_f
        row[pc_off + 14] = team_bt_margin
        row[pc_off + 15] = team_bc_margin

        # [32:44] TeamCompAct
        tc_off = DN_ACT_OFFSET_TEAM_COMP
        pt_has_l = pt_cnt_7[k_nb] if (is_nb and k_nb >= 0) else 0.0
        pt_dom_l = pt_dom_7[k_nb] if (is_nb and k_nb >= 0) else 0.0
        pt_vul_l = pt_vuln_7[k_nb] if (is_nb and k_nb >= 0) else 0.0
        en_hi_l = en_hi_7[k_nb] if (is_nb and k_nb >= 0) else 0.0
        is_nb_f = 1.0 if is_nb else 0.0
        is_b_f = 1.0 if is_bomb else 0.0
        row[tc_off + 0] = pt_has_l
        row[tc_off + 1] = pt_dom_l
        row[tc_off + 2] = pt_vul_l
        row[tc_off + 3] = en_hi_l
        row[tc_off + 4] = is_supporter * min(pt_has_l, 1.0) * is_nb_f
        row[tc_off + 5] = is_attacker * max(-1.0, min(2.0, (my_turns - my_ta) / 3.0))
        row[tc_off + 6] = is_b_f * is_supporter * pt_near_win
        row[tc_off + 7] = is_supporter if (is_pass and trick_by_partner) else 0.0
        row[tc_off + 8] = max(-2.0, min(2.0, (my_ta - pt_turns) / 6.0)) * pt_act_f
        row[tc_off + 9] = min(2.0, max(0.0, my_b6 - is_b_f) / 3.0) * is_supporter
        is_hr = 1.0 if (11 <= lvl_r <= 14) else 0.0
        is_sp_k = 1.0 if kind in (KIND_SINGLE_IDX, KIND_PAIR_IDX) else 0.0
        row[tc_off + 10] = is_sp_k * is_hr * is_supporter * is_nb_f
        row[tc_off + 11] = pt_dom_l - en_hi_l

        # [44:52] Exact 3P Response
        if one_enemy:
            act_valid = non_pass and (not is_fk) and not (is_fin and not part_active)
            if act_valid:
                ch0 = (not is_bomb) and (k_nb >= 0) and (_strict_higher_bits_15(sole_mask_7[k_nb], cmp_slot) != 0)
                act_bk = _p24_rank_bk(sz, lvl_r) if is_rb else ((50 + raw_r) if is_sf else (200 if is_fk else 0))
                ch1 = sole_max_bk > act_bk
                ch2 = ch0 or ch1
                ch3 = (ch0 and sz == en_tot) or (sole_fin_bk > act_bk)
                er_off = DN_ACT_OFFSET_EXACT_3P_RESP + (0 if only_next else 4)
                row[er_off + 0] = 1.0 if ch0 else 0.0
                row[er_off + 1] = 1.0 if ch1 else 0.0
                row[er_off + 2] = 1.0 if ch2 else 0.0
                row[er_off + 3] = 1.0 if ch3 else 0.0

    return out_s, out_a


def verify_native_dual_native_schema(cpp_mod: Any) -> None:
    v = getattr(cpp_mod, "DUAL_NATIVE_SCHEMA_VERSION", None)
    sha = getattr(cpp_mod, "DUAL_NATIVE_SCHEMA_SHA256", None)
    if v != DUAL_NATIVE_SCHEMA_VERSION or sha != DUAL_NATIVE_SCHEMA_SHA256:
        raise RuntimeError(
            f"DualNative C++20 schema mismatch: C++=({v!r}, {sha!r}) vs "
            f"Python=({DUAL_NATIVE_SCHEMA_VERSION!r}, {DUAL_NATIVE_SCHEMA_SHA256!r})."
        )


def encode_dual_native_from_table(
    table: Any,
    seat: int,
    *,
    out_phys_state: np.ndarray | None = None,
    out_phys_action: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode `(dual_phys_state [184], dual_phys_action [N, 52])` directly from a C++ `FastTable`."""
    n_act = int(table.num_legal_actions)
    ps = (
        np.empty((DUAL_NATIVE_STATE_DIM,), dtype=np.float32)
        if out_phys_state is None
        else out_phys_state
    )
    pa = (
        np.empty((n_act, DUAL_NATIVE_ACTION_DIM), dtype=np.float32)
        if out_phys_action is None
        else out_phys_action
    )
    table.encode_dual_native_into(int(seat), ps, pa)
    return ps, pa


__all__ = [
    "encode_dual_native_features_py",
    "encode_dual_native_from_table",
    "verify_native_dual_native_schema",
]
