"""Strictly relative-seat, zero-NewRet, NumPy-vectorized Schema v3 encoders for DanKS v5.0.

Strict Prefix Superset Invariant (verified by unit tests against DanKS v4):
  - ``encode_public_state``:
      ``state[:582]`` == bit-identical ``danks_v4_schema_v2`` state vector
      ``hist[-64:, :38]`` == bit-identical ``danks_v4_schema_v2`` history tensor
  - ``encode_actions_vectorized``:
      ``actions[:, :128]`` == bit-identical ``danks_v4_schema_v2`` action matrix
  - ``encode_belief_targets``:
      ``belief_dist [3, 16]``, ``belief_mask [16]``, ``belief_bombs[:6]`` == bit-identical v2
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from guance.infrastructure.model.danks_v5.vendor.canonical import CanonicalAction, infer_action_rank, is_missing_rank
from guance.infrastructure.model.danks_v5.vendor.schema import (
    ACE_RANK_IDX,
    ACTION_COL_AFTER_CAN_FINISH_2TURNS,
    ACTION_COL_AFTER_CONTROL_CARDS,
    ACTION_COL_AFTER_PAIR_RANKS,
    ACTION_COL_AFTER_SINGLE_RANKS,
    ACTION_COL_AFTER_STRAIGHT_WINDOWS,
    ACTION_COL_AFTER_TOTAL,
    ACTION_COL_AFTER_TRIPLE_RANKS,
    ACTION_COL_AFTER_WILDS,
    ACTION_COL_BOMB_TIER_NORM,
    ACTION_COL_BREAKS_ANY_NATURAL_BOMB,
    ACTION_COL_BREAKS_WILD_BOMB_OR_SF,
    ACTION_COL_BROKEN_NATURAL_BOMBS,
    ACTION_COL_CARD_COUNT,
    ACTION_COL_DELTA_EST_TURNS,
    ACTION_COL_DELTA_PAIR_RANKS,
    ACTION_COL_DELTA_SINGLE_RANKS,
    ACTION_COL_DELTA_STRANDED_LOW_SINGLES,
    ACTION_COL_DELTA_STRAIGHT_WINDOWS,
    ACTION_COL_DELTA_TRIPLE_RANKS,
    ACTION_COL_EST_TURNS_AFTER,
    ACTION_COL_EST_TURNS_BEFORE,
    ACTION_COL_FEASIBLE_SF_AFTER,
    ACTION_COL_FEASIBLE_SF_BEFORE,
    ACTION_COL_FK_AFTER,
    ACTION_COL_FK_BEFORE,
    ACTION_COL_FREE_LEAD_BLOCK_NEXT_OPP_LE5,
    ACTION_COL_FREE_LEAD_MATCH_PARTNER_LOW,
    ACTION_COL_IS_5PLUS_NONBOMB_FREE_LEAD,
    ACTION_COL_IS_BOMB_EARLY_NON_URGENT,
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_BOMB_INTERCEPT_CTRL_OPP_LE5,
    ACTION_COL_IS_BOMB_OVER_NONBOMB,
    ACTION_COL_IS_FINISHING,
    ACTION_COL_IS_FREE_LEAD_CTX,
    ACTION_COL_IS_OVERRIDE_PARTNER_CTRL,
    ACTION_COL_IS_PASS,
    ACTION_COL_IS_PASS_CTRL_OPP_LE5_HAVE_BOMB,
    ACTION_COL_IS_PASS_WHEN_CTRL_OPP_LE5,
    ACTION_COL_IS_SAME_KIND_FOLLOW,
    ACTION_COL_LEN_EQ_NEXT,
    ACTION_COL_LEN_EQ_PARTNER,
    ACTION_COL_LEN_EQ_PREV,
    ACTION_COL_MONOTONIC_BEAT_KEY,
    ACTION_COL_NAT4_AFTER,
    ACTION_COL_NAT4_BEFORE,
    ACTION_COL_NAT5P_AFTER,
    ACTION_COL_NAT5P_BEFORE,
    ACTION_COL_NATURAL_SF_AFTER,
    ACTION_COL_NATURAL_SF_BEFORE,
    ACTION_COL_NEXT_LE2_PAIR,
    ACTION_COL_NONBOMB_WILD_WASTE,
    ACTION_COL_NORM_STRENGTH,
    ACTION_COL_ONLY_BOMB_RESPONSE,
    ACTION_COL_OPP_EQ1_FREE_SINGLE,
    ACTION_COL_PARTNER_EQ1_FREE_SINGLE,
    ACTION_COL_PARTNER_EQ1_NONPASS,
    ACTION_COL_PARTNER_EQ2_FREE_PAIR,
    ACTION_COL_PASS_PRESERVE_PARTNER_LE5,
    ACTION_COL_SPENT_CONTROL_CARDS,
    ACTION_COL_STRANDED_LOW_SINGLES_AFTER,
    ACTION_COL_WILDS_USED,
    ACTION_COL_WILD_BOMB4P_AFTER,
    ACTION_COL_WILD_BOMB4P_BEFORE,
    ACTION_DIM,
    ACTION_KIND_TO_IDX,
    ACTION_NORM_STRENGTH_LUT,
    ACTION_OFFSET_KIND_OH,
    ACTION_OFFSET_PLAYED_NAT,
    ACTION_OFFSET_RANK_LVL_OH,
    ALL_RANK_TO_IDX,
    BELIEF_CAT_MAT_BY_LEVEL,
    BELIEF_CATS,
    BJ_CARD_IDX,
    BJ_RANK_IDX,
    BOMB_KINDS,
    BOMB_KIND_INDICES,
    CARD_DIM,
    CARD_TO_IDX,
    FIVE_PLUS_NONBOMB_INDICES,
    FLUSH_WINDOW_MAT_BY_LEVEL_T,
    FULL_STATE_DIM,
    FULL_STATE_OFFSET_HANDS_LVL,
    FULL_STATE_OFFSET_HANDS_NAT,
    FULL_STATE_OFFSET_PARTNER_MODE,
    FULL_STATE_OFFSET_PUBLIC_SUMMARY,
    FULL_STATE_OFFSET_SEAT_STATS,
    HIST_COL_IS_BEAT_OPP,
    HIST_COL_IS_BEAT_PARTNER,
    HIST_COL_IS_BOMB_FAMILY,
    HIST_COL_IS_FREE_LEAD,
    HIST_COL_IS_PASS,
    HIST_COL_IS_PASS_ON_OPP_NONBOMB,
    HIST_COL_IS_VALID_EVENT,
    HIST_COL_REMAINING_AFTER,
    HIST_COL_SIZE,
    HIST_COL_SPENT_CTRL_CARDS,
    HIST_COL_WILDS_USED,
    HISTORY_DIM,
    HISTORY_LEN,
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
    LAST_PLAYER_TO_IDX,
    LEVEL_PERMS,
    LEVEL_RANK_STRENGTH,
    NUM_LEVELS,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_BELIEF_OFFSET_CAT_FRAC,
    PARTNER_BELIEF_OFFSET_THREATS,
    PARTNER_STATE_COL_CAN_FINISH_1TURN,
    PARTNER_STATE_COL_CAN_FINISH_2TURNS,
    PARTNER_STATE_COL_EST_TURNS,
    PARTNER_STATE_COL_JOKERS,
    PARTNER_STATE_COL_LEVEL_CARDS,
    PARTNER_STATE_COL_MAX_BOMB_TIER,
    PARTNER_STATE_COL_MIN_TEAM_TURNS,
    PARTNER_STATE_COL_NAT_STRAIGHTS,
    PARTNER_STATE_COL_OPEN_STRENGTH,
    PARTNER_STATE_COL_OPP_ALIVE_SF_WIN,
    PARTNER_STATE_COL_OPP_CAN_FK,
    PARTNER_STATE_COL_OPP_MAX_BOMB_TIER,
    PARTNER_STATE_COL_PARTNER_ACTIVE,
    PARTNER_STATE_COL_PARTNER_BEATS_TRICK_BOMB,
    PARTNER_STATE_COL_PARTNER_BEATS_TRICK_NB,
    PARTNER_STATE_COL_PERFECT_INFO_ENDGAME,
    PARTNER_STATE_COL_STRANDED_LOW_SINGLES,
    PARTNER_STATE_COL_TEAM_BOMBS_SF,
    PARTNER_STATE_COL_TEAM_CTRL_ADV,
    PARTNER_STATE_COL_TEAM_UNBEATABLE_BOMB,
    PARTNER_STATE_COL_TOTAL_BOMBS_SF,
    PARTNER_STATE_COL_TRIPLE_PLUS_FEAS,
    PARTNER_STATE_COL_TURNS_DIFF,
    PARTNER_STATE_COL_WILD_COUNT,
    PARTNER_STATE_DIM,
    PARTNER_STATE_OFFSET_HAND_LVL,
    PARTNER_STATE_OFFSET_HAND_NAT,
    PARTNER_SYNERGY_DIM,
    PASS_RANK_IDX,
    PRIVILEGED_PER_SEAT_STATS_DIM,
    RJ_CARD_IDX,
    RJ_RANK_IDX,
    SEAT_PASS_VOID_DIM,
    SEAT_STAT_DIM,
    SEQUENCE_KIND_INDICES,
    SEQUENCE_KINDS,
    STATE_COL_ANY_OPP_EQ1,
    STATE_COL_ANY_OPP_LE2,
    STATE_COL_ANY_OPP_LE5,
    STATE_COL_CTRL_OPP_LE3,
    STATE_COL_CTRL_OPP_LE5,
    STATE_COL_CURRENT_SIZE,
    STATE_COL_EVENTS_GT64,
    STATE_COL_HAND_SIZE,
    STATE_COL_IS_FREE_LEAD,
    STATE_COL_LAST_TEAM_PLAY_WAS_BOMB,
    STATE_COL_MIN_OPP_CARDS,
    STATE_COL_MY_EST_TURNS,
    STATE_COL_MY_MAX_BOMB_TIER,
    STATE_COL_MY_NAT_STRAIGHTS,
    STATE_COL_MY_OPEN_STRENGTH,
    STATE_COL_MY_STRANDED_LOW_SINGLES,
    STATE_COL_MY_TOTAL_BOMBS_SF,
    STATE_COL_MY_TRIPLE_PLUS_FEAS,
    STATE_COL_MY_WILD_COUNT,
    STATE_COL_OPP_BOMBS_PLAYED,
    STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY,
    STATE_COL_OPP_CONSEC_CONTROLS,
    STATE_COL_PARTNER_IN_CTRL,
    STATE_COL_PARTNER_LE2,
    STATE_COL_PARTNER_LE5,
    STATE_COL_PARTNER_MINUS_OPP,
    STATE_COL_TEAM_CONSEC_PASSES,
    STATE_COL_TEAM_CTRL_RATIO,
    STATE_COL_TOTAL_EVENTS_NORM,
    STATE_COL_TOTAL_PLAYED,
    STATE_COL_UNSEEN_JOKERS,
    STATE_COL_UNSEEN_LEVEL_CARDS,
    STATE_DIM,
    STATE_OFFSET_CNT_EQ5,
    STATE_OFFSET_CURRENT_CARDS,
    STATE_OFFSET_CURRENT_KIND,
    STATE_OFFSET_CURRENT_RANK,
    STATE_OFFSET_FIRST_FINISHER,
    STATE_OFFSET_LAST_PLAYER,
    STATE_OFFSET_LEVEL_OH,
    STATE_OFFSET_LOW_COUNTS,
    STATE_OFFSET_MY_HAND_LVL,
    STATE_OFFSET_MY_HAND_NAT,
    STATE_OFFSET_PASS_VOID,
    STATE_OFFSET_PLAYED_OTHERS,
    STATE_OFFSET_PUBLIC_COUNTS,
    STATE_OFFSET_SEAT_STATS,
    STATE_OFFSET_UNSEEN_LVL,
    STATE_OFFSET_UNSEEN_NAT,
    STATE_PUBLIC_SUMMARY_OFFSET,
    STRAIGHT_WINDOWS_IDX,
    STRAIGHT_WINDOW_RANK_MAT_T,
    SYN_COL_BOMB_GT_OPP_MAX,
    SYN_COL_BOMB_PARTNER_CHEAPER,
    SYN_COL_EXACT_FEED_WEAK,
    SYN_COL_FINISH_JIEFENG_READY,
    SYN_COL_HIGHEST_VS_OPPS_ONLY,
    SYN_COL_OPP_HIGHER_NORM,
    SYN_COL_OVERRIDE_PARTNER_FASTER,
    SYN_COL_PARTNER_BEAT_GAP,
    SYN_COL_PARTNER_BEATS_NB,
    SYN_COL_PARTNER_FINISH_1T_BOMB,
    SYN_COL_PARTNER_FINISH_1T_NB,
    SYN_COL_PASS_PARTNER_BEATS_NB,
    SYN_COL_PASS_PARTNER_CTRL_2T,
    SYN_COL_PASS_PARTNER_CTRL_STUCK,
    SYN_COL_PASS_PARTNER_NEEDS_BOMB,
    SYN_COL_TEAM_MIN_TURNS_AFTER,
    level_to_idx,
    normalize_card,
    normalize_kind,
    normalize_level,
    normalize_rank,
    wild_card_idx,
)

_COMBO_KIND_INDICES: frozenset[int] = frozenset(
    {
        KIND_TRIPLE_IDX,
        KIND_TRIPLE_PLUS_IDX,
        KIND_STRAIGHT_IDX,
        KIND_STRAIGHT_PAIR_IDX,
        KIND_STRAIGHT_TRIPLE_IDX,
    }
)
_FIVE_PLUS_NONBOMB_LUT: np.ndarray = np.array(
    [i in FIVE_PLUS_NONBOMB_INDICES for i in range(11)], dtype=np.bool_
)
_STRAIGHT_WIN_IDX_ARR: np.ndarray = np.asarray(STRAIGHT_WINDOWS_IDX, dtype=np.int64)  # (10, 5)
_LOW_RANK_MASK_BY_LEVEL: np.ndarray = np.stack(
    [LEVEL_RANK_STRENGTH[lvl, :13] < 8 for lvl in range(13)], axis=0
)  # (13, 13) bool: strictly below top-5 non-joker ranks (J/Q/K/A/level)


def cards_to_count_vec(
    cards: Sequence[str] | np.ndarray,
    *,
    dtype: np.dtype[Any] | type = np.float32,
) -> np.ndarray:
    if isinstance(cards, np.ndarray):
        if cards.shape != (CARD_DIM,):
            raise ValueError(f"expected card vector shape ({CARD_DIM},), got {cards.shape}")
        return cards.astype(dtype, copy=False)
    vec = np.zeros(CARD_DIM, dtype=dtype)
    c2i = CARD_TO_IDX
    for c in cards:
        idx = c2i.get(c)
        if idx is None:
            idx = c2i[normalize_card(c)]
        vec[idx] += 1
    return vec


def _parse_last_player_rel(last_player_rel: int | str | None, is_free_lead: bool) -> int:
    if is_free_lead or last_player_rel is None:
        return 0
    if isinstance(last_player_rel, str):
        key = last_player_rel.strip().lower()
        if key not in LAST_PLAYER_TO_IDX:
            raise ValueError(f"invalid last_player_rel string: {last_player_rel!r}")
        return LAST_PLAYER_TO_IDX[key]
    if isinstance(last_player_rel, (int, np.integer)):
        val = int(last_player_rel)
        if val < 0:
            return 0
        if 0 <= val <= 3:
            return val + 1
    raise ValueError(f"invalid last_player_rel: {last_player_rel!r}")


def _count_vec_to_cards(vec: np.ndarray) -> list[str]:
    cards: list[str] = []
    for idx in np.flatnonzero(vec > 0):
        raw_cnt = float(vec[idx])
        cnt = int(round(raw_cnt))
        if cnt < 0 or abs(raw_cnt - cnt) > 1e-4:
            raise ValueError(f"current_cards ndarray must contain non-negative integer counts, got {raw_cnt!r}")
        cards.extend([IDX_TO_CARD[int(idx)]] * cnt)
    return cards


def _parse_played_by_rel_seat(
    played_by_rel_seat: np.ndarray | Sequence[Any],
    played_by_self: Sequence[str] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(played_by_rel_seat, np.ndarray):
        if played_by_rel_seat.shape == (4, CARD_DIM):
            if played_by_self is not None:
                raise ValueError(
                    "played_by_self must be None when played_by_rel_seat already provides 4 seats"
                )
            p4 = played_by_rel_seat.astype(np.float32, copy=False)
            return p4, p4.sum(axis=0)
        if played_by_rel_seat.shape == (3, CARD_DIM):
            if played_by_self is None:
                raise ValueError(
                    "played_by_self is required when played_by_rel_seat only provides 3 seats"
                )
            p0 = cards_to_count_vec(played_by_self, dtype=np.float32)
            p3 = played_by_rel_seat.astype(np.float32, copy=False)
            p4 = np.concatenate([p0[None, :], p3], axis=0)
            return p4, p4.sum(axis=0)
        raise ValueError(
            f"played_by_rel_seat ndarray must have shape (4, {CARD_DIM}) or (3, {CARD_DIM}), "
            f"got {played_by_rel_seat.shape}"
        )

    n_rows = len(played_by_rel_seat)
    if n_rows == 4:
        if played_by_self is not None:
            raise ValueError(
                "played_by_self must be None when played_by_rel_seat already provides 4 seats"
            )
        p4 = np.stack([cards_to_count_vec(row, dtype=np.float32) for row in played_by_rel_seat], axis=0)
        return p4, p4.sum(axis=0)
    if n_rows == 3:
        if played_by_self is None:
            raise ValueError(
                "played_by_self is required when played_by_rel_seat only provides 3 seats"
            )
        p0 = cards_to_count_vec(played_by_self, dtype=np.float32)
        p3 = np.stack([cards_to_count_vec(row, dtype=np.float32) for row in played_by_rel_seat], axis=0)
        p4 = np.concatenate([p0[None, :], p3], axis=0)
        return p4, p4.sum(axis=0)
    raise ValueError(f"played_by_rel_seat must have 3 or 4 seat entries, got {n_rows}")


def _extract_event_rel_seat(ev: dict[str, Any], my_seat: int) -> int:
    if "rel_seat" in ev and ev["rel_seat"] is not None:
        return int(ev["rel_seat"]) % 4
    if "rel_pos" in ev and ev["rel_pos"] is not None:
        return int(ev["rel_pos"]) % 4
    if "player" in ev and ev["player"] is not None:
        return (int(ev["player"]) - my_seat) % 4
    if "pos" in ev and ev["pos"] is not None:
        return (int(ev["pos"]) - my_seat) % 4
    raise KeyError(f"history event missing actor seat key: {ev!r}")


def _bomb_beat_key(kind: str, size: int, lvl_strength: int, nat_rank_idx: int) -> tuple[int, int, int]:
    if kind == "FourKings":
        return (100, 0, 0)
    if kind == "StraightFlush":
        return (70, 0, nat_rank_idx)
    if size >= 6:
        return (80 + min(size, 10), size, lvl_strength)
    if size == 5:
        return (60, 5, lvl_strength)
    return (50, size, lvl_strength)


def _can_beat_play(
    cur_kind: str,
    cur_size: int,
    cur_lvl_str: int,
    cur_nat_idx: int,
    prev_kind: str,
    prev_size: int,
    prev_lvl_str: int,
    prev_nat_idx: int,
) -> bool:
    cur_is_bomb = cur_kind in BOMB_KINDS
    prev_is_bomb = prev_kind in BOMB_KINDS
    if cur_is_bomb:
        if not prev_is_bomb:
            return True
        return _bomb_beat_key(cur_kind, cur_size, cur_lvl_str, cur_nat_idx) > _bomb_beat_key(
            prev_kind, prev_size, prev_lvl_str, prev_nat_idx
        )
    if prev_is_bomb:
        return False
    if cur_kind != prev_kind or cur_size != prev_size:
        return False
    if cur_kind in SEQUENCE_KINDS:
        return cur_nat_idx > prev_nat_idx
    return cur_lvl_str > prev_lvl_str


# ---------------------------------------------------------------------------
# Deterministic O(13) Hand-Turns & Stranded-Low-Singles Estimator (Vectorized)
# ---------------------------------------------------------------------------


def estimate_hand_turns_batch(
    rank_cnt: np.ndarray,
    bj: np.ndarray,
    rj: np.ndarray,
    wilds: np.ndarray,
    total_cards: np.ndarray,
    lvl_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic greedy O(13) hand-turns & stranded-low-singles estimator.

    Fully vectorized over ``[N, 13]`` non-wild ordinary rank counts and trivially
    portable bit-for-bit to C++20 (~30 integer ops per action).

    Returns ``(est_turns [N] float32, stranded_low_singles [N] float32, nat_straights_extracted [N] int64)``.
    """
    n = int(rank_cnt.shape[0])
    if n == 0:
        z_f = np.zeros((0,), dtype=np.float32)
        z_i = np.zeros((0,), dtype=np.int64)
        return z_f, z_f, z_i

    rem = rank_cnt.astype(np.int64, copy=True)  # [N, 13]
    has_fk = (bj == 2) & (rj == 2)
    is_bomb_rank = rem >= 4
    bomb_turns = is_bomb_rank.sum(axis=1) + has_fk.astype(np.int64)
    rem[is_bomb_rank] = 0

    straight_turns = np.zeros(n, dtype=np.int64)
    rows_all = np.arange(n, dtype=np.int64)

    # Extract up to 2 greedy natural 5-card straights (prefer window covering most isolated singles).
    for _ in range(2):
        # Gather [N, 10, 5] counts along the 10 standard straight windows.
        win_cnts = rem[:, _STRAIGHT_WIN_IDX_ARR]  # [N, 10, 5]
        valid_w = (win_cnts >= 1).all(axis=2)  # [N, 10]
        if not bool(valid_w.any()):
            break
        singles_covered = (win_cnts == 1).sum(axis=2)  # [N, 10]
        tie_order = np.arange(10, 0, -1, dtype=np.int64)[None, :]  # deterministic 0..9 tie-break
        scores = np.where(valid_w, singles_covered * 16 + tie_order, -1)
        best_w = scores.argmax(axis=1)  # [N]
        found = scores[rows_all, best_w] >= 0
        if not bool(found.any()):
            break
        straight_turns += found.astype(np.int64)
        f_rows = rows_all[found]
        f_ranks = _STRAIGHT_WIN_IDX_ARR[best_w[found]]  # [M, 5]
        rem[f_rows[:, None], f_ranks] -= 1

    triples = (rem == 3).sum(axis=1)
    pairs = (rem == 2).sum(axis=1)
    singles = (rem == 1).sum(axis=1)
    paired_triples = np.minimum(triples, pairs)

    j_bj = np.where(has_fk, 0, bj)
    j_rj = np.where(has_fk, 0, rj)
    joker_turns = (j_bj > 0).astype(np.int64) + (j_rj > 0).astype(np.int64)

    raw_turns = (
        bomb_turns
        + straight_turns
        + triples
        + (pairs - paired_triples)
        + singles
        + joker_turns
    ).astype(np.float32)

    est_turns = np.where(
        total_cards <= 0,
        np.float32(0.0),
        np.maximum(np.float32(1.0), raw_turns - np.float32(0.5) * wilds.astype(np.float32)),
    ).astype(np.float32)

    low_mask = _LOW_RANK_MASK_BY_LEVEL[lvl_idx]  # (13,)
    stranded_low = ((rem == 1) & low_mask[None, :]).sum(axis=1).astype(np.float32)
    return est_turns, stranded_low, straight_turns


def _encode_history_and_persistent_state(
    my_seat: int,
    lvl: str,
    lvl_idx: int,
    w_idx: int,
    public_counts_rel: Sequence[int],
    played_rel_4x54: np.ndarray,
    history_events: Sequence[dict[str, Any]],
    first_finisher_rel: int | None,
    state: np.ndarray,
) -> tuple[np.ndarray, int, float, int]:
    """Populate Schema v2 persistent slices ``state[506:582]`` + return right-aligned ``[128, 42]`` history.

    Guarantees ``state[:582]`` and ``hist[-64:, :38]`` are bit-exact with Schema v2.
    Also returns ``(hist, total_ev, team_ctrl_ratio, opp_bombs_played)`` for Schema v3 extensions.
    """
    hist = np.zeros((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    total_ev = len(history_events)

    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX
    lvl_rank_row = LEVEL_RANK_STRENGTH[lvl_idx]

    rel_seats: list[int] = [0] * total_ev
    kind_idxs: list[int] = [0] * total_ev
    raw_rank_idxs: list[int] = [PASS_RANK_IDX] * total_ev
    sizes: list[int] = [0] * total_ev
    fl_flags: list[bool] = [False] * total_ev
    wilds_list: list[int] = [0] * total_ev
    rem_explicit: list[int | None] = [None] * total_ev
    spent_ctrl_list: list[int] = [0] * total_ev

    has_all_explicit_fl = all(
        ("is_free_lead" in ev or "free_lead_before" in ev) for ev in history_events
    )

    last_play_rel: int | None = None
    last_play_kind: str | None = None
    last_play_size: int = 0
    last_play_lvl_str: int = -1
    last_play_nat_idx: int = -1
    consec_passes = 0

    for idx_ev, ev in enumerate(history_events):
        rel_s = _extract_event_rel_seat(ev, my_seat)
        raw_k = ev["combo_name"] if "combo_name" in ev else ev["kind"]
        k = normalize_kind(raw_k)
        k_idx = k2i[k]
        rel_seats[idx_ev] = rel_s
        kind_idxs[idx_ev] = k_idx

        rem_val = ev.get("remaining_after")
        if rem_val is not None:
            rv = int(rem_val)
            rem_explicit[idx_ev] = 0 if rv < 0 else (27 if rv > 27 else rv)

        if k_idx == KIND_PASS_IDX:
            raw_rank_idxs[idx_ev] = PASS_RANK_IDX
            sizes[idx_ev] = 0
            fl_flags[idx_ev] = False
            wilds_list[idx_ev] = 0
            spent_ctrl_list[idx_ev] = 0
            consec_passes += 1
        else:
            cards = ev.get("cards") or ()
            size = int(ev.get("size", len(cards)))
            raw_r = ev.get("rank")
            if is_missing_rank(raw_r):
                norm_r = infer_action_rank(k, cards, lvl)
            else:
                norm_r = normalize_rank(raw_r)
            nat_idx = r2i[norm_r]
            lvl_str = int(lvl_rank_row[nat_idx])

            if has_all_explicit_fl:
                ev_fl = bool(ev["is_free_lead"]) if "is_free_lead" in ev else bool(ev["free_lead_before"])
            elif "is_free_lead" in ev or "free_lead_before" in ev:
                ev_fl = bool(ev["is_free_lead"]) if "is_free_lead" in ev else bool(ev["free_lead_before"])
            else:
                if idx_ev == 0 or last_play_rel is None or last_play_kind is None:
                    ev_fl = True
                elif consec_passes >= 3:
                    ev_fl = True
                elif consec_passes > 0 and rel_s == last_play_rel:
                    ev_fl = True
                elif not _can_beat_play(
                    k,
                    size,
                    lvl_str,
                    nat_idx,
                    last_play_kind,
                    last_play_size,
                    last_play_lvl_str,
                    last_play_nat_idx,
                ):
                    ev_fl = True
                else:
                    ev_fl = False

            if not has_all_explicit_fl:
                last_play_rel = rel_s
                last_play_kind = k
                last_play_size = size
                last_play_lvl_str = lvl_str
                last_play_nat_idx = nat_idx
                consec_passes = 0

            wu_raw = ev.get("wilds_used")
            wu = int(wu_raw) if wu_raw is not None else 0
            sc = 0
            for c in cards:
                ci = c2i.get(c)
                if ci is None:
                    ci = c2i[normalize_card(c)]
                if wu_raw is None and ci == w_idx:
                    wu += 1
                if ci == BJ_CARD_IDX or ci == RJ_CARD_IDX or (ci < 52 and (ci % 13) == lvl_idx):
                    sc += 1

            raw_rank_idxs[idx_ev] = nat_idx
            sizes[idx_ev] = size
            fl_flags[idx_ev] = ev_fl
            wilds_list[idx_ev] = wu
            spent_ctrl_list[idx_ev] = sc

    # Exact backward reconstruction of remaining_after (bit-exact with v2).
    rem_after: list[int] = [0] * total_ev
    cur_cnt = [max(0, min(27, int(public_counts_rel[r]))) for r in range(4)]
    for i in range(total_ev - 1, -1, -1):
        rs = rel_seats[i]
        ex = rem_explicit[i]
        if ex is not None:
            rem_i = ex
            cur_cnt[rs] = rem_i
        else:
            rem_i = cur_cnt[rs]
        rem_after[i] = rem_i
        if kind_idxs[i] != KIND_PASS_IDX:
            nxt = cur_cnt[rs] + sizes[i]
            cur_cnt[rs] = 27 if nxt > 27 else nxt

    # 1. first_finisher_rel one-hot [506:511] (bit-exact with v2)
    if first_finisher_rel is not None:
        if isinstance(first_finisher_rel, bool):
            raise ValueError(f"invalid first_finisher_rel: {first_finisher_rel!r}")
        eff_ff = int(first_finisher_rel)
        if eff_ff < -1 or eff_ff > 3:
            raise ValueError(f"first_finisher_rel must be in -1..3 or None, got {first_finisher_rel!r}")
    else:
        zero_seats = [r for r in range(4) if int(public_counts_rel[r]) == 0]
        eff_ff = -1
        if zero_seats:
            zero_set = set(zero_seats)
            for i in range(total_ev):
                if kind_idxs[i] != KIND_PASS_IDX and rem_after[i] == 0 and rel_seats[i] in zero_set:
                    eff_ff = rel_seats[i]
                    break
            if eff_ff < 0 and len(zero_seats) == 1:
                eff_ff = zero_seats[0]
    state[STATE_OFFSET_FIRST_FINISHER + (0 if eff_ff < 0 else 1 + eff_ff)] = 1.0

    # 2. Persistent full-history seat stats [511:559], pass-void [559:575], pressure [575:582]
    #    PLUS per-event v3 tactical context flags (beat_partner, beat_opp, pass_on_opp_nonbomb).
    play_actions = [0, 0, 0, 0]
    pass_actions = [0, 0, 0, 0]
    free_leads_taken = [0, 0, 0, 0]
    single_plays = [0, 0, 0, 0]
    pair_plays = [0, 0, 0, 0]
    triple_or_3p2_plays = [0, 0, 0, 0]
    seq_plays = [0, 0, 0, 0]
    bomb4_plays = [0, 0, 0, 0]
    bomb5p_plays = [0, 0, 0, 0]
    sf_plays = [0, 0, 0, 0]
    fk_plays = [0, 0, 0, 0]

    pass_on_single = [0, 0, 0, 0]
    pass_on_pair = [0, 0, 0, 0]
    pass_on_combo = [0, 0, 0, 0]
    pass_on_bomb = [0, 0, 0, 0]

    active_kind = KIND_PASS_IDX
    active_owner_rel = -1
    opp_consec_controls = 0
    team_consec_passes = 0
    opp_cards_since_team_play = 0
    last_team_play_was_bomb = 0
    team_free_leads = 0
    total_free_leads = 0

    ev_beat_partner: list[bool] = [False] * total_ev
    ev_beat_opp: list[bool] = [False] * total_ev
    ev_pass_on_opp_nonbomb: list[bool] = [False] * total_ev

    for i in range(total_ev):
        rs = rel_seats[i]
        ki = kind_idxs[i]
        is_our_team = rs == 0 or rs == 2
        if ki == KIND_PASS_IDX:
            pass_actions[rs] += 1
            if is_our_team:
                team_consec_passes += 1
            if active_kind == KIND_SINGLE_IDX:
                pass_on_single[rs] += 1
            elif active_kind == KIND_PAIR_IDX:
                pass_on_pair[rs] += 1
            elif active_kind in _COMBO_KIND_INDICES:
                pass_on_combo[rs] += 1
            elif active_kind in BOMB_KIND_INDICES:
                pass_on_bomb[rs] += 1
            if (
                active_owner_rel >= 0
                and ((active_owner_rel % 2) != (rs % 2))
                and active_kind != KIND_PASS_IDX
                and active_kind not in BOMB_KIND_INDICES
            ):
                ev_pass_on_opp_nonbomb[i] = True
        else:
            sz = sizes[i]
            play_actions[rs] += 1
            if fl_flags[i]:
                free_leads_taken[rs] += 1
                total_free_leads += 1
                if is_our_team:
                    team_free_leads += 1
            elif active_owner_rel >= 0:
                if (active_owner_rel % 2) == (rs % 2) and active_owner_rel != rs:
                    ev_beat_partner[i] = True
                elif (active_owner_rel % 2) != (rs % 2):
                    ev_beat_opp[i] = True

            if ki == KIND_SINGLE_IDX:
                single_plays[rs] += 1
            elif ki == KIND_PAIR_IDX:
                pair_plays[rs] += 1
            elif ki == KIND_TRIPLE_IDX or ki == KIND_TRIPLE_PLUS_IDX:
                triple_or_3p2_plays[rs] += 1
            elif (
                ki == KIND_STRAIGHT_IDX
                or ki == KIND_STRAIGHT_PAIR_IDX
                or ki == KIND_STRAIGHT_TRIPLE_IDX
            ):
                seq_plays[rs] += 1
            elif ki == KIND_BOMB_IDX:
                if sz == 4:
                    bomb4_plays[rs] += 1
                elif sz >= 5:
                    bomb5p_plays[rs] += 1
            elif ki == KIND_STRAIGHT_FLUSH_IDX:
                sf_plays[rs] += 1
            elif ki == KIND_FOUR_KINGS_IDX:
                fk_plays[rs] += 1

            active_kind = ki
            active_owner_rel = rs
            if is_our_team:
                opp_consec_controls = 0
                team_consec_passes = 0
                opp_cards_since_team_play = 0
                last_team_play_was_bomb = 1 if (ki in BOMB_KIND_INDICES) else 0
            else:
                opp_consec_controls += 1
                opp_cards_since_team_play += sz

    for rel_s in range(4):
        sb = STATE_OFFSET_SEAT_STATS + rel_s * SEAT_STAT_DIM
        state[sb + 0] = np.float32(play_actions[rel_s]) / np.float32(20.0)
        state[sb + 1] = np.float32(pass_actions[rel_s]) / np.float32(20.0)
        state[sb + 2] = np.float32(free_leads_taken[rel_s]) / np.float32(10.0)
        state[sb + 3] = np.float32(single_plays[rel_s]) / np.float32(15.0)
        state[sb + 4] = np.float32(pair_plays[rel_s]) / np.float32(10.0)
        state[sb + 5] = np.float32(triple_or_3p2_plays[rel_s]) * np.float32(0.125)
        state[sb + 6] = np.float32(seq_plays[rel_s]) / np.float32(6.0)
        state[sb + 7] = np.float32(bomb4_plays[rel_s]) * np.float32(0.25)
        state[sb + 8] = np.float32(bomb5p_plays[rel_s]) * np.float32(0.25)
        state[sb + 9] = np.float32(sf_plays[rel_s]) * np.float32(0.5)
        state[sb + 10] = np.float32(fk_plays[rel_s])
        state[sb + 11] = played_rel_4x54[rel_s, w_idx] * np.float32(0.5)

        pb = STATE_OFFSET_PASS_VOID + rel_s * SEAT_PASS_VOID_DIM
        state[pb + 0] = np.float32(pass_on_single[rel_s]) * np.float32(0.125)
        state[pb + 1] = np.float32(pass_on_pair[rel_s]) * np.float32(0.125)
        state[pb + 2] = np.float32(pass_on_combo[rel_s]) * np.float32(0.125)
        state[pb + 3] = np.float32(pass_on_bomb[rel_s]) * np.float32(0.25)

    next_cnt = int(public_counts_rel[1])
    partner_cnt = int(public_counts_rel[2])
    prev_cnt = int(public_counts_rel[3])
    state[STATE_COL_OPP_CONSEC_CONTROLS] = np.float32(opp_consec_controls) * np.float32(0.125)
    state[STATE_COL_TEAM_CONSEC_PASSES] = np.float32(team_consec_passes) / np.float32(6.0)
    state[STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY] = np.float32(opp_cards_since_team_play) / np.float32(20.0)
    state[STATE_COL_LAST_TEAM_PLAY_WAS_BOMB] = np.float32(last_team_play_was_bomb)
    state[STATE_COL_ANY_OPP_LE2] = 1.0 if ((1 <= next_cnt <= 2) or (1 <= prev_cnt <= 2)) else 0.0
    state[STATE_COL_ANY_OPP_EQ1] = 1.0 if (next_cnt == 1 or prev_cnt == 1) else 0.0
    state[STATE_COL_PARTNER_LE2] = 1.0 if (1 <= partner_cnt <= 2) else 0.0

    # 3. Right-aligned full-game history [128, 42] (last 64 rows, first 38 cols == bit-exact v2)
    if total_ev > 0:
        start_idx = max(0, total_ev - HISTORY_LEN)
        win_len = total_ev - start_idx
        row_offset = HISTORY_LEN - win_len
        for j in range(win_len):
            idx = start_idx + j
            row = row_offset + j
            rs = rel_seats[idx]
            ki = kind_idxs[idx]
            is_pass = ki == KIND_PASS_IDX
            r_lvl_idx = PASS_RANK_IDX if is_pass else int(lvl_rank_row[raw_rank_idxs[idx]])

            hist[row, rs] = 1.0
            hist[row, 4 + ki] = 1.0
            hist[row, 15 + r_lvl_idx] = 1.0
            hist[row, HIST_COL_SIZE] = np.float32(sizes[idx]) / np.float32(10.0)
            hist[row, HIST_COL_IS_PASS] = 1.0 if is_pass else 0.0
            hist[row, HIST_COL_IS_BOMB_FAMILY] = 1.0 if (ki in BOMB_KIND_INDICES) else 0.0
            hist[row, HIST_COL_IS_FREE_LEAD] = 1.0 if fl_flags[idx] else 0.0
            hist[row, HIST_COL_WILDS_USED] = np.float32(wilds_list[idx]) * np.float32(0.5)
            hist[row, HIST_COL_REMAINING_AFTER] = np.float32(rem_after[idx]) / np.float32(27.0)
            hist[row, HIST_COL_IS_VALID_EVENT] = 1.0
            # Schema v3 columns [38:42]
            hist[row, HIST_COL_IS_BEAT_PARTNER] = 1.0 if ev_beat_partner[idx] else 0.0
            hist[row, HIST_COL_IS_BEAT_OPP] = 1.0 if ev_beat_opp[idx] else 0.0
            hist[row, HIST_COL_IS_PASS_ON_OPP_NONBOMB] = 1.0 if ev_pass_on_opp_nonbomb[idx] else 0.0
            hist[row, HIST_COL_SPENT_CTRL_CARDS] = np.float32(spent_ctrl_list[idx]) * np.float32(0.25)

    team_ctrl_ratio = (
        float(team_free_leads) / float(total_free_leads) if total_free_leads > 0 else 0.5
    )
    opp_bombs_played = (
        bomb4_plays[1]
        + bomb5p_plays[1]
        + sf_plays[1]
        + fk_plays[1]
        + bomb4_plays[3]
        + bomb5p_plays[3]
        + sf_plays[3]
        + fk_plays[3]
    )
    return hist, total_ev, team_ctrl_ratio, opp_bombs_played


def encode_public_state(
    my_seat: int,
    level: str,
    my_hand: Sequence[str] | np.ndarray,
    public_counts_rel: Sequence[int],
    played_by_rel_seat: np.ndarray | Sequence[Any],
    current_kind: str | None,
    current_rank: str | None,
    current_size: int,
    current_cards: Sequence[str] | np.ndarray | None,
    last_player_rel: int | str | None,
    history_events: Sequence[dict[str, Any]],
    *,
    played_by_self: Sequence[str] | np.ndarray | None = None,
    first_finisher_rel: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode strictly relative-seat Schema v3 public state (``[606]``) and history (``[128, 42]``)."""
    seat = int(my_seat)
    if not (0 <= seat <= 3):
        raise ValueError(f"my_seat must be in 0..3, got {my_seat!r}")
    if len(public_counts_rel) != 4:
        raise ValueError(f"public_counts_rel must have length 4, got {len(public_counts_rel)}")

    lvl = normalize_level(level)
    lvl_idx = level_to_idx(lvl)
    perm = LEVEL_PERMS[lvl_idx]
    w_idx = wild_card_idx(lvl_idx)
    w_mat_t = FLUSH_WINDOW_MAT_BY_LEVEL_T[lvl_idx]

    my_hand_54 = cards_to_count_vec(my_hand, dtype=np.float32)
    played_rel_4x54, total_played_54 = _parse_played_by_rel_seat(
        played_by_rel_seat,
        played_by_self=played_by_self,
    )
    played_others_3x54 = played_rel_4x54[1:4]
    if (
        float(my_hand_54.min()) < -1e-6
        or float(played_rel_4x54.min()) < -1e-6
        or float(total_played_54.min()) < -1e-6
    ):
        raise ValueError("double-deck conservation violated in encode_public_state: negative card counts")
    raw_unseen = 2.0 - my_hand_54 - total_played_54
    min_unseen = float(raw_unseen.min())
    max_unseen = float(raw_unseen.max())
    if min_unseen < -1e-6 or max_unseen > 2.0 + 1e-6:
        raise ValueError(
            f"double-deck conservation violated in encode_public_state: "
            f"2 - my_hand - total_played out of [0, 2] (min={min_unseen:.4f}, max={max_unseen:.4f})"
        )
    unseen_54 = np.clip(raw_unseen, 0.0, 2.0)

    state = np.zeros(STATE_DIM, dtype=np.float32)
    state[STATE_OFFSET_MY_HAND_NAT : STATE_OFFSET_MY_HAND_NAT + CARD_DIM] = my_hand_54 * 0.5
    state[STATE_OFFSET_MY_HAND_LVL : STATE_OFFSET_MY_HAND_LVL + CARD_DIM] = my_hand_54[perm] * 0.5
    state[STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + CARD_DIM] = unseen_54 * 0.5
    state[STATE_OFFSET_UNSEEN_LVL : STATE_OFFSET_UNSEEN_LVL + CARD_DIM] = unseen_54[perm] * 0.5
    state[STATE_OFFSET_PLAYED_OTHERS : STATE_OFFSET_PLAYED_OTHERS + 3 * CARD_DIM] = (
        played_others_3x54.reshape(-1) * 0.5
    )

    norm_ck = normalize_kind(current_kind)
    cur_sz = int(current_size or 0)
    is_free_lead = (norm_ck == "PASS") or (cur_sz <= 0)
    lp_idx = 0

    if is_free_lead:
        state[STATE_OFFSET_CURRENT_KIND + KIND_PASS_IDX] = 1.0
        state[STATE_OFFSET_CURRENT_RANK + PASS_RANK_IDX] = 1.0
        state[STATE_COL_CURRENT_SIZE] = 0.0
        state[STATE_COL_IS_FREE_LEAD] = 1.0
        state[STATE_OFFSET_LAST_PLAYER + 0] = 1.0
    else:
        cur_cards_54: np.ndarray | None = None
        if current_cards is not None:
            cur_cards_54 = cards_to_count_vec(current_cards, dtype=np.float32)
            state[STATE_OFFSET_CURRENT_CARDS : STATE_OFFSET_CURRENT_CARDS + CARD_DIM] = cur_cards_54 * 0.5
        state[STATE_OFFSET_CURRENT_KIND + ACTION_KIND_TO_IDX[norm_ck]] = 1.0
        if is_missing_rank(current_rank):
            if current_cards is None:
                raise ValueError(
                    f"current_rank is missing ({current_rank!r}) on non-free-lead turn "
                    f"(kind={norm_ck!r}) and current_cards is None"
                )
            if isinstance(current_cards, np.ndarray):
                assert cur_cards_54 is not None
                inferred_cards = _count_vec_to_cards(cur_cards_54)
            else:
                inferred_cards = list(current_cards)
            if not inferred_cards:
                raise ValueError(
                    f"current_rank is missing ({current_rank!r}) on non-free-lead turn "
                    f"(kind={norm_ck!r}) and current_cards is empty"
                )
            norm_cr = infer_action_rank(norm_ck, inferred_cards, lvl)
        else:
            norm_cr = normalize_rank(current_rank)
            if norm_cr == "PASS":
                raise ValueError(f"invalid PASS rank for non-free-lead turn (kind={norm_ck!r})")
        cr_lvl_idx = int(LEVEL_RANK_STRENGTH[lvl_idx, ALL_RANK_TO_IDX[norm_cr]])
        state[STATE_OFFSET_CURRENT_RANK + cr_lvl_idx] = 1.0
        state[STATE_COL_CURRENT_SIZE] = float(cur_sz) / 10.0
        state[STATE_COL_IS_FREE_LEAD] = 0.0
        lp_idx = _parse_last_player_rel(last_player_rel, is_free_lead=False)
        state[STATE_OFFSET_LAST_PLAYER + lp_idx] = 1.0

    for rel_s in range(4):
        cnt = int(public_counts_rel[rel_s])
        state[STATE_OFFSET_PUBLIC_COUNTS + rel_s] = float(cnt) / 27.0
        if 0 <= cnt <= 4:
            state[STATE_OFFSET_LOW_COUNTS + rel_s * 5 + cnt] = 1.0
        if cnt == 5:
            state[STATE_OFFSET_CNT_EQ5 + rel_s] = 1.0

    state[STATE_OFFSET_LEVEL_OH + lvl_idx] = 1.0
    state[STATE_COL_MY_WILD_COUNT] = float(my_hand_54[w_idx]) * 0.5
    state[STATE_COL_TOTAL_PLAYED] = float(total_played_54.sum()) / 108.0
    state[STATE_COL_HAND_SIZE] = float(my_hand_54.sum()) / 27.0

    hist, total_ev, team_ctrl_ratio, opp_bombs_played = _encode_history_and_persistent_state(
        seat,
        lvl,
        lvl_idx,
        w_idx,
        public_counts_rel,
        played_rel_4x54,
        history_events,
        first_finisher_rel,
        state,
    )

    # ---- Schema v3 State Extensions [582:606] ----
    next_cnt = int(public_counts_rel[1])
    partner_cnt = int(public_counts_rel[2])
    prev_cnt = int(public_counts_rel[3])

    active_opp_cnts = [c for c in (next_cnt, prev_cnt) if c > 0]
    min_opp_cnt = min(active_opp_cnts) if active_opp_cnts else 0
    ctrl_opp_cnt = next_cnt if lp_idx == 2 else (prev_cnt if lp_idx == 4 else 0)

    state[STATE_COL_ANY_OPP_LE5] = 1.0 if ((1 <= next_cnt <= 5) or (1 <= prev_cnt <= 5)) else 0.0
    state[STATE_COL_CTRL_OPP_LE5] = 1.0 if (1 <= ctrl_opp_cnt <= 5) else 0.0
    state[STATE_COL_CTRL_OPP_LE3] = 1.0 if (1 <= ctrl_opp_cnt <= 3) else 0.0
    state[STATE_COL_PARTNER_LE5] = 1.0 if (1 <= partner_cnt <= 5) else 0.0
    state[STATE_COL_PARTNER_IN_CTRL] = 1.0 if (lp_idx == 3) else 0.0
    state[STATE_COL_MIN_OPP_CARDS] = np.float32(min_opp_cnt) / np.float32(27.0)
    state[STATE_COL_PARTNER_MINUS_OPP] = np.float32(partner_cnt - min_opp_cnt) / np.float32(27.0)

    # Hand-partition structure summary (same deterministic estimator as action encoder)
    h_int = np.rint(my_hand_54).astype(np.int64)
    my_wilds = int(h_int[w_idx])
    my_rank_cnt = h_int[:52].reshape(4, 13).sum(axis=0)
    if my_wilds:
        my_rank_cnt[lvl_idx] -= my_wilds
    my_bj = int(h_int[BJ_CARD_IDX])
    my_rj = int(h_int[RJ_CARD_IDX])
    my_total = int(h_int.sum())

    est_t, strand_low, nat_str_ext = estimate_hand_turns_batch(
        my_rank_cnt[None, :],
        np.array([my_bj], dtype=np.int64),
        np.array([my_rj], dtype=np.int64),
        np.array([my_wilds], dtype=np.int64),
        np.array([my_total], dtype=np.int64),
        lvl_idx,
    )
    nat4 = int(np.count_nonzero(my_rank_cnt == 4))
    nat5 = int(np.count_nonzero(my_rank_cnt == 5))
    nat6p = int(np.count_nonzero(my_rank_cnt >= 6))
    has_fk = 1 if (my_bj == 2 and my_rj == 2) else 0
    sf_scores = (my_hand_54 > 0.5).astype(np.float32) @ w_mat_t
    nat_sf = int(np.count_nonzero(sf_scores >= 5.0))
    feas_sf = int(np.count_nonzero(sf_scores + float(my_wilds) >= 5.0))
    triples_cnt = int(np.count_nonzero(my_rank_cnt == 3))
    pairs_cnt = int(np.count_nonzero(my_rank_cnt == 2))
    tp_feas = min(triples_cnt + my_wilds, pairs_cnt + triples_cnt)

    max_tier = 0
    if has_fk:
        max_tier = 5
    elif nat6p > 0:
        max_tier = 4
    elif feas_sf > 0:
        max_tier = 3
    elif nat5 > 0 or int(np.count_nonzero((my_rank_cnt > 0) & (my_rank_cnt + my_wilds >= 5))) > 0:
        max_tier = 2
    elif nat4 > 0 or int(np.count_nonzero((my_rank_cnt > 0) & (my_rank_cnt + my_wilds >= 4))) > 0:
        max_tier = 1

    eff_rj = 0 if has_fk else my_rj
    eff_bj = 0 if has_fk else my_bj
    no_top_ctrl = 1 if (my_rj + my_bj + my_wilds == 0) else 0
    plain_lvl = int(my_rank_cnt[lvl_idx]) if my_rank_cnt[lvl_idx] < 4 else 0
    loose_low = max(0.0, float(strand_low[0]) - float(my_wilds))
    excess_singles = max(0.0, loose_low - 4.0)
    open_strength = (
        3.8 * has_fk
        + 1.6 * my_wilds
        + 0.9 * eff_rj
        + 0.45 * eff_bj
        + (2.5 if nat_sf > 0 else 0.0)
        + 1.7 * nat4
        + 2.8 * nat5
        + 3.8 * nat6p
        + 0.45 * plain_lvl
        - 0.35 * excess_singles
        - (0.50 if no_top_ctrl else 0.0)
    )

    state[STATE_COL_MY_EST_TURNS] = est_t[0] / np.float32(15.0)
    state[STATE_COL_MY_STRANDED_LOW_SINGLES] = strand_low[0] / np.float32(15.0)
    state[STATE_COL_MY_NAT_STRAIGHTS] = np.float32(min(int(nat_str_ext[0]), 6)) / np.float32(6.0)
    state[STATE_COL_MY_TRIPLE_PLUS_FEAS] = np.float32(min(tp_feas, 6)) / np.float32(6.0)
    state[STATE_COL_MY_TOTAL_BOMBS_SF] = np.float32(min(nat4 + nat5 + nat6p + has_fk + (1 if feas_sf > 0 else 0), 6)) / np.float32(6.0)
    state[STATE_COL_MY_MAX_BOMB_TIER] = np.float32(max_tier) / np.float32(5.0)
    state[STATE_COL_MY_OPEN_STRENGTH] = np.float32(open_strength) / np.float32(10.0)

    unseen_jokers = float(unseen_54[BJ_CARD_IDX] + unseen_54[RJ_CARD_IDX])
    unseen_lvl_cards = float(unseen_54[lvl_idx] + unseen_54[13 + lvl_idx] + unseen_54[26 + lvl_idx] + unseen_54[39 + lvl_idx])
    state[STATE_COL_UNSEEN_JOKERS] = np.float32(unseen_jokers) * np.float32(0.25)
    state[STATE_COL_UNSEEN_LEVEL_CARDS] = np.float32(unseen_lvl_cards) * np.float32(0.125)
    state[STATE_COL_TOTAL_EVENTS_NORM] = np.float32(min(total_ev, 160)) / np.float32(128.0)
    state[STATE_COL_EVENTS_GT64] = 1.0 if total_ev > 64 else 0.0
    state[STATE_COL_TEAM_CTRL_RATIO] = np.float32(team_ctrl_ratio)
    state[STATE_COL_OPP_BOMBS_PLAYED] = np.float32(min(opp_bombs_played, 6)) / np.float32(6.0)

    return state, hist


def encode_actions_vectorized(
    my_hand_54: np.ndarray | Sequence[str],
    level: str,
    canonical_actions: Sequence[CanonicalAction],
    public_counts_rel: Sequence[int],
    current_kind: str | None,
    *,
    last_player_rel: int | str | None = None,
) -> np.ndarray:
    """Strictly NumPy-vectorized Schema v3 action encoder returning ``[N, 144]`` float32.

    Guarantees ``out[:, :128]`` is bit-exact with Schema v2.
    """
    n = len(canonical_actions)
    if n == 0:
        return np.zeros((0, ACTION_DIM), dtype=np.float32)
    if len(public_counts_rel) != 4:
        raise ValueError(f"public_counts_rel must have length 4, got {len(public_counts_rel)}")

    lvl = normalize_level(level)
    lvl_idx = level_to_idx(lvl)
    w_idx = wild_card_idx(lvl_idx)
    w_mat_t = FLUSH_WINDOW_MAT_BY_LEVEL_T[lvl_idx]

    hand_54 = cards_to_count_vec(my_hand_54, dtype=np.int64)

    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX
    kind_list: list[int] = []
    rank_list: list[int] = []
    flat_indices: list[int] = []
    append_k = kind_list.append
    append_r = rank_list.append
    append_f = flat_indices.append

    for i, act in enumerate(canonical_actions):
        append_k(k2i[act.kind])
        append_r(r2i[act.rank])
        if act.cards:
            base = i * CARD_DIM
            for c in act.cards:
                append_f(base + c2i[c])

    kind_idxs = np.array(kind_list, dtype=np.int64)
    raw_rank_idxs = np.array(rank_list, dtype=np.int64)

    if flat_indices:
        played_mat = np.bincount(
            np.asarray(flat_indices, dtype=np.int64),
            minlength=n * CARD_DIM,
        ).reshape(n, CARD_DIM)
    else:
        played_mat = np.zeros((n, CARD_DIM), dtype=np.int64)

    after_mat = hand_54[None, :] - played_mat
    if after_mat.min() < 0:
        bad_row = int(np.argmax(np.any(after_mat < 0, axis=1)))
        raise ValueError(
            f"canonical action {bad_row} ({canonical_actions[bad_row]}) uses cards not in my_hand_54"
        )

    out = np.zeros((n, ACTION_DIM), dtype=np.float32)

    # 1. Played cards in natural 54-card coordinate (0..53)
    played_view = out[:, ACTION_OFFSET_PLAYED_NAT : ACTION_OFFSET_PLAYED_NAT + CARD_DIM]
    played_view[:] = played_mat
    played_view *= 0.5

    # 2. Kind & level-aligned rank one-hot, normalized strength, monotonic beat key
    rows = np.arange(n, dtype=np.int64)
    lvl_rank_idxs = LEVEL_RANK_STRENGTH[lvl_idx, raw_rank_idxs]
    norm_str = ACTION_NORM_STRENGTH_LUT[lvl_idx, kind_idxs, raw_rank_idxs]
    out[rows, ACTION_OFFSET_KIND_OH + kind_idxs] = 1.0
    out[rows, ACTION_OFFSET_RANK_LVL_OH + lvl_rank_idxs] = 1.0
    out[:, ACTION_COL_NORM_STRENGTH] = norm_str

    is_pass = kind_idxs == KIND_PASS_IDX
    non_pass = ~is_pass
    card_counts = played_mat.sum(axis=1)
    before_total = int(hand_54.sum())
    after_totals = before_total - card_counts
    wilds_used = played_mat[:, w_idx]
    after_wilds = after_mat[:, w_idx]
    is_bomb_family = IS_BOMB_KIND_LUT[kind_idxs]
    is_finishing = after_totals == 0

    lvl_rank_div14 = lvl_rank_idxs.astype(np.float32) / np.float32(14.0)
    raw_rank_div14 = raw_rank_idxs.astype(np.float32) / np.float32(14.0)
    beat_key = np.zeros(n, dtype=np.float32)
    nonbomb_play = non_pass & (~is_bomb_family)
    if np.any(nonbomb_play):
        beat_key[nonbomb_play] = np.float32(0.05) + np.float32(0.35) * norm_str[nonbomb_play]
    is_bomb = kind_idxs == KIND_BOMB_IDX
    if np.any(is_bomb):
        b4 = is_bomb & (card_counts <= 4)
        b5 = is_bomb & (card_counts == 5)
        b6 = is_bomb & (card_counts == 6)
        b7 = is_bomb & (card_counts == 7)
        b8 = is_bomb & (card_counts >= 8)
        if np.any(b4):
            beat_key[b4] = np.float32(0.45) + np.float32(0.08) * lvl_rank_div14[b4]
        if np.any(b5):
            beat_key[b5] = np.float32(0.55) + np.float32(0.08) * lvl_rank_div14[b5]
        if np.any(b6):
            beat_key[b6] = np.float32(0.76) + np.float32(0.06) * lvl_rank_div14[b6]
        if np.any(b7):
            beat_key[b7] = np.float32(0.83) + np.float32(0.05) * lvl_rank_div14[b7]
        if np.any(b8):
            beat_key[b8] = np.float32(0.90) + np.float32(0.05) * lvl_rank_div14[b8]
    is_sf = kind_idxs == KIND_STRAIGHT_FLUSH_IDX
    if np.any(is_sf):
        beat_key[is_sf] = np.float32(0.66) + np.float32(0.08) * raw_rank_div14[is_sf]
    is_fk = kind_idxs == KIND_FOUR_KINGS_IDX
    if np.any(is_fk):
        beat_key[is_fk] = np.float32(1.0)
    out[:, ACTION_COL_MONOTONIC_BEAT_KEY] = beat_key

    out[:, ACTION_COL_CARD_COUNT] = card_counts * np.float32(0.125)
    out[:, ACTION_COL_WILDS_USED] = wilds_used * np.float32(0.5)
    out[:, ACTION_COL_IS_PASS] = is_pass
    out[:, ACTION_COL_IS_BOMB_FAMILY] = is_bomb_family
    out[:, ACTION_COL_IS_FINISHING] = is_finishing

    # 3. Natural & wild-assisted bomb counts BEFORE & AFTER
    before_wilds = int(hand_54[w_idx])
    before_rank_cnt = hand_54[:52].reshape(4, 13).sum(axis=0)
    if before_wilds:
        before_rank_cnt[lvl_idx] -= before_wilds
    nat_4_before = float(np.count_nonzero(before_rank_cnt == 4))
    nat_5p_before = float(np.count_nonzero(before_rank_cnt >= 5))
    fk_before = 1 if (hand_54[BJ_CARD_IDX] == 2 and hand_54[RJ_CARD_IDX] == 2) else 0

    after_rank_cnt = after_mat[:, :52].reshape(n, 4, 13).sum(axis=1)
    if before_wilds:
        after_rank_cnt[:, lvl_idx] -= after_wilds

    nat_4_after = (after_rank_cnt == 4).sum(axis=1)
    nat_5p_after = (after_rank_cnt >= 5).sum(axis=1)
    fk_after = (after_mat[:, BJ_CARD_IDX] == 2) & (after_mat[:, RJ_CARD_IDX] == 2)

    has_rank_bomb_before = before_rank_cnt >= 4
    if np.any(has_rank_bomb_before):
        is_rank_bomb = kind_idxs == KIND_BOMB_IDX
        broken_natural_bombs = (
            has_rank_bomb_before[None, :]
            & (after_rank_cnt < 4)
            & ~(is_rank_bomb[:, None] & (after_rank_cnt == 0))
        ).sum(axis=1)
    else:
        broken_natural_bombs = np.zeros(n, dtype=np.int64)

    if fk_before:
        broken_natural_bombs = broken_natural_bombs + ((~fk_after) & (kind_idxs != KIND_FOUR_KINGS_IDX))

    before_sf_scores = (hand_54 > 0).astype(np.float32) @ w_mat_t
    feasible_sf_before_int = int(np.count_nonzero(before_sf_scores + float(before_wilds) >= 5.0))
    natural_sf_before_int = int(np.count_nonzero(before_sf_scores >= 5.0))

    after_sf_scores = (after_mat > 0).astype(np.float32) @ w_mat_t
    feasible_sf_after = (after_sf_scores + after_wilds[:, None].astype(np.float32) >= 5.0).sum(axis=1)
    natural_sf_after = (after_sf_scores >= 5.0).sum(axis=1)

    out[:, ACTION_COL_NAT4_BEFORE] = nat_4_before * 0.25
    out[:, ACTION_COL_NAT4_AFTER] = nat_4_after * np.float32(0.25)
    out[:, ACTION_COL_NAT5P_BEFORE] = nat_5p_before * 0.25
    out[:, ACTION_COL_NAT5P_AFTER] = nat_5p_after * np.float32(0.25)
    out[:, ACTION_COL_FK_BEFORE] = float(fk_before)
    out[:, ACTION_COL_FK_AFTER] = fk_after
    out[:, ACTION_COL_BROKEN_NATURAL_BOMBS] = broken_natural_bombs
    out[:, ACTION_COL_BREAKS_ANY_NATURAL_BOMB] = broken_natural_bombs > 0
    out[:, ACTION_COL_FEASIBLE_SF_BEFORE] = np.float32(feasible_sf_before_int) / np.float32(10.0)
    out[:, ACTION_COL_FEASIBLE_SF_AFTER] = feasible_sf_after.astype(np.float32) / np.float32(10.0)
    out[:, ACTION_COL_NATURAL_SF_BEFORE] = np.float32(natural_sf_before_int) * np.float32(0.25)
    out[:, ACTION_COL_NATURAL_SF_AFTER] = natural_sf_after * np.float32(0.25)
    out[:, ACTION_COL_AFTER_WILDS] = after_wilds * np.float32(0.5)
    out[:, ACTION_COL_AFTER_TOTAL] = after_totals.astype(np.float32) / np.float32(27.0)

    # 4. Wild-assisted preservation, hand-structure deltas, control cards
    wild_bomb4p_before = int(
        np.count_nonzero((before_rank_cnt > 0) & (before_rank_cnt + before_wilds >= 4))
    )
    wild_bomb4p_after = ((after_rank_cnt > 0) & (after_rank_cnt + after_wilds[:, None] >= 4)).sum(axis=1)
    out[:, ACTION_COL_WILD_BOMB4P_BEFORE] = np.float32(wild_bomb4p_before) * np.float32(0.25)
    out[:, ACTION_COL_WILD_BOMB4P_AFTER] = wild_bomb4p_after.astype(np.float32) * np.float32(0.25)

    nonbomb_nonfin = (~is_bomb_family) & (~is_finishing)
    out[:, ACTION_COL_BREAKS_WILD_BOMB_OR_SF] = (
        nonbomb_nonfin
        & non_pass
        & (
            (wilds_used > 0)
            | (wild_bomb4p_after < wild_bomb4p_before)
            | (feasible_sf_after < feasible_sf_before_int)
        )
    )
    out[:, ACTION_COL_NONBOMB_WILD_WASTE] = np.where(
        nonbomb_nonfin & (wilds_used > 0),
        wilds_used.astype(np.float32) * np.float32(0.5),
        np.float32(0.0),
    )

    before_single_ranks = int(np.count_nonzero(before_rank_cnt == 1))
    before_pair_ranks = int(np.count_nonzero(before_rank_cnt == 2))
    before_triple_ranks = int(np.count_nonzero(before_rank_cnt == 3))
    after_single_ranks = (after_rank_cnt == 1).sum(axis=1)
    after_pair_ranks = (after_rank_cnt == 2).sum(axis=1)
    after_triple_ranks = (after_rank_cnt == 3).sum(axis=1)

    out[:, ACTION_COL_AFTER_SINGLE_RANKS] = after_single_ranks.astype(np.float32) / np.float32(13.0)
    out[:, ACTION_COL_AFTER_PAIR_RANKS] = after_pair_ranks.astype(np.float32) / np.float32(13.0)
    out[:, ACTION_COL_AFTER_TRIPLE_RANKS] = after_triple_ranks.astype(np.float32) * np.float32(0.125)
    out[:, ACTION_COL_DELTA_SINGLE_RANKS] = (
        (after_single_ranks - before_single_ranks).astype(np.float32) / np.float32(6.0)
    )
    out[:, ACTION_COL_DELTA_PAIR_RANKS] = (
        (after_pair_ranks - before_pair_ranks).astype(np.float32) / np.float32(6.0)
    )
    out[:, ACTION_COL_DELTA_TRIPLE_RANKS] = (
        (after_triple_ranks - before_triple_ranks).astype(np.float32) * np.float32(0.25)
    )

    before_sw_scores = (before_rank_cnt > 0).astype(np.float32) @ STRAIGHT_WINDOW_RANK_MAT_T
    before_straight_windows = int(np.count_nonzero(before_sw_scores + float(before_wilds) >= 5.0))
    after_sw_scores = (after_rank_cnt > 0).astype(np.float32) @ STRAIGHT_WINDOW_RANK_MAT_T
    after_straight_windows = (
        after_sw_scores + after_wilds[:, None].astype(np.float32) >= 5.0
    ).sum(axis=1)
    out[:, ACTION_COL_AFTER_STRAIGHT_WINDOWS] = (
        after_straight_windows.astype(np.float32) / np.float32(10.0)
    )
    out[:, ACTION_COL_DELTA_STRAIGHT_WINDOWS] = (
        (after_straight_windows - before_straight_windows).astype(np.float32) / np.float32(10.0)
    )

    before_ctrl = int(hand_54[RJ_CARD_IDX]) + int(hand_54[BJ_CARD_IDX]) + int(before_rank_cnt[lvl_idx])
    after_ctrl = after_mat[:, RJ_CARD_IDX] + after_mat[:, BJ_CARD_IDX] + after_rank_cnt[:, lvl_idx]
    if lvl_idx != ACE_RANK_IDX:
        before_ctrl += int(before_rank_cnt[ACE_RANK_IDX])
        after_ctrl = after_ctrl + after_rank_cnt[:, ACE_RANK_IDX]
    out[:, ACTION_COL_AFTER_CONTROL_CARDS] = after_ctrl.astype(np.float32) * np.float32(0.125)
    out[:, ACTION_COL_SPENT_CONTROL_CARDS] = (before_ctrl - after_ctrl).astype(np.float32) * np.float32(0.25)

    # 5. Schema v2 opponent/partner count-match & table-context indicators
    next_cnt = int(public_counts_rel[1])
    partner_cnt = int(public_counts_rel[2])
    prev_cnt = int(public_counts_rel[3])

    if next_cnt > 0:
        out[:, ACTION_COL_LEN_EQ_NEXT] = non_pass & (card_counts == next_cnt)
        if next_cnt <= 2:
            out[:, ACTION_COL_NEXT_LE2_PAIR] = kind_idxs == KIND_PAIR_IDX
    if prev_cnt > 0:
        out[:, ACTION_COL_LEN_EQ_PREV] = non_pass & (card_counts == prev_cnt)
    if partner_cnt > 0:
        out[:, ACTION_COL_LEN_EQ_PARTNER] = non_pass & (card_counts == partner_cnt)
        if partner_cnt == 1:
            out[:, ACTION_COL_PARTNER_EQ1_NONPASS] = non_pass

    norm_ck = normalize_kind(current_kind)
    is_free_lead_ctx = norm_ck == "PASS"
    if is_free_lead_ctx:
        out[:, ACTION_COL_IS_FREE_LEAD_CTX] = 1.0
        if next_cnt == 1 or prev_cnt == 1:
            out[:, ACTION_COL_OPP_EQ1_FREE_SINGLE] = kind_idxs == KIND_SINGLE_IDX
        if partner_cnt == 1:
            out[:, ACTION_COL_PARTNER_EQ1_FREE_SINGLE] = kind_idxs == KIND_SINGLE_IDX
        if partner_cnt == 2:
            out[:, ACTION_COL_PARTNER_EQ2_FREE_PAIR] = kind_idxs == KIND_PAIR_IDX
    else:
        if norm_ck not in BOMB_KINDS:
            out[:, ACTION_COL_IS_BOMB_OVER_NONBOMB] = is_bomb_family
        ck_idx = k2i[norm_ck]
        out[:, ACTION_COL_IS_SAME_KIND_FOLLOW] = non_pass & (kind_idxs == ck_idx)
        has_any_nonpass = bool(np.any(non_pass))
        has_any_nonbomb_nonpass = bool(np.any(non_pass & (~is_bomb_family)))
        if has_any_nonpass and (not has_any_nonbomb_nonpass):
            out[:, ACTION_COL_ONLY_BOMB_RESPONSE] = 1.0

    # ---- 6. Schema v3 Action Extensions [128:144] ----
    est_before_arr, strand_before_arr, _ = estimate_hand_turns_batch(
        before_rank_cnt[None, :],
        np.array([int(hand_54[BJ_CARD_IDX])], dtype=np.int64),
        np.array([int(hand_54[RJ_CARD_IDX])], dtype=np.int64),
        np.array([before_wilds], dtype=np.int64),
        np.array([before_total], dtype=np.int64),
        lvl_idx,
    )
    est_before = float(est_before_arr[0])
    strand_before = float(strand_before_arr[0])

    est_after, strand_after, _ = estimate_hand_turns_batch(
        after_rank_cnt,
        after_mat[:, BJ_CARD_IDX],
        after_mat[:, RJ_CARD_IDX],
        after_wilds,
        after_totals,
        lvl_idx,
    )
    out[:, ACTION_COL_EST_TURNS_BEFORE] = np.float32(est_before) / np.float32(15.0)
    out[:, ACTION_COL_EST_TURNS_AFTER] = est_after / np.float32(15.0)
    out[:, ACTION_COL_DELTA_EST_TURNS] = (np.float32(est_before) - est_after) / np.float32(5.0)
    out[:, ACTION_COL_STRANDED_LOW_SINGLES_AFTER] = strand_after / np.float32(15.0)
    out[:, ACTION_COL_DELTA_STRANDED_LOW_SINGLES] = (np.float32(strand_before) - strand_after) / np.float32(5.0)

    has_after_bomb = (nat_4_after + nat_5p_after + feasible_sf_after > 0) | fk_after
    can_finish_2t = is_finishing | (est_after <= 1.01) | ((est_after <= 2.01) & (has_after_bomb | (after_ctrl >= 1)))
    out[:, ACTION_COL_AFTER_CAN_FINISH_2TURNS] = can_finish_2t.astype(np.float32)

    if is_free_lead_ctx:
        out[:, ACTION_COL_IS_5PLUS_NONBOMB_FREE_LEAD] = _FIVE_PLUS_NONBOMB_LUT[kind_idxs].astype(np.float32)

    lp_idx = _parse_last_player_rel(last_player_rel, is_free_lead=is_free_lead_ctx)
    ctrl_opp_cnt = next_cnt if lp_idx == 2 else (prev_cnt if lp_idx == 4 else 0)
    ctrl_opp_le5 = (not is_free_lead_ctx) and (1 <= ctrl_opp_cnt <= 5)
    has_any_bomb_legal = bool(np.any(is_bomb_family))

    if ctrl_opp_le5:
        out[:, ACTION_COL_IS_PASS_WHEN_CTRL_OPP_LE5] = is_pass.astype(np.float32)
        if has_any_bomb_legal:
            out[:, ACTION_COL_IS_PASS_CTRL_OPP_LE5_HAVE_BOMB] = is_pass.astype(np.float32)
        out[:, ACTION_COL_IS_BOMB_INTERCEPT_CTRL_OPP_LE5] = is_bomb_family.astype(np.float32)

    total_played = 108 - (
        int(public_counts_rel[0]) + next_cnt + partner_cnt + prev_cnt
    )
    active_opps = [c for c in (next_cnt, prev_cnt) if c > 0]
    min_opp_cnt = min(active_opps) if active_opps else 27
    if total_played < 32 and min_opp_cnt > 8:
        out[:, ACTION_COL_IS_BOMB_EARLY_NON_URGENT] = is_bomb_family.astype(np.float32)

    bomb_tier = np.zeros(n, dtype=np.float32)
    if np.any(is_bomb):
        bomb_tier[is_bomb & (card_counts <= 4)] = np.float32(0.25)
        bomb_tier[is_bomb & (card_counts == 5)] = np.float32(0.45)
        bomb_tier[is_bomb & (card_counts >= 6)] = np.float32(0.85)
    if np.any(is_sf):
        bomb_tier[is_sf] = np.float32(0.65)
    if np.any(is_fk):
        bomb_tier[is_fk] = np.float32(1.0)
    out[:, ACTION_COL_BOMB_TIER_NORM] = bomb_tier

    if is_free_lead_ctx and (1 <= partner_cnt <= 5):
        out[:, ACTION_COL_FREE_LEAD_MATCH_PARTNER_LOW] = (
            nonbomb_play & (card_counts == partner_cnt) & (norm_str <= 0.45)
        ).astype(np.float32)
    if (not is_free_lead_ctx) and (lp_idx == 3):
        out[:, ACTION_COL_IS_OVERRIDE_PARTNER_CTRL] = non_pass.astype(np.float32)
        if 1 <= partner_cnt <= 5:
            out[:, ACTION_COL_PASS_PRESERVE_PARTNER_LE5] = is_pass.astype(np.float32)
    if is_free_lead_ctx and (1 <= next_cnt <= 5):
        out[:, ACTION_COL_FREE_LEAD_BLOCK_NEXT_OPP_LE5] = (
            non_pass & (card_counts != next_cnt)
        ).astype(np.float32)

    return out


def _hands_to_rel_matrix(
    my_seat: int,
    all_4_hands_cw: Sequence[Sequence[str] | np.ndarray],
    *,
    offsets: tuple[int, ...] = (0, 1, 2, 3),
) -> np.ndarray:
    seat = int(my_seat)
    if not (0 <= seat <= 3):
        raise ValueError(f"my_seat must be in 0..3, got {my_seat!r}")
    if len(all_4_hands_cw) != 4:
        raise ValueError(f"all_4_hands_cw must have length 4, got {len(all_4_hands_cw)}")
    return np.stack(
        [cards_to_count_vec(all_4_hands_cw[(seat + off) % 4], dtype=np.int16) for off in offsets],
        axis=0,
    )


def encode_privileged_full_state(
    my_seat: int,
    level: str,
    all_4_hands_cw: Sequence[Sequence[str] | np.ndarray],
    partner_mode: int | str,
    public_state_vec: np.ndarray,
) -> np.ndarray:
    """Encode training-only privileged full state (``[698]`` float32) for OracleCritic."""
    if public_state_vec.shape != (STATE_DIM,):
        raise ValueError(
            f"public_state_vec must have shape ({STATE_DIM},), got {public_state_vec.shape}"
        )

    lvl = normalize_level(level)
    lvl_idx = level_to_idx(lvl)
    perm = LEVEL_PERMS[lvl_idx]
    w_idx = wild_card_idx(lvl_idx)
    w_mat_t = FLUSH_WINDOW_MAT_BY_LEVEL_T[lvl_idx]

    rel_hands = _hands_to_rel_matrix(my_seat, all_4_hands_cw, offsets=(0, 1, 2, 3))
    rel_f = rel_hands.astype(np.float32) * 0.5

    nw = rel_hands.copy()
    nw[:, w_idx] = 0
    rank_cnt = nw[:, :52].reshape(4, 4, 13).sum(axis=1)
    wilds = rel_hands[:, w_idx].astype(np.float32)
    sf_scores = (nw > 0).astype(np.float32) @ w_mat_t

    seat_stats = np.empty((4, PRIVILEGED_PER_SEAT_STATS_DIM), dtype=np.float32)
    seat_stats[:, 0] = (rank_cnt == 4).sum(axis=1).astype(np.float32) / 4.0
    seat_stats[:, 1] = (rank_cnt >= 5).sum(axis=1).astype(np.float32) / 4.0
    seat_stats[:, 2] = ((rel_hands[:, BJ_CARD_IDX] == 2) & (rel_hands[:, RJ_CARD_IDX] == 2)).astype(np.float32)
    seat_stats[:, 3] = (sf_scores + wilds[:, None] >= 5.0).sum(axis=1).astype(np.float32) / 10.0
    seat_stats[:, 4] = (sf_scores >= 5.0).sum(axis=1).astype(np.float32) / 4.0
    seat_stats[:, 5] = wilds * 0.5
    seat_stats[:, 6] = rel_hands[:, BJ_CARD_IDX].astype(np.float32) * 0.5
    seat_stats[:, 7] = rel_hands[:, RJ_CARD_IDX].astype(np.float32) * 0.5
    seat_stats[:, 8] = rel_hands.sum(axis=1).astype(np.float32) / 27.0

    if isinstance(partner_mode, bool):
        raise ValueError(f"invalid partner_mode: {partner_mode!r}")
    if isinstance(partner_mode, (int, np.integer)):
        pm_val = int(partner_mode)
        if pm_val not in (0, 1):
            raise ValueError(f"invalid partner_mode: {partner_mode!r}")
        pm_idx = pm_val
    elif isinstance(partner_mode, str) and partner_mode in ("wild_partner", "self_play"):
        pm_idx = 0 if partner_mode == "wild_partner" else 1
    else:
        raise ValueError(f"invalid partner_mode: {partner_mode!r}")

    full = np.zeros(FULL_STATE_DIM, dtype=np.float32)
    full[FULL_STATE_OFFSET_HANDS_NAT : FULL_STATE_OFFSET_HANDS_NAT + 4 * CARD_DIM] = rel_f.reshape(-1)
    full[FULL_STATE_OFFSET_HANDS_LVL : FULL_STATE_OFFSET_HANDS_LVL + 4 * CARD_DIM] = rel_f[:, perm].reshape(-1)
    full[
        FULL_STATE_OFFSET_SEAT_STATS : FULL_STATE_OFFSET_SEAT_STATS + 4 * PRIVILEGED_PER_SEAT_STATS_DIM
    ] = seat_stats.reshape(-1)
    full[FULL_STATE_OFFSET_PARTNER_MODE + pm_idx] = 1.0
    full[FULL_STATE_OFFSET_PUBLIC_SUMMARY:] = public_state_vec[STATE_PUBLIC_SUMMARY_OFFSET:].astype(
        np.float32, copy=False
    )
    return full


def encode_belief_targets(
    my_seat: int,
    level: str,
    all_4_hands_cw: Sequence[Sequence[str] | np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute conserved ``3 x 16 + 15`` ground-truth belief targets for ``[next_opp, partner, prev_opp]``.

    Prefix invariant: ``belief_bombs[:6]`` is bit-exact with Schema v2
    ``[next/partner/prev has_bomb, next/partner/prev has_sf]``.
    Extensions ``[6:15]``:
      - ``[6:9]``: ``has_big_bomb`` (5+ bomb incl. wild, feasible SF, or FourKings)
      - ``[9:12]``: ``has_high_ctrl`` (BJ >= 1, RJ >= 1, or total level cards incl. wild >= 2)
      - ``[12:15]``: ``has_5card_combo`` (feasible 5-card Straight or TriplePlus with own wilds)
    """
    lvl = normalize_level(level)
    lvl_idx = level_to_idx(lvl)
    w_idx = wild_card_idx(lvl_idx)
    w_mat_t = FLUSH_WINDOW_MAT_BY_LEVEL_T[lvl_idx]

    hidden = _hands_to_rel_matrix(my_seat, all_4_hands_cw, offsets=(1, 2, 3))  # (3, 54) int16
    counts_3x16 = hidden.astype(np.float32) @ BELIEF_CAT_MAT_BY_LEVEL[lvl_idx]  # (3, 16)
    unseen_total = counts_3x16.sum(axis=0)  # (16,)

    belief_mask = (unseen_total > 0.0).astype(np.float32)
    belief_dist = np.zeros((3, 16), dtype=np.float32)
    np.divide(counts_3x16, unseen_total[None, :], out=belief_dist, where=unseen_total[None, :] > 0.0)

    nw = hidden.copy()
    nw[:, w_idx] = 0
    rank_cnt = nw[:, :52].reshape(3, 4, 13).sum(axis=1)  # (3, 13)
    wilds_int = hidden[:, w_idx]  # (3,)
    wilds = wilds_int.astype(np.float32)

    # [0:6] bit-exact with Schema v2
    has_rank_bomb = ((rank_cnt + wilds_int[:, None]) >= 4).any(axis=1)
    has_fk = (hidden[:, BJ_CARD_IDX] == 2) & (hidden[:, RJ_CARD_IDX] == 2)
    sf_scores = (nw > 0).astype(np.float32) @ w_mat_t  # (3, 40)
    has_sf = (sf_scores + wilds[:, None] >= 5.0).any(axis=1)
    has_bomb = has_rank_bomb | has_fk | has_sf

    # [6:9] big bomb (5+ bomb, SF, or FourKings)
    has_rank_5p = ((rank_cnt > 0) & ((rank_cnt + wilds_int[:, None]) >= 5)).any(axis=1)
    has_big_bomb = has_rank_5p | has_sf | has_fk

    # [9:12] high control (any joker or >=2 level cards including red wild)
    total_lvl_cards = rank_cnt[:, lvl_idx] + wilds_int
    has_high_ctrl = (hidden[:, BJ_CARD_IDX] >= 1) | (hidden[:, RJ_CARD_IDX] >= 1) | (total_lvl_cards >= 2)

    # [12:15] feasible 5-card combo (Straight or TriplePlus using own wilds)
    sw_scores = (rank_cnt > 0).astype(np.float32) @ STRAIGHT_WINDOW_RANK_MAT_T  # (3, 10)
    has_straight = (sw_scores + wilds[:, None] >= 5.0).any(axis=1)
    has_triple_plus = np.zeros(3, dtype=np.bool_)
    for s in range(3):
        w_s = int(wilds_int[s])
        rc_s = rank_cnt[s]
        tot_s = int(hidden[s].sum())
        if tot_s < 5:
            continue
        # Check if any rank can form a triple (with up to w_s wilds) and another rank/joker pair exists.
        bj_s = int(hidden[s, BJ_CARD_IDX])
        rj_s = int(hidden[s, RJ_CARD_IDX])
        ok = False
        for r_t in range(13):
            c_t = int(rc_s[r_t])
            if c_t == 0 and w_s < 3:
                continue
            need_t = max(0, 3 - c_t)
            if need_t > w_s:
                continue
            rem_w = w_s - need_t
            # Pair from another ordinary rank or jokers (jokers cannot use wilds to pair)
            if bj_s == 2 or rj_s == 2:
                ok = True
                break
            for r_p in range(13):
                if r_p == r_t:
                    continue
                c_p = int(rc_s[r_p])
                if c_p >= 2 or (c_p >= 1 and rem_w >= 1) or (rem_w >= 2):
                    ok = True
                    break
            if ok:
                break
        has_triple_plus[s] = ok
    has_5card_combo = has_straight | has_triple_plus

    belief_bombs = np.concatenate(
        [has_bomb, has_sf, has_big_bomb, has_high_ctrl, has_5card_combo]
    ).astype(np.float32)
    return belief_dist, belief_mask, belief_bombs


# ---------------------------------------------------------------------------
# Dual Shared-Hand (`danks_v5_dual_shared_v1`) Pure-Python/NumPy Inference
# Encoder & Asynchronous RTT Fail-Safe Validator (Zero C++ / Engine Deps)
# ---------------------------------------------------------------------------

_FLUSH_WINDOW_BITMASKS: tuple[int, ...] = tuple(
    sum(1 << r for r in win) for win in STRAIGHT_WINDOWS_IDX
)
_SP_WINDOWS_LOCAL: tuple[tuple[int, int, int], ...] = (
    (12, 0, 1),
    (0, 1, 2),
    (1, 2, 3),
    (2, 3, 4),
    (3, 4, 5),
    (4, 5, 6),
    (5, 6, 7),
    (6, 7, 8),
    (7, 8, 9),
    (8, 9, 10),
    (9, 10, 11),
    (10, 11, 12),
)
_ST_WINDOWS_LOCAL: tuple[tuple[int, int], ...] = (
    (12, 0),
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (10, 11),
    (11, 12),
)
_SP_WINDOW_BITMASKS: tuple[int, ...] = tuple(
    (1 << a) | (1 << b) | (1 << c) for a, b, c in _SP_WINDOWS_LOCAL
)
_ST_WINDOW_BITMASKS: tuple[int, ...] = tuple(
    (1 << a) | (1 << b) for a, b in _ST_WINDOWS_LOCAL
)


def danks_seat_from_wire(wire_seat: int) -> int:
    """Mirror-reflect a counter-clockwise Guance wire seat into DanKS clockwise seat ``0..3``.

    Returns ``-1`` when ``wire_seat`` is not in ``0..3`` (e.g. unconfirmed ``-1``).
    """
    if isinstance(wire_seat, bool) or not isinstance(wire_seat, (int, np.integer)):
        return -1
    ws = int(wire_seat)
    if not (0 <= ws <= 3):
        return -1
    return (-ws) % 4


@dataclass(frozen=True)
class PartnerHandObservation:
    """Isolated optional teammate hand snapshot in DanKS clockwise coordinates.

    Never merge this into ``my_hand`` or single-view ``encode_public_state``.
    Use :func:`validate_partner_hand_snapshot` (or :func:`encode_dual_shared_v1_step`)
    to perform fail-safe RTT / double-deck validation before calling the shared model.
    """

    cards: Sequence[str] | np.ndarray
    partner_seat: int = -1
    phase: str = "playing"
    match_id: str | None = None
    level: str | None = None
    rev: int | None = None
    state_version: int | None = None
    first_seat: int | None = None
    deal_ts: float | None = None
    remaining_danks: tuple[int, int, int, int] | None = None

    @classmethod
    def from_wire_eval_obs(
        cls,
        *,
        cards_labels: Sequence[str],
        wire_seat: int,
        phase: str = "playing",
        match_id: str | None = None,
        level: str | None = None,
        rev: int | None = None,
        state_version: int | None = None,
        wire_first_seat: int | None = None,
        deal_ts: float | None = None,
        wire_remaining: Sequence[int] | None = None,
    ) -> PartnerHandObservation:
        """Construct from Guance E2EE ``eval_obs`` metadata + converted DanKS 54-card labels."""
        partner_seat = danks_seat_from_wire(wire_seat)
        first_seat = (
            danks_seat_from_wire(wire_first_seat)
            if wire_first_seat is not None
            else None
        )
        rem_danks: tuple[int, int, int, int] | None = None
        if wire_remaining is not None and len(wire_remaining) == 4:
            mapped = [0, 0, 0, 0]
            for ws in range(4):
                mapped[(-ws) % 4] = int(wire_remaining[ws])
            rem_danks = (mapped[0], mapped[1], mapped[2], mapped[3])
        return cls(
            cards=tuple(cards_labels),
            partner_seat=partner_seat,
            phase=str(phase),
            match_id=match_id,
            level=level,
            rev=int(rev) if rev is not None else None,
            state_version=int(state_version) if state_version is not None else None,
            first_seat=first_seat,
            deal_ts=float(deal_ts) if deal_ts is not None else None,
            remaining_danks=rem_danks,
        )


@dataclass(frozen=True)
class PartnerSnapshotValidation:
    """Result of fail-safe teammate hand validation (never raises on partner errors)."""

    known: bool
    reason: str
    partner_hand_54: np.ndarray | None
    partner_active: bool
    reconciled: bool = False


@dataclass(frozen=True)
class DualSharedStepInputs:
    """Per-turn tensors for Guance dual-session ONNX routing (`v1` shared + `u0080` fallback).

    ``state_vec``, ``history_seq``, and ``flat_actions`` are always strictly single-view
    Schema v3 tensors (identical whether ``use_shared_model`` is True or False).
    When ``use_shared_model`` is False, callers must route the step to the single-view
    fallback ONNX session (e.g. ``v51_dual_u0080_deploy.onnx``).
    """

    use_shared_model: bool
    partner_reason: str
    partner_reconciled: bool
    state_vec: np.ndarray
    history_seq: np.ndarray
    flat_actions: np.ndarray
    partner_state: np.ndarray | None
    partner_belief_gt: np.ndarray | None
    action_synergy: np.ndarray | None


def _safe_cards_to_int16_vec(
    cards: Any,
) -> tuple[np.ndarray | None, str | None]:
    """Safely parse a card label sequence or 54-dim count array without raising."""
    if cards is None or isinstance(cards, (str, bytes)):
        return None, "invalid_card_sequence"
    if isinstance(cards, np.ndarray):
        if cards.shape != (CARD_DIM,):
            return None, "invalid_card_vector_shape"
        if not bool(np.isfinite(cards).all()):
            return None, "nonfinite_card_vector"
        rounded = np.rint(cards)
        if float(np.max(np.abs(cards - rounded))) > 1e-4:
            return None, "noninteger_card_vector"
        vec = rounded.astype(np.int16)
    else:
        vec = np.zeros(CARD_DIM, dtype=np.int16)
        c2i = CARD_TO_IDX
        try:
            for raw_c in cards:
                if not isinstance(raw_c, str):
                    return None, "invalid_card_label"
                idx = c2i.get(raw_c)
                if idx is None:
                    idx = c2i[normalize_card(raw_c)]
                vec[idx] += 1
        except (TypeError, ValueError, KeyError):
            return None, "invalid_card_label"

    if int(vec.min()) < 0:
        return None, "negative_partner_card_count"
    if int(vec.max()) > 2:
        return None, "partner_card_exceeds_two"
    if int(vec.sum()) > 27:
        return None, "partner_hand_exceeds_27"
    return vec, None


def _try_reconcile_partner_rtt_lag(
    partner_54: np.ndarray,
    *,
    expected_partner_cnt: int,
    my_seat: int,
    history_events: Sequence[dict[str, Any]],
    max_partner_plays_lag: int = 2,
) -> np.ndarray | None:
    """Opt-in bounded suffix subtraction when ``partner_obs`` lags 1..2 partner plays behind public history."""
    delta = int(partner_54.sum()) - int(expected_partner_cnt)
    if delta <= 0:
        return None
    suffix_54 = np.zeros(CARD_DIM, dtype=np.int16)
    collected = 0
    partner_plays = 0
    for ev in reversed(history_events):
        try:
            rel_s = _extract_event_rel_seat(ev, my_seat)
            raw_k = ev["combo_name"] if "combo_name" in ev else ev["kind"]
            k = normalize_kind(raw_k)
        except (KeyError, TypeError, ValueError):
            return None
        if rel_s != 2 or k == "PASS":
            continue
        cards = ev.get("cards")
        if not cards:
            return None
        ev_vec, err = _safe_cards_to_int16_vec(cards)
        if err is not None or ev_vec is None:
            return None
        ev_cnt = int(ev_vec.sum())
        if ev_cnt <= 0:
            return None
        partner_plays += 1
        if partner_plays > max_partner_plays_lag:
            return None
        suffix_54 += ev_vec
        collected += ev_cnt
        if collected == delta:
            reconciled = partner_54 - suffix_54
            if int(reconciled.min()) < 0 or int(reconciled.sum()) != expected_partner_cnt:
                return None
            return reconciled
        if collected > delta:
            return None
    return None


def validate_partner_hand_snapshot(
    *,
    my_seat: int,
    level: str,
    my_hand: Sequence[str] | np.ndarray,
    public_counts_rel: Sequence[int],
    played_by_rel_seat: np.ndarray | Sequence[Any],
    partner_obs: PartnerHandObservation | Sequence[str] | np.ndarray | None = None,
    played_by_self: Sequence[str] | np.ndarray | None = None,
    local_match_id: str | None = None,
    local_first_seat: int | None = None,
    local_deal_ts: float | None = None,
    deal_ts_tolerance_sec: float = 5.0,
    history_events: Sequence[dict[str, Any]] | None = None,
    local_state_version: int | None = None,
    allow_suffix_reconcile: bool = False,
    infer_empty_when_partner_finished: bool = True,
) -> PartnerSnapshotValidation:
    """Fail-safe validator for optional/asynchronous Guance teammate hand snapshots.

    Guarantees:
      - Never raises on missing, stale, out-of-phase, cross-round, or double-deck-conflicting
        partner snapshots; returns ``PartnerSnapshotValidation(known=False, reason=...)`` instead.
      - Never mutates or contaminates single-view public state.
      - Verifies exact double-deck conservation (``my_hand + partner_hand + total_played <= 2``)
        and opponent total remaining card count equality before marking ``known=True``.
    """
    try:
        seat = int(my_seat)
        if isinstance(my_seat, bool) or not (0 <= seat <= 3):
            return PartnerSnapshotValidation(False, "invalid_my_seat", None, False)
        if len(public_counts_rel) != 4:
            return PartnerSnapshotValidation(False, "invalid_public_counts", None, False)
        local_lvl = normalize_level(level)
        my_cnt = int(public_counts_rel[0])
        next_cnt = int(public_counts_rel[1])
        partner_cnt = int(public_counts_rel[2])
        prev_cnt = int(public_counts_rel[3])
        if min(my_cnt, next_cnt, partner_cnt, prev_cnt) < 0 or max(my_cnt, next_cnt, partner_cnt, prev_cnt) > 27:
            return PartnerSnapshotValidation(False, "invalid_public_counts", None, False)
        my_hand_f = cards_to_count_vec(my_hand, dtype=np.float32)
        _played_4, total_played_f = _parse_played_by_rel_seat(
            played_by_rel_seat,
            played_by_self=played_by_self,
        )
    except (TypeError, ValueError, KeyError):
        return PartnerSnapshotValidation(False, "local_state_invalid", None, False)

    my_hand_54 = np.rint(my_hand_f).astype(np.int16)
    total_played_54 = np.rint(total_played_f).astype(np.int16)
    if (
        int(my_hand_54.min()) < 0
        or int(total_played_54.min()) < 0
        or int((my_hand_54 + total_played_54).max()) > 2
    ):
        return PartnerSnapshotValidation(False, "local_double_deck_invalid", None, False)
    if int(my_hand_54.sum()) != my_cnt:
        return PartnerSnapshotValidation(False, "local_hand_count_mismatch", None, False)

    opp_cnt_sum = next_cnt + prev_cnt

    # Partner already finished (0 cards left): publicly known empty hand regardless of E2EE lag.
    if partner_cnt == 0 and infer_empty_when_partner_finished:
        rem_sum = 108 - int((my_hand_54 + total_played_54).sum())
        if rem_sum != opp_cnt_sum:
            return PartnerSnapshotValidation(False, "opp_count_mismatch", None, False)
        return PartnerSnapshotValidation(
            known=True,
            reason="partner_finished",
            partner_hand_54=np.zeros(CARD_DIM, dtype=np.int16),
            partner_active=False,
        )

    if partner_obs is None:
        return PartnerSnapshotValidation(False, "missing", None, False)

    obs_state_version: int | None = None
    obs_remaining_danks: tuple[int, int, int, int] | None = None
    expected_partner_seat = (seat + 2) % 4

    if isinstance(partner_obs, PartnerHandObservation):
        if str(partner_obs.phase).strip().lower() != "playing":
            return PartnerSnapshotValidation(False, "phase_inactive", None, False)
        if isinstance(partner_obs.partner_seat, bool) or not isinstance(
            partner_obs.partner_seat, (int, np.integer)
        ):
            return PartnerSnapshotValidation(False, "seat_unconfirmed", None, False)
        obs_seat = int(partner_obs.partner_seat)
        if not (0 <= obs_seat <= 3):
            return PartnerSnapshotValidation(False, "seat_unconfirmed", None, False)
        if obs_seat != expected_partner_seat:
            return PartnerSnapshotValidation(False, "seat_mismatch", None, False)
        if (
            local_match_id is not None
            and partner_obs.match_id is not None
            and str(partner_obs.match_id) != str(local_match_id)
        ):
            return PartnerSnapshotValidation(False, "match_id_mismatch", None, False)
        if partner_obs.level is not None:
            try:
                obs_lvl = normalize_level(str(partner_obs.level))
            except ValueError:
                return PartnerSnapshotValidation(False, "level_invalid", None, False)
            if obs_lvl != local_lvl:
                return PartnerSnapshotValidation(False, "level_mismatch", None, False)
        if (
            local_first_seat is not None
            and partner_obs.first_seat is not None
            and int(partner_obs.first_seat) != int(local_first_seat)
        ):
            return PartnerSnapshotValidation(False, "first_seat_mismatch", None, False)
        if local_deal_ts is not None and partner_obs.deal_ts is not None:
            dts = float(partner_obs.deal_ts)
            lts = float(local_deal_ts)
            if (not math.isfinite(dts)) or (not math.isfinite(lts)):
                return PartnerSnapshotValidation(False, "deal_ts_invalid", None, False)
            if abs(dts - lts) > float(deal_ts_tolerance_sec):
                return PartnerSnapshotValidation(False, "deal_ts_mismatch", None, False)
        obs_state_version = partner_obs.state_version
        obs_remaining_danks = partner_obs.remaining_danks
        raw_cards: Any = partner_obs.cards
    else:
        raw_cards = partner_obs

    partner_54, parse_err = _safe_cards_to_int16_vec(raw_cards)
    if parse_err is not None or partner_54 is None:
        return PartnerSnapshotValidation(False, parse_err or "invalid_card_label", None, False)

    partner_tot = int(partner_54.sum())
    if obs_remaining_danks is not None:
        if len(obs_remaining_danks) != 4 or int(obs_remaining_danks[expected_partner_seat]) != partner_tot:
            return PartnerSnapshotValidation(False, "snapshot_self_inconsistent", None, False)

    reconciled = False
    if partner_tot != partner_cnt:
        if (
            (not allow_suffix_reconcile)
            or partner_tot < partner_cnt
            or history_events is None
        ):
            return PartnerSnapshotValidation(False, "rtt_count_mismatch", None, False)
        if (
            obs_state_version is not None
            and local_state_version is not None
            and int(obs_state_version) >= int(local_state_version)
        ):
            return PartnerSnapshotValidation(False, "rtt_version_not_older", None, False)
        reconciled_54 = _try_reconcile_partner_rtt_lag(
            partner_54,
            expected_partner_cnt=partner_cnt,
            my_seat=seat,
            history_events=history_events,
        )
        if reconciled_54 is None:
            return PartnerSnapshotValidation(False, "rtt_reconcile_failed", None, False)
        partner_54 = reconciled_54
        reconciled = True

    used_3 = my_hand_54 + partner_54 + total_played_54
    if int(used_3.min()) < 0 or int(used_3.max()) > 2:
        return PartnerSnapshotValidation(False, "double_deck_conflict", None, False)

    opp_rem_sum = 108 - int(used_3.sum())
    if opp_rem_sum != opp_cnt_sum:
        return PartnerSnapshotValidation(False, "opp_count_mismatch", None, False)

    return PartnerSnapshotValidation(
        known=True,
        reason="reconciled_ok" if reconciled else "ok",
        partner_hand_54=partner_54,
        partner_active=(partner_cnt > 0),
        reconciled=reconciled,
    )


def _decompose_hand_54(
    hand_54: np.ndarray,
    lvl_idx: int,
    w_idx: int,
) -> tuple[np.ndarray, list[int], int, int, int, int]:
    """Decompose ``(54,)`` integer card counts into ``(nat_rank_cnt[13], suit_mask[4], wilds, bj, rj, total)``."""
    nat_rank_cnt = np.zeros(NUM_LEVELS, dtype=np.int64)
    suit_mask = [0, 0, 0, 0]
    for s in range(4):
        sm = 0
        base = s * NUM_LEVELS
        for r in range(NUM_LEVELS):
            cid = base + r
            n = int(hand_54[cid])
            if n > 0 and cid != w_idx:
                nat_rank_cnt[r] += n
                sm |= 1 << r
        suit_mask[s] = sm
    wilds = int(hand_54[w_idx])
    bj = int(hand_54[BJ_CARD_IDX])
    rj = int(hand_54[RJ_CARD_IDX])
    total = int(hand_54.sum())
    return nat_rank_cnt, suit_mask, wilds, bj, rj, total


def _compute_hand_struct_metrics_py(
    nat_rank_cnt: np.ndarray,
    suit_mask: Sequence[int],
    wilds: int,
    bj: int,
    rj: int,
    total: int,
    lvl_idx: int,
) -> tuple[float, int, int, int, int, int, float]:
    """Exact Python replica of C++ ``compute_hand_struct_metrics``.

    Returns ``(est_turns, stranded_low_singles, nat_straights, tp_feas, total_bombs_sf, max_bomb_tier, open_strength)``.
    """
    if total <= 0:
        return 0.0, 0, 0, 0, 0, 0, 0.0

    est_t, strand_low, nat_str = estimate_hand_turns_batch(
        nat_rank_cnt[None, :],
        np.array([bj], dtype=np.int64),
        np.array([rj], dtype=np.int64),
        np.array([wilds], dtype=np.int64),
        np.array([total], dtype=np.int64),
        lvl_idx,
    )
    est_turns = float(est_t[0])
    stranded_low_singles = int(strand_low[0])
    nat_straights = int(nat_str[0])

    nat4 = 0
    nat5 = 0
    nat6p = 0
    triples_cnt = 0
    pairs_cnt = 0
    has_wild_5p = False
    has_wild_4p = False
    for r in range(NUM_LEVELS):
        rc = int(nat_rank_cnt[r])
        if rc == 2:
            pairs_cnt += 1
        elif rc == 3:
            triples_cnt += 1
        elif rc == 4:
            nat4 += 1
        elif rc == 5:
            nat5 += 1
        elif rc >= 6:
            nat6p += 1
        if rc > 0:
            if rc + wilds >= 5:
                has_wild_5p = True
            if rc + wilds >= 4:
                has_wild_4p = True

    has_fk = 1 if (bj == 2 and rj == 2) else 0
    nat_sf = 0
    feas_sf = 0
    for s in range(4):
        sm = int(suit_mask[s])
        for wm in _FLUSH_WINDOW_BITMASKS:
            pc = (sm & wm).bit_count()
            if pc >= 5:
                nat_sf += 1
            if pc + wilds >= 5:
                feas_sf += 1

    tp_feas = min(triples_cnt + wilds, pairs_cnt + triples_cnt)
    if has_fk:
        max_bomb_tier = 5
    elif nat6p > 0:
        max_bomb_tier = 4
    elif feas_sf > 0:
        max_bomb_tier = 3
    elif nat5 > 0 or has_wild_5p:
        max_bomb_tier = 2
    elif nat4 > 0 or has_wild_4p:
        max_bomb_tier = 1
    else:
        max_bomb_tier = 0

    eff_rj = 0 if has_fk else rj
    eff_bj = 0 if has_fk else bj
    no_top_ctrl = (rj + bj + wilds) == 0
    plain_lvl = int(nat_rank_cnt[lvl_idx]) if int(nat_rank_cnt[lvl_idx]) < 4 else 0
    loose_low = max(0.0, float(stranded_low_singles) - float(wilds))
    excess_singles = max(0.0, loose_low - 4.0)
    open_strength = (
        3.8 * float(has_fk)
        + 1.6 * float(wilds)
        + 0.9 * float(eff_rj)
        + 0.45 * float(eff_bj)
        + (2.5 if nat_sf > 0 else 0.0)
        + 1.7 * float(nat4)
        + 2.8 * float(nat5)
        + 3.8 * float(nat6p)
        + 0.45 * float(plain_lvl)
        - 0.35 * excess_singles
        - (0.50 if no_top_ctrl else 0.0)
    )
    total_bombs_sf = nat4 + nat5 + nat6p + has_fk + (1 if feas_sf > 0 else 0)
    return (
        est_turns,
        stranded_low_singles,
        nat_straights,
        tp_feas,
        total_bombs_sf,
        max_bomb_tier,
        open_strength,
    )


def _compute_seat_threats_5_py(
    nat_rank_cnt: np.ndarray,
    suit_mask: Sequence[int],
    wilds: int,
    bj: int,
    rj: int,
    total_cards: int,
    lvl_idx: int,
) -> tuple[float, float, float, float, float]:
    """Exact Python replica of C++ ``write_belief_seat_threats`` for one seat."""
    has_rank_bomb = False
    has_rank_5p = False
    rank_mask = 0
    for r in range(NUM_LEVELS):
        rc = int(nat_rank_cnt[r])
        if rc + wilds >= 4:
            has_rank_bomb = True
        if rc > 0:
            rank_mask |= 1 << r
            if rc + wilds >= 5:
                has_rank_5p = True

    has_fk = bj == 2 and rj == 2
    has_sf = False
    for s in range(4):
        if has_sf:
            break
        sm = int(suit_mask[s])
        for wm in _FLUSH_WINDOW_BITMASKS:
            if (sm & wm).bit_count() + wilds >= 5:
                has_sf = True
                break

    has_bomb = has_rank_bomb or has_fk or has_sf
    has_big_bomb = has_rank_5p or has_sf or has_fk
    has_high_ctrl = (bj >= 1) or (rj >= 1) or ((int(nat_rank_cnt[lvl_idx]) + wilds) >= 2)

    has_straight = any((rank_mask & wm).bit_count() + wilds >= 5 for wm in _FLUSH_WINDOW_BITMASKS)
    has_triple_plus = False
    if (not has_straight) and total_cards >= 5:
        for r_t in range(NUM_LEVELS):
            if has_triple_plus:
                break
            c_t = int(nat_rank_cnt[r_t])
            if c_t == 0 and wilds < 3:
                continue
            need_t = max(0, 3 - c_t)
            if need_t > wilds:
                continue
            rem_w = wilds - need_t
            if bj == 2 or rj == 2:
                has_triple_plus = True
                break
            for r_p in range(NUM_LEVELS):
                if r_p == r_t:
                    continue
                c_p = int(nat_rank_cnt[r_p])
                if c_p >= 2 or (c_p >= 1 and rem_w >= 1) or (rem_w >= 2):
                    has_triple_plus = True
                    break

    has_5card_combo = has_straight or has_triple_plus
    return (
        1.0 if has_bomb else 0.0,
        1.0 if has_sf else 0.0,
        1.0 if has_big_bomb else 0.0,
        1.0 if has_high_ctrl else 0.0,
        1.0 if has_5card_combo else 0.0,
    )


def _bomb_beat_key_int(kind_idx: int, size: int, raw_rank_idx: int, lvl_idx: int) -> int:
    """Exact integer bomb total-order key matching C++ ``card_repr.hpp::bomb_beat_key``."""
    if kind_idx == KIND_FOUR_KINGS_IDX:
        return 100 << 16
    if kind_idx == KIND_STRAIGHT_FLUSH_IDX:
        return (70 << 16) | int(raw_rank_idx)
    lvl_str = int(LEVEL_RANK_STRENGTH[lvl_idx, raw_rank_idx])
    if size >= 6:
        tier = 80 + (size if size < 10 else 10)
        return (tier << 16) | (size << 8) | lvl_str
    if size == 5:
        return (60 << 16) | (5 << 8) | lvl_str
    return (50 << 16) | (size << 8) | lvl_str


def _can_beat_idx(
    a_kind: int,
    a_rank: int,
    a_size: int,
    g_kind: int,
    g_rank: int,
    g_size: int,
    lvl_idx: int,
) -> bool:
    """Exact replica of C++ ``card_repr.hpp::can_beat``."""
    if g_kind == KIND_PASS_IDX:
        return a_kind != KIND_PASS_IDX
    if a_kind == KIND_PASS_IDX:
        return False
    a_bomb = bool(IS_BOMB_KIND_LUT[a_kind])
    g_bomb = bool(IS_BOMB_KIND_LUT[g_kind])
    if a_bomb:
        if not g_bomb:
            return True
        return _bomb_beat_key_int(a_kind, a_size, a_rank, lvl_idx) > _bomb_beat_key_int(
            g_kind, g_size, g_rank, lvl_idx
        )
    if g_bomb:
        return False
    if a_kind != g_kind or a_size != g_size:
        return False
    if a_kind in SEQUENCE_KIND_INDICES:
        return a_rank > g_rank
    return int(LEVEL_RANK_STRENGTH[lvl_idx, a_rank]) > int(LEVEL_RANK_STRENGTH[lvl_idx, g_rank])


def _action_bomb_tier_from_meta(kind_idx: int, size: int) -> int:
    if kind_idx == KIND_FOUR_KINGS_IDX:
        return 5
    if kind_idx == KIND_STRAIGHT_FLUSH_IDX:
        return 3
    if kind_idx == KIND_BOMB_IDX:
        if size >= 6:
            return 4
        if size == 5:
            return 2
        return 1
    return 0


def _infer_sequence_high_rank_py(
    counts_nat: Sequence[int] | np.ndarray,
    wild_cnt: int,
    group_size: int,
) -> int:
    """Exact replica of C++ ``move_gen.cpp::infer_sequence_high_rank`` (returns 255 if invalid)."""
    if group_size <= 0:
        return 255
    min_idx = 0
    while min_idx <= 11 and int(counts_nat[min_idx]) == 0:
        min_idx += 1
    if min_idx > 11:
        return 255
    max_idx = 11
    while max_idx > min_idx and int(counts_nat[max_idx]) == 0:
        max_idx -= 1

    wild_left = int(wild_cnt)
    g = int(group_size)
    for idx in range(min_idx, max_idx + 1):
        c = int(counts_nat[idx])
        if c > g:
            return 255
        need = g - c
        if wild_left < need:
            return 255
        wild_left -= need

    c_a = int(counts_nat[12])
    if c_a > 0:
        if c_a > g:
            return 255
        need_a = g - c_a
        if wild_left < need_a:
            return 255
        wild_left -= need_a
        if (11 - max_idx) * g <= wild_left:
            return 12
        short_low = min_idx * g
        if short_low > wild_left:
            return 255
        wild_left -= short_low
        if wild_left > 0:
            max_idx += wild_left // g
    elif wild_left > 0:
        short_to_a = (12 - max_idx) * g
        if short_to_a <= wild_left:
            return 12
        max_idx += wild_left // g

    if max_idx < 0 or max_idx > 11:
        return 255
    return max_idx


def _partner_one_turn_finish_moves(
    nat_rank_cnt: np.ndarray,
    suit_mask: Sequence[int],
    wilds: int,
    bj: int,
    rj: int,
    total: int,
    lvl_idx: int,
) -> list[tuple[int, int, int]]:
    """Return all exact full-hand 1-turn finishing ``(kind_idx, raw_rank_idx, size)`` plays when ``1 <= total <= 10``."""
    if total <= 0 or total > 10:
        return []

    nz_ranks = [r for r in range(NUM_LEVELS) if int(nat_rank_cnt[r]) > 0]
    moves: list[tuple[int, int, int]] = []

    if total == 1:
        if wilds == 1:
            moves.append((KIND_SINGLE_IDX, lvl_idx, 1))
        elif bj == 1:
            moves.append((KIND_SINGLE_IDX, BJ_RANK_IDX, 1))
        elif rj == 1:
            moves.append((KIND_SINGLE_IDX, RJ_RANK_IDX, 1))
        elif len(nz_ranks) == 1:
            moves.append((KIND_SINGLE_IDX, nz_ranks[0], 1))
        return moves

    if total == 2:
        if bj == 2:
            moves.append((KIND_PAIR_IDX, BJ_RANK_IDX, 2))
        elif rj == 2:
            moves.append((KIND_PAIR_IDX, RJ_RANK_IDX, 2))
        elif wilds == 2:
            moves.append((KIND_PAIR_IDX, lvl_idx, 2))
        elif bj == 0 and rj == 0 and len(nz_ranks) == 1:
            r = nz_ranks[0]
            if int(nat_rank_cnt[r]) + wilds == 2:
                moves.append((KIND_PAIR_IDX, r, 2))
        return moves

    if total == 3:
        if bj == 0 and rj == 0:
            if wilds == 3:
                moves.append((KIND_TRIPLE_IDX, lvl_idx, 3))
            elif len(nz_ranks) == 1:
                r = nz_ranks[0]
                if int(nat_rank_cnt[r]) + wilds == 3:
                    moves.append((KIND_TRIPLE_IDX, r, 3))
        return moves

    if total == 4:
        if bj == 2 and rj == 2:
            moves.append((KIND_FOUR_KINGS_IDX, RJ_RANK_IDX, 4))
        elif bj == 0 and rj == 0:
            if wilds == 4:
                moves.append((KIND_BOMB_IDX, lvl_idx, 4))
            elif len(nz_ranks) == 1:
                r = nz_ranks[0]
                if int(nat_rank_cnt[r]) + wilds == 4:
                    moves.append((KIND_BOMB_IDX, r, 4))
        return moves

    if total == 5:
        if bj == 0 and rj == 0:
            if len(nz_ranks) == 1 and int(nat_rank_cnt[nz_ranks[0]]) + wilds == 5:
                moves.append((KIND_BOMB_IDX, nz_ranks[0], 5))
            elif len(nz_ranks) == 2:
                r1, r2 = nz_ranks[0], nz_ranks[1]
                c1, c2 = int(nat_rank_cnt[r1]), int(nat_rank_cnt[r2])
                if 1 <= c1 <= 3 and 1 <= c2 <= 3 and (c1 + c2 + wilds == 5):
                    if c1 == 3:
                        tp_rank = r1
                    elif c2 == 3:
                        tp_rank = r2
                    else:
                        tp_rank = (
                            r2
                            if int(LEVEL_RANK_STRENGTH[lvl_idx, r2]) > int(LEVEL_RANK_STRENGTH[lvl_idx, r1])
                            else r1
                        )
                    moves.append((KIND_TRIPLE_PLUS_IDX, tp_rank, 5))

            if nz_ranks and all(int(nat_rank_cnt[r]) <= 1 for r in nz_ranks):
                canon_r = _infer_sequence_high_rank_py(nat_rank_cnt, wilds, 1)
                if canon_r != 255:
                    n_suits = sum(1 for sm in suit_mask if sm != 0)
                    if n_suits == 1:
                        moves.append((KIND_STRAIGHT_FLUSH_IDX, canon_r, 5))
                    elif n_suits >= 2:
                        moves.append((KIND_STRAIGHT_IDX, canon_r, 5))
        elif (bj == 2 and rj == 0) or (rj == 2 and bj == 0):
            if len(nz_ranks) == 1:
                r = nz_ranks[0]
                if 1 <= int(nat_rank_cnt[r]) <= 3 and int(nat_rank_cnt[r]) + wilds == 3:
                    moves.append((KIND_TRIPLE_PLUS_IDX, r, 5))
        return moves

    if total == 6:
        if bj == 0 and rj == 0:
            if len(nz_ranks) == 1 and int(nat_rank_cnt[nz_ranks[0]]) + wilds == 6:
                moves.append((KIND_BOMB_IDX, nz_ranks[0], 6))
            rank_mask = sum(1 << r for r in nz_ranks)
            max_c = max((int(nat_rank_cnt[r]) for r in nz_ranks), default=0)
            if nz_ranks and max_c <= 2 and any((rank_mask & ~wm) == 0 for wm in _SP_WINDOW_BITMASKS):
                canon_sp = _infer_sequence_high_rank_py(nat_rank_cnt, wilds, 2)
                if canon_sp != 255:
                    moves.append((KIND_STRAIGHT_PAIR_IDX, canon_sp, 6))
            if nz_ranks and max_c <= 3 and any((rank_mask & ~wm) == 0 for wm in _ST_WINDOW_BITMASKS):
                canon_st = _infer_sequence_high_rank_py(nat_rank_cnt, wilds, 3)
                if canon_st != 255:
                    moves.append((KIND_STRAIGHT_TRIPLE_IDX, canon_st, 6))
        return moves

    # 7..10 cards: only rank bomb can clear in 1 turn.
    if bj == 0 and rj == 0 and len(nz_ranks) == 1:
        r = nz_ranks[0]
        if int(nat_rank_cnt[r]) + wilds == total:
            moves.append((KIND_BOMB_IDX, r, total))
    return moves


def encode_shared_partner_features(
    my_hand: Sequence[str] | np.ndarray,
    partner_hand: Sequence[str] | np.ndarray,
    level: str,
    public_counts_rel: Sequence[int],
    played_by_rel_seat: np.ndarray | Sequence[Any],
    current_kind: str | None,
    current_rank: str | None,
    current_size: int,
    last_player_rel: int | str | None,
    canonical_actions: Sequence[CanonicalAction],
    *,
    played_by_self: Sequence[str] | np.ndarray | None = None,
    current_cards: Sequence[str] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-Python/NumPy ``danks_v5_dual_shared_v1`` encoder bit-exact with C++20 ``FastTable``.

    Derives ``opp_unseen = 2 - my_hand - partner_hand - total_played`` purely from public state
    plus teammate hand (zero access to opponent hands or C++ engine).

    Returns:
      - ``partner_state``     : ``(132,)`` float32
      - ``partner_belief_gt`` : ``(21,)``  float32
      - ``action_synergy``    : ``(N, 16)`` float32
    """
    if len(public_counts_rel) != 4:
        raise ValueError(f"public_counts_rel must have length 4, got {len(public_counts_rel)}")

    lvl = normalize_level(level)
    lvl_idx = level_to_idx(lvl)
    perm = LEVEL_PERMS[lvl_idx]
    w_idx = wild_card_idx(lvl_idx)
    lvl_rank_row = LEVEL_RANK_STRENGTH[lvl_idx]

    my_54 = np.rint(cards_to_count_vec(my_hand, dtype=np.float32)).astype(np.int64)
    part_54 = np.rint(cards_to_count_vec(partner_hand, dtype=np.float32)).astype(np.int64)
    _played_4, total_played_f = _parse_played_by_rel_seat(
        played_by_rel_seat,
        played_by_self=played_by_self,
    )
    total_played_54 = np.rint(total_played_f).astype(np.int64)

    unseen_54 = 2 - my_54 - total_played_54
    opp_54 = unseen_54 - part_54
    if int(unseen_54.min()) < 0 or int(opp_54.min()) < 0 or int(part_54.min()) < 0:
        raise ValueError(
            "double-deck conservation violated in encode_shared_partner_features: "
            "my_hand + partner_hand + total_played exceeds 2 copies"
        )

    my_nat_rank, my_suit_mask, my_wild, my_bj, my_rj, my_total = _decompose_hand_54(
        my_54, lvl_idx, w_idx
    )
    part_nat_rank, part_suit_mask, part_wild, part_bj, part_rj, part_total = _decompose_hand_54(
        part_54, lvl_idx, w_idx
    )
    opp_nat_rank, opp_suit_mask, opp_wild, opp_bj, opp_rj, _opp_total = _decompose_hand_54(
        opp_54, lvl_idx, w_idx
    )
    unseen_nat_rank, _u_sm, unseen_wild, unseen_bj, unseen_rj, _u_tot = _decompose_hand_54(
        unseen_54, lvl_idx, w_idx
    )

    # 1. Exact partner belief ground-truth [21]
    partner_belief = np.zeros(PARTNER_BELIEF_GT_DIM, dtype=np.float32)
    for r in range(NUM_LEVELS):
        uc = int(unseen_nat_rank[r])
        if uc > 0:
            partner_belief[PARTNER_BELIEF_OFFSET_CAT_FRAC + r] = np.float32(part_nat_rank[r]) / np.float32(uc)
    if unseen_wild > 0:
        partner_belief[PARTNER_BELIEF_OFFSET_CAT_FRAC + 13] = np.float32(part_wild) / np.float32(unseen_wild)
    if unseen_bj > 0:
        partner_belief[PARTNER_BELIEF_OFFSET_CAT_FRAC + 14] = np.float32(part_bj) / np.float32(unseen_bj)
    if unseen_rj > 0:
        partner_belief[PARTNER_BELIEF_OFFSET_CAT_FRAC + 15] = np.float32(part_rj) / np.float32(unseen_rj)

    threats_5 = _compute_seat_threats_5_py(
        part_nat_rank, part_suit_mask, part_wild, part_bj, part_rj, part_total, lvl_idx
    )
    partner_belief[PARTNER_BELIEF_OFFSET_THREATS : PARTNER_BELIEF_OFFSET_THREATS + 5] = threats_5

    # 2. Structural metrics & opponent unseen pool deterministic bounds
    (
        my_est_turns,
        _my_strand,
        _my_nat_str,
        _my_tp,
        my_total_bombs_sf,
        my_max_bomb_tier,
        _my_open_str,
    ) = _compute_hand_struct_metrics_py(
        my_nat_rank, my_suit_mask, my_wild, my_bj, my_rj, my_total, lvl_idx
    )
    (
        part_est_turns,
        part_strand_low,
        part_nat_str,
        part_tp_feas,
        part_total_bombs_sf,
        part_max_bomb_tier,
        part_open_str,
    ) = _compute_hand_struct_metrics_py(
        part_nat_rank, part_suit_mask, part_wild, part_bj, part_rj, part_total, lvl_idx
    )
    part_active = part_total > 0

    opp_lvl_rank_cnt = [0] * 15
    for r in range(NUM_LEVELS):
        opp_lvl_rank_cnt[int(lvl_rank_row[r])] += int(opp_nat_rank[r])
    opp_lvl_rank_cnt[12] += opp_wild
    opp_lvl_rank_cnt[13] = opp_bj
    opp_lvl_rank_cnt[14] = opp_rj

    opp_higher_by_lvl_rank = [0] * 15
    run_hi = 0
    for s in range(14, -1, -1):
        opp_higher_by_lvl_rank[s] = run_hi
        run_hi += opp_lvl_rank_cnt[s]

    opp_higher_by_nat_rank = [0] * NUM_LEVELS
    run_nat_hi = 0
    for r in range(NUM_LEVELS - 1, -1, -1):
        opp_higher_by_nat_rank[r] = 0 if r == ACE_RANK_IDX else (run_nat_hi + opp_wild)
        run_nat_hi += int(opp_nat_rank[r])

    opp_can_fk = opp_bj == 2 and opp_rj == 2
    opp_alive_sf = 0
    for s in range(4):
        sm = int(opp_suit_mask[s])
        for wm in _FLUSH_WINDOW_BITMASKS:
            if (sm & wm).bit_count() + opp_wild >= 5:
                opp_alive_sf += 1

    opp_max_rank_bomb = 0
    for r in range(NUM_LEVELS):
        rc = int(opp_nat_rank[r])
        if rc > 0:
            tot = rc + opp_wild
            if tot > opp_max_rank_bomb:
                opp_max_rank_bomb = tot

    if opp_can_fk:
        opp_max_bomb_tier = 5
    elif opp_max_rank_bomb >= 6:
        opp_max_bomb_tier = 4
    elif opp_alive_sf > 0:
        opp_max_bomb_tier = 3
    elif opp_max_rank_bomb >= 5:
        opp_max_bomb_tier = 2
    elif opp_max_rank_bomb >= 4:
        opp_max_bomb_tier = 1
    else:
        opp_max_bomb_tier = 0

    # 3. Partner per-kind non-bomb strength bitmasks + bomb key range + 1-turn finish moves
    part_kind_mask = [0] * 8
    part_min_bomb_key = 0xFFFFFFFF
    part_max_bomb_key = 0
    part_has_any_bomb = False

    if part_active:
        pw = part_wild
        part_nat_mask = 0
        for r in range(NUM_LEVELS):
            rc = int(part_nat_rank[r])
            ls = int(lvl_rank_row[r])
            if rc > 0:
                part_nat_mask |= 1 << r
                part_kind_mask[KIND_SINGLE_IDX] |= 1 << ls
            if rc + pw >= 2 and (rc > 0 or r == lvl_idx):
                part_kind_mask[KIND_PAIR_IDX] |= 1 << ls
            if rc + pw >= 3 and (rc > 0 or pw >= 3):
                part_kind_mask[KIND_TRIPLE_IDX] |= 1 << ls
                need_t = max(0, 3 - rc)
                rem_w = pw - need_t
                has_pair_kick = part_bj >= 2 or part_rj >= 2
                if not has_pair_kick:
                    for rp in range(NUM_LEVELS):
                        if rp == r:
                            continue
                        cp = int(part_nat_rank[rp])
                        if cp >= 2 or (cp >= 1 and rem_w >= 1) or (rem_w >= 2):
                            has_pair_kick = True
                            break
                if has_pair_kick:
                    part_kind_mask[KIND_TRIPLE_PLUS_IDX] |= 1 << ls
            if rc > 0 and rc + pw >= 4:
                max_sz = min(10, rc + pw)
                for sz in range(4, max_sz + 1):
                    bk = _bomb_beat_key_int(KIND_BOMB_IDX, sz, r, lvl_idx)
                    part_has_any_bomb = True
                    if bk < part_min_bomb_key:
                        part_min_bomb_key = bk
                    if bk > part_max_bomb_key:
                        part_max_bomb_key = bk

        if pw > 0:
            part_kind_mask[KIND_SINGLE_IDX] |= 1 << 12
        if part_bj >= 1:
            part_kind_mask[KIND_SINGLE_IDX] |= 1 << 13
        if part_rj >= 1:
            part_kind_mask[KIND_SINGLE_IDX] |= 1 << 14
        if part_bj >= 2:
            part_kind_mask[KIND_PAIR_IDX] |= 1 << 13
        if part_rj >= 2:
            part_kind_mask[KIND_PAIR_IDX] |= 1 << 14

        for w_i, wm in enumerate(_FLUSH_WINDOW_BITMASKS):
            if (part_nat_mask & wm).bit_count() + pw >= 5:
                part_kind_mask[KIND_STRAIGHT_IDX] |= 1 << (w_i + 3)

        for w_i, (r0, r1, r2) in enumerate(_SP_WINDOWS_LOCAL):
            need = max(0, 2 - int(part_nat_rank[r0])) + max(0, 2 - int(part_nat_rank[r1])) + max(
                0, 2 - int(part_nat_rank[r2])
            )
            if need <= pw:
                part_kind_mask[KIND_STRAIGHT_PAIR_IDX] |= 1 << (w_i + 1)

        for w_i, (r0, r1) in enumerate(_ST_WINDOWS_LOCAL):
            need = max(0, 3 - int(part_nat_rank[r0])) + max(0, 3 - int(part_nat_rank[r1]))
            if need <= pw:
                part_kind_mask[KIND_STRAIGHT_TRIPLE_IDX] |= 1 << w_i

        for s in range(4):
            sm = int(part_suit_mask[s])
            for w_i, wm in enumerate(_FLUSH_WINDOW_BITMASKS):
                if (sm & wm).bit_count() + pw >= 5:
                    bk = _bomb_beat_key_int(KIND_STRAIGHT_FLUSH_IDX, 5, w_i + 3, lvl_idx)
                    part_has_any_bomb = True
                    if bk < part_min_bomb_key:
                        part_min_bomb_key = bk
                    if bk > part_max_bomb_key:
                        part_max_bomb_key = bk

        if part_bj == 2 and part_rj == 2:
            bk = _bomb_beat_key_int(KIND_FOUR_KINGS_IDX, 4, RJ_RANK_IDX, lvl_idx)
            part_has_any_bomb = True
            if bk < part_min_bomb_key:
                part_min_bomb_key = bk
            if bk > part_max_bomb_key:
                part_max_bomb_key = bk

    part_finish_acts = (
        _partner_one_turn_finish_moves(
            part_nat_rank, part_suit_mask, part_wild, part_bj, part_rj, part_total, lvl_idx
        )
        if (part_active and part_total <= 10)
        else []
    )
    part_can_finish_1t = len(part_finish_acts) > 0
    part_can_finish_2t = part_active and (part_can_finish_1t or part_est_turns <= 2.0)

    def _partner_beats_nonbomb(k: int, r: int, sz: int) -> tuple[bool, float]:
        if (not part_active) or k == KIND_PASS_IDX or bool(IS_BOMB_KIND_LUT[k]):
            return False, 0.0
        if k == KIND_STRAIGHT_IDX and sz != 5:
            return False, 0.0
        if k == KIND_TRIPLE_PLUS_IDX and sz != 5:
            return False, 0.0
        if (k == KIND_STRAIGHT_PAIR_IDX or k == KIND_STRAIGHT_TRIPLE_IDX) and sz != 6:
            return False, 0.0
        str_val = r if (k in SEQUENCE_KIND_INDICES) else int(lvl_rank_row[r])
        if str_val < 0 or str_val >= 15:
            return False, 0.0
        hi_mask = part_kind_mask[k] & (~((1 << (str_val + 1)) - 1) & 0xFFFF)
        if hi_mask == 0:
            return False, 0.0
        min_beat = (hi_mask & -hi_mask).bit_length() - 1
        return True, float(min_beat - str_val) / 14.0

    # Parse current trick state
    norm_ck = normalize_kind(current_kind)
    cur_sz = int(current_size or 0)
    is_free_lead = (norm_ck == "PASS") or (cur_sz <= 0)
    trick_kind = KIND_PASS_IDX
    trick_rank = PASS_RANK_IDX
    if not is_free_lead:
        trick_kind = ACTION_KIND_TO_IDX[norm_ck]
        if is_missing_rank(current_rank):
            if current_cards is None:
                raise ValueError(
                    f"current_rank is missing ({current_rank!r}) on non-free-lead turn "
                    f"(kind={norm_ck!r}) and current_cards is None"
                )
            if isinstance(current_cards, np.ndarray):
                inferred_cards = _count_vec_to_cards(current_cards)
            else:
                inferred_cards = list(current_cards)
            norm_cr = infer_action_rank(norm_ck, inferred_cards, lvl)
        else:
            norm_cr = normalize_rank(current_rank)
        trick_rank = ALL_RANK_TO_IDX[norm_cr]

    part_beats_trick_nb = False
    part_beats_trick_bomb = False
    part_beats_trick_bomb_only = False
    if (not is_free_lead) and trick_kind != KIND_PASS_IDX and part_active:
        part_beats_trick_nb, _ = _partner_beats_nonbomb(trick_kind, trick_rank, cur_sz)
        if part_has_any_bomb:
            if not bool(IS_BOMB_KIND_LUT[trick_kind]):
                part_beats_trick_bomb = True
            else:
                tk = _bomb_beat_key_int(trick_kind, cur_sz, trick_rank, lvl_idx)
                part_beats_trick_bomb = part_max_bomb_key > tk
        part_beats_trick_bomb_only = (not part_beats_trick_nb) and part_beats_trick_bomb

    # 4. Write partner_state [132]
    partner_state = np.zeros(PARTNER_STATE_DIM, dtype=np.float32)
    part_f = part_54.astype(np.float32) * np.float32(0.5)
    partner_state[PARTNER_STATE_OFFSET_HAND_NAT : PARTNER_STATE_OFFSET_HAND_NAT + CARD_DIM] = part_f
    partner_state[PARTNER_STATE_OFFSET_HAND_LVL : PARTNER_STATE_OFFSET_HAND_LVL + CARD_DIM] = part_f[perm]

    part_jokers = part_bj + part_rj
    part_lvl_cards = int(part_nat_rank[lvl_idx]) + part_wild
    my_ctrl = my_bj + my_rj + int(my_nat_rank[lvl_idx]) + my_wild
    part_ctrl = part_jokers + part_lvl_cards
    opp_ctrl = opp_bj + opp_rj + int(opp_nat_rank[lvl_idx]) + opp_wild

    partner_state[PARTNER_STATE_COL_WILD_COUNT] = np.float32(part_wild) * np.float32(0.5)
    partner_state[PARTNER_STATE_COL_EST_TURNS] = np.float32(part_est_turns) / np.float32(15.0)
    partner_state[PARTNER_STATE_COL_STRANDED_LOW_SINGLES] = np.float32(part_strand_low) / np.float32(15.0)
    partner_state[PARTNER_STATE_COL_NAT_STRAIGHTS] = np.float32(min(part_nat_str, 6)) / np.float32(6.0)
    partner_state[PARTNER_STATE_COL_TRIPLE_PLUS_FEAS] = np.float32(min(part_tp_feas, 6)) / np.float32(6.0)
    partner_state[PARTNER_STATE_COL_TOTAL_BOMBS_SF] = np.float32(min(part_total_bombs_sf, 6)) / np.float32(6.0)
    partner_state[PARTNER_STATE_COL_MAX_BOMB_TIER] = np.float32(part_max_bomb_tier) / np.float32(5.0)
    partner_state[PARTNER_STATE_COL_OPEN_STRENGTH] = np.float32(part_open_str) / np.float32(10.0)
    partner_state[PARTNER_STATE_COL_JOKERS] = np.float32(part_jokers) * np.float32(0.25)
    partner_state[PARTNER_STATE_COL_LEVEL_CARDS] = np.float32(part_lvl_cards) * np.float32(0.125)
    partner_state[PARTNER_STATE_COL_CAN_FINISH_1TURN] = 1.0 if part_can_finish_1t else 0.0
    partner_state[PARTNER_STATE_COL_CAN_FINISH_2TURNS] = 1.0 if part_can_finish_2t else 0.0

    turns_diff = (
        max(-1.0, min(1.0, (my_est_turns - part_est_turns) / 10.0))
        if part_active
        else 0.0
    )
    min_team_turns = min(my_est_turns, part_est_turns) if part_active else my_est_turns
    team_max_bomb_tier = max(my_max_bomb_tier, part_max_bomb_tier)
    team_unbeatable_bomb = (
        (team_max_bomb_tier > opp_max_bomb_tier)
        or (my_max_bomb_tier == 5)
        or (part_max_bomb_tier == 5)
    )
    perfect_info_endgame = (int(public_counts_rel[1]) == 0) or (int(public_counts_rel[3]) == 0)

    partner_state[PARTNER_STATE_COL_TURNS_DIFF] = np.float32(turns_diff)
    partner_state[PARTNER_STATE_COL_MIN_TEAM_TURNS] = np.float32(min_team_turns) / np.float32(15.0)
    partner_state[PARTNER_STATE_COL_TEAM_BOMBS_SF] = (
        np.float32(min(my_total_bombs_sf + part_total_bombs_sf, 8)) / np.float32(8.0)
    )
    partner_state[PARTNER_STATE_COL_TEAM_CTRL_ADV] = np.float32(
        max(-1.0, min(1.0, float((my_ctrl + part_ctrl) - opp_ctrl) / 12.0))
    )
    partner_state[PARTNER_STATE_COL_OPP_CAN_FK] = 1.0 if opp_can_fk else 0.0
    partner_state[PARTNER_STATE_COL_OPP_MAX_BOMB_TIER] = np.float32(opp_max_bomb_tier) / np.float32(5.0)
    partner_state[PARTNER_STATE_COL_TEAM_UNBEATABLE_BOMB] = 1.0 if team_unbeatable_bomb else 0.0
    partner_state[PARTNER_STATE_COL_OPP_ALIVE_SF_WIN] = np.float32(min(opp_alive_sf, 10)) / np.float32(10.0)
    partner_state[PARTNER_STATE_COL_PARTNER_BEATS_TRICK_NB] = 1.0 if part_beats_trick_nb else 0.0
    partner_state[PARTNER_STATE_COL_PARTNER_BEATS_TRICK_BOMB] = 1.0 if part_beats_trick_bomb_only else 0.0
    partner_state[PARTNER_STATE_COL_PERFECT_INFO_ENDGAME] = 1.0 if perfect_info_endgame else 0.0
    partner_state[PARTNER_STATE_COL_PARTNER_ACTIVE] = 1.0 if part_active else 0.0

    # 5. Write per-action synergy [N, 16]
    n_act = len(canonical_actions)
    action_synergy = np.zeros((n_act, PARTNER_SYNERGY_DIM), dtype=np.float32)
    if n_act == 0:
        return partner_state, partner_belief, action_synergy

    lp_idx = _parse_last_player_rel(last_player_rel, is_free_lead=is_free_lead)
    trick_by_partner = (not is_free_lead) and (lp_idx == 3)
    part_stuck = part_active and (part_est_turns >= 5.0 or part_strand_low >= 3)

    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX

    kind_idxs = np.empty(n_act, dtype=np.int64)
    rank_idxs = np.empty(n_act, dtype=np.int64)
    sizes = np.empty(n_act, dtype=np.int64)
    flat_indices: list[int] = []
    for i, act in enumerate(canonical_actions):
        kind_idxs[i] = k2i[act.kind]
        rank_idxs[i] = r2i[act.rank]
        sizes[i] = len(act.cards)
        if act.cards:
            base = i * CARD_DIM
            for c in act.cards:
                flat_indices.append(base + c2i[c])

    if flat_indices:
        played_mat = np.bincount(
            np.asarray(flat_indices, dtype=np.int64),
            minlength=n_act * CARD_DIM,
        ).reshape(n_act, CARD_DIM)
    else:
        played_mat = np.zeros((n_act, CARD_DIM), dtype=np.int64)

    after_mat = my_54[None, :] - played_mat
    if int(after_mat.min()) < 0:
        bad_row = int(np.argmax(np.any(after_mat < 0, axis=1)))
        raise ValueError(
            f"canonical action {bad_row} ({canonical_actions[bad_row]}) uses cards not in my_hand"
        )
    after_wilds = after_mat[:, w_idx]
    after_rank_cnt = after_mat[:, :52].reshape(n_act, 4, 13).sum(axis=1)
    if my_wild:
        after_rank_cnt[:, lvl_idx] -= after_wilds
    after_totals = my_total - sizes
    est_after_arr, _, _ = estimate_hand_turns_batch(
        after_rank_cnt,
        after_mat[:, BJ_CARD_IDX],
        after_mat[:, RJ_CARD_IDX],
        after_wilds,
        after_totals,
        lvl_idx,
    )

    def _partner_has_weak_in_kind(k: int) -> bool:
        if (not part_active) or k == KIND_PASS_IDX or bool(IS_BOMB_KIND_LUT[k]):
            return False
        if k in SEQUENCE_KIND_INDICES:
            return part_kind_mask[k] != 0
        return (part_kind_mask[k] & 0x00FF) != 0

    trick_bk = (
        _bomb_beat_key_int(trick_kind, cur_sz, trick_rank, lvl_idx)
        if ((not is_free_lead) and bool(IS_BOMB_KIND_LUT[trick_kind]))
        else 0
    )

    for i in range(n_act):
        k_i = int(kind_idxs[i])
        r_i = int(rank_idxs[i])
        sz_i = int(sizes[i])
        is_pass = k_i == KIND_PASS_IDX
        is_bomb = (not is_pass) and bool(IS_BOMB_KIND_LUT[k_i])
        is_finish = (not is_pass) and (sz_i == my_total)

        if is_pass:
            my_turns_after = my_est_turns
        elif is_finish:
            my_turns_after = 0.0
        else:
            my_turns_after = float(est_after_arr[i])

        row = action_synergy[i]
        if not is_pass:
            if not is_bomb:
                p_beats, beat_gap = _partner_beats_nonbomb(k_i, r_i, sz_i)
                row[SYN_COL_PARTNER_BEATS_NB] = 1.0 if p_beats else 0.0
                row[SYN_COL_PARTNER_BEAT_GAP] = np.float32(beat_gap) if p_beats else 0.0
                if is_free_lead and p_beats and _partner_has_weak_in_kind(k_i):
                    row[SYN_COL_EXACT_FEED_WEAK] = 1.0

                if k_i in SEQUENCE_KIND_INDICES:
                    opp_hi = opp_higher_by_nat_rank[r_i] if r_i < NUM_LEVELS else 0
                else:
                    lvl_r = int(lvl_rank_row[r_i])
                    opp_hi = opp_higher_by_lvl_rank[lvl_r] if (0 <= lvl_r < 15) else 0
                row[SYN_COL_HIGHEST_VS_OPPS_ONLY] = 1.0 if (opp_hi == 0) else 0.0
                row[SYN_COL_OPP_HIGHER_NORM] = np.float32(min(2.0, float(opp_hi) / 16.0))
            else:
                a_tier = _action_bomb_tier_from_meta(k_i, sz_i)
                row[SYN_COL_BOMB_GT_OPP_MAX] = (
                    1.0 if (a_tier > opp_max_bomb_tier or k_i == KIND_FOUR_KINGS_IDX) else 0.0
                )
                if (not is_free_lead) and (not trick_by_partner) and part_active:
                    cheaper_part = part_beats_trick_nb
                    if (not cheaper_part) and part_beats_trick_bomb:
                        my_bk = _bomb_beat_key_int(k_i, sz_i, r_i, lvl_idx)
                        if part_min_bomb_key < my_bk:
                            if (not bool(IS_BOMB_KIND_LUT[trick_kind])) or (part_min_bomb_key > trick_bk):
                                cheaper_part = True
                    row[SYN_COL_BOMB_PARTNER_CHEAPER] = 1.0 if cheaper_part else 0.0

            if part_finish_acts:
                fin_nb = False
                fin_bomb = False
                for fa_k, fa_r, fa_sz in part_finish_acts:
                    if _can_beat_idx(fa_k, fa_r, fa_sz, k_i, r_i, sz_i, lvl_idx):
                        if bool(IS_BOMB_KIND_LUT[fa_k]):
                            fin_bomb = True
                        else:
                            fin_nb = True
                row[SYN_COL_PARTNER_FINISH_1T_NB] = 1.0 if fin_nb else 0.0
                row[SYN_COL_PARTNER_FINISH_1T_BOMB] = 1.0 if fin_bomb else 0.0

            if trick_by_partner and part_active and (my_turns_after + 1.0 < part_est_turns):
                row[SYN_COL_OVERRIDE_PARTNER_FASTER] = 1.0
            if is_finish and part_active and part_can_finish_2t:
                row[SYN_COL_FINISH_JIEFENG_READY] = 1.0
        else:
            if (not trick_by_partner) and (not is_free_lead):
                row[SYN_COL_PASS_PARTNER_BEATS_NB] = 1.0 if part_beats_trick_nb else 0.0
                row[SYN_COL_PASS_PARTNER_NEEDS_BOMB] = 1.0 if part_beats_trick_bomb_only else 0.0
            elif trick_by_partner:
                row[SYN_COL_PASS_PARTNER_CTRL_2T] = 1.0 if part_can_finish_2t else 0.0
                row[SYN_COL_PASS_PARTNER_CTRL_STUCK] = 1.0 if part_stuck else 0.0

        team_min_after = min(my_turns_after, part_est_turns) if part_active else my_turns_after
        row[SYN_COL_TEAM_MIN_TURNS_AFTER] = np.float32(team_min_after) / np.float32(15.0)

    return partner_state, partner_belief, action_synergy


def encode_dual_shared_v1_step(
    *,
    my_seat: int,
    level: str,
    my_hand: Sequence[str] | np.ndarray,
    public_counts_rel: Sequence[int],
    played_by_rel_seat: np.ndarray | Sequence[Any],
    current_kind: str | None,
    current_rank: str | None,
    current_size: int,
    current_cards: Sequence[str] | np.ndarray | None,
    last_player_rel: int | str | None,
    history_events: Sequence[dict[str, Any]],
    canonical_actions: Sequence[CanonicalAction],
    partner_obs: PartnerHandObservation | Sequence[str] | np.ndarray | None = None,
    played_by_self: Sequence[str] | np.ndarray | None = None,
    first_finisher_rel: int | None = None,
    local_match_id: str | None = None,
    local_first_seat: int | None = None,
    local_deal_ts: float | None = None,
    deal_ts_tolerance_sec: float = 5.0,
    local_state_version: int | None = None,
    allow_suffix_reconcile: bool = False,
    infer_empty_when_partner_finished: bool = True,
) -> DualSharedStepInputs:
    """Single-call Guance inference helper for dual-session ``v1`` shared + ``u0080`` fallback routing."""
    state_vec, history_seq = encode_public_state(
        my_seat=my_seat,
        level=level,
        my_hand=my_hand,
        public_counts_rel=public_counts_rel,
        played_by_rel_seat=played_by_rel_seat,
        current_kind=current_kind,
        current_rank=current_rank,
        current_size=current_size,
        current_cards=current_cards,
        last_player_rel=last_player_rel,
        history_events=history_events,
        played_by_self=played_by_self,
        first_finisher_rel=first_finisher_rel,
    )
    flat_actions = encode_actions_vectorized(
        my_hand,
        level,
        canonical_actions,
        public_counts_rel,
        current_kind,
        last_player_rel=last_player_rel,
    )
    val = validate_partner_hand_snapshot(
        my_seat=my_seat,
        level=level,
        my_hand=my_hand,
        public_counts_rel=public_counts_rel,
        played_by_rel_seat=played_by_rel_seat,
        partner_obs=partner_obs,
        played_by_self=played_by_self,
        local_match_id=local_match_id,
        local_first_seat=local_first_seat,
        local_deal_ts=local_deal_ts,
        deal_ts_tolerance_sec=deal_ts_tolerance_sec,
        history_events=history_events,
        local_state_version=local_state_version,
        allow_suffix_reconcile=allow_suffix_reconcile,
        infer_empty_when_partner_finished=infer_empty_when_partner_finished,
    )
    if not val.known or val.partner_hand_54 is None:
        return DualSharedStepInputs(
            use_shared_model=False,
            partner_reason=val.reason,
            partner_reconciled=False,
            state_vec=state_vec,
            history_seq=history_seq,
            flat_actions=flat_actions,
            partner_state=None,
            partner_belief_gt=None,
            action_synergy=None,
        )

    partner_state, partner_belief_gt, action_synergy = encode_shared_partner_features(
        my_hand=my_hand,
        partner_hand=val.partner_hand_54,
        level=level,
        public_counts_rel=public_counts_rel,
        played_by_rel_seat=played_by_rel_seat,
        current_kind=current_kind,
        current_rank=current_rank,
        current_size=current_size,
        last_player_rel=last_player_rel,
        canonical_actions=canonical_actions,
        played_by_self=played_by_self,
        current_cards=current_cards,
    )
    return DualSharedStepInputs(
        use_shared_model=True,
        partner_reason=val.reason,
        partner_reconciled=val.reconciled,
        state_vec=state_vec,
        history_seq=history_seq,
        flat_actions=flat_actions,
        partner_state=partner_state,
        partner_belief_gt=partner_belief_gt,
        action_synergy=action_synergy,
    )


__all__ = [
    "DualSharedStepInputs",
    "PartnerHandObservation",
    "PartnerSnapshotValidation",
    "cards_to_count_vec",
    "danks_seat_from_wire",
    "encode_actions_vectorized",
    "encode_belief_targets",
    "encode_dual_shared_v1_step",
    "encode_privileged_full_state",
    "encode_public_state",
    "encode_shared_partner_features",
    "estimate_hand_turns_batch",
    "validate_partner_hand_snapshot",
]

# Vendored for Guance danks_v5 from DanKS versions/v5/DanKS_v5/core/features.py
# source commit 8ad7d0a647f0fc8599ec278a8a18f68827d805d8; original sha256 691db39cb18fb475485a36c0a7e6d3b614beac7f09485483a0a4c476ed23895a;
# only absolute import roots were rewritten (DanKS_v5.core. -> guance.infrastructure.model.danks_v5.vendor.).
