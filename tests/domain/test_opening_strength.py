"""Unit tests for pure domain Formula-A opening-strength scorer and exchange status."""
from __future__ import annotations

import time

import pytest

from guance.domain.cards import card_parts, encode_card
from guance.domain.events import (
    UNCONFIRMED_SEAT,
    DealEvent,
    ExchangeResolvedObserved,
    PhaseObserved,
    SourceMeta,
)
from guance.domain.opening_strength import (
    DEFAULT_DOUBLE_MODE,
    DEFAULT_DOUBLE_THRESHOLD,
    evaluate_opening_double,
    extract_opening_hand_features,
    normalize_double_mode,
)
from guance.domain.state import GameState
from guance.public_state_contract import ExchangeTransfer


def _pad_to_27(cards: list[int], *, level: int = 2) -> tuple[int, ...]:
    """Pad a partial hand to 27 distinct wire codes without creating accidental bombs or SFs."""
    chosen = set(cards)
    rank_used: dict[int, int] = {}
    for c in cards:
        suit, rank, _copy = card_parts(c)
        if suit in (1, 2, 3, 4):
            rank_used[rank] = rank_used.get(rank, 0) + 1

    # Alternate suit pairs by rank parity (odd ranks -> S/C, even ranks -> H/D) so
    # filler cards can NEVER form a 5-card same-suit straight flush; cap count at 3 (no 4-bomb).
    for rank in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1, 2):
        if rank == level:
            continue
        if rank_used.get(rank, 0) >= 3:
            continue
        suits = (1, 3) if (rank % 2 == 1) else (2, 4)
        for suit in suits:
            if rank_used.get(rank, 0) >= 3:
                break
            for copy in (0, 1):
                if len(chosen) >= 27:
                    return tuple(sorted(chosen))
                if rank_used.get(rank, 0) >= 3:
                    break
                code = encode_card(suit, rank, copy)
                if code not in chosen:
                    chosen.add(code)
                    rank_used[rank] = rank_used.get(rank, 0) + 1
    assert len(chosen) == 27
    return tuple(sorted(chosen))


def _strong_hand_745(level: int = 2) -> tuple[int, ...]:
    """1 five-bomb (9s) + 1 four-bomb (Ks) + 1 wild (2H) + 1 RJ + 1 plain level (2S) = 7.45."""
    cards = [
        # Five 9s (2.80)
        encode_card(1, 9, 0), encode_card(2, 9, 0), encode_card(3, 9, 0),
        encode_card(4, 9, 0), encode_card(1, 9, 1),
        # Four Ks (1.70)
        encode_card(1, 13, 0), encode_card(2, 13, 0), encode_card(3, 13, 0),
        encode_card(4, 13, 0),
        # One wild 2H (1.60) + One plain level 2S (0.45) + One RJ (0.90)
        encode_card(2, level, 0),
        encode_card(1, level, 0),
        encode_card(0, 15, 0),
    ]
    return _pad_to_27(cards, level=level)


def _borderline_hand_690(level: int = 2) -> tuple[int, ...]:
    """1 five-bomb (9s) + 2 wilds (2H x2) + 2 plain level (2S, 2C) = 6.90 (< 7.30)."""
    cards = [
        encode_card(1, 9, 0), encode_card(2, 9, 0), encode_card(3, 9, 0),
        encode_card(4, 9, 0), encode_card(1, 9, 1),
        encode_card(2, level, 0), encode_card(2, level, 1),
        encode_card(1, level, 0), encode_card(3, level, 0),
    ]
    return _pad_to_27(cards, level=level)


def test_formula_a_exact_feature_scoring_and_four_kings_no_double_count() -> None:
    strong = _strong_hand_745(level=2)
    f = extract_opening_hand_features(strong, 2)
    assert (f.nat_4, f.nat_5, f.nat_6p, f.four_kings, f.has_nat_sf) == (1, 1, 0, 0, 0)
    assert (f.n_wild, f.eff_rj, f.eff_bj, f.n_plain_level) == (1, 1, 0, 1)
    assert f.score == pytest.approx(7.45, abs=1e-6)

    # Four Kings (3.80) + 1 four-bomb (1.70) + 1 wild (1.60) + 1 plain level (0.45) = 7.55
    # Red/Black jokers must NOT be double-counted when Four Kings is present.
    fk_cards = [
        encode_card(0, 14, 0), encode_card(0, 14, 1),
        encode_card(0, 15, 0), encode_card(0, 15, 1),
        encode_card(1, 12, 0), encode_card(2, 12, 0), encode_card(3, 12, 0), encode_card(4, 12, 0),
        encode_card(2, 5, 0),
        encode_card(1, 5, 0),
    ]
    f_fk = extract_opening_hand_features(_pad_to_27(fk_cards, level=5), 5)
    assert f_fk.four_kings == 1 and f_fk.eff_rj == 0 and f_fk.eff_bj == 0
    assert f_fk.score == pytest.approx(7.55, abs=1e-6)

    # Natural A-high straight flush (10-J-Q-K-A spades = 2.50) + 1 six-bomb (3.80) + 1 BJ (0.45) + 2 plain level (0.90) = 7.65
    sf_cards = [
        encode_card(1, 10, 0), encode_card(1, 11, 0), encode_card(1, 12, 0),
        encode_card(1, 13, 0), encode_card(1, 1, 0),
        encode_card(1, 6, 0), encode_card(2, 6, 0), encode_card(3, 6, 0),
        encode_card(4, 6, 0), encode_card(1, 6, 1), encode_card(3, 6, 1),
        encode_card(0, 14, 0),
        encode_card(3, 2, 0), encode_card(4, 2, 0),
    ]
    f_sf = extract_opening_hand_features(_pad_to_27(sf_cards, level=2), 2)
    assert f_sf.has_nat_sf == 1 and f_sf.nat_6p == 1 and f_sf.eff_bj == 1 and f_sf.n_plain_level == 2
    assert f_sf.score == pytest.approx(7.65, abs=1e-6)


def test_formula_a_prevents_bomb_and_straight_flush_card_overlap_inflation() -> None:
    """Real live overlap hands (2026-12-03 game-0002/0005/0009) must never double-count shared cards."""
    # Case 1 (repro of game-0002, level=11 J): 5x4s + 4x5s sharing 4H & 5H with heart SF 2H-6H + 1 plain J.
    # Bombs-only = 2.8 + 1.7 = 4.50 > SF+remaining 4-bomb (2.5 + 1.7 = 4.20).
    # With 0 jokers and 0 wilds, no-top-control penalty (-0.50) applies: 4.50 + 0.45 - 0.50 = 4.45 (< 7.30!).
    g0002 = [
        encode_card(1, 4, 0), encode_card(2, 4, 0), encode_card(3, 4, 0),
        encode_card(4, 4, 0), encode_card(4, 4, 1),
        encode_card(1, 5, 0), encode_card(2, 5, 0), encode_card(2, 5, 1), encode_card(3, 5, 0),
        encode_card(2, 2, 0), encode_card(2, 3, 0), encode_card(2, 6, 0),
        encode_card(3, 11, 0),  # 1 plain level J
    ]
    f2 = extract_opening_hand_features(_pad_to_27(g0002, level=11), 11)
    assert (f2.nat_5, f2.nat_4, f2.has_nat_sf) == (1, 1, 0)
    assert f2.no_top_control == 1 and f2.structure_penalty == pytest.approx(0.50, abs=1e-6)
    assert f2.score == pytest.approx(4.45, abs=1e-6)
    dec2 = evaluate_opening_double(_pad_to_27(g0002, level=11), 11, mode="selective_2x")
    assert dec2.action == "no_double" and dec2.reason == "below_threshold"

    # Case 2 (repro of game-0005, level=12 Q): 4x9s + 4x2s sharing 2C with club SF 2C-6C + 1 wild QH*.
    # Explicitly add non-club 7s/8s so padding cannot create an extra 3C-7C SF; only 2C-6C exists!
    # SF + remaining 4x9s = 2.5 + 1.7 = 4.20 > bombs-only (3.40). Total = 4.20 + 1.60 = 5.80 (< 7.30!).
    g0005 = [
        encode_card(1, 9, 0), encode_card(3, 9, 0), encode_card(4, 9, 0), encode_card(4, 9, 1),
        encode_card(1, 2, 0), encode_card(2, 2, 0), encode_card(3, 2, 0), encode_card(4, 2, 0),
        encode_card(3, 3, 0), encode_card(3, 4, 0), encode_card(3, 5, 0), encode_card(3, 6, 0),
        encode_card(1, 7, 0), encode_card(1, 7, 1), encode_card(4, 7, 0),  # 3 non-club 7s (blocks 3C-7C)
        encode_card(2, 12, 0),  # 1 wild QH*
    ]
    f5 = extract_opening_hand_features(_pad_to_27(g0005, level=12), 12)
    assert (f5.nat_4, f5.has_nat_sf, f5.n_wild) == (1, 1, 1)
    assert f5.score == pytest.approx(5.80, abs=1e-6)

    # Case 3 (repro of game-0009, level=6): 5xAs + 4x5s sharing AD & 5D with AD-5D SF + 1 wild 6H* + 2x6S.
    # Bombs-only = 4.50 > SF+remaining 4-bomb (4.20). Total = 4.50 + 1.60 + 0.90 = 7.00 (< 7.30!).
    g0009 = [
        encode_card(1, 1, 0), encode_card(2, 1, 0), encode_card(3, 1, 0),
        encode_card(3, 1, 1), encode_card(4, 1, 0),
        encode_card(1, 5, 0), encode_card(1, 5, 1), encode_card(4, 5, 0), encode_card(4, 5, 1),
        encode_card(4, 2, 0), encode_card(4, 3, 0), encode_card(4, 4, 0),
        encode_card(2, 6, 0),  # 1 wild 6H*
        encode_card(1, 6, 0), encode_card(1, 6, 1),  # 2 plain level 6s
    ]
    f9 = extract_opening_hand_features(_pad_to_27(g0009, level=6), 6)
    assert (f9.nat_5, f9.nat_4, f9.has_nat_sf) == (1, 1, 0)
    assert f9.score == pytest.approx(7.00, abs=1e-6)
    dec9 = evaluate_opening_double(_pad_to_27(g0009, level=6), 6, mode="selective_2x")
    assert dec9.action == "no_double" and dec9.reason == "below_threshold"


def test_formula_a_prevents_plain_level_bomb_and_sf_double_counting() -> None:
    """Plain level cards consumed by natural bombs or a natural SF must not also earn +0.45."""
    # Case 1: 4 plain level 7s (natural 4-bomb = 1.70) + 5x9s (2.80) + 1 wild 7H (1.60) = 6.10.
    # Previously double-counted as 6.10 + 4*0.45 = 7.90 (>= 7.30!).
    lvl4_cards = [
        encode_card(1, 9, 0), encode_card(2, 9, 0), encode_card(3, 9, 0),
        encode_card(4, 9, 0), encode_card(1, 9, 1),
        encode_card(1, 7, 0), encode_card(1, 7, 1), encode_card(3, 7, 0), encode_card(4, 7, 0),
        encode_card(2, 7, 0),  # 1 wild 7H
    ]
    hand_lvl4 = _pad_to_27(lvl4_cards, level=7)
    f4 = extract_opening_hand_features(hand_lvl4, 7)
    assert (f4.nat_5, f4.nat_4, f4.n_wild, f4.n_plain_level) == (1, 1, 1, 0)
    assert f4.loose_low_singles == 0 and f4.no_top_control == 0
    assert f4.score == pytest.approx(6.10, abs=1e-6)
    dec4 = evaluate_opening_double(hand_lvl4, 7, mode="selective_2x")
    assert dec4.action == "no_double" and dec4.reason == "below_threshold"

    # Case 2: 5 plain level 7s (natural 5-bomb = 2.80) + 4xKs (1.70) + 1 wild 7H (1.60) = 6.10.
    # Previously double-counted as 6.10 + 5*0.45 = 8.35 (>= 7.30!).
    lvl5_cards = [
        encode_card(1, 13, 0), encode_card(2, 13, 0), encode_card(3, 13, 0), encode_card(4, 13, 0),
        encode_card(1, 7, 0), encode_card(1, 7, 1), encode_card(3, 7, 0),
        encode_card(3, 7, 1), encode_card(4, 7, 0),
        encode_card(2, 7, 0),  # 1 wild 7H
    ]
    hand_lvl5 = _pad_to_27(lvl5_cards, level=7)
    f5 = extract_opening_hand_features(hand_lvl5, 7)
    assert (f5.nat_5, f5.nat_4, f5.n_wild, f5.n_plain_level) == (1, 1, 1, 0)
    assert f5.score == pytest.approx(6.10, abs=1e-6)
    dec5 = evaluate_opening_double(hand_lvl5, 7, mode="selective_2x")
    assert dec5.action == "no_double" and dec5.reason == "below_threshold"

    # Case 3: Natural SF S4-S8 consumes S6 (level=6), leaving only C6 as unconsumed plain level.
    # 2.50 (SF) + 3.80 (6xK) + 0.45 (BJ) + 0.45 (1 unconsumed C6) = 7.20 (< 7.30; not 7.65!).
    sf_lvl_hand = tuple(sorted([
        encode_card(1, 4, 0), encode_card(1, 5, 0), encode_card(1, 6, 0),
        encode_card(1, 7, 0), encode_card(1, 8, 0),
        encode_card(3, 6, 0),  # 1 unconsumed plain level 6C
        encode_card(1, 13, 0), encode_card(2, 13, 0), encode_card(3, 13, 0),
        encode_card(4, 13, 0), encode_card(1, 13, 1), encode_card(3, 13, 1),
        encode_card(0, 14, 0),  # 1 BJ
        encode_card(1, 3, 0), encode_card(3, 3, 0), encode_card(1, 3, 1),
        encode_card(1, 9, 0), encode_card(3, 9, 0), encode_card(1, 9, 1),
        encode_card(2, 10, 0), encode_card(4, 10, 0), encode_card(2, 10, 1),
        encode_card(1, 11, 0), encode_card(3, 11, 0), encode_card(1, 11, 1),
        encode_card(2, 12, 0), encode_card(4, 12, 0),
    ]))
    assert len(sf_lvl_hand) == 27 and len(set(sf_lvl_hand)) == 27
    fsf = extract_opening_hand_features(sf_lvl_hand, 6)
    assert (fsf.has_nat_sf, fsf.nat_6p, fsf.eff_bj, fsf.n_plain_level) == (1, 1, 1, 1)
    assert fsf.loose_low_singles == 0 and fsf.no_top_control == 0
    assert fsf.score == pytest.approx(7.20, abs=1e-6)
    assert evaluate_opening_double(sf_lvl_hand, 6, mode="selective_2x").action == "no_double"

    # Case 4: 4 plain level 5s overlapping S3-S7 SF + RJ -> taking SF leaves 3 disjoint plain 5s.
    # 2.50 (SF) + 3*0.45 (disjoint plain 5s) + 0.90 (RJ) = 4.75.
    overlap_lvl_hand = tuple(sorted([
        encode_card(1, 3, 0), encode_card(1, 4, 0), encode_card(1, 5, 0),
        encode_card(1, 6, 0), encode_card(1, 7, 0),
        encode_card(1, 5, 1), encode_card(3, 5, 0), encode_card(4, 5, 0),
        encode_card(0, 15, 0),  # 1 RJ
        encode_card(2, 8, 0), encode_card(4, 8, 0), encode_card(2, 8, 1),
        encode_card(1, 9, 0), encode_card(3, 9, 0), encode_card(1, 9, 1),
        encode_card(2, 10, 0), encode_card(4, 10, 0), encode_card(2, 10, 1),
        encode_card(1, 11, 0), encode_card(3, 11, 0), encode_card(1, 11, 1),
        encode_card(2, 12, 0), encode_card(4, 12, 0), encode_card(2, 12, 1),
        encode_card(1, 13, 0), encode_card(3, 13, 0), encode_card(1, 13, 1),
    ]))
    assert len(overlap_lvl_hand) == 27 and len(set(overlap_lvl_hand)) == 27
    fol = extract_opening_hand_features(overlap_lvl_hand, 5)
    assert (fol.has_nat_sf, fol.nat_4, fol.n_plain_level) == (1, 0, 3)
    assert fol.loose_low_singles == 0 and fol.score == pytest.approx(4.75, abs=1e-6)


def test_formula_a_penalizes_bloated_zero_control_and_excess_loose_low_singles() -> None:
    """Hands with bombs but 0 top control or >=5 loose low singles must not trigger 7.30 double_2x."""
    # Case 1: 3 bombs (5xK + 4xQ + 4xJ) + 3 plain level 2s = 7.55 raw,
    # BUT 0 jokers / 0 wilds (-0.50) AND 6 loose low singles 3..8 (-0.70) => 6.35 (< 7.30).
    bloated_zero_ctrl = tuple(sorted([
        encode_card(1, 13, 0), encode_card(2, 13, 0), encode_card(3, 13, 0),
        encode_card(4, 13, 0), encode_card(1, 13, 1),
        encode_card(1, 12, 0), encode_card(2, 12, 0), encode_card(3, 12, 0), encode_card(4, 12, 0),
        encode_card(1, 11, 0), encode_card(2, 11, 0), encode_card(3, 11, 0), encode_card(4, 11, 0),
        encode_card(1, 2, 0), encode_card(3, 2, 0), encode_card(4, 2, 0),  # 3 plain level 2s
        # 6 isolated low singles (mixed suits so no SF)
        encode_card(1, 3, 0), encode_card(2, 4, 0), encode_card(3, 5, 0),
        encode_card(4, 6, 0), encode_card(1, 7, 0), encode_card(2, 8, 0),
        # 5 paired/tripled filler cards
        encode_card(1, 9, 0), encode_card(3, 9, 0), encode_card(1, 9, 1),
        encode_card(2, 10, 0), encode_card(4, 10, 0),
    ]))
    assert len(bloated_zero_ctrl) == 27 and len(set(bloated_zero_ctrl)) == 27
    fb1 = extract_opening_hand_features(bloated_zero_ctrl, 2)
    assert fb1.loose_low_singles == 6 and fb1.no_top_control == 1
    assert fb1.structure_penalty == pytest.approx(1.20, abs=1e-6)
    assert fb1.score == pytest.approx(6.35, abs=1e-6)
    dec_b1 = evaluate_opening_double(bloated_zero_ctrl, 2, mode="selective_2x")
    assert dec_b1.action == "no_double" and dec_b1.reason == "below_threshold"

    # Case 2: 3 four-bombs + 1 wild 2H + 2 plain level 2s = 7.60 raw,
    # 7 raw low singles 3..9 offset by 1 wild -> loose_low_singles == 6 (-0.70) => 6.90 (< 7.30).
    bloated_with_wild = tuple(sorted([
        encode_card(1, 13, 0), encode_card(2, 13, 0), encode_card(3, 13, 0), encode_card(4, 13, 0),
        encode_card(1, 12, 0), encode_card(2, 12, 0), encode_card(3, 12, 0), encode_card(4, 12, 0),
        encode_card(1, 11, 0), encode_card(2, 11, 0), encode_card(3, 11, 0), encode_card(4, 11, 0),
        encode_card(2, 2, 0),  # 1 wild 2H
        encode_card(1, 2, 0), encode_card(3, 2, 0),  # 2 plain level 2s
        # 7 raw low singles
        encode_card(1, 3, 0), encode_card(2, 4, 0), encode_card(3, 5, 0),
        encode_card(4, 6, 0), encode_card(1, 7, 0), encode_card(2, 8, 0), encode_card(3, 9, 0),
        # 5 paired/tripled filler cards
        encode_card(2, 10, 0), encode_card(4, 10, 0), encode_card(2, 10, 1),
        encode_card(1, 1, 0), encode_card(3, 1, 0),
    ]))
    assert len(bloated_with_wild) == 27 and len(set(bloated_with_wild)) == 27
    fb2 = extract_opening_hand_features(bloated_with_wild, 2)
    assert fb2.loose_low_singles == 6 and fb2.no_top_control == 0
    assert fb2.structure_penalty == pytest.approx(0.70, abs=1e-6)
    assert fb2.score == pytest.approx(6.90, abs=1e-6)
    assert evaluate_opening_double(bloated_with_wild, 2, mode="selective_2x").action == "no_double"

    # Case 3: Pure bombs right at 7.30 raw (5x9 + 5xK + 4xQ), 0 jokers / 0 wilds, 0 loose singles
    # -> no_top_control penalty (-0.50) drops score to 6.80 (< 7.30 -> no_double).
    zero_ctrl_clean = [
        encode_card(1, 9, 0), encode_card(2, 9, 0), encode_card(3, 9, 0),
        encode_card(4, 9, 0), encode_card(1, 9, 1),
        encode_card(1, 13, 0), encode_card(2, 13, 0), encode_card(3, 13, 0),
        encode_card(4, 13, 0), encode_card(1, 13, 1),
        encode_card(1, 12, 0), encode_card(2, 12, 0), encode_card(3, 12, 0), encode_card(4, 12, 0),
        encode_card(1, 3, 0), encode_card(3, 3, 0), encode_card(1, 3, 1),
        encode_card(2, 4, 0), encode_card(4, 4, 0), encode_card(2, 4, 1),
        encode_card(1, 5, 0), encode_card(3, 5, 0), encode_card(1, 5, 1),
        encode_card(2, 6, 0), encode_card(4, 6, 0),
        encode_card(1, 7, 0), encode_card(3, 7, 0),
    ]
    hand_zc = tuple(sorted(zero_ctrl_clean))
    assert len(hand_zc) == 27 and len(set(hand_zc)) == 27
    fzc = extract_opening_hand_features(hand_zc, 2)
    assert fzc.no_top_control == 1 and fzc.loose_low_singles == 0
    assert fzc.structure_penalty == pytest.approx(0.50, abs=1e-6)
    assert fzc.score == pytest.approx(6.80, abs=1e-6)
    assert evaluate_opening_double(hand_zc, 2, mode="selective_2x").action == "no_double"

    # Adding 1 BJ (swapping out one of the 3x5s so 7s stay paired) removes no-control penalty -> 7.75 (double_2x).
    with_bj = tuple(sorted([c for c in zero_ctrl_clean if c != encode_card(1, 5, 1)] + [encode_card(0, 14, 0)]))
    fbj = extract_opening_hand_features(with_bj, 2)
    assert fbj.no_top_control == 0 and fbj.loose_low_singles == 0 and fbj.structure_penalty == 0.0
    assert fbj.score == pytest.approx(7.75, abs=1e-6)
    assert evaluate_opening_double(with_bj, 2, mode="selective_2x").action == "double_2x"

    # Case 4: Single A, single 2, and single level card are excluded from loose_low_singles,
    # and 1 wild offsets 5 raw low singles down to 4 (free threshold -> 0.0 penalty).
    exempt_hand = tuple(sorted([
        encode_card(1, 13, 0), encode_card(2, 13, 0), encode_card(3, 13, 0),
        encode_card(4, 13, 0), encode_card(1, 13, 1),  # 5xK (2.80)
        encode_card(1, 12, 0), encode_card(2, 12, 0), encode_card(3, 12, 0), encode_card(4, 12, 0),  # 4xQ (1.70)
        encode_card(2, 5, 0),  # 1 wild 5H (1.60)
        encode_card(1, 5, 0),  # 1 plain level 5S (0.45)
        encode_card(0, 15, 0),  # 1 RJ (0.90)
        encode_card(1, 1, 0),  # single A (exempt)
        encode_card(2, 2, 0),  # single 2 (exempt)
        # 5 raw low singles (level=5 excluded): 3, 4, 6, 7, 8 -> minus 1 wild = 4 (free!)
        encode_card(1, 3, 0), encode_card(2, 4, 0), encode_card(3, 6, 0),
        encode_card(4, 7, 0), encode_card(1, 8, 0),
        # 8 paired/tripled filler cards
        encode_card(1, 9, 0), encode_card(3, 9, 0), encode_card(1, 9, 1),
        encode_card(2, 10, 0), encode_card(4, 10, 0), encode_card(2, 10, 1),
        encode_card(1, 11, 0), encode_card(3, 11, 0),
    ]))
    assert len(exempt_hand) == 27 and len(set(exempt_hand)) == 27
    fex = extract_opening_hand_features(exempt_hand, 5)
    assert fex.loose_low_singles == 4 and fex.no_top_control == 0 and fex.structure_penalty == 0.0
    assert fex.score == pytest.approx(7.45, abs=1e-6)
    assert evaluate_opening_double(exempt_hand, 5, mode="selective_2x").action == "double_2x"


def test_evaluate_opening_double_modes_and_fail_closed_gates() -> None:
    strong = _strong_hand_745(level=2)
    weak = _borderline_hand_690(level=2)

    # Default user mode is selective_2x, while unknown/corrupt mode strings still fail closed to always_no_double.
    assert DEFAULT_DOUBLE_MODE == "selective_2x"
    assert normalize_double_mode("invalid_mode") == "always_no_double"

    # Manual mode takes no action.
    d_manual = evaluate_opening_double(strong, 2, mode="manual")
    assert d_manual.action == "none" and d_manual.decision == "manual"

    # Default always_no_double clicks no_double even on strong hand, while recording passive score.
    d_always = evaluate_opening_double(strong, 2, mode="always_no_double")
    assert d_always.action == "no_double" and d_always.decision == "no_double"
    assert d_always.score == pytest.approx(7.45) and d_always.would_double is False

    # Dry-run mode clicks no_double on strong hand, but marks dry_run_would_double=True.
    d_dry = evaluate_opening_double(strong, 2, mode="selective_2x_dry_run")
    assert d_dry.action == "no_double"
    assert d_dry.decision == "dry_run_would_double"
    assert d_dry.reason == f"score>={DEFAULT_DOUBLE_THRESHOLD:.2f}"
    assert d_dry.would_double is True and d_dry.score == pytest.approx(7.45)

    # Live selective_2x clicks double_2x on strong hand, no_double on weak/borderline hand.
    d_live = evaluate_opening_double(strong, 2, mode="selective_2x")
    assert d_live.action == "double_2x" and d_live.decision == "double_2x"
    assert d_live.would_double is True and d_live.score == pytest.approx(7.45)

    d_weak = evaluate_opening_double(weak, 2, mode="selective_2x")
    assert d_weak.action == "no_double" and d_weak.decision == "no_double"
    assert d_weak.reason == "below_threshold" and d_weak.score == pytest.approx(6.90)

    # Fail-closed gates on strong hand: every ambiguity falls back to no_double!
    for kwargs, exp_reason in (
        ({"hand": strong[:26], "level": 2}, "hand_incomplete"),
        ({"hand": (*strong[:26], strong[0]), "level": 2}, "hand_incomplete"),
        ({"hand": None, "level": 2}, "hand_incomplete"),
        ({"hand": strong, "level": 0}, "level_unconfirmed"),
        ({"hand": strong, "level": 14}, "level_unconfirmed"),
        ({"hand": strong, "level": True}, "level_unconfirmed"),
        ({"hand": strong, "level": 2, "exchange_status": "pending"}, "exchange_active"),
        ({"hand": strong, "level": 2, "exchange_status": "resolved"}, "exchange_active"),
        ({"hand": (*strong[:26], 0xFF), "level": 2}, "invalid_hand_card"),
    ):
        res = evaluate_opening_double(mode="selective_2x", **kwargs)  # type: ignore[arg-type]
        assert res.action == "no_double"
        assert res.decision == "fallback_no_double"
        assert res.reason == exp_reason
        assert res.would_double is False


def test_opening_strength_latency_is_sub_millisecond() -> None:
    strong = _strong_hand_745(level=2)
    t0 = time.perf_counter()
    for _ in range(200):
        evaluate_opening_double(strong, 2, mode="selective_2x")
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
    assert avg_ms < 0.5, f"expected <0.5ms per hand, got {avg_ms:.3f}ms"


def test_game_state_table_snapshot_exposes_exchange_status() -> None:
    strong = _strong_hand_745(level=2)
    meta = SourceMeta(received_at=1.0, sequence=1, connection_id="conn-1", message_index=0)
    gs = GameState("game-0001")
    gs.apply_deal(DealEvent(meta=meta, level=2, my_seat=UNCONFIRMED_SEAT, hand=strong))

    # Pure classic deal -> exchange_status is 'none'.
    snap0 = gs.table_snapshot("s1", 1.0)
    assert snap0["exchange_status"] == "none"

    # Entering TRIBUTE phase -> exchange_status becomes 'pending'.
    gs.my_seat = 0
    gs.apply_phase_observed(PhaseObserved(meta=meta, phase="TRIBUTE", active_seat=1))
    assert gs.table_snapshot("s1", 2.0)["exchange_status"] == "pending"

    # Resolving a transfer and leaving exchange phase -> exchange_status stays non-'none'.
    tribute_card = encode_card(4, 1, 0)
    assert tribute_card not in strong
    gs.apply_exchange_resolved(
        ExchangeResolvedObserved(
            meta=meta,
            tribute_donors=(1,),
            tribute_order=(1,),
            transfers=(ExchangeTransfer(kind="tribute", source_seat=1, target_seat=0, card=tribute_card),),
        )
    )
    assert gs.table_snapshot("s1", 3.0)["exchange_status"] in {"pending", "resolved"}
