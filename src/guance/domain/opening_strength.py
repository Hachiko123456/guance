"""Pure deterministic opening-hand strength scorer for Track-A selective 2x doubling.

Zero Qt, NumPy, OpenCV, Win32, or model-inference dependencies (< 0.1 ms/hand).
Evaluates only the observer's own confirmed 27-card dealt hand and current level
card; never inspects hidden opponent hands. All ambiguous or incomplete inputs
fail closed to ``no_double``.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from guance.domain.cards import card_parts

DoubleMode = Literal["manual", "always_no_double", "selective_2x_dry_run", "selective_2x"]
DoubleAction = Literal["none", "no_double", "double_2x"]
DoubleDecisionKind = Literal[
    "manual",
    "no_double",
    "double_2x",
    "dry_run_would_double",
    "fallback_no_double",
]

DOUBLE_MODES: tuple[DoubleMode, ...] = (
    "manual",
    "always_no_double",
    "selective_2x_dry_run",
    "selective_2x",
)
DEFAULT_DOUBLE_MODE: DoubleMode = "selective_2x"
DEFAULT_DOUBLE_THRESHOLD: float = 7.30
DEFAULT_DUAL_TEAM_DOUBLE_THRESHOLD: float = 12.20
DEFAULT_DUAL_OPP_4X_BRAKE_DELTA: float = 2.50
DEFAULT_SINGLE_OPP_4X_BRAKE_DELTA: float = 1.20
LOOSE_LOW_SINGLE_FREE_LIMIT: int = 4
LOOSE_LOW_SINGLE_PENALTY: float = 0.35
NO_TOP_CONTROL_PENALTY: float = 0.50

# Standard 5-card straight windows in rank numbers (1=A, 2..13=2..K, 14=A-high).
_STRAIGHT_WINDOWS: tuple[tuple[int, int, int, int, int], ...] = (
    (1, 2, 3, 4, 5),
    (2, 3, 4, 5, 6),
    (3, 4, 5, 6, 7),
    (4, 5, 6, 7, 8),
    (5, 6, 7, 8, 9),
    (6, 7, 8, 9, 10),
    (7, 8, 9, 10, 11),
    (8, 9, 10, 11, 12),
    (9, 10, 11, 12, 13),
    (10, 11, 12, 13, 14),
)


@dataclass(frozen=True, slots=True)
class OpeningHandFeatures:
    """Deterministic Formula-A opening-hand arsenal, control, and structure counts."""

    nat_4: int
    nat_5: int
    nat_6p: int
    four_kings: int
    has_nat_sf: int
    n_wild: int
    eff_rj: int
    eff_bj: int
    n_plain_level: int
    score: float
    loose_low_singles: int = 0
    no_top_control: int = 0
    structure_penalty: float = 0.0


@dataclass(frozen=True, slots=True)
class OpeningDoubleDecision:
    """Result of evaluating whether an opening hand qualifies for 2x doubling."""

    mode: DoubleMode
    action: DoubleAction
    decision: DoubleDecisionKind
    reason: str
    score: float | None
    threshold: float
    would_double: bool
    features: OpeningHandFeatures | None = None


def normalize_double_mode(value: object) -> DoubleMode:
    """Validate and normalize a doubling mode string; unknown values fail closed."""
    text = str(value or "").strip().lower()
    if text in DOUBLE_MODES:
        return text  # type: ignore[return-value]
    return "always_no_double"


def extract_opening_hand_features(hand: Sequence[int], level: int) -> OpeningHandFeatures:
    """Extract deterministic Formula-A features from a confirmed 27-card dealt hand.

    Raises ``ValueError`` if ``level`` is outside ``1..13``, ``hand`` does not
    contain 27 distinct valid wire card codes, or any card code is malformed.
    """
    if type(level) is not int or not (1 <= level <= 13):
        raise ValueError("level must be an integer in 1..13")
    if len(hand) != 27:
        raise ValueError("opening hand must contain exactly 27 cards")
    if len(set(hand)) != 27:
        raise ValueError("opening hand contains duplicate wire card codes")

    n_wild = 0
    n_rj = 0
    n_bj = 0
    suit_ranks: dict[int, set[int]] = {1: set(), 2: set(), 3: set(), 4: set()}
    rank_counts: Counter[int] = Counter()

    for code in hand:
        suit, rank, _copy = card_parts(code)
        if suit == 0:
            if rank == 15:
                n_rj += 1
            elif rank == 14:
                n_bj += 1
            else:
                raise ValueError("invalid joker rank")
        elif suit == 2 and rank == level:
            n_wild += 1
        else:
            suit_ranks[suit].add(rank)
            rank_counts[rank] += 1

    four_kings = 1 if (n_rj == 2 and n_bj == 2) else 0
    eff_rj = 0 if four_kings else n_rj
    eff_bj = 0 if four_kings else n_bj
    no_top_control = 1 if (n_rj + n_bj + n_wild == 0) else 0
    fixed_control = 3.8 * four_kings + 1.6 * n_wild + 0.9 * eff_rj + 0.45 * eff_bj

    def _eval_arsenal(
        rc: Counter[int],
        *,
        has_sf: int,
    ) -> tuple[float, int, int, int, int, int, int, float]:
        n4 = 0
        n5 = 0
        n6p = 0
        eff_plain_level = 0
        raw_low_singles = 0
        for rank, count in rc.items():
            if count <= 0:
                continue
            if count == 4:
                n4 += 1
            elif count == 5:
                n5 += 1
            elif count >= 6:
                n6p += 1
            elif rank == level:
                # Only plain level cards NOT consumed by a natural bomb or a
                # natural straight flush contribute +0.45 each.
                eff_plain_level = count
            elif count == 1 and rank not in (1, 2):
                # Unpairable low isolated singles (excluding jokers, level, 2, A).
                raw_low_singles += 1
        arsenal = (2.5 if has_sf else 0.0) + 1.7 * n4 + 2.8 * n5 + 3.8 * n6p
        loose_low = max(0, raw_low_singles - n_wild)
        excess_singles = max(0, loose_low - LOOSE_LOW_SINGLE_FREE_LIMIT)
        penalty = round(
            LOOSE_LOW_SINGLE_PENALTY * excess_singles
            + (NO_TOP_CONTROL_PENALTY if no_top_control else 0.0),
            4,
        )
        raw_total = arsenal + fixed_control + 0.45 * eff_plain_level - penalty
        return raw_total, n4, n5, n6p, has_sf, eff_plain_level, loose_low, penalty

    # Strictly disjoint valuation: a card cannot simultaneously score as part of
    # a natural straight flush, a natural bomb, a plain level card, or a loose single.
    best = _eval_arsenal(rank_counts, has_sf=0)
    for s in (1, 2, 3, 4):
        present = suit_ranks[s]
        if len(present) < 5:
            continue
        for win in _STRAIGHT_WINDOWS:
            rrs = tuple(1 if r == 14 else r for r in win)
            if all(r in present for r in rrs):
                rem = Counter(rank_counts)
                for r in rrs:
                    rem[r] -= 1
                cand = _eval_arsenal(rem, has_sf=1)
                if cand[0] > best[0] + 1e-9 or (
                    abs(cand[0] - best[0]) <= 1e-9 and cand[6] < best[6]
                ):
                    best = cand

    (
        raw_total,
        nat_4,
        nat_5,
        nat_6p,
        has_nat_sf,
        eff_plain_level,
        loose_low_singles,
        structure_penalty,
    ) = best
    score = round(max(0.0, raw_total), 4)
    return OpeningHandFeatures(
        nat_4=nat_4,
        nat_5=nat_5,
        nat_6p=nat_6p,
        four_kings=four_kings,
        has_nat_sf=has_nat_sf,
        n_wild=n_wild,
        eff_rj=eff_rj,
        eff_bj=eff_bj,
        n_plain_level=eff_plain_level,
        score=score,
        loose_low_singles=loose_low_singles,
        no_top_control=no_top_control,
        structure_penalty=structure_penalty,
    )


def evaluate_opening_double(
    hand: Sequence[int] | None,
    level: int | None,
    *,
    mode: DoubleMode | str = DEFAULT_DOUBLE_MODE,
    exchange_status: str = "none",
    threshold: float = DEFAULT_DOUBLE_THRESHOLD,
    partner_hand: Sequence[int] | None = None,
    opp_has_4x: bool = False,
    dual_team_enabled: bool = True,
    team_threshold: float = DEFAULT_DUAL_TEAM_DOUBLE_THRESHOLD,
    opp_4x_brake_delta: float = DEFAULT_DUAL_OPP_4X_BRAKE_DELTA,
    single_opp_4x_brake_delta: float = DEFAULT_SINGLE_OPP_4X_BRAKE_DELTA,
) -> OpeningDoubleDecision:
    """Decide pre-play doubling action with strict fail-closed fallbacks to ``no_double``.

    When ``dual_team_enabled=True`` and ``partner_hand`` is a valid 27-card hand
    strictly disjoint from ``hand`` (54 distinct wire codes), evaluates the
    symmetric team score ``self_score + partner_score`` against
    ``team_threshold`` (raised by ``opp_4x_brake_delta`` when ``opp_has_4x`` is
    observed from live ``cmd=3003``). Partner cards and partner's individual
    score are never exposed in the returned decision. Any missing, incomplete,
    overlapping, or invalid partner hand fails closed to single-hand scoring.
    """
    resolved_mode = normalize_double_mode(mode)
    cutoff = round(float(threshold), 4)

    if resolved_mode == "manual":
        return OpeningDoubleDecision(
            mode="manual",
            action="none",
            decision="manual",
            reason="manual",
            score=None,
            threshold=cutoff,
            would_double=False,
        )

    if resolved_mode == "always_no_double":
        passive_feats: OpeningHandFeatures | None = None
        if hand is not None and type(level) is int and 1 <= level <= 13 and len(hand) == 27:
            try:
                passive_feats = extract_opening_hand_features(hand, level)
            except (ValueError, TypeError):
                passive_feats = None
        return OpeningDoubleDecision(
            mode="always_no_double",
            action="no_double",
            decision="no_double",
            reason="always_no_double",
            score=passive_feats.score if passive_feats is not None else None,
            threshold=cutoff,
            would_double=False,
            features=passive_feats,
        )

    # Selective modes (dry_run or live selective_2x): every ambiguity fails closed to no_double.
    norm_exchange = str(exchange_status or "none").strip().lower()
    if norm_exchange != "none":
        return OpeningDoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="fallback_no_double",
            reason="exchange_active",
            score=None,
            threshold=cutoff,
            would_double=False,
        )

    if type(level) is not int or not (1 <= level <= 13):
        return OpeningDoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="fallback_no_double",
            reason="level_unconfirmed",
            score=None,
            threshold=cutoff,
            would_double=False,
        )

    if hand is None or len(hand) != 27 or len(set(hand)) != 27:
        return OpeningDoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="fallback_no_double",
            reason="hand_incomplete",
            score=None,
            threshold=cutoff,
            would_double=False,
        )

    try:
        feats = extract_opening_hand_features(hand, level)
    except (ValueError, TypeError):
        return OpeningDoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="fallback_no_double",
            reason="invalid_hand_card",
            score=None,
            threshold=cutoff,
            would_double=False,
        )

    # Dual 54-card symmetric team evaluation when synced partner hand is complete & disjoint.
    if (
        dual_team_enabled
        and partner_hand is not None
        and len(partner_hand) == 27
    ):
        hand_set = set(hand)
        partner_set = set(partner_hand)
        if len(partner_set) == 27 and hand_set.isdisjoint(partner_set):
            try:
                partner_feats = extract_opening_hand_features(partner_hand, level)
            except (ValueError, TypeError):
                partner_feats = None
            if partner_feats is not None:
                team_score = round(feats.score + partner_feats.score, 4)
                base_team_cutoff = round(float(team_threshold), 4)
                eff_team_cutoff = round(
                    base_team_cutoff + (float(opp_4x_brake_delta) if opp_has_4x else 0.0),
                    4,
                )
                if team_score < eff_team_cutoff:
                    below_reason = (
                        f"dual_team_opp4x_brake<{eff_team_cutoff:.2f}"
                        if (opp_has_4x and team_score >= base_team_cutoff)
                        else "dual_team_below_threshold"
                    )
                    return OpeningDoubleDecision(
                        mode=resolved_mode,
                        action="no_double",
                        decision="no_double",
                        reason=below_reason,
                        score=team_score,
                        threshold=eff_team_cutoff,
                        would_double=False,
                        features=feats,
                    )
                team_reason = (
                    f"dual_team_opp4x>={eff_team_cutoff:.2f}"
                    if opp_has_4x
                    else f"dual_team>={eff_team_cutoff:.2f}"
                )
                if resolved_mode == "selective_2x_dry_run":
                    return OpeningDoubleDecision(
                        mode="selective_2x_dry_run",
                        action="no_double",
                        decision="dry_run_would_double",
                        reason=team_reason,
                        score=team_score,
                        threshold=eff_team_cutoff,
                        would_double=True,
                        features=feats,
                    )
                return OpeningDoubleDecision(
                    mode="selective_2x",
                    action="double_2x",
                    decision="double_2x",
                    reason=team_reason,
                    score=team_score,
                    threshold=eff_team_cutoff,
                    would_double=True,
                    features=feats,
                )

    eff_single_cutoff = round(
        cutoff + (float(single_opp_4x_brake_delta) if opp_has_4x else 0.0),
        4,
    )
    if feats.score < eff_single_cutoff:
        single_below_reason = (
            f"opp4x_brake<{eff_single_cutoff:.2f}"
            if (opp_has_4x and feats.score >= cutoff)
            else "below_threshold"
        )
        return OpeningDoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="no_double",
            reason=single_below_reason,
            score=feats.score,
            threshold=eff_single_cutoff,
            would_double=False,
            features=feats,
        )

    reason = (
        f"score_opp4x>={eff_single_cutoff:.2f}"
        if opp_has_4x
        else f"score>={eff_single_cutoff:.2f}"
    )
    if resolved_mode == "selective_2x_dry_run":
        return OpeningDoubleDecision(
            mode="selective_2x_dry_run",
            action="no_double",
            decision="dry_run_would_double",
            reason=reason,
            score=feats.score,
            threshold=eff_single_cutoff,
            would_double=True,
            features=feats,
        )

    return OpeningDoubleDecision(
        mode="selective_2x",
        action="double_2x",
        decision="double_2x",
        reason=reason,
        score=feats.score,
        threshold=eff_single_cutoff,
        would_double=True,
        features=feats,
    )


__all__ = [
    "DEFAULT_DOUBLE_MODE",
    "DEFAULT_DOUBLE_THRESHOLD",
    "DEFAULT_DUAL_OPP_4X_BRAKE_DELTA",
    "DEFAULT_DUAL_TEAM_DOUBLE_THRESHOLD",
    "DEFAULT_SINGLE_OPP_4X_BRAKE_DELTA",
    "DOUBLE_MODES",
    "DoubleAction",
    "DoubleDecisionKind",
    "DoubleMode",
    "LOOSE_LOW_SINGLE_FREE_LIMIT",
    "LOOSE_LOW_SINGLE_PENALTY",
    "NO_TOP_CONTROL_PENALTY",
    "OpeningDoubleDecision",
    "OpeningHandFeatures",
    "evaluate_opening_double",
    "extract_opening_hand_features",
    "normalize_double_mode",
]
