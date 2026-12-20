"""SSOT Guandan rules, legal-move enumeration, DP min-turns solver, wildcard & structure detectors.

Reuses Guance's own DanKS v5 Moves + CanonicalAction engine so offline review rules never drift
from live DanKS v5 inference.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import sys
from typing import Any

_REPO_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from guance.infrastructure.model.danks_v3.adapter import (  # noqa: E402
    declaration_interpretations,
    declaration_to_follow_target,
    engine_label,
    wire_cards_to_labels,
    wire_rank_to_engine_label,
)
from guance.infrastructure.model.danks_v4.adapter import (  # noqa: E402
    infer_v4_rank_wire,
    is_red_wild_wire,
)
from guance.infrastructure.model.danks_v3.vendor.guandan.engine.moves import Moves  # noqa: E402
from guance.infrastructure.model.danks_v5.vendor.canonical import (  # noqa: E402
    CanonicalAction,
    deduplicate_legal_actions,
)
from guance.infrastructure.model.danks_v5.vendor.schema import (  # noqa: E402
    normalize_card,
    normalize_kind,
    normalize_rank,
    wild_card_label,
)

# Wire combo_type -> DanKS canonical kind / PublicDeclaration family mapping
WIRE_COMBO_TO_DECL_FAMILIES: dict[int, frozenset[str]] = {
    1: frozenset({"SINGLE"}),
    2: frozenset({"PAIR"}),
    3: frozenset({"TRIPLE"}),
    4: frozenset({"STRAIGHT"}),
    5: frozenset({"FULL_HOUSE"}),
    6: frozenset({"PAIR_SEQUENCE"}),
    7: frozenset({"TRIPLE_SEQUENCE"}),
    8: frozenset({"RANK_BOMB"}),
    9: frozenset({"STRAIGHT_FLUSH"}),
    10: frozenset({"RANK_BOMB", "FOUR_KINGS"}),
    11: frozenset({"FOUR_KINGS"}),
}

WIRE_COMBO_TO_KIND: dict[int, str] = {
    1: "Single",
    2: "Pair",
    3: "Triple",
    4: "Straight",
    5: "TriplePlus",
    6: "StraightPair",
    7: "StraightTriple",
    8: "Bomb",
    9: "StraightFlush",
    10: "Bomb",
    11: "FourKings",
}

BOMB_KINDS = frozenset({"Bomb", "StraightFlush", "FourKings"})

KIND_CN: dict[str, str] = {
    "PASS": "不出",
    "Single": "单张",
    "Pair": "对子",
    "Triple": "三张",
    "TriplePlus": "三带二",
    "Straight": "顺子",
    "StraightPair": "三连对",
    "StraightTriple": "钢板",
    "Bomb": "炸弹",
    "StraightFlush": "同花顺",
    "FourKings": "四王炸",
}

_NATURAL_ORDER: tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
_SEQ_CIRCULAR: tuple[str, ...] = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
_STRAIGHT_WINDOWS: tuple[tuple[str, ...], ...] = tuple(_SEQ_CIRCULAR[i : i + 5] for i in range(10))
_PAIR_SEQ_WINDOWS: tuple[tuple[str, ...], ...] = tuple(_SEQ_CIRCULAR[i : i + 3] for i in range(12))
_TRIPLE_SEQ_WINDOWS: tuple[tuple[str, ...], ...] = tuple(_SEQ_CIRCULAR[i : i + 2] for i in range(13))
_SUITS: tuple[str, ...] = ("S", "H", "C", "D")

_KIND_ALIASES: dict[str, str] = {
    "pass": "PASS",
    "不出": "PASS",
    "过": "PASS",
    "过牌": "PASS",
    "single": "Single",
    "单": "Single",
    "单张": "Single",
    "pair": "Pair",
    "对": "Pair",
    "对子": "Pair",
    "triple": "Triple",
    "trips": "Triple",
    "三": "Triple",
    "三张": "Triple",
    "tripleplus": "TriplePlus",
    "full": "TriplePlus",
    "threewithtwo": "TriplePlus",
    "full_house": "TriplePlus",
    "三带二": "TriplePlus",
    "三带两": "TriplePlus",
    "straight": "Straight",
    "顺": "Straight",
    "顺子": "Straight",
    "straightpair": "StraightPair",
    "serial_pair": "StraightPair",
    "threepair": "StraightPair",
    "pair_sequence": "StraightPair",
    "三连对": "StraightPair",
    "木板": "StraightPair",
    "straighttriple": "StraightTriple",
    "serial_triple": "StraightTriple",
    "twotrips": "StraightTriple",
    "triple_sequence": "StraightTriple",
    "钢板": "StraightTriple",
    "bomb": "Bomb",
    "rank_bomb": "Bomb",
    "炸": "Bomb",
    "炸弹": "Bomb",
    "straightflush": "StraightFlush",
    "sflush": "StraightFlush",
    "straight_flush": "StraightFlush",
    "同花顺": "StraightFlush",
    "fourkings": "FourKings",
    "rocket": "FourKings",
    "four_kings": "FourKings",
    "四王": "FourKings",
    "四王炸": "FourKings",
    "天王炸": "FourKings",
}


@dataclass(frozen=True)
class LegalContext:
    actions: tuple[CanonicalAction, ...]
    is_free_lead: bool
    target_ambiguous: bool
    target_kind: str | None
    target_rank: str | None
    target_size: int
    error: str = ""


@dataclass(frozen=True)
class HandStructure:
    hand_size: int
    wild_label: str
    wild_count: int
    natural_bombs: dict[str, int]        # rank -> count (>=4)
    has_four_kings: bool
    natural_straight_flushes: tuple[tuple[str, tuple[str, ...]], ...]  # (suit, ranks)
    wild_potential_bombs: tuple[str, ...]          # ranks needing >=1 wild to reach >=4
    wild_potential_sflush_count: int               # number of feasible windows needing >=1 wild
    joker_counts: tuple[int, int]                  # (BJ, RJ)
    non_wild_level_count: int
    control_count: int                             # jokers + non-wild level + wilds


def codes_to_canonical_labels(codes: Sequence[int]) -> list[str]:
    """Convert Guance wire physical card codes to sorted canonical labels (SA, H2, ..., BJ, RJ)."""
    if not codes:
        return []
    return [normalize_card(lbl) for lbl in wire_cards_to_labels(codes)]


def level_int_to_label(level_int: int) -> str:
    lbl = wire_rank_to_engine_label(int(level_int))
    if lbl is None:
        raise ValueError(f"invalid Guandan level: {level_int!r}")
    return lbl


def card_rank_strength(rank: str, level_label: str) -> int:
    """Single-rank comparison strength: 2..A (0..12), level rank = 13, BJ = 14, RJ = 15."""
    r = normalize_rank(rank)
    if r == "RJ":
        return 15
    if r == "BJ":
        return 14
    if r == level_label:
        return 13
    return _NATURAL_ORDER.index(r) if r in _NATURAL_ORDER else -1


def action_strength_key(action: CanonicalAction, level_label: str) -> tuple[int, int, int]:
    """Sortable comparison tuple (bomb_tier, size_or_tier, rank_strength) for ordering legal plays."""
    if action.kind == "PASS":
        return (-1, 0, -1)
    if action.kind == "FourKings":
        return (1, 100, 100)
    if action.kind == "StraightFlush":
        top = _NATURAL_ORDER.index(action.rank) if action.rank in _NATURAL_ORDER else 0
        return (1, 55, top)
    if action.kind == "Bomb":
        size = len(action.cards)
        tier = size * 10 if size <= 5 else size * 10 + 10
        return (1, tier, card_rank_strength(action.rank, level_label))
    return (0, len(action.cards), card_rank_strength(action.rank, level_label))


def format_action_short(action: CanonicalAction) -> str:
    if action.kind == "PASS":
        return "PASS (不出)"
    cards_str = " ".join(action.cards)
    cn = KIND_CN.get(action.kind, action.kind)
    return f"{action.kind}[{cn}:{action.rank}] {cards_str}"


_WIRE_COMBO_TO_MOVES_KIND: dict[int, str] = {
    1: "Single",
    2: "Pair",
    3: "Trips",
    4: "Straight",
    5: "ThreeWithTwo",
    6: "ThreePair",
    7: "TwoTrips",
    8: "Bomb",
    9: "StraightFlush",
    10: "Bomb",
    11: "FourKings",
}
_JOKER_MOVES_RANK: dict[str, str] = {"BJ": "B", "RJ": "R"}


def resolve_wire_follow_targets(
    lead_cards: Sequence[int],
    lead_combo_type: int | None,
    level_int: int,
) -> tuple[list[tuple[str, str, list[str]]], bool]:
    """Resolve wire (lead_cards, combo_type) -> list of engine Moves targets [(kind, rank, eng_cards)] + ambiguous flag."""
    if not lead_cards:
        return [], False
    cards_t = tuple(int(c) for c in lead_cards)
    lvl = int(level_int)
    eng_cards = [engine_label(normalize_card(lbl)) for lbl in wire_cards_to_labels(cards_t)]

    # Determine effective wire combo_type (handling Tencent 10/11 FourKings vs large bomb)
    ct = int(lead_combo_type) if lead_combo_type is not None else None
    is_four_kings = set(cards_t) == {0x0E, 0x0F, 0x10E, 0x10F}
    if is_four_kings:
        return [("Bomb", "R", eng_cards)], False
    if ct is None:
        # Lightweight inference when combo_type was omitted
        n = len(cards_t)
        if n == 1:
            ct = 1
        elif n == 2:
            ct = 2
        elif n == 3:
            ct = 3
        elif n >= 4:
            non_wild = [c for c in cards_t if not is_red_wild_wire(c, lvl)]
            uniq_r = {(c & 15) for c in non_wild if ((c >> 4) & 15) != 0}
            if len(uniq_r) <= 1:
                ct = 8
            elif n == 5:
                ct = 4
            elif n == 6:
                ct = 6

    if ct not in _WIRE_COMBO_TO_MOVES_KIND:
        return [], True

    moves_kind = _WIRE_COMBO_TO_MOVES_KIND[ct]
    if ct == 11:
        return [("Bomb", "R", eng_cards)], False

    # Check wildcard multi-interpretation for Full House (ct == 5)
    n_wild = sum(1 for c in cards_t if is_red_wild_wire(c, lvl))
    if ct == 5 and n_wild == 1:
        # The danks_v3 declaration oracle can reject valid level-rank wild assignments
        # (wire rank 2 <-> Guandan rank 15 mapping); fall back to SSOT rank inference.
        try:
            interps = declaration_interpretations(cards_t, lvl, family="FULL_HOUSE")
        except Exception:
            interps = []
        if interps:
            targets = [declaration_to_follow_target(d) for d in interps]
            uniq_t: list[tuple[str, str, list[str]]] = []
            seen = set()
            for tk, tr, tc in targets:
                if (tk, tr) not in seen:
                    seen.add((tk, tr))
                    uniq_t.append((tk, tr, tc))
            return uniq_t, len(uniq_t) > 1

    # Check wildcard multi-interpretation for sequence combos (ct in 4, 6, 7, 9)
    if ct in (4, 6, 7, 9) and n_wild > 0:
        win_len = {4: 5, 6: 3, 7: 2, 9: 5}[ct]
        non_wild_ranks = {
            "A" if (c & 15) == 1 else ("T" if (c & 15) == 10 else ("J" if (c & 15) == 11 else ("Q" if (c & 15) == 12 else ("K" if (c & 15) == 13 else str(c & 15)))))
            for c in cards_t if not is_red_wild_wire(c, lvl)
        }
        windows = _STRAIGHT_WINDOWS if win_len == 5 else (_PAIR_SEQ_WINDOWS if win_len == 3 else _TRIPLE_SEQ_WINDOWS)
        matched_tops: list[str] = []
        for win in windows:
            if non_wild_ranks.issubset(set(win)):
                top = win[-1]
                if top not in matched_tops:
                    matched_tops.append(top)
        if matched_tops:
            return [(moves_kind, top, eng_cards) for top in matched_tops], len(matched_tops) > 1

    # Standard unambiguous target via DanKS v4/v5 SSOT infer_v4_rank_wire
    try:
        rank_lbl = infer_v4_rank_wire(ct, cards_t, lvl)
    except Exception:
        return [], True
    moves_rank = _JOKER_MOVES_RANK.get(rank_lbl, rank_lbl)
    return [(moves_kind, moves_rank, eng_cards)], False


def enumerate_legal_actions(
    hand_labels: Sequence[str],
    level_int: int,
    lead_cards: Sequence[int] | None = None,
    lead_combo_type: int | None = None,
) -> LegalContext:
    """Enumerate lossless canonical legal actions using DanKS v5 SSOT Moves + deduplicator."""
    level_lbl = level_int_to_label(level_int)
    w_lbl = wild_card_label(level_lbl)
    norm_hand = [normalize_card(c) for c in hand_labels]
    hearts = sum(1 for c in norm_hand if c == w_lbl)
    eng_hand = [engine_label(c) for c in norm_hand]

    if not lead_cards:
        moves = Moves()
        moves.parse_first_action(eng_hand, hearts, level_lbl)
        canon = deduplicate_legal_actions(norm_hand, level_lbl, moves.action_list)
        return LegalContext(
            actions=tuple(canon),
            is_free_lead=True,
            target_ambiguous=False,
            target_kind=None,
            target_rank=None,
            target_size=0,
        )

    # Follow state: resolve target(s) from wire (lead_cards, lead_combo_type)
    targets, ambiguous = resolve_wire_follow_targets(lead_cards, lead_combo_type, int(level_int))
    if not targets:
        return LegalContext(
            actions=(),
            is_free_lead=False,
            target_ambiguous=True,
            target_kind=WIRE_COMBO_TO_KIND.get(int(lead_combo_type or 0)),
            target_rank=None,
            target_size=len(lead_cards),
            error="unresolvable_lead_declaration",
        )

    raw_union: list[list[Any]] = []
    seen_raw: set[tuple[str, str, tuple[str, ...]]] = set()
    first_kind: str | None = None
    first_rank: str | None = None

    for kind, rank, cards in targets:
        if first_kind is None:
            is_fk = (kind == "Bomb" and rank == "R" and len(cards) == 4)
            first_kind = "FourKings" if is_fk else normalize_kind(kind)
            first_rank = normalize_rank(rank)
        moves = Moves()
        moves.parse_second_action(eng_hand, hearts, level_lbl, [kind, rank, cards], None, None)
        for item in moves.action_list:
            c_part = item[2] if isinstance(item[2], (list, tuple)) else [item[2]]
            sig = (str(item[0]), str(item[1]), tuple(sorted(str(x) for x in c_part)))
            if sig not in seen_raw:
                seen_raw.add(sig)
                raw_union.append(item)

    if not raw_union:
        raw_union = [["PASS", "PASS", "PASS"]]
    canon = deduplicate_legal_actions(norm_hand, level_lbl, raw_union)
    return LegalContext(
        actions=tuple(canon),
        is_free_lead=False,
        target_ambiguous=ambiguous,
        target_kind=first_kind,
        target_rank=first_rank,
        target_size=len(lead_cards),
    )


def analyze_hand_structures(hand_labels: Sequence[str], level_int: int) -> HandStructure:
    """Detect natural bombs, Four Kings, straight flushes, wild potentials, and control cards."""
    level_lbl = level_int_to_label(level_int)
    w_lbl = wild_card_label(level_lbl)
    norm_hand = [normalize_card(c) for c in hand_labels]
    wild_cnt = sum(1 for c in norm_hand if c == w_lbl)

    rank_counts: Counter[str] = Counter()
    suit_ranks: dict[str, Counter[str]] = {s: Counter() for s in _SUITS}
    bj_cnt = 0
    rj_cnt = 0
    non_wild_level_cnt = 0

    for card in norm_hand:
        if card == "BJ":
            bj_cnt += 1
            continue
        if card == "RJ":
            rj_cnt += 1
            continue
        if card == w_lbl:
            continue
        suit, rank = card[0], card[1]
        rank_counts[rank] += 1
        suit_ranks[suit][rank] += 1
        if rank == level_lbl:
            non_wild_level_cnt += 1

    natural_bombs = {r: c for r, c in rank_counts.items() if c >= 4}
    has_four_kings = (bj_cnt == 2 and rj_cnt == 2)

    nat_sflush: list[tuple[str, tuple[str, ...]]] = []
    wild_sf_count = 0
    for suit in _SUITS:
        rc = suit_ranks[suit]
        for win in _STRAIGHT_WINDOWS:
            present = sum(1 for r in win if rc[r] > 0)
            missing = 5 - present
            if missing == 0:
                nat_sflush.append((suit, win))
            elif wild_cnt > 0 and missing <= wild_cnt:
                wild_sf_count += 1

    wild_pot_bombs = tuple(
        sorted(r for r, c in rank_counts.items() if c < 4 and c + wild_cnt >= 4)
    )
    return HandStructure(
        hand_size=len(norm_hand),
        wild_label=w_lbl,
        wild_count=wild_cnt,
        natural_bombs=natural_bombs,
        has_four_kings=has_four_kings,
        natural_straight_flushes=tuple(nat_sflush),
        wild_potential_bombs=wild_pot_bombs,
        wild_potential_sflush_count=wild_sf_count,
        joker_counts=(bj_cnt, rj_cnt),
        non_wild_level_count=non_wild_level_cnt,
        control_count=bj_cnt + rj_cnt + non_wild_level_cnt + wild_cnt,
    )


def detect_structure_break(
    hand_before: Sequence[str],
    played_kind: str,
    played_cards: Sequence[str],
    level_int: int,
) -> dict[str, Any]:
    """Detect whether a play breaks natural bombs, Four Kings, straight flushes, or wild potentials."""
    if played_kind == "PASS" or not played_cards:
        return {
            "broke_natural_bomb": False,
            "broke_natural_bomb_kept_4": False,
            "broke_natural_bomb_ranks": [],
            "broke_four_kings": False,
            "broke_natural_sflush": False,
            "consumed_wild_bomb_potential": False,
        }
    struct_before = analyze_hand_structures(hand_before, level_int)
    w_lbl = struct_before.wild_label
    norm_played = [normalize_card(c) for c in played_cards]

    # Compute remaining hand after play
    rem_counter = Counter(normalize_card(c) for c in hand_before)
    for c in norm_played:
        if rem_counter[c] > 0:
            rem_counter[c] -= 1
    rem_hand = list(rem_counter.elements())
    struct_after = analyze_hand_structures(rem_hand, level_int)

    # 1. Natural rank bombs
    played_non_wild_ranks = Counter(
        c[1] for c in norm_played if c not in ("BJ", "RJ") and c != w_lbl
    )
    broke_ranks: list[str] = []
    kept_4 = False
    for r, cnt_before in struct_before.natural_bombs.items():
        if played_non_wild_ranks[r] <= 0:
            continue
        # Playing the rank itself as a Bomb is NOT breaking it!
        if played_kind == "Bomb" and len(played_non_wild_ranks) == 1 and r in played_non_wild_ranks:
            continue
        cnt_after = struct_after.natural_bombs.get(r, 0)
        broke_ranks.append(r)
        if cnt_after >= 4:
            kept_4 = True

    # 2. Four Kings
    played_jokers = sum(1 for c in norm_played if c in ("BJ", "RJ"))
    broke_fk = (
        struct_before.has_four_kings
        and played_jokers > 0
        and played_kind != "FourKings"
        and len(rem_hand) > 0
    )

    # 3. Natural straight flushes
    broke_sf = False
    if struct_before.natural_straight_flushes and played_kind != "StraightFlush":
        before_set = set(struct_before.natural_straight_flushes)
        after_set = set(struct_after.natural_straight_flushes)
        if before_set - after_set:
            broke_sf = True

    # 4. Wild-assisted bomb / straight-flush potential consumed (tracked separately!)
    wilds_used = sum(1 for c in norm_played if c == w_lbl)
    consumed_wild_pot = False
    if wilds_used > 0 and played_kind not in BOMB_KINDS:
        had_wild_pot = bool(struct_before.wild_potential_bombs) or struct_before.wild_potential_sflush_count > 0
        lost_wild_pot = (
            len(struct_after.wild_potential_bombs) < len(struct_before.wild_potential_bombs)
            or struct_after.wild_potential_sflush_count < struct_before.wild_potential_sflush_count
        )
        consumed_wild_pot = had_wild_pot and lost_wild_pot

    return {
        "broke_natural_bomb": bool(broke_ranks),
        "broke_natural_bomb_kept_4": kept_4,
        "broke_natural_bomb_ranks": sorted(broke_ranks),
        "broke_four_kings": broke_fk,
        "broke_natural_sflush": broke_sf,
        "consumed_wild_bomb_potential": consumed_wild_pot,
    }


def classify_wild_usage(
    played_kind: str,
    played_cards: Sequence[str],
    hand_before: Sequence[str],
    level_int: int,
    legal_actions: Sequence[CanonicalAction],
) -> dict[str, Any]:
    """Tier red-heart wildcard usage (T1_HIGH / T2_MEDIUM / T3_LOW) & detect dual-wild underutilization."""
    level_lbl = level_int_to_label(level_int)
    w_lbl = wild_card_label(level_lbl)
    norm_before = [normalize_card(c) for c in hand_before]
    norm_played = [normalize_card(c) for c in played_cards]
    wilds_in_hand = sum(1 for c in norm_before if c == w_lbl)
    wilds_used = sum(1 for c in norm_played if c == w_lbl)

    if wilds_used <= 0 or played_kind == "PASS":
        return {
            "wilds_in_hand": wilds_in_hand,
            "wilds_used": 0,
            "wild_tier": None,
            "double_wild_underutilized": False,
        }

    is_finish = len(norm_played) == len(norm_before)
    if is_finish or played_kind in ("StraightFlush", "FourKings") or (
        played_kind == "Bomb" and len(norm_played) >= 4
    ):
        tier = "T1_HIGH"
    elif played_kind in ("Straight", "StraightPair", "StraightTriple", "TriplePlus", "Triple"):
        tier = "T2_MEDIUM"
    else:
        tier = "T3_LOW"

    # Dual-wild synergy check: had 2 wilds, spent >=1 in T3_LOW when a legal StraightFlush or >=5 Bomb existed
    double_under = False
    if wilds_in_hand >= 2 and tier == "T3_LOW":
        has_high_wild_option = any(
            (a.kind == "StraightFlush" or (a.kind == "Bomb" and len(a.cards) >= 5))
            and w_lbl in a.cards
            for a in legal_actions
        )
        double_under = has_high_wild_option

    return {
        "wilds_in_hand": wilds_in_hand,
        "wilds_used": wilds_used,
        "wild_tier": tier,
        "double_wild_underutilized": double_under,
    }


# ---------------------------------------------------------------------------
# Fast Memoized Pivot-Based DP Min-Turns Solver (Free-Lead Assumption)
# ---------------------------------------------------------------------------

_RANK_IDX_MAP: dict[str, int] = {r: i for i, r in enumerate(_NATURAL_ORDER)}
_STRAIGHT_IDX_WINDOWS: tuple[tuple[int, ...], ...] = tuple(
    tuple(_RANK_IDX_MAP[r] for r in win) for win in _STRAIGHT_WINDOWS
)
_PAIR_SEQ_IDX_WINDOWS: tuple[tuple[int, ...], ...] = tuple(
    tuple(_RANK_IDX_MAP[r] for r in win) for win in _PAIR_SEQ_WINDOWS
)
_TRIPLE_SEQ_IDX_WINDOWS: tuple[tuple[int, ...], ...] = tuple(
    tuple(_RANK_IDX_MAP[r] for r in win) for win in _TRIPLE_SEQ_WINDOWS
)

# Pre-index windows by their smallest index for lossless pivot branching
_STRAIGHTS_AT: tuple[tuple[tuple[int, ...], ...], ...] = tuple(
    tuple(w for w in _STRAIGHT_IDX_WINDOWS if min(w) == i) for i in range(13)
)
_PAIR_SEQS_AT: tuple[tuple[tuple[int, ...], ...], ...] = tuple(
    tuple(w for w in _PAIR_SEQ_IDX_WINDOWS if min(w) == i) for i in range(13)
)
_TRIPLE_SEQS_AT: tuple[tuple[tuple[int, ...], ...], ...] = tuple(
    tuple(w for w in _TRIPLE_SEQ_IDX_WINDOWS if min(w) == i) for i in range(13)
)


@lru_cache(maxsize=200_000)
def _dp_min_turns_rank(counts: tuple[int, ...], bj: int, rj: int, wilds: int) -> int:
    """Exact minimum free-lead turns on rank-multiplicity + jokers + wilds using smallest-rank pivot."""
    # Find first non-zero natural rank pivot
    pivot = -1
    for i in range(13):
        if counts[i] > 0:
            pivot = i
            break

    if pivot == -1:
        # Only jokers + wilds remain
        if bj == 0 and rj == 0:
            return 1 if wilds > 0 else 0
        if bj == 2 and rj == 2:
            return 1 + (1 if wilds > 0 else 0)  # Four Kings
        # Jokers cannot merge with wilds
        j_turns = (1 if bj > 0 else 0) + (1 if rj > 0 else 0)
        return j_turns + (1 if wilds > 0 else 0)

    c_list = list(counts)
    cnt_p = c_list[pivot]

    # Upper bound: play entire pivot rank at once (or pair/triple/bomb)
    c_list[pivot] = 0
    best = 1 + _dp_min_turns_rank(tuple(c_list), bj, rj, wilds)
    c_list[pivot] = cnt_p
    if best <= 1:
        return best

    # 1. Single / Pair / Triple / Bomb peeling of pivot (including partial peels when useful for full house or seq)
    # Playing k cards of pivot (1..min(cnt_p, 8))
    # Optimization: if we play exact cnt_p, already checked above; only need partial peels if pairing with TriplePlus or sequences.
    # Try TriplePlus: pivot as Triple (cnt_p + w_t == 3) + another rank as Pair (cnt_q + w_p == 2)
    for w_t in range(0, min(wilds, 3) + 1):
        need_p = 3 - w_t
        if need_p <= 0 or need_p > cnt_p:
            continue
        rem_w1 = wilds - w_t
        c_list[pivot] = cnt_p - need_p
        # Pair with any other rank q
        for q in range(13):
            if q == pivot or c_list[q] == 0:
                continue
            cq = c_list[q]
            for take_q, w_p in ((2, 0), (1, 1)):
                if cq >= take_q and rem_w1 >= w_p:
                    c_list[q] = cq - take_q
                    val = 1 + _dp_min_turns_rank(tuple(c_list), bj, rj, rem_w1 - w_p)
                    if val < best:
                        best = val
                    c_list[q] = cq
        # Or pair made of 2 wilds
        if rem_w1 >= 2:
            val = 1 + _dp_min_turns_rank(tuple(c_list), bj, rj, rem_w1 - 2)
            if val < best:
                best = val
        c_list[pivot] = cnt_p

    # Also try pivot as the Pair part of a TriplePlus (with some higher rank q as Triple)
    for take_p, w_p in ((2, 0), (1, 1)):
        if cnt_p < take_p or wilds < w_p:
            continue
        rem_w1 = wilds - w_p
        c_list[pivot] = cnt_p - take_p
        for q in range(pivot + 1, 13):
            cq = c_list[q]
            if cq == 0:
                continue
            for w_t in range(0, min(rem_w1, 2) + 1):
                need_q = 3 - w_t
                if cq >= need_q:
                    c_list[q] = cq - need_q
                    val = 1 + _dp_min_turns_rank(tuple(c_list), bj, rj, rem_w1 - w_t)
                    if val < best:
                        best = val
                    c_list[q] = cq
        c_list[pivot] = cnt_p

    # 2. 5-card Straights containing pivot (anchored at min(win) == pivot)
    for win in _STRAIGHTS_AT[pivot]:
        missing = 0
        for idx in win:
            if c_list[idx] == 0:
                missing += 1
        if missing <= wilds:
            for idx in win:
                if c_list[idx] > 0:
                    c_list[idx] -= 1
            val = 1 + _dp_min_turns_rank(tuple(c_list), bj, rj, wilds - missing)
            if val < best:
                best = val
            for idx in win:
                # restore using original counts
                c_list[idx] = counts[idx]

    # 3. 3-Pair Sequences (StraightPair) anchored at pivot
    for win in _PAIR_SEQS_AT[pivot]:
        missing = 0
        for idx in win:
            missing += max(0, 2 - c_list[idx])
        if missing <= wilds:
            for idx in win:
                c_list[idx] -= min(2, c_list[idx])
            val = 1 + _dp_min_turns_rank(tuple(c_list), bj, rj, wilds - missing)
            if val < best:
                best = val
            for idx in win:
                c_list[idx] = counts[idx]

    # 4. 2-Triple Sequences (StraightTriple / Steel Plate) anchored at pivot
    for win in _TRIPLE_SEQS_AT[pivot]:
        missing = 0
        for idx in win:
            missing += max(0, 3 - c_list[idx])
        if missing <= wilds:
            for idx in win:
                c_list[idx] -= min(3, c_list[idx])
            val = 1 + _dp_min_turns_rank(tuple(c_list), bj, rj, wilds - missing)
            if val < best:
                best = val
            for idx in win:
                c_list[idx] = counts[idx]

    # 5. Bomb upgrade using wilds (e.g., 3 of pivot + 1 wild -> 4-bomb, saves turning wild into extra turn)
    if wilds > 0 and cnt_p + wilds >= 4:
        c_list[pivot] = 0
        for w_use in range(1, wilds + 1):
            if cnt_p + w_use >= 4:
                val = 1 + _dp_min_turns_rank(tuple(c_list), bj, rj, wilds - w_use)
                if val < best:
                    best = val
        c_list[pivot] = cnt_p

    # 6. Partial single/pair/triple peel of pivot (only if cnt_p >= 2, allows leftover to join sequence/fullhouse)
    if cnt_p >= 2:
        for take in (1, 2, 3):
            if take < cnt_p:
                c_list[pivot] = cnt_p - take
                val = 1 + _dp_min_turns_rank(tuple(c_list), bj, rj, wilds)
                if val < best:
                    best = val
        c_list[pivot] = cnt_p

    return best


def min_turns_free_lead(hand_labels: Sequence[str], level_int: int) -> int:
    """Compute minimum free-lead turns to empty `hand_labels` under Guandan combo rules."""
    if not hand_labels:
        return 0
    level_lbl = level_int_to_label(level_int)
    w_lbl = wild_card_label(level_lbl)
    counts = [0] * 13
    bj = 0
    rj = 0
    wilds = 0
    for raw in hand_labels:
        c = normalize_card(raw)
        if c == "BJ":
            bj += 1
        elif c == "RJ":
            rj += 1
        elif c == w_lbl:
            wilds += 1
        else:
            counts[_RANK_IDX_MAP[c[1]]] += 1
    return _dp_min_turns_rank(tuple(counts), bj, rj, wilds)


def remaining_hand_after(hand_labels: Sequence[str], played_cards: Sequence[str]) -> list[str]:
    rem = Counter(normalize_card(c) for c in hand_labels)
    for c in played_cards:
        nc = normalize_card(c)
        if rem[nc] > 0:
            rem[nc] -= 1
    return sorted(rem.elements())


# ---------------------------------------------------------------------------
# Action Matching & LLM Output Verification Helpers
# ---------------------------------------------------------------------------

_CARD_TOKEN_RE = re.compile(
    r"^(?:([SHCD])(10|[2-9TJQKA])|(BJ|RJ|SB|HR|JOKER_SMALL|JOKER_BIG|小王|大王))$",
    re.IGNORECASE,
)


def normalize_llm_card_token(token: str) -> str | None:
    s = str(token or "").strip()
    if not s:
        return None
    if s == "小王":
        return "BJ"
    if s == "大王":
        return "RJ"
    m = _CARD_TOKEN_RE.match(s)
    if not m:
        return None
    if m.group(3):
        val = m.group(3).upper()
        if val in ("BJ", "SB", "JOKER_SMALL", "小王"):
            return "BJ"
        return "RJ"
    suit = m.group(1).upper()
    rank = m.group(2).upper()
    if rank == "10":
        rank = "T"
    return f"{suit}{rank}"


def normalize_llm_kind(kind_raw: str | None) -> str | None:
    if not kind_raw:
        return None
    key = str(kind_raw).strip().lower()
    if key in _KIND_ALIASES:
        return _KIND_ALIASES[key]
    try:
        return normalize_kind(str(kind_raw).strip())
    except ValueError:
        return None


def match_action_to_legal(
    *,
    kind: str | None,
    cards: Sequence[str] | None,
    legal_actions: Sequence[CanonicalAction],
    hand_labels: Sequence[str],
    level_int: int,
) -> tuple[CanonicalAction | None, str]:
    """Deterministically verify whether (kind, cards) matches a legal action in `legal_actions`.

    Returns ``(matched_action_or_None, reason_code)``.
    """
    norm_kind = normalize_llm_kind(kind) if kind else None
    raw_cards = list(cards or ())

    # Normalize PASS
    if norm_kind == "PASS" or (norm_kind is None and len(raw_cards) == 0):
        for act in legal_actions:
            if act.kind == "PASS":
                return act, "ok"
        return None, "illegal_pass_on_free_lead"

    # Parse card tokens
    parsed_cards: list[str] = []
    for tok in raw_cards:
        nc = normalize_llm_card_token(tok)
        if nc is None:
            return None, f"invalid_card_token:{tok!r}"
        parsed_cards.append(nc)

    if not parsed_cards:
        return None, "empty_play_cards"

    # Check ownership in hand
    hand_cnt = Counter(normalize_card(c) for c in hand_labels)
    play_cnt = Counter(parsed_cards)
    for card, needed in play_cnt.items():
        if hand_cnt[card] < needed:
            return None, f"card_not_in_hand:{card}"

    # 1. Exact multiset match (+ kind if specified)
    exact_matches = [
        a for a in legal_actions
        if Counter(a.cards) == play_cnt and (norm_kind is None or a.kind == norm_kind)
    ]
    if exact_matches:
        return exact_matches[0], "ok"

    # 2. Canonical rank-multiset equivalence (handles suit-invariant deduplication in CanonicalAction!)
    level_lbl = level_int_to_label(level_int)
    w_lbl = wild_card_label(level_lbl)

    def _suit_free_sig(card_seq: Sequence[str]) -> Counter[str]:
        return Counter(c if c in ("BJ", "RJ", w_lbl) else c[1] for c in card_seq)

    play_sig = _suit_free_sig(parsed_cards)
    # For StraightFlush, require same non-wild suit!
    play_non_wild_suits = {c[0] for c in parsed_cards if c not in ("BJ", "RJ", w_lbl)}
    equiv_matches: list[CanonicalAction] = []
    for a in legal_actions:
        if a.kind == "PASS" or len(a.cards) != len(parsed_cards):
            continue
        if norm_kind is not None and a.kind != norm_kind:
            continue
        if _suit_free_sig(a.cards) != play_sig:
            continue
        if a.kind == "StraightFlush":
            a_suits = {c[0] for c in a.cards if c not in ("BJ", "RJ", w_lbl)}
            if a_suits != play_non_wild_suits:
                continue
        equiv_matches.append(a)
    if equiv_matches:
        return equiv_matches[0], "ok_canonical_suit_equiv"

    return None, "not_in_legal_action_set"


def can_beat_target(
    action: CanonicalAction,
    target_kind: str,
    target_rank: str,
    target_size: int,
    level_int: int,
) -> bool:
    """Return True if `action` strictly beats (target_kind, target_rank, target_size)."""
    if action.kind == "PASS":
        return False
    level_lbl = level_int_to_label(level_int)
    target_stub = CanonicalAction(
        canonical_idx=-1,
        kind=normalize_kind(target_kind),
        rank=normalize_rank(target_rank),
        cards=tuple("S2" for _ in range(max(1, target_size))),
        engine_index=-1,
        key="",
    )
    a_key = action_strength_key(action, level_lbl)
    t_key = action_strength_key(target_stub, level_lbl)

    # Bomb vs non-bomb
    if a_key[0] == 1 and t_key[0] == 0:
        return True
    if a_key[0] == 0 and t_key[0] == 1:
        return False
    if a_key[0] == 1 and t_key[0] == 1:
        return (a_key[1], a_key[2]) > (t_key[1], t_key[2])
    # Both non-bombs: must match kind and length
    return (
        action.kind == target_stub.kind
        and len(action.cards) == target_size
        and a_key[2] > t_key[2]
    )
