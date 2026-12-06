"""Outside-hand rank counts; never consumes opponent private hands.

The two copies of the same suit/rank are distinct physical cards. All counting
uses physical-code sets so duplicate observations do not decrement a rank more
than once. The remaining/unseen value counts physical cards outside the player's
own hand that have not yet been publicly played (full deck minus own | played).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import TypedDict

from .cards import card_parts, full_deck


class CardCounterRow(TypedDict):
    rank: int
    total: int
    played: int
    in_hand: int
    remaining: int
    # Cards outside the player's own hand that have not been publicly played.
    unseen: int
    is_level: bool


_DECK = frozenset(full_deck())
_TOTAL_BY_RANK = Counter(card_parts(code)[1] for code in _DECK)


def _physical_cards(cards: Iterable[int]) -> set[int]:
    result: set[int] = set()
    for code in cards:
        # Validate before deduplication (including bool/non-physical codes).
        # Invalid input must not silently distort or clamp the rank counts.
        card_parts(code)
        result.add(code)
    return result


def count_visible_cards(
    hand: Iterable[int], played_public: Iterable[int], *, level: int,
) -> list[CardCounterRow]:
    """Return 15 independent rows in physical rank order (A=1, jokers=14/15).

    Only the current own hand and confirmed public plays are accepted. The
    remaining/unseen value is full-deck rank count minus the deduplicated union
    of own hand and confirmed public plays (cards still held by the other three
    seats). Level changes only the highlight; wild-card claims never change a
    physical card's rank. Callers receive fresh rows and cannot mutate cached state.
    """
    own = _physical_cards(hand)
    played = _physical_cards(played_public)
    seen = own | played
    own_counts = Counter(card_parts(code)[1] for code in own)
    played_counts = Counter(card_parts(code)[1] for code in played)
    seen_counts = Counter(card_parts(code)[1] for code in seen)
    return [
        CardCounterRow(
            rank=rank,
            total=_TOTAL_BY_RANK[rank],
            played=played_counts[rank],
            in_hand=own_counts[rank],
            remaining=max(0, _TOTAL_BY_RANK[rank] - seen_counts[rank]),
            unseen=max(0, _TOTAL_BY_RANK[rank] - seen_counts[rank]),
            is_level=(rank == level and 1 <= rank <= 13),
        )
        for rank in range(1, 16)
    ]
