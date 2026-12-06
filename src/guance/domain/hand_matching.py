"""Pure printed-card comparison for observed hand selections.

Depends only on domain card semantics and ``guance.ports.vision`` value objects.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from typing import TYPE_CHECKING

from guance.domain.cards import RANK_NAMES, SUIT_NAMES, card_parts
from guance.ports.vision import HandReading, SelectionCheck

if TYPE_CHECKING:
    from guance.contracts import AdviceCandidate, CanonicalPublicGameView


def printed_face(code: int) -> str:
    suit, rank, _copy = card_parts(code)
    if suit == 0:
        return "RJ" if rank == 15 else "BJ"
    return RANK_NAMES.get(rank, str(rank)) + SUIT_NAMES[suit]


def check_selection(
    reading: HandReading,
    target: Iterable[str],
    *,
    expected_hand: Iterable[str] | None = None,
) -> SelectionCheck:
    """Compare all raised faces, preserving duplicate printed cards."""
    if not reading.readable:
        return SelectionCheck("wait")
    wanted = tuple(face.removesuffix("*") for face in target)
    visible = tuple(c.printed for c in reading.cards)
    if expected_hand is not None and Counter(visible) != Counter(
        f.removesuffix("*") for f in expected_hand
    ):
        return SelectionCheck("hand_changed")
    # Prefer an already raised copy when both copies have the same printed face.
    slots: dict[str, deque[int]] = defaultdict(deque)
    for index, card in sorted(enumerate(reading.cards), key=lambda pair: not pair[1].raised):
        slots[card.printed].append(index)
    unavailable = Counter(wanted) - Counter(visible)
    if unavailable:
        return SelectionCheck("target_unavailable", missing=tuple(unavailable.elements()))
    targets = tuple(sorted(slots[f].popleft() for f in wanted))
    selected = Counter(c.printed for c in reading.cards if c.raised)
    required = Counter(wanted)
    missing = tuple((required - selected).elements())
    extra = tuple((selected - required).elements())
    return SelectionCheck("mismatch" if missing or extra else "match", targets, missing, extra)


def check_candidate(
    reading: HandReading, candidate: AdviceCandidate, observation: CanonicalPublicGameView
) -> SelectionCheck:
    """Check a caller's current model candidate against its independently observed hand."""
    if reading.readable and any(
        c.printed.endswith("H")
        and (
            c.face.endswith("*")
            != (c.printed[:-1] == RANK_NAMES.get(observation.level, str(observation.level)))
        )
        for c in reading.cards
    ):
        return SelectionCheck("hand_changed")
    return check_selection(
        reading,
        (printed_face(code) for code in candidate.cards),
        expected_hand=(printed_face(code) for code in observation.hand),
    )


__all__ = ["check_candidate", "check_selection", "printed_face"]
