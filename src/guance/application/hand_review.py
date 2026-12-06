"""Read-only hand observations and printed-card comparison.

Value objects live in :mod:`guance.ports.vision` and pure printed-card
matching lives in :mod:`guance.domain.hand_matching`; both are re-exported
here for backward compatibility alongside :class:`StableHand`.
"""

from __future__ import annotations

from guance.domain.hand_matching import check_candidate, check_selection, printed_face
from guance.ports.vision import HandReading, SelectionCheck, VisibleCard


class StableHand:
    """Expose new live geometry or selection after it is observed in two distinct frames."""

    def __init__(self):
        self.previous: HandReading | None = None

    def reset(self) -> None:
        self.previous = None

    def observe(self, reading: HandReading) -> HandReading:
        previous = self.previous
        self.previous = reading if reading.readable else None
        if not reading.readable:
            return reading
        if previous is not None and len(previous.cards) == len(reading.cards):
            coherent = all(
                old.face == new.face
                and old.raised == new.raised
                and max(abs(a - b) for a, b in zip(old.corner, new.corner)) <= 3
                for old, new in zip(previous.cards, reading.cards)
            )
            if coherent:
                return reading
        return HandReading(wait_reason="confirming_hand")


__all__ = [
    "HandReading",
    "SelectionCheck",
    "StableHand",
    "VisibleCard",
    "check_candidate",
    "check_selection",
    "printed_face",
]
