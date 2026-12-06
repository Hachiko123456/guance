"""Printed-face comparisons and invalidation of stale visual selections."""

from dataclasses import replace

from guance.application.hand_review import HandReading, StableHand, VisibleCard, check_selection
from guance.domain.cards import encode_card


def slot(face, raised, x):
    return VisibleCard(face, raised, (x, 10, x + 25, 65))


def test_selection_checks_exact_multiset_and_distinct_copies():
    reading = HandReading((slot("RJ", False, 10), slot("RJ", True, 52), slot("QD", False, 94)))
    check = check_selection(reading, ["RJ"])
    assert (check.status, check.target_slots) == ("match", (1,))
    double = check_selection(reading, ["RJ", "RJ"])
    assert (double.status, double.target_slots, double.missing) == ("mismatch", (0, 1), ("RJ",))
    assert check_selection(reading, ["RJ", "RJ", "RJ"]).status == "target_unavailable"
    assert check_selection(reading, [], expected_hand=["RJ", "QD"]).status == "hand_changed"
    assert check_selection(reading, []).extra == ("RJ",)


def test_level_heart_keeps_printed_identity_and_wrong_suit_is_reported():
    reading = HandReading((slot("QH*", True, 10), slot("QS", False, 52)))
    assert check_selection(reading, ["QH"]).status == "match"
    diff = check_selection(reading, ["QS"])
    assert (diff.status, diff.extra, diff.missing) == ("mismatch", ("QH",), ("QS",))
    assert check_selection(HandReading(wait_reason="hand_obscured"), ["QS"]).status == "wait"


def test_stable_frames_clear_on_geometry_selection_and_signal_loss():
    first = HandReading((slot("QD", False, 10),))
    stability = StableHand()
    assert stability.observe(first).wait_reason == "confirming_hand"
    assert stability.observe(first) == first
    shifted = HandReading((slot("QD", False, 20),))
    assert not stability.observe(shifted).readable
    assert stability.observe(shifted) == shifted
    raised = HandReading((replace(shifted.cards[0], raised=True),))
    assert not stability.observe(raised).readable
    assert stability.observe(raised) == raised
    waiting = HandReading(wait_reason="waiting_frame")
    assert stability.observe(waiting) == waiting
    assert not stability.observe(raised).readable
    stability.reset()
    assert not stability.observe(raised).readable


def test_candidate_requires_compatible_hand_and_level():
    from guance.contracts import AdviceCandidate, CanonicalPublicGameView
    from guance.application.hand_review import check_candidate

    hand = (encode_card(2, 12), encode_card(1, 12))
    view = CanonicalPublicGameView(
        "s", "g", 1, 0, 0, 0, 2, 12, 0, hand, (2, 4, 5, 6), free_lead=True
    )
    candidate = AdviceCandidate((hand[0],), "single", "单张", 1)
    reading = HandReading((slot("QH*", True, 10), slot("QS", False, 52)))
    assert check_candidate(reading, candidate, view).status == "match"
    assert check_candidate(reading, candidate, replace(view, level=7)).status == "hand_changed"
    assert (
        check_candidate(reading, candidate, replace(view, hand=hand[:1])).status == "hand_changed"
    )
