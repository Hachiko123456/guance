"""Wire-space adapter & zero-skew feature bridge for DanKS v4 (schema v2).

Translates Guance ``CanonicalPublicGameView.v1`` + ``DeclaredFacts.v2`` into exact
DanKS v4 clockwise inputs:
- Enforces the D04 provenance & per-trick actor-chain integrity check.
- Reflects counter-clockwise Guance wire seats into clockwise DanKS seats via
  ``danks_seat(s) = (-s) % 4`` (so relative offsets ``(0=self, 1=next_opp,
  2=partner, 3=prev_opp)`` match training bit-for-bit).
- Uses the FIXED v4 wire combo_type mapping (``8 -> Bomb``, ``9 -> StraightFlush``,
  ``10 -> Bomb`` for 6+ bombs, ``11 -> FourKings``) and FIXED red-heart wild check
  (``card_parts(code)[:2] == (2, level)`` covering both deck copies 0 and 1).
- Generates complete legal actions via the vendored ``Moves`` generator (zero Top-K
  truncation) and applies exact window-level flush-preserving canonical deduplication.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from guance.contracts import CanonicalPublicGameView, DeclaredFacts
from guance.domain.cards import card_parts
from guance.public_state_contract import PublicDeclaration

from ..danks_v3.adapter import (
    DanksV3AdapterError,
    danks_seat,
    declaration_context_rank,
    declaration_interpretations,
    declaration_to_follow_target,
    engine_label,
    wire_cards_to_labels,
    wire_rank_to_engine_label,
)
from ..danks_v3.vendor.guandan.engine.moves import Moves
from ..errors import ModelBackendError
from .vendor.canonical import CanonicalAction, deduplicate_legal_actions
from .vendor.features import encode_actions_vectorized, encode_public_state
from .vendor.schema import CARD_DIM, CARD_TO_IDX, normalize_card, normalize_kind, normalize_rank

# Canonical v4 Tencent wire combo_type -> DanKS v4 action kind name.
# Fixes historical v3 mapping where 10 was mislabeled FourKings and 11 omitted.
WIRE_COMBO_TO_NAME: dict[int, str] = {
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

WIRE_RANK_TO_LABEL: dict[int, str] = {
    1: "A",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "T",
    11: "J",
    12: "Q",
    13: "K",
}

_DECLARATION_FAMILY_LABEL: dict[str, str] = {
    "SINGLE": "Single",
    "PAIR": "Pair",
    "TRIPLE": "Triple",
    "FULL_HOUSE": "TriplePlus",
    "STRAIGHT": "Straight",
    "PAIR_SEQUENCE": "StraightPair",
    "TRIPLE_SEQUENCE": "StraightTriple",
    "RANK_BOMB": "Bomb",
    "STRAIGHT_FLUSH": "StraightFlush",
    "FOUR_KINGS": "FourKings",
}


class DanksV4AdapterError(ValueError):
    """Adapter/eligibility failure; carries a stable code."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


@dataclass(frozen=True)
class VerifiedHistoryReplay:
    """Per-action replay facts extracted during the strict D04 provenance check."""

    free_lead_by_index: dict[int, bool]
    remaining_after_by_index: dict[int, int]
    first_finisher_wire: int | None


@dataclass(frozen=True)
class PreparedV4Turn:
    """Encoded tensors and lossless canonical actions ready for ONNX v4 forward."""

    state_vec: np.ndarray
    history_mat: np.ndarray
    canonical_actions: list[CanonicalAction]
    action_mat: np.ndarray


def is_red_wild_wire(code: int, level_int: int) -> bool:
    """True iff wire card ``code`` is ``H{level}`` (covering both deck copies 0 and 1)."""
    suit, rank, _copy = card_parts(int(code))
    return (suit, rank) == (2, int(level_int))


def infer_v4_rank_wire(combo_type: int, cards: Sequence[int], level_int: int) -> str:
    """Infer DanKS v4 canonical comparison rank from wire combo_type + wire cards."""
    ct = int(combo_type)
    lvl = int(level_int)
    lvl_lbl = WIRE_RANK_TO_LABEL[lvl]
    if ct == 11:
        return "RJ"
    if not cards:
        return "PASS"
    if ct == 1:
        s, r, _ = card_parts(int(cards[0]))
        return ("RJ" if r == 15 else "BJ") if s == 0 else WIRE_RANK_TO_LABEL[r]
    non_wild = [int(c) for c in cards if not is_red_wild_wire(int(c), lvl)]
    if not non_wild:
        return lvl_lbl
    if ct in (2, 3, 8, 10):
        s, r, _ = card_parts(non_wild[0])
        return ("RJ" if r == 15 else "BJ") if s == 0 else WIRE_RANK_TO_LABEL[r]
    if ct == 5:
        non_jw = [c for c in non_wild if card_parts(c)[0] != 0]
        rc = Counter(card_parts(c)[1] for c in non_jw)
        n_wild = len(cards) - len(non_wild)
        for r, cnt in rc.most_common():
            if cnt == 3:
                return WIRE_RANK_TO_LABEL[r]
        cand = [r for r, cnt in rc.items() if cnt + n_wild >= 3]
        if not cand:
            return lvl_lbl
        cand.sort(key=lambda r: (15 if r == lvl else (14 if r == 1 else r)), reverse=True)
        return WIRE_RANK_TO_LABEL[cand[0]]
    if ct not in (4, 6, 7, 9):
        raise DanksV4AdapterError("MODEL_INPUT_UNSUPPORTED", f"unsupported wire combo_type: {combo_type!r}")
    win_len = {4: 5, 6: 3, 7: 2, 9: 5}[ct]
    present = {card_parts(c)[1] for c in non_wild}
    for start in range(15 - win_len, 0, -1):
        win = [1 if (start + k) == 14 else (start + k) for k in range(win_len)]
        if present.issubset(set(win)):
            return WIRE_RANK_TO_LABEL[win[-1]]
    return WIRE_RANK_TO_LABEL[card_parts(non_wild[-1])[1]]


def validate_danks_history_provenance(
    view: CanonicalPublicGameView,
    declared_facts: DeclaredFacts | None,
) -> VerifiedHistoryReplay:
    """Enforce the D04 provenance & actor-chain integrity check and return replay facts."""
    if declared_facts is None:
        raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
    if declared_facts.schema != "Guandan.DeclaredFacts.v2":
        raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
    if declared_facts.history_origin not in ("synthetic_normal_entry", "live_capture"):
        raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
    if (
        declared_facts.public_history_complete != "known"
        or declared_facts.history_complete_value is not True
        or declared_facts.transport_contiguous != "known"
        or declared_facts.transport_value is not True
    ):
        raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
    if not view.public_history and any(count < 27 for count in view.remaining):
        raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
    if view.public_history:
        indices = [action.index for action in view.public_history]
        if indices != list(range(1, len(indices) + 1)):
            raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
        seat_played = [0, 0, 0, 0]
        for action in view.public_history:
            if action.kind == "play":
                seat_played[action.player] += len(action.cards)
        for seat_i in range(4):
            if view.remaining[seat_i] != 27 - seat_played[seat_i]:
                raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")

    remaining_now = [27, 27, 27, 27]
    free_lead_by_index: dict[int, bool] = {}
    remaining_after_by_index: dict[int, int] = {}
    first_finisher_wire: int | None = None

    def _expected_actor(after_player: int) -> int | None:
        for step in range(1, 4):
            seat = (after_player - step) % 4
            if remaining_now[seat] > 0:
                return seat
        return None

    tricks: dict[int, list[Any]] = {}
    for action in view.public_history:
        tricks.setdefault(action.trick, []).append(action)

    if view.lead_action is not None:
        current_chain = tricks.get(view.trick)
        if current_chain is None or current_chain[0].kind != "play":
            raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
        current_plays = [a for a in current_chain if a.kind == "play"]
        if not current_plays or current_plays[-1].index != view.lead_action.index:
            raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
    elif view.trick in tricks:
        raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")

    prev_winner: int | None = None
    for t_i, (t_key, actions) in enumerate(sorted(tricks.items())):
        is_current = t_key == view.trick and view.lead_action is not None
        if actions[0].kind != "play":
            raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
        if t_i == 0 and (t_key != 0 or actions[0].player != view.first_seat):
            raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
        if prev_winner is not None:
            expected_leader = (
                prev_winner if remaining_now[prev_winner] > 0 else (prev_winner + 2) % 4
            )
            if remaining_now[expected_leader] <= 0 or actions[0].player != expected_leader:
                raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
        winner: int | None = None
        responded: set[int] = set()
        closed = False
        for j, action in enumerate(actions):
            if j:
                expected = _expected_actor(actions[j - 1].player)
                if expected is None or action.player != expected:
                    raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
            free_lead_by_index[action.index] = j == 0
            if action.kind == "play":
                remaining_now[action.player] -= len(action.cards)
                if remaining_now[action.player] < 0:
                    raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
                if first_finisher_wire is None and remaining_now[action.player] == 0:
                    first_finisher_wire = int(action.player)
                winner, responded, closed = action.player, set(), False
            else:
                responded.add(action.player)
                eligible = {
                    seat for seat in range(4) if remaining_now[seat] > 0 and seat != winner
                }
                if winner is not None and eligible <= responded:
                    closed = True
                    if j != len(actions) - 1:
                        raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
            remaining_after_by_index[action.index] = remaining_now[action.player]
            if any(remaining_now[s] == 0 and remaining_now[(s + 2) % 4] == 0 for s in (0, 1)):
                raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
        if closed:
            if is_current:
                raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
            prev_winner = winner
        elif is_current:
            if _expected_actor(actions[-1].player) != view.my_seat:
                raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")
        else:
            raise ModelBackendError("MODEL_INPUT_UNSUPPORTED")

    declared_facts.validate_for_view(view)
    return VerifiedHistoryReplay(
        free_lead_by_index=free_lead_by_index,
        remaining_after_by_index=remaining_after_by_index,
        first_finisher_wire=first_finisher_wire,
    )


def legal_actions_raw(
    hand_labels: Sequence[str],
    level: int,
    target_declaration: PublicDeclaration | None,
) -> list[list[Any]]:
    """Generate complete raw engine ``Moves.action_list`` for lead or follow."""
    level_label = wire_rank_to_engine_label(level)
    if level_label is None:
        raise DanksV4AdapterError("MODEL_INPUT_UNSUPPORTED", f"invalid level: {level!r}")
    wild_label = f"H{level_label}"
    hearts = sum(1 for card in hand_labels if card == wild_label)
    eng_hand = [engine_label(card) for card in hand_labels]
    moves = Moves()
    if target_declaration is None:
        moves.parse_first_action(eng_hand, hearts, level_label)
    else:
        try:
            kind, rank, cards = declaration_to_follow_target(target_declaration)
        except DanksV3AdapterError as exc:
            raise DanksV4AdapterError(exc.code, str(exc)) from None
        moves.parse_second_action(eng_hand, hearts, level_label, [kind, rank, cards], None, None)
    if not moves.action_list:
        raise DanksV4AdapterError("MODEL_INPUT_UNSUPPORTED", "empty legal action list")
    return list(moves.action_list)


def prepare_v4_turn(
    view: CanonicalPublicGameView,
    target_declaration: PublicDeclaration | None,
    declared_facts: DeclaredFacts,
    replay: VerifiedHistoryReplay,
) -> PreparedV4Turn:
    """Build exact DanKS v4 state, history, canonical actions, and action feature matrix."""
    try:
        hand_labels = [normalize_card(c) for c in wire_cards_to_labels(view.hand)]
    except (DanksV3AdapterError, ValueError) as exc:
        raise DanksV4AdapterError("MODEL_INPUT_INVALID", str(exc)) from None

    level_label = wire_rank_to_engine_label(view.level)
    if level_label is None:
        raise DanksV4AdapterError("MODEL_INPUT_UNSUPPORTED", f"invalid level: {view.level!r}")

    my_seat_wire = int(view.my_seat)
    my_seat_cw = danks_seat(my_seat_wire)
    public_counts_rel = [int(view.remaining[(my_seat_wire - off) % 4]) for off in range(4)]

    # Accumulate physical played cards per actor-relative seat (0=self, 1=next, 2=partner, 3=prev).
    played_rel_4x54 = np.zeros((4, CARD_DIM), dtype=np.float32)
    declared_by_index: dict[int, PublicDeclaration] = {}
    for item in declared_facts.history_declarations:
        if item.status == "known" and item.declaration is not None:
            declared_by_index[int(item.index)] = item.declaration

    history_events: list[dict[str, Any]] = []
    c2i = CARD_TO_IDX
    for action in view.public_history:
        actor_wire = int(action.player)
        actor_cw = danks_seat(actor_wire)
        rel_off = (my_seat_wire - actor_wire) % 4
        is_fl = bool(replay.free_lead_by_index.get(action.index, False))
        rem_after = replay.remaining_after_by_index.get(action.index)

        if action.kind == "pass":
            history_events.append(
                {
                    "player": actor_cw,
                    "kind": "PASS",
                    "rank": None,
                    "cards": [],
                    "is_free_lead": False,
                    "remaining_after": rem_after,
                }
            )
            continue

        try:
            card_labels = [normalize_card(c) for c in wire_cards_to_labels(action.cards)]
        except (DanksV3AdapterError, ValueError) as exc:
            raise DanksV4AdapterError("MODEL_INPUT_INVALID", str(exc)) from None
        for card in card_labels:
            played_rel_4x54[rel_off, c2i[card]] += 1.0

        decl = declared_by_index.get(int(action.index))
        if decl is not None:
            kind_name = _DECLARATION_FAMILY_LABEL.get(decl.family)
            if kind_name is None:
                raise DanksV4AdapterError(
                    "MODEL_INPUT_UNSUPPORTED", f"unsupported declaration family: {decl.family!r}"
                )
            rank_name = normalize_rank(declaration_context_rank(decl))
        else:
            ctype = action.combo_type
            if ctype is None or int(ctype) not in WIRE_COMBO_TO_NAME:
                raise DanksV4AdapterError(
                    "MODEL_INPUT_UNSUPPORTED", f"unsupported wire combo_type: {ctype!r}"
                )
            kind_name = WIRE_COMBO_TO_NAME[int(ctype)]
            rank_name = normalize_rank(infer_v4_rank_wire(int(ctype), action.cards, view.level))

        history_events.append(
            {
                "player": actor_cw,
                "kind": kind_name,
                "rank": rank_name,
                "cards": card_labels,
                "is_free_lead": is_fl,
                "remaining_after": rem_after,
            }
        )

    if view.free_lead or target_declaration is None:
        current_kind: str | None = "Lead"
        current_rank: str | None = None
        current_size = 0
        current_cards: list[str] | None = None
        last_player_rel: int | None = None
    else:
        if view.lead_action is None:
            raise DanksV4AdapterError("MODEL_INPUT_INVALID", "follow turn missing lead_action")
        decl_kind = _DECLARATION_FAMILY_LABEL.get(target_declaration.family)
        if decl_kind is None:
            raise DanksV4AdapterError(
                "FOLLOW_TARGET_UNSUPPORTED",
                f"family {target_declaration.family} has no follow target",
            )
        current_kind = normalize_kind(decl_kind)
        current_rank = normalize_rank(declaration_context_rank(target_declaration))
        current_cards = [normalize_card(c) for c in wire_cards_to_labels(view.lead_action.cards)]
        current_size = len(current_cards)
        last_player_rel = (my_seat_wire - int(view.lead_action.player)) % 4

    first_finisher_rel = (
        -1
        if replay.first_finisher_wire is None
        else (my_seat_wire - int(replay.first_finisher_wire)) % 4
    )

    try:
        state_vec, history_mat = encode_public_state(
            my_seat_cw,
            level_label,
            hand_labels,
            public_counts_rel,
            played_rel_4x54,
            current_kind,
            current_rank,
            current_size,
            current_cards,
            last_player_rel,
            history_events,
            first_finisher_rel=first_finisher_rel,
        )
    except (ValueError, KeyError) as exc:
        raise DanksV4AdapterError("MODEL_INPUT_INVALID", str(exc)) from None

    raw_legal = legal_actions_raw(hand_labels, view.level, target_declaration)
    canonical_actions = deduplicate_legal_actions(hand_labels, level_label, raw_legal)
    if not canonical_actions:
        raise DanksV4AdapterError("MODEL_INPUT_UNSUPPORTED", "no canonical legal actions")

    try:
        action_mat = encode_actions_vectorized(
            hand_labels,
            level_label,
            canonical_actions,
            public_counts_rel,
            current_kind,
        )
    except (ValueError, KeyError) as exc:
        raise DanksV4AdapterError("MODEL_INPUT_INVALID", str(exc)) from None

    return PreparedV4Turn(
        state_vec=state_vec,
        history_mat=history_mat,
        canonical_actions=canonical_actions,
        action_mat=action_mat,
    )


__all__ = [
    "DanksV4AdapterError",
    "PreparedV4Turn",
    "VerifiedHistoryReplay",
    "WIRE_COMBO_TO_NAME",
    "WIRE_RANK_TO_LABEL",
    "danks_seat",
    "declaration_interpretations",
    "infer_v4_rank_wire",
    "is_red_wild_wire",
    "legal_actions_raw",
    "prepare_v4_turn",
    "validate_danks_history_provenance",
    "wire_cards_to_labels",
]
