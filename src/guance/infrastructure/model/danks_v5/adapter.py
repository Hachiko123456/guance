"""Wire-space adapter & zero-skew feature bridge for DanKS v5 (schema v3).

Translates Guance ``CanonicalPublicGameView.v1`` + ``DeclaredFacts.v2`` into exact
DanKS v5 clockwise inputs:
- Enforces the D04 provenance & per-trick actor-chain integrity check (shared with v4).
- Reflects counter-clockwise Guance wire seats into clockwise DanKS seats via
  ``danks_seat(s) = (-s) % 4`` (so relative offsets ``(0=self, 1=next_opp,
  2=partner, 3=prev_opp)`` match training bit-for-bit).
- Schema v3 critical contracts:
  1. Free lead (``view.free_lead`` or ``target_declaration is None``) passes
     ``current_kind = None`` (NEVER ``"Lead"``), ``current_rank = None``,
     ``current_size = 0``, ``current_cards = None``, ``last_player_rel = None``.
  2. Full public history is passed without pre-truncation to 64 steps so
     ``encode_public_state`` preserves the full 128-step history window and
     computes all Schema v3 persistent/tactical features plus ``first_finisher_rel``.
  3. ``encode_actions_vectorized`` receives ``last_player_rel=last_player_rel`` so
     Schema v3 tactical action extensions ``[135:143]`` match training bit-for-bit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from guance.contracts import CanonicalPublicGameView, DeclaredFacts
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
from ..danks_v4.adapter import (
    DanksV4AdapterError,
    WIRE_COMBO_TO_NAME,
    WIRE_RANK_TO_LABEL,
    VerifiedHistoryReplay,
    infer_v4_rank_wire,
    is_red_wild_wire,
    validate_danks_history_provenance,
)
from .vendor.canonical import CanonicalAction, deduplicate_legal_actions
from .vendor.features import PartnerHandObservation, encode_actions_vectorized, encode_public_state
from .vendor.schema import CARD_DIM, CARD_TO_IDX, normalize_card, normalize_kind, normalize_rank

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


class DanksV5AdapterError(ValueError):
    """Adapter/eligibility failure; carries a stable code."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


@dataclass(frozen=True)
class PreparedV5Turn:
    """Encoded tensors and lossless canonical actions ready for ONNX v5 forward."""

    state_vec: np.ndarray
    history_mat: np.ndarray
    canonical_actions: list[CanonicalAction]
    action_mat: np.ndarray


@dataclass(frozen=True)
class PreparedV5DualTurn:
    """Clockwise DanKS v5 turn inputs ready for dual-shared + Blade micro-rollout."""

    my_seat_cw: int
    first_seat_cw: int
    level_label: str
    hand_labels: list[str]
    public_counts_rel: list[int]
    played_rel_4x54: np.ndarray
    current_kind: str | None
    current_rank: str | None
    current_size: int
    current_cards: list[str] | None
    last_player_rel: int | None
    history_events: list[dict[str, Any]]
    first_finisher_rel: int
    canonical_actions: list[CanonicalAction]


def reflect_wire_seat_mults_to_cw(
    seat_double_mults_wire: Sequence[int] | None,
) -> tuple[int, int, int, int] | None:
    """Reflect Guance counter-clockwise wire seat multipliers ``(m0, m1, m2, m3)``
    into DanKS clockwise seat order ``cw[danks_seat(w)] = wire[w]`` -> ``(m0, m3, m2, m1)``.

    Fail-safe: returns ``None`` on missing or malformed input without raising.
    """
    if seat_double_mults_wire is None or isinstance(seat_double_mults_wire, (str, bytes)):
        return None
    try:
        if len(seat_double_mults_wire) != 4:
            return None
        vals: list[int] = []
        for item in seat_double_mults_wire:
            if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
                return None
            vals.append(int(item))
    except TypeError:
        return None
    cw = [0, 0, 0, 0]
    for w in range(4):
        cw[danks_seat(w)] = vals[w]
    return (cw[0], cw[1], cw[2], cw[3])


def partner_eval_wire_to_observation(wire: Any) -> PartnerHandObservation | None:
    """Safely convert ephemeral ``PartnerEvalObservationWire`` to ``PartnerHandObservation``.

    Never raises on malformed cards/metadata: returns ``None`` so the dual runtime falls
    back seamlessly to single-view ``u0080``.
    """
    if wire is None:
        return None
    try:
        raw_cards = getattr(wire, "cards", None)
        if raw_cards is None:
            return None
        cards_labels = [normalize_card(c) for c in wire_cards_to_labels(raw_cards)]
        wire_seat = int(getattr(wire, "seat"))
        phase = str(getattr(wire, "phase", ""))
        match_id = getattr(wire, "match_id", None)
        raw_level = getattr(wire, "level", None)
        level_label: str | None = None
        if raw_level is not None:
            level_label = wire_rank_to_engine_label(int(raw_level))
            if level_label is None:
                return None
        raw_rev = getattr(wire, "rev", None)
        raw_first_seat = getattr(wire, "first_seat", None)
        raw_deal_ts = getattr(wire, "deal_ts", None)
        return PartnerHandObservation.from_wire_eval_obs(
            cards_labels=cards_labels,
            wire_seat=wire_seat,
            phase=phase,
            match_id=str(match_id) if match_id is not None else None,
            level=level_label,
            rev=int(raw_rev) if raw_rev is not None else None,
            wire_first_seat=int(raw_first_seat) if raw_first_seat is not None else None,
            deal_ts=float(raw_deal_ts) if raw_deal_ts is not None else None,
        )
    except (DanksV3AdapterError, ValueError, TypeError, AttributeError):
        return None


def infer_v5_rank_wire(combo_type: int, cards: Sequence[int], level_int: int) -> str:
    """Infer DanKS v5 canonical comparison rank from wire combo_type + wire cards."""
    try:
        return infer_v4_rank_wire(combo_type, cards, level_int)
    except DanksV4AdapterError as exc:
        raise DanksV5AdapterError(exc.code, str(exc)) from None


def legal_actions_raw(
    hand_labels: Sequence[str],
    level: int,
    target_declaration: PublicDeclaration | None,
) -> list[list[Any]]:
    """Generate complete raw engine ``Moves.action_list`` for lead or follow."""
    level_label = wire_rank_to_engine_label(level)
    if level_label is None:
        raise DanksV5AdapterError("MODEL_INPUT_UNSUPPORTED", f"invalid level: {level!r}")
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
            raise DanksV5AdapterError(exc.code, str(exc)) from None
        moves.parse_second_action(eng_hand, hearts, level_label, [kind, rank, cards], None, None)
    if not moves.action_list:
        raise DanksV5AdapterError("MODEL_INPUT_UNSUPPORTED", "empty legal action list")
    return list(moves.action_list)


def prepare_v5_dual_turn(
    view: CanonicalPublicGameView,
    target_declaration: PublicDeclaration | None,
    declared_facts: DeclaredFacts,
    replay: VerifiedHistoryReplay,
) -> PreparedV5DualTurn:
    """Build exact DanKS v5 clockwise inputs for dual-shared + Blade micro-rollout."""
    try:
        hand_labels = [normalize_card(c) for c in wire_cards_to_labels(view.hand)]
    except (DanksV3AdapterError, ValueError) as exc:
        raise DanksV5AdapterError("MODEL_INPUT_INVALID", str(exc)) from None

    level_label = wire_rank_to_engine_label(view.level)
    if level_label is None:
        raise DanksV5AdapterError("MODEL_INPUT_UNSUPPORTED", f"invalid level: {view.level!r}")

    my_seat_wire = int(view.my_seat)
    my_seat_cw = danks_seat(my_seat_wire)
    first_seat_cw = danks_seat(int(view.first_seat))
    public_counts_rel = [int(view.remaining[(my_seat_wire - off) % 4]) for off in range(4)]

    # Accumulate physical played cards per actor-relative seat (0=self, 1=next, 2=partner, 3=prev).
    played_rel_4x54 = np.zeros((4, CARD_DIM), dtype=np.float32)
    declared_by_index: dict[int, PublicDeclaration] = {}
    for item in declared_facts.history_declarations:
        if item.status == "known" and item.declaration is not None:
            declared_by_index[int(item.index)] = item.declaration

    # Convert the ENTIRE public history without truncating to 64 steps so Schema v3 retains
    # all recent 128 events and computes full-game persistent/tactical features accurately.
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
            raise DanksV5AdapterError("MODEL_INPUT_INVALID", str(exc)) from None
        for card in card_labels:
            played_rel_4x54[rel_off, c2i[card]] += 1.0

        decl = declared_by_index.get(int(action.index))
        if decl is not None:
            kind_name = _DECLARATION_FAMILY_LABEL.get(decl.family)
            if kind_name is None:
                raise DanksV5AdapterError(
                    "MODEL_INPUT_UNSUPPORTED", f"unsupported declaration family: {decl.family!r}"
                )
            rank_name = normalize_rank(declaration_context_rank(decl))
        else:
            ctype = action.combo_type
            if ctype is None or int(ctype) not in WIRE_COMBO_TO_NAME:
                raise DanksV5AdapterError(
                    "MODEL_INPUT_UNSUPPORTED", f"unsupported wire combo_type: {ctype!r}"
                )
            kind_name = WIRE_COMBO_TO_NAME[int(ctype)]
            rank_name = normalize_rank(infer_v5_rank_wire(int(ctype), action.cards, view.level))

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

    # Schema v3 sentinel: free lead MUST use current_kind=None (NEVER "Lead").
    if view.free_lead or target_declaration is None:
        current_kind: str | None = None
        current_rank: str | None = None
        current_size = 0
        current_cards: list[str] | None = None
        last_player_rel: int | None = None
    else:
        if view.lead_action is None:
            raise DanksV5AdapterError("MODEL_INPUT_INVALID", "follow turn missing lead_action")
        decl_kind = _DECLARATION_FAMILY_LABEL.get(target_declaration.family)
        if decl_kind is None:
            raise DanksV5AdapterError(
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

    raw_legal = legal_actions_raw(hand_labels, view.level, target_declaration)
    canonical_actions = deduplicate_legal_actions(hand_labels, level_label, raw_legal)
    if not canonical_actions:
        raise DanksV5AdapterError("MODEL_INPUT_UNSUPPORTED", "no canonical legal actions")

    return PreparedV5DualTurn(
        my_seat_cw=my_seat_cw,
        first_seat_cw=first_seat_cw,
        level_label=level_label,
        hand_labels=hand_labels,
        public_counts_rel=public_counts_rel,
        played_rel_4x54=played_rel_4x54,
        current_kind=current_kind,
        current_rank=current_rank,
        current_size=current_size,
        current_cards=current_cards,
        last_player_rel=last_player_rel,
        history_events=history_events,
        first_finisher_rel=first_finisher_rel,
        canonical_actions=canonical_actions,
    )


def prepare_v5_turn(
    view: CanonicalPublicGameView,
    target_declaration: PublicDeclaration | None,
    declared_facts: DeclaredFacts,
    replay: VerifiedHistoryReplay,
) -> PreparedV5Turn:
    """Build exact DanKS v5 (schema v3) state, history, canonical actions, and action matrix."""
    dual = prepare_v5_dual_turn(view, target_declaration, declared_facts, replay)
    try:
        state_vec, history_mat = encode_public_state(
            dual.my_seat_cw,
            dual.level_label,
            dual.hand_labels,
            dual.public_counts_rel,
            dual.played_rel_4x54,
            dual.current_kind,
            dual.current_rank,
            dual.current_size,
            dual.current_cards,
            dual.last_player_rel,
            dual.history_events,
            first_finisher_rel=dual.first_finisher_rel,
        )
    except (ValueError, KeyError) as exc:
        raise DanksV5AdapterError("MODEL_INPUT_INVALID", str(exc)) from None

    try:
        action_mat = encode_actions_vectorized(
            dual.hand_labels,
            dual.level_label,
            dual.canonical_actions,
            dual.public_counts_rel,
            dual.current_kind,
            last_player_rel=dual.last_player_rel,
        )
    except (ValueError, KeyError) as exc:
        raise DanksV5AdapterError("MODEL_INPUT_INVALID", str(exc)) from None

    return PreparedV5Turn(
        state_vec=state_vec,
        history_mat=history_mat,
        canonical_actions=dual.canonical_actions,
        action_mat=action_mat,
    )


__all__ = [
    "DanksV5AdapterError",
    "PreparedV5DualTurn",
    "PreparedV5Turn",
    "VerifiedHistoryReplay",
    "WIRE_COMBO_TO_NAME",
    "WIRE_RANK_TO_LABEL",
    "danks_seat",
    "declaration_interpretations",
    "infer_v5_rank_wire",
    "is_red_wild_wire",
    "legal_actions_raw",
    "partner_eval_wire_to_observation",
    "prepare_v5_dual_turn",
    "prepare_v5_turn",
    "reflect_wire_seat_mults_to_cw",
    "validate_danks_history_provenance",
    "wire_cards_to_labels",
]
