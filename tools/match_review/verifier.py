"""Stage 2 deterministic verifier firewall for Model A / Model B suggested actions and claims.

100% deterministic, $0 LLM cost: intercepts hallucinated/illegal moves, wrong card ownership,
out-of-range step references, and computes exact min-turns / structure-break deltas BEFORE
any claim enters Model B cross-validation or final reports.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from .models import DIMENSIONS
from .rules import (
    BOMB_KINDS,
    detect_structure_break,
    enumerate_legal_actions,
    format_action_short,
    match_action_to_legal,
    min_turns_free_lead,
    remaining_hand_after,
)

_FENCE_BLOCK_RE = re.compile(r"```(?:jsonl|json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_llm_jsonl_text(raw_text: str, *, source_name: str = "input") -> list[dict[str, Any]]:
    """Parse strict JSONL replies, gracefully unwrapping optional Markdown code fences."""
    text = raw_text.strip()
    if not text:
        return []

    # Extract fenced code blocks if present; otherwise scan full text line by line.
    blocks = _FENCE_BLOCK_RE.findall(text)
    candidates = blocks if blocks else [text]

    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for block in candidates:
        for line_no, line in enumerate(block.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("//"):
                continue
            if not stripped.startswith("{"):
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"{source_name}:line {line_no}: {exc}")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{source_name}:line {line_no}: expected JSON object")
                continue
            records.append(obj)

    if not records and errors:
        raise ValueError("; ".join(errors[:5]))
    if errors:
        raise ValueError(f"partial JSON parse errors ({len(errors)}): " + "; ".join(errors[:3]))
    return records


def verify_action_suggestion(
    *,
    decision_row: Mapping[str, Any],
    timeline: Sequence[Mapping[str, Any]],
    raw_action: Any,
) -> dict[str, Any]:
    """Deterministically verify a suggested action dict `{kind, cards}` against the exact turn state."""
    if raw_action is None:
        return {
            "status": "VALID_NO_ALT",
            "reason": "no_alternative_proposed",
            "canonical_action": None,
        }
    if not isinstance(raw_action, Mapping):
        return {
            "status": "A_INVALID",
            "reason": "alternative_action_not_object",
            "canonical_action": None,
        }

    hand_before = list(decision_row["hand_before"])
    level_int = int(decision_row["level"])
    is_free = bool(decision_row["is_free_lead"])

    # Recover lead cards/combo_type from decision_row + timeline when following
    lead_cards_codes: list[int] | None = None
    lead_combo_type: int | None = None
    if not is_free:
        step = int(decision_row["step"])
        # Look backward in timeline for the active winning play before `step`
        for idx in range(step - 1, -1, -1):
            t_item = timeline[idx]
            if t_item.get("kind") == "play":
                lead_cards_codes = t_item.get("cards_codes")
                lead_combo_type = t_item.get("combo_type")
                break

    if not is_free and lead_cards_codes is None:
        # Fallback: rebuild legal check from hand + lead_cards labels if codes absent
        from guance.domain.cards import encode_card

        suit_map = {"S": 1, "H": 2, "C": 3, "D": 4}
        rank_map = {"A": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8, "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13}
        used: dict[str, int] = {}
        rebuilt: list[int] = []
        for lbl in decision_row.get("lead_cards") or ():
            c_idx = used.get(lbl, 0)
            used[lbl] = c_idx + 1
            if lbl == "BJ":
                rebuilt.append(0x0E | (0x100 if c_idx else 0))
            elif lbl == "RJ":
                rebuilt.append(0x0F | (0x100 if c_idx else 0))
            else:
                rebuilt.append(encode_card(suit_map[lbl[0]], rank_map[lbl[1]], c_idx))
        lead_cards_codes = rebuilt

    legal_ctx = enumerate_legal_actions(
        hand_before,
        level_int,
        lead_cards=None if is_free else lead_cards_codes,
        lead_combo_type=None if is_free else lead_combo_type,
    )

    matched, reason = match_action_to_legal(
        kind=raw_action.get("kind"),
        cards=raw_action.get("cards"),
        legal_actions=legal_ctx.actions,
        hand_labels=hand_before,
        level_int=level_int,
    )
    if matched is None:
        return {
            "status": "A_INVALID",
            "reason": reason,
            "canonical_action": None,
            "target_ambiguous": legal_ctx.target_ambiguous,
        }

    rem = remaining_hand_after(hand_before, matched.cards) if matched.kind != "PASS" else list(hand_before)
    alt_mt = min_turns_free_lead(rem, level_int)
    sb = detect_structure_break(hand_before, matched.kind, matched.cards, level_int)
    actual_mt = int(decision_row["min_turns_after"])

    return {
        "status": "VALID_LEGAL",
        "reason": reason,
        "target_ambiguous": legal_ctx.target_ambiguous,
        "canonical_action": {
            "kind": matched.kind,
            "rank": matched.rank,
            "cards": list(matched.cards),
            "display": format_action_short(matched),
            "is_bomb": matched.kind in BOMB_KINDS,
            "post_hand_size": len(rem),
            "post_min_turns": alt_mt,
            "delta_min_turns_vs_actual": alt_mt - actual_mt,
            "is_one_turn_finish": len(rem) == 0 and matched.kind != "PASS",
            "breaks_natural_bomb": sb["broke_natural_bomb"],
            "breaks_natural_sflush": sb["broke_natural_sflush"],
        },
    }


def verify_a_claim(
    claim: Mapping[str, Any],
    *,
    expected_batch_id: str,
    decision_index: Mapping[tuple[str, int], Mapping[str, Any]],
    timelines_by_game: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Run complete Stage 2 deterministic verification on a single Model A claim."""
    cid = str(claim.get("claim_id") or "").strip()
    batch_id = str(claim.get("batch_id") or "").strip()
    game_uid = str(claim.get("game_uid") or "").strip()
    step = claim.get("step")
    dim = str(claim.get("dimension") or "").strip().upper()
    verdict = str(claim.get("verdict") or "mistake").strip().lower()
    severity = str(claim.get("severity") or "medium").strip().lower()

    errors: list[str] = []
    if not cid:
        errors.append("missing_claim_id")
    if batch_id != expected_batch_id:
        errors.append(f"batch_id_mismatch:{batch_id!r}!={expected_batch_id!r}")
    if dim not in DIMENSIONS:
        errors.append(f"unknown_dimension:{dim!r}")
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        errors.append(f"invalid_step:{step!r}")
    if severity not in ("high", "medium", "low", "positive"):
        errors.append(f"invalid_severity:{severity!r}")
    if verdict not in ("mistake", "suboptimal", "good_play", "lucky_escape", "normal"):
        errors.append(f"invalid_verdict:{verdict!r}")

    dec_row = decision_index.get((game_uid, int(step))) if (isinstance(step, int) and not isinstance(step, bool)) else None
    if dec_row is None:
        errors.append("step_not_found_in_own_decisions")

    if errors:
        return {
            **dict(claim),
            "claim_id": cid or f"invalid_{game_uid}_{step}",
            "verification_status": "A_INVALID",
            "verification_reasons": errors,
            "verified_alternative": None,
        }

    assert dec_row is not None
    # Check if alternative duplicates actual play when claiming a mistake
    raw_alt = claim.get("alternative_action")
    action_check = verify_action_suggestion(
        decision_row=dec_row,
        timeline=timelines_by_game.get(game_uid, ()),
        raw_action=raw_alt,
    )
    if action_check["status"] == "A_INVALID":
        return {
            **dict(claim),
            "dimension": dim,
            "severity": severity,
            "verdict": verdict,
            "verification_status": "A_INVALID",
            "verification_reasons": [action_check["reason"]],
            "verified_alternative": None,
        }

    verified_alt = action_check["canonical_action"]
    if verified_alt is not None and verdict in ("mistake", "suboptimal"):
        if (
            verified_alt["kind"] == dec_row["actual_kind"]
            and sorted(verified_alt["cards"]) == sorted(dec_row["actual_cards"])
        ):
            return {
                **dict(claim),
                "dimension": dim,
                "severity": severity,
                "verdict": verdict,
                "verification_status": "A_INVALID",
                "verification_reasons": ["alternative_identical_to_actual_play"],
                "verified_alternative": verified_alt,
            }

    return {
        **dict(claim),
        "dimension": dim,
        "severity": severity,
        "verdict": verdict,
        "verification_status": action_check["status"],
        "verification_reasons": [action_check["reason"]],
        "verified_alternative": verified_alt,
        "decision_quadrant": dec_row["quadrant"],
        "decision_execution_status": dec_row["execution_status"],
        "decision_partner_obs_mode": dec_row["partner_obs_mode"],
        "decision_l1_flags": list(dec_row["l1_flags"]),
    }
