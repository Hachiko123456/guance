"""Step-by-step replay reconstruction, exact decision alignment, and L1 deterministic D01-D14 analyzer."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import csv
from dataclasses import dataclass, field
import io
from typing import Any

from .models import danks_421_utility, wilson_ci
from .reader import LoadedReplay
from .rules import (
    BOMB_KINDS,
    CanonicalAction,
    WIRE_COMBO_TO_KIND,
    action_strength_key,
    analyze_hand_structures,
    can_beat_target,
    classify_wild_usage,
    codes_to_canonical_labels,
    detect_structure_break,
    enumerate_legal_actions,
    format_action_short,
    level_int_to_label,
    match_action_to_legal,
    min_turns_free_lead,
    normalize_kind,
    normalize_rank,
    remaining_hand_after,
    resolve_wire_follow_targets,
)


_HEALTHY_PARTNER_REASONS: frozenset[str] = frozenset({"ok", "partner_finished", "reconciled_ok"})
_SOLO_OR_ABSENT_PARTNER_REASONS: frozenset[str] = frozenset({"", "missing", "disabled", "none", "solo", "not_paired"})


def classify_partner_obs_mode(
    dec_meta: Mapping[str, Any] | None,
    *,
    game_is_paired: bool = False,
) -> tuple[str, bool]:
    """Classify partner observation sync status using ``vendor/features.py`` semantics.

    In ``features.py::validate_partner_hand_snapshot``, ``use_shared_model=True`` with
    ``partner_reason in ("ok", "partner_finished")`` and ``partner_reconciled=False``
    indicates exact zero-lag alignment (no suffix reconciliation needed) — strictly
    healthy (``shared_active``), NOT an unreconciled sync error.

    Returns ``(partner_obs_mode, is_sync_failure)``.
    """
    if not dec_meta or "use_shared_model" not in dec_meta:
        return ("unknown", False)

    use_shared = bool(dec_meta.get("use_shared_model"))
    raw_reason = dec_meta.get("partner_reason")
    reason = str(raw_reason).strip().lower() if raw_reason is not None else ""

    if use_shared:
        if reason in _HEALTHY_PARTNER_REASONS or reason == "":
            return ("shared_active", False)
        return ("shared_unreconciled", True)

    # use_shared_model is False: flag D12 only on explicit alignment/degradation failure
    # or when a paired/synced game unexpectedly drops back to single-view.
    if reason and reason not in _SOLO_OR_ABSENT_PARTNER_REASONS and reason not in _HEALTHY_PARTNER_REASONS:
        return ("shared_unreconciled", True)
    if game_is_paired:
        return ("shared_unreconciled", True)
    return ("single_view", False)


def _seat_rel_name(my_seat: int, seat: int) -> str:
    if seat == my_seat:
        return "self"
    if seat == (my_seat + 2) % 4:
        return "partner"
    if seat == (my_seat - 1) % 4:
        return "next_opp"
    if seat == (my_seat + 1) % 4:
        return "prev_opp"
    return "unknown"


def _classify_quadrant(
    my_seat: int,
    partner_seat: int,
    remaining: Sequence[int],
    finish_order: Sequence[int],
) -> str:
    opp_seats = [s for s in range(4) if s not in (my_seat, partner_seat)]
    alive_opps = sum(1 for s in opp_seats if remaining[s] > 0)
    if alive_opps <= 1:
        return "Q4_ENDGAME_3P_1V1"
    if not finish_order:
        return "Q1_FIRST_RACE"
    first_fin = finish_order[0]
    if first_fin in (my_seat, partner_seat):
        return "Q2_DOUBLE_UP"
    return "Q3_PREVENT_DOUBLE_DOWN"


def _opening_tier(init_min_turns: int, init_bombs: int, init_controls: int) -> str:
    # Calibrated for 27-card Guandan opening hands (typical: ~8 turns, ~1 bomb, ~3 controls -> ~ -2.1)
    score = init_bombs * 2.5 + init_controls * 0.6 - init_min_turns * 0.8
    if score >= -0.3:
        return "strong"
    if score <= -3.2:
        return "weak"
    return "medium"


def _align_decisions(
    own_turn_steps: Sequence[dict[str, Any]],
    raw_decisions: Sequence[Mapping[str, Any]],
) -> dict[int, tuple[Mapping[str, Any], str]]:
    """Map action_idx -> (decision_dict, alignment_method) without hardcoded offsets."""
    aligned: dict[int, tuple[Mapping[str, Any], str]] = {}
    used_dec_indices: set[int] = set()
    decs = [d for d in raw_decisions if isinstance(d, Mapping)]

    # Pass 1: exact M0 `pre_history_len` match
    by_pre_len: dict[int, list[int]] = defaultdict(list)
    for di, d in enumerate(decs):
        phl = d.get("pre_history_len")
        if isinstance(phl, int) and not isinstance(phl, bool) and phl >= 0:
            by_pre_len[phl].append(di)

    for step in own_turn_steps:
        aidx = step["action_idx"]
        cand_dis = by_pre_len.get(aidx)
        if cand_dis:
            # Prefer latest ready decision at the same pre_history_len
            chosen_di = cand_dis[-1]
            aligned[aidx] = (decs[chosen_di], "exact_pre_history_len")
            used_dec_indices.add(chosen_di)

    # Pass 2: monotonic fallback match for historical replays lacking `pre_history_len`
    cursor = 0
    for step in own_turn_steps:
        aidx = step["action_idx"]
        if aidx in aligned:
            continue
        hand_set = set(step["hand_codes"])
        trick = step["trick"]
        hand_size = len(step["hand_codes"])
        is_free = step["is_free_lead"]

        best_di: int | None = None
        for di in range(cursor, len(decs)):
            if di in used_dec_indices:
                continue
            d = decs[di]
            if d.get("pre_history_len") is not None:
                continue
            d_hs = d.get("hand_size")
            if isinstance(d_hs, int) and d_hs > 0 and d_hs != hand_size:
                if d_hs < hand_size:
                    break
                continue
            d_trick = d.get("trick")
            if isinstance(d_trick, int) and trick is not None and abs(d_trick - trick) > 1:
                continue
            d_free = d.get("is_free_lead")
            if isinstance(d_free, bool) and d_free != is_free:
                continue
            top1_cards = d.get("top1_cards") or []
            if isinstance(top1_cards, list) and top1_cards:
                if not set(int(c) for c in top1_cards if isinstance(c, int)).issubset(hand_set):
                    continue
            best_di = di
            break

        if best_di is not None:
            aligned[aidx] = (decs[best_di], "matched_heuristic")
            used_dec_indices.add(best_di)
            cursor = best_di + 1

    return aligned


def _build_representative_candidates(
    *,
    actual_action: CanonicalAction | None,
    legal_actions: Sequence[CanonicalAction],
    hand_before: Sequence[str],
    level_int: int,
    level_lbl: str,
    decision_record: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Build compact deduplicated representative legal candidates for Model A & B comparison."""
    reps: list[tuple[str, CanonicalAction, dict[str, Any]]] = []
    seen_sigs: set[tuple[str, tuple[str, ...]]] = set()

    def _sig(act: CanonicalAction) -> tuple[str, tuple[str, ...]]:
        return (act.kind, tuple(sorted(act.cards)))

    def _add(role: str, act: CanonicalAction | None) -> None:
        if act is None:
            return
        s = _sig(act)
        if s in seen_sigs:
            # Record alias tag on existing candidate
            for existing_role, existing_act, meta in reps:
                if _sig(existing_act) == s and role not in meta["roles"]:
                    meta["roles"].append(role)
            return
        seen_sigs.add(s)
        rem = remaining_hand_after(hand_before, act.cards) if act.kind != "PASS" else list(hand_before)
        post_mt = min_turns_free_lead(rem, level_int)
        sb = detect_structure_break(hand_before, act.kind, act.cards, level_int)
        reps.append((
            role,
            act,
            {
                "roles": [role],
                "kind": act.kind,
                "rank": act.rank,
                "cards": list(act.cards),
                "display": format_action_short(act),
                "post_hand_size": len(rem),
                "post_min_turns": post_mt,
                "is_bomb": act.kind in BOMB_KINDS,
                "breaks_natural_bomb": sb["broke_natural_bomb"],
                "breaks_natural_sflush": sb["broke_natural_sflush"],
            },
        ))

    _add("actual", actual_action)

    # Model top1 & top2 from telemetry if present
    if isinstance(decision_record, Mapping):
        cands = decision_record.get("candidates")
        if isinstance(cands, list):
            for ci, c_item in enumerate(cands[:2], start=1):
                if not isinstance(c_item, Mapping):
                    continue
                c_cards_raw = c_item.get("cards")
                c_codes = (
                    [int(c) for c in c_cards_raw if isinstance(c, int) and not isinstance(c, bool)]
                    if isinstance(c_cards_raw, list)
                    else []
                )
                c_labels = codes_to_canonical_labels(c_codes) if c_codes else list(c_item.get("labels") or [])
                c_kind = c_item.get("kind")
                matched, _ = match_action_to_legal(
                    kind=str(c_kind) if c_kind else None,
                    cards=list(c_labels),
                    legal_actions=legal_actions,
                    hand_labels=hand_before,
                    level_int=level_int,
                )
                if matched is not None:
                    _add(f"model_top{ci}", matched)

    non_pass = [a for a in legal_actions if a.kind != "PASS"]
    non_bomb = [a for a in non_pass if a.kind not in BOMB_KINDS]
    bombs = [a for a in non_pass if a.kind in BOMB_KINDS]
    pass_act = next((a for a in legal_actions if a.kind == "PASS"), None)

    if pass_act is not None:
        _add("pass", pass_act)

    # One-turn finish if available
    fin = next((a for a in non_pass if len(a.cards) == len(hand_before)), None)
    if fin is not None:
        _add("one_turn_finish", fin)

    # Cheapest non-bomb beat / lead
    if non_bomb:
        min_nb = min(non_bomb, key=lambda a: (action_strength_key(a, level_lbl), len(a.cards)))
        _add("min_non_bomb", min_nb)
        # Compact play reducing min_turns most (bounded scan over distinct lengths/kinds for speed)
        scored_pool = non_bomb[:40]
        if len(non_bomb) > 40:
            # Prioritize longer combos (straights, full houses, serials) as structural candidates
            by_len = sorted(non_bomb, key=lambda a: (-len(a.cards), action_strength_key(a, level_lbl)))
            scored_pool = by_len[:30] + [min_nb]
        best_mt_act = min(
            scored_pool,
            key=lambda a: (
                min_turns_free_lead(remaining_hand_after(hand_before, a.cards), level_int),
                detect_structure_break(hand_before, a.kind, a.cards, level_int)["broke_natural_bomb"],
                action_strength_key(a, level_lbl),
            ),
        )
        _add("min_turns_rep", best_mt_act)

    # Cheapest bomb & strongest bomb if bombs available
    if bombs:
        min_bomb = min(bombs, key=lambda a: action_strength_key(a, level_lbl))
        _add("min_bomb", min_bomb)

    # Keep-bomb non-breaking representative if actual broke a natural bomb or straight flush
    if actual_action is not None:
        actual_sb = detect_structure_break(hand_before, actual_action.kind, actual_action.cards, level_int)
        if actual_sb["broke_natural_bomb"] or actual_sb["broke_natural_sflush"]:
            for cand in non_bomb[:30]:
                csb = detect_structure_break(hand_before, cand.kind, cand.cards, level_int)
                if not csb["broke_natural_bomb"] and not csb["broke_natural_sflush"]:
                    _add("keep_structure_rep", cand)
                    break

    return [meta for _, _, meta in reps[:8]]


@dataclass
class GameAnalysis:
    game_summary: dict[str, Any]
    timeline: list[dict[str, Any]]
    decisions: list[dict[str, Any]]
    anomalies: list[dict[str, Any]] = field(default_factory=list)


def analyze_game(loaded: LoadedReplay) -> GameAnalysis:
    """Perform complete deterministic step-by-step L1 analysis for one Guance replay."""
    doc = loaded.doc
    my_seat = int(doc["my_seat"])
    partner_seat = (my_seat + 2) % 4
    next_opp_seat = (my_seat - 1) % 4
    prev_opp_seat = (my_seat + 1) % 4
    level_int = int(doc["level"])
    level_lbl = level_int_to_label(level_int)
    init_hand_codes = list(doc["my_initial_hand"])
    init_hand_labels = codes_to_canonical_labels(init_hand_codes)

    init_struct = analyze_hand_structures(init_hand_labels, level_int)
    init_min_turns = min_turns_free_lead(init_hand_labels, level_int)
    init_bombs_count = len(init_struct.natural_bombs) + (1 if init_struct.has_four_kings else 0) + len(init_struct.natural_straight_flushes)
    opening_tier = _opening_tier(init_min_turns, init_bombs_count, init_struct.control_count)

    actions = list(doc.get("actions") or ())
    raw_decisions = list(doc.get("decisions") or ())

    # First lightweight pass: build pre-action states for own turns to align decisions cleanly
    hand_codes_cur = list(init_hand_codes)
    remaining = [27, 27, 27, 27]
    finish_order: list[int] = []
    lead_player: int | None = None
    lead_cards: list[int] = []
    lead_combo_type: int | None = None
    lead_action_idx: int | None = None
    prev_trick: int | None = None

    # Public counters for D11
    played_bj = 0
    played_rj = 0
    played_level_non_wild = 0
    played_wild = 0
    w_lbl = init_struct.wild_label

    pre_step_snapshots: list[dict[str, Any]] = []
    own_step_metas: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []

    for aidx, act in enumerate(actions):
        player = int(act.get("player", -1))
        kind_raw = str(act.get("kind") or "").lower()
        cards_codes = [int(c) for c in (act.get("cards") or ()) if isinstance(c, int)]
        cards_labels = codes_to_canonical_labels(cards_codes) if cards_codes else []
        combo_type = act.get("combo_type")
        trick = act.get("trick")
        is_hosted = bool(act.get("is_hosted", False))

        # Determine free_lead before this action
        is_free_lead = (
            aidx == 0
            or act.get("is_free_lead") is True
            or (trick is not None and prev_trick is not None and trick != prev_trick)
            or (lead_player is None)
            or (lead_player == player and kind_raw == "play")
        )
        if is_free_lead:
            cur_lead_player: int | None = None
            cur_lead_cards: list[int] = []
            cur_lead_combo: int | None = None
            cur_lead_idx: int | None = None
        else:
            cur_lead_player = lead_player
            cur_lead_cards = list(lead_cards)
            cur_lead_combo = lead_combo_type
            cur_lead_idx = lead_action_idx

        quadrant = _classify_quadrant(my_seat, partner_seat, remaining, finish_order)
        snap = {
            "action_idx": aidx,
            "player": player,
            "rel_seat": _seat_rel_name(my_seat, player),
            "kind_raw": kind_raw,
            "cards_codes": cards_codes,
            "cards_labels": cards_labels,
            "combo_type": combo_type,
            "trick": trick,
            "is_hosted": is_hosted,
            "is_free_lead": is_free_lead,
            "lead_player": cur_lead_player,
            "lead_rel_seat": _seat_rel_name(my_seat, cur_lead_player) if cur_lead_player is not None else None,
            "lead_cards_codes": cur_lead_cards,
            "lead_cards_labels": codes_to_canonical_labels(cur_lead_cards) if cur_lead_cards else [],
            "lead_combo_type": cur_lead_combo,
            "lead_action_idx": cur_lead_idx,
            "remaining_before": list(remaining),
            "finish_order_before": list(finish_order),
            "quadrant": quadrant,
            "hand_codes": list(hand_codes_cur),
            "hand_labels": codes_to_canonical_labels(hand_codes_cur),
            "public_jokers_played_before": [played_bj, played_rj],
            "public_level_played_before": [played_level_non_wild, played_wild],
        }
        pre_step_snapshots.append(snap)
        if player == my_seat:
            own_step_metas.append(snap)

        # Mutate table state
        if kind_raw == "play":
            if player in range(4):
                remaining[player] = max(0, remaining[player] - len(cards_codes))
                if remaining[player] == 0 and player not in finish_order:
                    finish_order.append(player)
            if player == my_seat:
                for c in cards_codes:
                    if c in hand_codes_cur:
                        hand_codes_cur.remove(c)
                    else:
                        anomalies.append({
                            "game_uid": loaded.game_uid,
                            "action_idx": aidx,
                            "reason": f"played_card_not_in_hand:{c}",
                        })
            for lbl in cards_labels:
                if lbl == "BJ":
                    played_bj += 1
                elif lbl == "RJ":
                    played_rj += 1
                elif lbl == w_lbl:
                    played_wild += 1
                elif lbl[1:] == level_lbl:
                    played_level_non_wild += 1
            lead_player = player
            lead_cards = list(cards_codes)
            lead_combo_type = combo_type
            lead_action_idx = aidx

        prev_trick = trick
        timeline.append({
            "step": aidx,
            "trick": trick,
            "seat": player,
            "rel": _seat_rel_name(my_seat, player),
            "kind": kind_raw,
            "combo": WIRE_COMBO_TO_KIND.get(int(combo_type), kind_raw) if combo_type is not None else ("PASS" if kind_raw == "pass" else "Play"),
            "combo_type": combo_type,
            "cards": cards_labels,
            "cards_codes": cards_codes,
            "free_lead": is_free_lead,
            "hosted": is_hosted,
            "rem_after": list(remaining),
        })

    # Align decisions to own turns
    aligned_decisions = _align_decisions(own_step_metas, raw_decisions)
    double_reason_pre = str((doc.get("double") or {}).get("reason") or "")
    game_is_paired = bool(
        double_reason_pre.startswith("dual_team")
        or any(
            isinstance(d, Mapping)
            and isinstance(d.get("decision_meta"), Mapping)
            and bool((d.get("decision_meta") or {}).get("use_shared_model"))
            for d in raw_decisions
        )
    )

    # Evaluate each own decision in full detail
    decision_rows: list[dict[str, Any]] = []
    first_own_action_seen = False
    first_own_lead_seen = False
    partner_obs_modes_seen: set[str] = set()
    my_bombs_used = 0
    my_wild_tiers: Counter[str] = Counter()
    my_hosted_count = 0
    advice_missing_count = 0
    advice_deviated_count = 0
    blade_triggered_count = 0
    blade_overridden_count = 0
    blade_fuse_count = 0

    for own_pos, snap in enumerate(own_step_metas):
        aidx = snap["action_idx"]
        hand_before = snap["hand_labels"]
        is_free = snap["is_free_lead"]
        quadrant = snap["quadrant"]
        rem_before = snap["remaining_before"]

        legal_ctx = enumerate_legal_actions(
            hand_before,
            level_int,
            lead_cards=None if is_free else snap["lead_cards_codes"],
            lead_combo_type=None if is_free else snap["lead_combo_type"],
        )
        legal_actions = legal_ctx.actions
        n_legal = len(legal_actions)
        is_forced = n_legal <= 1
        is_pass_only = n_legal == 1 and legal_actions[0].kind == "PASS"

        # Resolve observed action against legal set
        obs_kind_hint = "PASS" if snap["kind_raw"] == "pass" else WIRE_COMBO_TO_KIND.get(int(snap["combo_type"])) if snap["combo_type"] is not None else None
        actual_action, actual_match_reason = match_action_to_legal(
            kind=obs_kind_hint,
            cards=snap["cards_labels"],
            legal_actions=legal_actions,
            hand_labels=hand_before,
            level_int=level_int,
        )
        actual_kind = actual_action.kind if actual_action is not None else (obs_kind_hint or ("PASS" if snap["kind_raw"] == "pass" else "Play"))
        actual_cards = list(actual_action.cards) if actual_action is not None else list(snap["cards_labels"])

        non_pass_legal = [a for a in legal_actions if a.kind != "PASS"]
        normal_legal = [a for a in non_pass_legal if a.kind not in BOMB_KINDS]
        bomb_legal = [a for a in non_pass_legal if a.kind in BOMB_KINDS]
        has_normal_beat = bool(normal_legal)
        has_bomb_beat = bool(bomb_legal)

        if is_free:
            option_class = "free_lead"
        elif not non_pass_legal:
            option_class = "no_beat"
        elif has_normal_beat and has_bomb_beat:
            option_class = "both_normal_and_bomb"
        elif has_normal_beat:
            option_class = "normal_only"
        else:
            option_class = "bomb_only"

        # Alignment & inference layer metadata (D12)
        dec_pair = aligned_decisions.get(aidx)
        dec_rec = dec_pair[0] if dec_pair is not None else None
        align_method = dec_pair[1] if dec_pair is not None else "unmatched"
        dec_meta = dict(dec_rec.get("decision_meta") or {}) if isinstance(dec_rec, Mapping) else {}

        advice_status = str(dec_rec.get("advice_status") or "missing") if isinstance(dec_rec, Mapping) else "missing"
        defer_code = str(dec_rec.get("defer_code") or "") if isinstance(dec_rec, Mapping) else ""
        top1_gap = dec_rec.get("top1_top2_gap") if isinstance(dec_rec, Mapping) else None
        top1_labels = list(dec_rec.get("top1_labels") or []) if isinstance(dec_rec, Mapping) else []
        top1_cards_raw = dec_rec.get("top1_cards") if isinstance(dec_rec, Mapping) else None
        top1_codes = (
            [int(c) for c in top1_cards_raw if isinstance(c, int) and not isinstance(c, bool)]
            if isinstance(top1_cards_raw, list)
            else []
        )
        top1_kind_rec = str(dec_rec.get("top1_kind") or "") if isinstance(dec_rec, Mapping) else ""

        top1_matched_actual: bool | None = None
        if dec_rec is not None and advice_status == "ready":
            top1_eval_labels = codes_to_canonical_labels(top1_codes) if top1_codes else top1_labels
            t1_act, _ = match_action_to_legal(
                kind=top1_kind_rec or None,
                cards=top1_eval_labels,
                legal_actions=legal_actions,
                hand_labels=hand_before,
                level_int=level_int,
            )
            if t1_act is not None and actual_action is not None:
                top1_matched_actual = (t1_act.kind == actual_action.kind and Counter(t1_act.cards) == Counter(actual_action.cards))
            else:
                top1_matched_actual = (Counter(top1_eval_labels) == Counter(snap["cards_labels"]))

        if snap["is_hosted"]:
            exec_status = "hosted"
            my_hosted_count += 1
        elif dec_rec is None:
            exec_status = "no_advice"
            advice_missing_count += 1
        elif advice_status != "ready":
            exec_status = f"advice_{advice_status}"
        elif top1_matched_actual is False:
            exec_status = "deviated_from_top1"
            advice_deviated_count += 1
        else:
            exec_status = "matched_top1"

        # Inference route / partner observation transparency
        partner_obs_mode, partner_sync_failed = classify_partner_obs_mode(
            dec_meta,
            game_is_paired=game_is_paired,
        )
        partner_obs_modes_seen.add(partner_obs_mode)

        if dec_meta.get("blade_triggered"):
            blade_triggered_count += 1
        if dec_meta.get("blade_overridden"):
            blade_overridden_count += 1
        if dec_meta.get("fuse_tripped"):
            blade_fuse_count += 1

        # Hand structure & min-turns delta
        mt_before = min_turns_free_lead(hand_before, level_int)
        rem_after_hand = remaining_hand_after(hand_before, actual_cards) if actual_kind != "PASS" else list(hand_before)
        mt_after = min_turns_free_lead(rem_after_hand, level_int)
        delta_mt = mt_after - mt_before

        struct_before = analyze_hand_structures(hand_before, level_int)
        sb = detect_structure_break(hand_before, actual_kind, actual_cards, level_int)
        wild_info = classify_wild_usage(actual_kind, actual_cards, hand_before, level_int, legal_actions)
        if wild_info["wild_tier"]:
            my_wild_tiers[wild_info["wild_tier"]] += 1

        used_bomb = actual_kind in BOMB_KINDS
        if used_bomb:
            my_bombs_used += 1

        # Post-hoc consequence tracing (kept strictly separate from pre-decision view!)
        next_non_pass = None
        for fut_idx in range(aidx + 1, len(pre_step_snapshots)):
            f = pre_step_snapshots[fut_idx]
            if f["kind_raw"] == "play":
                next_non_pass = f
                break

        bomb_regained_lead: bool | None = None
        bomb_counter_bombed: bool | None = None
        if used_bomb:
            if not rem_after_hand:
                bomb_regained_lead = True
                bomb_counter_bombed = False
            elif next_non_pass is not None:
                if next_non_pass["player"] == my_seat and next_non_pass["is_free_lead"]:
                    bomb_regained_lead = True
                    bomb_counter_bombed = False
                elif next_non_pass["player"] not in (my_seat, partner_seat) and not next_non_pass["is_free_lead"]:
                    bomb_regained_lead = False
                    bomb_counter_bombed = True
                else:
                    bomb_regained_lead = False
                    bomb_counter_bombed = False

        # D02: Free-lead feeding short opponent (1..5 cards) same card count
        opp_next_rem = rem_before[next_opp_seat]
        opp_prev_rem = rem_before[prev_opp_seat]
        min_alive_opp_rem = min([c for c in (opp_next_rem, opp_prev_rem) if c > 0] or [99])
        fed_opp_exact_count: int | None = None
        if is_free and actual_kind != "PASS":
            play_len = len(actual_cards)
            if 1 <= play_len <= 5 and (opp_next_rem == play_len or opp_prev_rem == play_len):
                fed_opp_exact_count = play_len

        # D07: Level & Joker control usage
        played_jokers = [c for c in actual_cards if c in ("BJ", "RJ")]
        played_non_wild_levels = [c for c in actual_cards if c not in ("BJ", "RJ", w_lbl) and c[1:] == level_lbl]
        split_king_pair = (
            actual_kind == "Single"
            and (
                (actual_cards == ["RJ"] and struct_before.joker_counts[1] == 2)
                or (actual_cards == ["BJ"] and struct_before.joker_counts[0] == 2)
            )
            and len(rem_after_hand) > 0
        )
        early_control_dump = (
            bool(played_jokers or played_non_wild_levels)
            and actual_kind in ("Single", "Pair")
            and min_alive_opp_rem >= 10
            and len(hand_before) >= 14
            and not is_free
        )

        # D08: Anti-runaway (opponent currently leading and active)
        lead_is_active_opp = (
            not is_free
            and snap["lead_player"] is not None
            and snap["lead_player"] not in (my_seat, partner_seat)
            and rem_before[snap["lead_player"]] > 0
        )
        opp_lead_rem = rem_before[snap["lead_player"]] if lead_is_active_opp else None
        opp_lead_bucket: str | None = None
        if opp_lead_rem is not None:
            opp_lead_bucket = str(opp_lead_rem) if opp_lead_rem <= 6 else "7+"

        opp_le5_pass_with_bomb = bool(
            lead_is_active_opp and opp_lead_rem is not None and opp_lead_rem <= 5
            and actual_kind == "PASS" and has_bomb_beat
        )
        opp_le5_pass_with_normal = bool(
            lead_is_active_opp and opp_lead_rem is not None and opp_lead_rem <= 5
            and actual_kind == "PASS" and has_normal_beat
        )

        # Post-hoc D08: did the leading opponent regain lead and immediately finish?
        pass_after_outcome: str | None = None
        opp_immediately_finished = False
        post_hoc_tail_blockable: bool | None = None
        if lead_is_active_opp and actual_kind == "PASS" and next_non_pass is not None:
            np_seat = next_non_pass["player"]
            if np_seat == partner_seat:
                pass_after_outcome = "partner_beat"
            elif np_seat == snap["lead_player"]:
                rem_after_np = next_non_pass["remaining_before"][np_seat] - len(next_non_pass["cards_codes"])
                if rem_after_np == 0:
                    pass_after_outcome = "same_opp_immediate_finish"
                    opp_immediately_finished = True
                    # Check if we had ANY legal action beating the lead that their finishing play couldn't beat
                    tail_targets, _ = resolve_wire_follow_targets(
                        next_non_pass["cards_codes"],
                        next_non_pass.get("combo_type"),
                        level_int,
                    )
                    if tail_targets:
                        tk_raw, tr_raw, tc_raw = tail_targets[0]
                        is_fk = (tk_raw == "Bomb" and tr_raw == "R" and len(tc_raw) == 4)
                        tk = "FourKings" if is_fk else normalize_kind(tk_raw)
                        tr = normalize_rank(tr_raw)
                        # Strictly: could opponent's actual finishing play `tail` beat our `cand`?
                        # If NOT, `cand` blocks their finishing play!
                        blockers = [
                            a for a in non_pass_legal
                            if not can_beat_target(
                                CanonicalAction(
                                    canonical_idx=-1,
                                    engine_index=-1,
                                    kind=tk,
                                    rank=tr,
                                    cards=tuple(next_non_pass["cards_labels"]),
                                    key="",
                                ),
                                a.kind,
                                a.rank,
                                len(a.cards),
                                level_int,
                            )
                        ]
                        post_hoc_tail_blockable = bool(blockers)
                else:
                    pass_after_outcome = "same_opp_regained_lead"
            else:
                pass_after_outcome = "other_opp_beat"

        # D09: Team play
        lead_is_partner = (not is_free and snap["lead_player"] == partner_seat)
        overtook_partner_lead = bool(lead_is_partner and actual_kind != "PASS")
        partner_rem = rem_before[partner_seat]
        partner_le5_context = (0 < partner_rem <= 5)

        # D10: Sprint / 1-turn finish
        can_one_turn_finish = any(len(a.cards) == len(hand_before) for a in non_pass_legal)
        missed_one_turn_finish = bool(can_one_turn_finish and len(actual_cards) != len(hand_before))

        # D11: Public info context
        jokers_exhausted = (snap["public_jokers_played_before"][0] >= 2 and snap["public_jokers_played_before"][1] >= 2)
        rj_exhausted = (snap["public_jokers_played_before"][1] >= 2)
        all_non_wild_levels_seen = (
            snap["public_level_played_before"][0] + struct_before.non_wild_level_count >= 6
        )

        # Collect L1 triggered dimension codes & hard flags
        flags: list[str] = []
        dims: list[str] = []

        if not first_own_action_seen or (is_free and not first_own_lead_seen):
            dims.append("D01")
        if is_free:
            dims.append("D02")
            if fed_opp_exact_count is not None:
                flags.append(f"D02_fed_opp_exact_{fed_opp_exact_count}")
            if delta_mt > 0:
                flags.append("D02_lead_worsened_min_turns")
        else:
            dims.append("D03")
            if actual_kind == "PASS" and has_normal_beat and not lead_is_partner:
                flags.append("D03_pass_with_normal_beat")

        if has_bomb_beat or used_bomb:
            dims.append("D04")
            if used_bomb:
                flags.append(f"D04_used_{actual_kind.lower()}")
                if bomb_counter_bombed:
                    flags.append("D04_bomb_counter_bombed")

        if sb["broke_natural_bomb"]:
            dims.append("D05")
            flags.append("D05_broke_natural_bomb_kept_4" if sb["broke_natural_bomb_kept_4"] else "D05_broke_natural_bomb")
        if sb["broke_four_kings"]:
            dims.append("D05")
            flags.append("D05_broke_four_kings")
        if sb["broke_natural_sflush"]:
            dims.append("D05")
            flags.append("D05_broke_natural_sflush")
        if sb["consumed_wild_bomb_potential"]:
            dims.append("D05")
            flags.append("D05_consumed_wild_bomb_potential")

        if wild_info["wilds_in_hand"] > 0:
            dims.append("D06")
            if wild_info["wild_tier"] == "T3_LOW":
                flags.append("D06_wild_low_value_T3")
            if wild_info["double_wild_underutilized"]:
                flags.append("D06_double_wild_underutilized")

        if played_jokers or played_non_wild_levels:
            dims.append("D07")
            if split_king_pair:
                flags.append("D07_split_king_pair")
            if early_control_dump:
                flags.append("D07_early_control_dump")

        if lead_is_active_opp:
            dims.append("D08")
            if opp_le5_pass_with_bomb:
                flags.append("D08_opp_le5_pass_with_bomb")
            if opp_le5_pass_with_normal:
                flags.append("D08_opp_le5_pass_with_normal")
            if opp_immediately_finished:
                flags.append("D08_opp_immediate_finish_after_pass")
                if post_hoc_tail_blockable:
                    flags.append("D08_post_hoc_tail_blockable")

        if lead_is_partner or partner_le5_context:
            dims.append("D09")
            if overtook_partner_lead and len(rem_after_hand) > 0:
                flags.append("D09_overtook_partner_lead")

        if can_one_turn_finish or quadrant in ("Q2_DOUBLE_UP", "Q3_PREVENT_DOUBLE_DOWN", "Q4_ENDGAME_3P_1V1"):
            dims.append("D10")
            if missed_one_turn_finish:
                flags.append("D10_missed_one_turn_finish")

        if rj_exhausted or all_non_wild_levels_seen:
            dims.append("D11")

        if exec_status != "matched_top1" or dec_meta.get("fuse_tripped") or partner_sync_failed:
            dims.append("D12")
            if exec_status != "matched_top1":
                flags.append(f"D12_{exec_status}")
            if dec_meta.get("fuse_tripped"):
                flags.append("D12_blade_fuse_tripped")
            if partner_sync_failed:
                flags.append("D12_partner_unreconciled")

        # Priority risk score (used for Model A focus & Model B stratified sampling)
        risk_score = 0
        if not is_forced:
            if missed_one_turn_finish:
                risk_score += 100
            if opp_le5_pass_with_bomb and opp_immediately_finished:
                risk_score += 90
            elif opp_le5_pass_with_bomb:
                risk_score += 65
            if opp_le5_pass_with_normal and opp_immediately_finished:
                risk_score += 60
            if sb["broke_natural_bomb"] and not sb["broke_natural_bomb_kept_4"]:
                risk_score += 55
            if sb["broke_natural_sflush"] or sb["broke_four_kings"]:
                risk_score += 60
            if wild_info["double_wild_underutilized"]:
                risk_score += 50
            elif wild_info["wild_tier"] == "T3_LOW":
                risk_score += 35
            if fed_opp_exact_count is not None:
                risk_score += 45
            if split_king_pair:
                risk_score += 30
            if overtook_partner_lead and len(rem_after_hand) > 0:
                risk_score += 30
            if used_bomb and bomb_counter_bombed:
                risk_score += 25
            if top1_gap is not None and abs(float(top1_gap)) < 0.25:
                risk_score += 15  # Close policy decision

        reps = _build_representative_candidates(
            actual_action=actual_action,
            legal_actions=legal_actions,
            hand_before=hand_before,
            level_int=level_int,
            level_lbl=level_lbl,
            decision_record=dec_rec,
        ) if not is_forced else []

        first_own_action_seen = True
        if is_free:
            first_own_lead_seen = True

        decision_rows.append({
            "game_uid": loaded.game_uid,
            "match_group_id": loaded.match_group_id,
            "session_id": doc["session_id"],
            "game_id": doc["game_id"],
            "step": aidx,
            "own_turn_idx": own_pos,
            "trick": snap["trick"],
            "level": level_int,
            "level_label": level_lbl,
            "my_seat": my_seat,
            "quadrant": quadrant,
            "is_free_lead": is_free,
            "is_forced": is_forced,
            "is_pass_only": is_pass_only,
            "n_legal": n_legal,
            "option_class": option_class,
            "target_ambiguous": legal_ctx.target_ambiguous,
            "lead_rel_seat": snap["lead_rel_seat"],
            "lead_kind": legal_ctx.target_kind,
            "lead_rank": legal_ctx.target_rank,
            "lead_cards": snap["lead_cards_labels"],
            "remaining_before": rem_before,
            "remaining_rel_before": {
                "self": rem_before[my_seat],
                "next_opp": rem_before[next_opp_seat],
                "partner": rem_before[partner_seat],
                "prev_opp": rem_before[prev_opp_seat],
            },
            "finish_order_before": snap["finish_order_before"],
            "hand_before": hand_before,
            "hand_size_before": len(hand_before),
            "min_turns_before": mt_before,
            "min_turns_after": mt_after,
            "delta_min_turns": delta_mt,
            "actual_kind": actual_kind,
            "actual_cards": actual_cards,
            "actual_display": format_action_short(actual_action) if actual_action is not None else f"{actual_kind} {' '.join(actual_cards)}".strip(),
            "actual_match_reason": actual_match_reason,
            "execution_status": exec_status,
            "alignment_method": align_method,
            "advice_status": advice_status,
            "defer_code": defer_code,
            "top1_matched_actual": top1_matched_actual,
            "top1_top2_gap": top1_gap,
            "suspected_blade_override_neg_gap": bool(
                top1_gap is not None and float(top1_gap) < 0.0 and "blade_overridden" not in dec_meta
            ),
            "decision_meta": dec_meta,
            "partner_obs_mode": partner_obs_mode,
            "l1_dims": sorted(set(dims)),
            "l1_flags": sorted(set(flags)),
            "l1_detail": {
                "structure_break": sb,
                "wild": wild_info,
                "fed_opp_exact_count": fed_opp_exact_count,
                "split_king_pair": split_king_pair,
                "early_control_dump": early_control_dump,
                "lead_is_active_opp": lead_is_active_opp,
                "opp_lead_rem": opp_lead_rem,
                "opp_lead_bucket": opp_lead_bucket,
                "opp_le5_pass_with_bomb": opp_le5_pass_with_bomb,
                "opp_le5_pass_with_normal": opp_le5_pass_with_normal,
                "lead_is_partner": lead_is_partner,
                "overtook_partner_lead": overtook_partner_lead,
                "can_one_turn_finish": can_one_turn_finish,
                "missed_one_turn_finish": missed_one_turn_finish,
                "rj_exhausted": rj_exhausted,
                "jokers_exhausted": jokers_exhausted,
                "all_non_wild_levels_seen": all_non_wild_levels_seen,
            },
            "representatives": reps,
            "risk_score": risk_score,
            # Strictly isolated post-hoc fields — NEVER exported into B1 blind packages!
            "post_hoc": {
                "bomb_regained_lead": bomb_regained_lead,
                "bomb_counter_bombed": bomb_counter_bombed,
                "pass_after_outcome": pass_after_outcome,
                "opp_immediately_finished": opp_immediately_finished,
                "post_hoc_tail_blockable": post_hoc_tail_blockable,
            },
        })

    # End-of-game residual checks (unspent bombs / stranded wilds at settlement)
    final_hand_labels = codes_to_canonical_labels(hand_codes_cur)
    final_struct = analyze_hand_structures(final_hand_labels, level_int)
    stranded_wilds = final_struct.wild_count
    unspent_bombs_at_end = (
        len(final_struct.natural_bombs)
        + (1 if final_struct.has_four_kings else 0)
        + len(final_struct.natural_straight_flushes)
    )

    settlement = dict(doc.get("settlement") or {})
    my_rank = int(settlement.get("my_rank", -1) or -1)
    partner_rank = int(settlement.get("partner_rank", -1) or -1)
    d421 = danks_421_utility(my_rank, partner_rank)
    won = settlement.get("won")
    grade_delta = settlement.get("grade_delta")
    double_info = dict(doc.get("double") or {})
    room = dict(doc.get("room") or {})
    model = dict(doc.get("model") or {})

    # Causal-chain grouping on loss games (each game contributes at most 1 chain per root event family)
    risky_steps = [d for d in decision_rows if d["risk_score"] > 0 and not d["is_forced"]]
    top_turning_step = max(risky_steps, key=lambda d: (d["risk_score"], d["step"]))["step"] if risky_steps else None

    game_summary = {
        "game_uid": loaded.game_uid,
        "match_group_id": loaded.match_group_id,
        "source_id": loaded.source_id,
        "session_id": doc["session_id"],
        "game_id": doc["game_id"],
        "device_id": doc.get("device_id") or "",
        "started_at": doc.get("started_at") or "",
        "ended_at": doc.get("ended_at") or "",
        "content_sha256": loaded.content_sha256,
        "final_phase": doc.get("final_phase") or "",
        "level": level_int,
        "level_label": level_lbl,
        "my_seat": my_seat,
        "first_seat": int(doc.get("first_seat", -1)),
        "room_tag": str(room.get("tag") or "unknown"),
        "room_ticket": room.get("ticket"),
        "room_base_score": room.get("base_score"),
        "room_cap": room.get("cap"),
        "model_id": str(model.get("model_id") or "unknown"),
        "model_version": str(model.get("model_version") or ""),
        "model_sha256": str(model.get("model_sha256") or ""),
        "play_mode": str(doc.get("play_mode") or ("autoplay" if doc.get("autoplay_used") else "unknown")),
        "total_actions": len(actions),
        "own_decisions": len(decision_rows),
        "own_non_forced_decisions": sum(1 for d in decision_rows if not d["is_forced"]),
        "own_pass_only_decisions": sum(1 for d in decision_rows if d["is_pass_only"]),
        "init_min_turns": init_min_turns,
        "init_bombs": init_bombs_count,
        "init_wilds": init_struct.wild_count,
        "init_controls": init_struct.control_count,
        "opening_tier": opening_tier,
        "my_bombs_used": my_bombs_used,
        "unspent_bombs_at_end": unspent_bombs_at_end,
        "stranded_wilds_at_end": stranded_wilds,
        "wild_tier_counts": dict(my_wild_tiers),
        "my_hosted_actions": my_hosted_count,
        "advice_missing_turns": advice_missing_count,
        "advice_deviated_turns": advice_deviated_count,
        "blade_triggered_turns": blade_triggered_count,
        "blade_overridden_turns": blade_overridden_count,
        "blade_fuse_tripped_turns": blade_fuse_count,
        "partner_obs_modes": sorted(partner_obs_modes_seen),
        "double_mode": str(double_info.get("mode") or ""),
        "double_decision": str(double_info.get("decision") or ""),
        "double_reason": str(double_info.get("reason") or ""),
        "opening_strength": double_info.get("opening_strength"),
        "my_double_mult": settlement.get("my_double_mult", 1),
        "won": won,
        "tier": str(settlement.get("tier") or ""),
        "my_rank": my_rank,
        "partner_rank": partner_rank,
        "finish_ranks": settlement.get("finish_ranks") or [],
        "grade_delta": grade_delta,
        "danks_421_utility": d421,
        "my_bean_delta": settlement.get("my_bean_delta"),
        "net_bean_delta": settlement.get("net_bean_delta"),
        "top_turning_step": top_turning_step,
        "risky_steps_count": len(risky_steps),
        "anomaly_count": len(anomalies),
    }

    return GameAnalysis(
        game_summary=game_summary,
        timeline=timeline,
        decisions=decision_rows,
        anomalies=anomalies,
    )


def compute_l1_batch_summary(
    games: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate stratified, denominator-explicit L1 D01-D14 metrics across a batch."""
    n_games = len(games)
    unique_groups = len({g["match_group_id"] for g in games})
    wins = sum(1 for g in games if g.get("won") is True)
    losses = sum(1 for g in games if g.get("won") is False)
    game_won_map = {g["game_uid"]: g.get("won") for g in games}

    non_forced = [d for d in decisions if not d["is_forced"]]
    free_leads = [d for d in non_forced if d["is_free_lead"]]
    follows = [d for d in non_forced if not d["is_free_lead"]]
    bomb_opps = [d for d in non_forced if "D04" in d["l1_dims"]]
    wild_opps = [d for d in non_forced if d["l1_detail"]["wild"]["wilds_in_hand"] > 0]
    wild_uses = [d for d in non_forced if d["l1_detail"]["wild"]["wilds_used"] > 0]
    opp_le5_opps = [
        d for d in follows
        if d["l1_detail"]["lead_is_active_opp"]
        and d["l1_detail"]["opp_lead_rem"] is not None
        and d["l1_detail"]["opp_lead_rem"] <= 5
    ]
    opp_le5_with_bomb = [d for d in opp_le5_opps if d["option_class"] in ("bomb_only", "both_normal_and_bomb")]
    opp_le5_with_normal = [d for d in opp_le5_opps if d["option_class"] in ("normal_only", "both_normal_and_bomb")]
    partner_lead_opps = [d for d in follows if d["l1_detail"]["lead_is_partner"]]
    one_turn_opps = [d for d in non_forced if d["l1_detail"]["can_one_turn_finish"]]
    joker_level_plays = [d for d in non_forced if "D07" in d["l1_dims"]]

    def _metric(
        code: str,
        name: str,
        num_rows: Sequence[Mapping[str, Any]],
        den_rows: Sequence[Mapping[str, Any]],
        *,
        denom_desc: str,
    ) -> dict[str, Any]:
        num = len(num_rows)
        den = len(den_rows)
        ind_games = len({r["match_group_id"] for r in num_rows})
        loss_games = len({r["match_group_id"] for r in num_rows if game_won_map.get(r["game_uid"]) is False})
        rate = round(num / den, 4) if den > 0 else None
        return {
            "metric_id": code,
            "name": name,
            "numerator": num,
            "denominator": den,
            "denom_desc": denom_desc,
            "rate": rate,
            "ci95": wilson_ci(num, den),
            "independent_games": ind_games,
            "loss_independent_games": loss_games,
            "status": "ok" if den > 0 else "not_evaluable_zero_denom",
        }

    metrics = [
        _metric(
            "D02_fed_opp_short",
            "自由领出向报1-5对手送同张数牌",
            [d for d in free_leads if d["l1_detail"]["fed_opp_exact_count"] is not None],
            free_leads,
            denom_desc="非强制自由领出次数",
        ),
        _metric(
            "D03_pass_with_normal",
            "非队友压桌时有普通接法却过牌",
            [d for d in follows if "D03_pass_with_normal_beat" in d["l1_flags"]],
            [d for d in follows if not d["l1_detail"]["lead_is_partner"] and d["option_class"] in ("normal_only", "both_normal_and_bomb")],
            denom_desc="非队友压桌且有普通接法回合",
        ),
        _metric(
            "D04_bomb_counter_bombed",
            "用炸后立即被对手反压",
            [d for d in bomb_opps if "D04_bomb_counter_bombed" in d["l1_flags"]],
            [d for d in bomb_opps if d["actual_kind"] in BOMB_KINDS],
            denom_desc="实际用炸次数",
        ),
        _metric(
            "D05_broke_natural_bomb",
            "拆天然四张及以上同点炸（非保四炸）",
            [d for d in non_forced if "D05_broke_natural_bomb" in d["l1_flags"]],
            non_forced,
            denom_desc="全部非强制本家决策",
        ),
        _metric(
            "D05_broke_natural_bomb_kept4",
            "五+炸拆牌后仍保留四炸",
            [d for d in non_forced if "D05_broke_natural_bomb_kept_4" in d["l1_flags"]],
            non_forced,
            denom_desc="全部非强制本家决策",
        ),
        _metric(
            "D05_broke_sflush_or_4kings",
            "拆天然同花顺或拆四王",
            [d for d in non_forced if "D05_broke_natural_sflush" in d["l1_flags"] or "D05_broke_four_kings" in d["l1_flags"]],
            non_forced,
            denom_desc="全部非强制本家决策",
        ),
        _metric(
            "D06_wild_T3_low",
            "逢人配低价值使用(T3:小对/裸单)",
            [d for d in wild_uses if d["l1_detail"]["wild"]["wild_tier"] == "T3_LOW"],
            wild_uses,
            denom_desc="实际打出逢人配的决策次数",
        ),
        _metric(
            "D06_double_wild_underutilized",
            "双配持有却低值单用(错失同花顺/5+炸)",
            [d for d in wild_opps if "D06_double_wild_underutilized" in d["l1_flags"]],
            [d for d in wild_opps if d["l1_detail"]["wild"]["wilds_in_hand"] >= 2],
            denom_desc="持双逢人配的非强制决策",
        ),
        _metric(
            "D07_split_king_pair",
            "非走完局面拆对王单出",
            [d for d in joker_level_plays if "D07_split_king_pair" in d["l1_flags"]],
            joker_level_plays,
            denom_desc="打出王/主级牌的非强制决策",
        ),
        _metric(
            "D08_opp_le5_pass_with_bomb",
            "对手<=5张压桌时有炸过牌",
            [d for d in opp_le5_with_bomb if d["l1_detail"]["opp_le5_pass_with_bomb"]],
            opp_le5_with_bomb,
            denom_desc="对手<=5张压桌且本家有炸的回合",
        ),
        _metric(
            "D08_opp_le5_bomb_pass_immediate_finish",
            "对手<=5张有炸过牌后对手下轮直接走完",
            [
                d for d in opp_le5_with_bomb
                if d["l1_detail"]["opp_le5_pass_with_bomb"] and d["post_hoc"]["opp_immediately_finished"]
            ],
            opp_le5_with_bomb,
            denom_desc="对手<=5张压桌且本家有炸的回合",
        ),
        _metric(
            "D08_opp_le5_pass_with_normal",
            "对手<=5张压桌时有普通接法却过牌",
            [d for d in opp_le5_with_normal if d["l1_detail"]["opp_le5_pass_with_normal"]],
            opp_le5_with_normal,
            denom_desc="对手<=5张压桌且有普通接法的回合",
        ),
        _metric(
            "D09_overtook_partner_lead",
            "非走完情况下压队友领先牌",
            [d for d in partner_lead_opps if "D09_overtook_partner_lead" in d["l1_flags"]],
            partner_lead_opps,
            denom_desc="队友压桌时的非强制回合",
        ),
        _metric(
            "D10_missed_one_turn_finish",
            "可一手走完却未走完",
            [d for d in one_turn_opps if d["l1_detail"]["missed_one_turn_finish"]],
            one_turn_opps,
            denom_desc="存在一手走完合法动作的回合",
        ),
        _metric(
            "D12_execution_non_top1_or_missing",
            "执行异常/托管/偏离Top1/缺失建议",
            [d for d in decisions if d["execution_status"] != "matched_top1"],
            decisions,
            denom_desc="全部本家回合（含强制）",
        ),
    ]

    # D08 breakdown by exact opponent remaining cards (1..6, 7+)
    d08_by_rem: dict[str, dict[str, int]] = {}
    for bucket in ("1", "2", "3", "4", "5", "6", "7+"):
        sub = [d for d in follows if d["l1_detail"]["lead_is_active_opp"] and d["l1_detail"]["opp_lead_bucket"] == bucket]
        with_bomb = [d for d in sub if d["option_class"] in ("bomb_only", "both_normal_and_bomb")]
        pass_bomb = [d for d in with_bomb if d["actual_kind"] == "PASS"]
        imm_fin = [d for d in pass_bomb if d["post_hoc"]["opp_immediately_finished"]]
        tail_blk = [d for d in imm_fin if d["post_hoc"]["post_hoc_tail_blockable"]]
        d08_by_rem[bucket] = {
            "opp_lead_turns": len(sub),
            "with_bomb_turns": len(with_bomb),
            "pass_with_bomb": len(pass_bomb),
            "immediate_finish_after_bomb_pass": len(imm_fin),
            "post_hoc_tail_blockable": len(tail_blk),
        }

    # Economics & outcomes (D13 / D14) — keep 3 metrics strictly separate!
    d421_vals = [float(g["danks_421_utility"]) for g in games if g.get("danks_421_utility") is not None]
    grade_vals = [int(g["grade_delta"]) for g in games if isinstance(g.get("grade_delta"), int)]
    net_bean_vals = [int(g["net_bean_delta"]) for g in games if isinstance(g.get("net_bean_delta"), int)]
    doubled_games = [g for g in games if int(g.get("my_double_mult") or 1) > 1]
    not_doubled_games = [g for g in games if int(g.get("my_double_mult") or 1) <= 1]

    # Stratifications
    def _group_stats(key_fn) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for g in games:
            buckets[str(key_fn(g) or "unknown")].append(g)
        out: dict[str, dict[str, Any]] = {}
        for k, rows in sorted(buckets.items()):
            w = sum(1 for r in rows if r.get("won") is True)
            n = len(rows)
            u = [float(r["danks_421_utility"]) for r in rows if r.get("danks_421_utility") is not None]
            nb = [int(r["net_bean_delta"]) for r in rows if isinstance(r.get("net_bean_delta"), int)]
            out[k] = {
                "games": n,
                "independent_groups": len({r["match_group_id"] for r in rows}),
                "wins": w,
                "win_rate": round(w / n, 4) if n else None,
                "win_rate_ci95": wilson_ci(w, n),
                "danks_421_sum": round(sum(u), 2),
                "danks_421_mean": round(sum(u) / len(u), 4) if u else None,
                "net_bean_sum": sum(nb) if nb else None,
            }
        return out

    return {
        "overview": {
            "games": n_games,
            "independent_match_groups": unique_groups,
            "wins": wins,
            "losses": losses,
            "win_rate": round(wins / n_games, 4) if n_games else None,
            "win_rate_ci95": wilson_ci(wins, n_games),
            "total_table_actions": sum(int(g.get("total_actions") or 0) for g in games),
            "own_decisions": len(decisions),
            "own_non_forced_decisions": len(non_forced),
            "own_pass_only_decisions": sum(1 for d in decisions if d["is_pass_only"]),
            "danks_421_sum": round(sum(d421_vals), 2),
            "danks_421_mean": round(sum(d421_vals) / len(d421_vals), 4) if d421_vals else None,
            "grade_delta_sum": sum(grade_vals) if grade_vals else None,
            "net_bean_delta_sum": sum(net_bean_vals) if net_bean_vals else None,
            "unspent_bombs_in_losses": sum(int(g.get("unspent_bombs_at_end") or 0) for g in games if g.get("won") is False),
            "stranded_wilds_in_losses": sum(int(g.get("stranded_wilds_at_end") or 0) for g in games if g.get("won") is False),
        },
        "d13_doubling": {
            "doubled_games": len(doubled_games),
            "doubled_wins": sum(1 for g in doubled_games if g.get("won") is True),
            "doubled_net_beans": sum(int(g["net_bean_delta"]) for g in doubled_games if isinstance(g.get("net_bean_delta"), int)),
            "non_doubled_games": len(not_doubled_games),
            "non_doubled_wins": sum(1 for g in not_doubled_games if g.get("won") is True),
            "non_doubled_net_beans": sum(int(g["net_bean_delta"]) for g in not_doubled_games if isinstance(g.get("net_bean_delta"), int)),
        },
        "metrics": metrics,
        "d08_by_opp_remaining": d08_by_rem,
        "by_model": _group_stats(lambda g: g.get("model_id")),
        "by_room": _group_stats(lambda g: g.get("room_tag")),
        "by_opening_tier": _group_stats(lambda g: g.get("opening_tier")),
        "by_partner_obs_mode": {
            mode: sum(1 for d in decisions if d["partner_obs_mode"] == mode)
            for mode in sorted({d["partner_obs_mode"] for d in decisions})
        },
        "by_quadrant": {
            q: {
                "decisions": sum(1 for d in non_forced if d["quadrant"] == q),
                "risky_decisions": sum(1 for d in non_forced if d["quadrant"] == q and d["risk_score"] > 0),
            }
            for q in ("Q1_FIRST_RACE", "Q2_DOUBLE_UP", "Q3_PREVENT_DOUBLE_DOWN", "Q4_ENDGAME_3P_1V1")
        },
    }


def render_l1_metrics_csv(summary: Mapping[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "metric_id", "name", "numerator", "denominator", "denom_desc",
        "rate", "ci95_low", "ci95_high", "independent_games", "loss_independent_games", "status",
    ])
    for m in summary.get("metrics") or ():
        ci = m.get("ci95") or (None, None)
        writer.writerow([
            m["metric_id"], m["name"], m["numerator"], m["denominator"], m["denom_desc"],
            "" if m["rate"] is None else f"{m['rate']:.4f}",
            "" if ci[0] is None else f"{ci[0]:.4f}",
            "" if ci[1] is None else f"{ci[1]:.4f}",
            m["independent_games"], m["loss_independent_games"], m["status"],
        ])
    return buf.getvalue()


def render_l1_markdown_report(batch_id: str, summary: Mapping[str, Any], games: Sequence[Mapping[str, Any]]) -> str:
    ov = summary["overview"]
    dbl = summary["d13_doubling"]
    wr = f"{ov['win_rate'] * 100:.1f}%" if ov["win_rate"] is not None else "N/A"
    ci = ov.get("win_rate_ci95")
    ci_str = f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]" if ci else "N/A"
    lines = [
        f"# L1 本地确定性体检报告（批次 `{batch_id}`）",
        "",
        "> 本报告 100% 由本地 DanKS v5 同源规则引擎确定性计算，**不含**大模型 A/B 主观评审与离线模拟结果。所有硬触发仅代表“需检查的事件”，不直接等同于策略失误。",
        "",
        "## 1. 总览与三口径收益（严禁互代）",
        "",
        f"- 纳入对局：**{ov['games']}** 局（独立牌局组：**{ov['independent_match_groups']}** 组）｜胜 **{ov['wins']}** / 负 **{ov['losses']}**｜胜率 **{wr}**（95% CI {ci_str}）",
        f"- 全桌动作：**{ov['total_table_actions']}** 步｜本家回合：**{ov['own_decisions']}** 手（非强制可控：**{ov['own_non_forced_decisions']}** 手，无牌可压强制过：**{ov['own_pass_only_decisions']}** 手）",
        f"- **DanKS 团队 4:2:1 效用**：累计 `{ov['danks_421_sum']:+.1f}`（局均 `{ov['danks_421_mean']}`）",
        f"- **房间级差**：累计 `{ov['grade_delta_sum']}`｜**净豆**：累计 `{ov['net_bean_delta_sum']}`",
        f"- 败局残留：烂炸总数 `{ov['unspent_bombs_in_losses']}`｜残留逢人配 `{ov['stranded_wilds_in_losses']}` 张",
        f"- **D13 加倍拆账**：加倍 `{dbl['doubled_games']}` 局（胜 `{dbl['doubled_wins']}`，净豆 `{dbl['doubled_net_beans']}`）vs 未加倍 `{dbl['non_doubled_games']}` 局（胜 `{dbl['non_doubled_wins']}`，净豆 `{dbl['non_doubled_net_beans']}`）",
        "",
        "## 2. D01–D14 固定硬触发指标表",
        "",
        "| 指标 ID | 名称 | 触发/分母 | 触发率 (95% CI) | 独立局数(败局) | 分母口径 |",
        "|---|---|---|---|---|---|",
    ]
    for m in summary["metrics"]:
        if m["rate"] is None:
            r_str = "不可评估(分母0)"
        else:
            c = m["ci95"]
            r_str = f"{m['rate'] * 100:.2f}% ({c[0] * 100:.1f}%–{c[1] * 100:.1f}%)" if c else f"{m['rate'] * 100:.2f}%"
        lines.append(
            f"| `{m['metric_id']}` | {m['name']} | {m['numerator']}/{m['denominator']} | {r_str} | "
            f"{m['independent_games']} ({m['loss_independent_games']}) | {m['denom_desc']} |"
        )

    lines.extend([
        "",
        "## 3. D08 防跑明细（按压桌对手剩余张数分层）",
        "",
        "| 对手余牌 | 对手压桌回合 | 我方有炸回合 | 有炸过牌 | 过牌后对手下轮直走 | 事后校验可阻断尾牌 |",
        "|---|---|---|---|---|---|",
    ])
    for b, row in summary["d08_by_opp_remaining"].items():
        lines.append(
            f"| {b} 张 | {row['opp_lead_turns']} | {row['with_bomb_turns']} | {row['pass_with_bomb']} | "
            f"{row['immediate_finish_after_bomb_pass']} | {row['post_hoc_tail_blockable']} |"
        )

    lines.extend([
        "",
        "## 4. 按模型 / 房间 / 起手牌力分层",
        "",
        "| 分层维度 | 分组 | 局数(独立组) | 胜率 (95% CI) | 4:2:1 局均 | 净豆汇总 |",
        "|---|---|---|---|---|---|",
    ])
    for label, key in (("模型", "by_model"), ("房间", "by_room"), ("起手牌力", "by_opening_tier")):
        for grp, st in summary[key].items():
            w_s = f"{st['win_rate'] * 100:.1f}%" if st["win_rate"] is not None else "N/A"
            c = st.get("win_rate_ci95")
            if c:
                w_s += f" ({c[0] * 100:.0f}%–{c[1] * 100:.0f}%)"
            lines.append(
                f"| {label} | `{grp}` | {st['games']} ({st['independent_groups']}) | {w_s} | "
                f"{st['danks_421_mean']} | {st['net_bean_sum']} |"
            )

    # Top loss games by risk score for quick human inspection
    loss_games = sorted(
        [g for g in games if g.get("won") is False],
        key=lambda g: (-int(g.get("risky_steps_count") or 0), g["game_uid"]),
    )[:15]
    if loss_games:
        lines.extend([
            "",
            "## 5. 重点败局索引（按高风险节点数排序，前 15 局）",
            "",
            "| 局号 | 级牌 | 起手档 | 名次(己/友) | 净豆 | 高风险手数 | 首要转折步 | 残留炸/配 |",
            "|---|---|---|---|---|---|---|---|",
        ])
        for g in loss_games:
            lines.append(
                f"| `{g['session_id']}/{g['game_id']}` | {g['level_label']} | {g['opening_tier']} | "
                f"{g['my_rank']}/{g['partner_rank']} | {g['net_bean_delta']} | {g['risky_steps_count']} | "
                f"`step={g['top_turning_step']}` | {g['unspent_bombs_at_end']}/{g['stranded_wilds_at_end']} |"
            )

    return "\n".join(lines) + "\n"
