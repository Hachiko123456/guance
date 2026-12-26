"""Unit, leak-audit, incremental, and end-to-end manual-handoff tests for `tools.match_review`."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_REPO_SRC = _REPO_ROOT / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from guance.domain.cards import encode_card
from guance.infrastructure.storage.replays import PUBLIC_REPLAY_SCHEMA, PUBLIC_REPLAY_SCHEMA_VERSION

from tools.match_review.cli import main as cli_main
from tools.match_review.models import read_json, read_jsonl
from tools.match_review.pack_b import audit_b1_pack_for_leaks
from tools.match_review.rules import (
    classify_wild_usage,
    detect_structure_break,
    enumerate_legal_actions,
    match_action_to_legal,
    min_turns_free_lead,
    normalize_llm_card_token,
)


def _c(suit: int, rank: int, deck: int = 0) -> int:
    if suit == 0:
        return rank | (0x100 if deck else 0)
    return encode_card(suit, rank, deck)


def _build_full_27_hand_with_bomb_and_wilds() -> list[int]:
    """27-card deterministic hand at level=2 containing:
    - Natural 4-bomb of 9s (S9, H9, C9, D9)
    - 2 red-heart wilds (H2 deck0, H2 deck1)
    - Pair of Red Jokers (RJ deck0, RJ deck1)
    - Natural straight flush of Spades 3-4-5-6-7
    - Plus distinct filler cards to reach exact 27 cards.
    """
    cards = [
        # 4-bomb of 9s
        _c(1, 9, 0), _c(2, 9, 0), _c(3, 9, 0), _c(4, 9, 0),
        # 2 wilds (H2)
        _c(2, 2, 0), _c(2, 2, 1),
        # Pair of RJ
        _c(0, 15, 0), _c(0, 15, 1),
        # Natural Spade Straight Flush 3-7
        _c(1, 3, 0), _c(1, 4, 0), _c(1, 5, 0), _c(1, 6, 0), _c(1, 7, 0),
        # Fillers (14 cards): pairs & singles
        _c(3, 3, 0), _c(4, 3, 0),
        _c(3, 4, 0), _c(4, 4, 0),
        _c(3, 6, 0), _c(4, 6, 0),
        _c(3, 8, 0), _c(4, 8, 0),
        _c(1, 10, 0), _c(2, 10, 0),
        _c(1, 11, 0), _c(2, 11, 0),
        _c(1, 12, 0), _c(1, 13, 0),
    ]
    assert len(cards) == 27 and len(set(cards)) == 27
    return cards


def _make_replay_doc(
    *,
    session_id: str,
    game_id: str,
    my_seat: int = 0,
    won: bool = False,
    final_phase: str = "settled",
    device_id: str = "dev_a",
    model_id: str = "danks-v5-p3-2-dual-shared-blade",
    room_tag: str = "classic_entry",
    with_m0_meta: bool = True,
    trigger_opp_runaway_bomb_pass: bool = True,
) -> dict[str, Any]:
    hand = _build_full_27_hand_with_bomb_and_wilds()
    # Counter-clockwise turn order: 0 -> 3 -> 2 -> 1 -> 0 (next_opp=3, partner=2, prev_opp=1)
    # Build a clean short replay where:
    # Step 0 (seat 0 / self): free lead S9 (breaks natural 9-bomb! D05!)
    # Step 1 (seat 3 / next_opp): plays 26 cards? No, let's make opp drop down realistically via plays!
    # Simpler: keep opp plays valid counts (e.g., 5+5+5+5+5+1=26 then 1=finish -> 27 cards total)
    # Use unused physical codes (deck 1 cards not in hand) for other seats!
    used_codes = set(hand)

    def _take_other_cards(n: int, *, rank_pref: int | None = None) -> list[int]:
        out: list[int] = []
        ranks = [rank_pref] if rank_pref else list(range(1, 14))
        for deck in (1, 0):
            for r in ranks:
                for s in (1, 2, 3, 4):
                    code = _c(s, r, deck)
                    if code not in used_codes:
                        used_codes.add(code)
                        out.append(code)
                        if len(out) == n:
                            return out
        raise AssertionError("ran out of cards")

    actions: list[dict[str, Any]] = []
    idx = 0

    def _add_act(player: int, kind: str, cards: list[int], combo_type: int | None, trick: int) -> int:
        nonlocal idx
        cur = idx
        actions.append({
            "idx": cur,
            "player": player,
            "kind": kind,
            "cards": cards,
            "combo_type": combo_type,
            "trick": trick,
        })
        idx += 1
        return cur

    # Trick 0: Self (seat 0) breaks natural 9-bomb by leading single S9! (D05)
    s9 = _c(1, 9, 0)
    step_break_bomb = _add_act(0, "play", [s9], 1, 0)
    # Seat 3 (next_opp) beats with single K
    _add_act(3, "play", _take_other_cards(1, rank_pref=13), 1, 0)
    _add_act(2, "pass", [], None, 0)
    _add_act(1, "pass", [], None, 0)
    step_pass_0 = _add_act(0, "pass", [], None, 0)

    # Tricks 1..4: Seat 3 drains 20 cards (4 tricks of 5-card plays) -> 6 cards left
    for t in range(1, 5):
        c5 = _take_other_cards(5)
        _add_act(3, "play", c5, 4, t)
        _add_act(2, "pass", [], None, t)
        _add_act(1, "pass", [], None, t)
        _add_act(0, "pass", [], None, t)

    # Trick 5: Seat 3 plays 4-card bomb (using any 4 available cards of rank 11) -> 2 cards left
    _add_act(3, "play", _take_other_cards(4, rank_pref=11), 8, 5)
    _add_act(2, "pass", [], None, 5)
    _add_act(1, "pass", [], None, 5)
    _add_act(0, "pass", [], None, 5)

    # Trick 6: Seat 3 leads Single Queen -> Seat 3 now has 1 card left!
    _add_act(3, "play", _take_other_cards(1, rank_pref=12), 1, 6)
    _add_act(2, "pass", [], None, 6)
    _add_act(1, "pass", [], None, 6)
    # Self (seat 0) STILL has Natural Spade Straight Flush 3-7 (and RJ pair, and H2+3x9 bomb)!
    if trigger_opp_runaway_bomb_pass:
        step_d08 = _add_act(0, "pass", [], None, 6)
    else:
        # Play RJ single to beat Queen
        step_d08 = _add_act(0, "play", [_c(0, 15, 0)], 1, 6)

    # Trick 7: Seat 3 immediately finishes with last card (Single 3)!
    _add_act(3, "play", _take_other_cards(1, rank_pref=3), 1, 7)

    decisions: list[dict[str, Any]] = []
    if with_m0_meta:
        decisions.append({
            "state_version": 1,
            "trick": 0,
            "is_free_lead": True,
            "hand_size": 27,
            "pre_history_len": step_break_bomb,
            "model_id": model_id,
            "advice_status": "ready",
            "top1_kind": "single",
            "top1_cards": [s9],
            "top1_labels": ["S9"],
            "top1_score": 1.2,
            "top1_top2_gap": 0.4,
            "candidates": [
                {"rank": 1, "kind": "single", "cards": [s9], "labels": ["S9"], "score": 1.2},
                {"rank": 2, "kind": "single", "cards": [_c(1, 12, 0)], "labels": ["SQ"], "score": 0.8},
            ],
            "decision_meta": {
                "route": "shared_v1",
                "use_shared_model": True,
                "partner_reason": "ok",
                "partner_reconciled": True,
                "blade_triggered": False,
                "blade_overridden": False,
                "fuse_tripped": False,
                "rollouts": 0,
                "ort_calls": 1,
                "m_worlds_4p": 4,
                "decision_backend": "cpu",
            },
        })
        decisions.append({
            "state_version": 15,
            "trick": 6,
            "is_free_lead": False,
            "hand_size": 26,
            "pre_history_len": step_d08,
            "model_id": model_id,
            "advice_status": "ready",
            "top1_kind": "pass" if trigger_opp_runaway_bomb_pass else "single",
            "top1_cards": [] if trigger_opp_runaway_bomb_pass else [_c(0, 15, 0)],
            "top1_labels": [] if trigger_opp_runaway_bomb_pass else ["RJ"],
            "top1_score": -0.2,
            "top1_top2_gap": -0.6,
            "candidates": [
                {"rank": 1, "kind": "pass", "cards": [], "labels": [], "score": -0.2},
                {"rank": 2, "kind": "single", "cards": [_c(0, 15, 0)], "labels": ["RJ"], "score": 0.4},
            ],
            "decision_meta": {
                "route": "shared_v1_blade",
                "use_shared_model": True,
                "partner_reason": "reconciled_ok",
                "partner_reconciled": True,
                "blade_triggered": True,
                "blade_name": "opp_urgent_le5",
                "blade_overridden": True,
                "fuse_tripped": False,
                "rollouts": 24,
                "ort_calls": 13,
                "m_worlds_4p": 4,
                "decision_backend": "cpu",
            },
        })

    finish_ranks = [1, 3, 2, 4] if won else [3, 2, 4, 1]
    settlement: dict[str, Any] = {}
    if final_phase == "settled":
        settlement = {
            "won": won,
            "grade_delta": 3 if won else -2,
            "tier": "double_win" if won else "single_loss",
            "my_rank": finish_ranks[my_seat],
            "partner_rank": finish_ranks[(my_seat + 2) % 4],
            "finish_ranks": finish_ranks,
            "my_double_mult": 2 if won else 1,
            "my_bean_delta": 5000 if won else -3000,
            "net_bean_delta": 4800 if won else -3200,
        }

    return {
        "schema": PUBLIC_REPLAY_SCHEMA,
        "schema_version": PUBLIC_REPLAY_SCHEMA_VERSION,
        "source": "live",
        "device_id": device_id,
        "device_name": "TestPC",
        "session_id": session_id,
        "game_id": game_id,
        "started_at": "2026-12-18T01:00:00+00:00",
        "ended_at": "2026-12-18T01:05:00+00:00",
        "final_phase": final_phase,
        "level": 2,
        "my_seat": my_seat,
        "first_seat": 0,
        "first_seat_rel": "self" if my_seat == 0 else "partner",
        "room": {"tag": room_tag, "ticket": 200, "base_score": 1000, "cap": 20000},
        "model": {"model_id": model_id, "model_version": "v50-dual", "model_sha256": "a" * 64},
        "my_initial_hand": hand,
        "actions": actions,
        "total_actions": len(actions),
        "total_tricks": 8,
        "hosted_actions_by_seat": [0, 0, 0, 0],
        "bombs_by_seat": [0, 0, 0, 1],
        "double": {"mode": "selective_2x", "decision": "double_2x" if won else "no_double", "opening_strength": 3.2 if won else 1.1},
        "decisions": decisions,
        "settlement": settlement,
    }


def test_rules_ssot_dp_structure_break_and_wild_tiers() -> None:
    hand = ["S9", "H9", "C9", "D9", "S3", "S4", "S5", "S6", "S7", "H2", "H2", "BJ", "BJ", "RJ", "RJ"]
    # Min turns: 4-bomb 9s (1) + S3-S7 straight (1) + Four Kings (1) + H2 pair (1) = 4 (or better with wilds merging into bomb!)
    # Actually 2 H2 can join 9s to form 6-bomb -> 3 turns total!
    assert min_turns_free_lead(hand, 2) == 3

    # Breaking natural 9-bomb by playing single S9
    sb_break = detect_structure_break(hand, "Single", ["S9"], 2)
    assert sb_break["broke_natural_bomb"] is True
    assert sb_break["broke_natural_bomb_kept_4"] is False

    # Playing the 9-bomb itself is NOT breaking it
    sb_bomb = detect_structure_break(hand, "Bomb", ["S9", "H9", "C9", "D9"], 2)
    assert sb_bomb["broke_natural_bomb"] is False

    # 5-bomb trimmed to 4-bomb marks kept_4=True
    hand5 = hand + ["S9"]
    sb_kept4 = detect_structure_break(hand5, "Single", ["S9"], 2)
    assert sb_kept4["broke_natural_bomb"] is True
    assert sb_kept4["broke_natural_bomb_kept_4"] is True

    # Breaking natural straight flush & Four Kings
    sb_sf = detect_structure_break(hand, "Single", ["S5"], 2)
    assert sb_sf["broke_natural_sflush"] is True
    sb_fk = detect_structure_break(hand, "Single", ["RJ"], 2)
    assert sb_fk["broke_four_kings"] is True

    # Wild usage tiering + dual-wild underutilization
    legal = enumerate_legal_actions(hand, 2).actions
    w_low = classify_wild_usage("Single", ["H2"], hand, 2, legal)
    assert w_low["wild_tier"] == "T3_LOW"
    assert w_low["double_wild_underutilized"] is True

    w_high = classify_wild_usage("Bomb", ["S9", "H9", "C9", "D9", "H2"], hand, 2, legal)
    assert w_high["wild_tier"] == "T1_HIGH"

    # Legal action verification: catches card-not-in-hand & illegal pass on free lead
    ok_act, ok_reason = match_action_to_legal(kind="Bomb", cards=["S9", "H9", "C9", "D9"], legal_actions=legal, hand_labels=hand, level_int=2)
    assert ok_act is not None and ok_reason.startswith("ok")
    bad_act, bad_reason = match_action_to_legal(kind="PASS", cards=[], legal_actions=legal, hand_labels=hand, level_int=2)
    assert bad_act is None and bad_reason == "illegal_pass_on_free_lead"
    bad_own, bad_own_reason = match_action_to_legal(kind="Single", cards=["DA"], legal_actions=legal, hand_labels=hand, level_int=2)
    assert bad_own is None and "card_not_in_hand" in bad_own_reason


def test_end_to_end_manual_handoff_zero_leak_lock_and_incremental(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    replays_dir = tmp_path / "replays"
    out_root = tmp_path / "analysis"
    (replays_dir / "sess_live_secret_99").mkdir(parents=True)

    loss_doc = _make_replay_doc(session_id="sess_live_secret_99", game_id="game-0001", won=False)
    win_doc = _make_replay_doc(
        session_id="sess_live_secret_99",
        game_id="game-0002",
        won=True,
        trigger_opp_runaway_bomb_pass=False,
    )
    unsettled_doc = _make_replay_doc(
        session_id="sess_live_secret_99",
        game_id="game-0003",
        final_phase="ended",
    )
    evil_doc = {**loss_doc, "game_id": "game-evil", "remaining_hands": [[0x11]]}

    loss_path = replays_dir / "sess_live_secret_99" / "game-0001.json"
    win_path = replays_dir / "sess_live_secret_99" / "game-0002.json"
    unset_path = replays_dir / "sess_live_secret_99" / "game-0003.json"
    evil_path = replays_dir / "sess_live_secret_99" / "game-evil.json"

    for p, d in ((loss_path, loss_doc), (win_path, win_doc), (unset_path, unsettled_doc), (evil_path, evil_doc)):
        p.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")

    orig_loss_bytes = loss_path.read_bytes()

    # 1. Analyze initial batch
    rc = cli_main([
        "--output-root", str(out_root),
        "analyze",
        "--replays-dir", str(replays_dir),
        "--batch-id", "batch_v1",
        "--shard-games", "2",
    ])
    assert rc == 0
    capsys.readouterr()

    # Source file strictly untouched
    assert loss_path.read_bytes() == orig_loss_bytes

    batch_dir = out_root / "batch_v1"
    manifest = read_json(batch_dir / "manifest.json")
    assert manifest["counts"]["games_selected"] == 2
    assert manifest["counts"]["pending_unsettled"] == 1
    assert manifest["counts"]["anomalies"] >= 1  # evil_doc rejected by privacy firewall

    games = read_jsonl(batch_dir / "01_data" / "games.jsonl")
    decisions = read_jsonl(batch_dir / "01_data" / "decisions.jsonl")
    loss_uid = next(g["game_uid"] for g in games if g["game_id"] == "game-0001")
    win_uid = next(g["game_uid"] for g in games if g["game_id"] == "game-0002")

    # Verify M0 exact alignment + D05 broke_natural_bomb + D08 opp_le5_pass_with_bomb + immediate finish + tail blockable
    loss_decs = [d for d in decisions if d["game_uid"] == loss_uid]
    d_step0 = next(d for d in loss_decs if d["step"] == 0)
    assert d_step0["alignment_method"] == "exact_pre_history_len"
    assert "D05_broke_natural_bomb" in d_step0["l1_flags"]
    assert d_step0["partner_obs_mode"] == "shared_active"

    d_d08 = next(
        d for d in loss_decs
        if "D08_opp_le5_pass_with_bomb" in d["l1_flags"] and d["l1_detail"]["opp_lead_rem"] == 1
    )
    assert d_d08["alignment_method"] == "exact_pre_history_len"
    assert d_d08["decision_meta"]["blade_overridden"] is True
    assert d_d08["post_hoc"]["opp_immediately_finished"] is True
    assert d_d08["post_hoc"]["post_hoc_tail_blockable"] is True

    # 2. Incremental `--new` immediately sees 0 new games; settling game-0003 processes ONLY game-0003
    rc_noop = cli_main([
        "--output-root", str(out_root),
        "analyze",
        "--replays-dir", str(replays_dir),
        "--new",
    ])
    assert rc_noop == 0
    noop_out = json.loads(capsys.readouterr().out)
    assert noop_out["status"] == "no_new_games"

    settled_g3 = _make_replay_doc(session_id="sess_live_secret_99", game_id="game-0003", won=True, final_phase="settled")
    unset_path.write_text(json.dumps(settled_g3, ensure_ascii=False), encoding="utf-8")
    rc_inc = cli_main([
        "--output-root", str(out_root),
        "analyze",
        "--replays-dir", str(replays_dir),
        "--new",
        "--batch-id", "batch_v2",
    ])
    assert rc_inc == 0
    inc_out = json.loads(capsys.readouterr().out)
    assert inc_out["games_selected"] == 1

    # 3. Model A manual-upload reply import (fenced markdown + valid claim + hallucinated illegal claim + wrong batch)
    a_reply_file = tmp_path / "a_reply.md"
    a_records = [
        {
            "record_type": "game_diagnosis",
            "batch_id": "batch_v1",
            "shard_id": "A_shard_001",
            "model_version": "model-A-test",
            "game_uid": loss_uid,
            "outcome_attribution": "strategy_mistake",
            "earliest_turning_step": 0,
            "last_recoverable_step": d_d08["step"],
            "loss_chain_summary": "首手拆9炸且残局对手剩1张时有同花顺/王却过牌放跑",
            "effective_tactics": [],
            "lucky_risks": [],
            "unknown_factors": ["未见对手完整底牌"],
        },
        {
            "record_type": "game_diagnosis",
            "batch_id": "batch_v1",
            "shard_id": "A_shard_001",
            "model_version": "model-A-test",
            "game_uid": win_uid,
            "outcome_attribution": "good_win",
            "earliest_turning_step": None,
            "last_recoverable_step": None,
            "loss_chain_summary": "残局大王果断拦截获胜",
            "effective_tactics": ["大王拦报单"],
            "lucky_risks": ["首手拆9炸未受惩罚"],
            "unknown_factors": [],
        },
        # Valid legal claim on D08 step (play Spade Straight Flush 3-7 to intercept 1-card opp!)
        {
            "record_type": "claim",
            "batch_id": "batch_v1",
            "shard_id": "A_shard_001",
            "model_version": "model-A-test",
            "claim_id": "CLM_D08_VALID",
            "game_uid": loss_uid,
            "step": d_d08["step"],
            "dimension": "D08",
            "severity": "high",
            "verdict": "mistake",
            "actual_eval": "对手仅剩1张仍过牌直接放跑",
            "alternative_action": {"kind": "StraightFlush", "cards": ["S3", "S4", "S5", "S6", "S7"]},
            "two_step_plan": "同花顺强拦拿权后控单",
            "best_opp_response": "无大炸压制",
            "support_reason": "对手报单，放跑必丢头游",
            "counter_argument": "若另一对手握更大炸弹则可能亏损",
            "depends_on_unknown": "另一对手炸弹分布",
            "tuning_candidate": True,
        },
        # Valid legal non-tuning claim on step 0 (don't break 9-bomb, play SQ instead)
        {
            "record_type": "claim",
            "batch_id": "batch_v1",
            "shard_id": "A_shard_001",
            "model_version": "model-A-test",
            "claim_id": "CLM_D05_VALID",
            "game_uid": loss_uid,
            "step": 0,
            "dimension": "D05",
            "severity": "medium",
            "verdict": "suboptimal",
            "actual_eval": "开局拆天然四9炸出单9",
            "alternative_action": {"kind": "Single", "cards": ["SQ"]},
            "two_step_plan": "保留四9炸弹走散单Q",
            "best_opp_response": "跟单K/A",
            "support_reason": "零必要拆天然炸",
            "counter_argument": "单9更小",
            "depends_on_unknown": "无",
            "tuning_candidate": False,
        },
        # Hallucinated illegal claim (card SA not in hand!) -> MUST be quarantined A_INVALID
        {
            "record_type": "claim",
            "batch_id": "batch_v1",
            "shard_id": "A_shard_001",
            "model_version": "model-A-test",
            "claim_id": "CLM_HALLUCINATION",
            "game_uid": loss_uid,
            "step": 0,
            "dimension": "D02",
            "severity": "high",
            "verdict": "mistake",
            "actual_eval": "编造手牌测试",
            "alternative_action": {"kind": "Single", "cards": ["SA"]},
            "tuning_candidate": True,
        },
        # Wrong batch record -> MUST be rejected
        {
            "record_type": "game_diagnosis",
            "batch_id": "wrong_batch",
            "game_uid": loss_uid,
        },
    ]
    a_reply_file.write_text(
        "Here is my review:\n```jsonl\n" + "\n".join(json.dumps(r, ensure_ascii=False) for r in a_records) + "\n```\n",
        encoding="utf-8",
    )

    rc_ia = cli_main(["--output-root", str(out_root), "import-a", "--batch", "batch_v1", "--input", str(a_reply_file)])
    assert rc_ia == 0
    ia_state = json.loads(capsys.readouterr().out)
    assert ia_state["diagnosed_games"] == 2
    assert ia_state["valid_legal_claims"] == 2
    assert ia_state["invalid_quarantined_claims"] == 1

    # Re-importing identical file is 100% idempotent
    rc_ia2 = cli_main(["--output-root", str(out_root), "import-a", "--batch", "batch_v1", "--input", str(a_reply_file)])
    assert rc_ia2 == 0
    ia_state2 = json.loads(capsys.readouterr().out)
    assert ia_state2["last_import_stats"]["diagnoses_added"] == 0
    assert ia_state2["last_import_stats"]["claims_valid_legal"] == 0

    # 4. Build B1 blind packs + strict zero-leakage audit + same-game step isolation
    rc_bb = cli_main(["--output-root", str(out_root), "build-b", "--batch", "batch_v1", "--seed", "42"])
    assert rc_bb == 0
    bb_out = json.loads(capsys.readouterr().out)
    assert len(bb_out["packs"]) >= 2  # loss_uid has 2 sampled steps (step 0 + step d_d08) -> isolated into distinct packs!

    b_map = read_json(batch_dir / "04_model_B" / ".local_case_map.json")
    for p_info in bb_out["packs"]:
        pack_text = (batch_dir / p_info["file"]).read_text(encoding="utf-8")
        leaks = audit_b1_pack_for_leaks(
            pack_text,
            secret_identifiers=["sess_live_secret_99", "game-0001", "game-0002", loss_uid, win_uid, "CLM_D08_VALID"],
        )
        assert leaks == [], leaks
        # Verify same-game step isolation: no two case_ids in this pack share a game_uid
        pack_guids = [b_map["cases"][cid]["game_uid"] for cid in p_info["case_ids"]]
        assert len(pack_guids) == len(set(pack_guids))

    # 5. Lock-Before-Reveal guard MUST fail closed before import-b-blind
    rc_rev_early = cli_main(["--output-root", str(out_root), "reveal-b", "--batch", "batch_v1"])
    assert rc_rev_early != 0
    capsys.readouterr()

    # 6. Import B1 blind picks (including immutable lock test + 1-pass auto-consensus + tuning reveal)
    b1_lines: list[str] = []
    case_d08_id = ""
    case_d05_id = ""
    for p_info in bb_out["packs"]:
        for cid in p_info["case_ids"]:
            cmeta = b_map["cases"][cid]
            decode = cmeta["options_decode"]
            if "CLM_D08_VALID" in cmeta["a_claim_ids"]:
                case_d08_id = cid
                # Pick A's StraightFlush option -> high-impact tuning_candidate goes to B2 formal audit
                opt = next(oid for oid, info in decode.items() if "CLM_D08_VALID" in info["a_claim_ids"])
            elif "CLM_D05_VALID" in cmeta["a_claim_ids"]:
                case_d05_id = cid
                # Pick A's SQ option -> non-tuning consensus resolves in 1 PASS!
                opt = next(oid for oid, info in decode.items() if "CLM_D05_VALID" in info["a_claim_ids"])
            else:
                # Control/random card: pick actual option -> 1-pass normal confirmed
                opt = next(oid for oid, info in decode.items() if info["is_actual"])
            b1_lines.append(json.dumps({
                "record_type": "b_blind",
                "pack_id": p_info["pack_id"],
                "model_version": "model-B-test",
                "case_id": cid,
                "preferred_option": opt,
                "acceptable_options": [opt],
                "ranking": [opt],
                "confidence": "high",
                "other_action": None,
                "reason": "独立盲评最优选择",
                "key_assumptions": "常规分布",
                "counter_example": "极端大炸分布",
            }, ensure_ascii=False))

    assert case_d08_id and case_d05_id
    b1_file = tmp_path / "b1_reply.jsonl"
    b1_file.write_text("\n".join(b1_lines) + "\n", encoding="utf-8")

    rc_ib1 = cli_main(["--output-root", str(out_root), "import-b-blind", "--batch", "batch_v1", "--input", str(b1_file)])
    assert rc_ib1 == 0
    ib1_out = json.loads(capsys.readouterr().out)
    assert ib1_out["locked_cases"] == ib1_out["total_cases"]
    assert ib1_out["auto_consensus_support"] >= 1  # case_d05 resolved in 1 pass!
    assert ib1_out["needs_reveal"] >= 1            # case_d08 goes to B2 formal reveal!

    # Attempt to tamper with locked choice for case_d05 -> MUST be ignored/preserved!
    tamper_file = tmp_path / "b1_tamper.jsonl"
    tamper_file.write_text(json.dumps({
        "record_type": "b_blind",
        "model_version": "model-B-test",
        "case_id": case_d05_id,
        "preferred_option": "OTHER",
        "other_action": {"kind": "Single", "cards": ["SA"]},
        "confidence": "low",
        "reason": "tampered",
    }) + "\n", encoding="utf-8")
    rc_tamper = cli_main(["--output-root", str(out_root), "import-b-blind", "--batch", "batch_v1", "--input", str(tamper_file)])
    assert rc_tamper == 0
    tamper_out = json.loads(capsys.readouterr().out)
    assert tamper_out["already_locked_preserved"] == 1
    locked_rows = {r["case_id"]: r for r in read_jsonl(batch_dir / "04_model_B" / "b_blind_locked.jsonl")}
    assert locked_rows[case_d05_id]["preferred_option"] != "OTHER"

    # 7. Stage B2 Targeted Reveal (only needs_reveal cases!)
    rc_rev = cli_main(["--output-root", str(out_root), "reveal-b", "--batch", "batch_v1"])
    assert rc_rev == 0
    rev_out = json.loads(capsys.readouterr().out)
    assert rev_out["reveal_cases"] == ib1_out["needs_reveal"]
    assert rev_out["auto_resolved_cases"] >= 1

    b2_file = tmp_path / "b2_reply.jsonl"
    b2_file.write_text(
        "\n".join([
            json.dumps({
                "record_type": "b_reveal",
                "batch_id": "batch_v1",
                "model_version": "model-B-test",
                "case_id": case_d08_id,
                "claim_id": "CLM_D08_VALID",
                "verdict": "support",
                "changed_mind": False,
                "key_evidence": "对手报单且Blade覆写过牌放跑，支持进入配对模拟验证",
                "falsification_condition": "若配对模拟显示保留同花顺保二期望更高",
                "tuning_recommendation": "accept_for_simulation",
            }, ensure_ascii=False),
            json.dumps({
                "record_type": "batch_audit",
                "batch_id": "batch_v1",
                "denominator_issues": [],
                "selection_bias_notes": "样本量小，仅作流程验证",
            }, ensure_ascii=False),
        ]) + "\n",
        encoding="utf-8",
    )
    rc_ib2 = cli_main(["--output-root", str(out_root), "import-b-reveal", "--batch", "batch_v1", "--input", str(b2_file)])
    assert rc_ib2 == 0
    capsys.readouterr()

    # 8. Finalize + Status + Cross-batch Compare
    rc_fin = cli_main(["--output-root", str(out_root), "finalize", "--batch", "batch_v1"])
    assert rc_fin == 0
    fin_out = json.loads(capsys.readouterr().out)
    assert fin_out["summary"]["a_invalid_claims"] == 1
    assert fin_out["summary"]["backlog_items"] >= 2

    final_md = (batch_dir / "FINAL_REPORT.md").read_text(encoding="utf-8")
    backlog_md = (batch_dir / "06_optimization" / "tuning_backlog.md").read_text(encoding="utf-8")
    assert "离线模拟 `NOT_RUN`" in final_md
    assert "训练 `NOT_RUN`" in final_md
    assert "L2_BLADE_SEARCH_OVERRIDE" in backlog_md  # M0 blade_overridden=True accurately attributed!
    assert "Scenario Miner" in backlog_md

    rc_st = cli_main(["--output-root", str(out_root), "status", "--batch", "batch_v1"])
    assert rc_st == 0
    st_out = json.loads(capsys.readouterr().out)
    assert st_out["final_report_exists"] is True

    rc_cmp = cli_main(["--output-root", str(out_root), "compare", "--batch-a", "batch_v1", "--batch-b", "batch_v2"])
    assert rc_cmp == 0
    cmp_out = json.loads(capsys.readouterr().out)
    assert "非同发牌配对实验" in cmp_out["observational_only_disclaimer"]
    assert any(m["status"] == "not_evaluable_zero_or_missing_denom" for m in cmp_out["metric_diffs"])


def test_cross_device_duo_perspectives_group_into_one_independent_match(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src_a = tmp_path / "pc_a"
    src_b = tmp_path / "pc_b"
    out_root = tmp_path / "out"
    src_a.mkdir()
    src_b.mkdir()

    doc_seat0 = _make_replay_doc(session_id="pcA-s1", game_id="game-0001", my_seat=0, device_id="dev_a", won=False)
    # Same table action flow recorded from partner seat 2 on PC B (different local game_id)
    doc_seat2 = _make_replay_doc(session_id="pcB-s9", game_id="game-0007", my_seat=2, device_id="dev_b", won=False)
    doc_seat2["actions"] = doc_seat0["actions"]  # identical public table sequence

    (src_a / "g1.json").write_text(json.dumps(doc_seat0, ensure_ascii=False), encoding="utf-8")
    (src_b / "g7.json").write_text(json.dumps(doc_seat2, ensure_ascii=False), encoding="utf-8")

    rc = cli_main([
        "--output-root", str(out_root),
        "analyze",
        "--source", f"pcA={src_a}",
        "--source", f"pcB={src_b}",
        "--batch-id", "duo_group_test",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["games_selected"] == 2
    assert out["independent_match_groups"] == 1  # Two perspectives grouped as 1 independent table!


def test_joker_token_normalization_and_d12_zero_false_alarm(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """L0-2 regression: JOKER_SMALL / JOKER_BIG wire labels and physical top1_cards must never trigger false D12."""
    assert normalize_llm_card_token("JOKER_SMALL") == "BJ"
    assert normalize_llm_card_token("joker_small") == "BJ"
    assert normalize_llm_card_token("JOKER_BIG") == "RJ"
    assert normalize_llm_card_token("joker_big") == "RJ"
    assert normalize_llm_card_token("BJ") == "BJ"
    assert normalize_llm_card_token("RJ") == "RJ"

    hand_lbls = ["BJ", "BJ", "RJ", "RJ", "S3", "H4", "C5", "D6"]
    legal = enumerate_legal_actions(hand_lbls, 2).actions

    act_bj, r_bj = match_action_to_legal(kind="single", cards=["JOKER_SMALL"], legal_actions=legal, hand_labels=hand_lbls, level_int=2)
    assert act_bj is not None and act_bj.kind == "Single" and act_bj.cards == ("BJ",) and r_bj.startswith("ok")

    act_rj, r_rj = match_action_to_legal(kind="single", cards=["JOKER_BIG"], legal_actions=legal, hand_labels=hand_lbls, level_int=2)
    assert act_rj is not None and act_rj.kind == "Single" and act_rj.cards == ("RJ",) and r_rj.startswith("ok")

    act_pair, _ = match_action_to_legal(
        kind="pair", cards=["JOKER_SMALL", "JOKER_SMALL"], legal_actions=legal, hand_labels=hand_lbls, level_int=2
    )
    assert act_pair is not None and act_pair.kind == "Pair" and act_pair.cards == ("BJ", "BJ")

    act_fk, _ = match_action_to_legal(
        kind="rocket",
        cards=["JOKER_SMALL", "JOKER_SMALL", "JOKER_BIG", "JOKER_BIG"],
        legal_actions=legal,
        hand_labels=hand_lbls,
        level_int=2,
    )
    assert act_fk is not None and act_fk.kind == "FourKings"

    # End-to-end replay test: model recommends RJ via JOKER_BIG label (both with top1_cards and labels-only fallback)
    doc = _make_replay_doc(session_id="sess_joker", game_id="game-joker-1", won=True, trigger_opp_runaway_bomb_pass=False)
    # Replace step 0 with playing RJ (0x0F is in _build_full_27_hand_with_bomb_and_wilds())
    rj_code = _c(0, 15, 0)
    assert rj_code in doc["my_initial_hand"]
    doc["actions"][0]["cards"] = [rj_code]
    doc["actions"][0]["combo_type"] = 1
    doc["decisions"][0]["top1_kind"] = "single"
    doc["decisions"][0]["top1_cards"] = [rj_code]
    doc["decisions"][0]["top1_labels"] = ["JOKER_BIG"]
    doc["decisions"][0]["candidates"] = [
        {"rank": 1, "kind": "single", "cards": [rj_code], "labels": ["JOKER_BIG"], "score": 3.5}
    ]

    # Also construct a distinct labels-only game (top1_cards=[], different deck copy of RJ so not deduped)
    doc_labels_only = json.loads(json.dumps(doc))
    doc_labels_only["game_id"] = "game-joker-2"
    rj_code_d1 = _c(0, 15, 1)
    assert rj_code_d1 in doc_labels_only["my_initial_hand"]
    doc_labels_only["actions"][0]["cards"] = [rj_code_d1]
    doc_labels_only["decisions"][0]["top1_cards"] = []
    doc_labels_only["decisions"][0]["candidates"] = [
        {"rank": 1, "kind": "single", "cards": [], "labels": ["JOKER_BIG"], "score": 3.5}
    ]

    replays_dir = tmp_path / "replays_joker" / "sess_joker"
    replays_dir.mkdir(parents=True)
    (replays_dir / "game-joker-1.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    (replays_dir / "game-joker-2.json").write_text(json.dumps(doc_labels_only, ensure_ascii=False), encoding="utf-8")

    out_root = tmp_path / "out_joker"
    rc = cli_main([
        "--output-root", str(out_root),
        "analyze",
        "--replays-dir", str(tmp_path / "replays_joker"),
        "--batch-id", "joker_d12_test",
    ])
    assert rc == 0
    capsys.readouterr()

    decisions = read_jsonl(out_root / "joker_d12_test" / "01_data" / "decisions.jsonl")
    step0_decs = [d for d in decisions if d["step"] == 0]
    assert len(step0_decs) == 2
    for d in step0_decs:
        assert d["execution_status"] == "matched_top1"
        assert d["top1_matched_actual"] is True
        assert "D12_deviated_from_top1" not in d["l1_flags"]
        assert any("model_top1" in rep["roles"] for rep in d["representatives"])


def test_d12_partner_unreconciled_zero_lag_no_false_positive_and_real_failure_flagged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Zero-lag partner sync (`use_shared_model=True`, `partner_reason in ('ok', 'partner_finished')`,
    `partner_reconciled=False`) must NOT trigger D12_partner_unreconciled or L0_EXECUTION_OR_SYNC."""
    from tools.match_review.analyzer import classify_partner_obs_mode
    from tools.match_review.report import _infer_layer_attribution

    # 1. Direct unit coverage of classify_partner_obs_mode & _infer_layer_attribution
    assert classify_partner_obs_mode(
        {"use_shared_model": True, "partner_reason": "ok", "partner_reconciled": False}
    ) == ("shared_active", False)
    assert classify_partner_obs_mode(
        {"use_shared_model": True, "partner_reason": "partner_finished", "partner_reconciled": False}
    ) == ("shared_active", False)
    assert classify_partner_obs_mode(
        {"use_shared_model": True, "partner_reason": "reconciled_ok", "partner_reconciled": True}
    ) == ("shared_active", False)
    # Solo game without pairing -> single_view, no D12 failure
    assert classify_partner_obs_mode(
        {"use_shared_model": False, "partner_reason": "missing", "partner_reconciled": False},
        game_is_paired=False,
    ) == ("single_view", False)
    # Paired game dropping to single-view -> sync failure
    assert classify_partner_obs_mode(
        {"use_shared_model": False, "partner_reason": "missing", "partner_reconciled": False},
        game_is_paired=True,
    ) == ("shared_unreconciled", True)
    # Explicit alignment/degradation failure -> sync failure even without other paired turns
    assert classify_partner_obs_mode(
        {"use_shared_model": False, "partner_reason": "rtt_reconcile_failed", "partner_reconciled": False},
        game_is_paired=False,
    ) == ("shared_unreconciled", True)
    assert classify_partner_obs_mode(
        {"use_shared_model": False, "partner_reason": "deal_ts_mismatch", "partner_reconciled": False},
        game_is_paired=False,
    ) == ("shared_unreconciled", True)

    layer_ok, _ = _infer_layer_attribution(
        {
            "execution_status": "matched_top1",
            "partner_obs_mode": "shared_active",
            "decision_meta": {
                "use_shared_model": True,
                "partner_reason": "ok",
                "partner_reconciled": False,
                "blade_triggered": False,
            },
        },
        "D05",
    )
    assert layer_ok == "L3_BASE_POLICY_CANDIDATE"

    layer_fail, _ = _infer_layer_attribution(
        {
            "execution_status": "matched_top1",
            "partner_obs_mode": "shared_unreconciled",
            "decision_meta": {
                "use_shared_model": False,
                "partner_reason": "rtt_reconcile_failed",
                "partner_reconciled": False,
            },
        },
        "D05",
    )
    assert layer_fail == "L0_EXECUTION_OR_SYNC"

    # 2. End-to-end replay analyze across 4 distinct games:
    #    (a) zero-lag healthy ("ok" + "partner_finished", partner_reconciled=False) -> NO D12_partner_unreconciled
    #    (b) solo un-paired ("missing", all turns single_view) -> NO D12_partner_unreconciled
    #    (c) paired game with explicit sync failure ("rtt_reconcile_failed") -> YES D12_partner_unreconciled
    #    (d) paired game with mid-game packet drop ("missing" while another turn is shared) -> YES D12_partner_unreconciled
    replays_dir = tmp_path / "replays_d12" / "sess_d12"
    replays_dir.mkdir(parents=True)

    doc_zero_lag = _make_replay_doc(session_id="sess_d12", game_id="g-zero-lag", won=True, trigger_opp_runaway_bomb_pass=False)
    doc_zero_lag["level"] = 2
    doc_zero_lag["decisions"][0]["decision_meta"].update({
        "use_shared_model": True,
        "partner_reason": "ok",
        "partner_reconciled": False,
    })
    doc_zero_lag["decisions"][1]["decision_meta"].update({
        "use_shared_model": True,
        "partner_reason": "partner_finished",
        "partner_reconciled": False,
    })

    doc_solo = _make_replay_doc(session_id="sess_d12", game_id="g-solo", won=False, trigger_opp_runaway_bomb_pass=True)
    doc_solo["level"] = 3
    for d in doc_solo["decisions"]:
        d["decision_meta"].update({
            "use_shared_model": False,
            "partner_reason": "missing",
            "partner_reconciled": False,
        })

    doc_fail = _make_replay_doc(session_id="sess_d12", game_id="g-fail", won=False, trigger_opp_runaway_bomb_pass=False)
    doc_fail["level"] = 4
    doc_fail["decisions"][0]["decision_meta"].update({
        "use_shared_model": False,
        "partner_reason": "rtt_reconcile_failed",
        "partner_reconciled": False,
    })
    doc_fail["decisions"][1]["decision_meta"].update({
        "use_shared_model": True,
        "partner_reason": "ok",
        "partner_reconciled": False,
    })

    doc_drop = _make_replay_doc(session_id="sess_d12", game_id="g-drop", won=True, trigger_opp_runaway_bomb_pass=True)
    doc_drop["level"] = 5
    doc_drop["decisions"][0]["decision_meta"].update({
        "use_shared_model": True,
        "partner_reason": "ok",
        "partner_reconciled": False,
    })
    doc_drop["decisions"][1]["decision_meta"].update({
        "use_shared_model": False,
        "partner_reason": "missing",
        "partner_reconciled": False,
    })

    for fname, d in (
        ("g-zero-lag.json", doc_zero_lag),
        ("g-solo.json", doc_solo),
        ("g-fail.json", doc_fail),
        ("g-drop.json", doc_drop),
    ):
        (replays_dir / fname).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")

    out_root = tmp_path / "out_d12"
    rc = cli_main([
        "--output-root", str(out_root),
        "analyze",
        "--replays-dir", str(tmp_path / "replays_d12"),
        "--batch-id", "d12_sync_test",
    ])
    assert rc == 0
    capsys.readouterr()

    games = {g["game_id"]: g for g in read_jsonl(out_root / "d12_sync_test" / "01_data" / "games.jsonl")}
    all_decs = read_jsonl(out_root / "d12_sync_test" / "01_data" / "decisions.jsonl")

    def _decs_for(gid: str) -> list[dict[str, Any]]:
        uid = games[gid]["game_uid"]
        return [d for d in all_decs if d["game_uid"] == uid and d["decision_meta"]]

    for d in _decs_for("g-zero-lag"):
        assert d["partner_obs_mode"] == "shared_active"
        assert "D12_partner_unreconciled" not in d["l1_flags"]
        assert "D12" not in d["l1_dims"]

    for d in _decs_for("g-solo"):
        assert d["partner_obs_mode"] == "single_view"
        assert "D12_partner_unreconciled" not in d["l1_flags"]

    fail_decs = _decs_for("g-fail")
    assert any(
        d["decision_meta"].get("partner_reason") == "rtt_reconcile_failed"
        and d["partner_obs_mode"] == "shared_unreconciled"
        and "D12_partner_unreconciled" in d["l1_flags"]
        and "D12" in d["l1_dims"]
        for d in fail_decs
    )
    assert any(
        d["decision_meta"].get("partner_reason") == "ok"
        and d["partner_obs_mode"] == "shared_active"
        and "D12_partner_unreconciled" not in d["l1_flags"]
        for d in fail_decs
    )

    drop_decs = _decs_for("g-drop")
    assert any(
        d["decision_meta"].get("partner_reason") == "missing"
        and d["partner_obs_mode"] == "shared_unreconciled"
        and "D12_partner_unreconciled" in d["l1_flags"]
        for d in drop_decs
    )
