"""D02 core-path tests for the DanKS V3 inference core.

The layer-by-layer reference comparison (legal list -> Top10 -> features ->
logits -> final action) runs against the phase 1 frozen baseline when the
real checkpoint is present; thread count is pinned to one so float
reduction order matches the frozen reference.  Wrong-source negatives and
row-normalization semantics are self-contained.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import pytest

from guance.infrastructure.model.danks_v3.loader import (
    DanksV3LoaderError, load_onnx_selector, load_selector,
)
from guance.infrastructure.model.danks_v3.core import (
    DanksV3CoreError, RecommendationEngine, engine_label, normalize_engine_rows,
    three_field_key, to_danks_label,
)
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.models import (
    ActionCandidate,
)
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.cards import ALL_CARDS

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT / "tests/fixtures/danks_v3" / \
    "baseline_opening_seed_20261120.json"
BASELINE_NEWRET_V3 = ROOT / "tests/fixtures/danks_v3" / \
    "baseline_opening_newret_v3.json"
CHECKPOINT_PATH = Path(os.environ.get(
    "GUANCE_DANKS_CHECKPOINT", r"E:\Downloads\top10_selector_v3_online.pt"))
ONNX_FALLBACK_BUNDLES = (
    ROOT / "local_data/models/catalog/danks-v3-newretv3-hco-u000020-onnx",
    ROOT / "local_data/models/catalog/danks-v3-top10-v1-onnx",
)


def _torch_available() -> bool:
    try:
        return importlib.util.find_spec("torch") is not None
    except (ImportError, ValueError):
        return False


_real_checkpoint = pytest.mark.skipif(
    not _torch_available() or not CHECKPOINT_PATH.is_file()
    or not BASELINE.is_file() or not BASELINE_NEWRET_V3.is_file(),
    reason="torch runtime, frozen checkpoint, or baseline not available on this host")


@pytest.fixture(scope="module")
def _pinned_threads():
    if not _torch_available():
        yield
        return
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def engine(_pinned_threads, tmp_path_factory):
    if _torch_available():
        if CHECKPOINT_PATH.is_file():
            loaded = load_selector(CHECKPOINT_PATH)
        else:
            from test_danks_v3_loader import _base_payload, _save_checkpoint

            checkpoint, digest = _save_checkpoint(_base_payload(), tmp_path_factory.mktemp("selector"))
            loaded = load_selector(checkpoint, expected_sha256=digest)
        return RecommendationEngine(loaded)
    for bundle_dir in ONNX_FALLBACK_BUNDLES:
        manifest_path = bundle_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            loaded = load_onnx_selector(
                bundle_dir / manifest["artifact"],
                expected_sha256=manifest["artifact_sha256"],
            )
            return RecommendationEngine(loaded)
    pytest.skip("neither torch nor an exported .onnx DanKS V3 bundle is available")


def test_normalize_engine_rows_preserves_index_and_card_order():
    rows = [["Single", "3", ["S3"]], ["ThreeWithTwo", "5", ["S7", "S8", "S9", "H3", "D3"]]]
    candidates = normalize_engine_rows(rows)
    assert [c.index for c in candidates] == [0, 1]
    assert candidates[1].cards == ("S7", "S8", "S9", "H3", "D3")  # original order
    assert three_field_key(candidates[1]) == ("TriplePlus", "5",
                                              ("D3", "H3", "S7", "S8", "S9"))


def test_normalize_engine_rows_jokers_and_pass():
    rows = [["PASS", "PASS", "PASS"], ["Single", "B", ["SB"]], ["Single", "R", ["HR"]]]
    candidates = normalize_engine_rows(rows)
    assert candidates[0].kind == "PASS" and candidates[0].cards == ()
    assert candidates[1].kind == "Single" and candidates[1].cards == ("BJ",)
    assert candidates[2].kind == "Single" and candidates[2].cards == ("RJ",)


def test_normalize_engine_rows_rejects_bad_rows():
    with pytest.raises(DanksV3CoreError) as empty:
        normalize_engine_rows([])
    assert empty.value.code == "LEGAL_ACTIONS_EMPTY"
    for rows, code in (
        ([["Boom", "PASS", ["S3"]]], None),  # non-pass normalizing to PASS
        ([["Single", None, ["S3"]]], None),  # missing rank
        ([["Single", "3", []]], None),       # no cards
        ([["Single", "3", ["XX"]]], None),   # unnormalized label
        ([["Single", "3"]], None),           # wrong arity
    ):
        with pytest.raises(DanksV3CoreError):
            normalize_engine_rows(rows)


def test_recommend_rejects_missing_and_empty_action_sources(engine):
    hand = ["S3", "H3", "S4"]
    ctx = {"my_seat": 0, "curRank": "2", "current_kind": "Lead",
           "known_hand_cards": {"0": hand}, "public_counts": [27] * 4}
    with pytest.raises(DanksV3CoreError) as missing:
        engine.recommend(hand, ctx, None)
    assert missing.value.code == "LEGAL_ACTIONS_MISSING"
    with pytest.raises(DanksV3CoreError) as empty:
        engine.recommend(hand, ctx, [])
    assert empty.value.code == "LEGAL_ACTIONS_EMPTY"


def test_recommend_rejects_actions_outside_hand(engine):
    hand = ["S3", "H3", "S4"]
    ctx = {"my_seat": 0, "curRank": "2", "current_kind": "Lead",
           "known_hand_cards": {"0": hand}, "public_counts": [27] * 4}
    rogue = ActionCandidate(index=0, kind="Single", cards=("S5",), rank="5")
    with pytest.raises(DanksV3CoreError) as excinfo:
        engine.recommend(hand, ctx, [rogue])
    assert excinfo.value.code == "LEGAL_ACTION_NOT_IN_HAND"


def test_ranker_internal_generator_never_used_as_source(engine):
    """The deployment path must pass the engine list; the ranker's own
    ActionGenerator is a different action source and must stay unreachable."""
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval import ranker

    hand = ["S3", "H3", "S4", "H4", "S5"]
    ctx = {"my_seat": 0, "curRank": "2", "current_kind": "Lead",
           "known_hand_cards": {"0": hand}, "public_counts": [27] * 4}
    moves_rows = [["Single", "3", ["S3"]], ["Single", "3", ["H3"]],
                  ["Pair", "4", ["S4", "H4"]], ["Single", "5", ["S5"]]]
    legal = normalize_engine_rows(moves_rows)
    original = ranker.ActionGenerator.generate
    calls = []

    def spy(self, *args, **kwargs):
        calls.append(args)
        return original(self, *args, **kwargs)

    ranker.ActionGenerator.generate = spy
    try:
        result = engine.recommend(hand, ctx, legal)
    finally:
        ranker.ActionGenerator.generate = original
    assert calls == []  # the internal generator was never invoked
    assert 1 <= len(result.top10) <= 4


def test_recommend_works_with_fewer_legal_actions_than_topk(engine):
    hand = ["S3", "H3", "S4", "H4", "S5"]
    ctx = {"my_seat": 0, "curRank": "2", "current_kind": "Lead",
           "known_hand_cards": {"0": hand}, "public_counts": [27] * 4}
    legal = normalize_engine_rows([["Single", "3", ["S3"]]])
    result = engine.recommend(hand, ctx, legal)
    assert len(result.top10) == 1
    assert result.selected.kind == "Single" and result.selected.cards == ("S3",)


def test_candidate_mask_marks_slots_beyond_the_legal_list():
    """Fewer legal actions than TOPK: the mask must mark the unused slots
    invalid so the policy cannot select an empty slot."""
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.context import (
        build_context,
    )
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.ranker import (
        StructuralCandidateRanker,
    )
    from guance.infrastructure.model.danks_v3.vendor.danks.training.featurizer import (
        featurize_topk,
    )
    from guance.infrastructure.model.danks_v3.vendor.danks.training.schema import TOPK

    hand = ["S3", "H3", "S4", "H4", "S5"]
    ctx = build_context({"my_seat": 0, "curRank": "2", "current_kind": "Lead",
                         "known_hand_cards": {"0": hand},
                         "public_counts": [27] * 4})
    legal = normalize_engine_rows([["Single", "3", ["S3"]],
                                   ["Single", "3", ["H3"]],
                                   ["Pair", "4", ["S4", "H4"]],
                                   ["Single", "5", ["S5"]]])
    ranked = StructuralCandidateRanker().rank(hand, legal, ctx, top_k=TOPK)
    _state, _candidates, mask = featurize_topk(hand, ctx, ranked, top_k=TOPK)
    assert mask.shape == (TOPK,)
    assert mask.tolist() == [1.0] * len(ranked) + [0.0] * (TOPK - len(ranked))


@_real_checkpoint
def test_core_path_matches_the_frozen_baseline(engine):
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    newret_v3 = json.loads(BASELINE_NEWRET_V3.read_text(encoding="utf-8"))
    hand = list(baseline["hand_danks_labels"])
    ctx = {"my_seat": 0, "curRank": "2", "current_kind": "Lead",
           "known_hand_cards": {"0": hand}, "public_counts": [27] * 4,
           "history": [], "played_cards": []}
    engine_rows = baseline["engine_raw_action_rows"]
    legal = normalize_engine_rows(engine_rows)
    assert len(legal) == baseline["engine_legal_action_count"]
    # Layer 1: legal list identity (index, kind, rank, original card order)
    # remains frozen against the original phase 1 baseline.
    frozen_legal = baseline["engine_legal_actions"]
    for candidate, frozen in zip(legal, frozen_legal):
        assert candidate.index == frozen["index"]
        assert candidate.kind == frozen["kind"]
        assert candidate.rank == frozen["rank"]
        assert list(candidate.cards) == frozen["cards"]
    # Layer 2/3: NewRet-v3 Top10 rows and features (state/mask/history hashes
    # stay bit-identical to the phase 1 baseline; only candidates reflect NewRet-v3).
    result = engine.recommend(hand, ctx, legal)
    frozen_top = [(row["kind"], row["rank"], row["cards"], row["retrieval_score"])
                  for row in newret_v3["top10"]]
    actual_top = [(row.kind, row.rank, sorted(row.cards), row.retrieval_score)
                  for row in result.top10]
    for (kind_a, rank_a, cards_a, score_a), (kind_b, rank_b, cards_b, score_b) \
            in zip(actual_top, frozen_top):
        assert (kind_a, rank_a, cards_a) == (kind_b, rank_b, cards_b)
        assert math.isclose(score_a, score_b, abs_tol=1e-9)
    assert result.feature_sha256[0] == baseline["feature_sha256"][0]
    assert result.feature_sha256[2] == baseline["feature_sha256"][2]
    assert result.feature_sha256[3] == baseline["feature_sha256"][3]
    assert list(result.feature_sha256) == newret_v3["feature_sha256"]
    # Layer 4: logits within the frozen tolerance, argmax and final action.
    max_logit_diff = max(abs(a - b) for a, b in zip(result.logits,
                                                    newret_v3["logits"]))
    assert max_logit_diff <= 1e-5
    frozen_selected = newret_v3["selected_first_recommendation"]
    assert [result.selected.kind, result.selected.rank,
            sorted(result.selected.cards)] == frozen_selected
    assert frozen_selected == ["Pair", "6", ["H6", "S6"]]


@_real_checkpoint
def test_first_query_flag_and_repeat_ranking(engine):
    hand = ["S3", "H3", "S4", "H4", "S5"]
    ctx = {"my_seat": 0, "curRank": "2", "current_kind": "Lead",
           "known_hand_cards": {"0": hand}, "public_counts": [27] * 4}
    legal = normalize_engine_rows([["Single", "3", ["S3"]],
                                   ["Single", "3", ["H3"]],
                                   ["Pair", "4", ["S4", "H4"]],
                                   ["Single", "5", ["S5"]]])
    first = engine.recommend(hand, ctx, legal)
    repeat = engine.recommend(hand, ctx, legal)
    assert first.first_query is False  # engine fixture already ran a query
    assert repeat.first_query is False
    assert repeat.rank_ms > 0.0


def test_engine_danks_joker_roundtrip():
    assert engine_label("BJ") == "SB" and engine_label("RJ") == "HR"
    assert to_danks_label("SB") == "BJ" and to_danks_label("HR") == "RJ"
    assert engine_label("S3") == "S3" and to_danks_label("D9") == "D9"


def test_full_declaration_identity_beats_the_three_field_key():
    """Same three-field key, different wildcard assignments: the candidate
    ranking path is three-field, declaration identity is not."""
    from guance.public_state_contract import PublicDeclaration, WildAssignment

    cards = (0x35, 0x45, 0x25, 0x39, 0x49)  # C5 D5 H5 C9 D9
    natural = PublicDeclaration("FULL_HOUSE", (5, 9), 5, None, 5, cards,
        (WildAssignment(0x25, 5, "HEARTS", False),),
        canonical_action_cards=(0x35, 0x45, 0x25, 0x39, 0x49))
    club_sub = PublicDeclaration("FULL_HOUSE", (5, 9), 5, None, 5, cards,
        (WildAssignment(0x25, 5, "CLUBS", True),),
        canonical_action_cards=(0x35, 0x45, 0x25, 0x39, 0x49))
    nine_sub = PublicDeclaration("FULL_HOUSE", (9, 5), 9, None, 5, cards,
        (WildAssignment(0x25, 9, "CLUBS", True),),
        canonical_action_cards=(0x25, 0x39, 0x49, 0x35, 0x45))
    for declaration in (natural, club_sub, nine_sub):
        declaration.validate_for_level(5)
    assert natural.comparison_rank == club_sub.comparison_rank == 5
    assert natural.canonical_cards == club_sub.canonical_cards
    assert natural.wild_assignments != club_sub.wild_assignments
    assert natural.to_dict() != club_sub.to_dict()
    assert natural.comparison_rank != nine_sub.comparison_rank
    # The ranked-candidate three-field key cannot carry the assignment
    # difference; the declaration channel (phase 3 contract) must.
    candidate = ActionCandidate(index=0, kind="TriplePlus", cards=cards, rank="5")
    assert three_field_key(candidate) == ("TriplePlus", "5",
        (0x25, 0x35, 0x39, 0x45, 0x49))
    candidate_b = ActionCandidate(index=1, kind="TriplePlus", cards=cards, rank="9")
    assert three_field_key(candidate) != three_field_key(candidate_b)


def test_p0_retrieval_finish_bombs_and_suit_dedup():
    """Verify DanKS V3 Bug A (lead finish bomb), Bug B (follow finish bomb), and Bug C (suit dedup)."""
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.action_generator import ActionGenerator
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.context import build_context
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.ranker import StructuralCandidateRanker

    gen = ActionGenerator()
    ranker = StructuralCandidateRanker(max_partitions=8)

    # Bug A: level 8 free lead with 4x8 and opponent on 1 card -> Bomb ranks #1
    hand_a = ["S8", "S8", "C8", "D8"]
    ctx_a = build_context(dict(my_seat=2, curRank="8", current_kind="Lead", public_counts=[4, 1, 10, 10]))
    rows_a = ranker.rank(hand_a, list(gen.generate(hand_a, ctx_a)), ctx_a, top_k=10)
    assert rows_a and rows_a[0].action.kind == "Bomb" and len(rows_a[0].action.cards) == 4

    # Bug B: level 4 follow Single 4 with 4x7 -> Bomb ranks #1 above PASS
    hand_b = ["S7", "S7", "C7", "C7"]
    ctx_b = build_context(dict(
        my_seat=1, curRank="4", current_kind="Single", current_rank="4",
        current_size=1, last_player=0, public_counts=[4, 0, 2, 14],
    ))
    rows_b = ranker.rank(hand_b, list(gen.generate(hand_b, ctx_b)), ctx_b, top_k=10)
    assert rows_b and rows_b[0].action.kind == "Bomb" and rows_b[0].score > 1500.0

    # Bug C: suit duplicates ['DQ','CQ','HQ','DQ'] collapse cleanly to 4 distinct moves
    hand_c = ["DQ", "CQ", "HQ", "DQ"]
    ctx_c = build_context(dict(my_seat=0, curRank="2", current_kind="Lead", public_counts=[4, 10, 10, 10]))
    rows_c = ranker.rank(hand_c, list(gen.generate(hand_c, ctx_c)), ctx_c, top_k=10)
    assert len(rows_c) == 4 and rows_c[0].action.kind == "Bomb"


def test_p0_vote_split_guard_behavior(monkeypatch):
    """Vote-split guard defaults to OFF; when explicitly enabled (=1), it only
    overrides PASS in critical endgame (active opponent <= 5) for same-kind splits."""
    import numpy as np
    from types import SimpleNamespace
    from guance.infrastructure.model.danks_v3.core import (
        _select_slot_with_vote_split_guard,
        _vote_split_guard_enabled,
    )
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.context import build_context

    def _row(kind: str, rank: str, cards: tuple[str, ...]):
        return SimpleNamespace(action=ActionCandidate(index=0, kind=kind, cards=cards, rank=rank))

    monkeypatch.delenv("GUANCE_DANKS_VOTE_SPLIT_GUARD", raising=False)
    assert _vote_split_guard_enabled() is False

    # Case 1 (Regression): Early-game opponent turn (26 cards left), raw_argmax == PASS
    # with P(PASS)=0.35 and the other 9 slots split across Singles + Bombs (sum 0.65 > 0.50).
    # Default env MUST keep PASS (never mix mutually exclusive heterogeneous actions).
    early_ranked = [
        _row("PASS", "PASS", ()),
        _row("Single", "BJ", ("BJ",)),
        _row("Single", "RJ", ("RJ",)),
        _row("Single", "A", ("SA",)),
        _row("Single", "K", ("SK",)),
        _row("Single", "Q", ("SQ",)),
        _row("Bomb", "9", ("S9", "H9", "C9", "D9")),
        _row("Bomb", "T", ("ST", "HT", "CT", "DT")),
        _row("Bomb", "J", ("SJ", "HJ", "CJ", "DJ")),
        _row("Bomb", "Q", ("SQ", "HQ", "CQ", "DQ")),
    ]
    # Single sum = 0.33 (<= 0.35), Bomb sum = 0.32 (<= 0.35), total non-PASS = 0.65
    early_probs = np.array([0.35, 0.11, 0.08, 0.06, 0.05, 0.03, 0.10, 0.09, 0.07, 0.06], dtype=np.float32)
    early_logits = np.log(early_probs)
    early_mask = np.ones(10, dtype=np.float32)
    early_ctx = build_context(dict(
        my_seat=0, curRank="2", current_kind="Single", current_rank="T",
        last_player=3, public_counts=[26, 26, 27, 26],
    ))
    chosen_early_def, info_early_def = _select_slot_with_vote_split_guard(
        early_logits, early_mask, early_ranked, early_ctx
    )
    assert chosen_early_def == 0
    assert info_early_def["vote_split_override"] is False
    assert info_early_def["raw_argmax_slot"] == 0

    # Case 2: Same-kind Bomb split in critical endgame (PASS=0.41 vs Bomb QQQQ=0.34 + Bomb KKKK=0.25).
    ranked = [
        _row("PASS", "PASS", ()),
        _row("Bomb", "Q", ("SQ", "HQ", "CQ", "DQ")),
        _row("Bomb", "K", ("SK", "HK", "CK", "DK")),
    ]
    probs = np.array([0.41, 0.34, 0.25], dtype=np.float32)
    logits = np.zeros(10, dtype=np.float32)
    logits[:3] = np.log(probs)
    mask = np.zeros(10, dtype=np.float32)
    mask[:3] = 1.0
    endgame_opp_ctx = build_context(dict(
        my_seat=0, curRank="2", current_kind="StraightPair",
        last_player=3, public_counts=[12, 10, 10, 5],
    ))

    # 2a) Default env (OFF) still respects raw_argmax == PASS even in endgame.
    chosen_def, info_def = _select_slot_with_vote_split_guard(logits, mask, ranked, endgame_opp_ctx)
    assert chosen_def == 0
    assert info_def["vote_split_override"] is False

    # 2b) Explicitly enabled (=1): critical endgame + same-kind Bomb mass (0.59 > 0.41) overrides to slot 1.
    monkeypatch.setenv("GUANCE_DANKS_VOTE_SPLIT_GUARD", "1")
    assert _vote_split_guard_enabled() is True
    chosen_on, info_on = _select_slot_with_vote_split_guard(logits, mask, ranked, endgame_opp_ctx)
    assert chosen_on == 1
    assert info_on["vote_split_override"] is True
    assert info_on["vote_split_reason"] == "endgame_same_kind_gt_pass"
    assert info_on["vote_split_kind"] == "Bomb"
    assert info_on["raw_argmax_slot"] == 0

    # 2c) Explicitly enabled (=1) in early/midgame (both active opponents > 5) -> MUST NOT override PASS!
    midgame_ctx = build_context(dict(
        my_seat=0, curRank="2", current_kind="StraightPair",
        last_player=3, public_counts=[12, 10, 10, 6],
    ))
    chosen_mid, info_mid = _select_slot_with_vote_split_guard(logits, mask, ranked, midgame_ctx)
    assert chosen_mid == 0
    assert info_mid["vote_split_override"] is False

    # 2d) Explicitly enabled (=1) when one opponent finished (0) and the other still has 14 (> 5) -> MUST NOT override!
    one_finished_ctx = build_context(dict(
        my_seat=0, curRank="2", current_kind="StraightPair",
        last_player=3, public_counts=[12, 0, 10, 14],
    ))
    chosen_fin, info_fin = _select_slot_with_vote_split_guard(logits, mask, ranked, one_finished_ctx)
    assert chosen_fin == 0
    assert info_fin["vote_split_override"] is False

    # 2e) Explicitly enabled (=1) in critical endgame with cross-kind split (Single=0.33 + Bomb=0.32 > PASS=0.35,
    #     neither single kind > 0.35) -> MUST NOT mix different kinds to override PASS!
    endgame_cross_ctx = build_context(dict(
        my_seat=0, curRank="2", current_kind="Single", current_rank="T",
        last_player=3, public_counts=[10, 10, 10, 4],
    ))
    chosen_cross, info_cross = _select_slot_with_vote_split_guard(
        early_logits, early_mask, early_ranked, endgame_cross_ctx
    )
    assert chosen_cross == 0
    assert info_cross["vote_split_override"] is False

    # 2f) Explicitly enabled (=1) in critical endgame with Bomb (0.30) + StraightFlush (0.29) vs PASS (0.41):
    #     strict same action.kind aggregation MUST NOT mix Bomb and StraightFlush!
    mixed_bomb_ranked = [
        _row("PASS", "PASS", ()),
        _row("Bomb", "Q", ("SQ", "HQ", "CQ", "DQ")),
        _row("StraightFlush", "7", ("S3", "S4", "S5", "S6", "S7")),
    ]
    mixed_logits = np.zeros(10, dtype=np.float32)
    mixed_logits[:3] = np.log(np.array([0.41, 0.30, 0.29], dtype=np.float32))
    chosen_mb, info_mb = _select_slot_with_vote_split_guard(mixed_logits, mask, mixed_bomb_ranked, endgame_opp_ctx)
    assert chosen_mb == 0
    assert info_mb["vote_split_override"] is False

    # 2g) Explicitly enabled (=1) on partner trick -> MUST NOT override PASS!
    partner_ctx = build_context(dict(
        my_seat=0, curRank="2", current_kind="StraightPair",
        last_player=2, public_counts=[12, 4, 5, 10],
    ))
    chosen_p, info_p = _select_slot_with_vote_split_guard(logits, mask, ranked, partner_ctx)
    assert chosen_p == 0
    assert info_p["vote_split_override"] is False

    # Case 3: Explicit kill-switch GUANCE_DANKS_VOTE_SPLIT_GUARD=0 disables override.
    monkeypatch.setenv("GUANCE_DANKS_VOTE_SPLIT_GUARD", "0")
    chosen_off, info_off = _select_slot_with_vote_split_guard(logits, mask, ranked, endgame_opp_ctx)
    assert chosen_off == 0
    assert info_off["vote_split_override"] is False


def test_newret_v2_wild_sf_natural_bomb_and_one_step_finish():
    """Golden NewRet-v2 retrieval behaviors: 1-wild SF protection, natural
    5-bomb conservation, and 1-step finish priority."""
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.action_generator import ActionGenerator
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.context import build_context
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.ranker import StructuralCandidateRanker

    gen = ActionGenerator()
    ranker = StructuralCandidateRanker(max_partitions=8)

    # 1. 1-wild StraightFlush (H2 + S4,S5,S6,S8 -> S4..S8 SF): leading clean pair C3,D3
    #    must beat breaking the 1-wild SF with S4/S5/S6/S8 or wasting H2.
    hand_sf = ["H2", "S4", "S5", "S6", "S8", "C3", "D3", "C9", "D9", "SK", "HK"]
    ctx_sf = build_context(dict(
        my_seat=0, curRank="2", current_kind="Lead",
        known_hand_cards={"0": hand_sf}, public_counts=[len(hand_sf), 15, 15, 15],
    ))
    rows_sf = ranker.rank(hand_sf, list(gen.generate(hand_sf, ctx_sf)), ctx_sf, top_k=10)
    sf_cards = {"H2", "S4", "S5", "S6", "S8"}
    assert rows_sf[0].action.kind == "Pair"
    assert not (set(rows_sf[0].action.cards) & sf_cards)

    # 2. Natural 5-bomb (5x7) conservation: clean low pair beats splitting the 5-bomb.
    hand_b5 = ["S7", "S7", "H7", "C7", "D7", "C4", "D4", "C9", "D9", "SJ", "HJ"]
    ctx_b5 = build_context(dict(
        my_seat=0, curRank="2", current_kind="Lead",
        known_hand_cards={"0": hand_b5}, public_counts=[len(hand_b5), 15, 15, 15],
    ))
    rows_b5 = ranker.rank(hand_b5, list(gen.generate(hand_b5, ctx_b5)), ctx_b5, top_k=10)
    assert rows_b5[0].action.kind == "Pair"
    assert all(not card.endswith("7") for card in rows_b5[0].action.cards)

    # 3. 1-step finish with 1-wild StraightFlush: scores > 1500 and ranks #1.
    hand_fin = ["H2", "S4", "S5", "S6", "S8"]
    ctx_fin = build_context(dict(
        my_seat=0, curRank="2", current_kind="Lead",
        known_hand_cards={"0": hand_fin}, public_counts=[5, 10, 10, 10],
    ))
    rows_fin = ranker.rank(hand_fin, list(gen.generate(hand_fin, ctx_fin)), ctx_fin, top_k=10)
    assert rows_fin[0].action.kind == "StraightFlush"
    assert rows_fin[0].score > 1500.0


def test_newret_v3_potentials_boss_closure_opp1_alert_partner_feed_and_bomb_restraint():
    """Golden NewRet-v3 retrieval potentials: 2-step unbeatable boss closure (IESDS),
    opponent 1-card alert, partner 2-card exact-size feed, and early bomb restraint."""
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.action_generator import ActionGenerator
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.context import build_context
    from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.ranker import StructuralCandidateRanker

    gen = ActionGenerator()
    ranker = StructuralCandidateRanker(max_partitions=8)

    # 1. Two-step unbeatable boss closure: [BJ, D8] with both RJs already played ->
    #    BJ is unbeatable by any non-bomb and strictly dominates D8 (IESDS prunes D8).
    hand_boss = ["BJ", "D8"]
    ctx_boss = build_context(dict(
        my_seat=0, curRank="2", current_kind="Lead",
        known_hand_cards={"0": hand_boss}, played_cards=["RJ", "RJ"],
        public_counts=[2, 10, 10, 10],
    ))
    rows_boss = ranker.rank(hand_boss, list(gen.generate(hand_boss, ctx_boss)), ctx_boss, top_k=10)
    assert len(rows_boss) == 1
    assert rows_boss[0].action.kind == "Single" and rows_boss[0].action.cards == ("BJ",)

    # 2. Opponent 1-card alert (next_opp == 1):
    #    2a) Pure singles must lead highest single (顶大不顶小).
    hand_opp1_s = ["S4", "SK", "BJ"]
    ctx_opp1_s = build_context(dict(
        my_seat=0, curRank="2", current_kind="Lead",
        known_hand_cards={"0": hand_opp1_s}, public_counts=[3, 1, 10, 10],
    ))
    rows_opp1_s = ranker.rank(hand_opp1_s, list(gen.generate(hand_opp1_s, ctx_opp1_s)), ctx_opp1_s, top_k=10)
    assert rows_opp1_s[0].action.kind == "Single" and rows_opp1_s[0].action.cards == ("BJ",)

    #    2b) Multi-card safe lead beats beatable single into next_opp == 1.
    hand_opp1_m = ["S4", "S7", "H7"]
    ctx_opp1_m = build_context(dict(
        my_seat=0, curRank="2", current_kind="Lead",
        known_hand_cards={"0": hand_opp1_m}, public_counts=[3, 1, 10, 10],
    ))
    rows_opp1_m = ranker.rank(hand_opp1_m, list(gen.generate(hand_opp1_m, ctx_opp1_m)), ctx_opp1_m, top_k=10)
    assert rows_opp1_m[0].action.kind == "Pair" and set(rows_opp1_m[0].action.cards) == {"S7", "H7"}

    # 3. Partner 2-card exact-size feed: low Pair 3 beats 5-card Straight so partner can finish.
    hand_feed = ["S3", "H3", "S4", "C5", "D6", "H7", "S8", "C9", "DT"]
    ctx_feed = build_context(dict(
        my_seat=0, curRank="2", current_kind="Lead",
        known_hand_cards={"0": hand_feed}, public_counts=[len(hand_feed), 10, 2, 10],
    ))
    rows_feed = ranker.rank(hand_feed, list(gen.generate(hand_feed, ctx_feed)), ctx_feed, top_k=10)
    assert rows_feed[0].action.kind == "Pair" and rows_feed[0].action.rank == "3"

    # 4. Early-game unbacked bomb restraint: deep opponents (21+ cards), fragmented hand ->
    #    PASS outranks spending 4x9 bomb on an early Single A.
    hand_restraint = [
        "S9", "H9", "C9", "D9",
        "S3", "C4", "D5", "H6", "S7", "C8", "DT", "HJ", "SQ", "CK", "D3", "H4",
    ]
    ctx_restraint = build_context(dict(
        my_seat=0, curRank="2", current_kind="Single", current_rank="A",
        current_size=1, last_player=3,
        known_hand_cards={"0": hand_restraint}, public_counts=[len(hand_restraint), 22, 22, 21],
    ))
    rows_restraint = ranker.rank(
        hand_restraint, list(gen.generate(hand_restraint, ctx_restraint)), ctx_restraint, top_k=10
    )
    assert rows_restraint[0].action.kind == "PASS"
