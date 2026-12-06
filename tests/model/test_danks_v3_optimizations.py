"""Parallel partition precompute service tests (受限 A reversible optimization).

The service dispatches the ranker's per-after-hand ``generate`` calls to a
worker-process pool and serves identical results from a per-rank stash;
every failure path falls back to the vendor serial computation, so outputs
must be identical in all cases.  These tests prove that identity directly
against a plain serial partitioner, plus the fallback/flag behaviour.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from guance.infrastructure.model.danks_v3 import native_loader, optimizations
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval import native_cover
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.context import \
    RetrievalContext, build_context
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.partitioner import \
    FullSearchPartitioner
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.ranker import \
    StructuralCandidateRanker
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.action_generator import \
    ActionGenerator

ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "tests/fixtures/danks_v3"
SAMPLES = PHASE1 / "samples_32.json"
CHECKPOINT_PATH = Path(os.environ.get(
    "GUANCE_DANKS_CHECKPOINT", r"E:\Downloads\top10_selector_v3_online.pt"))
_real_checkpoint = pytest.mark.skipif(
    not CHECKPOINT_PATH.is_file() or not SAMPLES.is_file(),
    reason="frozen checkpoint or samples not on this host")


def _synthetic_hands(count: int) -> list[tuple[str, ...]]:
    base = ["S3", "S4", "S5", "S6", "S7", "S8", "S9", "ST", "SJ", "SQ",
            "SK", "SA", "S2", "H3", "H4", "H5", "H6", "H7", "H8", "H9",
            "HT", "HJ", "HQ", "HK", "C3", "C4", "C5", "C6", "C7"]
    # Remove a different card per hand so every hand is distinct (the
    # dispatch only fires when the deduplicated batch exceeds the minimum).
    hands = [tuple(base[:i] + base[i + 1:]) for i in range(count)]
    assert len(set(hands)) == count
    return hands


def _signature(partitions) -> list:
    return [(tuple(tuple(g.cards) if hasattr(g, "cards") else ()
                   for g in partition.groups), partition.mode)
            for partition in partitions]


@pytest.fixture()
def service(monkeypatch):
    """A fresh service bound to a fresh partitioner in PurePy mode; pool torn down after."""
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
    native_loader.reset_loader_cache()
    monkeypatch.setenv(optimizations.MIN_BATCH_ENV, "10")
    optimizations._SERVICE.shutdown()
    partitioner = FullSearchPartitioner(use_native_all=True)
    optimizations._SERVICE.install(partitioner)
    yield partitioner
    optimizations._SERVICE.shutdown()
    native_loader.reset_loader_cache()


def _serial_signature(hands, ctx, limit) -> dict:
    serial = FullSearchPartitioner(use_native_all=True)
    serial.set_group_priority_profile("default", serial._priority_base_by_kind,
                                      serial._priority_bomb_size_bonus)
    return {tuple(hand): _signature(serial.generate(list(hand), ctx, limit))
            for hand in hands}


def test_parallel_results_match_serial(service):
    hands = _synthetic_hands(24)
    ctx = RetrievalContext()
    serial = _serial_signature(hands, ctx, 8)
    # The enumeration hook dispatches the batch; consumption then serves the
    # identical results from the stash.
    assert service.generate_top_hand_count_window_batch(
        hands[0], hands, ctx, 8) == {}
    got = {tuple(hand): _signature(service.generate(list(hand), ctx, 8))
           for hand in hands}
    assert got == serial
    assert not optimizations._SERVICE._stash


def test_dispatch_failure_falls_back_serial(service, monkeypatch):
    hands = _synthetic_hands(24)
    ctx = RetrievalContext()
    serial = _serial_signature(hands, ctx, 8)
    monkeypatch.setattr(optimizations._SERVICE, "_dispatch",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("pool down")))
    service.generate_top_hand_count_window_batch(hands[0], hands, ctx, 8)
    got = {tuple(hand): _signature(service.generate(list(hand), ctx, 8))
           for hand in hands}
    assert got == serial


def test_consume_failure_falls_back_serial(service):
    """A batch whose payload cannot reach the workers must still produce the
    serial results through the per-hand fallback."""
    hands = _synthetic_hands(24)
    ctx = RetrievalContext()
    serial = _serial_signature(hands, ctx, 8)

    class Unpicklable:
        def __reduce__(self):  # pragma: no cover - failure injection
            raise TypeError("not picklable")

    service.generate_top_hand_count_window_batch(
        hands[0], hands, Unpicklable(), 8)
    got = {tuple(hand): _signature(service.generate(list(hand), ctx, 8))
           for hand in hands}
    assert got == serial


def test_small_batch_stays_serial(service):
    hands = _synthetic_hands(5)
    ctx = RetrievalContext()
    serial = _serial_signature(hands, ctx, 8)
    service.generate_top_hand_count_window_batch(hands[0], hands, ctx, 8)
    assert not optimizations._SERVICE._stash
    got = {tuple(hand): _signature(service.generate(list(hand), ctx, 8))
           for hand in hands}
    assert got == serial


def test_env_disable_keeps_serial(monkeypatch):
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
    native_loader.reset_loader_cache()
    monkeypatch.setenv(optimizations.PARALLEL_ENV, "0")
    monkeypatch.setenv(optimizations.MIN_BATCH_ENV, "10")
    optimizations._SERVICE.shutdown()
    partitioner = FullSearchPartitioner(use_native_all=True)
    optimizations._SERVICE.install(partitioner)
    hands = _synthetic_hands(24)
    ctx = RetrievalContext()
    serial = _serial_signature(hands, ctx, 8)
    partitioner.generate_top_hand_count_window_batch(hands[0], hands, ctx, 8)
    assert not optimizations._SERVICE._stash
    got = {tuple(hand): _signature(partitioner.generate(list(hand), ctx, 8))
           for hand in hands}
    assert got == serial


def test_generate_all_never_serves_stash(service, monkeypatch):
    # The stash-serving guard is what is under test here; force the parallel
    # path on even when an inherited environment disabled the flag.
    monkeypatch.setenv(optimizations.PARALLEL_ENV, "1")
    hands = _synthetic_hands(24)
    ctx = RetrievalContext()
    # generate_all exhaustively enumerates partitions - keep the hands small.
    small = [hand[:8] for hand in hands]
    serial = _serial_signature(small, ctx, None)
    service.generate_top_hand_count_window_batch(hands[0], hands, ctx, 8)
    assert optimizations._SERVICE._stash
    got = {tuple(hand): _signature(service.generate(list(hand), ctx, None))
           for hand in small}
    assert got == serial
    assert optimizations._SERVICE._stash


def test_uninstall_restores_vendor_methods(service):
    hands = _synthetic_hands(24)
    ctx = RetrievalContext()
    serial = _serial_signature(hands, ctx, 8)
    optimizations._SERVICE.uninstall(service)
    assert not getattr(service, "_guance_parallel_installed", False)
    got = {tuple(hand): _signature(service.generate(list(hand), ctx, 8))
           for hand in hands}
    assert got == serial


@pytest.mark.parametrize("level", ["5", "A", "2"])
def test_bounded_exhaustive_search_preserves_rank_and_tie_order(level, monkeypatch):
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
    native_loader.reset_loader_cache()
    monkeypatch.setenv(optimizations.PARALLEL_ENV, "1")
    monkeypatch.setenv("DANKS_PARTITION_HAND_COUNT_WINDOW", "-1")
    base = ("S3", "S4", "S5", "S6", "S7", "H5", "H5", "C3", "D4",
            "C5", "D6", "D7", "D8", "C8", "C9", "C9", "BJ", "RJ")
    ctx = RetrievalContext(cur_rank=level, remaining_detail={"RJ": 0})
    reference = FullSearchPartitioner(use_native_all=True)
    bounded = FullSearchPartitioner(use_native_all=True)
    for hand in (base, base[:-1], base[:13], base[2:]):
        expected = reference.generate(hand, ctx, 8)
        assert len(expected) == 8
        assert optimizations._bounded_generate(bounded, bounded.generate, hand, ctx, 8) == expected


def test_bounded_generate_preserves_natural_asset_seeds_and_recursive_residuals(monkeypatch):
    """NewRet-v2 regression: _bounded_generate and wrapped generate_top must
    inject Seed A/B/C on 12..18 card hands and keep recursive residual calls pruned."""
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
    native_loader.reset_loader_cache()
    monkeypatch.setenv(optimizations.PARALLEL_ENV, "1")
    monkeypatch.setenv("DANKS_PARTITION_HAND_COUNT_WINDOW", "-1")

    # 14-card hand with overlapping 4-bomb (4x4), natural SF (S3..S7), and 1-wild SF (H2)
    hand_14 = ("H2", "S3", "S4", "S5", "S6", "S7", "C4", "D4", "H4",
               "S9", "C9", "D9", "H9", "SK")
    # 22-card hand whose Seed A/C lock leaves a 17-card residual hitting recursive generate_top
    hand_22 = ("H2", "S3", "S4", "S5", "S6", "S7", "C4", "D4", "H4",
               "S9", "C9", "D9", "H9", "ST", "CT", "DJ", "HJ", "SQ",
               "CQ", "SK", "DK", "SA")
    ctx = RetrievalContext(cur_rank="2")

    ref = FullSearchPartitioner(use_native_all=True)
    opt = FullSearchPartitioner(use_native_all=True)
    optimizations._SERVICE.install(opt)
    try:
        for hand in (hand_14, hand_22):
            expected = ref.generate(hand, ctx, 8)
            got = opt.generate(hand, ctx, 8)
            assert _signature(got) == _signature(expected)
    finally:
        optimizations._SERVICE.uninstall(opt)
        optimizations._SERVICE.shutdown()


def test_native_batch_non_monotone_sf_seed_parity_and_no_env_leak(monkeypatch):
    """When verified local .pyd extensions are active, native batch paths must
    match pure Python on non-monotone wild-SF hands and never leak env defaults."""
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "auto")
    native_loader.reset_loader_cache()
    if not native_cover.available():
        pytest.skip("local verified native extensions not staged")

    cases = [
        ("2", ["H2", "H3", "H4", "H5", "H6", "H7", "S7", "C7", "D7", "D9", "D9", "C9", "S9", "SJ", "SQ", "SK"]),
        ("5", ["H5", "H3", "H4", "H6", "H7", "S5", "S6", "S7", "S8", "S9", "CT", "DT", "HT", "ST", "CJ", "DJ"]),
    ]
    gen = ActionGenerator()
    for cur_rank, hand in cases:
        ctx = build_context({
            "curRank": cur_rank, "my_seat": 0, "current_kind": "Lead",
            "known_hand_cards": {"0": hand}, "public_counts": [len(hand), 15, 15, 15],
        })
        legal = list(gen.generate(hand, ctx))

        before_env = {k: os.environ.get(k) for k in optimizations._NATIVE_BATCH_DEFAULTS}
        monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "1")
        native_loader.reset_loader_cache()
        ranker_nat = StructuralCandidateRanker(partitioner=FullSearchPartitioner())
        optimizations.install_parallel_partitions(ranker_nat)
        res_nat = ranker_nat.rank(hand, legal, ctx, top_k=10)
        after_env = {k: os.environ.get(k) for k in optimizations._NATIVE_BATCH_DEFAULTS}
        assert after_env == before_env

        monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
        monkeypatch.setenv(optimizations.PARALLEL_ENV, "0")
        native_loader.reset_loader_cache()
        ranker_py = StructuralCandidateRanker(partitioner=FullSearchPartitioner())
        res_py = ranker_py.rank(hand, legal, ctx, top_k=10)

        sig_nat = [(c.action.kind, c.action.rank, tuple(c.action.cards), round(c.score, 9)) for c in res_nat]
        sig_py = [(c.action.kind, c.action.rank, tuple(c.action.cards), round(c.score, 9)) for c in res_py]
        assert sig_nat == sig_py


def test_native_toggle_and_prewarm_skips_pool_when_native_active(monkeypatch):
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "auto")
    native_loader.reset_loader_cache()
    if not native_cover.available():
        pytest.skip("local verified native extensions not staged")

    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "1")
    native_loader.reset_loader_cache()
    assert native_cover.available() is True
    optimizations.shutdown_parallel_partitions()
    assert optimizations.prewarm_parallel_partitions() is False
    assert optimizations._SERVICE._executor is None

    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
    native_loader.reset_loader_cache()
    assert native_cover.available() is False

    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "1")
    native_loader.reset_loader_cache()
    assert native_cover.available() is True


@_real_checkpoint
def test_all_38_samples_parallel_serial_candidate_identity(tmp_path: Path, monkeypatch):
    """The heavyweight equivalence proof: every frozen sample's full display
    candidates (kind, cards, exact score) must be identical with the
    PurePy parallel optimization enabled and disabled."""
    from test_danks_v3_provider import (_facts, build_bundle, DanksV3Advisor)
    from guance.contracts import (CanonicalPublicGameView,
                                  CurrentWinningDeclarationFact)
    from guance.public_state_contract import PublicDeclaration

    samples = json.loads(SAMPLES.read_text(encoding="utf-8"))

    def facts_for(row):
        obs = row["observation"]
        cf = row.get("current_winning_declaration_fact") or {}
        if not obs["free_lead"] and cf.get("status") == "known":
            return _facts(current_winning_declaration=CurrentWinningDeclarationFact(
                status="known",
                declaration=PublicDeclaration.from_dict(cf["declaration"])))
        return _facts(current_winning_declaration=CurrentWinningDeclarationFact(
            status="absent"))

    def run_all(flag: str) -> dict:
        monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
        native_loader.reset_loader_cache()
        monkeypatch.setenv(optimizations.PARALLEL_ENV, flag)
        bundle = build_bundle(CHECKPOINT_PATH, tmp_path / f"bundle-{flag}")
        advisor = DanksV3Advisor(bundle, requested_device="cpu")
        advisor.load()
        out = {}
        for row in samples["samples"]:
            view = CanonicalPublicGameView.from_dict(row["observation"])
            result = advisor.recommend(view, row["sample_id"],
                                       declared_facts=facts_for(row))
            out[row["sample_id"]] = [(c.kind, tuple(c.cards), c.score)
                                     for c in result.candidates]
        advisor.close()
        return out

    try:
        serial = run_all("0")
        parallel = run_all("1")
    finally:
        optimizations._SERVICE.shutdown()
        native_loader.reset_loader_cache()
    assert parallel == serial


def test_prewarm_task_is_picklable_and_shutdown_stops_keepalive(monkeypatch):
    import pickle

    # Must be picklable for Windows spawn multiprocessing.
    assert pickle.loads(pickle.dumps(optimizations._pool_warm_task)) is optimizations._pool_warm_task

    monkeypatch.setenv(optimizations.PARALLEL_ENV, "1")
    monkeypatch.setenv(optimizations.WORKERS_ENV, "2")
    monkeypatch.setattr(optimizations._SERVICE, "_native_available", lambda: False)
    optimizations.shutdown_parallel_partitions()
    try:
        assert optimizations.prewarm_parallel_partitions() is True
        keepalive = optimizations._SERVICE._keepalive
        assert keepalive is not None and keepalive.is_alive()
    finally:
        optimizations.shutdown_parallel_partitions()

    assert optimizations._SERVICE._executor is None
    assert optimizations._SERVICE._keepalive is None
    assert keepalive is not None and not keepalive.is_alive()


def test_native_loader_hot_cache_avoids_repeated_disk_verification(monkeypatch):
    """After initial atomic verification, repeated load_native_extension() calls
    must serve from memory in O(1) without re-running disk resolve/stat checks,
    while still honoring env switches and reset_loader_cache()."""
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "auto")
    native_loader.reset_loader_cache()
    if not native_cover.available():
        pytest.skip("local verified native extensions not staged")

    native_loader.reset_loader_cache()
    verify_calls = 0
    real_verify = native_loader._verify_all_binaries

    def counting_verify(native_dir: Path):
        nonlocal verify_calls
        verify_calls += 1
        return real_verify(native_dir)

    monkeypatch.setattr(native_loader, "_verify_all_binaries", counting_verify)

    first_cover = native_loader.load_native_extension("danks_cover")
    first_actor = native_loader.load_native_extension("danks_actor_core")
    assert first_cover is not None and first_actor is not None
    assert verify_calls == 1

    # 1,000 hot-path calls must perform ZERO additional disk verifications.
    for _ in range(500):
        assert native_loader.load_native_extension("danks_cover") is first_cover
        assert native_loader.load_native_extension("danks_actor_core") is first_actor
    assert verify_calls == 1

    # Switching GUANCE_DANKS_NATIVE=0 must immediately disable native.
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
    assert native_loader.load_native_extension("danks_cover") is None
    assert native_loader.load_native_extension("danks_actor_core") is None
    assert verify_calls == 1

    # Explicit reset_loader_cache() forces a fresh atomic verification on next call.
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "1")
    native_loader.reset_loader_cache()
    assert native_loader.load_native_extension("danks_cover") is first_cover
    assert verify_calls == 2


def test_beam_batch_routes_non_monotone_subhands_to_cpp_local_beam_with_exact_parity(monkeypatch):
    """Sub-hands that break a complete natural SF while retaining a wildcard must
    route to C++ local-universe beam_batch (prepared_inputs=None) rather than
    falling back to pure-Python generate_beam_top(), with bit-exact parity."""
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "auto")
    native_loader.reset_loader_cache()
    if not native_cover.available():
        pytest.skip("local verified native extensions not staged")

    # 21-card hand with complete natural SF S4..S8 + two wildcards HQ (cur_rank=Q).
    hand = [
        "S4", "S5", "S6", "S7", "S8", "S9", "ST", "SJ", "SQ",
        "HQ", "HQ", "CQ", "DQ", "C4", "D4", "H7", "C7", "D9", "CA", "HA", "BJ",
    ]
    ctx = RetrievalContext(cur_rank="Q", current_kind="Lead", my_seat=0)
    after_hands = [
        tuple(c for i, c in enumerate(hand) if i != drop_idx)
        for drop_idx in range(9)  # dropping any card in S4..SQ creates non-monotone 1-wild SF hands
    ]

    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "1")
    native_loader.reset_loader_cache()
    part_nat = FullSearchPartitioner(use_native_all=True)
    part_nat.set_group_priority_profile("default", part_nat._priority_base_by_kind, part_nat._priority_bomb_size_bonus)
    optimizations._SERVICE.install(part_nat)

    local_calls = 0
    orig_bb = part_nat.generate_top_beam_batch._guance_original

    def spy_orig_bb(super_hand, hands, c, max_p, prepared_inputs=None, *a, **kw):
        nonlocal local_calls
        if prepared_inputs is None:
            local_calls += len(list(hands))
        return orig_bb(super_hand, hands, c, max_p, prepared_inputs, *a, **kw)

    # Re-install wrapper around spy to observe prepared_inputs=None local C++ calls.
    optimizations._SERVICE.uninstall(part_nat)
    part_nat.generate_top_beam_batch = spy_orig_bb
    optimizations._SERVICE.install(part_nat)
    try:
        prepared = part_nat._cover_search_inputs(hand, ctx, include_priority=True, include_python_buckets=False)
        with optimizations._scoped_native_batch_env():
            batch_out = part_nat.generate_top_beam_batch(hand, after_hands, ctx, 8, prepared)
    finally:
        optimizations._SERVICE.uninstall(part_nat)

    assert local_calls > 0
    assert len(batch_out) == len(set(after_hands))

    # Compare every materialized non-monotone sub-hand against pure-Python serial.
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
    native_loader.reset_loader_cache()
    part_py = FullSearchPartitioner(use_native_all=False)
    part_py.set_group_priority_profile("default", part_py._priority_base_by_kind, part_py._priority_bomb_size_bonus)
    for key in after_hands:
        got_item = batch_out[key]
        got_parts = got_item.materialize() if hasattr(got_item, "materialize") else got_item
        ref_parts = part_py.generate_top(list(key), ctx, 8)
        assert _signature(got_parts) == _signature(ref_parts)


def test_live_retrieval_budget_resolver_and_env_override(monkeypatch):
    """Live-capture requests get bounded realtime budgets (3.8s lead / 1.20s follow),
    synthetic parity requests stay unbudgeted, and env overrides work cleanly."""
    from guance.contracts import CurrentWinningDeclarationFact, DeclaredFacts
    from guance.infrastructure.model.danks_v3.provider import (
        LIVE_BUDGET_ENV,
        LIVE_FOLLOW_BUDGET_SECONDS,
        LIVE_LEAD_BUDGET_SECONDS,
        _resolve_live_retrieval_budget,
    )

    monkeypatch.delenv("DANKS_RETRIEVAL_BUDGET_SEC", raising=False)
    monkeypatch.delenv(LIVE_BUDGET_ENV, raising=False)

    live_facts = DeclaredFacts(
        schema="Guandan.DeclaredFacts.v2",
        current_winning_declaration=CurrentWinningDeclarationFact(status="absent"),
        history_origin="live_capture",
        transport_contiguous="known",
        public_history_complete="known",
        history_complete_value=True,
        transport_value=True,
    )
    synth_facts = DeclaredFacts(
        schema="Guandan.DeclaredFacts.v2",
        current_winning_declaration=CurrentWinningDeclarationFact(status="absent"),
        history_origin="synthetic_normal_entry",
        transport_contiguous="known",
        public_history_complete="known",
        history_complete_value=True,
        transport_value=True,
    )

    lead_bud = _resolve_live_retrieval_budget(free_lead=True, declared_facts=live_facts)
    follow_bud = _resolve_live_retrieval_budget(free_lead=False, declared_facts=live_facts)
    assert lead_bud is not None and lead_bud.time_budget_sec == LIVE_LEAD_BUDGET_SECONDS
    assert follow_bud is not None and follow_bud.time_budget_sec == LIVE_FOLLOW_BUDGET_SECONDS
    assert _resolve_live_retrieval_budget(free_lead=True, declared_facts=synth_facts) is None

    # Explicit disable escape hatch.
    monkeypatch.setenv(LIVE_BUDGET_ENV, "0")
    assert _resolve_live_retrieval_budget(free_lead=True, declared_facts=live_facts) is None

    # Explicit force-on works even for synthetic calls.
    monkeypatch.setenv(LIVE_BUDGET_ENV, "1")
    forced = _resolve_live_retrieval_budget(free_lead=True, declared_facts=synth_facts)
    assert forced is not None and forced.time_budget_sec == LIVE_LEAD_BUDGET_SECONDS

    # Upstream DANKS_RETRIEVAL_BUDGET_SEC takes precedence via RetrievalBudget.from_env().
    monkeypatch.setenv("DANKS_RETRIEVAL_BUDGET_SEC", "2.5")
    assert _resolve_live_retrieval_budget(free_lead=True, declared_facts=live_facts) is None


def test_recommendation_engine_clear_caches_empties_partitioner_and_ranker():
    """clear_caches() drops per-game memo caches without losing engine state."""
    from guance.infrastructure.model.danks_v3.core import RecommendationEngine

    class _DummyPart:
        def __init__(self):
            self.cleared = False
            self._minimum_effective_group_cache = {"k": 1}

        def clear_cache(self):
            self.cleared = True

    class _DummyRanker:
        def __init__(self):
            self.partitioner = _DummyPart()
            self._exact_best_cache = {"a": 1}
            self._break_penalty_cache = {"b": 2}
            self._flat_score_entry_cache = {"c": 3}
            self._native_selected_input_cache = {1: 4}
            self._stable_search_hands = {2: 5}

    eng = object.__new__(RecommendationEngine)
    eng._ranker = _DummyRanker()
    eng.clear_caches()
    assert eng._ranker.partitioner.cleared is True
    assert eng._ranker.partitioner._minimum_effective_group_cache == {}
    assert eng._ranker._exact_best_cache == {}
    assert eng._ranker._break_penalty_cache == {}
    assert eng._ranker._flat_score_entry_cache == {}
    assert eng._ranker._native_selected_input_cache == {}
    assert eng._ranker._stable_search_hands == {}


def test_vendored_generate_top_native_batch_augments_natural_assets_directly(monkeypatch):
    """Vendored partitioner.generate_top_native_batch must run
    _augment_beam_batch_natural_assets directly (even without optimizations.py
    wrapper) on <=16 card sub-hands, store augmented covers in cache, and match
    pure-Python generate_top bit-for-bit."""
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "auto")
    native_loader.reset_loader_cache()
    if not native_cover.available():
        pytest.skip("local verified native extensions not staged")

    # 16-card super-hand with natural 4-bomb (4x4), natural 4-bomb (4x9),
    # natural SF (S3..S7), and wildcard H2 (cur_rank=2). Dropping non-SF cards
    # keeps sub-hands monotone (<=16 cards) while exercising Seed A/B/C locks.
    super_hand = [
        "H2", "S3", "S4", "S5", "S6", "S7", "C4", "D4", "H4",
        "S9", "C9", "D9", "H9", "CJ", "DJ", "SK",
    ]
    sub_hands = [
        tuple(super_hand),
        tuple(c for c in super_hand if c != "SK"),
        tuple(c for c in super_hand if c not in ("CJ", "DJ")),
        tuple(c for c in super_hand if c != "C9"),
    ]
    ctx = RetrievalContext(cur_rank="2", current_kind="Lead", my_seat=0)

    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "1")
    monkeypatch.setenv("DANKS_BOUNDED_PARTITION_CACHE_SIZE", "64")
    native_loader.reset_loader_cache()
    part_nat = FullSearchPartitioner(use_native_all=True)
    part_nat.set_group_priority_profile("default", part_nat._priority_base_by_kind, part_nat._priority_bomb_size_bonus)

    aug_calls = 0
    real_aug = part_nat._augment_beam_batch_natural_assets

    def spy_aug(*args, **kwargs):
        nonlocal aug_calls
        aug_calls += 1
        return real_aug(*args, **kwargs)

    monkeypatch.setattr(part_nat, "_augment_beam_batch_natural_assets", spy_aug)
    # First call populates cache after augmentation; second call serves from cache.
    out_first = part_nat.generate_top_native_batch(super_hand, sub_hands, ctx, 8)
    out_cached = part_nat.generate_top_native_batch(super_hand, sub_hands, ctx, 8)
    assert aug_calls == 1
    assert len(out_first) == len(sub_hands)
    assert set(out_first.keys()) == set(out_cached.keys())

    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
    monkeypatch.setenv(optimizations.PARALLEL_ENV, "0")
    native_loader.reset_loader_cache()
    part_py = FullSearchPartitioner(use_native_all=False)
    part_py.set_group_priority_profile("default", part_py._priority_base_by_kind, part_py._priority_bomb_size_bonus)
    for key, got_item in out_first.items():
        got_parts = got_item.materialize() if hasattr(got_item, "materialize") else got_item
        cached_item = out_cached[key]
        cached_parts = cached_item.materialize() if hasattr(cached_item, "materialize") else cached_item
        ref_parts = part_py.generate_top(list(key), ctx, 8)
        assert _signature(got_parts) == _signature(cached_parts)
        assert [(tuple(g.cards for g in p.groups)) for p in got_parts] == [
            (tuple(g.cards for g in p.groups)) for p in ref_parts
        ]
