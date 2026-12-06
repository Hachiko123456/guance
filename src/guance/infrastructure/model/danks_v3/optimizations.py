"""Deployment-side reversible, semantics-equivalent optimizations (受限 A + B1).

The vendored retrieval subset stays faithful to upstream; deployment-side
acceleration and parity guards live here and are reversible by environment flag:

1. **B1 Native C++ path** (when verified local ``.pyd`` extensions are active):
   - ``ParallelPartitionService`` stays dormant (zero child worker pool).
   - ``ranker.rank`` runs under a scoped (non-leaking) ``BEAM_BATCH`` default
     preset unless the caller explicitly overrides individual ``DANKS_NATIVE_*``
     variables.
   - ``partitioner.generate_top_native_batch`` is wrapped to filter rare
     non-monotone SF-breaking sub-hands onto exact local ``generate_top``;
     Seed A/B/C natural bomb & 1-wild StraightFlush locks are now applied
     directly inside vendored ``generate_top_native_batch`` before caching.

2. **Pure Python path** (when ``GUANCE_DANKS_NATIVE=0`` or local binaries are
   absent):
   - ``_bounded_generate`` prunes ``12 <= len(hand) <= exhaustive_top_threshold``
     exact-cover searches AND invokes ``_augment_with_natural_asset_partitions``
     (respecting ``_allow_asset_seed`` and ``_top_cache``).
   - Both ``partitioner.generate`` and default ``partitioner.generate_top``
     calls (including recursive ``_allow_asset_seed=False`` calls from
     ``_augment_with_natural_asset_partitions`` on 12–18 card residuals) route
     through ``_bounded_generate``.
   - ``ParallelPartitionService`` dispatches large after-hand batches to a
     persistent worker-process pool; ``GUANCE_DANKS_PARTITION_PARALLEL=0`` or
     any pool failure restores the exact vendor serial path.
"""
from __future__ import annotations

from contextlib import contextmanager
from collections import Counter
import multiprocessing
import os
import threading
import time
from bisect import insort
from concurrent.futures import Future, ProcessPoolExecutor
from functools import lru_cache
from math import ulp
from typing import Any, Iterator

from .vendor.danks.retrieval.cards import SUITS, STRAIGHT_RANKS, heart_level_card, normalize_cards

PARALLEL_ENV = "GUANCE_DANKS_PARTITION_PARALLEL"
WORKERS_ENV = "GUANCE_DANKS_PARTITION_PARALLEL_WORKERS"
MIN_BATCH_ENV = "GUANCE_DANKS_PARTITION_PARALLEL_MIN_BATCH"

# Verified bit-exact native beam-batch preset (reduces 27-card opening from
# ~8.7s to ~1.2s while preserving 100% Top-10 and score identity with pure
# Python). Applied only inside rank() when native_cover.available() is True
# and only for keys not explicitly set by the caller.
_NATIVE_BATCH_DEFAULTS: dict[str, str] = {
    "DANKS_NATIVE_BATCH_INCLUDE_BEFORE_HAND": "1",
    "DANKS_NATIVE_BEAM_BATCH": "1",
    "DANKS_NATIVE_BEAM_SUPER_BATCH": "1",
    "DANKS_NATIVE_BATCH_REUSE_COVER_INPUTS": "1",
    "DANKS_DEFER_SELECTED_PARTITIONS": "1",
    "DANKS_NATIVE_SELECT_SMALL_TOP_COVERS": "0",
    "DANKS_NATIVE_ID_POSTPROCESS": "0",
}
_NATIVE_ENV_LOCK = threading.RLock()


def _enabled() -> bool:
    return os.environ.get(PARALLEL_ENV, "1").strip().lower() in {
        "1", "true", "yes", "on"}


def _worker_count() -> int:
    override = os.environ.get(WORKERS_ENV, "").strip()
    if override:
        try:
            return max(2, int(override))
        except ValueError:
            pass
    return max(2, min(8, (os.cpu_count() or 4) - 1))


def _min_batch() -> int:
    try:
        return int(os.environ.get(MIN_BATCH_ENV, "48"))
    except ValueError:
        return 48


@contextmanager
def _scoped_native_batch_env() -> Iterator[None]:
    """Temporarily apply native BEAM_BATCH defaults without leaking os.environ."""
    with _NATIVE_ENV_LOCK:
        injected: list[str] = []
        for key, value in _NATIVE_BATCH_DEFAULTS.items():
            if key not in os.environ:
                os.environ[key] = value
                injected.append(key)
        try:
            yield
        finally:
            for key in injected:
                os.environ.pop(key, None)


def _install_replica_bounded_top(partitioner: Any) -> None:
    """Ensure recursive generate_top calls inside pool workers also stay pruned."""
    original_generate_top = partitioner.generate_top

    def generate_top(
        hand_cards,
        ctx,
        max_partitions=8,
        *,
        deadline=None,
        precomputed_groups=None,
        beam_width_override=None,
        exhaustive_threshold_override=None,
        _allow_asset_seed=True,
    ):
        if (
            deadline is None
            and precomputed_groups is None
            and (beam_width_override is None or int(beam_width_override) == partitioner.beam_width)
            and (
                exhaustive_threshold_override is None
                or int(exhaustive_threshold_override) == partitioner.exhaustive_top_threshold
            )
        ):
            return _bounded_generate(
                partitioner,
                lambda h, c, lim: original_generate_top(
                    h,
                    c,
                    lim,
                    deadline=deadline,
                    precomputed_groups=precomputed_groups,
                    beam_width_override=beam_width_override,
                    exhaustive_threshold_override=exhaustive_threshold_override,
                    _allow_asset_seed=_allow_asset_seed,
                ),
                hand_cards,
                ctx,
                max_partitions,
                _allow_asset_seed=_allow_asset_seed,
            )
        return original_generate_top(
            hand_cards,
            ctx,
            max_partitions,
            deadline=deadline,
            precomputed_groups=precomputed_groups,
            beam_width_override=beam_width_override,
            exhaustive_threshold_override=exhaustive_threshold_override,
            _allow_asset_seed=_allow_asset_seed,
        )

    partitioner.generate_top = generate_top


def _pool_init() -> None:
    """Child-side warm task reserved for explicit pool materialization."""
    from .vendor.danks.retrieval.partitioner import FullSearchPartitioner  # noqa: F401


def _pool_warm_task(hold_seconds: float = 0.25) -> None:
    """Top-level picklable warm task for Windows spawn executors."""
    _pool_init()
    if hold_seconds > 0.0:
        time.sleep(hold_seconds)


def _pool_generate_batch(payload: tuple) -> list:
    """Worker body: rebuild a fresh partitioner replica and serve a chunk.

    The replica uses the reference constructor defaults plus the main
    instance's group-priority profile - the only mutable configuration the
    partition search reads.  Its ``generate_top`` is wrapped identically so
    recursive Seed A/B/C residual calls on 12-18 cards also stay pruned.
    """
    profile_name, base_by_kind, bomb_bonus, ctx, partition_limit, hands = payload
    from .vendor.danks.retrieval.partitioner import FullSearchPartitioner
    replica = FullSearchPartitioner(use_native_all=True)
    replica.set_group_priority_profile(profile_name, base_by_kind, bomb_bonus)
    _install_replica_bounded_top(replica)
    return [replica.generate(hand, ctx, partition_limit) for hand in hands]


def _bounded_generate(
    partitioner,
    reference,
    hand,
    ctx,
    limit,
    *,
    _allow_asset_seed: bool = True,
):
    """Prune expensive pure-Python 12..18-card exact cover while preserving Seed A/B/C."""
    from .vendor.danks.retrieval.partitioner import FullSearchPartitioner, _subtract_local_sparse

    if (not isinstance(partitioner, FullSearchPartitioner)
            or not isinstance(hand, (tuple, list))
            or not isinstance(limit, int) or limit < 1):
        return reference(hand, ctx, limit)
    count = len(hand)
    if (not _enabled() or count < 12
            or count > partitioner.exhaustive_top_threshold
            or partitioner._env_int("DANKS_PARTITION_HAND_COUNT_WINDOW", -1) >= 0):
        return reference(hand, ctx, limit)
    from .vendor.danks.retrieval import native_cover
    if native_cover.available():
        return reference(hand, ctx, limit)
    from .vendor.danks.retrieval.models import Partition, effective_group_cost

    cards = normalize_cards(hand)
    cache_key = (
        "top",
        "effective_hand_count_v2_asset_seed",
        limit,
        partitioner.exhaustive_top_threshold,
        partitioner.beam_width,
        -1,
        partitioner._env_int("DANKS_PARTITION_HAND_COUNT_WINDOW_MIN_HAND", 0),
        partitioner._env_int("DANKS_PARTITION_HAND_COUNT_MAX_COVERS", 512),
        bool(_allow_asset_seed),
        partitioner._partition_cache_key(cards, ctx),
    )
    cached = partitioner._cache_get(partitioner._top_cache, cache_key)
    if cached is not None:
        return list(cached)

    entries, start, groups_by_first, _ = partitioner._cover_search_inputs(
        cards, ctx, include_priority=True,
    )
    if not entries:
        return reference(hand, ctx, limit)
    groups = [entry[0] for entry in entries]
    priorities = [entry[2] for entry in entries]
    costs = [effective_group_cost(group) for group in groups]
    scores = [priority - 10.0 * cost for priority, cost in zip(priorities, costs)]
    names = [(group.kind, group.cards) for group in groups]
    # A sum of per-group scores is only used as an upper bound. Leave room for
    # round-off in both summation orders, then compare finalists by the original
    # sum(priorities) - 10 * sum(costs) and the vendor's stable ordering.
    margin = ulp(count * (10.0 + max(map(abs, priorities)))) * (4 * count + 2)
    selected = []

    def branches(state):
        first = next((index for index, value in enumerate(state) if value), None)
        if first is not None:
            for group_id in groups_by_first[first]:
                following = _subtract_local_sparse(state, entries[group_id][1])
                if following is not None:
                    yield group_id, following

    @lru_cache(maxsize=16384)
    def best_suffix(state):
        if not any(state):
            return 0.0
        return max((scores[group_id] + best_suffix(following)
                    for group_id, following in branches(state)), default=float("-inf"))

    def visit(state, cover, score):
        if len(selected) == limit and score + best_suffix(state) < -selected[-1][0] - margin:
            return
        if not any(state):
            actual = sum(priorities[i] for i in cover) - 10.0 * sum(costs[i] for i in cover)
            insort(selected, (-actual, tuple(names[i] for i in cover), cover))
            if len(selected) > limit:
                selected.pop()
            return
        children = sorted(
            branches(state),
            key=lambda item: -(scores[item[0]] + best_suffix(item[1])),
        )
        for group_id, following in children:
            visit(following, (*cover, group_id), score + scores[group_id])

    try:
        visit(start, (), 0.0)
        if not selected:
            return reference(hand, ctx, limit)
        top_parts = [Partition(tuple(groups[i] for i in cover), "full_search_all")
                     for _, _, cover in selected]
        if _allow_asset_seed:
            top_parts = partitioner._augment_with_natural_asset_partitions(
                cards,
                ctx,
                top_parts,
                max_partitions=limit,
                beam_width_override=partitioner.beam_width,
                exhaustive_threshold_override=partitioner.exhaustive_top_threshold,
            )
        partitioner._cache_put(partitioner._top_cache, cache_key, tuple(top_parts))
        return top_parts
    finally:
        best_suffix.cache_clear()


def _super_hand_complete_sf_windows(
    super_hand_cards: Any,
    ctx: Any,
) -> tuple[str | None, list[tuple[str, ...]]]:
    """Return (wild_card, complete_sf_card_sets) for monotonicity checks.

    In NewRet-v2, ``_generate_groups`` emits a 1-wild StraightFlush for a suited
    5-rank window only when one rank is absent as a natural card.  Therefore a
    sub-hand ``A <= U`` can gain a 1-wild StraightFlush absent from ``groups(U)``
    if and only if ``U`` holds both a wildcard and a complete 5-card StraightFlush
    window, and ``A`` drops one natural card of that window while keeping the
    other four plus a wildcard.  Hands without both a wildcard and a complete SF
    are strictly monotone under subsetting.
    """
    wild_card = heart_level_card(ctx.cur_rank)
    if not wild_card:
        return None, []
    counts = Counter(normalize_cards(super_hand_cards))
    if counts.get(wild_card, 0) <= 0:
        return wild_card, []
    complete_windows: list[tuple[str, ...]] = []
    for suit in SUITS:
        for start in range(0, len(STRAIGHT_RANKS) - 4):
            win_cards = tuple(f"{suit}{rank}" for rank in STRAIGHT_RANKS[start : start + 5])
            if all(counts.get(card, 0) >= 1 for card in win_cards):
                complete_windows.append(win_cards)
    return wild_card, complete_windows


def _subhand_breaks_complete_sf_with_wild(
    after_hand: tuple[str, ...],
    wild_card: str,
    complete_windows: list[tuple[str, ...]],
) -> bool:
    if not complete_windows or wild_card not in after_hand:
        return False
    present = set(after_hand)
    for win_cards in complete_windows:
        missing = 0
        for card in win_cards:
            if card == wild_card:
                continue
            if card not in present:
                missing += 1
                if missing > 1:
                    break
        if missing == 1:
            return True
    return False


def _filter_monotone_after_hands(
    super_hand_cards: Any,
    after_hands: Any,
    ctx: Any,
) -> list[tuple[str, ...]]:
    """Keep only sub-hands whose local group universe is a subset of super_hand's."""
    keys = list(dict.fromkeys(tuple(normalize_cards(cards)) for cards in after_hands))
    wild_card, complete_windows = _super_hand_complete_sf_windows(super_hand_cards, ctx)
    if not wild_card or not complete_windows:
        return keys
    return [
        key
        for key in keys
        if not _subhand_breaks_complete_sf_with_wild(key, wild_card, complete_windows)
    ]


class ParallelPartitionService:
    """Rank-scoped dispatch/stash and native parity hooks around one partitioner."""

    def __init__(self) -> None:
        self._executor: ProcessPoolExecutor | None = None
        self._stash: dict[tuple, tuple[Future, int]] = {}
        self._limit: int | None = None
        self._partitioner: Any = None
        self._keepalive: threading.Thread | None = None
        self._keepalive_stop = threading.Event()

    # -- install ----------------------------------------------------------
    def install(self, partitioner: Any) -> None:
        if getattr(partitioner, "_guance_parallel_installed", False):
            return
        original_generate = partitioner.generate
        original_generate_top = partitioner.generate_top
        original_window_batch = partitioner.generate_top_hand_count_window_batch
        original_native_batch = getattr(partitioner, "generate_top_native_batch", None)
        original_beam_batch = getattr(partitioner, "generate_top_beam_batch", None)
        service = self
        self._partitioner = partitioner

        def generate(hand_cards, ctx, max_partitions=None, *args, **kwargs):
            stash = service._stash
            if (stash and max_partitions is not None
                    and max_partitions == service._limit):
                key = tuple(normalize_cards(hand_cards))
                entry = stash.pop(key, None)
                if entry is not None:
                    future, index = entry
                    try:
                        return list(future.result()[index])
                    except Exception:
                        stash.clear()
            if not args and not kwargs:
                return _bounded_generate(
                    partitioner,
                    original_generate,
                    hand_cards,
                    ctx,
                    max_partitions,
                    _allow_asset_seed=True,
                )
            return original_generate(hand_cards, ctx, max_partitions, *args, **kwargs)

        def generate_top(
            hand_cards,
            ctx,
            max_partitions=8,
            *,
            deadline=None,
            precomputed_groups=None,
            beam_width_override=None,
            exhaustive_threshold_override=None,
            _allow_asset_seed=True,
        ):
            if (
                deadline is None
                and precomputed_groups is None
                and (beam_width_override is None or int(beam_width_override) == partitioner.beam_width)
                and (
                    exhaustive_threshold_override is None
                    or int(exhaustive_threshold_override) == partitioner.exhaustive_top_threshold
                )
            ):
                return _bounded_generate(
                    partitioner,
                    lambda h, c, lim: original_generate_top(
                        h,
                        c,
                        lim,
                        deadline=deadline,
                        precomputed_groups=precomputed_groups,
                        beam_width_override=beam_width_override,
                        exhaustive_threshold_override=exhaustive_threshold_override,
                        _allow_asset_seed=_allow_asset_seed,
                    ),
                    hand_cards,
                    ctx,
                    max_partitions,
                    _allow_asset_seed=_allow_asset_seed,
                )
            return original_generate_top(
                hand_cards,
                ctx,
                max_partitions,
                deadline=deadline,
                precomputed_groups=precomputed_groups,
                beam_width_override=beam_width_override,
                exhaustive_threshold_override=exhaustive_threshold_override,
                _allow_asset_seed=_allow_asset_seed,
            )

        def window_batch(super_hand_cards, after_hands, ctx, max_partitions,
                         prepared_inputs=None, *args, **kwargs):
            service._stash = {}
            service._limit = max_partitions
            if (_enabled() and max_partitions is not None
                    and not service._native_available()):
                keys = list(dict.fromkeys(
                    tuple(normalize_cards(cards)) for cards in after_hands))
                if len(keys) >= _min_batch():
                    try:
                        service._dispatch(keys, ctx, max_partitions)
                        return {}
                    except Exception:
                        service._stash = {}
            return original_window_batch(super_hand_cards, after_hands, ctx,
                                         max_partitions, prepared_inputs,
                                         *args, **kwargs)

        partitioner.generate = generate
        partitioner.generate_top = generate_top
        partitioner.generate_top_hand_count_window_batch = window_batch
        generate._guance_original = original_generate
        generate_top._guance_original = original_generate_top
        window_batch._guance_original = original_window_batch

        if original_native_batch is not None:
            def native_batch(
                super_hand_cards,
                after_hands,
                ctx,
                max_partitions,
                prepared_inputs=None,
                *args,
                **kwargs,
            ):
                # Exclude the rare sub-hands that broke a complete natural SF
                # while keeping a wildcard (non-monotone 1-wild SF creation);
                # they fall back to exact local C++ generate_top().
                safe_hands = _filter_monotone_after_hands(
                    super_hand_cards, after_hands, ctx
                )
                if not safe_hands:
                    return {}
                return original_native_batch(
                    super_hand_cards,
                    safe_hands,
                    ctx,
                    max_partitions,
                    prepared_inputs,
                    *args,
                    **kwargs,
                )

            partitioner.generate_top_native_batch = native_batch
            native_batch._guance_original = original_native_batch

        if original_beam_batch is not None:
            def beam_batch(
                super_hand_cards,
                after_hands,
                ctx,
                max_partitions,
                prepared_inputs=None,
                *args,
                **kwargs,
            ):
                all_keys = list(
                    dict.fromkeys(tuple(normalize_cards(cards)) for cards in after_hands)
                )
                if not all_keys:
                    return {}
                safe_hands = _filter_monotone_after_hands(
                    super_hand_cards, all_keys, ctx
                )
                safe_set = set(safe_hands)
                dropped_hands = [key for key in all_keys if key not in safe_set]
                out: dict = {}
                if safe_hands:
                    out.update(
                        original_beam_batch(
                            super_hand_cards,
                            safe_hands,
                            ctx,
                            max_partitions,
                            prepared_inputs,
                            *args,
                            **kwargs,
                        )
                    )
                if dropped_hands:
                    deadline = kwargs.get("deadline")
                    if deadline is None or time.perf_counter() < float(deadline):
                        # Non-monotone sub-hands (broke a complete natural SF while
                        # keeping a wildcard) cannot reuse super-hand's group universe,
                        # so route them through the C++ local-universe beam path
                        # (prepared_inputs=None, force_super_batch=False) instead of
                        # dropping them back to single-threaded pure-Python beam.
                        local_kwargs = dict(kwargs)
                        local_kwargs.pop("force_super_batch", None)
                        out.update(
                            original_beam_batch(
                                super_hand_cards,
                                dropped_hands,
                                ctx,
                                max_partitions,
                                None,
                                *args,
                                **local_kwargs,
                            )
                        )
                return out

            partitioner.generate_top_beam_batch = beam_batch
            beam_batch._guance_original = original_beam_batch

        partitioner._guance_parallel_installed = True

    def uninstall(self, partitioner: Any) -> None:
        """Restore the plain vendor methods (reversibility helper for tests)."""
        generate = getattr(partitioner.generate, "_guance_original", None)
        generate_top = getattr(partitioner.generate_top, "_guance_original", None)
        window = getattr(partitioner.generate_top_hand_count_window_batch,
                         "_guance_original", None)
        native_batch = getattr(
            getattr(partitioner, "generate_top_native_batch", None),
            "_guance_original",
            None,
        )
        beam_batch = getattr(
            getattr(partitioner, "generate_top_beam_batch", None),
            "_guance_original",
            None,
        )
        if generate is not None:
            partitioner.generate = generate
        if generate_top is not None:
            partitioner.generate_top = generate_top
        if window is not None:
            partitioner.generate_top_hand_count_window_batch = window
        if native_batch is not None:
            partitioner.generate_top_native_batch = native_batch
        if beam_batch is not None:
            partitioner.generate_top_beam_batch = beam_batch
        partitioner._guance_parallel_installed = False
        self._stash = {}

    # -- dispatch ---------------------------------------------------------
    def _native_available(self) -> bool:
        # With verified native kernels active, the ranker uses its own C++
        # batch paths and no Python process pool is wanted.
        try:
            from .vendor.danks.retrieval import native_cover
            return bool(native_cover.available())
        except Exception:
            return True  # unsure -> stay on the vendor path

    def _dispatch(self, keys: list[tuple], ctx: Any, max_partitions: int) -> None:
        partitioner = self._partitioner
        payload_head = (partitioner._priority_profile_name,
                        partitioner._priority_base_by_kind,
                        partitioner._priority_bomb_size_bonus,
                        ctx, max_partitions)
        executor = self._ensure_executor()
        workers = self._executor_workers
        chunks = [keys[i::workers] for i in range(workers)]
        chunks = [chunk for chunk in chunks if chunk]
        stash: dict[tuple, tuple[Future, int]] = {}
        for chunk in chunks:
            future = executor.submit(_pool_generate_batch,
                                     (*payload_head, chunk))
            for index, key in enumerate(chunk):
                stash[key] = (future, index)
        self._stash = stash

    def _ensure_executor(self) -> ProcessPoolExecutor:
        if self._executor is None:
            workers = _worker_count()
            context = multiprocessing.get_context("spawn")
            self._executor = ProcessPoolExecutor(
                max_workers=workers, mp_context=context)
        self._executor_workers = _worker_count()
        return self._executor

    def shutdown(self) -> None:
        with _SERVICE_KEEPALIVE_LOCK:
            self._keepalive_stop.set()
            keepalive = self._keepalive
            self._keepalive = None
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        self._stash = {}
        if (
            keepalive is not None
            and keepalive.is_alive()
            and keepalive is not threading.current_thread()
        ):
            keepalive.join(timeout=0.5)


_SERVICE_KEEPALIVE_LOCK = threading.Lock()
_SERVICE = ParallelPartitionService()


def _install_ranker_native_env(ranker: Any) -> None:
    """Wrap ranker.rank to apply verified BEAM_BATCH defaults only while native is active."""
    if getattr(ranker, "_guance_native_env_installed", False):
        return
    original_rank = ranker.rank

    def wrapped_rank(*args, **kwargs):
        from .vendor.danks.retrieval import native_cover
        if native_cover.available():
            with _scoped_native_batch_env():
                return original_rank(*args, **kwargs)
        return original_rank(*args, **kwargs)

    wrapped_rank._guance_original = original_rank
    ranker.rank = wrapped_rank
    ranker._guance_native_env_installed = True


def install_parallel_partitions(ranker: Any) -> dict[str, int]:
    """Wire partitioner optimization/parity hooks and scoped native env into a ranker."""
    partitioner = getattr(ranker, "partitioner", None)
    if partitioner is None:
        return {"installed": 0}
    if not hasattr(partitioner, "generate_top_hand_count_window_batch"):
        return {"installed": 0}
    _SERVICE.install(partitioner)
    _install_ranker_native_env(ranker)
    return {"installed": 1}


def prewarm_parallel_partitions() -> bool:
    """Materialize the worker pool at advisor load time when running pure Python.

    Skipped automatically when verified B1 native kernels are active or when
    ``GUANCE_DANKS_PARTITION_PARALLEL=0``.
    """
    if not _enabled() or _SERVICE._native_available():
        return False
    try:
        executor = _SERVICE._ensure_executor()
        workers = max(1, _SERVICE._executor_workers)
        futures = [executor.submit(_pool_warm_task) for _ in range(workers)]
        for future in futures:
            future.result(timeout=120.0)

        def _keepalive(
            bound_executor: ProcessPoolExecutor,
            worker_count: int,
            stop_event: threading.Event,
        ) -> None:
            while not stop_event.wait(30.0):
                if _SERVICE._executor is not bound_executor:
                    return
                try:
                    for _ in range(worker_count):
                        bound_executor.submit(_pool_init)
                except Exception:
                    return

        with _SERVICE_KEEPALIVE_LOCK:
            if (
                _SERVICE._executor is executor
                and (_SERVICE._keepalive is None or not _SERVICE._keepalive.is_alive())
            ):
                stop_event = threading.Event()
                _SERVICE._keepalive_stop = stop_event
                _SERVICE._keepalive = threading.Thread(
                    target=_keepalive,
                    args=(executor, workers, stop_event),
                    name="guance-danks-pool-keepalive",
                    daemon=True,
                )
                _SERVICE._keepalive.start()
        return True
    except Exception:
        return False


def shutdown_parallel_partitions() -> None:
    _SERVICE.shutdown()


# ---------------------------------------------------------------------------
# Measured-negative result, retained for the record (NOT applied): the
# sparse-helper memo wrappers below were benchmarked 10x SLOWER on the
# frozen opening workload and must not be enabled by the provider.
# ---------------------------------------------------------------------------

_applied: list[tuple[Any, str, Any]] = []


def _freeze(value):
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    if isinstance(value, tuple):
        return tuple(_freeze(item) for item in value)
    return value
