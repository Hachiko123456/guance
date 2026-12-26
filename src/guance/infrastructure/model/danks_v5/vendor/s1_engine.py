"""Pure-NumPy / Zero-PyTorch S1 Production Inference Engine for `danks.v5.dual_native_s1.v1`.

Ported from DanKS v5 `s1_prod_provider/provider.py` (`HQ1 + B05 + S1`) with two critical
client-interface fixes:
  - Defect A fix: When reconstructing mid-game `FastTable` from `history_events`, always
    extract full `history_steps` and replay `enemy_pass_events` into `PublicRootContext`
    via `build_public_root_context_from_reconstructed_table(...)` (never empty `[]`).
  - Defect B fix: On partner packet loss (`use_shared_model=False`) or mid-game history gap
    (`reconstruct_midgame_fast_table` returns `None`), compute REAL stateless `dual_phys`
    (`[184]`, `[N, 52]`) via `_danks_v5_cpp.encode_dual_native_raw_into` (or pure-Python
    `encode_dual_native_features_py` when native is disabled) and `phys_v3` (`[48]`, `[N, 28]`)
    via `_danks_cline_q15m_cpp.encode_phys_v3_raw_into` (never silently all-zero).
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import time
from typing import Any

import numpy as np

from guance.infrastructure.model.danks_v5.vendor.blade_math import (
    align_fast_table_to_canonical,
    map_fast_table_action_to_canonical_idx,
    reconstruct_midgame_fast_table,
    trim_history_batch,
)
from guance.infrastructure.model.danks_v5.vendor.canonical import (
    CanonicalAction,
    infer_action_rank,
    is_missing_rank,
)
from guance.infrastructure.model.danks_v5.vendor.dual_native_features import (
    encode_dual_native_features_py,
    encode_dual_native_from_table,
    verify_native_dual_native_schema,
)
from guance.infrastructure.model.danks_v5.vendor.dual_native_schema import (
    DUAL_NATIVE_ACTION_DIM,
    DUAL_NATIVE_STATE_DIM,
)
from guance.infrastructure.model.danks_v5.vendor.features import (
    DualSharedStepInputs,
    PartnerHandObservation,
    encode_dual_shared_v1_step,
)
from guance.infrastructure.model.danks_v5.vendor.s1_guard import (
    OpeningDoublingPriorModel,
    PublicPassEvent,
    PublicRootContext,
    _extract_trick_holder_info,
    check_4p_selective_guard_trigger,
    compute_actor_signed_g_from_finish_order,
    compute_legal_actions_hash64,
    is_3p_perfect_info,
    normalize_finish_order,
    sample_w_m2_struct_human_worlds,
    sample_w_m2_struct_worlds,
    select_4p_guard_k4_candidates,
    select_action_paired_diff_lcb,
    select_structured_wide_candidates,
    select_v2_action_lcb_tempo,
    select_v2_pruned_candidates,
)
from guance.infrastructure.model.danks_v5.vendor.schema import (
    ACTION_DIM,
    ACTION_KIND_TO_IDX,
    ALL_RANK_TO_IDX,
    CARD_DIM,
    CARD_TO_IDX,
    KIND_PASS_IDX,
    NATURAL_RANKS,
    PARTNER_STATE_DIM,
    PARTNER_SYNERGY_DIM,
    PASS_RANK_IDX,
    STATE_OFFSET_CURRENT_RANK,
    STATE_OFFSET_LEVEL_OH,
    STATE_OFFSET_MY_HAND_NAT,
    STATE_OFFSET_PUBLIC_COUNTS,
    STATE_OFFSET_UNSEEN_NAT,
    level_to_idx,
    normalize_card,
    normalize_kind,
    normalize_level,
    normalize_rank,
)

PHYS_V3_STATE_DIM: int = 48
PHYS_V3_ACTION_DIM: int = 28

MERGED_ONNX_MODEL_FAMILY: str = "danks_v5_hq1_b05_s1_merged"
MERGED_ONNX_INPUT_NAMES: tuple[str, ...] = (
    "state_vec",
    "history_seq",
    "flat_actions",
    "action_mask",
    "partner_state",
    "action_synergy",
    "dual_phys_state",
    "dual_phys_action",
    "phys_v3_state",
    "phys_v3_action",
)
MERGED_ONNX_OUTPUT_NAMES: tuple[str, ...] = (
    "b05_total_scores",
    "q_ev",
    "m2_owner_probs_54",
    "m2_threat_probs_14",
)


def _derive_public_world_seed(ctx: PublicRootContext, seed_base: int) -> int:
    """Strictly public deterministic seed (2-enemy hidden swap invariant)."""
    h = hashlib.blake2b(digest_size=8)
    h.update(
        f"s1_prod_w:{int(seed_base)}:{ctx.actor_seat}:{ctx.lvl_idx}:{ctx.next_c}:{ctx.prev_c}:"
        f"{ctx.legal_hash64}:{len(ctx.history_steps)}".encode("ascii")
    )
    h.update(ctx.my_hand_54.tobytes())
    h.update(ctx.partner_hand_54.tobytes())
    h.update(ctx.enemy_unseen_54.tobytes())
    return int.from_bytes(h.digest(), "little") & 0x7FFF_FFFF


def build_public_root_context_from_table_safe(
    tbl: Any,
    *,
    history_steps: list[tuple[int, int, list[int]]] | None = None,
    enemy_pass_events: list[PublicPassEvent] | None = None,
) -> PublicRootContext:
    """Build strictly zero-peeking `PublicRootContext` from a `FastTable` (never reads hidden enemy hands)."""
    if tbl.done:
        raise RuntimeError("table_already_done")
    actor_seat = int(tbl.current_seat)
    e1 = (actor_seat + 1) % 4
    e2 = (actor_seat + 3) % 4

    hands = tbl.hands_54()
    my_h = np.ascontiguousarray(hands[actor_seat], dtype=np.uint8).copy()
    pt_h = np.ascontiguousarray(hands[(actor_seat + 2) % 4], dtype=np.uint8).copy()
    played = np.ascontiguousarray(tbl.played_by_seat(), dtype=np.uint8).copy()
    pc = tbl.public_counts
    next_c = int(pc[e1])
    prev_c = int(pc[e2])

    unseen_i32 = 2 - my_h.astype(np.int32) - pt_h.astype(np.int32) - played.sum(axis=0).astype(np.int32)
    if np.any(unseen_i32 < 0) or np.any(unseen_i32 > 2):
        raise RuntimeError(f"card_conservation_violation:min={int(unseen_i32.min())},max={int(unseen_i32.max())}")
    enemy_unseen = unseen_i32.astype(np.uint8)
    if int(enemy_unseen.sum()) != (next_c + prev_c):
        raise RuntimeError(f"enemy_count_mismatch:unseen={int(enemy_unseen.sum())},expected={next_c + prev_c}")

    meta_root, cf_root, co_root = tbl.legal_actions_arrays()
    lhash = int(compute_legal_actions_hash64(meta_root, cf_root, co_root))

    return PublicRootContext(
        actor_seat=actor_seat,
        lvl_idx=int(tbl.level_idx),
        first_player=int(tbl.first_player),
        my_hand_54=my_h,
        partner_hand_54=pt_h,
        played_by_seat_54=played,
        enemy_unseen_54=enemy_unseen,
        next_c=next_c,
        prev_c=prev_c,
        legal_hash64=lhash,
        history_steps=list(history_steps) if history_steps else [],
        enemy_pass_events=list(enemy_pass_events) if enemy_pass_events else [],
    )


def _normalize_last_player_rel_opt(last_player_rel: int | str | None) -> int:
    if last_player_rel is None:
        return -1
    if isinstance(last_player_rel, str):
        tok = last_player_rel.strip().lower()
        mapping = {"self": 0, "me": 0, "0": 0, "next": 1, "1": 1, "partner": 2, "2": 2, "prev": 3, "3": 3}
        return mapping.get(tok, -1)
    try:
        iv = int(last_player_rel)
        return iv if 0 <= iv <= 3 else -1
    except Exception:
        return -1


def _build_action_csr_from_canonical(
    canonical_actions: Sequence[CanonicalAction],
    lvl_str: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    na = len(canonical_actions)
    meta = np.empty((na, 3), dtype=np.uint8)
    offs = np.empty((na + 1,), dtype=np.int32)
    offs[0] = 0
    c_flat: list[int] = []
    for i, act in enumerate(canonical_actions):
        k_str = normalize_kind(act.kind)
        k_i = ACTION_KIND_TO_IDX[k_str]
        if k_i == KIND_PASS_IDX:
            meta[i, 0] = KIND_PASS_IDX
            meta[i, 1] = PASS_RANK_IDX
            meta[i, 2] = 0
        else:
            norm_cards = [normalize_card(str(c)) for c in act.cards]
            cids = sorted(CARD_TO_IDX[c] for c in norm_cards)
            r_raw = act.rank
            if is_missing_rank(r_raw):
                r_str = infer_action_rank(k_str, norm_cards, lvl_str)
            else:
                r_str = normalize_rank(r_raw)
            r_i = ALL_RANK_TO_IDX[r_str]
            meta[i, 0] = k_i
            meta[i, 1] = r_i
            meta[i, 2] = len(cids)
            c_flat.extend(cids)
        offs[i + 1] = len(c_flat)
    return meta, np.asarray(c_flat, dtype=np.uint8), offs


def build_public_root_context_from_reconstructed_table(
    cpp: Any,
    active_tbl: Any,
    history_steps: Sequence[tuple[int, int, Sequence[int]]],
) -> PublicRootContext:
    """Build a verified, zero-peeking `PublicRootContext` carrying FULL `history_steps` and `enemy_pass_events`."""
    if active_tbl.done:
        raise RuntimeError("reconstructed_table_already_done")

    norm_steps: list[tuple[int, int, list[int]]] = [
        (int(k), int(r), [int(c) for c in cids]) for (k, r, cids) in history_steps
    ]
    hands_now = np.asarray(active_tbl.hands_54(), dtype=np.int32)
    played_now = np.asarray(active_tbl.played_by_seat(), dtype=np.int32)
    init_4x54 = hands_now + played_now

    dealt_4x27 = np.empty((4, 27), dtype=np.uint8)
    for s in range(4):
        cids_s: list[int] = []
        for cid in range(CARD_DIM):
            cnt = int(init_4x54[s, cid])
            if cnt < 0 or cnt > 2:
                raise RuntimeError(f"invalid_init_card_count:seat={s},cid={cid},cnt={cnt}")
            if cnt > 0:
                cids_s.extend([cid] * cnt)
        if len(cids_s) != 27:
            raise RuntimeError(f"invalid_init_hand_size:seat={s},len={len(cids_s)}")
        dealt_4x27[s] = cids_s

    probe = cpp.FastTable(max(512, len(norm_steps) + 128))
    probe.reset_from_hands(int(active_tbl.level_idx), int(active_tbl.first_player), dealt_4x27, 0)

    pass_events_raw: list[tuple[int, int, int, int, int, int, int]] = []
    use_explicit = hasattr(probe, "step_explicit_cards")
    for k_i, r_i, cids in norm_steps:
        if probe.done:
            raise RuntimeError("probe_done_during_public_history_replay")
        st = int(probe.current_seat)
        fl = bool(probe.is_free_lead) or int(probe.trick_kind) == 0 or int(probe.trick_size) == 0
        if k_i == KIND_PASS_IDX and not fl:
            gp = int(probe.trick_greater_pos)
            if gp >= 0:
                pc = probe.public_counts
                pass_events_raw.append(
                    (st, int(probe.trick_kind), int(probe.trick_rank), int(probe.trick_size), gp, int(pc[gp]), int(pc[st]))
                )
        if use_explicit:
            probe.step_explicit_cards(k_i, r_i, cids, False)
        else:
            meta, cf, co = probe.legal_actions_arrays()
            matched = -1
            cids_sorted = sorted(cids)
            for idx_a in range(int(meta.shape[0])):
                if int(meta[idx_a, 0]) != k_i:
                    continue
                if k_i == KIND_PASS_IDX:
                    matched = idx_a
                    break
                cand_c = sorted(int(cf[j]) for j in range(int(co[idx_a]), int(co[idx_a + 1])))
                if int(meta[idx_a, 1]) == r_i and cand_c == cids_sorted:
                    matched = idx_a
                    break
            if matched < 0:
                raise RuntimeError("canonical_replay_step_not_found")
            probe.step(matched)

    if probe.done or int(probe.current_seat) != int(active_tbl.current_seat):
        raise RuntimeError("probe_post_seat_mismatch")
    if tuple(int(x) for x in probe.public_counts) != tuple(int(x) for x in active_tbl.public_counts):
        raise RuntimeError("probe_post_counts_mismatch")
    return build_public_root_context_from_replay_diag(active_tbl, norm_steps, pass_events_raw)


def _enemy_pass_events_from_raw(
    actor_seat: int,
    pass_events_raw: Sequence[tuple[int, int, int, int, int, int, int]],
) -> list[PublicPassEvent]:
    e1 = (int(actor_seat) + 1) % 4
    e2 = (int(actor_seat) + 3) % 4
    our_parity = int(actor_seat) % 2
    enemy_pass_events: list[PublicPassEvent] = []
    for st, tk, tr, ts, gp, gp_c, st_c in pass_events_raw:
        st_i = int(st)
        if st_i == e1:
            e_rel = 0
        elif st_i == e2:
            e_rel = 1
        else:
            continue
        gp_i = int(gp)
        enemy_pass_events.append(
            PublicPassEvent(
                enemy_rel=e_rel,
                trick_kind=int(tk),
                trick_rank=int(tr),
                trick_size=int(ts),
                holder_is_our_team=((gp_i % 2) == our_parity),
                holder_cards_rem=int(gp_c),
                enemy_cards_rem=int(st_c),
            )
        )
    return enemy_pass_events


def build_public_root_context_from_replay_diag(
    active_tbl: Any,
    history_steps: Sequence[tuple[int, int, Sequence[int]]],
    pass_events_raw: Sequence[tuple[int, int, int, int, int, int, int]],
) -> PublicRootContext:
    """O(1) zero-replay construction of `PublicRootContext` from single-pass replay diagnostics."""
    if active_tbl.done:
        raise RuntimeError("cannot_build_public_root_context_on_done_table")
    norm_steps: list[tuple[int, int, list[int]]] = [
        (int(k), int(r), [int(c) for c in cids]) for (k, r, cids) in history_steps
    ]
    actor_seat = int(active_tbl.current_seat)
    enemy_pass_events = _enemy_pass_events_from_raw(actor_seat, pass_events_raw)
    return build_public_root_context_from_table_safe(
        active_tbl,
        history_steps=norm_steps,
        enemy_pass_events=enemy_pass_events,
    )


def _partition_action_buckets(
    branch_tbls: Sequence[Any],
    idxs: Sequence[int],
    *,
    max_batch: int = 16,
    max_work_ba: int = 640,
    max_ratio: float = 1.8,
) -> list[list[int]]:
    """Partition active rollout branches by `num_legal_actions` into tight micro-buckets."""
    if not idxs:
        return []
    ordered = sorted(idxs, key=lambda bi: (int(branch_tbls[bi].num_legal_actions), int(bi)))
    chunks: list[list[int]] = []
    cur: list[int] = []
    a_min = 0
    for bi in ordered:
        a = max(1, int(branch_tbls[bi].num_legal_actions))
        if not cur:
            cur = [bi]
            a_min = a
        else:
            can_merge = (
                len(cur) < int(max_batch)
                and (len(cur) + 1) * a <= int(max_work_ba)
                and a <= max(24, int(a_min * float(max_ratio)))
            )
            if can_merge:
                cur.append(bi)
            else:
                chunks.append(cur)
                cur = [bi]
                a_min = a
    if cur:
        chunks.append(cur)
    return chunks


@dataclass(frozen=True)
class S1ProdDecision:
    action_idx: int
    b05_top1_idx: int
    route: str
    gate_kind: str
    use_shared_model: bool
    partner_reason: str
    partner_reconciled: bool
    search_triggered: bool
    search_overridden: bool
    soft_fuse_tripped: bool
    hard_fuse_tripped: bool
    wave_cap_tripped: bool
    degraded: bool
    degrade_reason: str
    ort_calls: int
    rollout_branches: int
    rollout_waves: int
    truncated_branches: int
    root_ms: float
    sample_ms: float
    rollout_ms: float
    total_ms: float
    b05_scores: np.ndarray
    q_ev: np.ndarray
    fast_table_ok: bool | None = None
    fast_table_fail_code: str = ""
    backend: str = "cpu"
    mult_applied: bool = False
    human_pass_cal_applied: bool = False
    switched_via_3lock_1t: bool = False
    v2_engine_tag: str = "v2_pure_search"


class OrtDualNativeS1Engine:
    """Zero-PyTorch CPU ONNX Runtime + dual C++20 native engine for `danks.v5.dual_native_s1.v1` (`V2_PureSearch`)."""

    def __init__(
        self,
        session: Any,
        *,
        cpp_mod: Any | None = None,
        q15m_mod: Any | None = None,
        encode_threads: int = 2,
        m_worlds_4p: int = 6,
        k_root_4p: int = 5,
        pool_m2_struct: int = 384,
        alpha_diff_4p: float = 1.0,
        tau_diff_4p: float = 0.15,
        max_rollout_nn_waves_4p: int = 22,
        beta_mult_4p: float = 1.0,
        human_pass_calibration_4p: bool = True,
        doubling_prior: OpeningDoublingPriorModel | None = None,
        k_root_3p: int = 8,
        max_rollout_nn_waves_3p: int = 32,
        wave_batch_size: int = 16,
        seed_base: int = 20261225,
        deal_ts_tolerance_sec: float = 60.0,
        allow_suffix_reconcile: bool = True,
    ) -> None:
        self.sess = session
        self.cpp = cpp_mod
        self.q15m_cpp = q15m_mod
        if self.cpp is not None:
            verify_native_dual_native_schema(self.cpp)
        self.encode_threads = max(1, int(encode_threads))

        self.m_worlds_4p = int(m_worlds_4p)
        self.k_root_4p = int(k_root_4p)
        self.pool_m2_struct = int(pool_m2_struct)
        self.alpha_diff_4p = float(alpha_diff_4p)
        self.tau_diff_4p = float(tau_diff_4p)
        self.max_rollout_nn_waves_4p = int(max_rollout_nn_waves_4p)
        self.beta_mult_4p = float(beta_mult_4p)
        self.human_pass_calibration_4p = bool(human_pass_calibration_4p)
        self.doubling_prior = (
            doubling_prior
            if doubling_prior is not None
            else OpeningDoublingPriorModel.locked_default()
        )

        self.k_root_3p = int(k_root_3p)
        self.max_rollout_nn_waves_3p = int(max_rollout_nn_waves_3p)
        self.wave_batch_size = max(1, min(16, int(wave_batch_size)))
        self.seed_base = int(seed_base)
        self.deal_ts_tolerance_sec = float(deal_ts_tolerance_sec)
        self.allow_suffix_reconcile = bool(allow_suffix_reconcile)

        self.warning_counts: Counter[str] = Counter()
        self.last_degraded_dual_phys_nonzero: bool | None = None
        self.last_degraded_phys_v3_nonzero: bool | None = None
        self.last_degraded_zero_fallback: bool | None = None
        self.last_degraded_dual_phys_source: str = ""
        self.last_degraded_phys_v3_source: str = ""

    def _encode_phys_v3_from_table(self, tbl: Any, seat: int) -> tuple[np.ndarray, np.ndarray]:
        if self.q15m_cpp is None or not callable(getattr(self.q15m_cpp, "encode_phys_v3_raw_into", None)):
            raise RuntimeError("q15m_native_unavailable")
        hands = tbl.hands_54()
        my_u8 = np.ascontiguousarray(hands[seat], dtype=np.uint8)
        pt_u8 = np.ascontiguousarray(hands[(seat + 2) % 4], dtype=np.uint8)
        lvl_idx = int(tbl.level_idx)
        meta, cards_flat, card_offs = tbl.legal_actions_arrays()
        na = int(meta.shape[0])

        fl = bool(tbl.is_free_lead) or int(tbl.trick_kind) == 0 or int(tbl.trick_size) == 0
        tk = 0 if fl else int(tbl.trick_kind)
        tr = PASS_RANK_IDX if fl else int(tbl.trick_rank)
        ts = 0 if fl else int(tbl.trick_size)
        lp_rel = -1 if (fl or int(tbl.trick_greater_pos) < 0) else ((int(tbl.trick_greater_pos) - seat) % 4)

        out_s = np.empty((PHYS_V3_STATE_DIM,), dtype=np.float32)
        out_a = np.empty((na, PHYS_V3_ACTION_DIM), dtype=np.float32)
        self.q15m_cpp.encode_phys_v3_raw_into(
            my_u8, pt_u8, lvl_idx, fl, tk, tr, ts, lp_rel, meta, cards_flat, card_offs, out_s, out_a
        )
        return out_s, out_a

    def infer_tables(
        self,
        tables: list[Any],
        *,
        return_m2: bool = False,
        return_pv3: bool = False,
    ) -> dict[str, Any]:
        """Run ONE batched C++20 encode + padded ONNX Runtime CPU forward pass over `tables`."""
        if not tables:
            return {"scores": [], "actions": [], "q_ev": [], "pv3_a": []}
        if self.cpp is None or self.q15m_cpp is None:
            raise RuntimeError("s1_native_extensions_unavailable")

        bsz = len(tables)
        enc = self.cpp.batch_encode_tables(
            tables,
            need_shared=False,
            need_dual_native=True,
            need_full_state=False,
            partner_mode=1,
            num_threads=self.encode_threads,
        )
        offs = enc["offs"]
        ns = [int(offs[i + 1] - offs[i]) for i in range(bsz)]
        n_max = max(ns)

        pv3_s_l: list[np.ndarray] = []
        pv3_a_l: list[np.ndarray] = []
        for tbl in tables:
            pvs, pva = self._encode_phys_v3_from_table(tbl, int(tbl.current_seat))
            pv3_s_l.append(pvs)
            pv3_a_l.append(pva)

        h_trim = trim_history_batch(enc["h"])
        if bsz == 1:
            a_pad = enc["a"][None, :, :]
            sy_pad = enc["sy"][None, :, :]
            dpa_pad = enc["dpa"][None, :, :]
            pv3_a_pad = pv3_a_l[0][None, :, :]
            mask = np.ones((1, n_max), dtype=np.float32)
        else:
            a_pad = np.zeros((bsz, n_max, ACTION_DIM), dtype=np.float32)
            sy_pad = np.zeros((bsz, n_max, PARTNER_SYNERGY_DIM), dtype=np.float32)
            dpa_pad = np.zeros((bsz, n_max, DUAL_NATIVE_ACTION_DIM), dtype=np.float32)
            pv3_a_pad = np.zeros((bsz, n_max, PHYS_V3_ACTION_DIM), dtype=np.float32)
            mask = np.zeros((bsz, n_max), dtype=np.float32)
            a_flat = enc["a"]
            sy_flat = enc["sy"]
            dpa_flat = enc["dpa"]
            for i in range(bsz):
                lo, hi = int(offs[i]), int(offs[i + 1])
                ni = hi - lo
                a_pad[i, :ni] = a_flat[lo:hi]
                sy_pad[i, :ni] = sy_flat[lo:hi]
                dpa_pad[i, :ni] = dpa_flat[lo:hi]
                pv3_a_pad[i, :ni] = pv3_a_l[i]
                mask[i, :ni] = 1.0

        feed = {
            "state_vec": np.ascontiguousarray(enc["s"], dtype=np.float32),
            "history_seq": np.ascontiguousarray(h_trim, dtype=np.float32),
            "flat_actions": np.ascontiguousarray(a_pad, dtype=np.float32),
            "action_mask": np.ascontiguousarray(mask, dtype=np.float32),
            "partner_state": np.ascontiguousarray(enc["ps"], dtype=np.float32),
            "action_synergy": np.ascontiguousarray(sy_pad, dtype=np.float32),
            "dual_phys_state": np.ascontiguousarray(enc["dps"], dtype=np.float32),
            "dual_phys_action": np.ascontiguousarray(dpa_pad, dtype=np.float32),
            "phys_v3_state": np.ascontiguousarray(np.stack(pv3_s_l, axis=0), dtype=np.float32),
            "phys_v3_action": np.ascontiguousarray(pv3_a_pad, dtype=np.float32),
        }
        o_sc, o_q, o_own, o_th = self.sess.run(list(MERGED_ONNX_OUTPUT_NAMES), feed)

        scores_l: list[np.ndarray] = []
        actions_l: list[int] = []
        q_l: list[np.ndarray] = []
        for i, ni in enumerate(ns):
            sc = np.asarray(o_sc[i, :ni], dtype=np.float32).copy()
            qv = np.asarray(o_q[i, :ni], dtype=np.float32).copy()
            if not (bool(np.all(np.isfinite(sc))) and bool(np.all(np.isfinite(qv)))):
                raise RuntimeError("non_finite_ort_outputs")
            scores_l.append(sc)
            actions_l.append(int(np.argmax(sc)))
            q_l.append(qv)

        res: dict[str, Any] = {
            "scores": scores_l,
            "actions": actions_l,
            "q_ev": q_l,
        }
        if return_pv3:
            res["pv3_a"] = pv3_a_l
            res["pv3_s"] = pv3_s_l
        if return_m2:
            res["m2_owner_probs_54"] = np.asarray(o_own, dtype=np.float32).copy()
            res["m2_threat_probs_14"] = np.asarray(o_th, dtype=np.float32).copy()
        return res

    def encode_degraded_stateless_features(
        self,
        step: DualSharedStepInputs,
        *,
        level: str | None = None,
        public_counts_rel: Sequence[int] | None = None,
        current_kind: str | None = None,
        current_rank: str | None = None,
        current_size: int = 0,
        current_cards: Sequence[str] | None = None,
        last_player_rel: int | str | None = None,
        canonical_actions: Sequence[CanonicalAction] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
        """Compute REAL stateless `dual_phys` (`[184]`, `[N, 52]`) & `phys_v3` (`[48]`, `[N, 28]`).

        Never silently zeros out `dual_phys` or `phys_v3` when native stateless encoders or the
        pure-Python `encode_dual_native_features_py` fallback are available.
        """
        na = int(step.flat_actions.shape[0])
        if canonical_actions is None or len(canonical_actions) != na or na <= 0:
            self.last_degraded_dual_phys_source = "zeros"
            self.last_degraded_phys_v3_source = "zeros"
            return (
                np.zeros((DUAL_NATIVE_STATE_DIM,), dtype=np.float32),
                np.zeros((na, DUAL_NATIVE_ACTION_DIM), dtype=np.float32),
                np.zeros((PHYS_V3_STATE_DIM,), dtype=np.float32),
                np.zeros((na, PHYS_V3_ACTION_DIM), dtype=np.float32),
                True,
            )

        try:
            s_vec = np.asarray(step.state_vec, dtype=np.float32)
            my_54 = np.clip(
                np.rint(s_vec[STATE_OFFSET_MY_HAND_NAT : STATE_OFFSET_MY_HAND_NAT + CARD_DIM] * 2.0), 0, 2
            ).astype(np.uint8)
            unseen_all = np.clip(
                np.rint(s_vec[STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + CARD_DIM] * 2.0), 0, 2
            ).astype(np.int32)

            partner_active = bool(
                step.use_shared_model and step.partner_state is not None and step.action_synergy is not None
            )
            if partner_active:
                assert step.partner_state is not None
                pt_54 = np.clip(
                    np.rint(np.asarray(step.partner_state[:CARD_DIM], dtype=np.float32) * 2.0), 0, 2
                ).astype(np.uint8)
                en_54 = np.clip(unseen_all - pt_54.astype(np.int32), 0, 2).astype(np.uint8)
            else:
                pt_54 = np.zeros((CARD_DIM,), dtype=np.uint8)
                en_54 = np.clip(unseen_all, 0, 2).astype(np.uint8)

            if level is not None:
                lvl_str = normalize_level(level)
                lvl_idx = level_to_idx(lvl_str)
            else:
                lvl_oh = s_vec[STATE_OFFSET_LEVEL_OH : STATE_OFFSET_LEVEL_OH + 13]
                lvl_idx = int(np.argmax(lvl_oh))
                lvl_str = normalize_level(NATURAL_RANKS[lvl_idx])

            if public_counts_rel is not None and len(public_counts_rel) == 4:
                pub_cnts = np.asarray([max(0, min(27, int(x))) for x in public_counts_rel], dtype=np.int32)
            else:
                pub_cnts = np.clip(
                    np.rint(s_vec[STATE_OFFSET_PUBLIC_COUNTS : STATE_OFFSET_PUBLIC_COUNTS + 4] * 27.0), 0, 27
                ).astype(np.int32)

            norm_ck = normalize_kind(current_kind)
            cur_sz = int(current_size or 0)
            is_free = (norm_ck == "PASS") or (cur_sz <= 0)
            if is_free:
                tk = KIND_PASS_IDX
                tr = PASS_RANK_IDX
                ts = 0
                lp_rel = -1
            else:
                tk = ACTION_KIND_TO_IDX[norm_ck]
                if is_missing_rank(current_rank):
                    if current_cards:
                        rk_s = infer_action_rank(norm_ck, [normalize_card(str(c)) for c in current_cards], lvl_str)
                        tr = ALL_RANK_TO_IDX[rk_s]
                    else:
                        rk_oh = s_vec[STATE_OFFSET_CURRENT_RANK : STATE_OFFSET_CURRENT_RANK + 16]
                        tr = int(np.argmax(rk_oh)) if float(np.max(rk_oh)) > 0.5 else PASS_RANK_IDX
                else:
                    tr = ALL_RANK_TO_IDX[normalize_rank(current_rank)]
                ts = max(0, min(10, cur_sz))
                lp_rel = _normalize_last_player_rel_opt(last_player_rel)

            meta, cards_flat, offs = _build_action_csr_from_canonical(canonical_actions, lvl_str)

            dps = np.empty((DUAL_NATIVE_STATE_DIM,), dtype=np.float32)
            dpa = np.empty((na, DUAL_NATIVE_ACTION_DIM), dtype=np.float32)
            if self.cpp is not None and callable(getattr(self.cpp, "encode_dual_native_raw_into", None)):
                self.cpp.encode_dual_native_raw_into(
                    np.ascontiguousarray(my_54, dtype=np.uint8),
                    np.ascontiguousarray(pt_54, dtype=np.uint8),
                    np.ascontiguousarray(en_54, dtype=np.uint8),
                    np.ascontiguousarray(pub_cnts, dtype=np.int32),
                    int(lvl_idx),
                    bool(is_free),
                    int(tk),
                    int(tr),
                    int(ts),
                    int(lp_rel),
                    np.ascontiguousarray(meta, dtype=np.uint8),
                    np.ascontiguousarray(cards_flat, dtype=np.uint8),
                    np.ascontiguousarray(offs, dtype=np.int32),
                    dps,
                    dpa,
                )
                self.last_degraded_dual_phys_source = "cpp_raw"
            else:
                dps, dpa = encode_dual_native_features_py(
                    my_54,
                    pt_54,
                    en_54,
                    pub_cnts,
                    int(lvl_idx),
                    bool(is_free),
                    int(tk),
                    int(tr),
                    int(ts),
                    int(lp_rel),
                    meta,
                    cards_flat,
                    offs,
                )
                self.last_degraded_dual_phys_source = "py_fallback"

            if self.q15m_cpp is not None and callable(getattr(self.q15m_cpp, "encode_phys_v3_raw_into", None)):
                pv3_s = np.empty((PHYS_V3_STATE_DIM,), dtype=np.float32)
                pv3_a = np.empty((na, PHYS_V3_ACTION_DIM), dtype=np.float32)
                self.q15m_cpp.encode_phys_v3_raw_into(
                    np.ascontiguousarray(my_54, dtype=np.uint8),
                    np.ascontiguousarray(pt_54, dtype=np.uint8),
                    int(lvl_idx),
                    bool(is_free),
                    int(tk),
                    int(tr),
                    int(ts),
                    int(lp_rel),
                    np.ascontiguousarray(meta, dtype=np.uint8),
                    np.ascontiguousarray(cards_flat, dtype=np.uint8),
                    np.ascontiguousarray(offs, dtype=np.int32),
                    pv3_s,
                    pv3_a,
                )
                self.last_degraded_phys_v3_source = "q15m_cpp_raw"
            else:
                # Only zero phys_v3 when _danks_cline_q15m_cpp is explicitly unavailable/disabled.
                pv3_s = np.zeros((PHYS_V3_STATE_DIM,), dtype=np.float32)
                pv3_a = np.zeros((na, PHYS_V3_ACTION_DIM), dtype=np.float32)
                self.last_degraded_phys_v3_source = "native_disabled"

            if not (
                bool(np.all(np.isfinite(dps)))
                and bool(np.all(np.isfinite(dpa)))
                and bool(np.all(np.isfinite(pv3_s)))
                and bool(np.all(np.isfinite(pv3_a)))
            ):
                raise RuntimeError("non_finite_stateless_features")
            return dps, dpa, pv3_s, pv3_a, False
        except Exception:
            self.last_degraded_dual_phys_source = "zeros_error"
            self.last_degraded_phys_v3_source = "zeros_error"
            return (
                np.zeros((DUAL_NATIVE_STATE_DIM,), dtype=np.float32),
                np.zeros((na, DUAL_NATIVE_ACTION_DIM), dtype=np.float32),
                np.zeros((PHYS_V3_STATE_DIM,), dtype=np.float32),
                np.zeros((na, PHYS_V3_ACTION_DIM), dtype=np.float32),
                True,
            )

    def infer_degraded_step(
        self,
        step: DualSharedStepInputs,
        *,
        level: str | None = None,
        public_counts_rel: Sequence[int] | None = None,
        current_kind: str | None = None,
        current_rank: str | None = None,
        current_size: int = 0,
        current_cards: Sequence[str] | None = None,
        last_player_rel: int | str | None = None,
        canonical_actions: Sequence[CanonicalAction] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Zero-search ONNX fallback using real stateless physical features (never silent zeros)."""
        na = int(step.flat_actions.shape[0])
        s_vec = np.asarray(step.state_vec, dtype=np.float32).copy()
        h_trim = trim_history_batch(np.asarray(step.history_seq, dtype=np.float32)[None, :, :])
        a_arr = np.asarray(step.flat_actions, dtype=np.float32)[None, :, :]
        mask = np.ones((1, na), dtype=np.float32)

        if step.use_shared_model and step.partner_state is not None and step.action_synergy is not None:
            ps = np.asarray(step.partner_state, dtype=np.float32)[None, :]
            sy = np.asarray(step.action_synergy, dtype=np.float32)[None, :, :]
        else:
            ps = np.zeros((1, PARTNER_STATE_DIM), dtype=np.float32)
            sy = np.zeros((1, na, PARTNER_SYNERGY_DIM), dtype=np.float32)

        dps, dpa, pv3_s, pv3_a, fell_back_zero = self.encode_degraded_stateless_features(
            step,
            level=level,
            public_counts_rel=public_counts_rel,
            current_kind=current_kind,
            current_rank=current_rank,
            current_size=current_size,
            current_cards=current_cards,
            last_player_rel=last_player_rel,
            canonical_actions=canonical_actions,
        )
        self.last_degraded_dual_phys_nonzero = bool(np.any(dps != 0.0) or np.any(dpa != 0.0))
        self.last_degraded_phys_v3_nonzero = bool(np.any(pv3_s != 0.0) or np.any(pv3_a != 0.0))
        self.last_degraded_zero_fallback = bool(fell_back_zero)

        feed = {
            "state_vec": np.ascontiguousarray(s_vec[None, :], dtype=np.float32),
            "history_seq": np.ascontiguousarray(h_trim, dtype=np.float32),
            "flat_actions": np.ascontiguousarray(a_arr, dtype=np.float32),
            "action_mask": mask,
            "partner_state": np.ascontiguousarray(ps, dtype=np.float32),
            "action_synergy": np.ascontiguousarray(sy, dtype=np.float32),
            "dual_phys_state": np.ascontiguousarray(dps[None, :], dtype=np.float32),
            "dual_phys_action": np.ascontiguousarray(dpa[None, :, :], dtype=np.float32),
            "phys_v3_state": np.ascontiguousarray(pv3_s[None, :], dtype=np.float32),
            "phys_v3_action": np.ascontiguousarray(pv3_a[None, :, :], dtype=np.float32),
        }
        o_sc, o_q, _own, _th = self.sess.run(list(MERGED_ONNX_OUTPUT_NAMES), feed)
        sc = np.asarray(o_sc[0, :na], dtype=np.float32).copy()
        qv = np.asarray(o_q[0, :na], dtype=np.float32).copy()
        if not bool(np.all(np.isfinite(sc))):
            sc = np.zeros((na,), dtype=np.float32)
        if not bool(np.all(np.isfinite(qv))):
            qv = np.zeros((na,), dtype=np.float32)
        return sc, qv

    def _rollout_branches_with_fuse(
        self,
        branch_tbls: list[Any],
        actor_seat: int,
        *,
        t_start: float,
        max_waves: int,
        soft_fuse_ms: float,
        hard_fuse_ms: float,
    ) -> dict[str, Any]:
        n_br = len(branch_tbls)
        if n_br == 0:
            return {
                "payoffs": [],
                "raw_payoffs": [],
                "tempo_payoffs": [],
                "is_terminal": [],
                "self_done_waves": [],
                "game_done_waves": [],
                "all_evaluated": True,
                "ort_calls": 0,
                "waves": 0,
                "truncated_count": 0,
                "soft_fuse_tripped": False,
                "hard_fuse_tripped": False,
                "wave_cap_tripped": False,
            }

        cap_wave = int(max_waves)
        self_done_wave: list[int] = [
            0 if int(branch_tbls[bi].public_counts[actor_seat]) == 0 else -1
            for bi in range(n_br)
        ]
        game_done_wave: list[int] = [
            0 if bool(branch_tbls[bi].done) else -1
            for bi in range(n_br)
        ]
        leaf_q_est: dict[int, float] = {}
        active_idxs = [bi for bi in range(n_br) if not branch_tbls[bi].done]
        ort_calls = 0
        waves = 0
        soft_tripped = False
        hard_tripped = False
        wave_cap_tripped = False
        last_chunk_ms = 0.0
        last_complete_raw_payoffs: list[float] | None = None
        last_complete_tempo_payoffs: list[float] | None = None
        last_complete_is_terminal: list[bool] | None = None
        last_complete_self_waves: list[int] | None = None
        last_complete_game_waves: list[int] | None = None
        last_complete_truncated: int = n_br

        def _record_done_waves(idxs: Sequence[int], cur_wave: int) -> None:
            for bi in idxs:
                t = branch_tbls[bi]
                if self_done_wave[bi] < 0 and int(t.public_counts[actor_seat]) == 0:
                    self_done_wave[bi] = cur_wave
                if game_done_wave[bi] < 0 and bool(t.done):
                    game_done_wave[bi] = cur_wave

        def _snapshot_payoffs() -> tuple[list[float], list[float], list[bool], list[int], list[int], int, bool]:
            raw_vals: list[float] = [0.0] * n_br
            tempo_vals: list[float] = [0.0] * n_br
            term_vals: list[bool] = [False] * n_br
            sdw_vals: list[int] = [cap_wave] * n_br
            gdw_vals: list[int] = [cap_wave] * n_br
            trunc = 0
            all_ok = True
            for bi in range(n_br):
                t = branch_tbls[bi]
                if t.done:
                    fo = normalize_finish_order(t.finish_order)
                    g_raw = float(compute_actor_signed_g_from_finish_order(fo, actor_seat))
                    sdw_i = self_done_wave[bi] if self_done_wave[bi] >= 0 else waves
                    gdw_i = game_done_wave[bi] if game_done_wave[bi] >= 0 else waves
                    raw_vals[bi] = g_raw
                    term_vals[bi] = True
                    sdw_vals[bi] = sdw_i
                    gdw_vals[bi] = gdw_i
                    disc = min(0.249, 0.004 * float(sdw_i) + 0.002 * float(gdw_i))
                    tempo_vals[bi] = g_raw - disc
                elif bi in leaf_q_est:
                    g_est = float(leaf_q_est[bi])
                    raw_vals[bi] = g_est
                    tempo_vals[bi] = g_est
                    term_vals[bi] = False
                    sdw_vals[bi] = self_done_wave[bi] if self_done_wave[bi] >= 0 else cap_wave
                    gdw_vals[bi] = cap_wave
                    trunc += 1
                else:
                    all_ok = False
                    trunc += 1
                    raw_vals[bi] = 0.0
                    tempo_vals[bi] = 0.0
                    term_vals[bi] = False
                    sdw_vals[bi] = self_done_wave[bi] if self_done_wave[bi] >= 0 else cap_wave
                    gdw_vals[bi] = cap_wave
            return raw_vals, tempo_vals, term_vals, sdw_vals, gdw_vals, trunc, all_ok

        while active_idxs:
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if elapsed_ms >= hard_fuse_ms:
                hard_tripped = True
                break
            if elapsed_ms >= soft_fuse_ms:
                soft_tripped = True
                break
            if waves >= int(max_waves):
                wave_cap_tripped = True
                break

            self.cpp.batch_advance_forced([branch_tbls[bi] for bi in active_idxs], num_threads=self.encode_threads)
            _record_done_waves(active_idxs, waves)
            need_nn = [bi for bi in active_idxs if not branch_tbls[bi].done]
            if not need_nn:
                break

            chunks = _partition_action_buckets(
                branch_tbls,
                need_nn,
                max_batch=min(16, self.wave_batch_size),
                max_work_ba=640,
                max_ratio=1.8,
            )

            wave_completed_clean = True
            pending_step_tbls: list[Any] = []
            pending_step_acts: list[int] = []
            wave_leaf_updates: dict[int, float] = {}

            for ch in chunks:
                a_max_ch = max(1, max(int(branch_tbls[bi].num_legal_actions) for bi in ch))
                est_ch_ms = max(last_chunk_ms * 1.05, 14.0 + 0.055 * float(a_max_ch))
                el_sub = (time.perf_counter() - t_start) * 1000.0
                if el_sub >= hard_fuse_ms or (el_sub + est_ch_ms) >= hard_fuse_ms:
                    hard_tripped = True
                    wave_completed_clean = False
                    break

                tc0 = time.perf_counter()
                sub_t = [branch_tbls[bi] for bi in ch]
                out = self.infer_tables(sub_t, return_m2=False, return_pv3=False)
                last_chunk_ms = (time.perf_counter() - tc0) * 1000.0
                ort_calls += 1
                acts = out["actions"]
                q_evs = out["q_ev"]
                for pos, bi in enumerate(ch):
                    tbl = branch_tbls[bi]
                    act = int(acts[pos])
                    qv = float(q_evs[pos][act])
                    same_team = (int(tbl.current_seat) % 2) == (int(actor_seat) % 2)
                    signed_q = qv if same_team else -qv
                    wave_leaf_updates[bi] = float(max(-4.0, min(4.0, signed_q)))
                    pending_step_tbls.append(tbl)
                    pending_step_acts.append(act)

            if not wave_completed_clean:
                break

            waves += 1
            leaf_q_est.update(wave_leaf_updates)
            self.cpp.batch_step_tables(
                pending_step_tbls,
                np.asarray(pending_step_acts, dtype=np.int32),
                advance_forced=True,
                num_threads=self.encode_threads,
            )
            _record_done_waves(need_nn, waves)
            snap_raw, snap_tempo, snap_term, snap_sdw, snap_gdw, snap_trunc, snap_ok = _snapshot_payoffs()
            if snap_ok:
                last_complete_raw_payoffs = snap_raw
                last_complete_tempo_payoffs = snap_tempo
                last_complete_is_terminal = snap_term
                last_complete_self_waves = snap_sdw
                last_complete_game_waves = snap_gdw
                last_complete_truncated = snap_trunc

            active_idxs = [bi for bi in need_nn if not branch_tbls[bi].done]

            el_after = (time.perf_counter() - t_start) * 1000.0
            if active_idxs:
                if el_after >= hard_fuse_ms:
                    hard_tripped = True
                    break
                if el_after >= soft_fuse_ms:
                    soft_tripped = True
                    break
                if waves >= int(max_waves):
                    wave_cap_tripped = True
                    break

        if (
            hard_tripped
            and last_complete_raw_payoffs is not None
            and last_complete_tempo_payoffs is not None
            and last_complete_is_terminal is not None
        ):
            raw_payoffs = last_complete_raw_payoffs
            tempo_payoffs = last_complete_tempo_payoffs
            out_is_terminal = last_complete_is_terminal
            out_self_waves = last_complete_self_waves or [cap_wave] * n_br
            out_game_waves = last_complete_game_waves or [cap_wave] * n_br
            truncated_count = last_complete_truncated
            all_evaluated = True
        else:
            raw_payoffs, tempo_payoffs, out_is_terminal, out_self_waves, out_game_waves, truncated_count, all_evaluated = (
                _snapshot_payoffs()
            )

        return {
            "payoffs": raw_payoffs,
            "raw_payoffs": raw_payoffs,
            "tempo_payoffs": tempo_payoffs,
            "is_terminal": out_is_terminal,
            "self_done_waves": out_self_waves,
            "game_done_waves": out_game_waves,
            "all_evaluated": all_evaluated,
            "ort_calls": ort_calls,
            "waves": waves,
            "truncated_count": truncated_count,
            "soft_fuse_tripped": soft_tripped,
            "hard_fuse_tripped": hard_tripped,
            "wave_cap_tripped": wave_cap_tripped,
        }

    def decide_fast_table(
        self,
        tbl: Any,
        *,
        pub_ctx: PublicRootContext | None = None,
        soft_fuse_ms: float = 2450.0,
        hard_fuse_ms: float = 2800.0,
        enable_search: bool = True,
        t0_override: float | None = None,
        seed_base: int | None = None,
        partner_reason: str = "ok",
        partner_reconciled: bool = False,
        fast_table_ok: bool | None = True,
        seat_double_mults_cw: tuple[int, int, int, int] | Sequence[int] | None = None,
        room_tag: str = "",
        beta_mult: float | None = None,
        human_pass_calibration: bool | None = None,
    ) -> S1ProdDecision:
        t0 = time.perf_counter() if t0_override is None else float(t0_override)
        hf_ms = max(0.0, float(hard_fuse_ms))
        sf_ms = min(max(0.0, float(soft_fuse_ms)), hf_ms)
        sbase = self.seed_base if seed_base is None else int(seed_base)

        try:
            root_out = self.infer_tables([tbl], return_m2=True, return_pv3=True)
        except Exception as ex:
            na = max(1, int(getattr(tbl, "num_legal_actions", 1)))
            total_ms = (time.perf_counter() - t0) * 1000.0
            return S1ProdDecision(
                action_idx=0,
                b05_top1_idx=0,
                route="degraded_zero_search",
                gate_kind="none",
                use_shared_model=True,
                partner_reason=partner_reason,
                partner_reconciled=partner_reconciled,
                search_triggered=False,
                search_overridden=False,
                soft_fuse_tripped=False,
                hard_fuse_tripped=False,
                wave_cap_tripped=False,
                degraded=True,
                degrade_reason=f"root_infer_error:{type(ex).__name__}",
                ort_calls=0,
                rollout_branches=0,
                rollout_waves=0,
                truncated_branches=0,
                root_ms=total_ms,
                sample_ms=0.0,
                rollout_ms=0.0,
                total_ms=total_ms,
                b05_scores=np.zeros((na,), dtype=np.float32),
                q_ev=np.zeros((na,), dtype=np.float32),
                fast_table_ok=fast_table_ok,
                fast_table_fail_code=f"root_infer_error:{type(ex).__name__}",
            )

        t_root = time.perf_counter()
        root_ms = (t_root - t0) * 1000.0
        b05_scores = root_out["scores"][0]
        q_ev = root_out["q_ev"][0]
        b05_top1 = int(root_out["actions"][0])
        pv3_a = root_out["pv3_a"][0]
        m2_own_54 = root_out["m2_owner_probs_54"][0]
        m2_th_14 = root_out["m2_threat_probs_14"][0]

        na = int(b05_scores.shape[0])
        if (not enable_search) or na <= 1 or tbl.done:
            return S1ProdDecision(
                action_idx=b05_top1,
                b05_top1_idx=b05_top1,
                route="b05_zero_search",
                gate_kind="none",
                use_shared_model=True,
                partner_reason=partner_reason,
                partner_reconciled=partner_reconciled,
                search_triggered=False,
                search_overridden=False,
                soft_fuse_tripped=False,
                hard_fuse_tripped=False,
                wave_cap_tripped=False,
                degraded=False,
                degrade_reason="",
                ort_calls=1,
                rollout_branches=0,
                rollout_waves=0,
                truncated_branches=0,
                root_ms=root_ms,
                sample_ms=0.0,
                rollout_ms=0.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                b05_scores=b05_scores,
                q_ev=q_ev,
                fast_table_ok=fast_table_ok,
            )

        seat = int(tbl.current_seat)
        pc = tbl.public_counts
        rel_pc = (int(pc[seat]), int(pc[(seat + 1) % 4]), int(pc[(seat + 2) % 4]), int(pc[(seat + 3) % 4]))
        exact_3p, _is_2v1 = is_3p_perfect_info(tbl, seat)
        gate_res = check_4p_selective_guard_trigger(rel_pc, na, pv3_a)

        if (not exact_3p) and (not gate_res.triggered):
            return S1ProdDecision(
                action_idx=b05_top1,
                b05_top1_idx=b05_top1,
                route="b05_zero_search",
                gate_kind="none",
                use_shared_model=True,
                partner_reason=partner_reason,
                partner_reconciled=partner_reconciled,
                search_triggered=False,
                search_overridden=False,
                soft_fuse_tripped=False,
                hard_fuse_tripped=False,
                wave_cap_tripped=False,
                degraded=False,
                degrade_reason="",
                ort_calls=1,
                rollout_branches=0,
                rollout_waves=0,
                truncated_branches=0,
                root_ms=root_ms,
                sample_ms=0.0,
                rollout_ms=0.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                b05_scores=b05_scores,
                q_ev=q_ev,
                fast_table_ok=fast_table_ok,
            )

        if (time.perf_counter() - t0) * 1000.0 >= hf_ms:
            return S1ProdDecision(
                action_idx=b05_top1,
                b05_top1_idx=b05_top1,
                route="s1_3p_rolling_1ply" if exact_3p else "s1_4p_guard",
                gate_kind="3p_exact_endgame" if exact_3p else gate_res.gate_kind,
                use_shared_model=True,
                partner_reason=partner_reason,
                partner_reconciled=partner_reconciled,
                search_triggered=True,
                search_overridden=False,
                soft_fuse_tripped=True,
                hard_fuse_tripped=True,
                wave_cap_tripped=False,
                degraded=False,
                degrade_reason="",
                ort_calls=1,
                rollout_branches=0,
                rollout_waves=0,
                truncated_branches=0,
                root_ms=root_ms,
                sample_ms=0.0,
                rollout_ms=0.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                b05_scores=b05_scores,
                q_ev=q_ev,
                fast_table_ok=fast_table_ok,
            )

        meta = tbl.legal_actions_arrays()[0]
        is_free_lead = bool(tbl.is_free_lead) or int(tbl.trick_kind) == 0 or int(tbl.trick_size) == 0
        holder_is_partner = (
            (not is_free_lead)
            and int(tbl.trick_greater_pos) >= 0
            and (((int(tbl.trick_greater_pos) - seat) % 4) == 2)
        )

        # === Route A: 3P Perfect-Info Endgame -> Rolling 1-Ply (K=8, 100% B05 self-play) ===
        if exact_3p:
            try:
                cands = select_structured_wide_candidates(
                    b05_scores, meta, pv3_a, k_target=self.k_root_3p, my_cards_rem=rel_pc[0]
                )
                if b05_top1 in cands:
                    cands = [b05_top1] + [int(c) for c in cands if int(c) != b05_top1]
                else:
                    cands = [b05_top1] + [int(c) for c in cands[: max(0, self.k_root_3p - 1)]]

                t_roll0 = time.perf_counter()
                branch_tbls: list[Any] = []
                for ca in cands:
                    cl = tbl.clone()
                    cl.step(int(ca))
                    branch_tbls.append(cl)

                r_res = self._rollout_branches_with_fuse(
                    branch_tbls,
                    seat,
                    t_start=t0,
                    max_waves=self.max_rollout_nn_waves_3p,
                    soft_fuse_ms=sf_ms,
                    hard_fuse_ms=hf_ms,
                )
                rollout_ms = (time.perf_counter() - t_roll0) * 1000.0

                if r_res["all_evaluated"]:
                    raw_evs = r_res["raw_payoffs"]
                    tempo_evs = r_res["tempo_payoffs"]
                    mx_sc = float(np.max(b05_scores[cands]))
                    protect_partner_pass = holder_is_partner and (int(meta[b05_top1, 0]) == KIND_PASS_IDX)
                    if not protect_partner_pass:
                        eff = [
                            float(tempo_evs[k]) + 1e-5 * float(b05_scores[cands[k]] - mx_sc)
                            for k in range(len(cands))
                        ]
                        chosen_act = int(cands[int(np.argmax(eff))])
                    else:
                        raw_pass = float(raw_evs[0])
                        strictly_better = [
                            k for k in range(1, len(cands)) if float(raw_evs[k]) > raw_pass + 1e-9
                        ]
                        if strictly_better:
                            best_k = max(
                                strictly_better,
                                key=lambda k: (
                                    float(raw_evs[k]),
                                    float(tempo_evs[k]) + 1e-5 * float(b05_scores[cands[k]] - mx_sc),
                                ),
                            )
                            chosen_act = int(cands[best_k])
                        else:
                            chosen_act = b05_top1
                else:
                    chosen_act = b05_top1

                return S1ProdDecision(
                    action_idx=chosen_act,
                    b05_top1_idx=b05_top1,
                    route="s1_3p_rolling_1ply",
                    gate_kind="3p_exact_endgame",
                    use_shared_model=True,
                    partner_reason=partner_reason,
                    partner_reconciled=partner_reconciled,
                    search_triggered=True,
                    search_overridden=bool(chosen_act != b05_top1),
                    soft_fuse_tripped=bool(r_res["soft_fuse_tripped"]),
                    hard_fuse_tripped=bool(r_res["hard_fuse_tripped"]),
                    wave_cap_tripped=bool(r_res["wave_cap_tripped"]),
                    degraded=False,
                    degrade_reason="",
                    ort_calls=1 + int(r_res["ort_calls"]),
                    rollout_branches=len(branch_tbls),
                    rollout_waves=int(r_res["waves"]),
                    truncated_branches=int(r_res["truncated_count"]),
                    root_ms=root_ms,
                    sample_ms=0.0,
                    rollout_ms=rollout_ms,
                    total_ms=(time.perf_counter() - t0) * 1000.0,
                    b05_scores=b05_scores,
                    q_ev=q_ev,
                    fast_table_ok=fast_table_ok,
                )
            except Exception as ex:
                return S1ProdDecision(
                    action_idx=b05_top1,
                    b05_top1_idx=b05_top1,
                    route="degraded_zero_search",
                    gate_kind="3p_exact_endgame",
                    use_shared_model=True,
                    partner_reason=partner_reason,
                    partner_reconciled=partner_reconciled,
                    search_triggered=True,
                    search_overridden=False,
                    soft_fuse_tripped=False,
                    hard_fuse_tripped=False,
                    wave_cap_tripped=False,
                    degraded=True,
                    degrade_reason=f"3p_search_error:{type(ex).__name__}",
                    ort_calls=1,
                    rollout_branches=0,
                    rollout_waves=0,
                    truncated_branches=0,
                    root_ms=root_ms,
                    sample_ms=0.0,
                    rollout_ms=0.0,
                    total_ms=(time.perf_counter() - t0) * 1000.0,
                    b05_scores=b05_scores,
                    q_ev=q_ev,
                    fast_table_ok=False,
                    fast_table_fail_code=f"3p_search_error:{type(ex).__name__}",
                )

        # === Route B: 4P Life-or-Death Gate -> V2_PureSearch (K=5, W=22, W_m2_struct_human, 3-Lock 1T) ===
        t_samp0 = time.perf_counter()
        mult_applied = False
        human_pass_cal_applied = False
        try:
            if pub_ctx is not None:
                ctx = pub_ctx
            elif int(getattr(tbl, "step_count", 0)) > 0 or int(np.asarray(tbl.played_by_seat(), dtype=np.int32).sum()) > 0:
                return S1ProdDecision(
                    action_idx=b05_top1,
                    b05_top1_idx=b05_top1,
                    route="degraded_zero_search",
                    gate_kind=gate_res.gate_kind,
                    use_shared_model=True,
                    partner_reason=partner_reason,
                    partner_reconciled=partner_reconciled,
                    search_triggered=True,
                    search_overridden=False,
                    soft_fuse_tripped=False,
                    hard_fuse_tripped=False,
                    wave_cap_tripped=False,
                    degraded=True,
                    degrade_reason="missing_pub_ctx_for_midgame_4p_table",
                    ort_calls=1,
                    rollout_branches=0,
                    rollout_waves=0,
                    truncated_branches=0,
                    root_ms=root_ms,
                    sample_ms=(time.perf_counter() - t_samp0) * 1000.0,
                    rollout_ms=0.0,
                    total_ms=(time.perf_counter() - t0) * 1000.0,
                    b05_scores=b05_scores,
                    q_ev=q_ev,
                    fast_table_ok=False,
                    fast_table_fail_code="missing_pub_ctx_for_midgame_4p_table",
                )
            else:
                ctx = build_public_root_context_from_table_safe(tbl)

            cands, _cand_tags = select_v2_pruned_candidates(
                tbl, b05_scores, pv3_a, k_max=self.k_root_4p
            )
            if len(cands) <= 1:
                return S1ProdDecision(
                    action_idx=b05_top1,
                    b05_top1_idx=b05_top1,
                    route="b05_zero_search",
                    gate_kind=gate_res.gate_kind,
                    use_shared_model=True,
                    partner_reason=partner_reason,
                    partner_reconciled=partner_reconciled,
                    search_triggered=False,
                    search_overridden=False,
                    soft_fuse_tripped=False,
                    hard_fuse_tripped=False,
                    wave_cap_tripped=False,
                    degraded=False,
                    degrade_reason="",
                    ort_calls=1,
                    rollout_branches=0,
                    rollout_waves=0,
                    truncated_branches=0,
                    root_ms=root_ms,
                    sample_ms=(time.perf_counter() - t_samp0) * 1000.0,
                    rollout_ms=0.0,
                    total_ms=(time.perf_counter() - t0) * 1000.0,
                    b05_scores=b05_scores,
                    q_ev=q_ev,
                    fast_table_ok=fast_table_ok,
                )

            beta_use = self.beta_mult_4p if beta_mult is None else float(beta_mult)
            pass_cal_use = (
                self.human_pass_calibration_4p
                if human_pass_calibration is None
                else bool(human_pass_calibration)
            )
            w_seed = _derive_public_world_seed(ctx, sbase)
            ws = sample_w_m2_struct_human_worlds(
                self.cpp,
                ctx,
                m2_owner_probs_54=m2_own_54,
                m2_threat_probs_14=m2_th_14,
                doubling_prior=self.doubling_prior,
                seat_double_mults_cw=seat_double_mults_cw,
                room_tag=str(room_tag or ""),
                beta_mult=beta_use,
                human_pass_calibration=pass_cal_use,
                m_small=min(4, self.m_worlds_4p),
                m_large=self.m_worlds_4p,
                pool_size=self.pool_m2_struct,
                seed=w_seed,
            )
            world_tbls = ws["tables"]
            mult_applied = bool(ws.get("mult_applied", False))
            human_pass_cal_applied = bool(ws.get("human_pass_calibration", False))
            sample_ms = (time.perf_counter() - t_samp0) * 1000.0
        except Exception as ex:
            return S1ProdDecision(
                action_idx=b05_top1,
                b05_top1_idx=b05_top1,
                route="degraded_zero_search",
                gate_kind=gate_res.gate_kind,
                use_shared_model=True,
                partner_reason=partner_reason,
                partner_reconciled=partner_reconciled,
                search_triggered=True,
                search_overridden=False,
                soft_fuse_tripped=False,
                hard_fuse_tripped=False,
                wave_cap_tripped=False,
                degraded=True,
                degrade_reason=f"4p_sampler_error:{type(ex).__name__}",
                ort_calls=1,
                rollout_branches=0,
                rollout_waves=0,
                truncated_branches=0,
                root_ms=root_ms,
                sample_ms=(time.perf_counter() - t_samp0) * 1000.0,
                rollout_ms=0.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                b05_scores=b05_scores,
                q_ev=q_ev,
                fast_table_ok=False,
                fast_table_fail_code=f"4p_sampler_error:{type(ex).__name__}",
            )

        if (time.perf_counter() - t0) * 1000.0 >= hf_ms:
            return S1ProdDecision(
                action_idx=b05_top1,
                b05_top1_idx=b05_top1,
                route="s1_4p_guard",
                gate_kind=gate_res.gate_kind,
                use_shared_model=True,
                partner_reason=partner_reason,
                partner_reconciled=partner_reconciled,
                search_triggered=True,
                search_overridden=False,
                soft_fuse_tripped=True,
                hard_fuse_tripped=True,
                wave_cap_tripped=False,
                degraded=False,
                degrade_reason="",
                ort_calls=1,
                rollout_branches=0,
                rollout_waves=0,
                truncated_branches=0,
                root_ms=root_ms,
                sample_ms=sample_ms,
                rollout_ms=0.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                b05_scores=b05_scores,
                q_ev=q_ev,
                fast_table_ok=fast_table_ok,
                mult_applied=mult_applied,
                human_pass_cal_applied=human_pass_cal_applied,
            )

        t_roll0 = time.perf_counter()
        try:
            k_len = len(cands)
            m_len = len(world_tbls)
            branch_tbls = []
            for ca in cands:
                for wt in world_tbls:
                    cl = wt.clone()
                    cl.step(int(ca))
                    branch_tbls.append(cl)

            r_res = self._rollout_branches_with_fuse(
                branch_tbls,
                seat,
                t_start=t0,
                max_waves=self.max_rollout_nn_waves_4p,
                soft_fuse_ms=sf_ms,
                hard_fuse_ms=hf_ms,
            )
            rollout_ms = (time.perf_counter() - t_roll0) * 1000.0

            switched_via_3lock_1t = False
            if r_res["all_evaluated"]:
                g_raw_mat = np.asarray(r_res["raw_payoffs"], dtype=np.float64).reshape(k_len, m_len)
                if "is_terminal" in r_res:
                    is_term_mat = np.asarray(r_res["is_terminal"], dtype=bool).reshape(k_len, m_len)
                else:
                    is_term_mat = np.full(
                        (k_len, m_len),
                        bool(int(r_res.get("truncated_count", 0)) == 0),
                        dtype=bool,
                    )
                if "self_done_waves" in r_res and "game_done_waves" in r_res:
                    sdw_mat = np.asarray(r_res["self_done_waves"], dtype=np.float64).reshape(k_len, m_len)
                    gdw_mat = np.asarray(r_res["game_done_waves"], dtype=np.float64).reshape(k_len, m_len)
                else:
                    g_tempo_fb = np.asarray(r_res["tempo_payoffs"], dtype=np.float64).reshape(k_len, m_len)
                    sdw_mat = np.maximum(0.0, (g_raw_mat - g_tempo_fb) / 0.004)
                    gdw_mat = np.zeros((k_len, m_len), dtype=np.float64)
                cand_scores = np.asarray([float(b05_scores[c]) for c in cands], dtype=np.float64)
                cand_is_1t = np.asarray(
                    [
                        (int(meta[int(ca), 0]) != KIND_PASS_IDX)
                        and ((int(meta[int(ca), 2]) == rel_pc[0]) or (float(pv3_a[int(ca), 12]) > 0.5))
                        for ca in cands
                    ],
                    dtype=bool,
                )
                is_fl, holder_is_enemy, _holder_is_partner, holder_c = _extract_trick_holder_info(tbl, seat)
                sel = select_v2_action_lcb_tempo(
                    g_raw_mat,
                    is_term_mat,
                    sdw_mat,
                    gdw_mat,
                    cand_scores,
                    cand_is_1t,
                    alpha_diff=self.alpha_diff_4p,
                    tau_diff=self.tau_diff_4p,
                    enable_tempo_and_3lock_1t=True,
                    is_free_lead=is_fl,
                    holder_is_enemy=holder_is_enemy,
                    holder_cards_rem=holder_c,
                )
                best_k = int(sel["best_k"])
                switched_via_3lock_1t = bool(sel.get("switched_via_3lock_1t", False))
                chosen_act = int(cands[best_k])
            else:
                chosen_act = b05_top1

            return S1ProdDecision(
                action_idx=chosen_act,
                b05_top1_idx=b05_top1,
                route="s1_4p_guard",
                gate_kind=gate_res.gate_kind,
                use_shared_model=True,
                partner_reason=partner_reason,
                partner_reconciled=partner_reconciled,
                search_triggered=True,
                search_overridden=bool(chosen_act != b05_top1),
                soft_fuse_tripped=bool(r_res["soft_fuse_tripped"]),
                hard_fuse_tripped=bool(r_res["hard_fuse_tripped"]),
                wave_cap_tripped=bool(r_res["wave_cap_tripped"]),
                degraded=False,
                degrade_reason="",
                ort_calls=1 + int(r_res["ort_calls"]),
                rollout_branches=len(branch_tbls),
                rollout_waves=int(r_res["waves"]),
                truncated_branches=int(r_res["truncated_count"]),
                root_ms=root_ms,
                sample_ms=sample_ms,
                rollout_ms=rollout_ms,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                b05_scores=b05_scores,
                q_ev=q_ev,
                fast_table_ok=fast_table_ok,
                mult_applied=mult_applied,
                human_pass_cal_applied=human_pass_cal_applied,
                switched_via_3lock_1t=switched_via_3lock_1t,
            )
        except Exception as ex:
            return S1ProdDecision(
                action_idx=b05_top1,
                b05_top1_idx=b05_top1,
                route="degraded_zero_search",
                gate_kind=gate_res.gate_kind,
                use_shared_model=True,
                partner_reason=partner_reason,
                partner_reconciled=partner_reconciled,
                search_triggered=True,
                search_overridden=False,
                soft_fuse_tripped=False,
                hard_fuse_tripped=False,
                wave_cap_tripped=False,
                degraded=True,
                degrade_reason=f"4p_rollout_error:{type(ex).__name__}",
                ort_calls=1,
                rollout_branches=0,
                rollout_waves=0,
                truncated_branches=0,
                root_ms=root_ms,
                sample_ms=sample_ms,
                rollout_ms=(time.perf_counter() - t_roll0) * 1000.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                b05_scores=b05_scores,
                q_ev=q_ev,
                fast_table_ok=False,
                fast_table_fail_code=f"4p_rollout_error:{type(ex).__name__}",
                mult_applied=mult_applied,
                human_pass_cal_applied=human_pass_cal_applied,
            )

    def decide_turn(
        self,
        *,
        my_seat_cw: int,
        level_label: str,
        hand_labels: Sequence[str],
        public_counts_rel: Sequence[int],
        played_rel_4x54: Any,
        current_kind: str | None,
        current_rank: str | None,
        current_size: int,
        current_cards: Sequence[str] | None,
        last_player_rel: int | None,
        history_events: Sequence[dict[str, Any]],
        canonical_actions: Sequence[CanonicalAction],
        first_finisher_rel: int = -1,
        partner_obs: PartnerHandObservation | None = None,
        local_match_id: str | None = None,
        local_first_seat_cw: int | None = None,
        local_deal_ts: float | None = None,
        soft_fuse_ms: float = 2450.0,
        hard_fuse_ms: float = 2800.0,
        enable_search: bool = True,
        seed_base: int | None = None,
        seat_double_mults_cw: tuple[int, int, int, int] | Sequence[int] | None = None,
        room_tag: str = "",
    ) -> S1ProdDecision:
        """Execute full S1 turn decision with Defect A and Defect B fixes guaranteed."""
        t0 = time.perf_counter()
        n_act = len(canonical_actions)
        if n_act <= 0:
            raise ValueError("canonical_actions must be non-empty")

        self.last_degraded_dual_phys_nonzero = None
        self.last_degraded_phys_v3_nonzero = None
        self.last_degraded_zero_fallback = None
        self.last_degraded_dual_phys_source = ""
        self.last_degraded_phys_v3_source = ""

        step: DualSharedStepInputs = encode_dual_shared_v1_step(
            my_seat=int(my_seat_cw),
            level=level_label,
            my_hand=hand_labels,
            public_counts_rel=public_counts_rel,
            played_by_rel_seat=played_rel_4x54,
            current_kind=current_kind,
            current_rank=current_rank,
            current_size=int(current_size),
            current_cards=current_cards,
            last_player_rel=last_player_rel,
            history_events=history_events,
            canonical_actions=canonical_actions,
            partner_obs=partner_obs,
            first_finisher_rel=int(first_finisher_rel),
            local_match_id=local_match_id,
            local_first_seat=local_first_seat_cw,
            local_deal_ts=local_deal_ts,
            deal_ts_tolerance_sec=self.deal_ts_tolerance_sec,
            allow_suffix_reconcile=self.allow_suffix_reconcile,
            infer_empty_when_partner_finished=True,
        )

        # 1. Missing/stale/invalid partner hand -> real stateless encoding with partner_hand=0 (Defect B fix).
        if not step.use_shared_model:
            sc_deg, q_deg = self.infer_degraded_step(
                step,
                level=level_label,
                public_counts_rel=public_counts_rel,
                current_kind=current_kind,
                current_rank=current_rank,
                current_size=current_size,
                current_cards=current_cards,
                last_player_rel=last_player_rel,
                canonical_actions=canonical_actions,
            )
            top1 = int(np.argsort(-sc_deg, kind="stable")[0])
            total_ms = (time.perf_counter() - t0) * 1000.0
            return S1ProdDecision(
                action_idx=top1,
                b05_top1_idx=top1,
                route="degraded_zero_search",
                gate_kind="none",
                use_shared_model=False,
                partner_reason=step.partner_reason,
                partner_reconciled=step.partner_reconciled,
                search_triggered=False,
                search_overridden=False,
                soft_fuse_tripped=False,
                hard_fuse_tripped=False,
                wave_cap_tripped=False,
                degraded=True,
                degrade_reason=f"partner_frame_invalid:{step.partner_reason}",
                ort_calls=1,
                rollout_branches=0,
                rollout_waves=0,
                truncated_branches=0,
                root_ms=total_ms,
                sample_ms=0.0,
                rollout_ms=0.0,
                total_ms=total_ms,
                b05_scores=sc_deg,
                q_ev=q_deg,
                fast_table_ok=None,
                fast_table_fail_code="",
            )

        # 2. Native extensions disabled/unavailable -> pure-Python stateless dual_phys + zero-search legal fallback.
        if self.cpp is None or self.q15m_cpp is None:
            sc_deg, q_deg = self.infer_degraded_step(
                step,
                level=level_label,
                public_counts_rel=public_counts_rel,
                current_kind=current_kind,
                current_rank=current_rank,
                current_size=current_size,
                current_cards=current_cards,
                last_player_rel=last_player_rel,
                canonical_actions=canonical_actions,
            )
            top1 = int(np.argsort(-sc_deg, kind="stable")[0])
            total_ms = (time.perf_counter() - t0) * 1000.0
            return S1ProdDecision(
                action_idx=top1,
                b05_top1_idx=top1,
                route="degraded_zero_search",
                gate_kind="none",
                use_shared_model=True,
                partner_reason=step.partner_reason,
                partner_reconciled=step.partner_reconciled,
                search_triggered=False,
                search_overridden=False,
                soft_fuse_tripped=False,
                hard_fuse_tripped=False,
                wave_cap_tripped=False,
                degraded=True,
                degrade_reason="native_unavailable",
                ort_calls=1,
                rollout_branches=0,
                rollout_waves=0,
                truncated_branches=0,
                root_ms=total_ms,
                sample_ms=0.0,
                rollout_ms=0.0,
                total_ms=total_ms,
                b05_scores=sc_deg,
                q_ev=q_deg,
                fast_table_ok=False,
                fast_table_fail_code="native_unavailable",
            )

        # 3. Reconstruct FastTable + FULL PublicRootContext with history_steps & enemy_pass_events (Defect A fix).
        active_tbl: Any | None = None
        reconstructed_pub_ctx: PublicRootContext | None = None
        fail_code = ""
        try:
            assert step.partner_state is not None
            ft_diag: dict[str, Any] = {}
            my_54 = np.rint(step.state_vec[:CARD_DIM] * 2.0).astype(np.int16)
            part_54 = np.rint(step.partner_state[:CARD_DIM] * 2.0).astype(np.int16)
            active_tbl = reconstruct_midgame_fast_table(
                fast_table_cls=self.cpp.FastTable,
                my_seat=int(my_seat_cw),
                level=level_label,
                my_hand_54=my_54,
                partner_hand_54=part_54,
                public_counts_rel=public_counts_rel,
                played_by_rel_seat=played_rel_4x54,
                history_events=history_events,
                current_kind=current_kind,
                current_rank=current_rank,
                current_size=int(current_size),
                local_first_seat=local_first_seat_cw,
                diag_out=ft_diag,
            )
            if active_tbl is None:
                fail_code = str(ft_diag.get("fail_code") or "reconstruct_returned_none")
            else:
                hist_steps = ft_diag.get("history_steps") or []
                if history_events and not hist_steps:
                    fail_code = "empty_history_steps"
                else:
                    try:
                        raw_pass_evs = ft_diag.get("pass_events_raw")
                        if raw_pass_evs is not None:
                            reconstructed_pub_ctx = build_public_root_context_from_replay_diag(
                                active_tbl,
                                hist_steps,
                                raw_pass_evs,
                            )
                        else:
                            reconstructed_pub_ctx = build_public_root_context_from_reconstructed_table(
                                self.cpp,
                                active_tbl,
                                hist_steps,
                            )
                    except Exception as ctx_ex:
                        self.warning_counts[f"pub_ctx_reconstruct_failed:{type(ctx_ex).__name__}"] += 1
                        reconstructed_pub_ctx = None
                        fail_code = f"pub_ctx_failed:{type(ctx_ex).__name__}"
        except Exception as ex:
            active_tbl = None
            fail_code = f"reconstruct_exc:{type(ex).__name__}"

        if active_tbl is None:
            sc_deg, q_deg = self.infer_degraded_step(
                step,
                level=level_label,
                public_counts_rel=public_counts_rel,
                current_kind=current_kind,
                current_rank=current_rank,
                current_size=current_size,
                current_cards=current_cards,
                last_player_rel=last_player_rel,
                canonical_actions=canonical_actions,
            )
            top1 = int(np.argsort(-sc_deg, kind="stable")[0])
            total_ms = (time.perf_counter() - t0) * 1000.0
            return S1ProdDecision(
                action_idx=top1,
                b05_top1_idx=top1,
                route="degraded_zero_search",
                gate_kind="none",
                use_shared_model=True,
                partner_reason=step.partner_reason,
                partner_reconciled=step.partner_reconciled,
                search_triggered=False,
                search_overridden=False,
                soft_fuse_tripped=False,
                hard_fuse_tripped=False,
                wave_cap_tripped=False,
                degraded=True,
                degrade_reason=f"fast_table_reconstruct_failed:{fail_code}",
                ort_calls=1,
                rollout_branches=0,
                rollout_waves=0,
                truncated_branches=0,
                root_ms=total_ms,
                sample_ms=0.0,
                rollout_ms=0.0,
                total_ms=total_ms,
                b05_scores=sc_deg,
                q_ev=q_deg,
                fast_table_ok=False,
                fast_table_fail_code=fail_code,
            )

        ft_ok = reconstructed_pub_ctx is not None
        seed_use = self.seed_base if seed_base is None else int(seed_base)
        if seed_base is None and local_match_id is not None:
            seed_bytes = hashlib.sha256(str(local_match_id).encode("utf-8")).digest()
            seed_use = int.from_bytes(seed_bytes[:8], "little") & 0x7FFF_FFFF

        dec_raw = self.decide_fast_table(
            active_tbl,
            pub_ctx=reconstructed_pub_ctx,
            soft_fuse_ms=soft_fuse_ms,
            hard_fuse_ms=hard_fuse_ms,
            enable_search=enable_search,
            t0_override=t0,
            seed_base=seed_use,
            partner_reason=step.partner_reason,
            partner_reconciled=step.partner_reconciled,
            fast_table_ok=ft_ok,
            seat_double_mults_cw=seat_double_mults_cw,
            room_tag=room_tag,
        )

        mapped_chosen = map_fast_table_action_to_canonical_idx(active_tbl, dec_raw.action_idx, canonical_actions)
        mapped_b05 = map_fast_table_action_to_canonical_idx(active_tbl, dec_raw.b05_top1_idx, canonical_actions)
        if mapped_chosen is None or not (0 <= int(mapped_chosen) < n_act):
            self.warning_counts["canonical_action_remap_fallback"] += 1
            sc_deg, q_deg = self.infer_degraded_step(
                step,
                level=level_label,
                public_counts_rel=public_counts_rel,
                current_kind=current_kind,
                current_rank=current_rank,
                current_size=current_size,
                current_cards=current_cards,
                last_player_rel=last_player_rel,
                canonical_actions=canonical_actions,
            )
            top1 = int(np.argsort(-sc_deg, kind="stable")[0])
            return S1ProdDecision(
                action_idx=top1,
                b05_top1_idx=top1,
                route="degraded_zero_search",
                gate_kind=dec_raw.gate_kind,
                use_shared_model=True,
                partner_reason=step.partner_reason,
                partner_reconciled=step.partner_reconciled,
                search_triggered=dec_raw.search_triggered,
                search_overridden=False,
                soft_fuse_tripped=dec_raw.soft_fuse_tripped,
                hard_fuse_tripped=dec_raw.hard_fuse_tripped,
                wave_cap_tripped=dec_raw.wave_cap_tripped,
                degraded=True,
                degrade_reason="canonical_action_remap_failed",
                ort_calls=dec_raw.ort_calls + 1,
                rollout_branches=dec_raw.rollout_branches,
                rollout_waves=dec_raw.rollout_waves,
                truncated_branches=dec_raw.truncated_branches,
                root_ms=dec_raw.root_ms,
                sample_ms=dec_raw.sample_ms,
                rollout_ms=dec_raw.rollout_ms,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                b05_scores=sc_deg,
                q_ev=q_deg,
                fast_table_ok=False,
                fast_table_fail_code="canonical_action_remap_failed",
            )

        perm = align_fast_table_to_canonical(active_tbl, canonical_actions)
        if perm is not None and len(perm) == n_act:
            inv_sc = np.zeros((n_act,), dtype=np.float32)
            inv_q = np.zeros((n_act,), dtype=np.float32)
            for ft_i, can_i in enumerate(perm):
                inv_sc[int(can_i)] = dec_raw.b05_scores[ft_i]
                inv_q[int(can_i)] = dec_raw.q_ev[ft_i]
        else:
            inv_sc = dec_raw.b05_scores
            inv_q = dec_raw.q_ev

        return S1ProdDecision(
            action_idx=int(mapped_chosen),
            b05_top1_idx=int(mapped_b05) if mapped_b05 is not None else int(mapped_chosen),
            route=dec_raw.route,
            gate_kind=dec_raw.gate_kind,
            use_shared_model=True,
            partner_reason=step.partner_reason,
            partner_reconciled=step.partner_reconciled,
            search_triggered=dec_raw.search_triggered,
            search_overridden=dec_raw.search_overridden,
            soft_fuse_tripped=dec_raw.soft_fuse_tripped,
            hard_fuse_tripped=dec_raw.hard_fuse_tripped,
            wave_cap_tripped=dec_raw.wave_cap_tripped,
            degraded=dec_raw.degraded,
            degrade_reason=dec_raw.degrade_reason,
            ort_calls=dec_raw.ort_calls,
            rollout_branches=dec_raw.rollout_branches,
            rollout_waves=dec_raw.rollout_waves,
            truncated_branches=dec_raw.truncated_branches,
            root_ms=dec_raw.root_ms,
            sample_ms=dec_raw.sample_ms,
            rollout_ms=dec_raw.rollout_ms,
            total_ms=(time.perf_counter() - t0) * 1000.0,
            b05_scores=inv_sc,
            q_ev=inv_q,
            fast_table_ok=dec_raw.fast_table_ok,
            fast_table_fail_code=dec_raw.fast_table_fail_code or ("" if ft_ok else fail_code),
            mult_applied=dec_raw.mult_applied,
            human_pass_cal_applied=dec_raw.human_pass_cal_applied,
            switched_via_3lock_1t=dec_raw.switched_via_3lock_1t,
            v2_engine_tag=dec_raw.v2_engine_tag,
        )


__all__ = [
    "MERGED_ONNX_INPUT_NAMES",
    "MERGED_ONNX_MODEL_FAMILY",
    "MERGED_ONNX_OUTPUT_NAMES",
    "OrtDualNativeS1Engine",
    "PHYS_V3_ACTION_DIM",
    "PHYS_V3_STATE_DIM",
    "S1ProdDecision",
    "build_public_root_context_from_reconstructed_table",
    "build_public_root_context_from_replay_diag",
    "build_public_root_context_from_table_safe",
]
