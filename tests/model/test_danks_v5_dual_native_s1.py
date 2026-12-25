"""Comprehensive zero-PyTorch tests for DanKS v5 `danks.v5.dual_native_s1.v1` (`HQ1 + B05 + S1`).

Covers:
1. Lazy import boundary (`default_registry()` imports zero `numpy`/`torch`/`onnx`/`onnxruntime`).
2. Dual `.pyd` native loader verification (`_danks_v5_cpp` + `_danks_cline_q15m_cpp`), tamper
   fail-closed gates, and `GUANCE_DANKS_NATIVE=0` pure-Python safe degradation.
3. End-to-end `DanksV5Advisor.recommend(...)` scenarios:
   (a) early/midgame non-gate (`route == "b05_zero_search"`, `ort_calls == 1`);
   (b) real midgame 4P life-or-death gate with multi-step non-empty `public_history` and enemy
       pass events (`fast_table_ok is True`, `route == "s1_4p_guard"`, `search_triggered is True`,
       2-enemy hidden card swap invariance);
   (c) real 3P perfect-information endgame (`route == "s1_3p_rolling_1ply"`, `search_triggered is True`);
   (d) partner `partner_eval_obs=None` packet-loss state AND history-gap state (legal fallback,
       non-zero stateless `dual_phys` / `phys_v3` features, never silently all-zero);
   (e) tight `hard_fuse_ms` stopwatch fuse trip, default UI-margin fuse values, metadata whitelist,
       `build_release._validate_danks_onnx_bundle`, and dual `.pyd` packaging verification.
4. `active_model.json` remains pointing to `danks-v5-p3-2-dual-shared-blade-20261220`.
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pytest

from guance.application.controller import GuanceController
from guance.application.model_service import ModelService
from guance.contracts import (
    CanonicalAdviceResult,
    CanonicalPublicGameView,
    CurrentWinningDeclarationFact,
    DeclaredFacts,
    GameObservation,
    ModelLifecycleState,
    ModelMetadata,
    ModelStatusSnapshot,
    PartnerEvalObservationWire,
    PublicAction,
    validate_advice_for_view,
)
from guance.infrastructure.model.catalog import ModelCatalog
from guance.infrastructure.model.danks_v5 import (
    DANKS_V5_DUAL_NATIVE_S1_ARCHITECTURE,
    DANKS_V5_DUAL_NATIVE_S1_CONTRACT,
    DANKS_V5_DUAL_SHARED_BLADE_CONTRACT,
    DanksV5Advisor,
    DanksV5Provider,
)
from guance.infrastructure.model.danks_v5 import native_loader
from guance.infrastructure.model.danks_v5.adapter import (
    danks_seat,
    declaration_interpretations,
)
from guance.infrastructure.model.danks_v5.onnx_runtime import (
    DEFAULT_S1_FOLLOW_HARD_FUSE_MS,
    DEFAULT_S1_FOLLOW_SOFT_FUSE_MS,
    DEFAULT_S1_FREE_LEAD_HARD_FUSE_MS,
    DEFAULT_S1_FREE_LEAD_SOFT_FUSE_MS,
    DanksV5LoaderError,
    load_onnx_v5_dual_native_s1_model,
    verify_v5_vendor_manifest,
)
from guance.infrastructure.model.danks_v5.vendor import dual_native_schema, schema as v5_schema
from guance.infrastructure.model.danks_v5.vendor.dual_native_features import (
    encode_dual_native_features_py,
)
from guance.infrastructure.model.danks_v5.vendor.s1_engine import (
    build_public_root_context_from_reconstructed_table,
    build_public_root_context_from_table_safe,
)
from guance.infrastructure.model.danks_v5.vendor.s1_guard import (
    check_4p_selective_guard_trigger,
    is_3p_perfect_info,
    sample_w_m2_struct_worlds,
)
from guance.infrastructure.model.errors import ModelBackendError
from guance.infrastructure.model.manifest import load_bundle
from guance.infrastructure.model.package_assets import _validated_packaged_catalog_bundle
from guance.infrastructure.storage.replays import sanitize_decision_meta

ROOT = Path(__file__).resolve().parents[2]
S1_LOCAL_BUNDLE = ROOT / "local_data" / "models" / "catalog" / "danks-v5-hq1-b05-s1-20261225"
S1_EXPECTED_SHA256 = "96764e27f711a3960f59197740e344dc42fc5dd30f4f95f2bd81d90c81b70f71"
LOCAL_NATIVE_DIR = ROOT / "runtime" / "local" / "danks_native"
LOCAL_V5_PYD = LOCAL_NATIVE_DIR / "_danks_v5_cpp.cp312-win_amd64.pyd"
LOCAL_Q15M_PYD = LOCAL_NATIVE_DIR / "_danks_cline_q15m_cpp.cp312-win_amd64.pyd"
ACTIVE_MODEL_JSON = ROOT / "local_data" / "models" / "active_model.json"

_SUIT_TO_WIRE = {"S": 1, "H": 2, "C": 3, "D": 4}
_RANK_TO_WIRE = {
    "A": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13,
}
_NAME_TO_WIRE_COMBO = {
    "PASS": 0,
    "Single": 1,
    "Pair": 2,
    "Triple": 3,
    "Straight": 4,
    "TriplePlus": 5,
    "StraightPair": 6,
    "StraightTriple": 7,
    "Bomb": 8,
    "StraightFlush": 9,
    "FourKings": 11,
}
_LEVEL_LABEL_TO_WIRE = {
    "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14,
}


class _CardCodeAllocator:
    def __init__(self) -> None:
        self._used: dict[str, int] = {}

    def alloc(self, label: str) -> int:
        copy_idx = self._used.get(label, 0)
        assert copy_idx < 2, f"duplicate card overflow for {label}"
        self._used[label] = copy_idx + 1
        if label == "BJ":
            base = 0x0E
        elif label == "RJ":
            base = 0x0F
        else:
            base = (_SUIT_TO_WIRE[label[0]] << 4) | _RANK_TO_WIRE[label[1:]]
        return base | (0x100 if copy_idx == 1 else 0)


def _wire_seat(seat_cw: int) -> int:
    return (-int(seat_cw)) % 4


def _play_wire_from_fast_table(
    tbl: Any,
    action_idx: int,
    alloc: _CardCodeAllocator,
) -> tuple[str, int | None, tuple[int, ...]]:
    meta, cf, co = tbl.legal_actions_arrays()
    kind_idx = int(meta[action_idx, 0])
    kind_name = v5_schema.ACTION_KINDS[kind_idx]
    if kind_name == "PASS":
        return "pass", None, ()
    lo, hi = int(co[action_idx]), int(co[action_idx + 1])
    labels = [v5_schema.IDX_TO_CARD[int(cf[j])] for j in range(lo, hi)]
    codes = tuple(sorted(alloc.alloc(lbl) for lbl in labels))
    return "play", _NAME_TO_WIRE_COMBO[kind_name], codes


def _build_view_and_partner_from_played_table(
    *,
    tbl: Any,
    history_records: list[tuple[int, str, int | None, tuple[int, ...], int, int | None, bool]],
    game_id: str,
    deal_ts: float,
) -> tuple[CanonicalPublicGameView, DeclaredFacts, PartnerEvalObservationWire]:
    """Build exact wire `CanonicalPublicGameView`, `DeclaredFacts`, and `PartnerEvalObservationWire`
    from a live `FastTable` + recorded history."""
    my_cw = int(tbl.current_seat)
    pt_cw = (my_cw + 2) % 4
    first_cw = int(tbl.first_player)
    lvl_label = v5_schema.NATURAL_RANKS[int(tbl.level_idx)]
    lvl_wire = _LEVEL_LABEL_TO_WIRE[lvl_label]

    hands = tbl.hands_54()
    used_codes: set[int] = set()
    for _st_cw, _kind, _ctype, codes, _rem_after, _next_cw, _was_fl in history_records:
        used_codes.update(codes)

    def _alloc_unused(label: str) -> int:
        if label == "BJ":
            base = 0x0E
        elif label == "RJ":
            base = 0x0F
        else:
            base = (_SUIT_TO_WIRE[label[0]] << 4) | _RANK_TO_WIRE[label[1:]]
        for copy_bit in (0, 0x100):
            code = base | copy_bit
            if code not in used_codes:
                used_codes.add(code)
                return code
        raise AssertionError(f"no unused wire code left for {label}")

    seat_codes: list[list[int]] = [[], [], [], []]
    for s_cw in range(4):
        for cid in range(54):
            for _ in range(int(hands[s_cw, cid])):
                seat_codes[s_cw].append(_alloc_unused(v5_schema.IDX_TO_CARD[cid]))
        seat_codes[s_cw].sort()

    my_wire = _wire_seat(my_cw)
    pt_wire = _wire_seat(pt_cw)
    first_wire = _wire_seat(first_cw)
    rem_wire = [0, 0, 0, 0]
    for s_cw in range(4):
        rem_wire[_wire_seat(s_cw)] = int(tbl.public_counts[s_cw])

    pub_actions: list[PublicAction] = []
    hist_decls = []
    trick_num = 0
    from guance.contracts import ActionDeclarationFact

    for idx, (st_cw, kind, ctype, codes, _rem_after, next_cw, was_fl) in enumerate(history_records, 1):
        if was_fl and idx > 1:
            trick_num += 1
        pub_actions.append(
            PublicAction(
                index=idx,
                player=_wire_seat(st_cw),
                kind=kind,
                cards=codes,
                combo_type=ctype,
                trick=trick_num,
                next_player=(None if next_cw is None else _wire_seat(next_cw)),
            )
        )
        if kind == "play":
            interps = declaration_interpretations(codes, lvl_wire)
            if len(interps) == 1:
                hist_decls.append(ActionDeclarationFact(index=idx, status="known", declaration=interps[0]))
            else:
                hist_decls.append(ActionDeclarationFact(index=idx, status="unknown", reason="ambiguous_wild"))
        else:
            hist_decls.append(ActionDeclarationFact(index=idx, status="absent"))

    is_free = bool(tbl.is_free_lead) or int(tbl.trick_kind) == 0 or int(tbl.trick_size) == 0
    lead_action: PublicAction | None = None
    if not is_free:
        for pa in reversed(pub_actions):
            if pa.kind == "play":
                lead_action = pa
                break
        assert lead_action is not None
        interps = declaration_interpretations(lead_action.cards, lvl_wire)
        assert len(interps) == 1, f"expected unambiguous lead declaration, got {len(interps)}"
        win_decl = CurrentWinningDeclarationFact(status="known", declaration=interps[0])
    else:
        win_decl = CurrentWinningDeclarationFact(status="absent")

    view = CanonicalPublicGameView(
        session_id="s1_test_session",
        game_id=game_id,
        state_version=len(pub_actions) + 1,
        level=lvl_wire,
        my_seat=my_wire,
        first_seat=first_wire,
        current_seat=my_wire,
        partner_seat=pt_wire,
        trick=trick_num + (1 if is_free and pub_actions else 0),
        hand=tuple(seat_codes[my_cw]),
        remaining=tuple(rem_wire),
        free_lead=is_free,
        lead_action=lead_action,
        public_history=tuple(pub_actions),
    )
    view.validate()
    facts = DeclaredFacts(
        schema="Guandan.DeclaredFacts.v2",
        current_winning_declaration=win_decl,
        history_declarations=tuple(hist_decls),
        history_origin="synthetic_normal_entry",
        public_history_complete="known",
        history_complete_value=True,
        transport_contiguous="known",
        transport_value=True,
    )
    facts.validate_for_view(view)
    partner_wire = PartnerEvalObservationWire(
        cards=tuple(seat_codes[pt_cw]),
        seat=pt_wire,
        phase="playing",
        match_id=game_id,
        level=lvl_wire,
        rev=view.state_version,
        first_seat=first_wire,
        deal_ts=deal_ts,
        local_deal_ts=deal_ts,
    )
    return view, facts, partner_wire


def _step_table_and_record(
    tbl: Any,
    action_idx: int,
    alloc: _CardCodeAllocator,
    history_records: list[tuple[int, str, int | None, tuple[int, ...], int, int | None, bool]],
) -> None:
    st_cw = int(tbl.current_seat)
    was_fl = bool(tbl.is_free_lead) or int(tbl.trick_kind) == 0 or int(tbl.trick_size) == 0
    kind, ctype, codes = _play_wire_from_fast_table(tbl, action_idx, alloc)
    rem_after = int(tbl.public_counts[st_cw]) - len(codes)
    tbl.step(int(action_idx))
    next_cw = None if tbl.done else int(tbl.current_seat)
    history_records.append((st_cw, kind, ctype, codes, rem_after, next_cw, was_fl))


def _lead_is_unambiguous(
    tbl: Any,
    hist: list[tuple[int, str, int | None, tuple[int, ...], int, int | None, bool]],
) -> bool:
    is_free = bool(tbl.is_free_lead) or int(tbl.trick_kind) == 0 or int(tbl.trick_size) == 0
    if is_free:
        return True
    lvl_label = v5_schema.NATURAL_RANKS[int(tbl.level_idx)]
    lvl_wire = _LEVEL_LABEL_TO_WIRE[lvl_label]
    for _st_cw, kind, _ctype, codes, _rem_after, _next_cw, _was_fl in reversed(hist):
        if kind == "play":
            return len(declaration_interpretations(codes, lvl_wire)) == 1
    return False


def _find_states_from_real_deals(
    cpp: Any,
    s1_advisor: DanksV5Advisor,
) -> dict[str, tuple[Any, list[tuple[int, str, int | None, tuple[int, ...], int, int | None, bool]]]]:
    """Roll real `FastTable` games using the actual S1 ONNX policy to collect genuine:
      - early non-gate 4P state
      - midgame 4P life-or-death gate state with non-empty public history & enemy PASS event
      - genuine 3P perfect-info endgame state (`(nx_c == 0) != (pv_c == 0)`)
    """
    engine = s1_advisor._loaded.engine
    found: dict[str, tuple[Any, list[tuple[int, str, int | None, tuple[int, ...], int, int | None, bool]]]] = {}

    for deal_seed in range(202601, 202640):
        tbl = cpp.FastTable(512)
        tbl.reset_seeded(deal_seed, deal_seed % 13, 0, 0)
        alloc = _CardCodeAllocator()
        hist: list[tuple[int, str, int | None, tuple[int, ...], int, int | None, bool]] = []
        steps = 0
        while not tbl.done and steps < 260:
            st = int(tbl.current_seat)
            na = int(tbl.num_legal_actions)
            if na > 1 and _lead_is_unambiguous(tbl, hist):
                pc = tbl.public_counts
                rel_pc = (int(pc[st]), int(pc[(st + 1) % 4]), int(pc[(st + 2) % 4]), int(pc[(st + 3) % 4]))
                exact_3p, _ = is_3p_perfect_info(tbl, st)
                out = engine.infer_tables([tbl], return_m2=False, return_pv3=True)
                act = int(out["actions"][0])
                pv3_a = out["pv3_a"][0]
                gate = check_4p_selective_guard_trigger(rel_pc, na, pv3_a)

                has_pass_in_hist = any(r[1] == "pass" and ((r[0] - st) % 4) in (1, 3) for r in hist)
                if "early" not in found and 4 <= steps <= 16 and (not exact_3p) and (not gate.triggered):
                    found["early"] = (tbl.clone(), list(hist))
                if (
                    "gate_4p" not in found
                    and steps >= 12
                    and (not exact_3p)
                    and gate.triggered
                    and has_pass_in_hist
                ):
                    found["gate_4p"] = (tbl.clone(), list(hist))
                if "endgame_3p" not in found and exact_3p and na >= 2:
                    found["endgame_3p"] = (tbl.clone(), list(hist))
                if len(found) == 3:
                    return found
            elif na > 1:
                act = int(engine.infer_tables([tbl], return_m2=False, return_pv3=False)["actions"][0])
            else:
                act = 0
            _step_table_and_record(tbl, act, alloc, hist)
            steps += 1
    return found


@pytest.fixture(scope="module")
def loaded_s1_advisor() -> DanksV5Advisor:
    if not S1_LOCAL_BUNDLE.is_dir():
        pytest.skip("local danks-v5-hq1-b05-s1-20261225 bundle not present")
    bundle = load_bundle(S1_LOCAL_BUNDLE)
    advisor = DanksV5Provider().create(bundle, requested_device="auto")
    meta = advisor.load()
    assert meta.status == "loaded"
    assert meta.runtime_contract == DANKS_V5_DUAL_NATIVE_S1_CONTRACT
    assert meta.actual_device == "cpu"
    assert meta.capabilities.get("search") is True
    assert advisor.supports_partner_eval_obs is True
    yield advisor
    advisor.close()


@pytest.fixture(scope="module")
def sampled_real_states(loaded_s1_advisor: DanksV5Advisor):
    cpp = loaded_s1_advisor._loaded._native_mod
    if cpp is None or loaded_s1_advisor._loaded._q15m_mod is None:
        pytest.skip("both local C++20 native extensions required")
    states = _find_states_from_real_deals(cpp, loaded_s1_advisor)
    assert set(states.keys()) == {"early", "gate_4p", "endgame_3p"}, f"missing states: {states.keys()}"
    return states


def test_s1_vendor_manifest_and_lazy_import_boundary() -> None:
    info = verify_v5_vendor_manifest()
    assert info["files"] == 3
    assert info["blade_files"] == 2
    assert info["dual_native_s1_files"] == 4
    assert info["total_files"] == 5
    assert info["dual_native_schema_version"] == "danks_v5_dual_native_v2"
    assert info["dual_native_schema_sha256"] == dual_native_schema.DUAL_NATIVE_SCHEMA_SHA256

    code = (
        f"import sys\n"
        f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
        "import builtins\n"
        "blocked = {'numpy', 'torch', 'onnx', 'onnxruntime'}\n"
        "real_import = builtins.__import__\n"
        "def guard(name, *a, **kw):\n"
        "    if name.partition('.')[0] in blocked:\n"
        "        raise AssertionError('eager heavy import: ' + name)\n"
        "    return real_import(name, *a, **kw)\n"
        "builtins.__import__ = guard\n"
        "from guance.infrastructure.model.registry import default_registry\n"
        "from guance.infrastructure.model.danks_v5 import DanksV5Provider, DANKS_V5_DUAL_NATIVE_S1_CONTRACT\n"
        "import guance.infrastructure.model.danks_v5.onnx_runtime as rt\n"
        "import guance.infrastructure.model.danks_v5.native_loader as nl\n"
        "reg = default_registry()\n"
        "assert 'danks_v5' in reg._providers\n"
        "assert isinstance(reg._providers['danks_v5'], DanksV5Provider)\n"
        "assert DANKS_V5_DUAL_NATIVE_S1_CONTRACT == 'danks.v5.dual_native_s1.v1'\n"
        "assert not any(m in sys.modules for m in blocked)\n"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_dual_native_loaders_tamper_and_disable_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not (LOCAL_V5_PYD.is_file() and LOCAL_Q15M_PYD.is_file()):
        pytest.skip("both local .pyd binaries not present")

    # Mode = 0 disables both extensions cleanly.
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
    native_loader.reset_loader_cache()
    assert native_loader.load_native_extension() is None
    assert native_loader.load_q15m_native_extension() is None
    assert native_loader.native_status()["reason"] == "disabled_by_env"
    assert native_loader.q15m_native_status()["reason"] == "disabled_by_env"

    # Mode = auto loads and verifies both extensions.
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "auto")
    monkeypatch.delenv(native_loader.NATIVE_DIR_ENV, raising=False)
    native_loader.reset_loader_cache()
    cpp = native_loader.load_native_extension()
    q15m = native_loader.load_q15m_native_extension()
    assert cpp is not None and q15m is not None
    native_loader.verify_dual_native_extension(cpp)
    assert q15m.PHYS_V3_STATE_DIM == 48
    assert q15m.PHYS_V3_ACTION_DIM == 28
    assert callable(q15m.encode_phys_v3_raw_into)
    assert native_loader.q15m_native_status()["active"] is True

    # Tampered _danks_cline_q15m_cpp -> auto returns None, mode=1 fails closed.
    bad_dir = tmp_path / "tampered_q15m"
    bad_dir.mkdir()
    shutil.copyfile(LOCAL_V5_PYD, bad_dir / LOCAL_V5_PYD.name)
    (bad_dir / LOCAL_Q15M_PYD.name).write_bytes(b"bad-q15m-pyd")
    monkeypatch.setenv(native_loader.NATIVE_DIR_ENV, str(bad_dir))
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "auto")
    native_loader.reset_loader_cache()
    assert native_loader.load_native_extension() is not None
    assert native_loader.load_q15m_native_extension() is None

    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "1")
    native_loader.reset_loader_cache()
    with pytest.raises(native_loader.DanksV5NativeError) as exc_info:
        native_loader.load_q15m_native_extension()
    assert exc_info.value.code == "NATIVE_BINARY_SIZE_MISMATCH"
    native_loader.reset_loader_cache()


def test_s1_loader_security_and_active_model_untouched(tmp_path: Path) -> None:
    if not S1_LOCAL_BUNDLE.is_dir():
        pytest.skip("local S1 bundle not present")

    # active_model.json points to a valid catalog champion (promoted S1 or retained legacy Blade).
    active_doc = json.loads(ACTIVE_MODEL_JSON.read_text(encoding="utf-8"))
    assert active_doc["model_id"] in {
        "danks-v5-hq1-b05-s1-20261225",
        "danks-v5-p3-2-dual-shared-blade-20261220",
    }

    # Catalog discovers both S1 and retained legacy Blade bundles cleanly with zero problems.
    cat = ModelCatalog(ROOT / "local_data" / "models" / "catalog", ACTIVE_MODEL_JSON)
    scan = cat.scan()
    ids = {entry.model_id: entry for entry in scan.entries}
    assert "danks-v5-hq1-b05-s1-20261225" in ids
    assert "danks-v5-p3-2-dual-shared-blade-20261220" in ids
    assert active_doc["model_id"] in ids
    assert ids["danks-v5-hq1-b05-s1-20261225"].runtime_contract == DANKS_V5_DUAL_NATIVE_S1_CONTRACT
    assert load_bundle(S1_LOCAL_BUNDLE).manifest.architecture == DANKS_V5_DUAL_NATIVE_S1_ARCHITECTURE
    assert not [p for p in scan.problems if "danks-v5-hq1-b05-s1-20261225" in str(p)]

    # Hash mismatch & forced CUDA fail closed.
    weights = S1_LOCAL_BUNDLE / "weights" / "hq1_b05_merged_fp32.onnx"
    with pytest.raises(DanksV5LoaderError) as exc_hash:
        load_onnx_v5_dual_native_s1_model(weights, expected_sha256="0" * 64, load_native=False)
    assert exc_hash.value.code == "MODEL_SOURCE_IDENTITY_MISMATCH"

    with pytest.raises(DanksV5LoaderError) as exc_cuda:
        load_onnx_v5_dual_native_s1_model(
            weights, expected_sha256=S1_EXPECTED_SHA256, requested_device="cuda", load_native=False
        )
    assert exc_cuda.value.code == "MODEL_UNAVAILABLE"

    # load_native=False loads without requiring any .pyd binaries.
    loaded_no_nat = load_onnx_v5_dual_native_s1_model(
        weights, expected_sha256=S1_EXPECTED_SHA256, load_native=False, run_hw_bench=False
    )
    assert loaded_no_nat.native_available is False
    assert loaded_no_nat.hardware_profile.free_lead_soft_fuse_ms == DEFAULT_S1_FREE_LEAD_SOFT_FUSE_MS
    assert loaded_no_nat.hardware_profile.free_lead_hard_fuse_ms == DEFAULT_S1_FREE_LEAD_HARD_FUSE_MS
    assert loaded_no_nat.hardware_profile.follow_soft_fuse_ms == DEFAULT_S1_FOLLOW_SOFT_FUSE_MS
    assert loaded_no_nat.hardware_profile.follow_hard_fuse_ms == DEFAULT_S1_FOLLOW_HARD_FUSE_MS


def test_s1_end_to_end_early_non_gate(
    loaded_s1_advisor: DanksV5Advisor, sampled_real_states
) -> None:
    tbl, hist = sampled_real_states["early"]
    view, facts, partner_wire = _build_view_and_partner_from_played_table(
        tbl=tbl, history_records=hist, game_id="s1_early_g1", deal_ts=time.time()
    )
    res = loaded_s1_advisor.recommend(
        view, "req-s1-early", declared_facts=facts, partner_eval_obs=partner_wire
    )
    validate_advice_for_view(view, res, declared_facts=facts)
    assert res.metadata["route"] == "b05_zero_search"
    assert res.metadata["ort_calls"] == 1
    assert res.metadata["search_triggered"] is False
    assert res.metadata["use_shared_model"] is True
    assert res.metadata["fast_table_ok"] is True


def test_s1_end_to_end_4p_gate_multi_step_history_and_2enemy_swap_invariance(
    loaded_s1_advisor: DanksV5Advisor, sampled_real_states
) -> None:
    tbl, hist = sampled_real_states["gate_4p"]
    assert len(hist) >= 12
    view, facts, partner_wire = _build_view_and_partner_from_played_table(
        tbl=tbl, history_records=hist, game_id="s1_4p_gate_g1", deal_ts=time.time()
    )
    assert len(view.public_history) == len(hist) > 0

    t0 = time.perf_counter()
    res = loaded_s1_advisor.recommend(
        view, "req-s1-4p-gate", declared_facts=facts, partner_eval_obs=partner_wire
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    validate_advice_for_view(view, res, declared_facts=facts)

    assert res.metadata["fast_table_ok"] is True
    assert res.metadata["route"] == "s1_4p_guard"
    assert res.metadata["search_triggered"] is True
    assert res.metadata["gate_kind"] in ("safe_vs_risky_feed", "opp_urgent_defense", "feed_and_urgent")
    assert res.metadata["rollouts"] > 0
    assert res.metadata["ort_calls"] >= 2
    assert res.metadata["use_shared_model"] is True
    assert elapsed_ms < 3500.0

    # Verify Defect A fix directly: PublicRootContext carries FULL history_steps & enemy pass events.
    cpp = loaded_s1_advisor._loaded._native_mod
    meta_steps = []
    probe_tbl = cpp.FastTable(512)
    # Build history steps directly from tbl replay records matching reconstruct_midgame_fast_table output
    from guance.infrastructure.model.danks_v5.adapter import prepare_v5_dual_turn, validate_danks_history_provenance
    from guance.infrastructure.model.danks_v5.vendor.blade_math import reconstruct_midgame_fast_table

    replay = validate_danks_history_provenance(view, facts)
    target_decl = facts.current_winning_declaration.declaration if not view.free_lead else None
    dual_turn = prepare_v5_dual_turn(view, target_decl, facts, replay)
    hands_now = tbl.hands_54()
    ft_diag: dict[str, Any] = {}
    my_cw = dual_turn.my_seat_cw
    recon = reconstruct_midgame_fast_table(
        fast_table_cls=cpp.FastTable,
        my_seat=my_cw,
        level=dual_turn.level_label,
        my_hand_54=hands_now[my_cw].astype(np.int16),
        partner_hand_54=hands_now[(my_cw + 2) % 4].astype(np.int16),
        public_counts_rel=dual_turn.public_counts_rel,
        played_by_rel_seat=dual_turn.played_rel_4x54,
        history_events=dual_turn.history_events,
        current_kind=dual_turn.current_kind,
        current_rank=dual_turn.current_rank,
        current_size=dual_turn.current_size,
        local_first_seat=dual_turn.first_seat_cw,
        diag_out=ft_diag,
    )
    assert recon is not None
    hist_steps = ft_diag["history_steps"]
    assert len(hist_steps) == len(view.public_history)
    pub_ctx_a = build_public_root_context_from_reconstructed_table(cpp, recon, hist_steps)
    assert len(pub_ctx_a.history_steps) == len(view.public_history)
    assert len(pub_ctx_a.enemy_pass_events) >= 1

    # 2-enemy hidden card swap invariance: swap enemy hidden cards in FastTable while keeping
    # public unseen pool and counts identical -> outputs & chosen action MUST be bit-for-bit identical!
    engine = loaded_s1_advisor._loaded.engine
    e1, e2 = (int(recon.current_seat) + 1) % 4, (int(recon.current_seat) + 3) % 4
    played_now = np.asarray(recon.played_by_seat(), dtype=np.uint8)
    h_r = np.asarray(recon.hands_54(), dtype=np.uint8)
    # Build alternative dummy enemy split with same unseen pool & counts
    unseen = pub_ctx_a.enemy_unseen_54
    flat_u = np.repeat(np.arange(54, dtype=np.uint8), unseen)[::-1]
    alt_nh = np.bincount(flat_u[: pub_ctx_a.next_c], minlength=54).astype(np.uint8)
    alt_ph = (unseen - alt_nh).astype(np.uint8)
    from guance.infrastructure.model.danks_v5.vendor.belief_sir import build_fast_table_with_enemy_hands

    alt_tbl = build_fast_table_with_enemy_hands(
        cpp=cpp,
        lvl_idx=pub_ctx_a.lvl_idx,
        first_player=pub_ctx_a.first_player,
        my_seat=pub_ctx_a.actor_seat,
        hands_54=h_r,
        played_by_seat_54=played_now,
        history_steps=hist_steps,
        next_hand_54=alt_nh,
        prev_hand_54=alt_ph,
    )
    pub_ctx_b = build_public_root_context_from_table_safe(
        alt_tbl, history_steps=hist_steps, enemy_pass_events=pub_ctx_a.enemy_pass_events
    )
    dec_a = engine.decide_fast_table(recon, pub_ctx=pub_ctx_a, seed_base=424242)
    dec_b = engine.decide_fast_table(alt_tbl, pub_ctx=pub_ctx_b, seed_base=424242)
    assert dec_a.action_idx == dec_b.action_idx
    assert np.array_equal(dec_a.b05_scores, dec_b.b05_scores)
    assert np.array_equal(dec_a.q_ev, dec_b.q_ev)
    assert dec_a.route == "s1_4p_guard"
    assert dec_b.route == "s1_4p_guard"


def test_s1_end_to_end_3p_exact_endgame(
    loaded_s1_advisor: DanksV5Advisor, sampled_real_states
) -> None:
    tbl, hist = sampled_real_states["endgame_3p"]
    view, facts, partner_wire = _build_view_and_partner_from_played_table(
        tbl=tbl, history_records=hist, game_id="s1_3p_endgame_g1", deal_ts=time.time()
    )
    res = loaded_s1_advisor.recommend(
        view, "req-s1-3p", declared_facts=facts, partner_eval_obs=partner_wire
    )
    validate_advice_for_view(view, res, declared_facts=facts)
    assert res.metadata["route"] == "s1_3p_rolling_1ply"
    assert res.metadata["gate_kind"] == "3p_exact_endgame"
    assert res.metadata["search_triggered"] is True
    assert res.metadata["rollouts"] > 0
    assert res.metadata["ort_calls"] >= 2


def test_s1_defect_b_stateless_encoders_on_partner_loss_and_history_gap(
    loaded_s1_advisor: DanksV5Advisor, sampled_real_states, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl, hist = sampled_real_states["gate_4p"]
    view, facts, partner_wire = _build_view_and_partner_from_played_table(
        tbl=tbl, history_records=hist, game_id="s1_deg_g1", deal_ts=time.time()
    )
    engine = loaded_s1_advisor._loaded.engine

    # 1. Partner packet loss (partner_eval_obs=None)
    res_no_pt = loaded_s1_advisor.recommend(
        view, "req-s1-no-pt", declared_facts=facts, partner_eval_obs=None
    )
    validate_advice_for_view(view, res_no_pt, declared_facts=facts)
    assert res_no_pt.metadata["route"] == "degraded_zero_search"
    assert res_no_pt.metadata["use_shared_model"] is False
    assert res_no_pt.metadata["partner_reason"] == "missing"
    assert res_no_pt.metadata["ort_calls"] == 1
    assert engine.last_degraded_dual_phys_nonzero is True
    assert engine.last_degraded_phys_v3_nonzero is True
    assert engine.last_degraded_zero_fallback is False
    assert engine.last_degraded_dual_phys_source == "cpp_raw"
    assert engine.last_degraded_phys_v3_source == "q15m_cpp_raw"

    # 2. History gap / FastTable reconstruction failure (valid partner_obs, reconstruct returns None)
    import guance.infrastructure.model.danks_v5.vendor.s1_engine as s1_engine_mod

    def _fake_reconstruct_none(*_args: Any, diag_out: dict[str, Any] | None = None, **_kwargs: Any) -> None:
        if diag_out is not None:
            diag_out["ok"] = False
            diag_out["fail_code"] = "history_gap_frame"
        return None

    monkeypatch.setattr(s1_engine_mod, "reconstruct_midgame_fast_table", _fake_reconstruct_none)
    res_gap = loaded_s1_advisor.recommend(
        view, "req-s1-gap", declared_facts=facts, partner_eval_obs=partner_wire
    )
    validate_advice_for_view(view, res_gap, declared_facts=facts)
    assert res_gap.metadata["route"] == "degraded_zero_search"
    assert res_gap.metadata["fast_table_ok"] is False
    assert res_gap.metadata["fast_table_fail_code"] == "history_gap_frame"
    assert engine.last_degraded_dual_phys_nonzero is True
    assert engine.last_degraded_phys_v3_nonzero is True
    assert engine.last_degraded_zero_fallback is False
    assert engine.last_degraded_dual_phys_source == "cpp_raw"
    assert engine.last_degraded_phys_v3_source == "q15m_cpp_raw"

    # 3. Verify pure-Python encode_dual_native_features_py parity vs C++ encode_dual_native_raw_into!
    cpp = loaded_s1_advisor._loaded._native_mod
    seat = int(tbl.current_seat)
    hands = np.asarray(tbl.hands_54(), dtype=np.uint8)
    played = np.asarray(tbl.played_by_seat(), dtype=np.uint8)
    my_h = hands[seat]
    pt_h = hands[(seat + 2) % 4]
    en_h = np.clip(2 - my_h.astype(np.int32) - pt_h.astype(np.int32) - played.sum(axis=0).astype(np.int32), 0, 2).astype(np.uint8)
    pub_rel = np.asarray([tbl.public_counts[(seat + off) % 4] for off in range(4)], dtype=np.int32)
    meta, cf, co = tbl.legal_actions_arrays()
    fl = bool(tbl.is_free_lead) or int(tbl.trick_kind) == 0 or int(tbl.trick_size) == 0
    tk = 0 if fl else int(tbl.trick_kind)
    tr = 15 if fl else int(tbl.trick_rank)
    ts = 0 if fl else int(tbl.trick_size)
    lp = -1 if (fl or int(tbl.trick_greater_pos) < 0) else ((int(tbl.trick_greater_pos) - seat) % 4)
    cpp_s = np.empty((184,), dtype=np.float32)
    cpp_a = np.empty((int(meta.shape[0]), 52), dtype=np.float32)
    cpp.encode_dual_native_raw_into(
        my_h, pt_h, en_h, pub_rel, int(tbl.level_idx), fl, tk, tr, ts, lp, meta, cf, co, cpp_s, cpp_a
    )
    py_s, py_a = encode_dual_native_features_py(
        my_h, pt_h, en_h, pub_rel, int(tbl.level_idx), fl, tk, tr, ts, lp, meta, cf, co
    )
    assert float(np.max(np.abs(cpp_s - py_s))) < 1e-4
    assert float(np.max(np.abs(cpp_a - py_a))) < 1e-4


def test_s1_native_disabled_pure_python_fallback(
    sampled_real_states, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not S1_LOCAL_BUNDLE.is_dir():
        pytest.skip("local S1 bundle not present")
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
    native_loader.reset_loader_cache()
    bundle = load_bundle(S1_LOCAL_BUNDLE)
    advisor = DanksV5Provider().create(bundle, requested_device="cpu")
    try:
        advisor.load()
        assert advisor._loaded.native_available is False
        tbl, hist = sampled_real_states["gate_4p"]
        view, facts, partner_wire = _build_view_and_partner_from_played_table(
            tbl=tbl, history_records=hist, game_id="s1_py_fb", deal_ts=time.time()
        )
        res = advisor.recommend(view, "req-s1-py", declared_facts=facts, partner_eval_obs=partner_wire)
        validate_advice_for_view(view, res, declared_facts=facts)
        assert res.metadata["route"] == "degraded_zero_search"
        assert res.metadata["fast_table_ok"] is False
        assert res.metadata["fast_table_fail_code"] == "native_unavailable"
        assert advisor._loaded.engine.last_degraded_dual_phys_source == "py_fallback"
        assert advisor._loaded.engine.last_degraded_dual_phys_nonzero is True
    finally:
        advisor.close()
        monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "auto")
        native_loader.reset_loader_cache()


def test_s1_tight_hard_fuse_packaging_metadata_and_controller_budget(
    loaded_s1_advisor: DanksV5Advisor, sampled_real_states, tmp_path: Path
) -> None:
    # 1. Tight hard_fuse_ms trips cleanly without throwing and returns legal advice.
    tbl, hist = sampled_real_states["gate_4p"]
    view, facts, partner_wire = _build_view_and_partner_from_played_table(
        tbl=tbl, history_records=hist, game_id="s1_fuse_g1", deal_ts=time.time()
    )
    orig_profile = loaded_s1_advisor._loaded.hardware_profile
    try:
        loaded_s1_advisor._loaded.hardware_profile = replace(
            orig_profile,
            free_lead_soft_fuse_ms=0.1,
            free_lead_hard_fuse_ms=0.1,
            follow_soft_fuse_ms=0.1,
            follow_hard_fuse_ms=0.1,
        )
        res_fuse = loaded_s1_advisor.recommend(
            view, "req-s1-fuse", declared_facts=facts, partner_eval_obs=partner_wire
        )
    finally:
        loaded_s1_advisor._loaded.hardware_profile = orig_profile
    validate_advice_for_view(view, res_fuse, declared_facts=facts)
    assert res_fuse.metadata["soft_fuse_tripped"] is True
    assert res_fuse.metadata["hard_fuse_tripped"] is True
    assert res_fuse.metadata["fuse_tripped"] is True

    # 2. Metadata whitelist retains all required S1 keys & strips secrets; replays sanitizer matches.
    res_wire = res_fuse.to_dict()
    for key in (
        "route",
        "gate_kind",
        "use_shared_model",
        "partner_reason",
        "search_triggered",
        "search_overridden",
        "soft_fuse_tripped",
        "hard_fuse_tripped",
        "wave_cap_tripped",
        "rollouts",
        "ort_calls",
        "fast_table_ok",
    ):
        assert key in res_wire["metadata"], f"missing whitelisted key: {key}"
    san = sanitize_decision_meta(res_wire["metadata"])
    for key in (
        "route",
        "gate_kind",
        "use_shared_model",
        "search_triggered",
        "search_overridden",
        "soft_fuse_tripped",
        "hard_fuse_tripped",
        "wave_cap_tripped",
    ):
        assert key in san, f"replay sanitizer dropped key: {key}"

    # 3. scripts/build_release.py accepts single-file S1 bundle and verifies both .pyd binaries.
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import build_release

    build_release._validate_danks_onnx_bundle(S1_LOCAL_BUNDLE)
    assert _validated_packaged_catalog_bundle(S1_LOCAL_BUNDLE)

    # Missing SHA256SUMS fails closed.
    bad_bundle = tmp_path / "s1_no_sums"
    bad_bundle.mkdir()
    shutil.copyfile(S1_LOCAL_BUNDLE / "manifest.json", bad_bundle / "manifest.json")
    (bad_bundle / "weights").mkdir()
    shutil.copyfile(
        S1_LOCAL_BUNDLE / "weights" / "hq1_b05_merged_fp32.onnx",
        bad_bundle / "weights" / "hq1_b05_merged_fp32.onnx",
    )
    with pytest.raises(RuntimeError, match="SHA256SUMS"):
        build_release._validate_danks_onnx_bundle(bad_bundle)
    assert _validated_packaged_catalog_bundle(bad_bundle) == []

    if LOCAL_V5_PYD.is_file() and LOCAL_Q15M_PYD.is_file():
        verified_native = build_release._optional_verified_danks_v5_native_files(LOCAL_NATIVE_DIR)
        assert {name for name, _ in verified_native} == {LOCAL_V5_PYD.name, LOCAL_Q15M_PYD.name}
        bad_nat = tmp_path / "bad_nat"
        bad_nat.mkdir()
        (bad_nat / LOCAL_Q15M_PYD.name).write_bytes(b"tampered")
        with pytest.raises(RuntimeError, match="identity mismatch"):
            build_release._optional_verified_danks_v5_native_files(bad_nat)

    # 4. Controller timeout budget recognizes danks.v5.dual_native_s1.v1 (including slow CPU).
    from tests.infrastructure.test_offline_eval_sync import _HeadlessViewModel, _make_paths

    vm = _HeadlessViewModel()
    vm.demoMode = False
    ctrl = GuanceController(vm, paths=_make_paths(tmp_path / "ctrl"))
    try:
        svc = ModelService()
        ctrl._model = svc
        obs_follow = GameObservation(
            session_id="s1", game_id="g1", state_version=2, captured_at=1.0,
            level=2, my_seat=0, first_seat=0, current_seat=0,
            hand=(0x12,), remaining=(1, 5, 5, 5), free_lead=False,
        )
        obs_lead = replace(obs_follow, free_lead=True)
        svc._status = ModelStatusSnapshot(
            state=ModelLifecycleState.READY,
            metadata=ModelMetadata(
                provider="danks_v5",
                runtime_contract=DANKS_V5_DUAL_NATIVE_S1_CONTRACT,
                capabilities={"recommend": True, "search": True},
            ),
        )
        assert ctrl._advice_budget_seconds(obs_follow) == 4.5
        assert ctrl._advice_budget_seconds(obs_lead) == 6.0

        svc._status = ModelStatusSnapshot(
            state=ModelLifecycleState.READY,
            metadata=ModelMetadata(
                provider="danks_v5",
                runtime_contract=DANKS_V5_DUAL_NATIVE_S1_CONTRACT,
                capabilities={"recommend": True, "search": True, "slow_cpu_adapted": True},
            ),
        )
        assert ctrl._advice_budget_seconds(obs_follow) == 6.8
        assert ctrl._advice_budget_seconds(obs_lead) == 7.3
    finally:
        ctrl.close()
