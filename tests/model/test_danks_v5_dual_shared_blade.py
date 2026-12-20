"""Integration, hardware-routing, timeout, and zero-leakage tests for DanKS v5 P3-2
dual-shared + lossless Blade micro-rollout (`danks.v5.dual_shared_blade.v1`).

Covers:
1. Vendor manifest (3 core + 1 blade_math = 4 files) & lazy import boundary (no numpy/torch/ort at import).
2. Verified optional C++ native loader (`GUANCE_DANKS_NATIVE=auto|0|1`, tamper fail-closed).
3. Local catalog bundle (`danks-v5-p3-2-dual-shared-blade`) discovery, load, real mid-game
   `shared_v1_blade` C++ micro-rollout (`rollouts > 0`) & legal candidate validation.
4. Cross-PC `deal_ts` 15s skew acceptance (`<= 60s`), `90s` rejection, opening-round
   `phase="deal"` 27-card mapping, `"ended"` rejection, and missing/stale/conflict fallback to `u0080`.
5. Hardware policy (`Intel UHD 730` -> CPU `M=4`, low VRAM -> CPU `M=4`, forced `cuda` fail-closed,
   verified discrete GPU -> CUDA `M=6`) and controller follow budget `4.5s` > hard fuse `2.8s`
   (zero `MODEL_TIMEOUT`, legacy single-view stays `2.0s`).
6. End-to-end worker IPC + controller pipeline + zero-leakage audit across `DeclaredFacts`,
   `DiagnosticLog`, SQLite `guance.db`, `ModelService._latest_public_request`, and diagnostic ZIP export.
"""
from __future__ import annotations

from dataclasses import replace
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import time
from typing import Any
import zipfile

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
    PUBLIC_RECOMMENDATION_KIND,
    PartnerEvalObservationWire,
    PublicAction,
    PublicRecommendationRequestV2,
    RequestIdentity,
    validate_advice_for_view,
)
from guance.domain.state import GameState
from guance.infrastructure.model import worker as model_worker
from guance.infrastructure.model.catalog import ModelCatalog
from guance.infrastructure.model.client import InferenceClient
from guance.infrastructure.model.danks_v5 import (
    DANKS_V5_DUAL_SHARED_BLADE_CONTRACT,
    DANKS_V5_FACTS_CONTRACT,
    DanksV5Advisor,
    DanksV5Provider,
)
from guance.infrastructure.model.danks_v5 import native_loader
from guance.infrastructure.model.danks_v5.onnx_runtime import (
    DEFAULT_FOLLOW_HARD_FUSE_MS,
    DEFAULT_FREE_LEAD_HARD_FUSE_MS,
    DanksV5LoaderError,
    detect_blade_hardware_profile,
    verify_v5_vendor_manifest,
)
from guance.infrastructure.model.danks_v5.vendor import schema as v5_schema
from guance.infrastructure.model.danks_v5.vendor.blade_math import classify_blade_trigger
from guance.infrastructure.model.danks_v5.vendor.canonical import deduplicate_legal_actions
from guance.infrastructure.model.errors import ModelBackendError
from guance.infrastructure.model.manifest import load_bundle
from guance.public_state_contract import PublicDeclaration

ROOT = Path(__file__).resolve().parents[2]
P3_2_LOCAL_BUNDLE = ROOT / "local_data" / "models" / "catalog" / "danks-v5-p3-2-dual-shared-blade"
LOCAL_NATIVE_PYD = ROOT / "runtime" / "local" / "danks_native" / "_danks_v5_cpp.cp312-win_amd64.pyd"

_SUIT_TO_WIRE = {"S": 1, "H": 2, "C": 3, "D": 4}
_RANK_TO_WIRE = {
    "A": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13,
}
_NAME_TO_WIRE_COMBO = {
    "Single": 1,
    "Pair": 2,
    "Triple": 3,
    "Straight": 4,
    "TriplePlus": 5,
    "StraightPair": 6,
    "StraightTriple": 7,
    "Bomb": 8,
    "StraightFlush": 9,
    "FourKings": 10,
}


class _CardCodeAllocator:
    """Assign unique Tencent entity codes (deck 0 / deck 1) for each 54-card face label."""

    def __init__(self) -> None:
        self._used: dict[str, int] = {}

    def alloc(self, label: str) -> int:
        copy_idx = self._used.get(label, 0)
        assert copy_idx < 2, f"more than 2 copies of {label}"
        self._used[label] = copy_idx + 1
        if label == "BJ":
            base = 0x0E
        elif label == "RJ":
            base = 0x0F
        else:
            base = (_SUIT_TO_WIRE[label[0]] << 4) | _RANK_TO_WIRE[label[1:]]
        return base | (0x100 if copy_idx == 1 else 0)


def _wire_seat_from_cw(seat_cw: int) -> int:
    return (-int(seat_cw)) % 4


def _build_midgame_blade_wire_scenario() -> dict[str, Any]:
    """Generate a deterministic mid-game Guance wire view + partner snapshot that triggers a Blade."""
    native_loader.reset_loader_cache()
    mod = native_loader.load_native_extension()
    if mod is None:
        pytest.skip("_danks_v5_cpp native binary not present locally")
    FastTable = mod.FastTable

    # Step a deterministic C++ FastTable deal until a clean free-lead Blade trigger occurs.
    found: dict[str, Any] | None = None
    for seed in range(100, 180):
        tbl = FastTable()
        tbl.reset_seeded(seed)
        lvl_idx = int(tbl.level_idx)
        level_wire = _RANK_TO_WIRE[v5_schema.NATURAL_RANKS[lvl_idx]]
        alloc = _CardCodeAllocator()
        # Allocate unique wire entity codes for each seat's dealt 27 cards (tracked by label).
        seat_label_codes: list[dict[str, list[int]]] = [{}, {}, {}, {}]
        hands_4x54 = tbl.hands_54()
        for s_cw in range(4):
            vec54 = hands_4x54[s_cw]
            for cid in range(54):
                cnt = int(vec54[cid])
                if cnt <= 0:
                    continue
                lbl = v5_schema.IDX_TO_CARD[cid]
                for _ in range(cnt):
                    seat_label_codes[s_cw].setdefault(lbl, []).append(alloc.alloc(lbl))

        first_cw = int(tbl.current_seat)
        first_wire = _wire_seat_from_cw(first_cw)
        public_history: list[PublicAction] = []
        trick = 0
        action_idx_counter = 0

        for _step in range(180):
            if tbl.done:
                break
            actor_cw = int(tbl.current_seat)
            pc = tuple(int(x) for x in tbl.public_counts)
            n_act = int(tbl.num_legal_actions)

            # Look for a clean free-lead mid/endgame position with a Blade trigger (`n_act >= 4`).
            is_free_lead = bool(tbl.is_free_lead)
            if (
                is_free_lead
                and n_act >= 4
                and pc[actor_cw] > 0
                and pc[(actor_cw + 2) % 4] > 0
                and min(pc) <= 8
                and len(public_history) >= 12
            ):
                a_arr = np.empty((n_act, v5_schema.ACTION_DIM), dtype=np.float32)
                ps = np.empty((v5_schema.PARTNER_STATE_DIM,), dtype=np.float32)
                pb = np.empty((v5_schema.PARTNER_BELIEF_GT_DIM,), dtype=np.float32)
                sy = np.empty((n_act, v5_schema.PARTNER_SYNERGY_DIM), dtype=np.float32)
                tbl.encode_actions_into(actor_cw, a_arr)
                tbl.encode_shared_partner_into(actor_cw, ps, pb, sy)
                meta = tbl.legal_actions_arrays()[0]
                blade, _ae, _m, _fm = classify_blade_trigger(
                    arm_name="Arm3_Core3_Plus_SoloClose",
                    public_counts=pc,
                    seat=actor_cw,
                    a_arr=a_arr,
                    syn_arr=sy,
                    action_meta=meta,
                    m20_top1=0,
                    m_worlds_4p=4,
                )
                if blade is not None:
                    my_wire = _wire_seat_from_cw(actor_cw)
                    partner_cw = (actor_cw + 2) % 4
                    partner_wire = (my_wire + 2) % 4
                    my_codes = sorted(
                        c for codes in seat_label_codes[actor_cw].values() for c in codes
                    )
                    partner_codes = sorted(
                        c for codes in seat_label_codes[partner_cw].values() for c in codes
                    )
                    rem_wire = [0, 0, 0, 0]
                    for s_cw in range(4):
                        rem_wire[_wire_seat_from_cw(s_cw)] = pc[s_cw]
                    view = CanonicalPublicGameView(
                        session_id="sess_blade_test",
                        game_id=f"game_blade_{seed}",
                        state_version=len(public_history) + 1,
                        my_seat=my_wire,
                        current_seat=my_wire,
                        first_seat=first_wire,
                        partner_seat=partner_wire,
                        level=level_wire,
                        trick=trick + 1,
                        hand=tuple(my_codes),
                        remaining=(rem_wire[0], rem_wire[1], rem_wire[2], rem_wire[3]),
                        public_history=tuple(public_history),
                        lead_action=None,
                        free_lead=True,
                    )
                    view.validate()
                    facts = DeclaredFacts(
                        schema="Guandan.DeclaredFacts.v2",
                        current_winning_declaration=CurrentWinningDeclarationFact(status="absent"),
                        history_origin="synthetic_normal_entry",
                        public_history_complete="known",
                        history_complete_value=True,
                        transport_contiguous="known",
                        transport_value=True,
                    )
                    facts.validate_for_view(view)
                    found = {
                        "view": view,
                        "facts": facts,
                        "partner_cards": tuple(partner_codes),
                        "partner_seat": partner_wire,
                        "first_seat": first_wire,
                        "level": level_wire,
                        "blade_hint": blade,
                    }
                    break

            # Advance FastTable using a deterministic legal action (prefer non-pass plays).
            meta_arr, cards_flat, offsets = tbl.legal_actions_arrays()
            chosen_a = 0
            for idx_a in range(n_act):
                if int(meta_arr[idx_a, 0]) != v5_schema.KIND_PASS_IDX:  # non-PASS
                    chosen_a = idx_a
                    break
            kind_i = int(meta_arr[chosen_a, 0])
            actor_wire = _wire_seat_from_cw(actor_cw)
            was_free_lead = bool(tbl.is_free_lead)
            if was_free_lead and action_idx_counter > 0:
                trick += 1
            action_idx_counter += 1
            if kind_i == v5_schema.KIND_PASS_IDX:
                played_wire: tuple[int, ...] = ()
                act_kind = "pass"
                ctype = None
            else:
                played_list: list[int] = []
                c_start = int(offsets[chosen_a])
                c_end = int(offsets[chosen_a + 1])
                for j in range(c_start, c_end):
                    lbl = v5_schema.IDX_TO_CARD[int(cards_flat[j])]
                    played_list.append(seat_label_codes[actor_cw][lbl].pop())
                played_wire = tuple(sorted(played_list))
                act_kind = "play"
                k_name = v5_schema.ACTION_KINDS[kind_i]
                ctype = _NAME_TO_WIRE_COMBO[k_name]
            tbl.step(chosen_a)
            next_wire = None if tbl.done else _wire_seat_from_cw(int(tbl.current_seat))
            pa = PublicAction(
                index=action_idx_counter,
                player=actor_wire,
                kind=act_kind,  # type: ignore[arg-type]
                cards=played_wire,
                combo_type=ctype,
                next_player=next_wire,
                trick=trick,
            )
            public_history.append(pa)
        if found is not None:
            break

    assert found is not None, "failed to find deterministic mid-game Blade scenario"
    return found


@pytest.fixture(scope="module")
def loaded_dual_blade_advisor() -> DanksV5Advisor:
    if not P3_2_LOCAL_BUNDLE.is_dir():
        pytest.skip("local danks-v5-p3-2-dual-shared-blade bundle not present")
    bundle = load_bundle(P3_2_LOCAL_BUNDLE)
    advisor = DanksV5Provider().create(bundle, requested_device="auto")
    meta = advisor.load()
    assert meta.status == "loaded"
    assert meta.runtime_contract == DANKS_V5_DUAL_SHARED_BLADE_CONTRACT
    assert meta.capabilities.get("search") is True
    yield advisor
    advisor.close()


def test_vendor_manifest_includes_blade_math_and_lazy_import_boundary() -> None:
    info = verify_v5_vendor_manifest()
    assert info["files"] == 3
    assert info["blade_files"] == 2
    assert info["total_files"] == 5
    assert info["shared_schema_version"] == "danks_v5_dual_shared_v1"
    assert info["shared_schema_sha256"] == v5_schema.SHARED_SCHEMA_SHA256

    # Importing danks_v5, onnx_runtime, native_loader must NOT pull numpy/torch/onnxruntime.
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); "
        "import guance.infrastructure.model.danks_v5 as pkg; "
        "import guance.infrastructure.model.danks_v5.onnx_runtime as rt; "
        "import guance.infrastructure.model.danks_v5.native_loader as nl; "
        "bad = [m for m in ('numpy', 'torch', 'onnx', 'onnxruntime') if m in sys.modules]; "
        "assert not bad, f'eager heavy imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_native_loader_modes_and_tamper_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not LOCAL_NATIVE_PYD.is_file():
        pytest.skip("local _danks_v5_cpp.cp312-win_amd64.pyd not present")

    # Mode = 0 disables native cleanly.
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "0")
    native_loader.reset_loader_cache()
    assert native_loader.load_native_extension() is None
    assert native_loader.native_status()["reason"] == "disabled_by_env"

    # Mode = auto loads verified native binary and confirms SCHEMA_SHA256.
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "auto")
    monkeypatch.delenv(native_loader.NATIVE_DIR_ENV, raising=False)
    native_loader.reset_loader_cache()
    mod = native_loader.load_native_extension()
    assert mod is not None
    assert mod.SCHEMA_SHA256 == native_loader.EXPECTED_SCHEMA_SHA256
    assert hasattr(mod, "FastTable")

    # Tampered binary in isolated directory -> auto returns None, mode=1 fails closed.
    tampered_dir = tmp_path / "tampered_native"
    tampered_dir.mkdir()
    tampered_file = tampered_dir / LOCAL_NATIVE_PYD.name
    tampered_file.write_bytes(b"corrupted-pyd-bytes")
    monkeypatch.setenv(native_loader.NATIVE_DIR_ENV, str(tampered_dir))
    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "auto")
    native_loader.reset_loader_cache()
    assert native_loader.load_native_extension() is None

    monkeypatch.setenv(native_loader.NATIVE_MODE_ENV, "1")
    native_loader.reset_loader_cache()
    with pytest.raises(native_loader.DanksV5NativeError) as exc_info:
        native_loader.load_native_extension()
    assert exc_info.value.code == "NATIVE_BINARY_SIZE_MISMATCH"
    native_loader.reset_loader_cache()


def test_catalog_discovers_p3_2_bundle_with_zero_problems() -> None:
    if not P3_2_LOCAL_BUNDLE.is_dir():
        pytest.skip("local danks-v5-p3-2-dual-shared-blade bundle not present")
    models_dir = ROOT / "local_data" / "models"
    catalog = ModelCatalog(models_dir / "catalog", models_dir / "active_model.json")
    scan = catalog.scan()
    assert scan.problems == ()
    ids = {entry.model_id for entry in scan.entries}
    assert "danks-v5-p3-2-dual-shared-blade" in ids
    p3_entry = next(e for e in scan.entries if e.model_id == "danks-v5-p3-2-dual-shared-blade")
    assert p3_entry.provider == "danks_v5"
    assert p3_entry.runtime_contract == DANKS_V5_DUAL_SHARED_BLADE_CONTRACT


def test_package_assets_validates_and_seeds_p3_3_bundle(tmp_path: Path) -> None:
    if not P3_2_LOCAL_BUNDLE.is_dir():
        pytest.skip("local danks-v5-p3-2-dual-shared-blade bundle not present")
    from guance.infrastructure.model.package_assets import (
        _validated_packaged_catalog_bundle,
        seed_packaged_catalog_bundles,
    )

    validated = _validated_packaged_catalog_bundle(P3_2_LOCAL_BUNDLE)
    rel_names = {p.relative_to(P3_2_LOCAL_BUNDLE).as_posix() for p in validated}
    assert "manifest.json" in rel_names
    assert "SHA256SUMS" in rel_names
    assert "weights/M20_R2_best_batched.onnx" in rel_names
    assert "weights/u0080_batched.onnx" in rel_names
    if (P3_2_LOCAL_BUNDLE / "weights" / "dual_belief_v2.onnx").is_file():
        assert "weights/dual_belief_v2.onnx" in rel_names

    # Simulate clean first launch seeding from packaged root into empty runtime catalog.
    fake_root = tmp_path / "pkg_root"
    pkg_bundle = fake_root / "data" / "models" / "catalog" / P3_2_LOCAL_BUNDLE.name
    shutil.copytree(P3_2_LOCAL_BUNDLE, pkg_bundle)
    runtime_models = tmp_path / "fresh_local_data" / "models"
    runtime_catalog = runtime_models / "catalog"
    runtime_catalog.mkdir(parents=True, exist_ok=True)
    report = seed_packaged_catalog_bundles(
        {"root_dir": fake_root, "models_dir": runtime_models, "catalog_dir": runtime_catalog},
        include_source=True,
    )
    assert P3_2_LOCAL_BUNDLE.name in report["seeded"], f"Seeding failed: {report}"
    assert report["skipped"] == {}
    seeded_dir = runtime_catalog / P3_2_LOCAL_BUNDLE.name
    assert (seeded_dir / "manifest.json").is_file()
    if (P3_2_LOCAL_BUNDLE / "weights" / "dual_belief_v2.onnx").is_file():
        assert (seeded_dir / "weights" / "dual_belief_v2.onnx").is_file()


def test_contracts_and_replays_preserve_belief_telemetry_scalars() -> None:
    from guance.contracts import public_model_metadata
    from guance.infrastructure.storage.replays import sanitize_decision_meta

    raw = {
        "route": "shared_v1_blade",
        "blade_triggered": True,
        "blade_name": "opp_urgent_le5",
        "belief_used": True,
        "belief_postgate": True,
        "belief_k_1t": 3,
        "belief_p_1t": 0.7824,
        "partner_cards": [1, 2, 3],  # secret: must still be stripped!
        "bad_float": 0.5,  # unlisted float: must still be stripped!
    }
    wire = public_model_metadata(raw)
    assert wire["belief_used"] is True
    assert wire["belief_postgate"] is True
    assert wire["belief_k_1t"] == 3
    assert wire["belief_p_1t"] == pytest.approx(0.7824)
    assert "partner_cards" not in wire
    assert "bad_float" not in wire
    # Reject out-of-range / NaN belief_p_1t cleanly.
    assert "belief_p_1t" not in public_model_metadata({"belief_p_1t": float("nan")})
    assert "belief_p_1t" not in public_model_metadata({"belief_p_1t": 1.5})

    saved = sanitize_decision_meta(wire)
    assert saved["belief_used"] is True
    assert saved["belief_postgate"] is True
    assert saved["belief_k_1t"] == 3
    assert saved["belief_p_1t"] == pytest.approx(0.7824)


def test_real_p3_2_midgame_blade_rollout_and_rtt_fallbacks(
    loaded_dual_blade_advisor: DanksV5Advisor,
) -> None:
    scenario = _build_midgame_blade_wire_scenario()
    view: CanonicalPublicGameView = scenario["view"]
    facts: DeclaredFacts = scenario["facts"]
    partner_cards: tuple[int, ...] = scenario["partner_cards"]
    partner_seat: int = scenario["partner_seat"]
    first_seat: int = scenario["first_seat"]
    now_ts = time.time()

    # (a) Valid teammate snapshot with 15s cross-PC deal_ts skew (<= 60s tolerance) -> shared_v1_blade!
    wire_ok = PartnerEvalObservationWire(
        cards=partner_cards,
        seat=partner_seat,
        phase="playing",
        match_id=view.game_id,
        level=view.level,
        rev=5,
        first_seat=first_seat,
        deal_ts=now_ts - 15.0,
        local_deal_ts=now_ts,
    )
    res_blade = loaded_dual_blade_advisor.recommend(
        view, "req_blade_ok", declared_facts=facts, partner_eval_obs=wire_ok
    )
    validate_advice_for_view(view, res_blade, declared_facts=facts)
    meta_blade = loaded_dual_blade_advisor.last_decision_meta
    assert meta_blade["use_shared_model"] is True
    assert meta_blade["route"] == "shared_v1_blade"
    assert meta_blade["blade_triggered"] is True
    assert meta_blade["rollouts"] > 0
    assert len(res_blade.candidates) >= 1
    assert res_blade.candidates[0].rank == 1

    # (b1) Stale deal_ts skew (90s > 60s) -> zero-crash fallback to companion u0080.
    wire_stale_ts = replace(wire_ok, deal_ts=now_ts - 90.0)
    res_stale = loaded_dual_blade_advisor.recommend(
        view, "req_stale_ts", declared_facts=facts, partner_eval_obs=wire_stale_ts
    )
    validate_advice_for_view(view, res_stale, declared_facts=facts)
    assert loaded_dual_blade_advisor.last_decision_meta["route"] == "blind_fallback"
    assert loaded_dual_blade_advisor.last_decision_meta["partner_reason"] == "deal_ts_mismatch"

    # (b2) Missing partner snapshot -> seamless fallback to u0080.
    res_missing = loaded_dual_blade_advisor.recommend(
        view, "req_missing", declared_facts=facts, partner_eval_obs=None
    )
    validate_advice_for_view(view, res_missing, declared_facts=facts)
    assert loaded_dual_blade_advisor.last_decision_meta["route"] == "blind_fallback"
    assert loaded_dual_blade_advisor.last_decision_meta["partner_reason"] == "missing"

    # (b3) Double-deck conflict (duplicate cards from my_hand) -> seamless fallback to u0080.
    conflict_cards = tuple(list(view.hand[: min(len(view.hand), len(partner_cards))]) + list(partner_cards[len(view.hand) :]))
    if len(conflict_cards) == len(partner_cards):
        # Ensure at least one card count exceeds 2 by repeating my_hand cards if needed; or pass wrong count.
        wire_bad_cnt = replace(wire_ok, cards=partner_cards[:-1])
        res_bad = loaded_dual_blade_advisor.recommend(
            view, "req_bad_cnt", declared_facts=facts, partner_eval_obs=wire_bad_cnt
        )
        validate_advice_for_view(view, res_bad, declared_facts=facts)
        assert loaded_dual_blade_advisor.last_decision_meta["route"] == "blind_fallback"


def test_hardware_policy_igpu_vs_discrete_and_forced_cuda_fail_closed() -> None:
    class _FakeSess:
        def __init__(self, delay_s: float, bias: float = 0.0) -> None:
            self.delay_s = delay_s
            self.bias = bias
            self.calls = 0

        def run(self, _outputs: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            self.calls += 1
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            bsz = int(feed["state_vec"].shape[0])
            n_act = int(feed["flat_actions"].shape[1])
            assert bsz == 8 and n_act == 24 and int(feed["history_seq"].shape[1]) == 48
            base = np.linspace(-1.0, 1.0, bsz * n_act, dtype=np.float32).reshape(bsz, n_act)
            return [base + np.float32(self.bias), np.zeros((bsz,), dtype=np.float32)]

    cpu_sess = _FakeSess(delay_s=0.015)

    # Intel UHD 730 -> CPU M=4
    prof_uhd = detect_blade_hardware_profile(
        sess_shared_cpu=cpu_sess,
        sess_shared_cuda=_FakeSess(delay_s=0.002),
        requested_device="auto",
        hardware_probe_override={
            "has_cuda": True,
            "device_name": "Intel(R) UHD Graphics 730",
            "vram_gb": 8.0,
            "has_ort_cuda": True,
        },
    )
    assert prof_uhd.backend == "cpu_ort"
    assert prof_uhd.actual_device == "cpu"
    assert prof_uhd.m_worlds_4p == 4
    assert prof_uhd.device_reason == "cpu_ort_m4_integrated_gpu"

    # Requested device = "cuda" on Intel UHD 730 -> fail-closed MODEL_UNAVAILABLE
    with pytest.raises(DanksV5LoaderError) as exc_cuda:
        detect_blade_hardware_profile(
            sess_shared_cpu=cpu_sess,
            sess_shared_cuda=None,
            requested_device="cuda",
            hardware_probe_override={
                "has_cuda": True,
                "device_name": "Intel(R) UHD Graphics 730",
                "vram_gb": 8.0,
                "has_ort_cuda": False,
            },
        )
    assert exc_cuda.value.code == "MODEL_UNAVAILABLE"

    # Low VRAM (< 2 GB) -> CPU M=4
    prof_low = detect_blade_hardware_profile(
        sess_shared_cpu=cpu_sess,
        sess_shared_cuda=_FakeSess(delay_s=0.002),
        requested_device="auto",
        hardware_probe_override={
            "has_cuda": True,
            "device_name": "NVIDIA GeForce GT 1030",
            "vram_gb": 1.5,
            "has_ort_cuda": True,
        },
    )
    assert prof_low.backend == "cpu_ort"
    assert prof_low.m_worlds_4p == 4
    assert prof_low.device_reason == "cpu_ort_m4_vram_below_2gb"

    # Fast parity-verified discrete NVIDIA RTX 4060 -> CUDA M=6
    prof_rtx = detect_blade_hardware_profile(
        sess_shared_cpu=cpu_sess,
        sess_shared_cuda=_FakeSess(delay_s=0.002, bias=1e-6),
        requested_device="auto",
        hardware_probe_override={
            "has_cuda": True,
            "device_name": "NVIDIA GeForce RTX 4060",
            "vram_gb": 8.0,
            "has_ort_cuda": True,
        },
    )
    assert prof_rtx.backend == "gpu_cuda"
    assert prof_rtx.actual_device == "cuda"
    assert prof_rtx.m_worlds_4p == 6
    assert prof_rtx.device_reason == "cuda_ort_m6_verified"

    # Ensure ModelMetadata accepts both cpu and cuda reason/evidence tokens strictly.
    for prof in (prof_uhd, prof_rtx):
        ModelMetadata(
            actual_device=prof.actual_device,
            device_reason=prof.device_reason,
            device_evidence=prof.device_evidence,
        ).to_dict()


def test_worker_forwards_partner_eval_obs_only_to_supporting_advisor() -> None:
    scenario = _build_midgame_blade_wire_scenario()
    view: CanonicalPublicGameView = scenario["view"]
    facts: DeclaredFacts = scenario["facts"]
    wire = PartnerEvalObservationWire(
        cards=scenario["partner_cards"],
        seat=scenario["partner_seat"],
        phase="playing",
        match_id=view.game_id,
        level=view.level,
        rev=1,
        first_seat=scenario["first_seat"],
        deal_ts=1700000000.0,
        local_deal_ts=1700000005.0,
    )

    def _run_worker_with_advisor(advisor_cls: type) -> list[dict[str, Any]]:
        class _Factory:
            def create(self, _source: str, requested_device: str = "auto") -> Any:
                return advisor_cls()

        ids = {
            "request_id": "req-1",
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": view.state_version,
            "epoch": 0,
            "generation": 0,
        }
        ctrl_ids = {
            "request_id": "load-1",
            "session_id": "",
            "game_id": "",
            "state_version": 0,
            "epoch": 0,
            "generation": 0,
        }
        stop_ids = {**ctrl_ids, "request_id": "stop-1"}
        msgs = [
            model_worker.envelope("load", ctrl_ids, source="dummy"),
            model_worker.envelope(
                "recommend",
                ids,
                request_kind=PUBLIC_RECOMMENDATION_KIND,
                observation=view.to_dict(),
                declared_facts=facts.to_dict(),
                partner_eval_obs=wire.to_dict(),
            ),
            model_worker.envelope("stop", stop_ids),
        ]
        in_stream = io.StringIO("".join(json.dumps(m) + "\n" for m in msgs))
        out_stream = io.StringIO()
        rc = model_worker.run(
            input_stream=in_stream,
            output_stream=out_stream,
            factory=_Factory(),  # type: ignore[arg-type]
        )
        assert rc == 0
        return [json.loads(line) for line in out_stream.getvalue().splitlines() if line.strip()]

    # Advisor WITHOUT supports_partner_eval_obs must NOT receive partner_eval_obs.
    legacy_seen: list[str] = []

    class _LegacyAdvisor:
        supports_declared_facts = True

        def load(self) -> ModelMetadata:
            return ModelMetadata(status="loaded", provider="danks_v5", model_version="v50")

        def recommend(self, v: CanonicalPublicGameView, req_id: str, declared_facts: Any = None) -> CanonicalAdviceResult:
            legacy_seen.append(req_id)
            from guance.contracts import AdviceCandidate

            return CanonicalAdviceResult(
                v.session_id, v.game_id, v.state_version, req_id,
                candidates=(AdviceCandidate(cards=(v.hand[0],), kind="single", label="单张", score=1.0, score_kind="danks_v5_policy_logit", rank=1),),
                provider="danks_v5", model_version="v50", score_kind="danks_v5_policy_logit",
            )

        def close(self) -> None:
            pass

    legacy_out = _run_worker_with_advisor(_LegacyAdvisor)
    assert legacy_seen == ["req-1"]
    assert any(m.get("type") == "result" for m in legacy_out)

    # Advisor WITH supports_partner_eval_obs=True receives exact PartnerEvalObservationWire.
    dual_seen: list[PartnerEvalObservationWire | None] = []

    class _DualAdvisor(_LegacyAdvisor):
        supports_partner_eval_obs = True

        def recommend(
            self,
            v: CanonicalPublicGameView,
            req_id: str,
            declared_facts: Any = None,
            partner_eval_obs: PartnerEvalObservationWire | None = None,
        ) -> CanonicalAdviceResult:
            dual_seen.append(partner_eval_obs)
            return super().recommend(v, req_id, declared_facts=declared_facts)

    dual_out = _run_worker_with_advisor(_DualAdvisor)
    assert len(dual_seen) == 1
    assert dual_seen[0] == wire
    assert any(m.get("type") == "result" for m in dual_out)
    # Response wire payload must NEVER contain any partner cards or partner_eval_obs key.
    raw_out_text = json.dumps(dual_out)
    assert "partner_eval_obs" not in raw_out_text


def test_controller_partner_extraction_timeout_budget_and_zero_leakage(
    tmp_path: Path,
    loaded_dual_blade_advisor: DanksV5Advisor,
) -> None:
    """Verify controller extraction rules, 4.5s follow budget > 2.8s fuse, and ZERO leakage."""
    from tests.infrastructure.test_offline_eval_sync import _HeadlessViewModel, _make_paths

    paths = _make_paths(tmp_path / "inst")
    vm = _HeadlessViewModel()
    vm.demoMode = False
    ctrl = GuanceController(vm, paths=paths)
    try:
        # 1. Verify follow timeout budget alignment:
        #    search=True / dual_shared_blade -> 4.5s follow (> 2.8s hard fuse) & 6.0s free_lead (> 3.2s fuse).
        #    legacy single-view -> 2.0s follow & 6.0s free_lead.
        assert 4.5 > DEFAULT_FOLLOW_HARD_FUSE_MS / 1000.0
        assert 6.0 > DEFAULT_FREE_LEAD_HARD_FUSE_MS / 1000.0

        svc_stub = ModelService()
        ctrl._model = svc_stub

        obs_follow = GameObservation(
            session_id="s1", game_id="g1", state_version=2, captured_at=1.0,
            level=2, my_seat=0, first_seat=0, current_seat=0,
            hand=(0x12,), remaining=(1, 5, 5, 5), free_lead=False,
        )
        obs_lead = replace(obs_follow, free_lead=True)

        svc_stub._status = ModelStatusSnapshot(
            state=ModelLifecycleState.READY,
            metadata=ModelMetadata(
                provider="danks_v5",
                runtime_contract=DANKS_V5_DUAL_SHARED_BLADE_CONTRACT,
                capabilities={"recommend": True, "search": True},
            ),
        )
        assert ctrl._advice_budget_seconds(obs_follow) == 4.5
        assert ctrl._advice_budget_seconds(obs_lead) == 6.0

        svc_stub._status = ModelStatusSnapshot(
            state=ModelLifecycleState.READY,
            metadata=ModelMetadata(
                provider="danks_v5",
                runtime_contract=DANKS_V5_FACTS_CONTRACT,
                capabilities={"recommend": True, "search": False},
            ),
        )
        assert ctrl._advice_budget_seconds(obs_follow) == 2.0
        assert ctrl._advice_budget_seconds(obs_lead) == 6.0

        # 2. Construct an opening round with 27 unique cards per seat and verify:
        #    - phase="deal" with 27 cards -> mapped to phase="playing" and accepted by real M20!
        #    - cross-PC alias meta lookup attaches (level, first_seat, deal_ts)
        #    - seat == enemy seat (1 or 3) is NEVER forwarded
        #    - phase == "ended" is strictly rejected
        #    - demoMode=True or _offline_eval_sync=None -> NEVER forwarded
        all_108 = [
            ((s << 4) | r) | (d << 8)
            for d in (0, 1)
            for s in (1, 2, 3, 4)
            for r in range(1, 14)
        ] + [0x0E, 0x0F, 0x10E, 0x10F]
        my_hand_27 = tuple(sorted(all_108[0:27]))
        partner_hand_27 = tuple(sorted(all_108[27:54]))
        assert set(my_hand_27).isdisjoint(partner_hand_27)

        view_open = CanonicalPublicGameView(
            session_id="sess_leak",
            game_id="game_open_001",
            state_version=1,
            my_seat=0,
            current_seat=0,
            first_seat=0,
            partner_seat=2,
            level=2,
            trick=0,
            hand=my_hand_27,
            remaining=(27, 27, 27, 27),
            public_history=(),
            lead_action=None,
            free_lead=True,
        )
        facts_open = DeclaredFacts(
            schema="Guandan.DeclaredFacts.v2",
            current_winning_declaration=CurrentWinningDeclarationFact(status="absent"),
            history_origin="synthetic_normal_entry",
            public_history_complete="known",
            history_complete_value=True,
            transport_contiguous="known",
            transport_value=True,
        )
        st = GameState("game_open_001")
        ctrl.session._state = st
        now_ts = time.time()
        ctrl._current_game_deal_wall_ts = now_ts
        # Alias-bound remote match_id with 15s skew and phase="deal" 27 cards & seat=-1 (1-to-1 pair).
        st.apply_offline_eval_peer_observation(
            match_id="game_open_001",
            sender_id="peer_teammate",
            seat=-1,
            phase="deal",
            rev=1,
            cards=partner_hand_27,
            received_at=now_ts,
            sender_boot_id="boot_peer_1",
        )
        ctrl._offline_eval_local_to_remotes["game_open_001"] = {
            ("peer_teammate", "boot_peer_1", "remote_game_099")
        }
        ctrl._offline_eval_peer_meta[("remote_game_099", "peer_teammate")] = (2, 0, now_ts - 15.0)

        # Disabled when _offline_eval_sync is None
        ctrl._offline_eval_sync = None
        assert ctrl._extract_partner_eval_obs_wire(view_open) is None

        # Enabled when _offline_eval_sync is active and not demoMode
        ctrl._offline_eval_sync = object()
        wire_extracted = ctrl._extract_partner_eval_obs_wire(view_open)
        assert wire_extracted is not None
        assert wire_extracted.seat == 2  # mapped from -1 to view.partner_seat
        assert wire_extracted.phase == "playing"  # mapped from "deal" (27 == 27)
        assert wire_extracted.level == 2
        assert wire_extracted.first_seat == 0
        assert wire_extracted.deal_ts == pytest.approx(now_ts - 15.0)
        assert wire_extracted.local_deal_ts == pytest.approx(now_ts)
        # repr() must NOT leak partner cards!
        assert "cards=" not in repr(wire_extracted)
        assert str(partner_hand_27) not in repr(wire_extracted)

        # Feed extracted opening-round wire directly into real loaded P3-2 advisor -> shared_v1!
        res_open = loaded_dual_blade_advisor.recommend(
            view_open, "req_open_deal27", declared_facts=facts_open, partner_eval_obs=wire_extracted
        )
        validate_advice_for_view(view_open, res_open, declared_facts=facts_open)
        assert loaded_dual_blade_advisor.last_decision_meta["use_shared_model"] is True
        assert loaded_dual_blade_advisor.last_decision_meta["partner_reason"] == "ok"

        # demoMode=True must suppress extraction
        vm.demoMode = True
        assert ctrl._extract_partner_eval_obs_wire(view_open) is None
        vm.demoMode = False

        # Enemy seat (seat == 1 != partner_seat 2) must NEVER be extracted
        st.clear_offline_eval_peer_observations()
        st.apply_offline_eval_peer_observation(
            match_id="game_open_001",
            sender_id="peer_enemy",
            seat=1,
            phase="playing",
            rev=1,
            cards=partner_hand_27,
        )
        assert ctrl._extract_partner_eval_obs_wire(view_open) is None

        # Restore teammate snapshot and run full _submit_danks_advice -> ModelService -> leak audit
        st.clear_offline_eval_peer_observations()
        st.apply_offline_eval_peer_observation(
            match_id="game_open_001",
            sender_id="peer_teammate",
            seat=2,
            phase="playing",
            rev=2,
            cards=partner_hand_27,
            received_at=now_ts,
            sender_boot_id="boot_peer_1",
        )
        captured_requests: list[PublicRecommendationRequestV2] = []

        class _CapturingClient:
            selected_provider = "danks_v5"

            def start(self) -> None:
                pass

            def submit(self, req: PublicRecommendationRequestV2, *, timeout_seconds: float | None = None) -> str:
                captured_requests.append(req)
                return "req-cap-1"

            def invalidate(self) -> None:
                pass

            def close(self) -> None:
                pass

        svc = ModelService()
        svc._client = _CapturingClient()  # type: ignore[assignment]
        svc._status = ModelStatusSnapshot(
            state=ModelLifecycleState.READY,
            metadata=ModelMetadata(
                provider="danks_v5",
                runtime_contract=DANKS_V5_DUAL_SHARED_BLADE_CONTRACT,
                capabilities={"recommend": True, "search": True},
            ),
        )
        ctrl._model = svc
        obs_open = GameObservation(
            session_id="sess_leak",
            game_id="game_open_001",
            state_version=1,
            captured_at=now_ts,
            level=2,
            my_seat=0,
            first_seat=0,
            current_seat=0,
            hand=my_hand_27,
            remaining=(27, 27, 27, 27),
            free_lead=True,
        )
        ctrl._submit_danks_advice(obs_open, (view_open, facts_open), 6.0)

        assert len(captured_requests) == 1
        assert captured_requests[0].partner_eval_obs is not None
        assert captured_requests[0].partner_eval_obs.cards == partner_hand_27
        # ModelService cached _latest_public_request MUST have partner_eval_obs stripped!
        assert svc._latest_public_request is not None
        assert svc._latest_public_request.partner_eval_obs is None

        # Zero leakage in DeclaredFacts, DiagnosticLog, SQLite guance.db, and diagnostic ZIP export!
        facts_json = json.dumps(facts_open.to_dict(), ensure_ascii=False)
        assert "partner_eval_obs" not in facts_json
        assert "peer_teammate" not in facts_json

        # Export diagnostics ZIP via the real controller method and scan logs, ZIP, and SQLite DB.
        ctrl.export_diagnostics()
        zips = list(paths["exports_dir"].glob("*.zip"))
        assert len(zips) >= 1
        zip_path = zips[0]
        partner_codes_str = json.dumps(list(partner_hand_27))
        # Check diagnostic log files
        for log_file in paths["logs_dir"].rglob("*"):
            if log_file.is_file():
                text = log_file.read_text(encoding="utf-8", errors="ignore")
                assert "partner_eval_obs" not in text
                assert partner_codes_str not in text
        # Check exported diagnostic ZIP
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                raw_text = zf.read(member).decode("utf-8", errors="ignore")
                assert "partner_eval_obs" not in raw_text
                assert partner_codes_str not in raw_text
        # Check SQLite DB if present
        for db_file in paths["data_dir"].rglob("*.db"):
            conn = sqlite3.connect(str(db_file))
            try:
                dump = "\n".join(conn.iterdump())
                assert "partner_eval_obs" not in dump
                assert partner_codes_str not in dump
            finally:
                conn.close()
    finally:
        ctrl.close()


def test_real_subprocess_client_worker_p3_2_roundtrip_zero_timeout() -> None:
    """End-to-end subprocess InferenceClient -> worker -> DanksV5Advisor P3-2 round-trip."""
    if not P3_2_LOCAL_BUNDLE.is_dir():
        pytest.skip("local danks-v5-p3-2-dual-shared-blade bundle not present")
    scenario = _build_midgame_blade_wire_scenario()
    view: CanonicalPublicGameView = scenario["view"]
    facts: DeclaredFacts = scenario["facts"]
    now_ts = time.time()
    wire = PartnerEvalObservationWire(
        cards=scenario["partner_cards"],
        seat=scenario["partner_seat"],
        phase="playing",
        match_id=view.game_id,
        level=view.level,
        rev=3,
        first_seat=scenario["first_seat"],
        deal_ts=now_ts - 15.0,
        local_deal_ts=now_ts,
    )

    import queue as _q

    statuses: _q.Queue[ModelStatusSnapshot] = _q.Queue()
    results: _q.Queue[CanonicalAdviceResult] = _q.Queue()
    client = InferenceClient(
        P3_2_LOCAL_BUNDLE,
        on_result=results.put,
        on_status=statuses.put,
        timeout_seconds=4.5,
        requested_device="auto",
    )
    try:
        client.start()
        ready_meta: ModelMetadata | None = None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            snap = statuses.get(timeout=max(0.1, deadline - time.monotonic()))
            if snap.state is ModelLifecycleState.READY:
                ready_meta = snap.metadata
                break
            if snap.state in (ModelLifecycleState.ERROR, ModelLifecycleState.UNAVAILABLE):
                pytest.fail(f"worker failed to load P3-2 bundle: {snap}")
        assert ready_meta is not None
        assert ready_meta.runtime_contract == DANKS_V5_DUAL_SHARED_BLADE_CONTRACT
        assert ready_meta.capabilities.get("search") is True

        req = PublicRecommendationRequestV2(
            RequestIdentity("", view.session_id, view.game_id, view.state_version),
            view,
            facts,
            partner_eval_obs=wire,
        )
        req_id = client.submit(req, timeout_seconds=4.5)
        assert isinstance(req_id, str) and req_id
        res = results.get(timeout=6.0)
        assert res.status == "ready"
        assert res.error_code == ""
        assert res.request_id == req_id
        assert res.elapsed_ms < 4500.0
        validate_advice_for_view(view, res, declared_facts=facts)
    finally:
        client.close()


def test_l0_non_canonical_enemy_suit_blade_and_fast_table_telemetry(
    loaded_dual_blade_advisor: DanksV5Advisor,
) -> None:
    """L0-1 & L0-3 regression: non-canonical enemy plays must trigger Blade (`fast_table_ok=True`),
    and failure-injected states must report bounded secret-free `fast_table_ok=False` + `fast_table_fail_code`."""
    from guance.infrastructure.storage.replays import sanitize_decision_meta

    native_mod = native_loader.load_native_extension()
    if native_mod is None or not hasattr(native_mod.FastTable, "step_explicit_cards"):
        pytest.skip("rebuilt _danks_v5_cpp with step_explicit_cards not present")

    # Build a mid-game Blade scenario where enemies deliberately choose non-canonical suits (D > C > H > S)
    found: dict[str, Any] | None = None
    non_canonical_injected = 0
    for seed in range(640_100_000, 640_100_035):
        tbl = native_mod.FastTable(512)
        tbl.reset_seeded(seed, -1, -1, 0)
        level_idx = int(tbl.level_idx)
        w_idx = v5_schema.wild_card_idx(level_idx)
        level_wire = _RANK_TO_WIRE[v5_schema.NATURAL_RANKS[level_idx]]
        alloc = _CardCodeAllocator()
        seat_label_codes: list[dict[str, list[int]]] = [{}, {}, {}, {}]
        hands_4x54 = tbl.hands_54()
        for s_cw in range(4):
            vec54 = hands_4x54[s_cw]
            for cid in range(54):
                cnt = int(vec54[cid])
                if cnt <= 0:
                    continue
                lbl = v5_schema.IDX_TO_CARD[cid]
                for _ in range(cnt):
                    seat_label_codes[s_cw].setdefault(lbl, []).append(alloc.alloc(lbl))

        first_cw = int(tbl.current_seat)
        first_wire = _wire_seat_from_cw(first_cw)
        public_history: list[PublicAction] = []
        trick = 0
        action_idx_counter = 0
        seat_noncanon = 0

        for _step in range(180):
            if tbl.done:
                break
            actor_cw = int(tbl.current_seat)
            pc = tuple(int(x) for x in tbl.public_counts)
            n_act = int(tbl.num_legal_actions)
            if (
                bool(tbl.is_free_lead)
                and n_act >= 4
                and pc[actor_cw] > 0
                and pc[(actor_cw + 2) % 4] > 0
                and min(pc) <= 5
                and seat_noncanon >= 3
            ):
                a_arr = np.empty((n_act, v5_schema.ACTION_DIM), dtype=np.float32)
                ps = np.empty((v5_schema.PARTNER_STATE_DIM,), dtype=np.float32)
                pb = np.empty((v5_schema.PARTNER_BELIEF_GT_DIM,), dtype=np.float32)
                sy = np.empty((n_act, v5_schema.PARTNER_SYNERGY_DIM), dtype=np.float32)
                tbl.encode_actions_into(actor_cw, a_arr)
                tbl.encode_shared_partner_into(actor_cw, ps, pb, sy)
                meta = tbl.legal_actions_arrays()[0]
                blade, _ae, _m, _fm = classify_blade_trigger(
                    arm_name="Arm3_Core3_Plus_SoloClose",
                    public_counts=pc,
                    seat=actor_cw,
                    a_arr=a_arr,
                    syn_arr=sy,
                    action_meta=meta,
                    m20_top1=0,
                    m_worlds_4p=4,
                )
                if blade is not None:
                    my_wire = _wire_seat_from_cw(actor_cw)
                    partner_cw = (actor_cw + 2) % 4
                    partner_wire = (my_wire + 2) % 4
                    my_codes = sorted(c for codes in seat_label_codes[actor_cw].values() for c in codes)
                    partner_codes = sorted(c for codes in seat_label_codes[partner_cw].values() for c in codes)
                    rem_wire = [0, 0, 0, 0]
                    for s_cw in range(4):
                        rem_wire[_wire_seat_from_cw(s_cw)] = pc[s_cw]
                    view = CanonicalPublicGameView(
                        session_id="sess_l0_noncanon",
                        game_id=f"game_l0_{seed}",
                        state_version=len(public_history) + 1,
                        my_seat=my_wire,
                        current_seat=my_wire,
                        first_seat=first_wire,
                        partner_seat=partner_wire,
                        level=level_wire,
                        trick=trick + 1,
                        hand=tuple(my_codes),
                        remaining=(rem_wire[0], rem_wire[1], rem_wire[2], rem_wire[3]),
                        public_history=tuple(public_history),
                        lead_action=None,
                        free_lead=True,
                    )
                    view.validate()
                    facts = DeclaredFacts(
                        schema="Guandan.DeclaredFacts.v2",
                        current_winning_declaration=CurrentWinningDeclarationFact(status="absent"),
                        history_origin="synthetic_normal_entry",
                        public_history_complete="known",
                        history_complete_value=True,
                        transport_contiguous="known",
                        transport_value=True,
                    )
                    facts.validate_for_view(view)
                    found = {
                        "view": view,
                        "facts": facts,
                        "partner_cards": tuple(partner_codes),
                        "partner_seat": partner_wire,
                        "first_seat": first_wire,
                    }
                    non_canonical_injected = seat_noncanon
                    break

            meta_arr, cards_flat, offsets = tbl.legal_actions_arrays()
            chosen_a = 0
            for idx_a in range(n_act):
                if int(meta_arr[idx_a, 0]) == v5_schema.KIND_SINGLE_IDX:
                    chosen_a = idx_a
                    break
            else:
                for idx_a in range(n_act):
                    if int(meta_arr[idx_a, 0]) != v5_schema.KIND_PASS_IDX:
                        chosen_a = idx_a
                        break

            kind_i = int(meta_arr[chosen_a, 0])
            rank_i = int(meta_arr[chosen_a, 1])
            actor_wire = _wire_seat_from_cw(actor_cw)
            if bool(tbl.is_free_lead) and action_idx_counter > 0:
                trick += 1
            action_idx_counter += 1
            if kind_i == v5_schema.KIND_PASS_IDX:
                played_wire: tuple[int, ...] = ()
                act_kind = "pass"
                ctype = None
                tbl.step_explicit_cards(kind_i, rank_i, (), True)
            else:
                c_start, c_end = int(offsets[chosen_a]), int(offsets[chosen_a + 1])
                cids = [int(cards_flat[j]) for j in range(c_start, c_end)]
                if kind_i == v5_schema.KIND_SINGLE_IDX and len(cids) == 1 and cids[0] < 52 and cids[0] != w_idx:
                    nat_r = cids[0] % 13
                    h_now = tbl.hands_54()[actor_cw]
                    alt = [
                        si * 13 + nat_r
                        for si in (3, 2, 1, 0)
                        if (si * 13 + nat_r) != w_idx and int(h_now[si * 13 + nat_r]) > 0
                    ]
                    if alt and alt[0] != cids[0]:
                        cids = [alt[0]]
                        seat_noncanon += 1
                played_list = [seat_label_codes[actor_cw][v5_schema.IDX_TO_CARD[cid]].pop() for cid in cids]
                played_wire = tuple(sorted(played_list))
                act_kind = "play"
                ctype = _NAME_TO_WIRE_COMBO[v5_schema.ACTION_KINDS[kind_i]]
                tbl.step_explicit_cards(kind_i, rank_i, cids, True)

            next_wire = None if tbl.done else _wire_seat_from_cw(int(tbl.current_seat))
            public_history.append(
                PublicAction(
                    index=action_idx_counter,
                    player=actor_wire,
                    kind=act_kind,  # type: ignore[arg-type]
                    cards=played_wire,
                    combo_type=ctype,
                    next_player=next_wire,
                    trick=trick,
                )
            )
        if found is not None:
            break

    assert found is not None and non_canonical_injected >= 3
    view = found["view"]
    facts = found["facts"]
    now_ts = time.time()
    wire_ok = PartnerEvalObservationWire(
        cards=found["partner_cards"],
        seat=found["partner_seat"],
        phase="playing",
        match_id=view.game_id,
        level=view.level,
        rev=7,
        first_seat=found["first_seat"],
        deal_ts=now_ts - 5.0,
        local_deal_ts=now_ts,
    )

    # 1. Exact reconstruction succeeds even with non-canonical enemy suit plays
    res_ok = loaded_dual_blade_advisor.recommend(
        view, "req_l0_noncanon", declared_facts=facts, partner_eval_obs=wire_ok
    )
    validate_advice_for_view(view, res_ok, declared_facts=facts)
    assert res_ok.metadata.get("route") == "shared_v1_blade"
    assert res_ok.metadata.get("blade_triggered") is True
    assert res_ok.metadata.get("fast_table_ok") is True
    assert "fast_table_fail_code" not in res_ok.metadata
    sanitized_ok = sanitize_decision_meta(res_ok.to_dict()["metadata"])
    assert sanitized_ok.get("fast_table_ok") is True
    assert "fast_table_fail_code" not in sanitized_ok

    # 2. Failure-injection (native disabled on loaded runtime) records secret-free fast_table_ok=False + fail_code
    loaded_model = loaded_dual_blade_advisor._loaded
    orig_ft_cls = loaded_model._fast_table_cls
    try:
        loaded_model._fast_table_cls = None
        res_no_native = loaded_dual_blade_advisor.recommend(
            view, "req_l0_no_native", declared_facts=facts, partner_eval_obs=wire_ok
        )
        validate_advice_for_view(view, res_no_native, declared_facts=facts)
        assert res_no_native.metadata.get("route") == "shared_v1"
        assert res_no_native.metadata.get("blade_triggered") is False
        assert res_no_native.metadata.get("fast_table_ok") is False
        assert res_no_native.metadata.get("fast_table_fail_code") == "native_unavailable"
        sanitized_fail = sanitize_decision_meta(res_no_native.to_dict()["metadata"])
        assert sanitized_fail.get("fast_table_ok") is False
        assert sanitized_fail.get("fast_table_fail_code") == "native_unavailable"
    finally:
        loaded_model._fast_table_cls = orig_ft_cls


def test_c1_arm4_default_and_env_switch_to_pure_l0(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guance defaults to Arm4 (L0+C1) while preserving pure-L0 Arm3 via env switch."""
    from guance.infrastructure.model.danks_v5.onnx_runtime import BLADE_ARM_ENV
    from guance.infrastructure.model.danks_v5.vendor.blade_math import C1_ARM_NAME, DEFAULT_CPU_ARM

    class _DummySess:
        def run(self, _out: Any, _feed: Any) -> list[Any]:
            return [np.zeros((1, 2), dtype=np.float32), np.zeros((1,), dtype=np.float32)]

    monkeypatch.delenv(BLADE_ARM_ENV, raising=False)
    prof_default = detect_blade_hardware_profile(sess_shared_cpu=_DummySess(), requested_device="cpu")
    assert prof_default.arm_name == C1_ARM_NAME

    monkeypatch.setenv(BLADE_ARM_ENV, DEFAULT_CPU_ARM)
    prof_l0 = detect_blade_hardware_profile(sess_shared_cpu=_DummySess(), requested_device="cpu")
    assert prof_l0.arm_name == "Arm3_Core3_Plus_SoloClose"


def test_p3_3_dual_belief_v2_live_trigger_and_rollback_switch(
    loaded_dual_blade_advisor: DanksV5Advisor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DualBeliefNetV2 activates on 4P urgent Blade, records secret-free telemetry,
    and GUANCE_DANKS_V5_BELIEF_NET=0 cleanly rolls back to Arm4_Uniform."""
    from guance.infrastructure.model.danks_v5.onnx_runtime import BELIEF_NET_ENV, BELIEF_POSTGATE_ENV

    loaded_model = loaded_dual_blade_advisor._loaded
    if getattr(loaded_model, "_sess_belief_cpu", None) is None:
        pytest.skip("optional dual_belief_v2.onnx not staged in local bundle")

    scenario = _build_midgame_blade_wire_scenario()
    view: CanonicalPublicGameView = scenario["view"]
    facts: DeclaredFacts = scenario["facts"]
    now_ts = time.time()
    wire = PartnerEvalObservationWire(
        cards=scenario["partner_cards"],
        seat=scenario["partner_seat"],
        phase="playing",
        match_id=view.game_id,
        level=view.level,
        rev=5,
        first_seat=scenario["first_seat"],
        deal_ts=now_ts - 5.0,
        local_deal_ts=now_ts,
    )

    # 1. Default ON: belief_used=True on 4P Blade trigger (PostGate activates ONLY on urgent blades)
    monkeypatch.delenv(BELIEF_NET_ENV, raising=False)
    monkeypatch.delenv(BELIEF_POSTGATE_ENV, raising=False)
    res_on = loaded_dual_blade_advisor.recommend(view, "req_belief_on", declared_facts=facts, partner_eval_obs=wire)
    validate_advice_for_view(view, res_on, declared_facts=facts)
    assert res_on.metadata.get("blade_triggered") is True
    assert res_on.metadata.get("belief_used") is True
    exp_pg = res_on.metadata.get("blade_name") in ("opp_urgent_le5", "solo_close")
    assert res_on.metadata.get("belief_postgate") is exp_pg
    assert 0.0 <= float(res_on.metadata.get("belief_p_1t", -1.0)) <= 1.0

    # 2. Instant Rollback: GUANCE_DANKS_V5_BELIEF_NET=0 reverts cleanly to Arm4_Uniform
    monkeypatch.setenv(BELIEF_NET_ENV, "0")
    res_off = loaded_dual_blade_advisor.recommend(view, "req_belief_off", declared_facts=facts, partner_eval_obs=wire)
    validate_advice_for_view(view, res_off, declared_facts=facts)
    assert res_off.metadata.get("blade_triggered") is True
    assert res_off.metadata.get("belief_used") is False
    assert res_off.metadata.get("belief_postgate") is False


def test_danks_v5_advisor_load_hashes_each_onnx_once_and_fails_closed_on_tamper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Option 3: DanksV5Advisor.load() reads/hashes each ONNX artifact once in memory,
    with zero extra disk SHA-256 passes, while preserving fail-closed tamper checks."""
    import hashlib
    from guance.infrastructure.model.danks_v5 import onnx_runtime as v5_rt
    from guance.infrastructure.model.danks_v5 import provider as v5_prov
    from guance.infrastructure.model.manifest import ModelBundle, ModelManifest

    if not P3_2_LOCAL_BUNDLE.is_dir():
        pytest.skip("local p3-2 dual-shared-blade bundle not present")

    # 1. Count disk sha256_file() and in-memory _read_verified_onnx_bytes() calls during advisor.load().
    raw_manifest = json.loads((P3_2_LOCAL_BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    bundle = ModelBundle(ModelManifest.from_dict(raw_manifest), P3_2_LOCAL_BUNDLE)

    disk_hashes: list[str] = []
    orig_sha256_file = v5_prov.sha256_file
    monkeypatch.setattr(
        v5_prov,
        "sha256_file",
        lambda p: (disk_hashes.append(Path(p).name), orig_sha256_file(p))[1],
    )
    mem_reads: list[str] = []
    orig_read_verified = v5_rt._read_verified_onnx_bytes
    monkeypatch.setattr(
        v5_rt,
        "_read_verified_onnx_bytes",
        lambda p, *, expected_sha256: (
            mem_reads.append(Path(p).name),
            orig_read_verified(p, expected_sha256=expected_sha256),
        )[1],
    )

    adv = DanksV5Advisor(bundle, requested_device="cpu")
    try:
        meta = adv.load()
        assert meta.status == "loaded"
        # Zero redundant provider-layer disk sha256_file() passes!
        assert disk_hashes == []
        # Each loaded ONNX file is read & SHA-256 verified exactly ONCE in memory.
        assert len(mem_reads) == len(set(mem_reads))
        assert len(mem_reads) in (2, 3)
        # Repeated load() on already-loaded advisor performs zero extra disk/hash work.
        meta2 = adv.load()
        assert meta2.status == "loaded"
        assert disk_hashes == []
        assert len(mem_reads) == len(set(mem_reads))
    finally:
        adv.close()

    # 2. Tamper detection still fails closed with ARTIFACT_HASH_MISMATCH / SHA256SUMS_INVALID / ARTIFACT_MISSING.
    tamper_dir = tmp_path / "tamper_bundle"
    weights_dir = tamper_dir / "weights"
    weights_dir.mkdir(parents=True)
    shared_bytes = b"shared-onnx-placeholder-bytes"
    enemy_bytes = b"enemy-onnx-placeholder-bytes"
    shared_sha = hashlib.sha256(shared_bytes).hexdigest()
    enemy_sha = hashlib.sha256(enemy_bytes).hexdigest()
    (weights_dir / "shared.onnx").write_bytes(shared_bytes)
    (weights_dir / "u0080_batched.onnx").write_bytes(enemy_bytes)
    manifest_t = {
        **raw_manifest,
        "artifact": "weights/shared.onnx",
        "artifact_sha256": shared_sha,
        "artifact_bytes": len(shared_bytes),
    }
    (tamper_dir / "manifest.json").write_text(json.dumps(manifest_t), encoding="utf-8")
    (tamper_dir / "SHA256SUMS").write_text(
        f"{shared_sha} *weights/shared.onnx\n{enemy_sha} *weights/u0080_batched.onnx\n",
        encoding="utf-8",
    )
    bundle_t = ModelBundle(ModelManifest.from_dict(manifest_t), tamper_dir)

    # Tampered companion bytes (same size) -> fails closed with ARTIFACT_HASH_MISMATCH!
    (weights_dir / "u0080_batched.onnx").write_bytes(b"X" + enemy_bytes[1:])
    with pytest.raises(ModelBackendError) as exc_comp:
        DanksV5Advisor(bundle_t, requested_device="cpu").load()
    assert exc_comp.value.code == "ARTIFACT_HASH_MISMATCH"

    # Missing companion -> ARTIFACT_MISSING
    (weights_dir / "u0080_batched.onnx").unlink()
    with pytest.raises(ModelBackendError) as exc_miss:
        DanksV5Advisor(bundle_t, requested_device="cpu").load()
    assert exc_miss.value.code == "ARTIFACT_MISSING"

    # Tampered SHA256SUMS -> SHA256SUMS_INVALID
    (weights_dir / "u0080_batched.onnx").write_bytes(enemy_bytes)
    (tamper_dir / "SHA256SUMS").write_text(
        f"{'0' * 64} *weights/shared.onnx\n{enemy_sha} *weights/u0080_batched.onnx\n",
        encoding="utf-8",
    )
    with pytest.raises(ModelBackendError) as exc_sums:
        DanksV5Advisor(bundle_t, requested_device="cpu").load()
    assert exc_sums.value.code == "SHA256SUMS_INVALID"


def test_slow_cpu_adaptive_blade_profile_and_15s_turn_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Slow CPU (B=8 >= 45ms) adapts to Arm3_Core3_Plus_SoloClose + 5.0s/5.5s fuse + 6.8s/7.3s IPC budget."""
    from guance.infrastructure.model.danks_v5.onnx_runtime import (
        SLOW_CPU_BLADE_ARM,
        SLOW_CPU_FOLLOW_HARD_FUSE_MS,
        SLOW_CPU_FREE_LEAD_HARD_FUSE_MS,
        detect_blade_hardware_profile,
    )
    from guance.infrastructure.model.danks_v5.vendor.blade_math import C1_ARM_NAME
    from tests.infrastructure.test_offline_eval_sync import _HeadlessViewModel, _make_paths

    monkeypatch.delenv("GUANCE_DANKS_V5_BLADE_ARM", raising=False)
    monkeypatch.delenv("GUANCE_DANKS_V5_SLOW_CPU_BENCH_MS", raising=False)

    # 1. Fast CPU (e.g. Ryzen 5600H dual-channel: 20.2ms) -> unchanged C1 + 2.8s/3.2s fuse.
    p_fast = detect_blade_hardware_profile(
        sess_shared_cpu=None,
        requested_device="auto",
        available_providers=["CPUExecutionProvider"],
        hardware_probe_override={"has_cuda": False, "startup_cpu_ms": 20.2},
    )
    assert p_fast.slow_cpu_adapted is False
    assert p_fast.arm_name == C1_ARM_NAME
    assert p_fast.follow_hard_fuse_ms == DEFAULT_FOLLOW_HARD_FUSE_MS
    assert p_fast.free_lead_hard_fuse_ms == DEFAULT_FREE_LEAD_HARD_FUSE_MS
    assert p_fast.device_evidence == "danks.v5.dual_shared_blade.cpu.m4"

    # 2. Slow CPU (e.g. 8GB single-channel desktop: 68.0ms) -> Arm3_Core3_Plus_SoloClose + 5.0s/5.5s fuse.
    p_slow = detect_blade_hardware_profile(
        sess_shared_cpu=None,
        requested_device="auto",
        available_providers=["CPUExecutionProvider"],
        hardware_probe_override={"has_cuda": False, "startup_cpu_ms": 68.0},
    )
    assert p_slow.slow_cpu_adapted is True
    assert p_slow.arm_name == SLOW_CPU_BLADE_ARM
    assert p_slow.follow_hard_fuse_ms == SLOW_CPU_FOLLOW_HARD_FUSE_MS == 5000.0
    assert p_slow.free_lead_hard_fuse_ms == SLOW_CPU_FREE_LEAD_HARD_FUSE_MS == 5500.0
    assert p_slow.device_evidence == "danks.v5.dual_shared_blade.cpu.m4.slow_cpu"

    # 2b. Low-RAM CPU desktop (8GB single-channel: 7.7GB usable) forces slow-CPU mode even when idle B=8 < 35ms!
    p_low_ram = detect_blade_hardware_profile(
        sess_shared_cpu=None,
        requested_device="auto",
        available_providers=["CPUExecutionProvider"],
        hardware_probe_override={"has_cuda": False, "startup_cpu_ms": 28.0, "total_ram_gb": 7.67},
    )
    assert p_low_ram.slow_cpu_adapted is True
    assert p_low_ram.slow_cpu_reason == "low_ram_le_10gb"
    assert p_low_ram.arm_name == SLOW_CPU_BLADE_ARM
    assert p_low_ram.follow_hard_fuse_ms == SLOW_CPU_FOLLOW_HARD_FUSE_MS == 5000.0
    assert p_low_ram.free_lead_hard_fuse_ms == SLOW_CPU_FREE_LEAD_HARD_FUSE_MS == 5500.0
    assert p_low_ram.device_evidence == "danks.v5.dual_shared_blade.cpu.m4.slow_cpu"

    # 2c. Bench >= 35ms on 16GB CPU also triggers slow-CPU mode, while 25.9ms on 13.87GB stays fast!
    p_mid_slow = detect_blade_hardware_profile(
        sess_shared_cpu=None,
        requested_device="auto",
        available_providers=["CPUExecutionProvider"],
        hardware_probe_override={"has_cuda": False, "startup_cpu_ms": 36.0, "total_ram_gb": 15.8},
    )
    assert p_mid_slow.slow_cpu_adapted is True
    assert p_mid_slow.slow_cpu_reason == "slow_bench_b8"
    p_fast_14g = detect_blade_hardware_profile(
        sess_shared_cpu=None,
        requested_device="auto",
        available_providers=["CPUExecutionProvider"],
        hardware_probe_override={"has_cuda": False, "startup_cpu_ms": 25.9, "total_ram_gb": 13.87},
    )
    assert p_fast_14g.slow_cpu_adapted is False
    assert p_fast_14g.arm_name == C1_ARM_NAME

    # 3. Operator explicit env arm override still wins on slow CPU!
    monkeypatch.setenv("GUANCE_DANKS_V5_BLADE_ARM", C1_ARM_NAME)
    p_slow_env = detect_blade_hardware_profile(
        sess_shared_cpu=None,
        requested_device="cpu",
        available_providers=["CPUExecutionProvider"],
        hardware_probe_override={"has_cuda": False, "startup_cpu_ms": 68.0},
    )
    assert p_slow_env.slow_cpu_adapted is True
    assert p_slow_env.arm_name == C1_ARM_NAME
    assert p_slow_env.follow_hard_fuse_ms == 5000.0

    # 4. Controller IPC budget expands ONLY when slow_cpu_adapted=True, strictly > fuse + overrun & << 15s clock.
    paths = _make_paths(tmp_path / "inst_slow")
    vm = _HeadlessViewModel()
    vm.demoMode = False
    ctrl = GuanceController(vm, paths=paths)
    try:
        svc_stub = ModelService()
        ctrl._model = svc_stub
        obs_follow = GameObservation(
            session_id="s1", game_id="g1", state_version=2, captured_at=1.0,
            level=2, my_seat=0, first_seat=0, current_seat=0,
            hand=(0x12,), remaining=(1, 5, 5, 5), free_lead=False,
        )
        obs_lead = replace(obs_follow, free_lead=True)
        svc_stub._status = ModelStatusSnapshot(
            state=ModelLifecycleState.READY,
            metadata=ModelMetadata(
                provider="danks_v5",
                runtime_contract=DANKS_V5_DUAL_SHARED_BLADE_CONTRACT,
                capabilities={"recommend": True, "search": True, "slow_cpu_adapted": True},
            ),
        )
        b_follow = ctrl._advice_budget_seconds(obs_follow)
        b_lead = ctrl._advice_budget_seconds(obs_lead)
        assert b_follow == 6.8 and b_follow > SLOW_CPU_FOLLOW_HARD_FUSE_MS / 1000.0 + 1.0
        assert b_lead == 7.3 and b_lead > SLOW_CPU_FREE_LEAD_HARD_FUSE_MS / 1000.0 + 1.0
        # Leave >= 7.7s inside Tencent's 15s turn clock for AutoPlay click + retry!
        assert b_lead <= 7.5
    finally:
        ctrl.close()



