"""Comprehensive NewRet-v2 & Standard B1 parity, security, cache, and boundary tests.

Covers the core anti-bug verification locks for the DanKS V3 NewRet-v2 upgrade:
1. Lock 1: >=60-hand 3-way (B1 Native vs PurePy) and upstream DanKS parity on
   both ``phase2_v3_s1_u000331.pt`` and ``top10_selector_v3_online.pt``.
2. Lock 2: Isolated-subprocess B1 native loader security & fault injection
   (missing / tampered / forced / disabled / invalid-mode / ABI guard) plus
   real ``InferenceClient`` worker subprocess verification from an empty CWD.
3. Lock 3: Adversarial C++ boundary fuzzing (sizes 1..27, 0..2 wilds, FourKings,
   8-bombs, A2345/TJQKA wild SFs, all 13 levels x 4 seats) plus end-to-end
   1-wild StraightFlush -> ``DanksV3Advisor`` -> ``validate_advice_for_view`` ->
   ``AutoPlayEngine`` closed-loop verification.
4. Lock 4: 150-turn persistent stateful engine vs cold fresh engine invariance
   across level changes and ``RJ=0/1/2`` transitions (zero cache pollution).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
from typing import Any

import pytest
import torch

from guance.application.autoplay import AutoPlayEngine, TurnContext
from guance.contracts import (
    CanonicalPublicGameView,
    CurrentWinningDeclarationFact,
    DeclaredFacts,
    PublicRecommendationRequestV2,
    RequestIdentity,
    validate_advice_for_view,
)
from guance.infrastructure.model.client import InferenceClient
from guance.infrastructure.model.danks_v3 import native_loader, optimizations
from guance.infrastructure.model.danks_v3.core import (
    RecommendationEngine,
    normalize_engine_rows,
)
from guance.infrastructure.model.danks_v3.loader import load_selector
from guance.infrastructure.model.danks_v3.provider import DanksV3Advisor, build_bundle
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval import (
    StructuralCandidateRanker,
    build_context,
    native_actor_core,
    native_cover,
)
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.action_generator import (
    ActionGenerator,
)
from guance.infrastructure.model.danks_v3.vendor.danks.retrieval.partitioner import (
    FullSearchPartitioner,
)
from guance.infrastructure.model.manifest import ModelBundle, load_bundle
from guance.public_state_contract import PublicDeclaration

ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "tests/fixtures/danks_v3"
SAMPLES_PATH = PHASE1 / "samples_32.json"
BASELINE_PATH = PHASE1 / "baseline_opening_seed_20261120.json"

ONLINE_CKPT = Path(
    os.environ.get(
        "GUANCE_DANKS_CHECKPOINT",
        str(ROOT / "data/models/catalog/danks-v3-top10-v1/weights/top10_selector_v3_online.pt"),
    )
)
if not ONLINE_CKPT.is_file():
    ONLINE_CKPT = Path(r"E:\Downloads\top10_selector_v3_online.pt")

U000331_BUNDLE_DIR = ROOT / "data/models/catalog/danks-v3-phase2-v3-s1-u000331"
U000331_CKPT = U000331_BUNDLE_DIR / "weights/phase2_v3_s1_u000331.pt"
UPSTREAM_DANKS_V3 = Path(r"D:\project\DanKS\versions\v3")

_DECK = [
    f"{s}{r}"
    for _ in range(2)
    for s in ("S", "H", "C", "D")
    for r in ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
] + ["BJ", "BJ", "RJ", "RJ"]

_LEVELS = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")


def _native_staged() -> bool:
    native_dir = ROOT / "runtime/local/danks_native"
    return (
        (native_dir / "danks_cover.cp312-win_amd64.pyd").is_file()
        and (native_dir / "danks_actor_core.cp312-win_amd64.pyd").is_file()
    )


def _facts_for_sample(row: dict[str, Any]) -> DeclaredFacts:
    obs = row["observation"]
    cf = row.get("current_winning_declaration_fact") or {}
    if not obs["free_lead"] and cf.get("status") == "known":
        decl = CurrentWinningDeclarationFact(
            status="known",
            declaration=PublicDeclaration.from_dict(cf["declaration"]),
        )
    else:
        decl = CurrentWinningDeclarationFact(status="absent")
    return DeclaredFacts(
        schema="Guandan.DeclaredFacts.v2",
        current_winning_declaration=decl,
        history_origin="synthetic_normal_entry",
        public_history_complete="known",
        history_complete_value=True,
        transport_contiguous="known",
        transport_value=True,
    )


def _run_probe_subprocess(env_overrides: dict[str, str | None], code: str, *, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    for key, value in env_overrides.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return subprocess.run(
        [sys.executable, "-I", "-B", "-c", code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


# ---------------------------------------------------------------------------
# Lock 2A: B1 Native Loader Security & Fault Injection (Fresh Subprocesses)
# ---------------------------------------------------------------------------


def test_b1_loader_security_and_fault_injection_subprocesses(tmp_path: Path):
    """Verify every B1 security & fallback invariant in isolated child processes
    so Windows LoadLibrary locks never contaminate sibling test cases."""
    empty_dir = tmp_path / "empty_native"
    empty_dir.mkdir()
    work_cwd = tmp_path / "empty_cwd"
    work_cwd.mkdir()

    probe_status = (
        "import json, sys; sys.path.insert(0, r'" + str(ROOT / "src") + "'); "
        "from guance.infrastructure.model.danks_v3 import native_loader; "
        "from guance.infrastructure.model.danks_v3.vendor.danks.retrieval import native_cover, native_actor_core; "
        "backend = native_loader.ensure_native_ready(); "
        "st = native_loader.native_status(); "
        "print(json.dumps({'backend': backend, 'reason': st['reason'], 'cover': native_cover.available(), 'actor': native_actor_core.available()}))"
    )
    probe_error = (
        "import json, sys\n"
        f"sys.path.insert(0, r'{ROOT / 'src'}')\n"
        "from guance.infrastructure.model.danks_v3 import native_loader\n"
        "try:\n"
        "    native_loader.ensure_native_ready()\n"
        "    print(json.dumps({'raised': False}))\n"
        "except native_loader.DanksV3NativeError as exc:\n"
        "    print(json.dumps({'raised': True, 'code': exc.code}))\n"
    )

    # 1. Missing binaries + auto -> clean fallback to pure Python
    res = _run_probe_subprocess(
        {"GUANCE_DANKS_NATIVE": "auto", "GUANCE_DANKS_NATIVE_DIR": str(empty_dir)},
        probe_status,
        cwd=work_cwd,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload["backend"] == "python"
    assert payload["cover"] is False and payload["actor"] is False

    # 2. Missing binaries + forced 1 -> fail-closed NATIVE_BINARY_MISSING
    res = _run_probe_subprocess(
        {"GUANCE_DANKS_NATIVE": "1", "GUANCE_DANKS_NATIVE_DIR": str(empty_dir)},
        probe_error,
        cwd=work_cwd,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload == {"raised": True, "code": "NATIVE_BINARY_MISSING"}

    # 3. Invalid mode -> fail-closed NATIVE_MODE_INVALID
    res = _run_probe_subprocess(
        {"GUANCE_DANKS_NATIVE": "bogus_mode", "GUANCE_DANKS_NATIVE_DIR": str(empty_dir)},
        probe_error,
        cwd=work_cwd,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout.strip().splitlines()[-1])
    assert payload == {"raised": True, "code": "NATIVE_MODE_INVALID"}

    # 4. ABI guard (simulated Linux) -> auto falls back, 1 fails closed
    abi_probe = (
        "import json, sys; sys.path.insert(0, r'" + str(ROOT / "src") + "'); "
        "sys.platform = 'linux'; "
        "from guance.infrastructure.model.danks_v3 import native_loader; "
        "backend = native_loader.ensure_native_ready(); "
        "st = native_loader.native_status(); "
        "print(json.dumps({'backend': backend, 'reason': st['reason']}))"
    )
    res = _run_probe_subprocess({"GUANCE_DANKS_NATIVE": "auto"}, abi_probe, cwd=work_cwd)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout.strip().splitlines()[-1]) == {
        "backend": "python",
        "reason": "NATIVE_ABI_UNSUPPORTED",
    }

    abi_err_probe = (
        "import json, sys\n"
        f"sys.path.insert(0, r'{ROOT / 'src'}')\n"
        "sys.platform = 'linux'\n"
        "from guance.infrastructure.model.danks_v3 import native_loader\n"
        "try:\n"
        "    native_loader.ensure_native_ready()\n"
        "except native_loader.DanksV3NativeError as exc:\n"
        "    print(json.dumps({'code': exc.code}))\n"
    )
    res = _run_probe_subprocess({"GUANCE_DANKS_NATIVE": "1"}, abi_err_probe, cwd=work_cwd)
    assert res.returncode == 0, res.stderr
    assert json.loads(res.stdout.strip().splitlines()[-1]) == {"code": "NATIVE_ABI_UNSUPPORTED"}

    # 5 & 6. Tampered 1-byte .pyd (requires staged local .pyd to clone and flip 1 byte)
    if _native_staged():
        tampered_dir = tmp_path / "tampered_native"
        tampered_dir.mkdir()
        src_dir = ROOT / "runtime/local/danks_native"
        for fname in ("danks_cover.cp312-win_amd64.pyd", "danks_actor_core.cp312-win_amd64.pyd"):
            shutil.copy2(src_dir / fname, tampered_dir / fname)
        # Flip 1 byte in danks_cover while keeping danks_actor_core valid -> atomic pair rejection!
        cover_path = tampered_dir / "danks_cover.cp312-win_amd64.pyd"
        data = bytearray(cover_path.read_bytes())
        data[-1] ^= 0xFF
        cover_path.write_bytes(bytes(data))

        # 5a. auto -> rejects BOTH atomically (no half-native state)
        res = _run_probe_subprocess(
            {"GUANCE_DANKS_NATIVE": "auto", "GUANCE_DANKS_NATIVE_DIR": str(tampered_dir)},
            probe_status,
            cwd=work_cwd,
        )
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout.strip().splitlines()[-1])
        assert payload["backend"] == "python"
        assert payload["cover"] is False and payload["actor"] is False

        # 5b. forced 1 -> fail-closed hash mismatch
        res = _run_probe_subprocess(
            {"GUANCE_DANKS_NATIVE": "1", "GUANCE_DANKS_NATIVE_DIR": str(tampered_dir)},
            probe_error,
            cwd=work_cwd,
        )
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout.strip().splitlines()[-1])
        assert payload == {"raised": True, "code": "NATIVE_BINARY_HASH_MISMATCH"}

        # 6. Forced disable 0 with valid binaries -> stays pure Python
        res = _run_probe_subprocess(
            {"GUANCE_DANKS_NATIVE": "0", "GUANCE_DANKS_NATIVE_DIR": str(src_dir)},
            probe_status,
            cwd=work_cwd,
        )
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout.strip().splitlines()[-1])
        assert payload["backend"] == "python"
        assert payload["cover"] is False and payload["actor"] is False


# ---------------------------------------------------------------------------
# Lock 2B: Real Production Worker Subprocess from Empty CWD (Native vs Python)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not U000331_CKPT.is_file() or not SAMPLES_PATH.is_file() or not _native_staged(),
    reason="u000331 bundle, samples_32.json, or staged local native binaries missing",
)
def test_real_worker_subprocess_empty_cwd_native_and_python_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Launch the real production InferenceClient worker from an empty CWD
    under both GUANCE_DANKS_NATIVE=1 and GUANCE_DANKS_NATIVE=0 and verify
    device_evidence, zero error, and identical recommendations."""
    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))["samples"]
    sample = next(row for row in samples if row["sample_id"] == "danks-p1-wild-03")
    view = CanonicalPublicGameView.from_dict(sample["observation"])
    facts = _facts_for_sample(sample)

    empty_cwd = tmp_path / "isolated_cwd"
    empty_cwd.mkdir()
    monkeypatch.chdir(empty_cwd)

    outputs: dict[str, tuple[str, list[tuple[str, tuple[int, ...], float]]]] = {}
    for mode, expected_evidence in (("1", "danks.v3.cpu.native"), ("0", "danks.v3.cpu.python")):
        monkeypatch.setenv("GUANCE_DANKS_NATIVE", mode)
        received: list = []
        statuses: list[dict] = []
        done = threading.Event()
        client = InferenceClient(
            str(U000331_BUNDLE_DIR),
            on_result=lambda r: (received.append(r), done.set()),
            on_status=statuses.append,
            timeout_seconds=30.0,
            threads=1,
            requested_device="cpu",
        )
        try:
            req = PublicRecommendationRequestV2(
                RequestIdentity(f"b1-worker-{mode}", view.session_id, view.game_id, view.state_version),
                view,
                facts,
            )
            assert client.submit(req)
            assert done.wait(90.0), f"worker timed out in mode={mode}"
            result = received[-1]
            assert result.status == "ready"
            validate_advice_for_view(view, result, declared_facts=facts)
            ready = [s for s in statuses if s.get("model_status") == "ready"]
            assert ready
            evidence = ready[-1]["metadata"]["device_evidence"]
            assert evidence == expected_evidence
            outputs[mode] = (
                evidence,
                [(c.kind, tuple(c.cards), round(c.score, 5)) for c in result.candidates],
            )
        finally:
            client.close()

    assert outputs["1"][1] == outputs["0"][1]


# ---------------------------------------------------------------------------
# Lock 1: >=60-Hand 3-Way (Native vs PurePy) & Upstream DanKS Parity
# ---------------------------------------------------------------------------


def _build_adversarial_22_hands() -> list[tuple[str, list[str], str]]:
    cases: list[tuple[str, list[str], str]] = [
        ("heart_sf_1w", ["H2", "H3", "H4", "H5", "H6", "H7", "S7", "C7", "D7", "D9", "D9", "C9", "S9", "SJ", "SQ", "SK"], "2"),
        ("heart_sf_2w", ["H2", "H2", "H3", "H4", "H5", "H6", "S8", "C8", "D8", "H8", "ST", "CT", "DT", "SJ", "SQ", "SK"], "2"),
        ("spade_sf_overlap", ["H2", "S3", "S4", "S5", "S6", "S7", "C4", "D4", "H4", "S9", "C9", "D9", "H9", "SJ", "SQ", "SK"], "2"),
        ("sf_level5_wild", ["H5", "H3", "H4", "H6", "H7", "S5", "S6", "S7", "S8", "S9", "CT", "DT", "HT", "ST", "CJ", "DJ"], "5"),
        ("wild_sf_finish_a2345", ["H9", "SA", "S2", "S3", "S5"], "9"),
        ("wild_sf_finish_tjqka", ["H2", "CT", "CJ", "CQ", "CA"], "2"),
    ]
    for i in range(16):
        rng = random.Random(20261204 + i)
        cur_rank = rng.choice(["2", "5", "9", "K", "A"])
        wild = "H" + cur_rank
        pool = [c for c in _DECK if c != wild]
        n_wild = rng.choice([0, 1, 2])
        size = rng.choice([6, 10, 12, 14, 15, 16, 17, 18, 19, 20])
        hand = [wild] * n_wild + rng.sample(pool, size - n_wild)
        cases.append((f"rand_mid_{size}_w{n_wild}_{i}", hand, cur_rank))
    return cases


@pytest.mark.skipif(
    not U000331_CKPT.is_file() or not SAMPLES_PATH.is_file() or not _native_staged(),
    reason="u000331 checkpoint, samples_32.json, or staged native binaries missing",
)
def test_60_hands_native_vs_purepy_and_upstream_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify 100% Top-10, retrieval score, feature_sha256, logit, and selected
    action parity across 60+ hands (38 frozen + 22 wild-SF/bomb/midgame hands)
    between B1 Native and PurePy on u000331.pt (and online.pt when present),
    plus direct alignment with upstream D:\\project\\DanKS NewRet-v2."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # Part A: 38 frozen samples through full DanksV3Advisor on u000331.pt
        samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))["samples"]
        u331_bundle = load_bundle(U000331_BUNDLE_DIR)

        def run_38(mode: str, bundle: ModelBundle) -> dict[str, list[tuple[str, tuple[int, ...], float]]]:
            monkeypatch.setenv("GUANCE_DANKS_NATIVE", mode)
            monkeypatch.setenv(optimizations.PARALLEL_ENV, "1" if mode == "0" else "0")
            native_loader.reset_loader_cache()
            optimizations.shutdown_parallel_partitions()
            advisor = DanksV3Advisor(bundle, requested_device="cpu")
            advisor.load()
            out = {}
            try:
                for row in samples:
                    view = CanonicalPublicGameView.from_dict(row["observation"])
                    facts = _facts_for_sample(row)
                    res = advisor.recommend(view, row["sample_id"], declared_facts=facts)
                    validate_advice_for_view(view, res, declared_facts=facts)
                    out[row["sample_id"]] = [
                        (c.kind, tuple(c.cards), round(c.score, 5)) for c in res.candidates
                    ]
            finally:
                advisor.close()
            return out

        u331_nat = run_38("1", u331_bundle)
        u331_py = run_38("0", u331_bundle)
        assert u331_nat == u331_py

        if ONLINE_CKPT.is_file():
            online_bundle = build_bundle(ONLINE_CKPT, tmp_path / "online-bundle")
            assert run_38("1", online_bundle) == run_38("0", online_bundle)

        # Part B: 22 wild-SF / bomb / midgame hands (total 60 hands) through RecommendationEngine
        loaded_u331 = load_selector(
            U000331_CKPT, expected_sha256=u331_bundle.manifest.artifact_sha256
        )
        extra_cases = _build_adversarial_22_hands()
        gen = ActionGenerator()
        monkeypatch.setenv("GUANCE_DANKS_VOTE_SPLIT_GUARD", "0")

        guance_nat_sigs: dict[str, Any] = {}
        for name, hand, cur_rank in extra_cases:
            ctx_dict = {
                "my_seat": 0,
                "curRank": cur_rank,
                "current_kind": "Lead",
                "known_hand_cards": {"0": hand},
                "public_counts": [len(hand), 15, 15, 15],
                "history": [],
                "played_cards": [],
            }
            rctx = build_context(ctx_dict)
            legal = list(gen.generate(hand, rctx))

            monkeypatch.setenv("GUANCE_DANKS_NATIVE", "1")
            native_loader.reset_loader_cache()
            rec_nat = RecommendationEngine(loaded_u331).recommend(hand, ctx_dict, legal)

            monkeypatch.setenv("GUANCE_DANKS_NATIVE", "0")
            monkeypatch.setenv(optimizations.PARALLEL_ENV, "0")
            native_loader.reset_loader_cache()
            rec_py = RecommendationEngine(loaded_u331).recommend(hand, ctx_dict, legal)

            top_nat = [(c.kind, c.rank, tuple(c.cards), round(c.retrieval_score, 9)) for c in rec_nat.top10]
            top_py = [(c.kind, c.rank, tuple(c.cards), round(c.retrieval_score, 9)) for c in rec_py.top10]
            assert top_nat == top_py, f"Top-10 mismatch on {name}"
            assert rec_nat.feature_sha256 == rec_py.feature_sha256, f"feature hash mismatch on {name}"
            assert max(abs(a - b) for a, b in zip(rec_nat.logits, rec_py.logits)) <= 1e-5
            assert (rec_nat.selected.kind, rec_nat.selected.rank, tuple(rec_nat.selected.cards)) == (
                rec_py.selected.kind, rec_py.selected.rank, tuple(rec_py.selected.cards)
            )
            guance_nat_sigs[name] = {
                "top10": top_nat,
                "selected": (rec_nat.selected.kind, rec_nat.selected.rank, tuple(rec_nat.selected.cards)),
                "feature_sha256": list(rec_nat.feature_sha256),
            }

        # Part C: Direct alignment against upstream D:\project\DanKS\versions\v3 when present
        if UPSTREAM_DANKS_V3.is_dir():
            payload_file = tmp_path / "upstream_cases.json"
            payload_file.write_text(
                json.dumps(
                    {
                        "cases": [
                            {"name": name, "hand": hand, "cur_rank": cur_rank}
                            for name, hand, cur_rank in extra_cases
                        ],
                        "ckpt": str(U000331_CKPT),
                    }
                ),
                encoding="utf-8",
            )
            upstream_script = (
                "import hashlib, json, os, sys\n"
                f"sys.path.insert(0, r'{UPSTREAM_DANKS_V3}')\n"
                "os.environ['DANKS_NATIVE_SMALL_HAND_BATCH'] = '0'\n"
                "os.environ['DANKS_NATIVE_ID_POSTPROCESS'] = '0'\n"
                "import numpy as np, torch\n"
                "torch.set_num_threads(1)\n"
                "from DanKS.retrieval.action_generator import ActionGenerator\n"
                "from DanKS.retrieval.context import build_context\n"
                "from DanKS.retrieval.ranker import StructuralCandidateRanker\n"
                "from DanKS.training.featurizer import featurize_topk, history_features\n"
                "from DanKS.training.model import build_selector_from_checkpoint\n"
                f"cfg = json.loads(open(r'{payload_file}', encoding='utf-8').read())\n"
                "ckpt = torch.load(cfg['ckpt'], map_location='cpu', weights_only=False)\n"
                "model = build_selector_from_checkpoint(ckpt)\n"
                "model.eval()\n"
                "gen = ActionGenerator()\n"
                "out = {}\n"
                "for row in cfg['cases']:\n"
                "    hand = row['hand']; cr = row['cur_rank']\n"
                "    ctx_d = {'my_seat': 0, 'curRank': cr, 'current_kind': 'Lead', 'known_hand_cards': {'0': hand}, 'public_counts': [len(hand), 15, 15, 15], 'history': [], 'played_cards': []}\n"
                "    rctx = build_context(ctx_d)\n"
                "    legal = list(gen.generate(hand, rctx))\n"
                "    ranked = StructuralCandidateRanker().rank(hand, legal, rctx, top_k=10)\n"
                "    st, cands, mask = featurize_topk(hand, rctx, ranked, top_k=10)\n"
                "    hist = history_features((), my_seat=0)\n"
                "    hashes = [hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() for a in (st, cands, mask, hist)]\n"
                "    with torch.inference_mode():\n"
                "        logits = model.policy_forward(torch.from_numpy(st).unsqueeze(0), torch.from_numpy(cands).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0), torch.from_numpy(hist).unsqueeze(0))[0].detach().cpu().numpy()\n"
                "    masked = np.where(mask > 0.5, logits, -1e9)\n"
                "    best = ranked[int(np.argmax(masked))].action\n"
                "    out[row['name']] = {\n"
                "        'top10': [[c.action.kind, c.action.rank, list(c.action.cards), round(float(c.score), 9)] for c in ranked],\n"
                "        'selected': [best.kind, best.rank, list(best.cards)],\n"
                "        'feature_sha256': hashes,\n"
                "    }\n"
                "print(json.dumps(out))\n"
            )
            proc = subprocess.run(
                [sys.executable, "-B", "-c", upstream_script],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            assert proc.returncode == 0, f"upstream DanKS probe failed: {proc.stderr}"
            upstream_out = json.loads(proc.stdout.strip().splitlines()[-1])
            for name, expected in guance_nat_sigs.items():
                got = upstream_out[name]
                got_top = [(r[0], r[1], tuple(r[2]), r[3]) for r in got["top10"]]
                got_sel = (got["selected"][0], got["selected"][1], tuple(got["selected"][2]))
                assert expected["top10"] == got_top, f"Upstream Top-10 mismatch on {name}"
                assert expected["selected"] == got_sel, f"Upstream selected mismatch on {name}"
                assert expected["feature_sha256"] == got["feature_sha256"], f"Upstream feature hash mismatch on {name}"
    finally:
        torch.set_num_threads(prev_threads)
        optimizations.shutdown_parallel_partitions()
        native_loader.reset_loader_cache()


# ---------------------------------------------------------------------------
# Lock 3: Adversarial C++ Boundary Fuzzing + Wild-SF AutoPlay Closed Loop
# ---------------------------------------------------------------------------


def test_cpp_boundary_fuzzing_native_vs_purepy(monkeypatch: pytest.MonkeyPatch):
    """Fuzz boundary hand sizes (1..27), wild counts (0..2), FourKings, 8-bombs,
    A2345/TJQKA wild SFs, all 13 levels x 4 seats, Lead & Follow."""
    if not _native_staged():
        pytest.skip("staged local native binaries missing")

    fuzz_cases: list[tuple[str, list[str], dict[str, Any]]] = [
        ("size1_single", ["RJ"], {"my_seat": 0, "curRank": "2", "current_kind": "Lead", "public_counts": [1, 10, 10, 10]}),
        ("size2_pair", ["BJ", "BJ"], {"my_seat": 1, "curRank": "7", "current_kind": "Lead", "public_counts": [10, 2, 10, 10]}),
        ("size4_four_kings", ["BJ", "BJ", "RJ", "RJ"], {"my_seat": 2, "curRank": "A", "current_kind": "Single", "current_rank": "RJ", "current_size": 1, "last_player": 1, "public_counts": [10, 5, 4, 10]}),
        ("size5_a2345_wild_sf", ["H9", "DA", "D2", "D3", "D5"], {"my_seat": 3, "curRank": "9", "current_kind": "Lead", "public_counts": [10, 10, 10, 5]}),
        ("size5_tjqka_wild_sf", ["H2", "ST", "SJ", "SQ", "SA"], {"my_seat": 0, "curRank": "2", "current_kind": "Bomb", "current_rank": "K", "current_size": 5, "last_player": 3, "public_counts": [5, 10, 10, 8]}),
        ("size8_eight_bomb", ["S8", "S8", "H8", "H8", "C8", "C8", "D8", "D8"], {"my_seat": 1, "curRank": "3", "current_kind": "Lead", "public_counts": [10, 8, 10, 10]}),
        ("size11_overlap_wild", ["H4", "S3", "S4", "S5", "S6", "C4", "D4", "H4", "S9", "C9", "D9"], {"my_seat": 2, "curRank": "4", "current_kind": "Lead", "public_counts": [10, 10, 11, 10]}),
        ("size12_boundary", ["H6", "S3", "S4", "S5", "S6", "S7", "C5", "D5", "H5", "C9", "D9", "SK"], {"my_seat": 3, "curRank": "6", "current_kind": "Lead", "public_counts": [10, 10, 10, 12]}),
        ("size18_boundary", ["HT", "S3", "S4", "S5", "S6", "S7", "C4", "D4", "H4", "C8", "D8", "H8", "S8", "CJ", "DJ", "CQ", "DQ", "SA"], {"my_seat": 0, "curRank": "T", "current_kind": "Lead", "public_counts": [18, 12, 12, 12]}),
        ("size19_boundary", ["HJ", "S3", "S4", "S5", "S6", "S7", "C4", "D4", "H4", "C8", "D8", "H8", "S8", "CT", "DT", "CQ", "DQ", "SK", "SA"], {"my_seat": 1, "curRank": "J", "current_kind": "Lead", "public_counts": [12, 19, 12, 12]}),
        ("size26_boundary", ["HQ", "S3", "S4", "S5", "S6", "S7", "C3", "D3", "C5", "D5", "H5", "C7", "D7", "S8", "C8", "D8", "H8", "S9", "C9", "DT", "HT", "SJ", "CJ", "DK", "HK", "BJ"], {"my_seat": 2, "curRank": "Q", "current_kind": "Pair", "current_rank": "6", "current_size": 2, "last_player": 1, "public_counts": [20, 20, 26, 20]}),
    ]
    # Add all 13 levels x rotating seats with 0/1/2 wildcards
    for idx, lvl in enumerate(_LEVELS):
        rng = random.Random(9001 + idx)
        wild = f"H{lvl}"
        n_wild = idx % 3
        size = (11, 12, 17, 18, 19, 22, 27)[idx % 7]
        pool = [c for c in _DECK if c != wild]
        hand = [wild] * n_wild + rng.sample(pool, size - n_wild)
        seat = idx % 4
        counts = [15, 15, 15, 15]
        counts[seat] = len(hand)
        # Alternate Lead and Follow (Pair 3) to keep 27-card follow fast & cover both paths
        if size >= 22:
            ctx_d = {
                "my_seat": seat,
                "curRank": lvl,
                "current_kind": "Pair",
                "current_rank": "3",
                "current_size": 2,
                "last_player": (seat + 3) % 4,
                "public_counts": counts,
            }
        else:
            ctx_d = {
                "my_seat": seat,
                "curRank": lvl,
                "current_kind": "Lead",
                "public_counts": counts,
            }
        fuzz_cases.append((f"lvl_{lvl}_s{seat}_n{size}_w{n_wild}", hand, ctx_d))

    gen = ActionGenerator()
    for name, hand, ctx_d in fuzz_cases:
        ctx_d = dict(ctx_d, known_hand_cards={str(ctx_d["my_seat"]): hand})
        rctx = build_context(ctx_d)
        legal = list(gen.generate(hand, rctx))
        if not legal:
            continue

        monkeypatch.setenv("GUANCE_DANKS_NATIVE", "1")
        native_loader.reset_loader_cache()
        r_nat = StructuralCandidateRanker(partitioner=FullSearchPartitioner())
        optimizations.install_parallel_partitions(r_nat)
        c_nat = r_nat.rank(hand, legal, rctx, top_k=10)

        monkeypatch.setenv("GUANCE_DANKS_NATIVE", "0")
        monkeypatch.setenv(optimizations.PARALLEL_ENV, "0")
        native_loader.reset_loader_cache()
        r_py = StructuralCandidateRanker(partitioner=FullSearchPartitioner())
        optimizations.install_parallel_partitions(r_py)
        c_py = r_py.rank(hand, legal, rctx, top_k=10)

        assert c_nat and all(math.isfinite(c.score) for c in c_nat), f"non-finite score on {name}"
        sig_nat = [(c.action.kind, c.action.rank, tuple(c.action.cards), round(c.score, 9)) for c in c_nat]
        sig_py = [(c.action.kind, c.action.rank, tuple(c.action.cards), round(c.score, 9)) for c in c_py]
        assert sig_nat == sig_py, f"Fuzz mismatch on {name}"


@pytest.mark.skipif(
    not U000331_CKPT.is_file(),
    reason="u000331 bundle not on this host",
)
def test_wild_sf_advisor_validator_autoplay_closed_loop(monkeypatch: pytest.MonkeyPatch):
    """Verify a NewRet-v2 1-wild StraightFlush recommendation flows cleanly from
    DanksV3Advisor -> validate_advice_for_view -> AutoPlayEngine.set_turn."""
    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))["samples"]
    wild_row = next(row for row in samples if row["sample_id"] == "danks-p1-wild-03")
    raw = dict(wild_row["observation"])
    played = {c for act in raw["public_history"] for c in act["cards"]}
    # wild-03 is level K (13), my_seat=2 (27 cards), following a level Full House
    # (KKK+88), so only pass/bomb/sflush/rocket can legally beat it.
    # Construct a valid 27-card hand containing one 1-wild StraightFlush
    # (HK=0x2D + S3,S4,S5,S6 = 0x13,0x14,0x15,0x16) and 22 non-bomb cards
    # disjoint from played cards so sflush is guaranteed in result.candidates.
    wild_code = 0x2D if 0x2D not in played else 0x12D
    sf_codes = (0x13, 0x14, 0x15, 0x16, wild_code)
    assert not (set(sf_codes) & played)
    rank_counts: dict[int, int] = {3: 1, 4: 1, 5: 1, 6: 1}
    filler: list[int] = []
    # Pick at most 2 cards per rank using disjoint odd/even suits (C vs D) so
    # zero extra bombs or StraightFlushes exist in the filler cards.
    for r in (2, 7, 8, 9, 10, 11, 12, 1, 3, 4, 5, 6):
        suit = 3 if (r % 2 == 1) else 4
        for copy_bit in (0x000, 0x100):
            if len(filler) >= 22:
                break
            code = copy_bit | (suit << 4) | r
            if code in played or code in sf_codes or code in filler:
                continue
            if rank_counts.get(r, 0) >= 2:
                continue
            filler.append(code)
            rank_counts[r] = rank_counts.get(r, 0) + 1
        if len(filler) >= 22:
            break
    for joker in (0x0E, 0x0F):
        if len(filler) < 22 and joker not in played:
            filler.append(joker)
    assert len(filler) == 22
    hand_27 = sorted(list(sf_codes) + filler)
    raw["hand"] = hand_27
    view = CanonicalPublicGameView.from_dict(raw)
    facts = _facts_for_sample(wild_row)

    monkeypatch.setenv("GUANCE_DANKS_NATIVE", "auto")
    native_loader.reset_loader_cache()
    advisor = DanksV3Advisor(load_bundle(U000331_BUNDLE_DIR), requested_device="cpu")
    advisor.load()
    try:
        result = advisor.recommend(view, "wild-sf-loop", declared_facts=facts)
    finally:
        advisor.close()

    validate_advice_for_view(view, result, declared_facts=facts)
    sflush_cands = [c for c in result.candidates if c.kind == "sflush"]
    assert sflush_cands, f"expected 1-wild sflush candidate, got {[(c.kind, c.cards) for c in result.candidates]}"
    sf_cand = sflush_cands[0]
    assert set(sf_cand.cards) == set(sf_codes)

    engine = AutoPlayEngine()
    engine.set_running(True)
    engine.set_enabled(True)
    engine.set_turn(
        TurnContext(
            session_id=view.session_id,
            game_id=view.game_id,
            state_version=view.state_version,
            request_id=result.request_id,
            free_lead=view.free_lead,
            action="play",
            target_cards=tuple(sf_cand.cards),
            label=sf_cand.label,
        )
    )
    snap = engine.snapshot()
    assert snap["phase"] == "waiting_frame"
    assert engine.frame_needs()[0] is True


# ---------------------------------------------------------------------------
# Lock 4: 150-Turn Stateful vs Cold Fresh Engine Invariance (Cache Pollution)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not U000331_CKPT.is_file(),
    reason="u000331 checkpoint not on this host",
)
def test_stateful_engine_150_turns_matches_fresh_instances(monkeypatch: pytest.MonkeyPatch):
    """Run 150 consecutive turns across all 13 levels and RJ=0/1/2 transitions
    through one persistent RecommendationEngine and assert bit-exact equality
    against fresh cold engines on every single turn."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setenv("GUANCE_DANKS_NATIVE", "auto")
    monkeypatch.setenv(optimizations.PARALLEL_ENV, "0")
    native_loader.reset_loader_cache()
    try:
        u331_bundle = load_bundle(U000331_BUNDLE_DIR)
        loaded = load_selector(
            U000331_CKPT, expected_sha256=u331_bundle.manifest.artifact_sha256
        )
        persistent = RecommendationEngine(loaded)
        gen = ActionGenerator()

        for turn in range(150):
            rng = random.Random(77000 + turn)
            cur_rank = _LEVELS[turn % len(_LEVELS)]
            rj_left = turn % 3  # exercises remaining_detail RJ=0 vs RJ>0 transitions!
            wild = f"H{cur_rank}"
            n_wild = turn % 3
            size = rng.choice([4, 6, 8, 10, 12, 14, 15, 16])
            pool = [c for c in _DECK if c != wild]
            hand = [wild] * n_wild + rng.sample(pool, size - n_wild)
            seat = turn % 4
            counts = [12, 12, 12, 12]
            counts[seat] = len(hand)
            ctx_d = {
                "my_seat": seat,
                "curRank": cur_rank,
                "current_kind": "Lead",
                "known_hand_cards": {str(seat): hand},
                "public_counts": counts,
                "remaining_detail": {"RJ": rj_left, "BJ": 2 - (turn % 2)},
                "history": [],
                "played_cards": [],
            }
            legal = list(gen.generate(hand, build_context(ctx_d)))
            res_persist = persistent.recommend(hand, ctx_d, legal)
            res_fresh = RecommendationEngine(loaded).recommend(hand, ctx_d, legal)

            assert [(c.kind, c.rank, tuple(c.cards), round(c.retrieval_score, 9)) for c in res_persist.top10] == [
                (c.kind, c.rank, tuple(c.cards), round(c.retrieval_score, 9)) for c in res_fresh.top10
            ], f"Stateful cache drift on turn {turn} (level={cur_rank}, RJ={rj_left})"
            assert res_persist.feature_sha256 == res_fresh.feature_sha256
            assert max(abs(a - b) for a, b in zip(res_persist.logits, res_fresh.logits)) <= 1e-5
            assert (res_persist.selected.kind, res_persist.selected.rank, tuple(res_persist.selected.cards)) == (
                res_fresh.selected.kind, res_fresh.selected.rank, tuple(res_fresh.selected.cards)
            )
    finally:
        torch.set_num_threads(prev_threads)
        optimizations.shutdown_parallel_partitions()
        native_loader.reset_loader_cache()
