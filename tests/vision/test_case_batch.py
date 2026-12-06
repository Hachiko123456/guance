"""Offline historical recommendations, using the shipped P1 archive and CPU worker."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import threading
import weakref
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from guance.application.case_batch import SCORE_ABS_TOLERANCE, recompute_cases
from guance.contracts import (
    CanonicalPublicGameView, DeclaredFacts, PublicRecommendationRequestV2, RequestIdentity,
)
from guance.infrastructure import danks_case_batch as transport
from guance.infrastructure.case_archive import read_case_archive, read_case_bytes
from guance.ports.model import ModelBackendError


ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "release/掼策一期诊断样例.zip"
SAMPLE_SHA = "bca41bc589c44abd1722e2ef390fb6f2c2be0fff675bc0b28313cd8859df3af7"
BUNDLE = ROOT / "data/models/catalog/danks-v3-top10-v1"
WEIGHTS = Path("weights/top10_selector_v3_online.pt")
WEIGHTS_SHA = "91356edfd46ccfd54d03d5ce8bf181d3b31326d5650897a5a3d0c29e1bcedb08"


@pytest.fixture
def phase1():
    if not SAMPLE.is_file():
        pytest.skip("P1 release/掼策一期诊断样例.zip is absent")
    assert hashlib.sha256(SAMPLE.read_bytes()).hexdigest() == SAMPLE_SHA
    return SAMPLE


@pytest.fixture
def model():
    if not (BUNDLE / WEIGHTS).is_file():
        pytest.skip("shipped DanKS catalog weights/top10_selector_v3_online.pt is absent")
    with (BUNDLE / WEIGHTS).open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == WEIGHTS_SHA
    return BUNDLE


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _variant(sample, path, edit, *, version=1):
    with zipfile.ZipFile(sample) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    manifest, source = (json.loads(members[name]) for name in ("manifest.json", "source.json"))
    edit(source)
    manifest.update(schema=f"guance.hand-case.v{version}", schema_version=version)
    for part, array in (("view", "public_history"), ("declared_facts", "history_declarations"),
                        ("result", "candidates")):
        if part in source:
            raw = _json(source[part])
            count = len(source[part].get(array, []))
            manifest["inputs"][part] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                                            input_count=count, saved_count=count)
        else:
            manifest["inputs"].pop(part, None)
    events = [json.loads(line) for line in members["events.jsonl"].splitlines()]
    for event in events:
        if event["kind"] == "model_ready":
            if "result" in source:
                event.update(candidates=source["result"]["candidates"],
                             model_fingerprint=source["result"]["model_fingerprint"])
            else:
                event["kind"] = "submitted"
                event.pop("model_fingerprint", None)
                event.pop("candidates", None)
    data = _json(source)
    manifest.update(source_bytes=len(data), source_sha256=hashlib.sha256(data).hexdigest())
    members.update({"source.json": data, "manifest.json": _json(manifest),
                    "events.jsonl": b"".join(_json(e) + b"\n" for e in events)})
    if version == 2:
        members["摘要.txt"] = "测试案例摘要".encode()
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return path


def _workers(monkeypatch, *, after_launch=None):
    launches = []
    popen = subprocess.Popen

    def record(command, **options):
        process = popen(command, **options)
        if "--model-worker" in command:
            launches.append((command, process))
            if after_launch is not None:
                after_launch(process)
        return process

    monkeypatch.setattr(subprocess, "Popen", record)
    return launches


def _changed(source):
    candidates = source["result"]["candidates"]
    candidates[0]["score"] += 0.25
    candidates[1], candidates[4] = candidates[4], candidates[1]
    candidates[1]["rank"], candidates[4]["rank"] = 2, 5
    candidates[2]["cards"].reverse()  # same four physical cards, another order
    candidates[3]["cards"] = [0x115]  # other copy of the same printed five
    candidates[4]["score_kind"] = "policy"


def _near(source):
    source["result"]["candidates"][0]["score"] += SCORE_ABS_TOLERANCE / 2
    source["result"]["candidates"][2]["cards"].reverse()


def test_actual_phase1_and_v2_mixed_batch_one_owned_cpu_worker(phase1, model, tmp_path, monkeypatch):
    damaged = tmp_path / "sensitive-filename.zip"
    damaged.write_bytes(b"broken")
    variants = [
        damaged, phase1, _variant(phase1, tmp_path / "changed.zip", _changed),
        _variant(phase1, tmp_path / "weights.zip", lambda s: s["result"].update(model_fingerprint="1" * 64)),
        _variant(phase1, tmp_path / "missing.zip", lambda s: s.pop("declared_facts")),
        _variant(phase1, tmp_path / "no-original.zip", lambda s: s.pop("result")),
        _variant(phase1, tmp_path / "v2.zip", _near, version=2), phase1,
    ]
    launches = _workers(monkeypatch)
    submit = transport.InferenceClient.submit
    issued = []

    def observe_submit(client, request):
        token = submit(client, request)
        issued.append(token)
        return token

    monkeypatch.setattr(transport.InferenceClient, "submit", observe_submit)
    updates = []
    report = recompute_cases(variants, bundle=model, progress=updates.append)
    rows = report["rows"]
    assert [r["index"] for r in rows] == list(range(1, 9))
    assert [r["status"] for r in rows] == [
        "error", "match", "different", "different_weights", "missing_input",
        "recomputed_only", "match", "match",
    ]
    assert (report["total"], report["limited"], report["cancelled"]) == (8, False, False)
    assert all(isinstance(r[k], str) and r[k] for r in rows
               for k in ("status", "label", "message", "original", "recomputed"))
    assert len(launches) == 1
    command, process = launches[0]
    assert command[0] == sys.executable and "-I" in command
    assert command[-5:] == ["--model-worker", "--threads", "1", "--device", "cpu"]
    assert process.poll() is not None
    assert len(issued) == len(set(issued)) == 5
    good = rows[1]
    assert good["history_origin"] == "synthetic_normal_entry" and good["model_fingerprint"] == WEIGHTS_SHA
    assert "方块J" in good["recomputed"] and "过牌" in good["recomputed"]
    assert not good["differences"]
    assert [r["cards"] for r in good["original_candidates"]] == [r["cards"] for r in good["recomputed_candidates"]]
    assert [r["cards"] for r in good["recomputed_candidates"]] == [[75], [], [21, 53, 277, 309], [21], [53]]
    assert [r["score"] for r in good["recomputed_candidates"]] == pytest.approx([
        -110.57772064208984, -199.73255920410156, -267.98974609375,
        -296.1612243652344, -300.0862731933594,
    ], abs=SCORE_ABS_TOLERANCE, rel=0)
    diff = {d["rank"]: d for d in rows[2]["differences"]}
    assert set(diff) == {1, 2, 4, 5} and diff[1]["fields"] == ["score"]
    assert diff[1]["score_delta"] == pytest.approx(-0.25, abs=SCORE_ABS_TOLERANCE, rel=0)
    assert {"kind", "cards"} <= set(diff[2]["fields"])
    assert diff[4]["fields"] == ["cards"] and diff[4]["original"]["faces"] == diff[4]["recomputed"]["faces"]
    assert diff[4]["original"]["cards"] != diff[4]["recomputed"]["cards"]
    assert "score_kind" in diff[5]["fields"] and diff[5]["score_delta"] is None
    assert not rows[3]["recomputed_candidates"] and rows[3]["error_code"] == "WEIGHTS_DIFFER"
    assert rows[3]["original_fingerprint"] == "1" * 64 and report["expected_model_fingerprint"] == WEIGHTS_SHA
    assert rows[4]["original_candidates"] == good["original_candidates"] and not rows[4]["recomputed_candidates"]
    assert not rows[5]["original_candidates"] and rows[5]["recomputed_candidates"] == good["recomputed_candidates"]
    assert report["score_abs_tolerance"] == SCORE_ABS_TOLERANCE
    assert updates[-1].to_dict() == report and not updates[0]["rows"] and len(updates[2]["rows"]) == 2
    with pytest.raises(TypeError):
        updates[-1]["message"] = "changed"
    with pytest.raises(TypeError):
        updates[-1]["rows"][1]["recomputed_candidates"][0]["cards"][0] = 1
    wire = json.dumps(report, ensure_ascii=False, allow_nan=False)
    for private in [str(tmp_path), damaged.name, *issued, read_case_archive(phase1).manifest["request_id"]]:
        assert private not in wire


@dataclass
class _Snapshot:
    manifest: dict
    source: dict
    events: list


def _protocol_archive():
    # One declared play and two observed passes from a registered offline
    # normal-entry sample. Exercise the shape used by trusted protocol projection.
    samples = json.loads((ROOT / "tests/fixtures/danks_v3/samples_32.json").read_text("utf-8"))["samples"]
    sample = next(s for s in samples if s["sample_id"] == "danks-p1-follow-01")
    view = sample["observation"]
    current = sample["current_winning_declaration_fact"]
    actions = view["public_history"]
    assert [a["kind"] for a in actions] == ["play", "pass", "pass"]
    history = [{"index": a["index"], **(current if a["kind"] == "play" else {"status": "absent"})}
               for a in actions]
    facts = dict(schema="Guandan.DeclaredFacts.v2", current_winning_declaration=current,
                 history_declarations=history, history_origin="live_capture", public_history_complete="known",
                 history_complete_value=True, transport_contiguous="known", transport_value=True)
    manifest = {"schema": "guance.hand-case.v2", "schema_version": 2, "request_id": "",
                **{key: view[key] for key in ("session_id", "game_id", "state_version")}}
    return _Snapshot(manifest=manifest, source={"view": view, "declared_facts": facts}, events=[])


def test_protocol_history_requires_aligned_positive_facts_and_releases_each_archive(model):
    tokens = [Path(x) for x in ("missing", "discontinuous", "unknown", "schema", "deleted-pass", "valid")]
    seen, previous = [], []

    def load(token):
        assert all(ref() is None for ref in previous)
        archive = _protocol_archive()
        previous.append(weakref.ref(archive))
        seen.append(token)
        facts = archive.source["declared_facts"]
        if token.name == "missing":
            facts.pop("history_declarations")
        elif token.name == "discontinuous":
            facts["transport_value"] = False
        elif token.name == "unknown":
            facts["history_declarations"][0] = {"index": 1, "status": "unknown", "reason": "unverified"}
        elif token.name == "schema":
            facts["schema"] = "Guandan.DeclaredFacts.v1"
        elif token.name == "deleted-pass":
            # Contiguous indices and equal remaining counts still cannot
            # certify an impossible turn order. The real worker rejects it.
            for sequence in (archive.source["view"]["public_history"], facts["history_declarations"]):
                sequence.pop(1)
                sequence[-1]["index"] = 2
        return archive

    rows = recompute_cases(tokens, bundle=model, load_archive=load)["rows"]
    assert seen == tokens and all(ref() is None for ref in previous)
    assert [r["status"] for r in rows] == ["missing_input"] * 5 + ["recomputed_only"]
    assert [r["error_code"] for r in rows[:5]] == [
        "PROTOCOL_HISTORY_MISSING", "HISTORY_UNVERIFIED", "HISTORY_DECLARATION_UNVERIFIED", "HISTORY_UNVERIFIED",
        "MODEL_INPUT_UNSUPPORTED",
    ]
    assert rows[-1]["history_origin"] == "live_capture" and rows[-1]["recomputed_candidates"]


def test_bounded_iterator_missing_cases_and_empty_batch(tmp_path, monkeypatch):
    examined = []

    def tokens():
        for i in range(9):
            yield tmp_path / str(i)
        pytest.fail("more than one overflow token consumed")

    def missing(path):
        examined.append(path.name)
        raise FileNotFoundError(path)

    launches = _workers(monkeypatch)
    result = recompute_cases(tokens(), bundle=tmp_path, load_archive=missing)
    assert result["limited"] and result["total"] == 8 and "前 8 例" in result["message"]
    assert examined == list(map(str, range(8)))
    assert all(r["error_code"] == "CASE_MISSING" for r in result["rows"]) and not launches
    assert recompute_cases([], bundle=tmp_path)["rows"] == []


def test_absent_view_unknown_origin_unknown_target_and_bad_case_schema_are_isolated(tmp_path, monkeypatch):
    def load(token):
        archive = _protocol_archive()
        facts = archive.source["declared_facts"]
        if token.name == "view":
            archive.source.pop("view")
        elif token.name == "origin":
            facts["history_origin"] = "unknown"
        elif token.name == "target":
            facts["current_winning_declaration"] = {"status": "unknown", "reason": "unverified"}
        else:
            archive.manifest["schema_version"] = True
        return archive

    launches = _workers(monkeypatch)
    report = recompute_cases(["view", "origin", "target", "schema"], bundle=tmp_path, load_archive=load)
    assert [r["error_code"] for r in report["rows"]] == [
        "VIEW_MISSING", "HISTORY_UNVERIFIED", "DECLARATION_MISSING", "CASE_SCHEMA_UNSUPPORTED",
    ]
    assert [r["status"] for r in report["rows"]] == ["missing_input"] * 3 + ["error"]
    assert not launches


@pytest.mark.parametrize(("damage", "code"), [
    ("absent-manifest", "MANIFEST_MISSING"), ("absent-artifact", "ARTIFACT_MISSING"),
    ("wrong-version", "MODEL_VERSION_UNSUPPORTED"), ("wrong-hash", "ARTIFACT_HASH_MISMATCH"),
    ("truncated", "ARTIFACT_SIZE_MISMATCH"), ("altered-byte", "ARTIFACT_HASH_MISMATCH"),
    ("bad-checksums", "SHA256SUMS_INVALID"),
])
def test_fixed_bundle_failure_is_exact_and_never_falls_back(damage, code, tmp_path, monkeypatch, request):
    if damage != "absent-manifest":
        if not (BUNDLE / "manifest.json").is_file():
            pytest.skip("shipped DanKS catalog manifest.json is absent")
        manifest = json.loads((BUNDLE / "manifest.json").read_text("utf-8"))
        if damage == "wrong-version":
            manifest["model_version"] = "incompatible"
        if damage == "wrong-hash":
            manifest["artifact_sha256"] = "a" * 64
        (tmp_path / "manifest.json").write_bytes(_json(manifest))
    artifact = tmp_path / WEIGHTS
    artifact.parent.mkdir()
    if damage == "truncated":
        artifact.write_bytes(b"short")
    elif damage in {"altered-byte", "bad-checksums"}:
        model = request.getfixturevalue("model")
        shutil.copyfile(model / WEIGHTS, artifact)
        if damage == "altered-byte":
            with artifact.open("r+b") as stream:
                first = stream.read(1)[0]
                stream.seek(0)
                stream.write(bytes([first ^ 1]))
        else:
            (tmp_path / "SHA256SUMS").write_text("bad-checksum", encoding="utf-8")
    launches = _workers(monkeypatch)
    verification = transport._verified_bundle
    verified = []

    def check(source):
        verified.append(source)
        return verification(source)

    monkeypatch.setattr(transport, "_verified_bundle", check)
    rows = recompute_cases(["a", "b"], bundle=tmp_path, load_archive=lambda p: _protocol_archive())["rows"]
    assert [r["error_code"] for r in rows] == [code, code]
    assert all(r["status"] == "weights_unavailable" and not r["recomputed_candidates"] for r in rows)
    assert len(verified) == 1 and not launches


def test_missing_fingerprint_scores_and_result_are_never_matches(phase1, model):
    data = phase1.read_bytes()

    def load(token):
        archive = read_case_bytes(data)
        raw = archive.source["result"]
        if token.name == "fingerprint":
            raw["model_fingerprint"] = ""
            archive.events.clear()
        elif token.name == "no-score":
            raw["candidates"][0]["score"] = None
        elif token.name == "unavailable":
            raw.update(status="unavailable", error_code="MODEL_TIMEOUT", candidates=[])
        elif token.name == "wrong-request":
            raw["request_id"] = "some-other-request"
        elif token.name == "wrong-turn":
            archive.source["view"]["state_version"] += 1
        elif token.name == "score-kind":
            raw["score_kind"] = "policy"
        elif token.name == "fewer":
            raw["candidates"].pop()
        return archive

    tokens = ["fingerprint", "no-score", "unavailable", "wrong-request", "wrong-turn", "score-kind", "fewer"]
    rows = recompute_cases(tokens, bundle=model, load_archive=load)["rows"]
    assert [r["status"] for r in rows] == ["recomputed_only"] * 3 + ["error"] * 2 + ["different"] * 2
    assert all(len(r["recomputed_candidates"]) == 5 for r in rows[:3])
    assert [r["error_code"] for r in rows[3:5]] == ["ORIGINAL_IDENTITY_MISMATCH", "VIEW_IDENTITY_MISMATCH"]
    assert all(d["fields"] == ["result_score_kind"] for d in rows[5]["differences"])
    assert [(d["rank"], d["fields"]) for d in rows[6]["differences"]] == [(5, ["added"])]


def test_cancel_before_first_read_and_during_real_worker_start(phase1, model, monkeypatch):
    cancel = threading.Event()
    cancel.set()
    launches = _workers(monkeypatch, after_launch=lambda p: cancel.set())
    result = recompute_cases([phase1], bundle=model, cancel=cancel,
                             load_archive=lambda p: pytest.fail("read cancelled case"))
    assert result["cancelled"] and result["rows"][0]["status"] == "cancelled" and not launches
    cancel.clear()
    result = recompute_cases([phase1, phase1], bundle=model, cancel=cancel)
    assert result["cancelled"] and [r["status"] for r in result["rows"]] == ["cancelled", "cancelled"]
    assert len(launches) == 1 and launches[0][1].poll() is not None


def test_cancel_while_request_is_on_real_worker_pipe(phase1, model, monkeypatch):
    cancel = threading.Event()
    launches = _workers(monkeypatch)
    send = transport.InferenceClient._send

    def cancel_after_send(client, item):
        send(client, item)
        if item["type"] == "recommend":
            cancel.set()

    monkeypatch.setattr(transport.InferenceClient, "_send", cancel_after_send)
    report = recompute_cases([phase1, phase1], bundle=model, cancel=cancel)
    assert cancel.is_set() and report["cancelled"]
    assert [r["status"] for r in report["rows"]] == ["cancelled", "cancelled"]
    assert all(not r["recomputed_candidates"] for r in report["rows"])
    assert len(launches) == 1 and launches[0][1].poll() is not None


def test_frozen_transport_uses_current_executable_cpu_worker(model, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    client = transport._BatchClient(model, on_result=lambda _: None, on_status=lambda _: None,
                                    threads=1, requested_device="cpu")
    try:
        command, env, _ = client._worker_process_spec()
        assert command == [sys.executable, "--model-worker", "--threads", "1", "--device", "cpu"]
        assert "PYTHONPATH" not in env and "PYTHONHOME" not in env
    finally:
        client.close()


def test_lost_reply_times_out_and_closes_owned_worker(phase1, model, monkeypatch):
    launches = _workers(monkeypatch)
    monkeypatch.setattr(transport, "_REQUEST_SECONDS", 0.05)
    monkeypatch.setattr(transport._BatchClient, "submit", lambda client, request: "lost-response")
    rows = recompute_cases([phase1, phase1], bundle=model)["rows"]
    assert [r["error_code"] for r in rows] == ["MODEL_TIMEOUT", "MODEL_TIMEOUT"]
    assert all(r["status"] == "error" for r in rows) and len(launches) == 1
    assert launches[0][1].poll() is not None


def test_worker_exit_between_cases_does_not_launch_a_second_worker(phase1, model, monkeypatch):
    launches = _workers(monkeypatch)

    def stop_owned_test_worker(update):
        if len(update["rows"]) == 1:
            child = launches[0][1]
            child.terminate()
            child.wait(timeout=5)

    rows = recompute_cases([phase1, phase1], bundle=model, progress=stop_owned_test_worker)["rows"]
    assert rows[0]["status"] == "match"
    assert rows[1]["status"] == "error" and rows[1]["error_code"] == "MODEL_WORKER_EXITED"
    assert len(launches) == 1 and launches[0][1].poll() is not None


@pytest.mark.parametrize("wrong", ["request", "version", "fingerprint"])
def test_rejects_misassociated_fresh_callback_even_if_ranks_are_identical(phase1, wrong):
    from guance.contracts import decode_canonical_advice

    archive = read_case_archive(phase1)
    view = CanonicalPublicGameView.from_dict(archive.source["view"])
    facts = DeclaredFacts.from_dict(archive.source["declared_facts"])
    request = PublicRecommendationRequestV2(RequestIdentity("offline", *view.key), view, facts)
    issued = "opaque-worker-id"
    result = replace(decode_canonical_advice(archive.source["result"]), request_id=issued)
    if wrong == "request":
        result = replace(result, request_id=archive.manifest["request_id"])
    elif wrong == "version":
        result = replace(result, state_version=view.state_version + 1)
    else:
        result = replace(result, model_fingerprint="f" * 64)
    runtime = transport.DanksCaseBatch(BUNDLE, threading.Event())
    runtime.client = SimpleNamespace(submit=lambda req: issued)
    runtime._replies.put_nowait(result)
    with pytest.raises(ModelBackendError) as error:
        runtime.recommend(request)
    assert error.value.code == "RESPONSE_MISMATCH"
