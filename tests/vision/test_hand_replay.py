"""Offline replay contract, completion barrier, artifact and live-case regressions."""
from __future__ import annotations

from base64 import b64decode
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from guance import hand_replay


ROOT = Path(__file__).resolve().parents[2]
PNG = b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVQIHWPQEOECAACuAEeo/36tAAAAAElFTkSuQmCC")


@pytest.fixture
def manifest(tmp_path):
    (tmp_path / "small.png").write_bytes(PNG)
    view = {"session_id": "test-session", "game_id": "test-game", "state_version": 1,
            "my_seat": 0, "partner_seat": 2, "current_seat": 0, "first_seat": 0,
            "trick": 0, "level": 5, "hand": [0x35], "remaining": [1, 27, 27, 27],
            "free_lead": True, "public_history": [], "lead_action": None,
            "schema_version": 1, "ruleset_id": "tencent_daguandan.v1", "phase": "play",
            "visibility": "public_plus_self", "completeness": "public_play", "ambiguities": []}
    facts = {"schema": "Guandan.DeclaredFacts.v2", "current_winning_declaration": {"status": "absent"},
             "history_origin": "synthetic_normal_entry"}
    return {"schema": hand_replay.SCHEMA, "frames": {"small": sha256(PNG).hexdigest()},
            "positions": {"self": {"view": view, "declared_facts": facts}},
            "steps": [{"id": "ready", "op": "ready"},
                      {"id": "self", "op": "observe", "arg": "self", "expect": {"my_turn": True}},
                      {"id": "other", "op": "away", "arg": "self", "expect": {"my_turn": False}},
                      {"id": "open-cases", "op": "diagnostics"},
                      {"id": "capture-ui", "op": "screenshot"}]}


def write_manifest(directory, data):
    path = directory / "manifest.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(("change", "error"), [
    ("hash", "frame SHA-256 mismatch"),
    ("path", "invalid frame identifier"),
    ("bounds", "invalid frame dimensions"),
    ("extra", "unknown manifest schema"),
    ("forward", "invalid argument"),
    ("duplicate", "duplicate step"),
    ("many", "invalid step count"),
    ("private", "invalid expectation"),
])
def test_invalid_packet_fails_before_qt_with_portable_error(tmp_path, manifest, change, error):
    if change == "hash":
        manifest["frames"]["small"] = "0" * 64
    elif change == "path":
        manifest["frames"] = {"../outside": sha256(PNG).hexdigest()}
    elif change == "bounds":
        huge = PNG[:16] + (50000).to_bytes(4, "big") + PNG[20:]
        (tmp_path / "small.png").write_bytes(huge)
        manifest["frames"]["small"] = sha256(huge).hexdigest()
    elif change == "extra":
        manifest["private-payload"] = ["sentinel-hidden"]
    elif change == "forward":
        manifest["steps"][0] = {"id": "reordered", "op": "repeat", "arg": "future"}
    elif change == "duplicate":
        manifest["steps"].append(manifest["steps"][0])
    elif change == "many":
        manifest["steps"] *= 17
    elif change == "private":
        manifest["steps"][0]["expect"] = {"faces": ["sentinel-hidden"]}
    report = tmp_path / "result.json"
    assert hand_replay.run(write_manifest(tmp_path, manifest), report) == 2
    raw = report.read_text(encoding="utf-8")
    data = json.loads(raw)
    assert data["status"] == "failed" and error in data["error"] and data["steps"] == []
    assert "sentinel-hidden" not in raw and str(tmp_path) not in raw


def test_input_and_previous_report_are_write_once(tmp_path, manifest):
    packet = write_manifest(tmp_path, manifest)
    before = packet.read_bytes()
    assert hand_replay.run(packet, packet) == 2
    assert packet.read_bytes() == before
    report = tmp_path / "report.json"
    report.write_bytes(b"previous evidence")
    assert hand_replay.run(packet, report) == 2
    assert report.read_bytes() == b"previous evidence"


def test_frame_wait_distinguishes_result_from_resize_expiry_and_previous_read():
    previous = 3
    def observed(seq, status, reason):
        return hand_replay._frame_completed({"frame_seq": seq, "status": status, "reason": reason}, previous)

    assert not observed(3, "ready", "")
    assert not observed(4, "waiting", "resizing")
    assert not observed(4, "waiting", "frame_stale")
    assert not observed(4, "waiting", "waiting_frame")
    assert observed(4, "waiting", "hand_obscured")
    assert observed(4, "waiting", "confirming_hand")
    assert observed(4, "pass", "")
    assert observed(4, "ready", "")


@pytest.mark.parametrize("damage", ["source", "extra"])
def test_case_export_checks_inner_hash_and_member_allowlist(tmp_path, damage):
    archive = tmp_path / "case.zip"
    source = b"{}"
    with ZipFile(archive, "w") as z:
        z.writestr("manifest.json", json.dumps({
            "schema": "guance.hand-case.v1", "id": "current", "marked": True, "frames": [],
            "source_sha256": sha256(source).hexdigest(), "state_version": 2,
        }))
        z.writestr("events.jsonl", '{"kind":"mark"}\n')
        z.writestr("source.json", b"null" if damage == "source" else source)
        if damage == "extra":
            z.writestr("full-window.png", b"unexpected image")
    with pytest.raises(hand_replay.ReplayError, match="source integrity|unexpected case archive"):
        hand_replay._inspect_case(archive, "current")


@pytest.mark.parametrize("correct", [True, False])
def test_source_cli_report_isolated_qml_and_failed_expectation(tmp_path, manifest, correct):
    original_profile = tmp_path / "ordinary-profile"
    manifest["steps"][2]["expect"]["my_turn"] = not correct
    packet = write_manifest(tmp_path, manifest)
    report = tmp_path / "out" / "portable.json"
    result = subprocess.run([sys.executable, "-B", "-m", "guance", "--hand-review-replay", str(packet),
                             "--hand-review-report", str(report)], stdin=subprocess.DEVNULL,
                            env={**os.environ, "GUANCE_DATA_DIR": str(original_profile),
                                 "PYTHONPATH": str(ROOT / "src")}, cwd=tmp_path, timeout=30)
    assert result.returncode == (0 if correct else 2)
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["status"] == ("passed" if correct else "failed")
    assert not original_profile.exists()
    assert data["manifest_sha256"] == hand_replay.digest_file(packet)
    assert [s["id"] for s in data["steps"]] == [s["id"] for s in manifest["steps"]]
    assert data["steps"][2]["differences"] == (
        {} if correct else {"my_turn": {"expected": True, "actual": False}})
    shot = data["steps"][-1]
    assert shot["qml"]["page"] == "diagnostics"
    rel = Path(shot["artifact"]["path"])
    assert not rel.is_absolute() and len(rel.parts) == 2
    assert hand_replay.digest_file(report.parent / rel) == shot["artifact"]["sha256"]
    width, height = shot["size"]
    assert width > 0 and height > 0 and width / height == pytest.approx(1080 / 820, rel=.01)


@pytest.mark.local_capture
def test_private_phase1_cpu_replay_and_persisted_evidence(tmp_path):
    """Opt in with -m local_capture on a machine with the frozen inputs and CPU weights."""
    dest = tmp_path / "fresh"
    result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/run_hand_phase1_acceptance.py"),
                             "--source", "--out", str(dest)], stdin=subprocess.DEVNULL,
                            cwd=tmp_path, timeout=230)
    data = json.loads((dest / "report.json").read_text(encoding="utf-8"))
    rows = {s["id"]: s for s in data["steps"]}
    assert result.returncode == 0 and data["status"] == "passed", (
        data.get("error"), [s["id"] for s in rows.values() if s.get("differences")])
    assert len(rows) == data["planned_steps"]
    lead = rows["lead-cpu"]["model"]
    assert lead["device"] == "cpu" and lead["model_sha256"] == hand_replay.CHECKPOINT_SHA256
    assert lead["ranks_sha256"] == lead["reference_ranks_sha256"]
    assert [c["kind"] for c in rows["follow-cpu"]["model"]["candidates"]][1] == "pass"
    assert rows["first-club-raised"]["observed"]["selected_slots"] == [1]
    assert rows["club-released"]["observed"]["selected_slots"] == []
    rendered = rows["matched-screen"]["qml"]
    assert rendered["selected_slots"] == rendered["target_slots"] == [1]
    assert rendered["slot_indices"] == [1, 2, 3, 4, 5]
    width, height = rows["matched-screen"]["size"]
    assert all(0 <= x < x + w <= width and 0 <= y < y + h <= height
               for x, y, w, h in rendered["slot_rects_px"])
    for row in rows.values():
        if row["op"] in ("frame", "scaled"):
            assert row["observed"]["frame_seq"] > row["previous_frame_seq"]
        if row.get("artifact"):
            assert hand_replay.digest_file(dest / row["artifact"]["path"]) == row["artifact"]["sha256"]
    exported = rows["export-earlier-game"]
    assert exported["case_id"] == rows["mark-match"]["case_id"]
    assert exported["case"]["marked"] and exported["case"]["crop_count"] > 0
    with ZipFile(dest / exported["artifact"]["path"]) as z:
        source = json.loads(z.read("source.json"))
        assert source["result"]["model_fingerprint"] == hand_replay.CHECKPOINT_SHA256
        saved = [{k: c[k] for k in ("rank", "kind", "cards")} for c in source["result"]["candidates"]]
        assert saved == rows["follow-cpu"]["model"]["candidates"]
        events = [json.loads(line) for line in z.read("events.jsonl").splitlines()]
        assert any(e["kind"] == "display" and e.get("selected_slots") == e.get("target_slots") == [1]
                   and e["status"] == "ready" for e in events)
    failed = rows["export-timeout"]
    assert failed["case_id"] == rows["mark-timeout"]["case_id"] != exported["case_id"]
    assert failed["case"]["error_code"] == "MODEL_TIMEOUT" and failed["case"]["candidate_count"] == 0
