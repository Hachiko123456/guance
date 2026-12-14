"""Public API acceptance for the local owner-turn case store."""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import struct
import sys
import threading
import time
import zipfile
import zlib
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from guance import __version__
from guance.application.hand_review import printed_face
from guance.contracts import (
    DECLARED_FACTS_SCHEMA, ActionDeclarationFact, AdviceCandidate, CanonicalAdviceResult,
    CanonicalPublicGameView, CurrentWinningDeclarationFact, DeclaredFacts, PublicAction,
    decode_canonical_advice, validate_advice_for_view,
)
from guance.domain.cards import full_deck
from guance.infrastructure import hand_cases
from guance.infrastructure.hand_cases import HandCaseStore
from guance.public_state_contract import PublicDeclaration, WildAssignment

cv2 = pytest.importorskip("cv2")


SESSION = "private-account-session"
GAME = "private-table-id"
REQUEST = "private-worker-request"
MODEL = "top10_selector_v12_calibrated_tactics1"
SCORE = "danks_v3_selector_logit"
DIGEST = "ace0" * 16
SECRET = "synthetic-private-sentinel"


def event(kind, version=9, **fields):
    return {"kind": kind, "session_id": SESSION, "game_id": GAME, "state_version": version,
            "request_id": REQUEST, **fields}


def source(version=9, history_size=0):
    history = tuple(PublicAction(i, (i - 1) % 4, "pass") for i in range(1, history_size + 1))
    view = CanonicalPublicGameView(
        SESSION, GAME, version, my_seat=0, current_seat=0, first_seat=0, partner_seat=2,
        level=7, trick=0, hand=(0x35, 0x135, 0x4B), remaining=(3, 27, 27, 27),
        public_history=history, free_lead=True,
    )
    facts = DeclaredFacts(
        DECLARED_FACTS_SCHEMA, CurrentWinningDeclarationFact("absent"),
        tuple(ActionDeclarationFact(i, "absent") for i in range(1, history_size + 1)),
        "synthetic_normal_entry", "known", "known", True, True,
    )
    result = CanonicalAdviceResult(
        *view.key, REQUEST, provider="danks_v3", model_version=MODEL, score_kind=SCORE,
        candidates=(
            AdviceCandidate((0x4B,), "single", "单张", 1.75, (11,), SCORE,
                            {"model_version": MODEL}, 1, "declared"),
            AdviceCandidate((0x35, 0x135), "pair", "对子", -0.25, (), SCORE, {}, 2),
        ), metadata={"provider": "danks_v3", "model_version": MODEL, "test_only": False},
        model_fingerprint=DIGEST, elapsed_ms=12.625,
    )
    validate_advice_for_view(view, result, declared_facts=facts)
    return {"view": view.to_dict(), "result": result.to_dict(), "declared_facts": facts.to_dict()}


def vision(seq, **extra):
    selected = extra.get("selected_slots", [1])
    corners = []
    for i, x in enumerate((346, 396, 446), 1):
        y = 320 if i in selected else 341
        corners.append([x, y, x + 28, y + 55])
    box = [342, min(r[1] for r in corners) - 4, 478, max(r[3] for r in corners) + 4]
    return event("vision", **{
        "status": "ready", "reason": "", "frame_seq": seq, "comparison": "mismatch",
        "faces": ["5C", "5C", "JD"], "target_faces": ["JD"],
        "selected_slots": [1], "target_slots": [3], "candidate_rank": 1,
        "width": 861, "height": 484, "crop_box": box, "corners": corners,
        **extra,
    })


def png(value=100):
    pixels = np.full((84, 136, 4), value, np.uint8)
    pixels[:, :, 3] = 255
    pixels[7, 7, 3] = 0
    ok, encoded = cv2.imencode(".png", pixels)
    assert ok
    return encoded.tobytes()


def inspect(path):
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        members = {name: archive.read(name) for name in archive.namelist()}
    return (json.loads(members["manifest.json"]),
            [json.loads(row) for row in members["events.jsonl"].splitlines()],
            json.loads(members["source.json"]), members)


@pytest.fixture
def store(tmp_path):
    value = HandCaseStore(tmp_path / "cases")
    yield value
    value.close()


def test_roundtrip_owner_source_selection_display_and_restart(store, tmp_path):
    original = source(history_size=147)
    store.observe(event("turn", request_id=""))
    store.observe(event("submitted", request_id=""),
                  source={k: original[k] for k in ("view", "declared_facts")})
    store.observe(event("model_ready", elapsed_ms=12.625), source={"result": original["result"]})
    store.observe(vision(121), image_png=png())
    applied = vision(121, edge="display", display_width=800, display_height=120)
    applied.update(kind="display", selected_slots=[2])
    store.observe(applied)
    store.observe(vision(122, candidate_rank=2, target_faces=["5C", "5C"], target_slots=[1, 2]),
                  image_png=png())
    case_id = store.mark()
    assert store.list_cases()[0]["id"] == case_id
    store.close()
    recovered = HandCaseStore(tmp_path / "cases")
    try:
        assert recovered.mark() == case_id
        assert recovered.list_cases()[0]["marked"]
        output = recovered.export(case_id, tmp_path / "export.zip")
    finally:
        recovered.close()
    manifest, rows, saved, members = inspect(output)
    assert [r["kind"] for r in rows] == ["turn", "submitted", "model_ready", "vision", "display", "vision", "mark"]
    assert rows[3]["selected_slots"] == [1] and rows[3]["target_slots"] == [3]
    assert rows[4]["selected_slots"] == [2] and (rows[4]["display_width"], rows[4]["display_height"]) == (800, 120)
    assert rows[4]["display_selection_differs_from_frame"]
    assert rows[4]["edge"] == "display" and rows[5]["selected_slots"] == [1]
    assert [r.get("frame_seq") for r in rows[3:6]] == [121, 121, 122]
    assert all(a["last_seq"] < b["seq"] and a["last_monotonic_ns"] <= b["monotonic_ns"]
               for a, b in zip(rows, rows[1:]))
    assert manifest["marked"] and manifest["published"]
    assert manifest["latest"]["vision"]["selected_slots"] == [1]
    assert manifest["latest"]["display"]["selected_slots"] == [2]
    assert manifest["latest"]["vision"]["target_slots"] == [1, 2]
    assert manifest["reconstruction"]["original_candidates_available"]
    assert manifest["inputs"]["view"]["input_count"] == manifest["inputs"]["view"]["saved_count"] == 147
    assert manifest["source_sha256"] == hashlib.sha256(members["source.json"]).hexdigest()
    frame, = manifest["frames"]
    assert set(members) == {"manifest.json", "events.jsonl", "source.json", "摘要.txt", frame["member"]}
    assert frame["frame_seq"] == 121 and frame["crop_box"] == rows[3]["crop_box"]
    assert frame["sha256"] == rows[3]["image_sha256"] == rows[5]["image_sha256"]
    assert frame["sha256"] == hashlib.sha256(members[frame["member"]]).hexdigest()
    assert frame["member"] == f"frames/{frame['sha256']}.png"
    for field in ("session_id", "game_id", "request_id"):
        assert rows[2][field] == saved["result"][field] == manifest[field]
        if field != "request_id":
            assert rows[0][field] == saved["view"][field]
        original["result"][field] = manifest[field]
        if field != "request_id":
            original["view"][field] = manifest[field]
    assert saved == original
    validate_advice_for_view(CanonicalPublicGameView.from_dict(saved["view"]),
                             decode_canonical_advice(saved["result"]),
                             declared_facts=DeclaredFacts.from_dict(saved["declared_facts"]))
    assert rows[2]["candidates"] == saved["result"]["candidates"]


def test_whitelist_pixels_metadata_and_snapshot_mutation(store, tmp_path):
    raw = source()
    raw["view"]["opponent_hands"] = [[SECRET]]
    raw["result"]["candidates"][0]["metadata"]["headers"] = {"Authorization": SECRET}
    raw["result"]["candidates"][0]["label"] = SECRET
    raw["result"]["error_message"] = SECRET
    raw["declared_facts"]["current_winning_declaration"]["cookie"] = SECRET
    raw["private_body"] = {"ca_private_key": SECRET}
    store.observe(event("model_ready", raw_request=SECRET), source=raw)
    raw["view"]["hand"].clear()
    raw["result"]["candidates"].clear()
    clean = png()
    text_chunk = b"tEXtComment\0" + SECRET.encode()
    extra = struct.pack(">I", len(text_chunk) - 4) + text_chunk + struct.pack(">I", zlib.crc32(text_chunk))
    store.observe(vision(1, chat=SECRET, previewUrl=SECRET, reason=SECRET),
                  image_png=clean[:33] + extra + clean[33:] + SECRET.encode())
    store.observe(event("runtime", faces=["AH"], message=SECRET), image_png=clean)
    store.observe(vision(2, faces=["QH"], target_faces=["QH"]), image_png=clean)
    manifest, rows, saved, members = inspect(store.export(store.mark(), tmp_path / "clean.zip"))
    assert saved["view"]["hand"] == [0x35, 0x135, 0x4B]
    assert len(saved["result"]["candidates"]) == 2
    for value in (SECRET, SESSION, GAME, REQUEST, "opponent_hands", "Authorization", "ca_private_key"):
        assert all(value.encode() not in data for data in members.values())
    assert all("QH" not in json.dumps(row) and "AH" not in json.dumps(row) for row in rows)
    assert next(r for r in rows if r.get("frame_seq") == 2)["image_status"] == "unverified_hand"
    frame, = manifest["frames"]
    pixels = cv2.imdecode(np.frombuffer(members[frame["member"]], np.uint8), cv2.IMREAD_COLOR)
    assert pixels.shape == (84, 136, 3)
    assert pixels[5, 5].tolist() == [100, 100, 100]
    assert pixels[0, 0].tolist() == pixels[7, 7].tolist() == pixels[10, 40].tolist() == [0, 0, 0]


@pytest.mark.parametrize(("change", "data", "reason"), [
    ({"crop_box": [0, 0, 600, 400]}, png(), "unsafe_geometry"),
    ({"corners": []}, png(), "unsafe_geometry"),
    ({"corners": [[172, 260, 200, 310]] * 3}, png(), "unsafe_geometry"),
    ({"crop_box": [343, 316, 478, 400]}, png(), "invalid_png"),
    ({}, b"abcdef", "invalid_png"),
    ({}, png()[:40], "invalid_png"),
    ({}, b"A" * (1024 * 1024 + 1), "image_limit"),
    ({"status": "waiting", "reason": "hand_obscured"}, png(), "unverified_hand"),
    ({"request_id": "stale"}, png(), "unverified_hand"),
], ids=("full-window", "no-corners", "outside-crop", "wrong-size", "not-png",
        "truncated", "oversize", "waiting", "stale-request"))
def test_crop_refusals_retain_reason_and_event(store, tmp_path, change, data, reason):
    store.observe(event("model_ready"), source=source())
    store.observe(vision(5, **change), image_png=data)
    m, rows, _, members = inspect(store.export(store.mark(), tmp_path / "issue.zip"))
    assert set(members) == {"manifest.json", "source.json", "events.jsonl", "摘要.txt"}
    assert m["image_omissions"] == {reason: 1}
    assert rows[1]["frame_seq"] == 5 and rows[1]["image_status"] == reason
    assert not m["reconstruction"]["hand_crops_available"]


def test_deferred_missing_sources_and_wrong_turn_are_distinct(store, tmp_path):
    assert store.mark() is None
    store.observe(event("runtime"))
    store.observe(event("turn", my_seat=1, current_seat=2))
    wrong_turn = source()
    wrong_turn["view"]["current_seat"] = 3
    store.observe(event("model_ready"), source=wrong_turn)
    assert store.list_cases() == []
    store.observe(event("deferred", reason="LIVE_DECLARATION_AMBIGUOUS", request_id=""))
    store.observe(event("cleared", request_id="", reason="turn_changed"))
    m, rows, saved, _ = inspect(store.export(store.mark(), tmp_path / "deferred.zip"))
    assert rows[0]["reason"] == "LIVE_DECLARATION_AMBIGUOUS" and m["turn_ended"]
    assert saved == {} and set(m["reconstruction"]["missing_source"]) == {"view", "result", "declared_facts"}
    assert not m["reconstruction"]["model_input_complete"] and not m["published"]
    assert m["omissions"]["candidates"] == "no_accepted_candidates"
    assert m["omissions"]["vision"] == "no_vision_event"
    assert m["omissions"]["display"] == "no_display_acknowledgment"


def test_input_count_limit_invalid_result_and_continuity(store, tmp_path):
    raw = source()
    raw["view"]["public_history"] = [None] * 10001
    raw["result"]["game_id"] = "another-game"
    store.observe(event("submitted"), source=raw)
    m, _, saved, _ = inspect(store.export(store.mark(), tmp_path / "limits.zip"))
    assert m["inputs"]["view"] == {"error": "source_limit", "input_count": 10001, "saved_count": 0}
    assert m["inputs"]["result"]["error"] == "identity_mismatch"
    assert m["inputs"]["declared_facts"]["error"] == "view_missing" and saved == {}
    raw = source()
    raw["declared_facts"]["transport_value"] = False
    store.observe(event("model_ready"), source=raw)
    m, _, saved, _ = inspect(store.export(store.mark(), tmp_path / "gap.zip"))
    assert saved["declared_facts"]["transport_value"] is False
    assert not m["reconstruction"]["model_input_complete"]


def test_verified_public_declarations_and_pass_survive_a_second_request(store, tmp_path):
    played = (0x35, 0x45, 0x25, 0x39, 0x49)
    declaration = PublicDeclaration("FULL_HOUSE", (5, 9), 5, None, 5, played,
                                    (WildAssignment(0x25, 5, "HEARTS", False),),
                                    canonical_action_cards=played)
    history = PublicAction(1, 1, "play", played, combo_type=5, next_player=0)
    hand = tuple(c for c in full_deck() if c not in played)[:27]
    view = CanonicalPublicGameView(SESSION, GAME, 9, 0, 0, 1, 2, 5, 0, hand, (27, 22, 27, 27),
                                   (history,), history, free_lead=False)
    facts = DeclaredFacts(DECLARED_FACTS_SCHEMA, CurrentWinningDeclarationFact("known", declaration),
                          (ActionDeclarationFact(1, "known", declaration),),
                          "synthetic_normal_entry", "known", "known", True, True)
    result = CanonicalAdviceResult(*view.key, REQUEST, provider="danks_v3", model_version=MODEL,
                                   score_kind=SCORE, model_fingerprint=DIGEST,
                                   candidates=(AdviceCandidate((), "pass", "不出", 0.125, (), SCORE),))
    validate_advice_for_view(view, result, declared_facts=facts)
    store.observe(event("model_ready"), source={"view": view.to_dict(), "result": result.to_dict(),
                                                 "declared_facts": facts.to_dict()})
    store.observe(event("display", status="pass", candidate_index=0, frame_seq=81, target_faces=[],
                        target_slots=[], selected_slots=[]))
    second_request = "another-private-request"
    store.observe(event("submitted", request_id=second_request))
    error = CanonicalAdviceResult(*view.key, second_request, provider="danks_v3", model_version=MODEL,
                                  score_kind=SCORE, status="error", error_code="MODEL_TIMEOUT",
                                  error_message=SECRET, model_fingerprint=DIGEST)
    store.observe(event("model_error", request_id=second_request, reason="MODEL_TIMEOUT"),
                  source={"result": error.to_dict()})
    m, rows, saved, members = inspect(store.export(store.mark(), tmp_path / "second-request.zip"))
    assert m["reconstruction"]["model_input_complete"] and m["counts"]["superseded_requests"] == 1
    assert m["omissions"]["candidates"] == "MODEL_TIMEOUT"
    assert saved["declared_facts"] == facts.to_dict()
    DeclaredFacts.from_dict(saved["declared_facts"]).validate_for_view(
        CanonicalPublicGameView.from_dict(saved["view"]))
    assert rows[0]["candidates"][0]["kind"] == "pass" and rows[1]["target_slots"] == []
    assert rows[0]["request_id"] == rows[1]["request_id"] != m["request_id"]
    assert rows[2]["request_id"] == rows[3]["request_id"] == saved["result"]["request_id"] == m["request_id"]
    assert saved["result"]["status"] == "error" and saved["result"]["error_message"] == ""
    assert all(second_request.encode() not in part and SECRET.encode() not in part for part in members.values())


def test_distinct_crops_limited_references_stay_valid(store, tmp_path):
    store.observe(event("model_ready"), source=source())
    for i in range(1, 11):
        store.observe(vision(i, selected_slots=[1] if i % 2 else [2]), image_png=png(i))
    m, rows, _, members = inspect(store.export(store.mark(), tmp_path / "crops.zip"))
    assert len(m["frames"]) == 6
    assert m["image_omissions"]["frame_limit"] == 4
    # Frame 2 is the first observation after the automatic mismatch. Frame 9
    # is the nearest observation before the marked frame 10. Both have a
    # measured diagnostic role when six slots cannot hold every recent image.
    saved = {f["frame_seq"]: f["sha256"] for f in m["frames"]}
    assert len(saved) == len(set(saved.values())) == 6 and list(saved) == sorted(saved)
    assert {1, 2, 9, 10} <= set(saved) <= set(range(1, 11))
    fault, mark = m["capture_window"]["triggers"]
    for incident, cause, required in (
        (fault, "selection_mismatch", {("trigger", 1), ("after", 2)}),
        (mark, "mark", {("before", 9), ("trigger", 10)}),
    ):
        assert incident["cause"] == cause
        assert {(r["role"], r["frame_seq"]) for r in incident["frames"]} >= required
        assert all(saved[r["frame_seq"]] == r["sha256"] for r in incident["frames"])
    assert all(f"frames/{r['image_sha256']}.png" in members for r in rows if "image_sha256" in r)
    assert sum(r.get("image_status") == "frame_limit" for r in rows) == 4


def test_many_frames_compact_and_retention(store, tmp_path):
    for version in range(12):
        store.observe(event("turn", version))
    for i in range(14400):
        store.observe(event("vision", 11, frame_seq=i + 1, status="waiting", reason="waiting_frame"))
    store.observe(event("cleared", 11, reason="turn_changed"))
    entries = store.list_cases()
    assert [e["state_version"] for e in entries] == list(range(11, 3, -1))
    output = store.export(entries[0]["id"], tmp_path / "compact.zip")
    m, rows, _, _ = inspect(output)
    wait, = [r for r in rows if r["kind"] == "vision"]
    assert wait["count"] == m["counts"]["waiting_vision_events"] == 14400
    assert (wait["frame_seq"], wait["last_frame_seq"]) == (1, 14400)
    assert m["reconstruction"]["timeline_complete"] and output.stat().st_size < 16000
    assert all(f.stat().st_size <= 4 * 1024**2 for f in (tmp_path / "cases").glob("*.case"))
    assert sum(f.stat().st_size for f in (tmp_path / "cases").iterdir()) <= 32 * 1024**2
    store.close()
    path = tmp_path / "cases" / (entries[0]["id"] + ".case")
    old = time.time() - 7 * 86400 - 1
    os.utime(path, (old, old))
    restarted = HandCaseStore(tmp_path / "cases")
    try:
        assert restarted.mark() == entries[1]["id"] and not path.exists()
        with pytest.raises(KeyError):
            restarted.export(entries[0]["id"], tmp_path / "expired.zip")
    finally:
        restarted.close()


def test_bounded_queue_and_click_barriers_while_disk_is_stalled(store, tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    real_write = hand_cases._atomic_write

    def stall(path, data, **kwargs):
        if path.suffix == ".case":
            entered.set()
            assert release.wait(10)
        real_write(path, data, **kwargs)

    monkeypatch.setattr(hand_cases, "_atomic_write", stall)
    store.observe(event("turn", 1))
    try:
        assert entered.wait(5)
        for i in range(600):
            store.observe(event("vision", 1, frame_seq=i + 1, status="waiting",
                                reason="waiting_frame" if i % 2 else "resizing"))
        latest = store.mark_async()
        at_click = store.list_cases_async()
        store.observe(event("turn", 2))
        second = store.mark_async()
        excess = [store.list_cases_async() for _ in range(20)]
        assert not latest.done() and not second.done()
        assert any(f.done() and isinstance(f.exception(), OSError) for f in excess)
    finally:
        release.set()
    one, two = latest.result(5), second.result(5)
    assert one != two and [r["id"] for r in at_click.result(5)] == [one]
    m, rows, _, _ = inspect(store.export_async(one, tmp_path / "first.zip").result(5))
    assert m["marked"] and m["state_version"] == 1 and m["counts"]["queue_dropped"] > 0
    assert m["counts"]["queue_dropped_vision"] + m["counts"]["vision_events"] == 600
    assert next(r for r in reversed(rows) if r["kind"] == "vision")["last_frame_seq"] == 600


def test_failed_atomic_replace_keeps_last_commit_and_retry_succeeds(store, tmp_path, monkeypatch):
    store.observe(event("turn"))
    case_id = store.list_cases()[0]["id"]
    path = tmp_path / "cases" / f"{case_id}.case"
    previous = path.read_bytes()
    original = os.replace

    def fail_case(src, dst):
        if dst == path:
            raise OSError("private-filename-disk-full")
        original(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_case)
        store.observe(event("model_error", reason="MODEL_TIMEOUT"))
        with pytest.raises(OSError, match="hand case I/O failed"):
            store.mark_async().result(5)
        assert path.read_bytes() == previous
        assert not list(path.parent.glob("*.tmp"))
    assert store.mark() == case_id
    m, rows, _, _ = inspect(store.export(case_id, tmp_path / "retry.zip"))
    assert m["counts"]["write_failures"] >= 1 and m["marked"]
    assert sum(r["kind"] == "mark" for r in rows) == 1
    assert next(r for r in rows if r["kind"] == "model_error")["reason"] == "MODEL_TIMEOUT"


def test_corrupt_case_traversal_and_export_failure_are_isolated(store, tmp_path):
    store.observe(event("turn", 1))
    first = store.mark()
    store.observe(event("turn", 2))
    second = store.mark()
    store.close()
    (tmp_path / "cases" / ".hc-write-orphan.tmp").write_bytes(b"unfinished")
    case = tmp_path / "cases" / f"{second}.case"
    with zipfile.ZipFile(case, "a") as archive:
        archive.writestr("private.txt", SECRET)
    recovered = HandCaseStore(tmp_path / "cases")
    try:
        assert not list(case.parent.glob("*.tmp"))
        assert [r["id"] for r in recovered.list_cases()] == [first]
        assert recovered.mark() == first
        dest = tmp_path / "untouched.zip"
        dest.write_bytes(b"previous export")
        for bad in (second, "../" + first):
            with pytest.raises(ValueError):
                recovered.export(bad, dest)
            assert dest.read_bytes() == b"previous export"
        with pytest.raises(OSError):
            recovered.export(first, dest / "cannot-create.zip")
        assert recovered.export(first, dest) == dest
        assert "private.txt" not in inspect(dest)[3]
    finally:
        recovered.close()


def test_actual_image_bytes_trigger_four_mib_rotation(store, tmp_path):
    raw = source()
    # A full, canonical two-deck opening has no played history and reconciles
    # to 27 per seat. Use a real candidate in this particular hand.
    hand = list(full_deck()[:27])
    raw["view"].update(hand=hand, remaining=[27] * 4)
    single = raw["result"]["candidates"][0]
    single.update(cards=[hand[0]], claim=[], claim_kind="")
    raw["result"]["candidates"] = [single]
    store.observe(event("model_ready"), source=raw)
    faces = [printed_face(code) for code in hand]
    scale = 2152 / 861
    corners = [[round(x * scale), round(341 * scale), round((x + 28) * scale), round(396 * scale)]
               for j in range(27) for x in [32.5 + 28 * j]]
    box = [corners[0][0] - 4, corners[0][1] - 4, corners[-1][2] + 4, corners[0][3] + 4]
    rng = np.random.default_rng(117)
    input_bytes = 0
    for frame in range(1, 7):
        pixels = rng.integers(0, 256, (box[3] - box[1], box[2] - box[0], 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        assert ok and encoded.nbytes < 1024**2
        input_bytes += encoded.nbytes
        store.observe(vision(frame, faces=faces, width=2152, height=1210, corners=corners, crop_box=box,
                             target_faces=[faces[0]], selected_slots=[], target_slots=[1]),
                      image_png=encoded.tobytes())
        store.list_cases()  # Exercise the durable size bound independently of queue pressure.
    dest = store.export(store.mark(), tmp_path / "large.zip")
    m, rows, _, files_in_zip = inspect(dest)
    assert input_bytes > 4 * 1024**2 >= dest.stat().st_size + 32
    assert m["image_omissions"]["case_bytes"] > 0 and 0 < len(m["frames"]) < 6
    assert m["frames"][-1]["frame_seq"] == 6 and m["reconstruction"]["model_input_complete"]
    for row in rows:
        if "image_sha256" in row:
            assert f"frames/{row['image_sha256']}.png" in files_in_zip


def test_combined_byte_retention_can_precede_count_limit(store, tmp_path, monkeypatch):
    store.observe(event("turn", 1))
    first = store.mark()
    path = tmp_path / "cases" / f"{first}.case"
    allowance = int(2.6 * path.stat().st_size)
    monkeypatch.setattr(hand_cases, "_STORE_BYTES", allowance)
    for v in (2, 3, 4):
        store.observe(event("turn", v))
        store.mark()
    entries = store.list_cases()
    assert [r["state_version"] for r in entries] == [4, 3]
    assert sum(f.stat().st_size for f in path.parent.iterdir()) <= allowance
    with pytest.raises(KeyError):
        store.export(first, tmp_path / "old.zip")


def test_build_identity_is_capture_time_background_evidence(store, tmp_path, monkeypatch):
    glyphs = files("guance.infrastructure.vision").joinpath("hand_glyphs.json").read_bytes()
    executable_sha = hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest()
    measured_by = []
    original = hashlib.file_digest

    def measure(stream, algorithm):
        measured_by.append(threading.get_ident())
        return original(stream, algorithm)

    # Exercise the frozen-executable branch using this process's actual binary.
    hand_cases._measure_build.cache_clear()
    try:
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(hashlib, "file_digest", measure)
        store.observe(event("turn", 1))
        store.observe(event("turn", 2))
        store.close()
        assert len(measured_by) == 1 and measured_by[0] != threading.get_ident()
        monkeypatch.setattr(sys, "frozen", False)
        restarted = HandCaseStore(tmp_path / "cases")
        try:
            case_id = restarted.mark()
            m, _, _, _ = inspect(restarted.export(case_id, tmp_path / "build.zip"))
        finally:
            restarted.close()
        assert len(measured_by) == 1
        assert m["build"] == {
            "app_version": __version__, "build_kind": "frozen_executable", "frozen": True,
            "build_sha256": executable_sha, "executable_sha256": executable_sha,
            "glyph_sha256": hashlib.sha256(glyphs).hexdigest(), "template_format": 1,
            "python_version": sys.version.split()[0], "omissions": {},
        }
    finally:
        hand_cases._measure_build.cache_clear()


def test_async_export_snapshot_cancellation_and_fifo_shutdown(store, tmp_path, monkeypatch):
    store.observe(event("turn"))
    case_id = store.mark()
    entered, release = threading.Event(), threading.Event()
    real_write = hand_cases._atomic_write
    before_path, after_path = tmp_path / "before.zip", tmp_path / "after.zip"

    def stall_export(path, data, **kwargs):
        if path == before_path:
            entered.set()
            assert release.wait(10)
        real_write(path, data, **kwargs)

    monkeypatch.setattr(hand_cases, "_atomic_write", stall_export)
    before = store.export_async(case_id, before_path)
    try:
        assert entered.wait(5)
        cancelled = store.export_async(case_id, tmp_path / "cancelled.zip")
        assert cancelled.cancel()
        store.observe(event("cleared", reason="turn_changed"))
        after = store.export_async(case_id, after_path)
        closing = threading.Thread(target=store.close)
        closing.start()
    finally:
        release.set()
    closing.join(5)
    assert not closing.is_alive() and cancelled.cancelled()
    assert not (tmp_path / "cancelled.zip").exists()
    first, second = inspect(before.result(5)), inspect(after.result(5))
    assert not first[0]["turn_ended"] and second[0]["turn_ended"]
    assert first[1][-1]["kind"] == "mark" and second[1][-1]["kind"] == "cleared"
    with pytest.raises(ValueError, match="closed"):
        store.list_cases_async().result(1)


def test_hand_row_and_grid_reject_wrong_native_transforms(store, tmp_path):
    store.observe(event("model_ready"), source=source())
    ok = vision(1)
    store.observe(ok, image_png=png())
    for seq, (dx, dy) in enumerate(((0, -117), (0, 35), (-75, 0)), 2):
        def shifted(box):
            x, y, r, b = box
            return [x + dx, y + dy, r + dx, b + dy]
        store.observe({**ok, "frame_seq": seq, "crop_box": shifted(ok["crop_box"]),
                       "corners": [shifted(box) for box in ok["corners"]]}, image_png=png(seq))
    for seq, change in enumerate((
        {"height": 610}, {"width": 1180},
        {"corners": [ok["corners"][1], ok["corners"][0], ok["corners"][2]]},
        {"corners": [ok["corners"][0], ok["corners"][0], ok["corners"][2]]},
        {"corners": [[346, 320, 384, 375], *ok["corners"][1:]]},
        {"crop_box": [300, 316, 478, 400]}, {"selected_slots": [2]},
    ), 5):
        store.observe({**ok, "frame_seq": seq, **change}, image_png=png(seq))
    m, rows, _, members = inspect(store.export(store.mark(), tmp_path / "layout.zip"))
    assert len(m["frames"]) == 1 and m["frames"][0]["frame_seq"] == 1
    assert set(members) == {"events.jsonl", "source.json", "manifest.json", "摘要.txt", m["frames"][0]["member"]}
    bad = [r for r in rows if r["kind"] == "vision" and r["frame_seq"] > 1]
    assert sum(r["count"] for r in bad) == 10
    assert {r["image_status"] for r in bad} == {"unsafe_geometry", "selection_geometry_mismatch"}
    assert all("image_sha256" not in r and "crop_box" not in r for r in bad)


@pytest.mark.parametrize(("changes", "error"), [
    ({"selected_slots": [19], "target_slots": [22]}, "invalid_slots"),
    ({"selected_slots": [-1]}, "invalid_selected_slots"),
    ({"target_slots": [1, 1]}, "invalid_target_slots"),
    ({"selected_slots": [True]}, "invalid_selected_slots"),
    ({"target_faces": ["5C"]}, "target_mismatch"),
    ({"target_slots": [2]}, "target_slots_mismatch"),
    ({"candidate_rank": 2, "candidate_index": 0}, "invalid_candidate"),
    ({"candidate_count": 4}, "invalid_candidate"),
    ({"candidate_index": 3}, "invalid_candidate"),
    ({"candidate_index": [0]}, "invalid_candidate_index"),
    ({"status": "pass"}, "target_mismatch"),
    ({"faces": ["5C", "5C", "JD*"]}, "invalid_faces"),
    ({"request_id": "expired-request-id"}, "unverified_hand"),
], ids=("beyond-hand", "negative", "duplicate", "boolean", "wrong-target-faces",
        "wrong-target-slot", "rank-index-disagree", "wrong-count", "index-beyond-candidates",
        "malformed-index", "pass-with-play", "invalid-face", "stale-identity"))
def test_display_validates_slots_for_its_specific_hand_and_candidate(store, tmp_path, changes, error):
    store.observe(event("model_ready"), source=source())
    store.observe(vision(11), image_png=png())
    display = {**vision(11), "kind": "display", "display_width": 640, "display_height": 90, **changes}
    store.observe(display)
    m, rows, _, _ = inspect(store.export(store.mark(), tmp_path / "display.zip"))
    bad, = [r for r in rows if r["kind"] == "display"]
    assert bad["evidence_error"] == m["latest"]["display"]["evidence_error"] == error
    assert bad["target_slots"] == bad["selected_slots"] == bad["faces"] == []
    assert not m["published"] and m["latest"]["vision"]["target_slots"] == [3]


def test_wrong_duplicate_target_and_level_marking_are_annotated(store, tmp_path):
    raw = source()
    raw["result"]["candidates"][0].update(cards=[0x35], claim=[5])
    store.observe(event("model_ready"), source=raw)
    store.observe(vision(1, selected_slots=[2], target_slots=[1], target_faces=["5C"]), image_png=png())
    store.observe(vision(2, selected_slots=[2], target_slots=[2], target_faces=["5C"]), image_png=png())
    m, rows, _, _ = inspect(store.export(store.mark(), tmp_path / "duplicates.zip"))
    assert rows[1]["evidence_error"] == "target_slots_mismatch" and rows[2]["comparison"] == "match"
    assert [f["frame_seq"] for f in m["frames"]] == [2]
    raw = source(10)
    raw["view"].update(level=11, hand=[0x35, 0x135, 0x2B])
    raw["result"]["candidates"][0].update(cards=[0x2B])
    store.observe(event("model_ready", 10), source=raw)
    store.observe(vision(3, version=10, faces=["5C", "5C", "JH"], target_faces=["JH"]), image_png=png())
    store.observe(vision(4, version=10, faces=["5C", "5C", "JH*"], target_faces=["JH"]), image_png=png())
    m, rows, _, _ = inspect(store.export(store.mark(), tmp_path / "level.zip"))
    assert rows[1]["evidence_error"] == "unverified_hand" and rows[2]["image_status"] == "retained"
    assert [f["frame_seq"] for f in m["frames"]] == [4]


def test_typed_model_annotations_preserve_replay_and_drop_arbitrary_values(store, tmp_path):
    raw = source()
    result = raw["result"]
    meta = {"strategy": SECRET, "runtime": [SECRET], "provider": SECRET, "model_sha256": SECRET,
            "score_kind": SECRET, "input_contract": {"value": SECRET}, "test_only": 1,
            "backend": "torch", "action_version": "danks.action.v1", "legacy": False}
    result.update(metadata=meta, model_version=SECRET, score_kind=SECRET)
    for candidate in result["candidates"]:
        candidate.update(metadata=meta, claim_kind=SECRET, score_kind=SECRET, label=SECRET)
    store.observe(event("model_ready"), source=raw)
    m, rows, saved, members = inspect(store.export(store.mark(), tmp_path / "annotations.zip"))
    safe_meta = {"backend": "torch", "action_version": "danks.action.v1", "legacy": False}
    assert saved["result"]["metadata"] == safe_meta
    assert all(c["metadata"] == safe_meta for c in saved["result"]["candidates"])
    assert rows[0]["candidates"] == saved["result"]["candidates"] and m["inputs"]["result"]["description_redacted"]
    assert [(c["rank"], c["cards"], c["score"], c["claim"]) for c in saved["result"]["candidates"]] == [
        (1, [0x4B], 1.75, [11]), (2, [0x35, 0x135], -0.25, [])]
    assert saved["result"]["model_fingerprint"] == DIGEST
    assert all(SECRET.encode() not in data for data in members.values())
    validate_advice_for_view(CanonicalPublicGameView.from_dict(saved["view"]),
                             decode_canonical_advice(saved["result"]),
                             declared_facts=DeclaredFacts.from_dict(saved["declared_facts"]))


def test_reopening_old_signed_case_rechecks_frames_slots_and_metadata(store, tmp_path):
    store.observe(event("model_ready"), source=source())
    store.observe(vision(1), image_png=png())
    store.observe(vision(2), image_png=png(80))
    store.observe({**vision(3), "kind": "display"})
    case_id = store.mark()
    m, rows, saved, members = inspect(store.export(case_id, tmp_path / "valid.zip"))
    store.close()
    # Recreate the former persisted wire format with a previously admitted
    # shifted synthetic crop, invalid pending display and free-form metadata.
    del m["validation_version"]
    frame = m["frames"][1]
    row = next(r for r in rows if r.get("image_sha256") == frame["sha256"])
    for record in (row, frame):
        for rect in [record["crop_box"], *record["corners"]]:
            rect[1] -= 95
            rect[3] -= 95
    next(r for r in rows if r["kind"] == "display").update(target_slots=[22], selected_slots=[19])
    saved["result"]["metadata"]["strategy"] = SECRET
    saved["result"]["candidates"][0]["metadata"]["runtime"] = SECRET
    rows[0]["candidates"][0]["metadata"]["runtime"] = SECRET
    members["manifest.json"] = json.dumps(m).encode()
    members["source.json"] = json.dumps(saved).encode()
    members["events.jsonl"] = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    data = packed.getvalue()
    directory = tmp_path / "cases"
    key = (directory / ".hand-case-key").read_bytes()
    (directory / f"{case_id}.case").write_bytes(hmac.digest(key, case_id.encode() + data, "sha256") + data)
    reopened = HandCaseStore(directory)
    try:
        m, rows, _, members = inspect(reopened.export(case_id, tmp_path / "migrated.zip"))
        assert reopened.list_cases()[0]["id"] == reopened.mark() == case_id
    finally:
        reopened.close()
    assert m["validation_version"] == 2 and m["marked"] and len(m["frames"]) == 1
    assert m["frames"][0]["frame_seq"] == 1 and m["image_omissions"]["unsafe_geometry"] >= 1
    assert m["latest"]["display"]["evidence_error"] == "invalid_slots"
    assert not m["published"] and all(SECRET.encode() not in part for part in members.values())
    assert all(22 not in r.get("target_slots", []) and 19 not in r.get("selected_slots", []) for r in rows)


@pytest.mark.parametrize(
    "model_version",
    [
        "danks_v4_schema_v2-v46-r2-iter02",
        "danks_v4_schema_v2-v46-r2-iter03",
    ],
)
def test_danks_v46_r2_model_versions_preserved_without_redaction(store, tmp_path, model_version):
    raw = source()
    v4_meta = {
        "provider": "danks_v4",
        "model_version": model_version,
        "score_kind": "danks_v4_policy_logit",
        "action_version": "danks_v4.action.v1",
        "strategy": "danks-v4-full-action-set",
        "backend": "onnx",
        "runtime": "onnx",
    }
    raw["result"].update(
        provider="danks_v4",
        model_version=model_version,
        score_kind="danks_v4_policy_logit",
        metadata=dict(v4_meta),
    )
    for cand in raw["result"]["candidates"]:
        cand.update(
            score_kind="danks_v4_policy_logit",
            metadata={"model_version": model_version},
        )
    store.observe(event("model_ready"), source=raw)
    m, rows, saved, _ = inspect(store.export(store.mark(), tmp_path / f"{model_version}.zip"))
    assert not m["inputs"]["result"].get("description_redacted")
    assert saved["result"]["provider"] == "danks_v4"
    assert saved["result"]["model_version"] == model_version
    assert saved["result"]["metadata"]["model_version"] == model_version
    assert all(c["metadata"]["model_version"] == model_version for c in saved["result"]["candidates"])
    assert rows[0]["candidates"] == saved["result"]["candidates"]
    validate_advice_for_view(
        CanonicalPublicGameView.from_dict(saved["view"]),
        decode_canonical_advice(saved["result"]),
        declared_facts=DeclaredFacts.from_dict(saved["declared_facts"]),
    )


def test_unlisted_danks_v4_model_version_remains_redacted(store, tmp_path):
    raw = source()
    unlisted = "danks_v4_schema_v2-unlisted-secret"
    raw["result"].update(
        provider="danks_v4",
        model_version=unlisted,
        score_kind="danks_v4_policy_logit",
        metadata={"provider": "danks_v4", "model_version": unlisted},
    )
    raw["result"]["candidates"][0]["metadata"] = {"model_version": unlisted}
    store.observe(event("model_ready"), source=raw)
    m, _, saved, members = inspect(store.export(store.mark(), tmp_path / "unlisted-v4.zip"))
    assert m["inputs"]["result"]["description_redacted"] is True
    assert saved["result"]["model_version"] == "unrecorded"
    assert "model_version" not in saved["result"]["metadata"]
    assert "model_version" not in saved["result"]["candidates"][0]["metadata"]
    assert all(unlisted.encode() not in data for data in members.values())


@pytest.mark.parametrize(
    "model_version",
    [
        "danks_v5_schema_v3",
        "danks_v5_schema_v3-v50-r4-iter03-a100",
        "danks_v5_schema_v3-v51-dual-u0080",
    ],
)
def test_danks_v5_model_versions_preserved_without_redaction(store, tmp_path, model_version):
    raw = source()
    v5_meta = {
        "provider": "danks_v5",
        "model_version": model_version,
        "score_kind": "danks_v5_policy_logit",
        "action_version": "danks_v5.action.v1",
        "strategy": "danks-v5-full-action-set",
        "backend": "onnx",
        "runtime": "onnx",
    }
    raw["result"].update(
        provider="danks_v5",
        model_version=model_version,
        score_kind="danks_v5_policy_logit",
        metadata=dict(v5_meta),
    )
    for cand in raw["result"]["candidates"]:
        cand.update(
            score_kind="danks_v5_policy_logit",
            metadata={"model_version": model_version},
        )
    store.observe(event("model_ready"), source=raw)
    m, rows, saved, _ = inspect(store.export(store.mark(), tmp_path / f"{model_version}.zip"))
    assert not m["inputs"]["result"].get("description_redacted")
    assert saved["result"]["provider"] == "danks_v5"
    assert saved["result"]["model_version"] == model_version
    assert saved["result"]["metadata"]["model_version"] == model_version
    assert all(c["metadata"]["model_version"] == model_version for c in saved["result"]["candidates"])
    assert rows[0]["candidates"] == saved["result"]["candidates"]
    validate_advice_for_view(
        CanonicalPublicGameView.from_dict(saved["view"]),
        decode_canonical_advice(saved["result"]),
        declared_facts=DeclaredFacts.from_dict(saved["declared_facts"]),
    )


def test_unlisted_danks_v5_model_version_remains_redacted(store, tmp_path):
    raw = source()
    unlisted = "danks_v5_schema_v3-unlisted-secret"
    raw["result"].update(
        provider="danks_v5",
        model_version=unlisted,
        score_kind="danks_v5_policy_logit",
        metadata={"provider": "danks_v5", "model_version": unlisted},
    )
    raw["result"]["candidates"][0]["metadata"] = {"model_version": unlisted}
    store.observe(event("model_ready"), source=raw)
    m, _, saved, members = inspect(store.export(store.mark(), tmp_path / "unlisted-v5.zip"))
    assert m["inputs"]["result"]["description_redacted"] is True
    assert saved["result"]["model_version"] == "unrecorded"
    assert "model_version" not in saved["result"]["metadata"]
    assert "model_version" not in saved["result"]["candidates"][0]["metadata"]
    assert all(unlisted.encode() not in data for data in members.values())
