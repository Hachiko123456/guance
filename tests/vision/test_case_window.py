"""The case-writer protocol with injected event clocks and masked local pixels."""
import hashlib
import json
import struct
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from guance.infrastructure.case_window import IncidentWindow, WindowEvent, validate_window_manifest

TURN = "hc-" + "1" * 32
R1 = "r-" + "1" * 24
R2 = "r-" + "2" * 24
MS = 1_000_000
UTC = 1_795_706_156_000
MIB = 1024 * 1024


def row(seq, ms, kind="vision", **fields):
    result = {"seq": seq, "monotonic_ns": ms * MS, "utc_ms": UTC + ms, "kind": kind,
              "request_id": R1}
    if kind in {"vision", "display"}:
        result.update(status="ready", frame_seq=seq, epoch=1)
    return {**result, **fields}


def png(value, *, large=False):
    # Valid 8-bit grayscale PNG. The synthetic card patch has a black surround.
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    w, h = (1024, 1000) if large else (10, 4)
    patch = value.to_bytes(4, "big")
    scanline = bytes(4) + patch + bytes(w - 7)
    pixels = bytes(w + 1) + scanline * (h - 2) + bytes(w + 1)
    header = struct.pack(">2I5B", w, h, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
            chunk(b"IDAT", zlib.compress(pixels, 0 if large else 3)) + chunk(b"IEND", b""))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def submit(window, record, data=None, *, turn=TURN):
    event = WindowEvent.from_row(turn, record)
    assert event is not None
    return window.observe(event, sha256=digest(data) if data is not None else None, masked_png=data)


def check_snapshot(window, **kwargs):
    manifest, images = window.snapshot(**kwargs)
    assert len(images) <= 6
    assert all(type(png_bytes) is bytes and digest(png_bytes) == sha for sha, png_bytes in images.items())
    refs = [*manifest["representatives"], *(r for i in manifest["triggers"] for r in i["frames"])]
    assert {r["sha256"] for r in refs} == images.keys()
    json.dumps(manifest, allow_nan=False)
    return manifest, images


def test_late_mark_inclusive_15s_and_5s_with_original_camera_times():
    w = IncidentWindow(TURN)
    for seq, ms in enumerate((0, 999, 1000, 7000, 15500, 15999), 1):
        assert submit(w, row(seq, ms), png(seq))
    assert submit(w, row(7, 16000, "mark", frame_seq=6))
    for seq, ms in ((8, 16001), (9, 20000), (10, 21000)):
        # Wall time can move backwards while monotonic time orders the observations.
        assert submit(w, row(seq, ms, utc_ms=UTC - seq), png(seq))
    assert submit(w, row(11, 21000, monotonic_ns=21000 * MS + 1), png(11))
    w.close()
    manifest, images = check_snapshot(w)
    incident, = manifest["triggers"]
    assert (manifest["pre_ms"], manifest["post_ms"]) == (15000, 5000)
    assert (incident["end"], incident["observed_frames"]) == ("elapsed", 7)
    assert (incident["observed_pre_ms"], incident["observed_post_ms"]) == (15000, 5000)
    assert incident["partial_reasons"] == ["frame_limit"]
    refs = {r["frame_seq"]: r for r in incident["frames"]}
    assert len(images) == 6
    assert refs.keys() >= {3, 5, 6, 8, 10}
    assert not refs.keys() & {1, 2, 11}
    assert refs[6] == {"role": "trigger", "sha256": digest(png(6)), "seq": 6, "frame_seq": 6,
                       "monotonic_ns": 15999 * MS, "utc_ms": UTC + 15999, "epoch": 1, "request_id": R1}
    assert refs[5]["role"] == "before" and refs[8]["role"] == "after" and refs[10]["utc_ms"] == UTC - 10
    assert (incident["retained_start_ns"], incident["retained_end_ns"]) == (1000 * MS, 21000 * MS)


def test_static_scene_reuses_bytes_but_requires_real_frames_for_coverage():
    w = IncidentWindow(TURN)
    data = png(42)
    for seq in range(1, 22):
        submit(w, row(seq, (seq - 1) * 1000), data)
    submit(w, row(22, 20000, "mark", frame_seq=21))
    submit(w, row(23, 23000, frame_seq=21), data)  # candidate redisplay of an old physical frame
    first, = check_snapshot(w)[0]["triggers"]
    assert first["observed_frames"] == 16
    assert first["observed_post_ms"] is None and "no_post_frame" in first["partial_reasons"]
    submit(w, row(24, 25000, frame_seq=22), data)
    manifest, images = check_snapshot(w)
    incident, = manifest["triggers"]
    assert incident["observed_frames"] == 17 and not incident["partial_reasons"]
    assert {r["role"] for r in incident["frames"]} == {"before", "trigger", "after"}
    assert w.retained_bytes == len(data) and images == {digest(data): data}


def test_empty_selection_partial_selection_pass_and_transient_new_hand_are_normal():
    w = IncidentWindow(TURN)
    samples = [
        {"selected_slots": [], "extra": [], "comparison": "mismatch"},
        {"selected_slots": [1], "extra": [], "missing": ["JD"], "comparison": "mismatch"},
        {"status": "pass", "selected_slots": [], "extra": [], "comparison": "match"},
        {"status": "waiting", "reason": "hand_changed"},
        {"status": "waiting", "reason": "confirming_hand"},
        {"status": "ready", "selected_slots": [1], "comparison": "match"},
    ]
    for seq, fields in enumerate(samples, 1):
        data = None if fields.get("status") == "waiting" else png(seq)
        assert submit(w, row(seq, seq * 200, **fields), data)
    manifest, images = check_snapshot(w)
    assert manifest["triggers"] == [] and len(images) == 4
    bad = {"selected_slots": [2], "extra": ["5S"], "comparison": "mismatch"}
    submit(w, row(7, 1400, **bad), png(7))
    submit(w, row(8, 1500, **bad), png(8))
    submit(w, row(9, 1600, "display", frame_seq=8, display_selection_differs_from_frame=True))
    incidents = check_snapshot(w)[0]["triggers"]
    assert [(i["cause"], i["seq"]) for i in incidents] == [("selection_mismatch", 7), ("display_mismatch", 9)]
    assert incidents[0]["frames"][-1]["role"] == "after"
    assert next(f for f in incidents[1]["frames"] if f["role"] == "trigger")["seq"] == 8


def test_long_wait_requires_observed_continuity_and_resets_on_recovery():
    w = IncidentWindow(TURN)
    waiting = {"status": "waiting", "reason": "hand_obscured"}
    submit(w, row(1, 0), png(1))
    for seq, ms in enumerate((1, 1001, 4000, 5000, 6000, 7000, 8000), 2):
        submit(w, row(seq, ms, **waiting))
    submit(w, row(9, 8999, "display", **waiting))
    assert check_snapshot(w)[0]["triggers"] == []
    for seq, ms in ((10, 9000), (11, 9999), (12, 10500)):
        submit(w, row(seq, ms, **waiting))
    submit(w, row(13, 11000), png(2))
    for seq, ms in enumerate(range(12000, 18000, 1000), 14):
        submit(w, row(seq, ms, **waiting))
    first, second = check_snapshot(w)[0]["triggers"]
    assert [(i["cause"], i["monotonic_ns"]) for i in (first, second)] == [
        ("long_wait", 9000 * MS), ("long_wait", 17000 * MS)]
    assert {f["seq"] for f in first["frames"]} == {1, 13}


def test_model_timeout_omissions_early_close_and_detached_snapshots():
    w = IncidentWindow(TURN)
    submit(w, row(1, 100, "model_error", reason="MODEL_TIMEOUT"))
    submit(w, row(2, 101, "model_error", reason="model_timeout"))
    empty, images = check_snapshot(w, now_ns=5100 * MS)
    timeout, = empty["triggers"]
    assert (timeout["cause"], timeout["end"], timeout["observed_start_ns"]) == ("model_timeout", "elapsed", None)
    assert {"no_frames", "no_pre_frame", "no_post_frame"} <= set(timeout["partial_reasons"])
    assert not images and timeout["frames"] == []
    timeout["partial_reasons"].clear()
    # An export watermark cannot commit an end or reject something already in the writer queue.
    assert submit(w, row(3, 5099), png(3))
    assert submit(w, row(4, 5099, "mark"))
    w.close("interrupted")
    assert not submit(w, row(5, 5100), png(5))
    w.close("closed")
    timeout, mark = check_snapshot(w)[0]["triggers"]
    assert timeout["observed_post_ms"] == 4999 and timeout["end"] == "interrupted"
    assert mark["end"] == "interrupted" and "no_post_frame" in mark["partial_reasons"]
    assert mark["frames"][0]["role"] == "before"


def test_just_ended_turn_can_be_marked_at_its_own_boundary_only():
    w = IncidentWindow(TURN)
    submit(w, row(1, 0), png(1))
    submit(w, row(2, 14000), png(2))
    submit(w, row(3, 14500, "cleared", reason="turn_changed"))
    assert not submit(w, row(4, 14600), png(4))
    assert not submit(w, row(5, 14700, "mark", request_id=R2))
    assert not submit(w, row(6, 14800, "mark"), turn="hc-" + "a" * 32)
    assert submit(w, row(7, 15000, "mark", frame_seq=2))
    assert submit(w, row(8, 31000, "mark", frame_seq=2))
    first, late = check_snapshot(w)[0]["triggers"]
    assert first["end"] == "turn_changed" and first["observed_pre_ms"] == 15000
    assert {r["seq"] for r in first["frames"]} == {1, 2}
    assert late["end"] == "turn_changed" and late["frames"] == [] and "no_frames" in late["partial_reasons"]


def test_new_request_and_window_epoch_cut_post_and_reject_stale_callbacks():
    w = IncidentWindow(TURN)
    submit(w, row(1, 0, "submitted"))
    submit(w, row(2, 1000, epoch=7), png(1))
    submit(w, row(3, 1100, "mark"))
    submit(w, row(4, 1200, "submitted", request_id=R2))
    for seq, kind in ((5, "vision"), (6, "model_ready"), (7, "model_error"), (8, "mark")):
        assert not submit(w, row(seq, 1300, kind))
    submit(w, row(9, 1400, request_id=R2, epoch=8), png(2))
    submit(w, row(10, 1500, "mark", request_id=R2))
    submit(w, row(11, 1600, request_id=R2, epoch=9, status="waiting", reason="resizing"))
    assert not submit(w, row(12, 1700, request_id=R2, epoch=8), png(3))
    submit(w, row(13, 1800, request_id=R2, epoch=9), png(4))
    submit(w, row(14, 1900, "mark", request_id=R2))
    submit(w, row(15, 2000, "cleared", request_id="", reason="turn_changed"))
    a, b, c = check_snapshot(w)[0]["triggers"]
    assert [(i["request_id"], i["end"], [r["seq"] for r in i["frames"]]) for i in (a, b, c)] == [
        (R1, "request_changed", [2]), (R2, "window_changed", [9]), (R2, "turn_changed", [13])]


def test_actual_compressed_byte_cap_includes_frozen_images_and_multiple_marks():
    def record():
        window = IncidentWindow(TURN)
        sizes = {}
        for n in range(1, 38):
            data = png(n, large=True)
            sha = digest(data)
            assert 1_000_000 < len(data) <= MIB
            sizes[sha] = len(data)
            seq = n * 2
            submit(window, row(seq, n * 100), data)
            if n in (5, 32):
                submit(window, row(seq + 1, n * 100, "mark", frame_seq=seq))
            assert window.retained_bytes == sum(sizes[s] for s in window.retained_sha256) <= 16 * MIB
        manifest, images = check_snapshot(window)
        assert len(images) == 6 and manifest["counts"]["ring_bytes"] > 0
        first, latest = manifest["triggers"]
        assert "ring_bytes" in latest["partial_reasons"]
        for incident, trigger_number in ((first, 10), (latest, 64)):
            assert {r["role"] for r in incident["frames"]} == {"before", "trigger", "after"}
            assert next(r["frame_seq"] for r in incident["frames"] if r["role"] == "trigger") == trigger_number
        assert list(images)[0] == digest(png(32, large=True))
        surviving = list(images)[:2]
        filtered, kept = check_snapshot(window, surviving=surviving)
        assert set(kept) == set(surviving)
        assert all("archive_budget" in i["partial_reasons"] for i in filtered["triggers"])
        lost, kept = check_snapshot(window, surviving=set())
        assert not kept and all(i["frames"] == [] and i["retained_start_ns"] is None for i in lost["triggers"])
        window.close()
        assert window.retained_bytes == sum(map(len, images.values()))
        return manifest, list(images)

    assert record() == record()


def test_metadata_bounded_with_identical_pixels_and_many_incidents():
    w = IncidentWindow(TURN)
    data = png(1)
    submit(w, row(1, 0, "model_error", reason="timeout"))
    for seq in range(2, 650):
        submit(w, row(seq, 0), data)
    for seq in range(650, 680):
        submit(w, row(seq, 0, "mark"))
    manifest, images = check_snapshot(w)
    retained = manifest["triggers"]
    assert (len(retained), retained[0]["cause"], retained[-1]["seq"]) == (16, "model_timeout", 679)
    assert manifest["counts"]["sample_limit"] == 648 - 512
    assert manifest["counts"]["trigger_limit"] == 31 - 16
    assert "sample_limit" in retained[-1]["partial_reasons"]
    assert w.retained_bytes == len(data) and len(images) == 1


@pytest.mark.parametrize("changes", [
    {"seq": None}, {"seq": False}, {"monotonic_ns": "1000"}, {"utc_ms": -1},
    {"frame_seq": 2**63}, {"epoch": []}, {"request_id": "private-raw-id"}, {"kind": []},
])
def test_corrupt_v1_row_metadata_is_withheld(changes):
    assert WindowEvent.from_row(TURN, {**row(1, 0), **changes}) is None


@pytest.mark.parametrize("changes", [
    {"count": 1}, {"count": True}, {"last_monotonic_ns": None}, {"last_seq": 3},
    {"last_frame_seq": 2}, {"last_utc_ms": []}, {"last_monotonic_ns": 0},
])
def test_corrupt_compacted_endpoints_do_not_manufacture_history(changes):
    record = row(3, 3, count=3, last_seq=8, last_monotonic_ns=90 * MS,
                 last_utc_ms=UTC - 10, last_frame_seq=7)
    assert WindowEvent.from_row(TURN, {**record, **changes}, last=True) is None
    event = WindowEvent.from_row(TURN, record, last=True)
    assert (event.seq, event.frame_seq, event.monotonic_ns, event.utc_ms) == (8, 7, 90 * MS, UTC - 10)
    with pytest.raises(FrozenInstanceError):
        event.seq = 9


def test_invalid_images_or_unverified_rows_never_create_references():
    w = IncidentWindow(TURN)
    good = png(1)
    sha = digest(good)
    inputs = [
        (row(1, 0, "model_ready"), sha, good), (row(2, 0, "display"), sha, good),
        (row(3, 0, status="waiting"), sha, good), (row(4, 0, hand_verified=False), sha, good),
        (row(5, 0, evidence_error="unverified_hand"), sha, good),
        (row(6, 0), sha, bytearray(good)), (row(7, 0), "f" * 64, good),
        (row(8, 0), sha, None), (row(9, 0), None, good), (row(10, 0), sha, b"x" * (MIB + 1)),
        (row(11, 0), digest(b"private"), b"private"), (row(12, 0), digest(good + b"private"), good + b"private"),
    ]
    tag, payload = b"tEXt", b"comment\x00private"
    ancillary = struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))
    annotated = good[:33] + ancillary + good[33:]
    inputs.append((row(13, 0), digest(annotated), annotated))
    for record, supplied_sha, supplied_data in inputs:
        assert w.observe(WindowEvent.from_row(TURN, record), sha256=supplied_sha, masked_png=supplied_data)
    submit(w, row(14, 0, "mark", reason="private", selected_slots=["private"], frame_seq=11))
    manifest, images = check_snapshot(w)
    assert not images and w.retained_bytes == 0 and manifest["counts"]["rejected_images"] == len(inputs)
    assert manifest["triggers"][0]["observed_frames"] == 0 and "private" not in json.dumps(manifest)


def test_close_export_and_late_queued_mark_race_with_one_consistent_result():
    for _ in range(12):
        w = IncidentWindow(TURN)
        submit(w, row(1, 0), png(1))
        submit(w, row(2, 100, "mark"))
        start = threading.Barrier(3)

        def finish():
            start.wait(timeout=5)
            w.close()

        def deliver():
            start.wait(timeout=5)
            return submit(w, row(3, 101), png(2))

        with ThreadPoolExecutor(2) as pool:
            closing, adding = pool.submit(finish), pool.submit(deliver)
            start.wait(timeout=5)
            check_snapshot(w)
            closing.result(timeout=5)
            admitted = adding.result(timeout=5)
        incident, = check_snapshot(w)[0]["triggers"]
        assert incident["end"] == "closed"
        assert [r["seq"] for r in incident["frames"]] == ([1, 3] if admitted else [1])
        assert not submit(w, row(4, 200, "mark"))


def test_public_phase1_sample_replay_uses_only_existing_validated_masked_frames():
    path = Path(__file__).resolve().parents[2] / "release" / "掼策一期诊断样例.zip"
    if not path.is_file():
        pytest.skip("delivered phase-one archive unavailable")
    assert digest(path.read_bytes()) == "bca41bc589c44abd1722e2ef390fb6f2c2be0fff675bc0b28313cd8859df3af7"
    from guance.infrastructure.hand_cases import _native_rows, _safe_png

    with zipfile.ZipFile(path) as archive:
        m = json.loads(archive.read("manifest.json"))
        rows = [json.loads(line) for line in archive.read("events.jsonl").splitlines()]
        archival = {f["sha256"]: archive.read(f["member"]) for f in m["frames"]}
    assert len(archival) == 3
    legacy = validate_window_manifest(m.get("capture_window"), turn_id=m["id"], images=archival, events=rows)
    assert legacy["status"] == "not_recorded" and legacy["partial_reasons"] == ["legacy_window_not_recorded"]
    assert legacy["triggers"] == legacy["representatives"] == []
    window = IncidentWindow(m["id"])
    observations = {}
    for r in rows:
        event = WindowEvent.from_row(m["id"], r)
        assert event is not None
        data = None
        sha = r.get("image_sha256")
        if sha:
            assert r["kind"] == "vision" and not r.get("evidence_error")
            assert _native_rows(r) == r["selected_slots"]
            data = _safe_png(archival[sha], r)
            assert digest(data) == sha
            observations[event.seq] = (r["monotonic_ns"], r["utc_ms"], r["frame_seq"], sha)
        window.observe(event, sha256=sha, masked_png=data)
    window.close("archive_end")
    manifest, images = check_snapshot(window)
    mark, = [i for i in manifest["triggers"] if i["cause"] == "mark"]
    assert any(r["role"] == "trigger" and r["frame_seq"] == 12 for r in mark["frames"])
    assert "window_changed" in mark["partial_reasons"] and images.keys() <= archival.keys()
    for incident in manifest["triggers"]:
        for r in incident["frames"]:
            assert observations[r["seq"]] == (r["monotonic_ns"], r["utc_ms"], r["frame_seq"], r["sha256"])


def portable_case():
    records = [row(1, 0), row(2, 14000), row(3, 15000, "mark", frame_seq=2),
               row(4, 15100), row(5, 20000), row(6, 20100, "cleared", reason="turn_changed")]
    window = IncidentWindow(TURN)
    for r in records:
        data = png(r["seq"]) if r["kind"] == "vision" else None
        if data:
            r.update(image_sha256=digest(data), image_status="retained")
        assert submit(window, r, data)
    window.close()
    report, images = check_snapshot(window)
    return report, images, records


def test_normalize_portable_v2_preserves_proved_pre_trigger_post_and_is_idempotent():
    report, images, records = portable_case()
    report["comment"] = "private"
    report["counts"]["private"] = "private"
    report["triggers"][0]["frames"][0]["label"] = "private"
    before = deepcopy((report, images, records))
    result = validate_window_manifest(report, turn_id=TURN, images=images, events=records)
    assert (report, images, records) == before
    assert "private" not in json.dumps(result) and result["status"] == "recorded"
    assert [(r["seq"], r["role"]) for r in result["triggers"][0]["frames"]] == [
        (1, "before"), (2, "trigger"), (4, "after"), (5, "after")]
    assert all(r["request_id"] == R1 and r["epoch"] == 1 for r in result["triggers"][0]["frames"])
    assert result["partial_reasons"] == result["triggers"][0]["partial_reasons"] == []
    assert validate_window_manifest(result, turn_id=TURN, images=images, events=records) == result
    legacy = validate_window_manifest(None, turn_id=TURN, images=images, events=records)
    assert validate_window_manifest(legacy, turn_id=TURN, images=images, events=records) == legacy


@pytest.mark.parametrize("changes", [
    {"seq": True}, {"request_id": R2}, {"epoch": 4}, {"utc_ms": UTC + 14001},
    {"monotonic_ns": 13999 * MS}, {"frame_seq": 3}, {"role": "after"},
    {"sha256": digest(png(1))}, {"sha256": "private"}, {"role": "private"},
])
def test_import_omits_a_spliced_reference_and_keeps_the_other_proved_frames(changes):
    report, images, records = portable_case()
    report["triggers"][0]["frames"][1].update(changes)
    result = validate_window_manifest(report, turn_id=TURN, images=images, events=records)
    assert result["status"] == "partial" and "unverified_reference" in result["partial_reasons"]
    mark, = result["triggers"]
    assert [r["seq"] for r in mark["frames"]] == [1, 4, 5]
    assert "unverified_reference" in mark["partial_reasons"] and "private" not in json.dumps(result)


@pytest.mark.parametrize("changes", [
    {"seq": 4}, {"seq": True}, {"monotonic_ns": 0}, {"utc_ms": "private"}, {"epoch": False},
    {"frame_seq": 1}, {"cause": "model_timeout"}, {"request_id": R2}, {"reason": "capture_error"},
])
def test_import_requires_the_actual_mark_or_fault_and_its_scope(changes):
    report, images, records = portable_case()
    report["triggers"][0].update(changes)
    result = validate_window_manifest(report, turn_id=TURN, images=images, events=records)
    assert result["status"] == "partial" and result["partial_reasons"] == ["unverified_trigger"]
    assert not result["triggers"] and "private" not in json.dumps(result)


def test_import_lost_image_and_unsupported_coverage_are_recomputed_from_survivors():
    report, images, records = portable_case()
    images.pop(digest(png(1)))
    images[digest(png(5))] = png(8)  # member bytes no longer match their declared digest
    report["triggers"][0].update(end="private", observed_frames=10**100, observed_pre_ms=999999)
    result = validate_window_manifest(report, turn_id=TURN, images=images, events=records)
    mark, = result["triggers"]
    assert result["status"] == "partial" and "private" not in json.dumps(result)
    assert mark["observed_frames"] == 2 and (mark["observed_pre_ms"], mark["observed_post_ms"]) == (1000, 100)
    assert (mark["retained_start_ns"], mark["retained_end_ns"]) == (14000 * MS, 15100 * MS)
    assert [r["seq"] for r in mark["frames"]] == [2, 4]
    assert {"unverified_reference", "unverified_coverage"} <= set(mark["partial_reasons"])
    assert validate_window_manifest(result, turn_id=TURN, images=images, events=records) == result


@pytest.mark.parametrize("boundary", ["request", "epoch", "resize", "turn", "time"])
def test_import_rejects_genuine_image_from_across_a_temporal_or_scope_boundary(boundary):
    report, images, records = portable_case()
    records = records[:3]
    if boundary == "request":
        records.append(row(4, 16000, "submitted", request_id=R2))
    elif boundary == "resize":
        records.append(row(4, 16000, status="waiting", reason="resizing", epoch=1))
    elif boundary == "turn":
        records.append(row(4, 16000, "cleared", reason="turn_changed"))
    next_frame = row(7, 20001 if boundary == "time" else 16100, request_id=R2 if boundary == "request" else R1,
                     epoch=2 if boundary == "epoch" else 1, image_sha256=digest(png(5)))
    records.append(next_frame)
    raw = report["triggers"][0]
    ref = {k: next_frame[k] for k in ("seq", "utc_ms", "monotonic_ns", "frame_seq", "epoch", "request_id")}
    raw["frames"] = raw["frames"][:2] + [{**ref, "role": "after", "sha256": next_frame["image_sha256"]}]
    clean = validate_window_manifest(report, turn_id=TURN, images=images, events=records)
    mark, = clean["triggers"]
    assert [r["role"] for r in mark["frames"]] == ["before", "trigger"]
    assert mark["observed_post_ms"] is None and "unverified_reference" in mark["partial_reasons"]


def test_compacted_v2_endpoints_are_available_and_intermediate_time_is_never_interpolated():
    data = png(2)
    sha = digest(data)
    records = [row(1, 0, image_sha256=sha), row(2, 1000, image_sha256=sha),
               row(3, 3200, image_sha256=sha), row(4, 3500, "mark", frame_seq=3)]
    w = IncidentWindow(TURN)
    for r in records:
        submit(w, r, data if r["kind"] == "vision" else None)
    report, images = check_snapshot(w)
    compact = {**records[0], "count": 3, "last_seq": 3, "last_frame_seq": 3,
               "last_monotonic_ns": 3200 * MS, "last_utc_ms": UTC + 3200}
    clean = validate_window_manifest(report, turn_id=TURN, images=images, events=[compact, records[-1]])
    mark, = clean["triggers"]
    assert [r["seq"] for r in mark["frames"]] == [1, 3]
    assert mark["observed_frames"] == 2 and "unverified_reference" in mark["partial_reasons"]
    assert mark["frames"][1]["role"] == "trigger" and mark["frames"][1]["monotonic_ns"] == 3200 * MS


def test_unmarked_representatives_remain_bound_and_bad_envelopes_fail_closed():
    report, images, records = portable_case()
    w = IncidentWindow(TURN)
    data = png(1)
    submit(w, records[0], data)
    ordinary, one = check_snapshot(w)
    clean = validate_window_manifest(ordinary, turn_id=TURN, images=one, events=records[:1])
    assert clean["triggers"] == [] and clean["representatives"] == ordinary["representatives"]
    wrong_turn = validate_window_manifest(report, turn_id="hc-" + "a" * 32, images=images, events=records)
    assert wrong_turn["triggers"] == [] and "invalid_window" in wrong_turn["partial_reasons"]
    for invalid in ({"version": True}, {"triggers": ["private"] * 17}, {"status": ["private"]}):
        result = validate_window_manifest({**report, **invalid}, turn_id=TURN, images=images, events=records)
        assert result["partial_reasons"] == ["invalid_window"] and "private" not in json.dumps(result)
    for bad_rows in (records * 50, [records[1], records[0]], [{**records[0], "last_monotonic_ns": False}]):
        result = validate_window_manifest(report, turn_id=TURN, images=images, events=bad_rows)
        assert result["partial_reasons"] == ["unverified_events"] and not result["triggers"]


def test_early_v2_without_redundant_scope_annotations_keeps_both_bound_triggers():
    # Shape from the first phase-two normal-entry export. Same-tick vision and
    # mark share an actual physical frame. Both have independent event identities.
    data = png(1)
    sha = digest(data)
    records = [
        row(1, 0, image_sha256=sha), row(2, 3000, image_sha256=sha),
        row(3, 5000, image_sha256=sha, comparison="mismatch", selected_slots=[1], extra=["5C"]),
        row(4, 5000, "mark", frame_seq=3), row(5, 6000, image_sha256=sha),
        row(6, 7000, image_sha256=sha), row(7, 9000, image_sha256=sha), row(8, 12000, image_sha256=sha),
    ]
    w = IncidentWindow(TURN)
    for r in records:
        submit(w, r, data if r["kind"] == "vision" else None)
    report, images = check_snapshot(w)
    for incident in report["triggers"]:
        del incident["evidence_epoch"]
        for ref in incident["frames"]:
            del ref["request_id"], ref["epoch"]
    compact = {**records[4], "count": 4, "last_frame_seq": 8, "last_seq": 8,
               "last_monotonic_ns": 12000 * MS, "last_utc_ms": UTC + 12000}
    result = validate_window_manifest(report, turn_id=TURN, images=images, events=[*records[:4], compact])
    assert [i["cause"] for i in result["triggers"]] == ["selection_mismatch", "mark"]
    for i in result["triggers"]:
        assert {f["role"] for f in i["frames"]} == {"before", "trigger", "after"}
        assert {f["seq"] for f in i["frames"] if f["role"] == "after"} == {5}
        assert "unverified_reference" in i["partial_reasons"]
    assert "unverified_trigger" not in result["partial_reasons"]


def test_capture_failure_on_epoch_transition_preserves_previous_viewport_only():
    w = IncidentWindow(TURN)
    data = png(1)
    records = [
        row(1, 0, epoch=4, image_sha256=digest(data)),
        row(2, 10, epoch=5, status="waiting", reason="capture_error"),
        row(3, 20, epoch=5, status="waiting", reason="capture_error"),
        row(4, 30, epoch=5, image_sha256=digest(data)),
    ]
    for r in records:
        submit(w, r, data if "image_sha256" in r else None)
    report, images = check_snapshot(w)
    clean = validate_window_manifest(report, turn_id=TURN, images=images, events=records)
    for value in (report, clean):
        fault, = value["triggers"]
        assert (fault["cause"], fault["epoch"], fault["evidence_epoch"], fault["end"]) == (
            "capture_error", 5, 4, "window_changed")
        assert [(r["seq"], r["epoch"], r["role"]) for r in fault["frames"]] == [(1, 4, "before")]


def test_turn_only_fault_and_new_request_timeout_do_not_borrow_active_images():
    w = IncidentWindow(TURN)
    submit(w, row(1, 1, frame_seq=12), png(1))
    submit(w, row(2, 2, "model_error", request_id="", reason="MODEL_TIMEOUT"))
    submit(w, row(3, 3, status="waiting", reason="confirming_hand", frame_seq=14))
    assert not submit(w, row(4, 4, frame_seq=13), png(4))
    assert submit(w, row(5, 5, frame_seq=14), png(5))
    submit(w, row(6, 6, "model_error", request_id=R2, reason="MODEL_TIMEOUT"))
    assert not submit(w, row(7, 7, "model_error", reason="MODEL_TIMEOUT"))
    a, b = check_snapshot(w)[0]["triggers"]
    assert [a["request_id"], b["request_id"]] == ["", R2]
    assert a["end"] == "request_unverified" and a["cause"] == b["cause"] == "model_timeout"
    assert a["frames"] == b["frames"] == []


@pytest.mark.parametrize("same_pixels", [False, True], ids=["changed-images", "repeated-images"])
def test_store_export_import_export_keeps_verified_pre_trigger_post_and_summary(tmp_path, monkeypatch, same_pixels):
    from guance.infrastructure.hand_cases import HandCaseStore
    from test_hand_cases import event, inspect, source, vision
    from test_hand_cases import png as native_png

    now_ns = 120_000 * MS
    monkeypatch.setattr(time, "monotonic_ns", lambda: now_ns)
    writer = HandCaseStore(tmp_path / "origin")
    try:
        writer.observe(event("model_ready"), source=source())
        moments = (0, 3000, 14000, 15000, 15250, 18000, 20000, 21000) if same_pixels else (
            0, 14000, 15000, 15250, 20000)
        for frame, ms in enumerate(moments, 1):
            now_ns = (120_000 + ms) * MS
            value = frame if not same_pixels else (1 if ms < 15000 else 2 if ms == 15000 else 3)
            writer.observe(vision(frame, selected_slots=[3]), image_png=native_png(20 + value))
            if ms == 15000:
                case_id = writer.mark()
            else:
                writer.list_cases()  # deliver each real endpoint in a distinct writer batch
        now_ns += MS
        writer.observe(event("cleared", reason="turn_changed"))
        first_path = writer.export(case_id, tmp_path / "first.zip")
    finally:
        writer.close()
    reader = HandCaseStore(tmp_path / "destination")
    try:
        assert reader.import_async(first_path).result(5) == case_id
        second_path = reader.export(case_id, tmp_path / "second.zip")
    finally:
        reader.close()
    first, _, _, before = inspect(first_path)
    second, _, _, after = inspect(second_path)
    old, = first["capture_window"]["triggers"]
    new, = second["capture_window"]["triggers"]
    assert first["capture_window"] == second["capture_window"]
    assert old == new
    assert new["cause"] == "mark" and (new["observed_pre_ms"], new["observed_post_ms"]) == (15000, 5000)
    assert {r["role"] for r in new["frames"]} == {"before", "trigger", "after"}
    assert before["摘要.txt"] == after["摘要.txt"] and second["capture_window"]["status"] == "recorded"


def test_store_prefers_subsecond_incident_neighbors_over_later_ordinary_frames(tmp_path, monkeypatch):
    from guance.infrastructure.hand_cases import HandCaseStore
    from test_hand_cases import event, inspect, source, vision
    from test_hand_cases import png as native_png

    now_ns = 120_000 * MS
    monkeypatch.setattr(time, "monotonic_ns", lambda: now_ns)
    writer = HandCaseStore(tmp_path / "cases")
    try:
        writer.observe(event("model_ready"), source=source())
        for frame, ms in enumerate((10, 20, 30, 40, 50, 60, 6100, 6200, 6300, 6400, 6500, 6600, 6700), 1):
            now_ns = (120_000 + ms) * MS
            writer.observe(vision(frame, selected_slots=[3]), image_png=native_png(30 + frame))
            if ms == 30:
                case_id = writer.mark()
            else:
                writer.list_cases()
        writer.observe(event("cleared", reason="turn_changed"))
        manifest, _, _, _ = inspect(writer.export(case_id, tmp_path / "burst.zip"))
    finally:
        writer.close()
    mark, = manifest["capture_window"]["triggers"]
    assert (mark["observed_pre_ms"], mark["observed_post_ms"]) == (20, 30)
    assert {(f["role"], f["frame_seq"]) for f in mark["frames"]} >= {
        ("before", 2), ("trigger", 3), ("after", 4)}


@pytest.fixture
def native_run():
    from guance.infrastructure.hand_cases import _safe_png
    from test_hand_cases import png as native_png
    from test_hand_cases import vision

    visual = vision(1, selected_slots=[3])
    geometry = {k: visual[k] for k in ("width", "height", "faces", "corners", "crop_box", "selected_slots")}
    data = _safe_png(native_png(128), visual)
    sha = digest(data)

    def sample(seq, ms, number):
        return row(seq, ms, frame_seq=number, image_status="retained", image_sha256=sha, **geometry)

    records = [sample(10, 0, 10), row(20, 100, "mark", frame_seq=10),
               sample(30, 1000, 31), sample(40, 4000, 35), sample(50, 10000, 40)]
    w = IncidentWindow(TURN)
    for r in records:
        submit(w, r, data if r["kind"] == "vision" else None)
    report, images = check_snapshot(w)
    compact = {**records[2], "last_seq": 50, "last_frame_seq": 40, "last_monotonic_ns": 10000 * MS,
               "last_utc_ms": UTC + 10000, "count": 3}
    return report, images, [*records[:2], compact]


def test_native_compact_run_preserves_only_the_recorded_interior_times(native_run):
    report, images, records = native_run
    result = validate_window_manifest(report, turn_id=TURN, images=images, events=records)
    assert result == report
    assert result["triggers"][0]["frames"][-1]["frame_seq"] == 35


@pytest.mark.parametrize("changes", [
    {"seq": 24}, {"seq": True}, {"monotonic_ns": 950 * MS}, {"utc_ms": UTC + 10001},
    {"frame_seq": 30}, {"frame_seq": 40}, {"request_id": R2}, {"epoch": 2},
    {"sha256": "0" * 64}, {"role": "before"}, {"monotonic_ns": 5100 * MS + 1},
    {"selected_slots": [1]}, {"crop_box": [0, 0, 100, 100]},
])
def test_compressed_reference_must_match_one_normalized_run_and_incident(native_run, changes):
    report, images, records = native_run
    report["triggers"][0]["frames"][-1].update(changes)
    result = validate_window_manifest(report, turn_id=TURN, images=images, events=records)
    trigger, = result["triggers"]
    assert "unverified_reference" in trigger["partial_reasons"]
    assert [r["frame_seq"] for r in trigger["frames"]] == [10, 31]


@pytest.mark.parametrize("change", ["too_few", "crop", "selection", "geometry", "different_hash", "conflict"])
def test_compressed_body_count_mask_and_sample_order_are_required(native_run, change):
    report, images, records = native_run
    run = records[-1]
    if change == "too_few":
        run["count"] = 2
    elif change == "crop":
        run["crop_box"] = [0, 0, 80, 10]
    elif change == "selection":
        run["selected_slots"] = []
    elif change == "geometry":
        run["corners"] = []
    elif change == "different_hash":
        run["image_sha256"] = "0" * 64
    else:
        references = report["triggers"][0]["frames"]
        references.append({**references[-1], "monotonic_ns": references[-1]["monotonic_ns"] + 1})
    result = validate_window_manifest(report, turn_id=TURN, images=images, events=records)
    trigger, = result["triggers"]
    assert not any(r["frame_seq"] == 35 for r in trigger["frames"])
    assert "unverified_reference" in trigger["partial_reasons"]


def test_frozen_source03_v2_zip_import_export_preserves_window_and_summary(tmp_path):
    from guance.infrastructure.hand_cases import HandCaseStore

    sample = (Path(__file__).resolve().parents[2] / "build/acceptance/hand-phase2/main/source-03"
              / "hand-replay-wb02flm0/issue.zip")
    if not sample.is_file():
        pytest.skip("frozen phase-two normal-entry replay archive unavailable")
    assert digest(sample.read_bytes()) == "78e9388b0b5e72b49797e5a952da1194acb4471b576badd0569e0353670541ad"
    store = HandCaseStore(tmp_path / "import")
    try:
        case_id = store.import_async(sample).result(5)
        output = store.export(case_id, tmp_path / "export.zip")
        assert store.import_async(output).result(5) == case_id
    finally:
        store.close()
    with zipfile.ZipFile(sample) as original, zipfile.ZipFile(output) as exported:
        prior = json.loads(original.read("manifest.json"))["capture_window"]
        current = json.loads(exported.read("manifest.json"))["capture_window"]
        assert current == prior and exported.read("摘要.txt") == original.read("摘要.txt")
    mark, = [i for i in current["triggers"] if i["cause"] == "mark"]
    assert (mark["observed_pre_ms"], mark["observed_post_ms"]) == (14047, 4312)
    assert (mark["frames"][-1]["frame_seq"], mark["frames"][-1]["seq"]) == (96, 1795712523757543)


def test_import_preserves_a_snapshot_taken_during_post_collection():
    w = IncidentWindow(TURN)
    data = png(1)
    records = [row(1, 0, image_sha256=digest(data)), row(2, 500, "mark", frame_seq=1)]
    submit(w, records[0], data)
    submit(w, records[1])
    report, images = check_snapshot(w)
    assert report["triggers"][0]["end"] == "collecting"
    assert validate_window_manifest(report, turn_id=TURN, images=images, events=records) == report
