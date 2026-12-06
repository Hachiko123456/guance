"""Crash cuts, retention and portable evidence through the actual store worker."""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest

from guance.application.case_summary import summary_text
from guance.infrastructure import case_archive, hand_cases
from guance.infrastructure.case_recovery import CaseJournal
from guance.infrastructure.hand_cases import HandCaseStore
from test_hand_cases import GAME, REQUEST, SECRET, SESSION, cv2, event, inspect, png, source, vision

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "release" / "掼策一期诊断样例.zip"
SAMPLE_SHA = "bca41bc589c44abd1722e2ef390fb6f2c2be0fff675bc0b28313cd8859df3af7"


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _members(data):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert archive.testzip() is None
        return {name: archive.read(name) for name in archive.namelist()}


def _zip(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buf.getvalue()


def _contaminated_png(value):
    clean = png(value)
    chunk = b"tEXtNote\0" + SECRET.encode()
    extra = struct.pack(">I", len(chunk) - 4) + chunk + struct.pack(">I", zlib.crc32(chunk))
    return clean[:33] + extra + clean[33:] + SECRET.encode()


def _crash_child(root):
    # Stretch only the checkpoint interval to avoid timing races on a slow CI
    # host. Journaling, HMAC, native file fsync and the store worker are real.
    hand_cases._CHECKPOINT_SECONDS = 60
    db = root / "cases"
    store = HandCaseStore(db)
    store.observe(event("turn", 1))
    store.observe(event("cleared", 1, reason="turn_changed"))
    old = store.mark()
    store.observe(event("model_ready"), source=source())
    active = store.list_cases()[0]["id"]
    base = db / f"{active}.case"
    old_hash, base_hash = _digest(db / f"{old}.case"), _digest(base)
    header = (db / ".hand-case-active").stat().st_size
    acknowledged = queue.Queue()
    original_append = CaseJournal.append

    def acknowledge(journal, *args):
        accepted = original_append(journal, *args)
        if accepted:
            acknowledged.put(journal.path.stat().st_size)
        return accepted

    CaseJournal.append = acknowledge
    store.observe(vision(101), image_png=_contaminated_png(78))
    first = acknowledged.get(timeout=12)
    # Second frame contains a rejected whole-window box and a later, safe
    # image. Verify the rejected input never reaches the journal or exports.
    store.observe(vision(102, crop_box=[0, 0, 861, 484]), image_png=_contaminated_png(85))
    store.observe(vision(103, selected_slots=[2]), image_png=_contaminated_png(92))
    second = acknowledged.get(timeout=12)
    info = {"active": active, "old": old, "old_sha": old_hash, "base_sha": base_hash,
            "header": header, "first": first, "second": second}
    # Stop *inside* the next production append, after only half its ZIP is on
    # disk and before its HMAC. The parent kills this process at that point.
    open_file = Path.open

    class TornAppend:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def seek(self, *args):
            return self.stream.seek(*args)

        def write(self, data):
            if data.startswith(b"PK\x03\x04"):
                self.stream.write(data[:len(data) // 2])
                self.stream.flush()
                os.fsync(self.stream.fileno())
                (root / "cut.tmp").write_text(json.dumps(info), encoding="utf-8")
                (root / "cut.tmp").replace(root / "cut.json")
                threading.Event().wait(40)
                raise TimeoutError("parent did not terminate the writer")
            return self.stream.write(data)

    def cut(path, *args, **kwargs):
        stream = open_file(path, *args, **kwargs)
        return TornAppend(stream) if path == db / ".hand-case-active" and args == ("r+b",) else stream

    Path.open = cut
    store.observe(vision(104), image_png=png(111))
    threading.Event().wait(45)
    raise TimeoutError("parent did not terminate the writer")


@pytest.fixture(scope="module")
def killed_writer(tmp_path_factory):
    root = tmp_path_factory.mktemp("killed-case-writer")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), str(root)],
                            env=env, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 25
        while not (root / "cut.json").is_file() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert proc.poll() is None, proc.communicate()[1].decode(errors="replace")
        assert (root / "cut.json").exists(), "writer failed to reach the torn-write boundary"
        proc.kill()
        assert proc.wait(timeout=8) != 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=8)
    info = json.loads((root / "cut.json").read_bytes())
    db = root / "cases"
    assert _digest(db / f"{info['active']}.case") == info["base_sha"]
    assert _digest(db / f"{info['old']}.case") == info["old_sha"]
    assert 0 < info["first"] < info["second"] < (db / ".hand-case-active").stat().st_size
    assert len(list(db.iterdir())) == 4
    return db, info


@pytest.mark.parametrize(("fault", "frames", "damaged", "status"), [
    ("actual_torn_append", [101, 103], True, "verified_prefix"),
    ("at_commit_boundary", [101, 103], False, "verified_prefix"),
    ("alter_second_tag", [101], True, "verified_prefix"),
    ("truncate_second", [101], True, "verified_prefix"),
    ("alter_first_tag", [], True, "checkpoint_fallback"),
    ("idle_checkpoint", [], False, "checkpoint_fallback"),
])
def test_force_kill_authenticated_prefix(killed_writer, tmp_path, fault, frames, damaged, status):
    original, info = killed_writer
    db = tmp_path / "cases"
    shutil.copytree(original, db)
    active, old = info["active"], info["old"]
    journal = db / ".hand-case-active"
    data = bytearray(journal.read_bytes())
    if fault == "at_commit_boundary":
        del data[info["second"]:]
    elif fault == "idle_checkpoint":
        del data[info["header"]:]
    elif fault in ("alter_second_tag", "alter_first_tag"):
        data[info["first" if fault == "alter_first_tag" else "second"] - 1] ^= 1
    elif fault == "truncate_second":
        del data[info["second"] - 17:]
    journal.write_bytes(data)
    verified = CaseJournal(db, (db / ".hand-case-key").read_bytes()).read()
    assert verified.case_id == active and verified.damaged_tail == damaged
    if frames:
        delta = _members(verified.payload)
        assert "source.json" not in delta  # the last signed base supplies the large unchanged source
        assert all(SECRET.encode() not in piece for piece in delta.values())
    recovered = HandCaseStore(db)
    try:
        entries = recovered.list_cases()
        assert [e["id"] for e in entries] == [active, old] and "中断恢复" in entries[0]["label"]
        assert _digest(db / f"{old}.case") == info["old_sha"]
        assert not journal.exists()
        manifest, rows, saved, members = inspect(recovered.export(active, tmp_path / "issue.zip"))
        assert manifest["recovery"] == {"last_seq": rows[-1]["last_seq"], "tail_discarded": damaged,
                                        "status": status}
        assert manifest["turn_ended"] is False and "recovery" in manifest["omissions"]
        assert manifest["reconstruction"]["timeline_complete"] is False
        assert [f["frame_seq"] for f in manifest["frames"]] == frames
        assert saved["view"]["hand"] == [0x35, 0x135, 0x4B]
        assert all(r.get("frame_seq") != 104 for r in rows)
        assert all(marker.encode() not in part for part in members.values()
                   for marker in (SECRET, SESSION, GAME, REQUEST))
        for f in manifest["frames"]:
            pixels = cv2.imdecode(np.frombuffer(members[f["member"]], np.uint8), cv2.IMREAD_COLOR)
            assert pixels.shape == (84, 136, 3)
            assert not pixels[0, 0].any() and not pixels[10, 40].any()
        if 103 in frames:
            rejected, = (r for r in rows if r.get("frame_seq") == 102)
            assert rejected["image_status"] == "unsafe_geometry" and "image_sha256" not in rejected
        summary = recovered.detail_async(active).result(5)
        assert set(summary) == {"headline", "recommendation", "selection", "basis", "finding"}
        assert summary_text(summary).encode() == members["摘要.txt"]
        assert recovered.portable_async(active).result(5) == (tmp_path / "issue.zip").read_bytes()
        fixed = (db / f"{active}.case").read_bytes()
    finally:
        recovered.close()
    # The checkpoint replace can succeed while a stale log still exists (kill
    # immediately before unlink). Replaying it a second time must be a no-op.
    journal.write_bytes(data)
    reopened = HandCaseStore(db)
    try:
        assert len(reopened.list_cases()) == 2 and not journal.exists()
        assert fixed == (db / f"{active}.case").read_bytes()
        reopened.observe(vision(201), image_png=png(200))  # stale presentation callback
        reopened.observe(event("turn", session_id="next-run", request_id=""))
        new = reopened.mark()
        assert new not in (active, old)
        assert fixed == (db / f"{active}.case").read_bytes()
        assert _digest(db / f"{old}.case") == info["old_sha"]
    finally:
        reopened.close()


def test_damaged_header_never_mutates_a_signed_case(killed_writer, tmp_path):
    original, info = killed_writer
    db = tmp_path / "cases"
    shutil.copytree(original, db)
    (db / ".hand-case-active").write_bytes(b"torn untrusted header")
    store = HandCaseStore(db)
    try:
        assert all("签名检查点" in e["label"] for e in store.list_cases())
        assert _digest(db / f"{info['active']}.case") == info["base_sha"]
        assert _digest(db / f"{info['old']}.case") == info["old_sha"]
        assert not (db / ".hand-case-active").exists()
    finally:
        store.close()


def test_real_legacy_import_retention_hmac_idempotence_and_conflict(tmp_path, monkeypatch):
    if not SAMPLE.is_file():
        pytest.skip("delivered phase-one evidence ZIP is unavailable")
    assert _digest(SAMPLE) == SAMPLE_SHA
    portable = tmp_path / "历史 诊断.zip"
    shutil.copyfile(SAMPLE, portable)
    old = json.loads(_members(portable.read_bytes())["manifest.json"])
    # Simulate a first import thirty days after the original capture.
    when = old["created_utc_ms"] / 1000 + 30 * 86400
    monkeypatch.setattr(time, "time", lambda: when)
    monkeypatch.setattr(time, "time_ns", lambda: int(when * 1e9))
    db = tmp_path / "cases"
    store = HandCaseStore(db)
    try:
        case_id = store.import_async(portable.as_uri()).result(8)
        assert case_id == old["id"] and _digest(portable) == SAMPLE_SHA
        entry, = store.list_cases()
        assert entry["created_utc_ms"] == old["created_utc_ms"]
        path = db / f"{case_id}.case"
        signed = path.read_bytes()
        assert hmac.compare_digest(signed[:32], hmac.digest((db / ".hand-case-key").read_bytes(),
                                                           case_id.encode() + signed[32:], "sha256"))
        first_admission = path.stat().st_mtime_ns
        assert abs(first_admission / 1e9 - when) < 0.001
        public = store.portable_async(case_id).result(5)
        parts = _members(public)
        m = json.loads(parts["manifest.json"])
        assert m["schema"] == "guance.hand-case.v2" and m["schema_version"] == 2
        assert m["created_utc_ms"] == old["created_utc_ms"] and len(m["frames"]) == 3
        assert len(json.loads(parts["source.json"])["view"]["hand"]) == 5
        assert parts["摘要.txt"].decode("utf-8") == summary_text(store.detail_async(case_id).result(5))
        when += 3 * 86400
        assert store.import_async(portable).result(5) == case_id
        # Untrusted prose may change between packages of the same evidence.
        parts["摘要.txt"] = SECRET.encode()
        repacked = tmp_path / "same-evidence.zip"
        repacked.write_bytes(_zip(parts))
        assert case_id == store.import_async(repacked).result(5)
        assert store.portable_async(case_id).result(5) == public
        assert path.stat().st_mtime_ns == first_admission and path.read_bytes() == signed
        m["updated_utc_ms"] += 10
        parts["manifest.json"] = json.dumps(m).encode()
        repacked.write_bytes(_zip(parts))
        with pytest.raises(ValueError):
            store.import_async(repacked).result(5)
        assert path.read_bytes() == signed and _digest(portable) == SAMPLE_SHA
    finally:
        store.close()
    when += 4 * 86400 + 3
    reopened = HandCaseStore(db)
    try:
        assert reopened.list_cases() == [] and not path.exists() and _digest(portable) == SAMPLE_SHA
    finally:
        reopened.close()


def test_import_parser_runs_off_caller_and_failed_operation_preserves_fifo(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []

    def stall(path):
        calls.append(threading.get_ident())
        entered.set()
        assert release.wait(5)
        raise ValueError("untrusted text")

    monkeypatch.setattr(case_archive, "read_case_archive", stall)
    store = HandCaseStore(tmp_path / "cases")
    try:
        store.observe(event("turn"))
        case_id = store.mark()
        pending = store.import_async(tmp_path / "invalid.zip")
        assert entered.wait(5)
        abandoned = store.portable_async(case_id)
        assert abandoned.cancel()
        detail = store.detail_async(case_id)
        assert not detail.done() and calls == [store._worker.ident] and calls[0] != threading.get_ident()
        release.set()
        with pytest.raises(ValueError, match="invalid hand case"):
            pending.result(5)
        assert abandoned.cancelled() and set(detail.result(5)) == {
            "headline", "recommendation", "selection", "basis", "finding"}
        for name in ("../not-a-case", "wrong"):
            with pytest.raises(ValueError):
                store.portable_async(name).result(2)
        assert len(store.list_cases()) == 1
    finally:
        release.set()
        store.close()


def test_window_store_uses_real_observed_intervals_and_restores_masked_representatives(tmp_path, monkeypatch):
    now = 120_000_000_000
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    store = HandCaseStore(tmp_path / "cases")
    try:
        store.observe(event("model_ready"), source=source())
        for sec in range(21):
            now = (120 + sec) * 1_000_000_000
            store.observe(vision(sec + 1, selected_slots=[3]), image_png=png(50 + sec))
            if sec == 15:
                case_id = store.mark()
        now += 1_000_000_000
        store.observe(event("cleared", reason="turn_changed"))
        m, rows, _, members = inspect(store.export(case_id, tmp_path / "window.zip"))
        window = m["capture_window"]
        mark, = window["triggers"]
        assert mark["cause"] == "mark" and mark["end"] == "elapsed"
        assert (mark["observed_pre_ms"], mark["observed_post_ms"]) == (15000, 5000)
        assert mark["observed_frames"] == 21
        assert {f["role"] for f in mark["frames"]} == {"before", "trigger", "after"}
        assert {f["frame_seq"] for f in mark["frames"]} >= {1, 16, 21}
        assert len(m["frames"]) <= 6 and len(rows) <= 256
        for ref in mark["frames"]:
            row, = (r for r in rows if r["seq"] <= ref["seq"] <= r["last_seq"])
            assert row["kind"] == "vision" and row["image_sha256"] == ref["sha256"]
            assert row["monotonic_ns"] == ref["monotonic_ns"]
            pixels = cv2.imdecode(np.frombuffer(members[f"frames/{ref['sha256']}.png"], np.uint8),
                                  cv2.IMREAD_COLOR)
            assert not pixels[0, 0].any() and not pixels[10, 40].any()
        assert members["摘要.txt"].decode() == summary_text(store.detail_async(case_id).result(5))
    finally:
        store.close()


def test_store_budget_includes_journal_and_staged_case_replacement(tmp_path, monkeypatch):
    if not SAMPLE.is_file():
        pytest.skip("delivered phase-one evidence ZIP is unavailable")
    db = tmp_path / "cases"
    base_members = _members(SAMPLE.read_bytes())
    m = json.loads(base_members["manifest.json"])
    orig_write = hand_cases._atomic_write
    reserved = []
    appended = threading.Event()
    orig_append = CaseJournal.append
    cap = 310_000  # exercise actual admission/eviction with real compressed case bytes
    monkeypatch.setattr(hand_cases, "_STORE_BYTES", cap)
    monkeypatch.setattr(hand_cases, "_CHECKPOINT_SECONDS", 60)

    def budget_write(path, data, **kwargs):
        if path.suffix == ".case":
            size = sum(f.stat().st_size for f in db.iterdir()) + len(data)
            assert size <= cap
            reserved.append(size)
        return orig_write(path, data, **kwargs)

    def budget_append(j, *args):
        ok = orig_append(j, *args)
        if ok:
            assert sum(f.stat().st_size for f in db.iterdir()) <= cap
            appended.set()
        return ok

    monkeypatch.setattr(hand_cases, "_atomic_write", budget_write)
    monkeypatch.setattr(CaseJournal, "append", budget_append)
    store = HandCaseStore(db)
    try:
        ids = []
        for i in range(8):
            m["id"] = f"hc-{i:032x}"
            base_members["manifest.json"] = json.dumps(m).encode()
            name = tmp_path / f"{i}.zip"
            name.write_bytes(_zip(base_members))
            ids.append(store.import_async(name).result(8))
        # Fewer than eight full imported cases fit at this budget.
        assert 2 <= len(store.list_cases()) < len(ids)
        store.observe(event("model_ready"), source=source())
        own = store.list_cases()[0]["id"]
        assert own not in ids
        store.observe(vision(5), image_png=png())
        assert appended.wait(5) and (db / ".hand-case-active").stat().st_size > 0
        assert store.mark() == own and (db / ".hand-case-active").stat().st_size < 128
        assert len(list(db.glob("*.case"))) <= 8 and len(list(db.iterdir())) <= 10
        assert reserved and max(reserved) <= cap
        assert len(store.portable_async(own).result(5)) <= 4 * 1024 * 1024 - 32
    finally:
        store.close()


def test_idle_window_reports_missing_post_without_inventing_frames(tmp_path, monkeypatch):
    now = 1_000_000_000
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    store = HandCaseStore(tmp_path / "cases")
    try:
        store.observe(event("model_ready"), source=source())
        store.observe(vision(1, selected_slots=[3]), image_png=png())
        case_id = store.mark()
        now += 6_000_000_000
        data = store.portable_async(case_id).result(5)
        report = json.loads(_members(data)["manifest.json"])["capture_window"]
        mark, = report["triggers"]
        assert mark["end"] == "elapsed" and mark["observed_frames"] == 1
        assert mark["observed_post_ms"] is None and "no_post_frame" in mark["partial_reasons"]
        assert store.portable_async(case_id).result(5) == data
    finally:
        store.close()


def test_rows_rotate_while_mark_and_budgeted_images_remain_exportable(tmp_path, monkeypatch):
    now = 1_000_000_000
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    monkeypatch.setattr(hand_cases, "_CASE_BYTES", 40 * 1024)
    rng = np.random.default_rng(23)
    store = HandCaseStore(tmp_path / "cases")
    try:
        store.observe(event("model_ready"), source=source())
        for i in range(10):
            now += 1_000_000_000
            pixels = rng.integers(0, 255, size=(84, 136, 3), dtype=np.uint8)
            ok, encoded = cv2.imencode(".png", pixels)
            assert ok
            store.observe(vision(i + 1, selected_slots=[3]), image_png=encoded.tobytes())
            if i == 5:
                case_id = store.mark()
        for i in range(300):
            store.observe(event("runtime", status="ready" if i % 2 else "waiting"))
            if i % 30 == 0:
                store.list_cases()
        public = store.portable_async(case_id).result(5)
        assert len(public) + 32 <= 40 * 1024
        parts = _members(public)
        m = json.loads(parts["manifest.json"])
        rows = [json.loads(data) for data in parts["events.jsonl"].splitlines()]
        assert len(rows) == 256 and m["counts"]["timeline_dropped"] > 0
        assert m["image_omissions"]["case_bytes"] > 0 and 0 < len(m["frames"]) < 6
        mark, = [r for r in rows if r["kind"] == "mark"]
        focus, = [r for r in rows if r["seq"] <= mark["related_seq"] <= r["last_seq"]]
        assert focus["frame_seq"] == 6 and f"frames/{focus['image_sha256']}.png" in parts
        for incident in m["capture_window"]["triggers"]:
            for frame in incident["frames"]:
                assert f"frames/{frame['sha256']}.png" in parts
        assert store.portable_async(case_id).result(5) == public
        assert parts["摘要.txt"].decode() == summary_text(store.detail_async(case_id).result(5))
    finally:
        store.close()


def test_local_phase_one_signature_works_without_changing_original(tmp_path):
    if not SAMPLE.is_file():
        pytest.skip("delivered phase-one evidence ZIP is unavailable")
    db = tmp_path / "cases"
    HandCaseStore(db).close()
    data = SAMPLE.read_bytes()
    key = (db / ".hand-case-key").read_bytes()
    case_id = json.loads(_members(data)["manifest.json"])["id"]
    signed = hmac.digest(key, case_id.encode() + data, "sha256") + data
    path = db / f"{case_id}.case"
    path.write_bytes(signed)
    store = HandCaseStore(db)
    try:
        assert [e["id"] for e in store.list_cases()] == [case_id]
        members = _members(store.portable_async(case_id).result(5))
        assert json.loads(members["manifest.json"])["schema_version"] == 2
        assert members["摘要.txt"].decode() == summary_text(store.detail_async(case_id).result(5))
        assert path.read_bytes() == signed
    finally:
        store.close()


if __name__ == "__main__":
    _crash_child(Path(sys.argv[1]))
