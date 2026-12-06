"""Portable case boundaries apply to imports from both shipped generations."""
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import pytest

from guance.infrastructure.case_archive import CaseArchiveError, read_case_archive, read_case_bytes
from guance.infrastructure.hand_cases import HandCaseStore


def unpack(data):
    with ZipFile(io.BytesIO(data)) as archive:
        return {n: archive.read(n) for n in archive.namelist()}


def pack(members):
    stream = io.BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return stream.getvalue()


@pytest.fixture
def portable(tmp_path):
    store = HandCaseStore(tmp_path / "cases")
    try:
        who = {"session_id": "own", "game_id": "g", "state_version": 10, "request_id": "model-req"}
        store.observe({**who, "kind": "turn"})
        store.observe({**who, "kind": "model_error", "reason": "MODEL_TIMEOUT"})
        case_id = store.mark()
        assert case_id
        return store.export(case_id, tmp_path / "out" / "case.zip").read_bytes()
    finally:
        store.close()


def test_foreign_narrative_and_arbitrary_manifest_labels_are_not_republished(portable):
    members = unpack(portable)
    manifest = json.loads(members["manifest.json"])
    manifest["counts"]["PRIVATE-TEXT"] = 1
    manifest["build"]["app_version"] = "PRIVATE-TEXT"
    members["manifest.json"] = json.dumps(manifest).encode()
    members["摘要.txt"] = b"PRIVATE-TEXT"
    parsed = read_case_bytes(pack(members))
    assert parsed.manifest["marked"]
    clean = unpack(parsed.as_case().pack())
    assert all(b"PRIVATE-TEXT" not in value for value in clean.values())


def test_legacy_without_summary_remains_readable(portable):
    members = unpack(portable)
    members.pop("摘要.txt")
    m = json.loads(members["manifest.json"])
    m.update(schema="guance.hand-case.v1", schema_version=1)
    m.pop("capture_window", None)
    m.pop("recovery", None)
    members["manifest.json"] = json.dumps(m).encode()
    parsed = read_case_bytes(pack(members))
    assert parsed.manifest["id"] == m["id"]
    assert parsed.events[-1]["kind"] == "mark"
    assert parsed.manifest["capture_window"]["status"] == "not_recorded"


@pytest.mark.parametrize("defect", ["extra_member", "digest", "cross_game", "reversed", "future_version"])
def test_invalid_archives_get_local_errors(portable, defect):
    parts = unpack(portable)
    m = json.loads(parts["manifest.json"])
    if defect == "extra_member":
        parts["extra.txt"] = b"unexpected"
    elif defect == "digest":
        parts["source.json"] = b'{"view":{}}'
    elif defect == "future_version":
        m["schema_version"] = 99
    else:
        events = [json.loads(l) for l in parts["events.jsonl"].splitlines()]
        if defect == "cross_game":
            events[-1]["game_id"] = "g-" + "e" * 24
        else:
            events.reverse()
        parts["events.jsonl"] = b"".join(json.dumps(e).encode() + b"\n" for e in events)
    parts["manifest.json"] = json.dumps(m).encode()
    with pytest.raises(CaseArchiveError):
        read_case_bytes(pack(parts))


def test_import_size_and_local_path_are_checked_before_decode():
    with pytest.raises(CaseArchiveError):
        read_case_bytes(bytes(4 * 1024 * 1024 + 1))
    with pytest.raises(CaseArchiveError):
        read_case_archive(Path("//external.invalid/share/case.zip"))
