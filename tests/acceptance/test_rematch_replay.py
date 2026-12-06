"""Evidence for the offline entry point. Temporary inputs and outputs only.

The source CLI must detect actual PNG pixels and avoid all live adapters. A
failed expectation must retain the observed result. Invalid, escaping, oversized
and concurrent inputs must preserve existing files. The local_capture cases
exercise the same entry with recorded pixels and explicitly synthesized deals.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from guance import rematch_replay as replay


def _chunk(tag, payload):
    content = tag + payload
    return struct.pack(">I", len(payload)) + content + struct.pack(">I", zlib.crc32(content))


def _image(width=5, height=3, pixel=b"\x12\x34\x56\xff"):
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    scanlines = (b"\0" + pixel * width) * height
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(scanlines)) + _chunk(b"IEND", b""))


def _manifest(where, steps):
    path = where / "input.json"
    path.write_text(json.dumps({"schema": replay.SCHEMA, "steps": steps}), encoding="utf-8")
    return path


def _run(where, steps, *, code=0):
    manifest = _manifest(where, steps)
    report = where / "report.json"
    result = replay.run(manifest, report)
    data = json.loads(report.read_bytes())
    assert result == code, (data.get("error"), data.get("step_index"),
                            [r for r in data["steps"] if r.get("mismatches")])
    assert not list(where.glob(".rematch-*"))
    return data


def test_source_cli_reads_relative_png_and_has_no_live_dependencies(tmp_path):
    (tmp_path / "frames").mkdir()
    png = _image()
    (tmp_path / "frames/blank.png").write_bytes(png)
    blank = {"kind": "other", "button": None, "venue": None, "room_name": "",
             "base_score": None, "reason": "insufficient_visual"}
    manifest = _manifest(tmp_path, [
        {"op": "scene", "png": "frames/blank.png", "expect": blank},
        {"op": "running", "value": True},
        {"op": "frame", "png": "frames/blank.png", "expect": {"simulated_calls": 0}},
        {"op": "deal", "session": "private-session-token", "game": "private-game-id", "version": 1},
        {"op": "arm", "limit": 1, "expect": {"armed": False}},
        {"op": "lost", "reason": "disconnect"},
        {"op": "stop", "expect": {"enabled": False, "confirmed": 0}},
    ])
    report = tmp_path / "reports/result.json"
    src = Path(__file__).resolve().parents[2] / "src"
    probe = """
import runpy, sys
for module in ('guance.bootstrap', 'guance.infrastructure.windows.rematch_input',
               'guance.infrastructure.vision.window'):
    sys.modules[module] = None
def offline(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.bind'):
        raise RuntimeError('unexpected network access')
sys.addaudithook(offline)
runpy.run_module('guance', run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", probe, "--rematch-audit", str(manifest),
         "--rematch-report", str(report)],
        cwd=tmp_path.parent, env={**os.environ, "PYTHONPATH": str(src)},
        capture_output=True, timeout=30, check=False,
    )
    assert result.returncode == 0, (result.stderr, report.read_bytes() if report.exists() else b"")
    raw = report.read_bytes()
    assert b"private-session-token" not in raw and b"private-game-id" not in raw
    data = json.loads(raw)
    assert data["schema"] == replay.REPORT_SCHEMA and data["mode"] == "offline"
    assert data["status"] == "passed" and data["mismatch_count"] == 0
    assert data["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert data["calls"] == []
    assert data["steps"][0]["scene"] == data["steps"][2]["scene"] == blank
    assert data["steps"][0]["png_sha256"] == hashlib.sha256(png).hexdigest()
    assert data["steps"][0]["size"] == [5, 3]
    assert [s["at_ms"] for s in data["steps"]] == list(range(0, 1750, 250))
    assert data["steps"][2]["captured_ms"] == 500
    assert data["summary"]["simulated_sent"] == data["summary"]["confirmed"] == 0
    assert list(report.parent.iterdir()) == [report]


def test_mismatch_reports_real_pixels_and_counts_all_observations(tmp_path):
    (tmp_path / "sample.png").write_bytes(_image())
    data = _run(tmp_path, [
        {"op": "scene", "png": "sample.png",
         "expect": {"kind": "settlement", "button": [1, 1, 3, 3]}},
        {"op": "tick", "expect": {"confirmed": 0}},
    ], code=2)
    assert data["error"] == "expectation_mismatch" and data["status"] == "failed"
    assert data["assertions_checked"] == 3 and data["mismatch_count"] == 2
    assert data["steps"][0]["scene"]["kind"] == "other"
    assert data["steps"][0]["mismatches"] == ["kind", "button"]
    assert data["steps"][1]["mismatches"] == []


def test_transparent_pixels_are_composited_and_rgb_is_read_only():
    png = replay._png(_image(pixel=b"\x12\x34\x56\x00"))
    rgb = replay._rgb(png)
    assert rgb.shape == (3, 5, 3) and not rgb.any() and not rgb.flags.writeable
    assert replay._rgb(replay._png(_image()))[0, 0].tolist() == [0x12, 0x34, 0x56]


@pytest.mark.parametrize(("bad", "error"), [
    ({"op": "send"}, "unknown_operation"),
    ({"op": "frame", "png": "fixture.png", "scene": {"kind": "settlement"}}, "invalid_step_fields"),
    ({"op": "frame", "png": "fixture.png", "hwnd": 123}, "invalid_step_fields"),
    ({"op": "tick", "at_ms": 99}, "invalid_time"),
    ({"op": "tick", "at_ms": 0.5}, "invalid_time"),
    ({"op": "frame", "png": "fixture.png", "generation": False}, "invalid_frame"),
    ({"op": "frame", "png": "fixture.png", "result": "click"}, "invalid_frame"),
    ({"op": "deal", "session": "s", "game": "g", "version": True}, "invalid_game"),
    ({"op": "arm"}, "invalid_step_fields"),
    ({"op": "arm", "limit": 0}, "invalid_limit"),
    ({"op": "arm", "limit": 1, "deadline_ms": -1}, "invalid_deadline"),
    ({"op": "running", "value": 0}, "invalid_running"),
    ({"op": "tick", "expect": {"typo": 7}}, "invalid_expectation"),
    ({"op": "tick", "expect": {"confirmed": False}}, "invalid_expectation"),
])
def test_validates_whole_manifest_before_execution(tmp_path, bad, error):
    data = _run(tmp_path, [{"op": "running", "at_ms": 100, "value": True}, bad], code=2)
    assert data["error"] == error and data["step_index"] == 1
    assert data["steps"] == data["calls"] == []


@pytest.mark.parametrize("name", [
    "../outside.png", r"..\outside.png", "D:/outside.png", "D:drive.png", r"\\host\share\f.png",
    "https://example.invalid/a.png", "safe/X:escape.png", "foo.png:stream.png", "NUL.png",
    "nested./test.png", "/outside.png", "a.txt",
])
def test_relative_path_validation_including_unused_current(tmp_path, name):
    (tmp_path / "safe.png").write_bytes(_image())
    data = _run(tmp_path, [{"op": "frame", "png": "safe.png", "current": name}], code=2)
    assert data["error"] in ("relative_png_required", "invalid_path_component")
    assert not data["steps"] and not data["calls"]


def test_rejects_network_and_device_arguments_before_any_file_probe(monkeypatch):
    def unexpected_lstat(*args):
        pytest.fail("non-local argument reached the OS")

    monkeypatch.setattr(Path, "lstat", unexpected_lstat)
    for spelling in (r"\\server\share\manifest.json", r"\\?\C:\x.json", r"\\.\pipe\fixture"):
        with pytest.raises(ValueError, match="local_path_required"):
            replay._local_path(Path(spelling))


def test_reparse_point_cannot_supply_input_or_output(tmp_path):
    actual = tmp_path / "actual"
    actual.mkdir()
    (actual / "ok.png").write_bytes(_image())
    link = tmp_path / "alias"
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(actual), str(link))
    else:
        link.symlink_to(actual, target_is_directory=True)
    data = _run(tmp_path, [{"op": "scene", "png": "alias/ok.png"}], code=2)
    assert data["error"] == "linked_path"
    assert replay.run(tmp_path / "input.json", link / "result.json") == 2
    assert not (actual / "result.json").exists()


@pytest.mark.parametrize("bad", [b"", b"not a PNG", _image()[:-2], _image() + b"more",
                                _image().replace(b"IDAT", b"IdAT"), _image(width=4097, height=1)])
def test_corrupt_and_unbounded_images_are_rejected(tmp_path, bad):
    (tmp_path / "bad.png").write_bytes(bad)
    data = _run(tmp_path, [{"op": "scene", "png": "bad.png"}], code=2)
    assert data["error"] in ("file_size", "png_header", "png_chunk", "png_checksum", "png_end",
                             "png_dimensions")
    assert not data["steps"]


@pytest.mark.parametrize("bad", [
    b'{"schema":"guance.rematch-replay.v1","steps":[{"op":"stop","op":"tick"}]}',
    b'{"steps":[NaN]}', b"\xff\xff", b"[]",
])
def test_strict_json(tmp_path, bad):
    path = tmp_path / "manifest"
    path.write_bytes(bad)
    assert replay.run(path, tmp_path / "report.json") == 2
    data = json.loads((tmp_path / "report.json").read_bytes())
    assert data["error"] in ("invalid_json", "invalid_schema") and data["status"] == "failed"


def test_limits_on_individual_and_total_file_bytes(tmp_path, monkeypatch):
    png = _image()
    for name in ("a.png", "b.png"):
        (tmp_path / name).write_bytes(png)
    step = {"op": "frame", "png": "a.png", "current": "b.png"}
    monkeypatch.setattr(replay, "MAX_TOTAL_PNG_BYTES", 2 * len(png) - 1)
    data = _run(tmp_path, [step], code=2)
    assert data["error"] == "file_size"
    (tmp_path / "report.json").unlink()
    monkeypatch.setattr(replay, "MAX_PNG_BYTES", len(png) - 1)
    assert _run(tmp_path, [{"op": "scene", "png": "a.png"}], code=2)["error"] == "file_size"
    (tmp_path / "report.json").unlink()
    monkeypatch.setattr(replay, "MAX_MANIFEST_BYTES", 10)
    assert _run(tmp_path, [{"op": "tick"}], code=2)["error"] == "file_size"


def test_image_count_charges_each_resolved_relative_path_once(tmp_path, monkeypatch):
    (tmp_path / "frames").mkdir()
    for name in ("a.png", "b.png"):
        (tmp_path / "frames" / name).write_bytes(_image())
    monkeypatch.setattr(replay, "MAX_IMAGES", 1)
    steps = [{"op": "scene", "png": "frames/a.png"}, {"op": "scene", "png": r".\frames\a.png"}]
    data = _run(tmp_path, steps)
    assert data["steps"][0]["png_sha256"] == data["steps"][1]["png_sha256"]
    (tmp_path / "report.json").unlink()
    assert _run(tmp_path, steps + [{"op": "scene", "png": "frames/b.png"}],
                code=2)["error"] == "image_count"


def test_step_budget_and_no_assertions_status(tmp_path):
    timeline = [{"op": "tick"}] * replay.MAX_STEPS
    data = _run(tmp_path, timeline + timeline[:1], code=2)
    assert data["error"] == "step_count" and data["steps"] == []
    (tmp_path / "report.json").unlink()
    data = _run(tmp_path, timeline)
    assert data["status"] == "completed" and data["assertions_checked"] == 0
    assert len(data["steps"]) == replay.MAX_STEPS


def test_report_never_overwrites_or_exposes_partial_competing_run(tmp_path):
    manifest = _manifest(tmp_path, [{"op": "stop"}])
    original = manifest.read_bytes()
    assert replay.run(manifest, manifest) == 2 and manifest.read_bytes() == original
    report = tmp_path / "result.json"
    with ThreadPoolExecutor(2) as workers:
        results = list(workers.map(lambda _: replay.run(manifest, report), range(2)))
    assert sorted(results) == [0, 2]
    initial = report.read_bytes()
    assert json.loads(initial)["steps"][0]["op"] == "stop"
    assert replay.run(manifest, report) == 2 and report.read_bytes() == initial
    missing = tmp_path / "absent.json"
    assert replay.run(missing, missing) == 2 and not missing.exists()
    assert replay.run(manifest, tmp_path / "result.png") == 2
    assert {p.name for p in tmp_path.iterdir()} == {"input.json", "result.json"}


# These frame numbers are zero-based in the Nov 23 development recording.
# The separate held-out film and its independent oracles are not used here.
@pytest.fixture(scope="module")
def recorded_pngs():
    import cv2

    directory = Path(os.environ.get("GUANCE_REMATCH_VIDEO_DIR", "E:/obs-video"))
    film = replay._local_path(directory / "2026-11-23 13-08-46.mp4")
    assert film.is_file(), "the Nov 23 local development recording is required"
    capture = cv2.VideoCapture(str(film), cv2.CAP_FFMPEG)
    try:
        assert capture.isOpened()
        samples = {"lobby": 0, "room-a": 205, "room-b": 206, "table": 360,
                   "end-a": 7860, "end-b": 7890}
        pngs = {}
        for name, frame_number in samples.items():
            assert capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ok, bgr = capture.read()
            assert ok
            ok, data = cv2.imencode(".png", bgr)
            assert ok
            pngs[name + ".png"] = data.tobytes()
        return pngs
    finally:
        capture.release()


@pytest.fixture
def recorded_case(tmp_path, recorded_pngs):
    with tempfile.TemporaryDirectory(dir=tmp_path) as scratch:
        root = Path(scratch)
        for name, png in recorded_pngs.items():
            (root / name).write_bytes(png)
        yield root


_TERMS = {"name": "经典初级场", "ticket": 100, "cap": 20000, "base_score": 1000}
_BUTTON = [650, 568, 811, 613]


def _game(op, game=0, version=1, **kwargs):
    return {"op": op, "session": "offline-session", "game": f"game-{game}",
            "version": version, **kwargs}


def _start(limit, **arm_fields):
    return [
        {"op": "running", "value": True},
        {"op": "frame", "png": "room-a.png", "expect": {"kind": "room", "room_ready": False}},
        {"op": "frame", "png": "room-b.png", "expect": {"venue": _TERMS, "room_ready": True}},
        {"op": "arm", "limit": limit, **arm_fields, "expect": {"armed": True, "confirmed": 0}},
        _game("deal"),
        {"op": "frame", "png": "table.png",
         "expect": {"kind": "playing", "room_name": _TERMS["name"], "base_score": _TERMS["base_score"],
                    "phase": "playing", "simulated_calls": 0, "confirmed": 0, "reserved": 0}},
    ]


@pytest.mark.local_capture
def test_recorded_finite_plan_counts_confirmed_new_game_and_deduplicates(recorded_case):
    steps = _start(1, venue=_TERMS) + [
        _game("playing", version=2), _game("ended", version=3), _game("settlement", version=4),
        {"op": "frame", "png": "end-a.png", "expect": {"button": _BUTTON, "simulated_calls": 0}},
        {"op": "frame", "png": "end-b.png", "current": "end-a.png",
         "expect": {"dispatch_status": "sent", "reserved": 1, "confirmed": 0}},
        _game("settlement", version=5),
        {"op": "frame", "png": "end-a.png", "expect": {"simulated_calls": 1}},
        _game("deal", 1, expect={"confirmed": 0}),
        {"op": "frame", "png": "table.png",
         "expect": {"kind": "playing", "room_name": _TERMS["name"], "base_score": 1000,
                    "confirmed": 1, "reserved": 0, "enabled": False, "phase": "complete"}},
        _game("deal", 1), _game("settlement", 1, 2),
        {"op": "frame", "png": "end-a.png"}, {"op": "frame", "png": "end-b.png"},
    ]
    data = _run(recorded_case, steps)
    assert data["summary"] == {"simulated_calls": 1, "simulated_sent": 1, "confirmed": 1,
                               "reserved": 0, "phase": "complete", "enabled": False}
    call, = data["calls"]
    send_index = call["step_index"]
    assert steps[send_index].get("current") == "end-a.png"
    assert call["guard"] is True and call["status"] == "sent"
    assert call["current_scene"]["button"] == _BUTTON
    assert call["current_sha256"] == data["steps"][send_index - 1]["png_sha256"]
    assert call["current_sha256"] != data["steps"][send_index]["png_sha256"]


@pytest.mark.local_capture
@pytest.mark.parametrize(("fields", "status", "reason", "reserved"), [
    ({"current": "lobby.png", "result": "sent"}, "not_sent", "current_changed", 0),
    ({"stop_before_send": True}, "not_sent", "guard_closed", 0),
    ({"result": "uncertain"}, "uncertain", "simulated", 1),
    ({"result": "not_sent"}, "not_sent", "simulated", 0),
])
def test_recorded_dispatch_guard_and_disposable_journal_recovery(
        recorded_case, fields, status, reason, reserved):
    steps = _start(None) + [
        _game("settlement", version=2),
        {"op": "frame", "png": "end-a.png"},
        {"op": "frame", "png": "end-b.png", **fields,
         "expect": {"dispatch_status": status, "enabled": False, "simulated_sent": 0}},
        {"op": "restart", "expect": {"reserved": reserved, "confirmed": 0,
                                     "enabled": False, "running": False}},
        {"op": "running", "value": True},
        {"op": "frame", "png": "end-a.png"}, {"op": "frame", "png": "end-b.png"},
    ]
    data = _run(recorded_case, steps)
    call, = data["calls"]
    assert call["reason"] == reason and call["status"] == status
    assert call["guard"] == ("stop_before_send" not in fields)
    assert call["current_scene"]["kind"] == ("other" if "current" in fields else "settlement")
    assert data["summary"]["simulated_sent"] == data["summary"]["confirmed"] == 0
    # An independent run must start with a fresh ledger even in the same directory.
    (recorded_case / "report.json").unlink()
    fresh = _run(recorded_case, [{"op": "tick", "expect": {"reserved": 0, "confirmed": 0}}])
    assert fresh["calls"] == []


@pytest.mark.local_capture
def test_recorded_deadline_fires_at_exact_simulated_time(recorded_case):
    data = _run(recorded_case, _start(None, deadline_ms=2500) + [
        _game("settlement", version=2),
        {"op": "frame", "png": "end-a.png", "at_ms": 2499, "expect": {"enabled": True}},
        {"op": "frame", "png": "end-b.png", "at_ms": 2500,
         "expect": {"phase": "stopped", "enabled": False, "simulated_calls": 0}},
    ])
    assert data["summary"]["reserved"] == 0


@pytest.mark.local_capture
def test_recorded_manual_deal_and_stale_and_duplicate_frames(recorded_case):
    data = _run(recorded_case, _start(1) + [
        _game("settlement", version=2),
        {"op": "frame", "png": "end-a.png", "seq": 11, "age_ms": 2000},
        {"op": "frame", "png": "end-a.png", "seq": 12},
        {"op": "frame", "png": "end-b.png", "seq": 12, "expect": {"simulated_calls": 0}},
        _game("deal", 1),
        {"op": "frame", "png": "table.png", "expect": {"confirmed": 1, "reserved": 0}},
        {"op": "stop"},
    ])
    assert data["summary"]["simulated_calls"] == data["summary"]["simulated_sent"] == 0
    assert data["summary"]["confirmed"] == 1


@pytest.mark.local_capture
def test_recorded_continuous_mode_100_simulated_deals(recorded_case):
    steps = _start(None)
    for game in range(100):
        steps.extend([
            _game("settlement", game, 2),
            {"op": "frame", "png": "end-a.png"},
            {"op": "frame", "png": "end-b.png",
             "expect": {"dispatch_status": "sent", "confirmed": game, "reserved": 1}},
            _game("deal", game + 1),
            {"op": "frame", "png": "table.png", "expect": {"confirmed": game + 1, "reserved": 0}},
        ])
    steps.append({"op": "stop", "expect": {"enabled": False}})
    data = _run(recorded_case, steps)
    assert len({c["step_index"] for c in data["calls"]}) == 100
    assert data["summary"]["simulated_calls"] == data["summary"]["simulated_sent"] == 100
    assert data["summary"]["confirmed"] == 100 and data["summary"]["reserved"] == 0
