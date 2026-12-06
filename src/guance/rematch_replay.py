"""Replay a local JSON timeline against the production rematch detector and engine.

Manifest v1 is UTF-8 JSON with exactly two root fields, for example
``{"schema":"guance.rematch-replay.v1","steps":[{"op":"scene","png":"a.png"}]}``.
PNG paths are relative to the manifest directory. Each step accepts an optional
absolute, nondecreasing ``at_ms`` on the simulated timeline (first default 0,
then +250 ms), and an ``expect`` mapping of selected observed fields.

A manifest may contain 1–4096 steps and occupy up to 1 MiB. Up to 256 PNGs
may occupy 16 MiB apiece and 256 MiB together. Each image is at most 4096
pixels per side and 8,847,360 pixels in area.

* scene(png) only detects. frame(png, current?, seq?, generation?, age_ms?,
  result?, stop_before_send?) detects and submits a synthetic window observation.
  During a callback, current (default png) supplies the immediate second image.
  result selects sent, not_sent or uncertain after visual and guard rechecks.
* running(value) controls capture state. arm(limit, venue?, deadline_ms?) confirms
  the currently verified terms or explicit {name,ticket,cap,base_score}. A null
  limit selects continuous mode. deadline_ms is absolute from the replay epoch.
* deal, playing, ended and settlement each require session, game and version.
* tick(), stop(), lost(reason), restart(). Restart reopens the same disposable
  journal. New and restarted engines start with capture and automatic rematch off.

Report steps contain op, at_ms and observed. Each scene/frame includes the
actual scene (kind, button, venue, room_name, base_score, reason). Its button is
a half-open [left,top,right,bottom] box in the source PNG. Expectations can
check these fields, armed on an arm step, any engine field in _STATE_FIELDS,
dispatch_status (null without dispatch), simulated_calls and simulated_sent.
Each in-memory click_again invocation appears in calls. summary includes
simulated_calls, simulated_sent and the last plan's confirmed/reserved counts.
The status is passed with matching assertions and completed with zero assertions.
Exit 0 means the timeline ran and any supplied expectations matched. Exit 2
indicates an input, execution, assertion or output error. Use a new .json report.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
import tempfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PureWindowsPath

import numpy as np
from PySide6.QtGui import QImage

from guance.application.rematch import RematchEngine
from guance.application.rematch_types import (
    DispatchResult, FrameObservation, Scene, Venue, WindowRef,
)
from guance.infrastructure.model.manifest import strict_json

SCHEMA = "guance.rematch-replay.v1"
REPORT_SCHEMA = "guance.rematch-report.v1"
MAX_STEPS = 4096
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_PNG_BYTES = 16 * 1024 * 1024
MAX_TOTAL_PNG_BYTES = 256 * 1024 * 1024
MAX_IMAGES = 256
MAX_SIDE = 4096
MAX_PIXELS = 4096 * 2160
_MAX_MS = 366 * 24 * 3600 * 1000
_MAX_INT = 2**63 - 1
_WALL_EPOCH = 1_700_000_000
_PNG_HEADER = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
_RESULTS = ("sent", "not_sent", "uncertain")
_GAMES = ("deal", "playing", "ended", "settlement")
_SCENE_FIELDS = ("kind", "button", "venue", "room_name", "base_score", "reason")
_STATE_FIELDS = ("phase", "enabled", "available", "running", "room_ready", "confirmed",
                 "reserved", "prior_reserved", "room", "ticket", "cap", "limit", "mode")
_VENUE_FIELDS = {"name", "ticket", "cap", "base_score"}


class _Invalid(ValueError):
    """Only fixed diagnostic codes are exposed to the report."""


def _check(condition, code: str) -> None:
    if not condition:
        raise _Invalid(code)


def _uint(value, maximum=_MAX_INT) -> bool:
    return type(value) is int and 0 <= value <= maximum


def _text(value, limit: int) -> bool:
    return isinstance(value, str) and 0 < len(value) <= limit and value.isprintable()


def _venue(value) -> bool:
    return (isinstance(value, dict) and value.keys() == _VENUE_FIELDS
            and _text(value["name"], 40)
            and all(_uint(value[k]) for k in ("ticket", "cap", "base_score")))


def _local_path(path: Path) -> Path:
    # Check the spelling before stat/resolve can follow a UNC path, device, ADS,
    # mapped network drive or a junction to a remote location.
    spelling = str(path)
    win = PureWindowsPath(spelling)
    _check(not spelling.replace("/", "\\").startswith("\\\\") and
           (not win.drive or (os.name == "nt" and len(win.drive) == 2 and win.root)),
           "local_path_required")
    parts = win.parts[1:] if win.anchor else win.parts
    for part in parts:
        _check(part == ".." or (part.isprintable() and not part.endswith((" ", "."))
               and not PureWindowsPath(part).is_reserved()
               and not any(c in '<>:"|?*' for c in part)), "invalid_path_component")
    absolute = Path(os.path.abspath(path))
    if os.name == "nt":
        import ctypes

        _check(not absolute.drive.startswith("\\\\") and
               ctypes.windll.kernel32.GetDriveTypeW(absolute.anchor) in (2, 3, 5, 6),
               "local_path_required")
    for candidate in (*reversed(absolute.parents), absolute):
        try:
            info = candidate.lstat()
        except FileNotFoundError:
            break
        _check(not stat.S_ISLNK(info.st_mode) and not (
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ), "linked_path")
    return absolute


def _read(path: Path, limit: int) -> bytes:
    info = path.stat()
    _check(stat.S_ISREG(info.st_mode), "regular_file_required")
    _check(0 < info.st_size <= limit, "file_size")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    _check(len(data) == info.st_size, "file_size")
    return data


@dataclass(frozen=True)
class _Png:
    data: bytes
    size: tuple[int, int]
    sha256: str


def _png(data: bytes) -> _Png:
    _check(len(data) >= 45 and data.startswith(_PNG_HEADER), "png_header")
    width, height = struct.unpack_from(">II", data, 16)
    _check(0 < width <= MAX_SIDE and 0 < height <= MAX_SIDE and width * height <= MAX_PIXELS,
           "png_dimensions")
    # Hand the decoder pixel chunks only. Text and ICC metadata can expand far
    # beyond the byte budget and have no role in a screen-pixel audit.
    pixels = bytearray(data[:8])
    offset = 8
    idat = False
    while offset + 12 <= len(data):
        length, tag = struct.unpack_from(">I4s", data, offset)
        end = offset + length + 12
        _check(end <= len(data), "png_chunk")
        chunk = memoryview(data)[offset + 4:end - 4]
        _check(zlib.crc32(chunk) == struct.unpack_from(">I", data, end - 4)[0], "png_checksum")
        _check(tag != b"acTL" and (tag != b"IHDR" or offset == 8), "png_single_frame")
        if tag in (b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND"):
            pixels.extend(memoryview(data)[offset:end])
        else:
            _check(tag[0] & 32, "png_unknown_chunk")
        if tag == b"IEND":
            _check(length == 0 and idat and end == len(data), "png_end")
            return _Png(bytes(pixels), (width, height), hashlib.sha256(data).hexdigest())
        idat = idat or tag == b"IDAT"
        offset = end
    raise _Invalid("png_end")


def _rgb(png: _Png) -> np.ndarray:
    image = QImage.fromData(png.data, "PNG")
    _check(not image.isNull() and (image.width(), image.height()) == png.size, "png_decode")
    # Composite transparency on black. Invisible RGB values cannot supply a button.
    image = image.convertToFormat(QImage.Format.Format_RGBA8888_Premultiplied)
    width, height = png.size
    rgba = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(height, width, 4)
    rgb = np.ascontiguousarray(rgba[:, :, :3])
    rgb.setflags(write=False)
    return rgb


class _Images:
    def __init__(self, root: Path):
        self.root = root
        files: dict[Path, _Png] = {}
        self.files = files
        self.total = 0
        # This cache belongs to one run. Only decoded pixels are reused. Every
        # frame and every dispatch recheck still goes through detector.detect.
        self.rgb = lru_cache(maxsize=3)(lambda name: _rgb(files[name]))

    def add(self, name: str) -> Path:
        _check(_text(name, 512), "invalid_png_path")
        relative = PureWindowsPath(name)
        _check(not relative.anchor and ".." not in relative.parts and ":" not in name
               and relative.suffix.lower() == ".png", "relative_png_required")
        path = self.root.joinpath(*relative.parts)
        _check(path.is_relative_to(self.root), "relative_png_required")
        if path in self.files:
            return path
        _check(len(self.files) < MAX_IMAGES, "image_count")
        data = _read(_local_path(path), min(MAX_PNG_BYTES, MAX_TOTAL_PNG_BYTES - self.total))
        self.files[path] = _png(data)
        self.total += len(data)
        self.rgb(path)  # Validate even a current image never requested by the engine.
        return path


def _expectations(step: dict) -> None:
    allowed = {*_STATE_FIELDS, "simulated_calls", "simulated_sent", "dispatch_status"}
    if step["op"] in ("scene", "frame"):
        allowed.update(_SCENE_FIELDS)
    if step["op"] == "arm":
        allowed.add("armed")
    expected = step.get("expect", {})
    _check(isinstance(expected, dict) and expected.keys() <= allowed, "invalid_expectation")
    for key, value in expected.items():
        if key in ("enabled", "available", "running", "room_ready", "armed"):
            valid = type(value) is bool
        elif key == "button":
            valid = value is None or (isinstance(value, list) and len(value) == 4
                                      and all(_uint(n, MAX_SIDE) for n in value))
        elif key == "venue":
            valid = value is None or _venue(value)
        elif key == "dispatch_status":
            valid = value is None or value in _RESULTS
        elif key in ("kind", "room_name", "reason", "phase", "room", "mode"):
            valid = value == "" or _text(value, 80)
        else:
            nullable = key in ("ticket", "cap", "limit", "base_score")
            valid = _uint(value) or (value is None and nullable)
        _check(valid, "invalid_expectation")


def _validate_step(step, previous_ms: int, images: _Images) -> int:
    _check(isinstance(step, dict) and isinstance(step.get("op"), str), "invalid_step")
    op = step["op"]
    required, optional = set(), set()
    if op in ("scene", "frame"):
        required = {"png"}
        if op == "frame":
            optional = {"current", "seq", "generation", "age_ms", "result", "stop_before_send"}
            _check(all(_uint(step.get(k, 0)) for k in ("seq", "generation"))
                   and _uint(step.get("age_ms", 0), _MAX_MS)
                   and step.get("result", "sent") in _RESULTS
                   and type(step.get("stop_before_send", False)) is bool, "invalid_frame")
    elif op in _GAMES:
        required = {"session", "game", "version"}
        _check(all(_text(step.get(k), 1024) for k in ("session", "game"))
               and _uint(step.get("version")), "invalid_game")
    elif op == "arm":
        required, optional = {"limit"}, {"venue", "deadline_ms"}
        limit = step.get("limit")
        _check(limit is None or (_uint(limit) and limit >= 1), "invalid_limit")
        _check("venue" not in step or _venue(step["venue"]), "invalid_venue")
        _check("deadline_ms" not in step or _uint(step["deadline_ms"], _MAX_MS), "invalid_deadline")
    elif op == "running":
        required = {"value"}
        _check(type(step.get("value")) is bool, "invalid_running")
    elif op == "lost":
        required = {"reason"}
        _check(_text(step.get("reason"), 64), "invalid_reason")
    elif op not in ("tick", "stop", "restart"):
        raise _Invalid("unknown_operation")
    _check(required <= step.keys() <= required | optional | {"op", "at_ms", "expect"},
           "invalid_step_fields")
    at = step.get("at_ms", previous_ms + 250)
    _check(_uint(at, _MAX_MS) and at >= previous_ms, "invalid_time")
    _expectations(step)
    for field in ("png", "current"):
        if field in step:
            step[field] = images.add(step[field])
    return at


def _scene(scene: Scene) -> dict:
    venue = scene.venue
    terms = None if venue is None else {
        "name": venue.name, "ticket": venue.ticket, "cap": venue.cap, "base_score": venue.base_score,
    }
    return {"kind": scene.kind, "button": list(scene.button) if scene.button is not None else None,
            "venue": terms, "room_name": scene.room_name, "base_score": scene.base_score,
            "reason": scene.reason}


class _Replay:
    def __init__(self, journal: Path, images: _Images, calls: list):
        from guance.infrastructure.vision.rematch import RematchDetector

        self.journal = journal
        self.images = images
        self.detector = RematchDetector()
        self.calls = calls
        self.sent = 0
        self.seq = 0
        self.at_ms = 0
        self.engine = self._open()

    def _open(self) -> RematchEngine:
        return RematchEngine(self.journal, clock=lambda: self.at_ms / 1000,
                             wall_clock=lambda: _WALL_EPOCH + self.at_ms / 1000)

    def _arm(self, step: dict) -> bool:
        if "venue" in step:
            venue = Venue(**step["venue"])
        else:
            state = self.engine.snapshot()
            if not state["room"]:
                return False
            venue = Venue(state["room"], state["ticket"], state["cap"], state["base_score"])
        deadline = _WALL_EPOCH + step["deadline_ms"] / 1000 if "deadline_ms" in step else None
        return self.engine.arm(venue, step["limit"], deadline)

    def _frame(self, step: dict, row: dict, scene: Scene) -> str | None:
        size = self.images.files[step["png"]].size
        self.seq = step.get("seq", self.seq + 1)
        captured_ms = self.at_ms - step.get("age_ms", 0)
        window = WindowRef(1, 1, (0, 0, *size), 96, step.get("generation", 0))
        frame = FrameObservation(window, self.seq, captured_ms / 1000, size, scene)
        row.update(seq=self.seq, generation=window.generation, captured_ms=captured_ms)

        def click_again(observation: FrameObservation, guard: Callable[[], bool]) -> DispatchResult:
            # This synchronous callback has only in-memory effects. Its input
            # frame identity and its guard are supplied exclusively by the engine.
            name = step.get("current", step["png"])
            current = self.images.files[name]
            call = {"step_index": row["index"], "seq": observation.seq, "at_ms": self.at_ms,
                    "current_sha256": current.sha256, "status": "error"}
            self.calls.append(call)
            live = self.detector.detect(self.images.rgb(name))
            call["current_scene"] = _scene(live)
            old = observation.scene
            matches = (current.size == observation.size and live.kind == old.kind == "settlement"
                       and live.button is not None and live.button == old.button
                       and live.venue == old.venue and live.room_name == old.room_name
                       and live.base_score == old.base_score)
            if step.get("stop_before_send"):
                self.engine.stop("replay_stop")
            call["guard"] = guard()
            if not call["guard"]:
                result = DispatchResult("not_sent", "guard_closed")
            elif not matches:
                result = DispatchResult("not_sent", "current_changed")
            else:
                result = DispatchResult(step.get("result", "sent"), "simulated")
            call.update(status=result.status, reason=result.reason)
            self.sent += int(result.status == "sent")
            return result

        result = self.engine.frame(frame, click_again)
        # The production engine treats exceptions during dispatch as uncertain.
        # A detector/runner error must still fail this evidence command.
        _check(not self.calls or self.calls[-1]["status"] != "error", "current_detection_failed")
        return result.status if result is not None else None

    def step(self, step: dict, row: dict) -> dict:
        op = step["op"]
        self.at_ms = row["at_ms"]
        observed = {"dispatch_status": None}
        if op in ("scene", "frame"):
            name = step["png"]
            png = self.images.files[name]
            scene = self.detector.detect(self.images.rgb(name))
            row.update(scene=_scene(scene), png_sha256=png.sha256, size=list(png.size))
            observed.update(row["scene"])
            if op == "frame":
                observed["dispatch_status"] = self._frame(step, row, scene)
        elif op in _GAMES:
            self.engine.game(op, step["session"], step["game"], step["version"])
        elif op == "running":
            self.engine.set_running(step["value"])
        elif op == "arm":
            observed["armed"] = self._arm(step)
        elif op == "stop":
            self.engine.stop("replay_stop")
        elif op == "lost":
            self.engine.lost(step["reason"])
        elif op == "restart":
            self.engine.close()
            self.engine = self._open()
            self.seq = 0
        elif op == "tick":
            self.engine.tick()
        state = self.engine.snapshot()
        _check(state["available"], "journal_unavailable")
        observed.update({key: state[key] for key in _STATE_FIELDS})
        observed.update(simulated_calls=len(self.calls), simulated_sent=self.sent)
        row["observed"] = observed
        return {key: observed[key] for key in ("simulated_calls", "simulated_sent", "confirmed",
                                              "reserved", "phase", "enabled")}


def _execute(manifest: Path, journal: Path, report: dict) -> None:
    raw = _read(manifest, MAX_MANIFEST_BYTES)
    report["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        data = strict_json(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        raise _Invalid("invalid_json") from None
    _check(isinstance(data, dict) and data.keys() == {"schema", "steps"}
           and data["schema"] == SCHEMA, "invalid_schema")
    steps = data["steps"]
    _check(isinstance(steps, list) and 1 <= len(steps) <= MAX_STEPS, "step_count")
    images = _Images(manifest.parent)
    times = []
    at = -250
    for index, step in enumerate(steps):
        report["step_index"] = index
        at = _validate_step(step, at, images)
        times.append(at)
    del report["step_index"]
    replay = _Replay(journal, images, report["calls"])
    try:
        for index, (step, at) in enumerate(zip(steps, times, strict=True)):
            report["step_index"] = index
            row = {"index": index, "op": step["op"], "at_ms": at}
            report["steps"].append(row)
            report["summary"] = replay.step(step, row)
            expected = step.get("expect", {})
            row["mismatches"] = [k for k, v in expected.items() if row["observed"][k] != v]
            report["assertions_checked"] += len(expected)
            report["mismatch_count"] += len(row["mismatches"])
        del report["step_index"]
        if report["mismatch_count"]:
            raise _Invalid("expectation_mismatch")
    finally:
        replay.engine.close()
    report["status"] = "passed" if report["assertions_checked"] else "completed"


def run(manifest: Path, report: Path) -> int:
    """Write an offline evidence report at a fresh local path. Return 0 or 2."""
    record = {"schema": REPORT_SCHEMA, "mode": "offline", "status": "failed",
              "steps": [], "calls": [], "summary": {}, "assertions_checked": 0, "mismatch_count": 0}
    try:
        report = _local_path(report)
        _check(report.suffix.lower() == ".json" and not report.exists(), "fresh_report_required")
        report.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".rematch-", dir=report.parent) as scratch:
            try:
                source = _local_path(manifest)
                if source == report:
                    return 2
                _execute(source, Path(scratch) / "ledger.sqlite", record)
            except _Invalid as exc:
                record["error"] = str(exc)
            except Exception as exc:
                # A decoder, a missing packaged dependency or IO can fail. Do
                # not expose file paths, supplied identifiers or third-party text.
                record["error"] = type(exc).__name__
                if isinstance(exc, ModuleNotFoundError) and exc.name in ("cv2", "numpy", "PySide6"):
                    record["missing_module"] = exc.name
            staging = Path(scratch) / "report.json"
            staging.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2)
                               + "\n", encoding="utf-8")
            _local_path(report)
            # Both operations publish a complete file and fail if another run
            # has already claimed the target. The staging file is on this volume.
            if os.name == "nt":
                staging.rename(report)
            else:
                os.link(staging, report)
    except (OSError, ValueError):
        return 2
    return 0 if record["status"] in ("completed", "passed") and "error" not in record else 2
