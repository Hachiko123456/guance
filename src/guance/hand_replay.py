"""Offline Phase 1 evidence entry, called before ordinary GUI startup.

The v1 manifest is local UTF-8 JSON (1 MiB maximum). Its `frames` map
contains up to eight name -> SHA-256 entries for sibling <name>.png files.
`positions` holds up to four {view, declared_facts, ranks_sha256?} records.
Only typed public-plus-self positions with synthetic history enter the model.
`steps` holds up to 80 {id, op, arg?, expect?} records in delivery order.
Names are short lowercase ASCII identifiers. The generator documents every
operation and emits the complete, editable timeline. Expectations compare
selected observed fields *after* delivery. Card slots start at one, candidate
indices start at zero. Frame steps always await a fresh recognition completion.

The report and its adjacent artifact directory travel together. Use a fresh
report filename on each run. Inputs, weights, and release files are read-only.
"""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import struct
import sys
import tempfile
import threading
import time
from zipfile import ZipFile

from guance.config import app_paths, ensure_app_paths
from guance.contracts import (
    CanonicalPublicGameView, DeclaredFacts, PublicRecommendationRequestV2, RequestIdentity,
)
from guance.infrastructure.model.danks_v3.source_identity import CHECKPOINT_SHA256
from guance.infrastructure.model.manifest import strict_json
from guance.infrastructure.model.package_assets import DANKS_BUNDLE_DIR_NAME


SCHEMA = "guance.hand-replay.v1"
MAX_PNG = 8 * 1024 * 1024
MAX_SECONDS = 180
_NAME = re.compile(r"[a-z][a-z0-9-]{0,39}\Z")
_HASH = re.compile(r"[a-f0-9]{64}\Z")
_SNAPSHOT = ("status", "reason", "comparison", "candidate_index", "frame_seq", "faces",
             "selected_slots", "target_slots", "target_faces")
_OBSERVED = {*_SNAPSHOT, "my_turn", "advice_visible", "candidate_count", "phase"}
_NO_ARG = {"ready", "pause", "reconnect", "mark", "restart", "screenshot", "diagnostics", "batch"}


class ReplayError(ValueError):
    """Only bounded public diagnostics from this module enter the report."""


def require(ok, message):
    if not ok:
        raise ReplayError(message)


def digest_file(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def local_path(path):
    """Reject network shares before resolving or opening caller-supplied paths."""
    if PureWindowsPath(path).is_absolute() and PureWindowsPath(path).drive.startswith("\\\\"):
        raise ReplayError("local filesystem path required")
    return path.resolve()


def ranks_digest(result):
    """Fingerprint the ordered model actions, independent of timing and float formatting."""
    actions = [[c.rank, c.kind, list(c.cards)] for c in result.candidates]
    return sha256(json.dumps(actions, separators=(",", ":")).encode("ascii")).hexdigest()


def _bounded_read(path, limit):
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    require(len(data) <= limit, "input exceeds size limit")
    return data


def _name(value):
    return isinstance(value, str) and _NAME.fullmatch(value) and not Path(value).is_reserved()


def _expected(key, value):
    if key in {"status", "phase", "reason", "comparison"}:
        return isinstance(value, str) and re.fullmatch(r"[a-z0-9_-]{0,64}", value)
    if key in {"my_turn", "advice_visible"}:
        return type(value) is bool
    if key in {"candidate_count", "frame_seq"}:
        return type(value) is int and 0 <= value < 10000
    if key == "candidate_index":
        return type(value) is int and -1 <= value < 5
    if not isinstance(value, list) or len(value) > 27:
        return False
    if key in {"selected_slots", "target_slots"}:
        return all(type(v) is int and 1 <= v <= 27 for v in value)
    return all(isinstance(v, str) and re.fullmatch(r"(?:[AKQJ2-9]|10)[SHDC]\*?|[BR]J", v)
               for v in value)


def _load(manifest, record):
    raw = _bounded_read(manifest, 1024 * 1024)
    record["manifest_sha256"] = sha256(raw).hexdigest()
    data = strict_json(raw.decode("utf-8-sig"))
    fields = {"schema", "frames", "positions", "steps"}
    require(isinstance(data, dict) and fields <= set(data) <= fields | {"provenance"}
            and data["schema"] == SCHEMA, "unknown manifest schema")
    provenance = data.get("provenance", {})
    require(isinstance(provenance, dict) and set(provenance) <= {"lead_reference", "frozen_zip"}
            and all(isinstance(v, str) and _HASH.fullmatch(v) for v in provenance.values()),
            "invalid provenance digests")
    record["input_provenance_sha256"] = provenance
    frames, positions, steps = data["frames"], data["positions"], data["steps"]
    require(isinstance(frames, dict) and 1 <= len(frames) <= 8, "invalid frame count")
    require(isinstance(positions, dict) and 1 <= len(positions) <= 4, "invalid position count")
    require(isinstance(steps, list) and 1 <= len(steps) <= 80, "invalid step count")
    images = {}
    for name, digest in frames.items():
        require(_name(name) and isinstance(digest, str) and _HASH.fullmatch(digest),
                "invalid frame identifier or digest")
        path = (manifest.parent / (name + ".png")).resolve()
        require(path.parent == manifest.parent, "frame outside manifest directory")
        image = _bounded_read(path, MAX_PNG)
        require(sha256(image).hexdigest() == digest, "frame SHA-256 mismatch")
        require(image.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR") and len(image) >= 33,
                "invalid PNG header")
        width, height = struct.unpack_from(">II", image, 16)
        require(0 < width <= 4096 and 0 < height <= 2160, "invalid frame dimensions")
        images[name] = image
    record["frames_sha256"] = dict(frames)
    parsed = {}
    for name, pos in positions.items():
        require(_name(name) and isinstance(pos, dict) and
                {"view", "declared_facts"} <= set(pos) <= {"view", "declared_facts", "ranks_sha256"},
                "invalid position")
        view = CanonicalPublicGameView.from_dict(pos["view"])
        facts = DeclaredFacts.from_dict(pos["declared_facts"])
        facts.validate_for_view(view)
        require(facts.history_origin == "synthetic_normal_entry", "synthetic positions required")
        reference = pos.get("ranks_sha256")
        require(reference is None or isinstance(reference, str) and _HASH.fullmatch(reference),
                "invalid ranked-action digest")
        parsed[name] = (view, facts, reference)
    seen = {}
    for step in steps:
        require(isinstance(step, dict) and {"id", "op"} <= set(step) <= {"id", "op", "arg", "expect"}
                and _name(step["id"]) and step["id"] not in seen, "invalid or duplicate step")
        op, arg = step["op"], step.get("arg")
        if op in _NO_ARG:
            valid = "arg" not in step
        elif op in {"observe", "away", "infer"}:
            valid = arg in parsed
        elif op in {"frame", "scaled"}:
            valid = arg in images
        elif op == "hold":
            valid = (isinstance(arg, dict) and set(arg) == {"frame", "seconds"}
                     and arg["frame"] in images and type(arg["seconds"]) is int and 1 <= arg["seconds"] <= 20)
        elif op in {"repeat", "late", "timeout"}:
            valid = seen.get(arg) == "infer"
        elif op == "choose":
            valid = type(arg) is int and 0 <= arg < 5
        elif op == "window":
            valid = arg in ("waiting_window", "resizing")
        elif op in {"export", "summary"}:
            valid = seen.get(arg) == "mark"
        else:
            valid = False
        require(valid, "unknown operation or invalid argument")
        expected = step.get("expect", {})
        require(isinstance(expected, dict) and expected.keys() <= _OBSERVED and
                all(_expected(k, v) for k, v in expected.items()), "invalid expectation")
        seen[step["id"]] = op
    return parsed, images, steps


@contextmanager
def _environment(**settings):
    previous = {key: os.environ.get(key) for key in settings}
    os.environ.update(settings)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _wait(app, predicate, deadline, what):
    from PySide6.QtCore import QEventLoop

    while time.monotonic() < deadline:
        app.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        value = predicate()
        if value:
            return value
        time.sleep(0.005)
    raise ReplayError(f"timed out waiting for {what}")


def _frame_completed(snap, previous):
    # A resize can publish the *new* sequence synchronously inside offer_frame.
    # Only a recognition/verification outcome at that sequence is a completion.
    return snap["frame_seq"] > previous and (
        snap["status"] in {"ready", "pass"} or snap["reason"] in {
            "confirming_hand", "waiting_table", "waiting_hand", "hand_obscured", "unstable_layout",
            "uncertain_corner", "inconsistent_hand", "hand_changed", "target_unavailable", "vision_error",
        }
    )


def _inspect_case(path, case_id):
    """Verify the exported, portable bytes before publishing them alongside the report."""
    require(0 < path.stat().st_size <= 4 * 1024 * 1024, "invalid exported ZIP size")
    with ZipFile(path) as z:
        members = z.infolist()
        require(0 < len(members) <= 64 and sum(i.file_size for i in members) <= 32 * 1024 * 1024
                and z.testzip() is None, "case ZIP integrity failed")
        manifest = json.loads(z.read("manifest.json"))
        source_bytes = z.read("source.json")
        require(manifest["schema"] in {"guance.hand-case.v1", "guance.hand-case.v2"} and manifest["id"] == case_id and
                manifest["marked"] is True and sha256(source_bytes).hexdigest() == manifest["source_sha256"],
                "case identity, mark or source integrity failed")
        source = json.loads(source_bytes)
        result = source.get("result", {})
        events = [json.loads(line) for line in z.read("events.jsonl").splitlines()]
        kinds = Counter(e["kind"] for e in events)
        require(kinds["mark"] > 0, "case timeline missing manual mark")
        allowed = {"manifest.json", "source.json", "events.jsonl"}
        if manifest["schema"] == "guance.hand-case.v2":
            from guance.application.case_summary import summarize_case, summary_text
            allowed.add("摘要.txt")
            expected = summary_text(summarize_case(manifest, source, events))
            require(z.read("摘要.txt").decode("utf-8-sig").strip() == expected.strip(),
                    "Chinese export summary differs from validated case")
        for frame in manifest["frames"]:
            digest = frame["sha256"]
            name = f"frames/{digest}.png"
            require(_HASH.fullmatch(digest) and frame["member"] == name, "invalid case image member")
            data = z.read(name)
            left, top, right, bottom = frame["crop_box"]
            require(0 <= left < right <= frame["width"] and 0 < top < bottom <= frame["height"]
                    and sha256(data).hexdigest() == digest and data.startswith(b"\x89PNG\r\n\x1a\n")
                    and struct.unpack_from(">II", data, 16) == (right - left, bottom - top),
                    "case hand crop integrity failed")
            allowed.add(name)
        require(sorted(allowed) == sorted(z.namelist()), "unexpected case archive members")
    return {"state_version": manifest["state_version"], "marked": True, "event_counts": dict(kinds),
            "source_sha256": manifest["source_sha256"], "crop_count": len(manifest["frames"]),
            "result_status": result.get("status"), "error_code": result.get("error_code", ""),
            "candidate_count": len(result.get("candidates", [])), "members": len(members)}


class _Replay:
    def __init__(self, app, paths, positions, images, artifacts):
        from guance.infrastructure.model.client import InferenceClient

        self.app, self.paths = app, paths
        self.positions, self.images = positions, images
        self.artifacts = artifacts
        self.session = self.engine = None
        self.deadline = time.monotonic() + MAX_SECONDS
        self.results, self.statuses = [], []
        self.deliveries, self.marked = {}, {}
        self.sequence = 0
        bundle = paths["root_dir"] / "data" / "models" / "catalog" / DANKS_BUNDLE_DIR_NAME
        self.client = InferenceClient(bundle, requested_device="cpu", threads=1,
                                      timeout_seconds=20, load_timeout_seconds=60,
                                      on_result=self.results.append, on_status=self.statuses.append)

    def wait(self, predicate, what, seconds=5):
        return _wait(self.app, predicate, min(self.deadline, time.monotonic() + seconds), what)

    def open_ui(self):
        from PySide6.QtCore import QObject, Signal
        from guance.presentation.app import create_ui
        from guance.presentation.hand_session import install_hand_review
        from guance.presentation.viewmodel import GuanceViewModel

        class ReplaySource(QObject):
            frame = Signal(object)
            waiting = Signal(str)

            def start(self):
                self.active = True

            def stop(self):
                self.active = False

        self.vm = GuanceViewModel()
        self.source = ReplaySource()
        self.source.active = False
        listed = False

        def initial_list():
            nonlocal listed
            listed = True

        self.vm.handCaseListLoaded.connect(initial_list)
        try:
            self.session = install_hand_review(self.vm, self.paths, source_factory=lambda parent: self.source)
            self.engine = create_ui(self.app, self.vm)
            self.root = self.engine.rootObjects()[0]
            self.root.resize(1080, 820)
            self.root.show()
            self.wait(lambda: listed and self.root.isExposed(), "initial case refresh and QML window exposure")
        finally:
            self.vm.handCaseListLoaded.disconnect(initial_list)

    def close_ui(self):
        from PySide6.QtCore import QCoreApplication, QEvent

        if self.session is not None:
            self.session.close()
            self.session = None
        if self.engine is not None:
            self.root.hide()
            self.engine.deleteLater()
            QCoreApplication.sendPostedEvents(self.engine, QEvent.Type.DeferredDelete)
            self.engine = None

    def snapshot(self):
        snap = self.vm.liveHand.snapshot
        source = self.vm.hand_source()
        return {**{key: snap[key] for key in _SNAPSHOT}, "my_turn": self.vm.myTurn,
                "advice_visible": self.vm.adviceVisible, "candidate_count": len(self.vm.adviceCandidates),
                "phase": self.vm.phase, "displayed_request_id": source["result"]["request_id"] if source else None}

    def frame(self, arg, row, scaled):
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QImage
        from guance.infrastructure.vision.window import image_rgb

        image = QImage.fromData(self.images[arg], "PNG")
        require(not image.isNull(), "PNG decoding failed")
        if scaled:
            image = image.scaledToWidth(image.width() * 3 // 4, Qt.TransformationMode.SmoothTransformation)
        hand = self.vm.liveHand
        before = hand.snapshot["frame_seq"]
        row.update(frame=arg, previous_frame_seq=before, size=[image.width(), image.height()])
        hand.offer_frame(image_rgb(image))
        self.wait(lambda: _frame_completed(hand.snapshot, before), "recognition completion", seconds=8)

    def infer(self, name, arg, row):
        view, facts, reference = self.positions[arg]
        require(self.vm.myTurn, "inference requires own turn")
        self.results.clear()
        status_start = len(self.statuses)
        request = PublicRecommendationRequestV2(RequestIdentity(name, *view.key), view, facts)
        request_id = self.client.submit(request)
        require(request_id, "worker rejected request")

        def completed():
            for state in self.statuses[status_start:]:
                if state.state.value in ("error", "timeout", "unavailable"):
                    raise ReplayError("worker " + (state.error_code or state.state.value))
            return self.results

        result = self.wait(completed, "DanKS CPU worker", seconds=85)[0]
        ready = next((s for s in reversed(self.statuses) if s.state.value == "ready"), None)
        require(ready is not None, "worker readiness missing")
        metadata = ready.get("metadata", {})
        row["model"] = {
            "provider": result.provider, "device": metadata.get("actual_device"),
            "model_sha256": result.model_fingerprint, "status": result.status,
            "error_code": result.error_code, "request_id": request_id,
            "elapsed_ms": round(result.elapsed_ms, 2), "ranks_sha256": ranks_digest(result),
            "candidates": [{"rank": c.rank, "kind": c.kind, "cards": list(c.cards)}
                           for c in result.candidates],
        }
        require(result.status == "ready" and result.request_id == request_id and result.key == view.key
                and result.provider == metadata.get("provider") == "danks_v3"
                and metadata.get("actual_device") == "cpu"
                and result.model_fingerprint == metadata.get("model_sha256") == CHECKPOINT_SHA256,
                "DanKS result identity, fingerprint, readiness or CPU check failed")
        if reference is not None:
            row["model"]["reference_ranks_sha256"] = reference
            require(ranks_digest(result) == reference, "ranked actions differ from frozen reference")
        self.sequence += 1
        self.deliveries[name] = (view, facts, result, self.sequence)
        self.publish(*self.deliveries[name])

    def publish(self, view, facts, result, sequence):
        wire = result.to_dict()
        self.vm.apply_advice({**wire, "_model_selection_generation": 0, "_model_ui_sequence": sequence,
                              "_hand_review_source": {"view": view.to_dict(), "result": wire,
                                                      "declared_facts": facts.to_dict()}})

    def mark(self, name, row):
        turn = self.vm.hand_turn()
        require(turn is not None, "mark requires current own turn")
        completed = []

        def marked():
            if completed and any(c["id"] == completed[-1] and c.get("marked")
                                 and c["state_version"] == turn[2] for c in self.vm.handCases):
                return completed[-1]

        self.vm.handCaseMarked.connect(completed.append)
        try:
            self.vm.request_mark_hand_case()
            case_id = self.wait(marked, "marked case")
        finally:
            self.vm.handCaseMarked.disconnect(completed.append)
        self.marked[name] = case_id
        row.update(case_id=case_id, marked=True, state_version=turn[2], feedback=self.vm.handCaseFeedback)

    def export(self, name, mark, row):
        case_id = self.marked[mark]
        self.session.refresh_cases()
        self.wait(lambda: any(c["id"] == case_id and c.get("marked") for c in self.vm.handCases),
                  "persisted marked case list")
        directory = self.paths["exports_dir"]
        expected = directory / (case_id + ".zip")
        prior = expected.stat().st_mtime_ns if expected.exists() else None
        self.vm.request_export_hand_case(case_id)
        def completed():
            feedback = self.vm.handCaseFeedback
            return ({expected} if expected.is_file() and expected.stat().st_mtime_ns != prior
                    and feedback.startswith("已导出") and expected.name in feedback else set())

        new = self.wait(completed, "case export feedback and ZIP")
        require(len(new) == 1, "ambiguous case export")
        archive = new.pop()
        require(archive.resolve().is_relative_to(directory.resolve()), "invalid export directory")
        summary = _inspect_case(archive, case_id)
        destination = self.artifacts / (name + ".zip")
        shutil.copyfile(archive, destination)
        row.update(case_id=case_id, case=summary, members=summary["members"], artifact=self.artifact(destination),
                   feedback=self.vm.handCaseFeedback)

    def artifact(self, path):
        return {"path": path.relative_to(self.artifacts.parent).as_posix(),
                "bytes": path.stat().st_size, "sha256": digest_file(path)}

    def rendered_hand(self, image):
        from PySide6.QtGui import QTransform
        from PySide6.QtQuick import QQuickItem
        from guance.infrastructure.vision.window import image_rgb

        strip = self.root.findChild(QQuickItem, "liveHandStrip")
        require(strip is not None, "QML live hand strip missing")
        scale = QTransform.fromScale(image.width() / self.root.width(), image.height() / self.root.height())
        pixels = image_rgb(image)
        colors = [strip.property(prop).getRgb()[:3] for prop in ("targetColor", "selectedColor")]
        boxes, targets, selected = {}, [], []
        pending = [strip]
        while pending:
            item = pending.pop()
            pending.extend(item.childItems())
            match = re.fullmatch(r"liveHandSlot-([1-9][0-9]?)", item.objectName())
            if not (match and item.isVisible() and item.property("imageVisible")):
                continue
            rect = scale.mapRect(item.mapRectToScene(item.boundingRect())).toAlignedRect()
            if rect.isEmpty() or not image.rect().contains(rect) or any(rect.intersects(r) for r in boxes.values()):
                continue
            index = int(match[1])
            boxes[index] = rect
            x, y, width, height = rect.getRect()
            # Look for vertical border strokes on BOTH sides in the actual grab.
            # Cropped rank/suit glyphs in the interior cannot satisfy this test.
            middle = pixels[y + height // 3:y + 2 * height // 3, x:x + width]
            band = max(1, width // 4)
            for color, marked in zip(colors, (targets, selected)):
                mask = (middle == color).all(axis=2)
                if mask[:, :band].any(axis=1).sum() >= max(2, height // 8) and (
                        mask[:, -band:].any(axis=1).sum() >= max(2, height // 8)):
                    marked.append(index)
        return {"page": "assistant", "count": len(boxes),
                "slot_rects_px": [list(boxes[i].getRect()) for i in sorted(boxes)],
                "slot_indices": sorted(boxes), "target_slots": sorted(targets), "selected_slots": sorted(selected)}

    def screenshot(self, name, row):
        from PySide6.QtQuick import QQuickItem

        snap = self.vm.liveHand.snapshot  # Hold the requested state even if the live frame expires.
        expected_indices = list(range(1, len(snap["faces"]) + 1))
        image = None

        def rendered():
            nonlocal image
            image = self.root.grabWindow()
            if image.isNull():
                return False
            if self.vm.page == "diagnostics":
                picker = self.root.findChild(QQuickItem, "handCasePicker")
                if picker is None or not picker.isVisible():
                    return False
                row["qml"] = {"page": "diagnostics", "case_count": picker.property("count")}
                summary = self.vm.handCaseSummary
                if summary:
                    wanted = {"handCaseHeadline": summary["headline"]}
                    wanted.update({"handCase_" + k: summary[k] for k in
                                   ("recommendation", "selection", "finding", "basis") if summary.get(k)})
                    seen = {}
                    pending = [self.root.contentItem()]
                    while pending:
                        item = pending.pop()
                        if item.objectName() in wanted and item.isVisible():
                            seen[item.objectName()] = item.property("text")
                        pending.extend(item.childItems())
                    if seen != wanted:
                        return False
                    row["qml"]["visible_summary"] = seen
                return row["qml"]["case_count"] == len(self.vm.handCases)
            drawn = row["qml"] = self.rendered_hand(image)
            return (drawn["slot_indices"] == expected_indices and
                    all(drawn[k] == snap[k] for k in ("target_slots", "selected_slots")))

        try:
            self.wait(rendered, "QML face images, slot geometry and rendered borders", seconds=2)
        finally:
            if image is not None and not image.isNull():
                path = self.artifacts / (name + ".png")
                require(image.save(str(path), "PNG"), "QML window grab failed")
                row.update(size=[image.width(), image.height()], artifact=self.artifact(path))

    def step(self, step, row):
        op, name, arg = step["op"], step["id"], step.get("arg")
        if op in ("ready", "pause", "reconnect"):
            phase = {"ready": "ready", "pause": "stopped", "reconnect": "waiting"}[op]
            self.vm.apply_status({"running": op != "pause", "phase": phase})
        elif op in ("observe", "away"):
            view = self.positions[arg][0]
            observation = view.to_observation().to_dict()
            if op == "away":
                observation.update(current_seat=(view.my_seat + 3) % 4, state_version=view.state_version + 1)
            self.vm.apply_observation(observation)
            row.update(position=arg, state_version=observation["state_version"])
        elif op == "infer":
            self.infer(name, arg, row)
        elif op in ("repeat", "late", "timeout"):
            view, facts, result, sequence = self.deliveries[arg]
            previous = self.snapshot()["displayed_request_id"]
            if op != "repeat":
                self.sequence += 1
                sequence = self.sequence
            if op == "timeout":
                result = replace(result, request_id=name, status="unavailable", candidates=(),
                                 error_code="MODEL_TIMEOUT", error_message="MODEL_TIMEOUT")
            row.update(result_from=arg, request_id=result.request_id, delivery_sequence=sequence)
            self.publish(view, facts, result, sequence)
            if op == "repeat":
                require(self.snapshot()["displayed_request_id"] == previous,
                        "redelivery changed the displayed request")
        elif op == "choose":
            require(arg < len(self.vm.adviceCandidates), "candidate index is unavailable")
            self.vm.liveHand.choose_candidate(arg)
        elif op in ("frame", "scaled"):
            self.frame(arg, row, scaled=op == "scaled")
        elif op == "window":
            require(self.source.active, "replay source is inactive")
            self.source.waiting.emit(arg)
        elif op == "hold":
            end = time.monotonic() + arg["seconds"]
            count = 0
            while time.monotonic() < end:
                self.frame(arg["frame"], row, scaled=False)
                count += 1
                until = min(end, time.monotonic() + 0.13)
                self.wait(lambda: time.monotonic() >= until, "paced observation")
            row["observed_frames"] = count
        elif op == "mark":
            self.mark(name, row)
        elif op == "restart":
            self.close_ui()
            self.open_ui()
            if self.marked:
                self.wait(lambda: set(self.marked.values()) <=
                          {c["id"] for c in self.vm.handCases if c.get("marked")}, "initial saved case list")
        elif op == "export":
            self.export(name, arg, row)
        elif op == "summary":
            case_id = self.marked[arg]
            self.vm.request_hand_case_summary(case_id)
            self.wait(lambda: self.vm.handCaseId == case_id and self.vm.handCaseSummary,
                      "selected Chinese summary")
            row["summary"] = dict(self.vm.handCaseSummary)
        elif op == "batch":
            from PySide6.QtCore import QTimer
            beats = []
            pulse = QTimer()
            pulse.setInterval(25)
            pulse.timeout.connect(lambda: beats.append(time.monotonic()))
            pulse.start()
            try:
                self.vm.request_recompute_hand_cases()
                require(self.vm.handBatchBusy, "historical batch did not start")
                self.wait(lambda: not self.vm.handBatchBusy, "historical batch", seconds=80)
            finally:
                pulse.stop()
            gaps = sorted(1000 * (b - a) for a, b in zip(beats, beats[1:]))
            row["ui_pulses"] = len(beats)
            row["ui_timer_p95_ms"] = round(gaps[int((len(gaps) - 1) * .95)], 2) if gaps else None
            row["ui_timer_max_ms"] = round(max(gaps), 2) if gaps else None
            row["batch"] = self.vm.handBatchResult
        elif op == "diagnostics":
            self.vm.navigate("diagnostics")
            self.wait(lambda: self.vm.page == "diagnostics", "diagnostics page")
        elif op == "screenshot":
            self.screenshot(name, row)


def run(manifest: Path, report: Path) -> int:
    """Return 0 for a completed matching timeline, 2 on failure. Outputs are write-once."""
    try:
        report = local_path(report)
    except (ValueError, OSError):
        return 2
    if report.suffix.lower() != ".json" or report.exists():
        return 2
    record = {"schema": "guance.hand-replay-report.v1", "status": "failed",
              "frozen": bool(getattr(sys, "frozen", False)), "steps": [],
              "model_boundary": "production InferenceClient -> same executable --model-worker (CPU)",
              "presentation_boundary": "typed advice envelope -> GuanceViewModel -> hand session -> QML",
              "frame_source": "local PNG on Qt owner thread",
              "restart_boundary": "new view model, QML engine and case store in the same QApplication"}
    try:
        manifest = local_path(manifest)
        if manifest == report:
            return 2
        positions, images, steps = _load(manifest, record)
        from PySide6.QtCore import QThread
        from PySide6.QtGui import QFontDatabase
        from PySide6.QtWidgets import QApplication

        report.parent.mkdir(parents=True, exist_ok=True)
        artifacts = Path(tempfile.mkdtemp(prefix="hand-replay-", dir=report.parent))
        record["executable_sha256"] = digest_file(Path(sys.executable))
        record["planned_steps"] = len(steps)
        with ExitStack() as stack:
            data = stack.enter_context(tempfile.TemporaryDirectory(prefix="guance-hand-user-"))
            stack.enter_context(_environment(GUANCE_DATA_DIR=data, QT_QPA_PLATFORM="offscreen",
                                             QT_QUICK_BACKEND="software", QML_DISABLE_DISK_CACHE="1"))
            require(threading.current_thread() is threading.main_thread(), "QApplication owner thread required")
            app = QApplication.instance() or QApplication([])
            require(isinstance(app, QApplication) and QThread.currentThread() == app.thread(),
                    "QApplication owner thread required")
            if sys.platform == "win32":
                # The offscreen font database may lack Chinese text or playing-card suits.
                fonts = Path(os.environ["WINDIR"]) / "Fonts"
                families = set(QFontDatabase.families())
                needed = (("Microsoft YaHei UI", "msyh.ttc"), ("Microsoft YaHei UI", "msyhbd.ttc"),
                          ("Segoe UI Symbol", "seguisym.ttf"), ("Georgia", "georgia.ttf"))
                for family, file in needed:
                    if family in families or not (fonts / file).is_file():
                        continue
                    font_id = QFontDatabase.addApplicationFont(str(fonts / file))
                    if font_id >= 0:
                        stack.callback(QFontDatabase.removeApplicationFont, font_id)
            paths = app_paths()
            ensure_app_paths(paths)
            replay = _Replay(app, paths, positions, images, artifacts)
            stack.callback(replay.client.close)
            stack.callback(replay.close_ui)
            replay.open_ui()
            start = time.monotonic()
            for step in steps:
                require(time.monotonic() < replay.deadline, "replay deadline exceeded")
                row = {key: step[key] for key in ("id", "op", "arg") if key in step}
                row["start_ms"] = round((time.monotonic() - start) * 1000, 2)
                record["steps"].append(row)
                try:
                    replay.step(step, row)
                finally:
                    row["end_ms"] = round((time.monotonic() - start) * 1000, 2)
                    if replay.engine is not None:
                        row["observed"] = replay.snapshot()
                row["differences"] = {k: {"expected": v, "actual": row["observed"][k]}
                                      for k, v in step.get("expect", {}).items() if row["observed"][k] != v}
        if not any(s["differences"] for s in record["steps"]):
            record["status"] = "passed"
    except Exception as exc:
        record["error"] = str(exc) if isinstance(exc, ReplayError) else type(exc).__name__
        if isinstance(exc, ImportError) and isinstance(exc.name, str) and exc.name.isascii():
            record["module"] = exc.name[:120]
    try:
        report.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        with report.open("x", encoding="utf-8") as stream:
            stream.write(body)
    except OSError:
        return 2
    return 0 if record["status"] == "passed" else 2
