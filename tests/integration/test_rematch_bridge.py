"""Offline Qt, controller, transport events, and diagnostic export on the live wiring."""
from datetime import datetime, timedelta
import json
from threading import Event, Thread
from time import monotonic, sleep
from zipfile import ZipFile

import numpy as np
import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from guance.application.controller import GuanceController
from guance.application.rematch import RematchEngine
from guance.application.rematch_types import DispatchResult, Scene, Venue, WindowRef
from guance.contracts import EngineUpdate
from guance.presentation.rematch_session import RematchSession, _deadline
from guance.presentation.viewmodel import GuanceViewModel
from tests.integration.test_acceptance_runtime import FakeRuntime, controller_paths


class Window(QObject):
    captured = Signal(object)
    waiting = Signal(str)


ROOM = Venue("经典中级场", 600, 70000, 4000)
SCENES = {1: Scene("room", venue=ROOM), 2: Scene("playing", room_name=ROOM.name, base_score=4000),
          3: Scene("settlement", button=(36, 85, 55, 96))}


def test_deadline_uses_next_local_occurrence():
    now = datetime(2026, 11, 27, 23, 50)
    assert _deadline("", now) is None
    assert _deadline("00:10", now) == (now + timedelta(minutes=20)).timestamp()
    with pytest.raises(ValueError):
        _deadline("7:04", now)


def test_stop_revokes_while_controller_is_busy(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    controller = GuanceController(GuanceViewModel(), paths=controller_paths(tmp_path))
    revoked = Event()
    class Observer:
        def set_running(self, running):
            if not running:
                revoked.set()
    controller.attach_rematch(Observer())
    monkeypatch.setattr(controller, "_run_async", lambda *args: None)
    try:
        with controller._lock:
            stopping = Thread(target=controller.stop)
            stopping.start()
            assert revoked.wait(2), "capture lock delayed the stop switch"
        stopping.join(2)
        assert not stopping.is_alive()
    finally:
        controller.close()


def test_controller_capture_arm_then_one_settlement_export_stop(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    vm.navigate("settings")
    window = Window()
    calls = []
    handled = Event()
    class ObservedEngine(RematchEngine):
        def frame(self, observation, dispatch):
            try:
                return super().frame(observation, dispatch)
            finally:
                handled.set()

    class Detector:
        def detect(self, rgb):
            return SCENES[int(rgb[0, 0, 0])]

    def dispatch(frame, guard):
        assert guard()
        calls.append(frame.seq)
        return DispatchResult("sent")

    def reference(hwnd, generation, size):
        return WindowRef(hwnd, 512, (0, 0, *size), 144, generation)

    paths = controller_paths(tmp_path)
    monkeypatch.setenv("GUANCE_TRAINING_DATA", "0")
    controller = GuanceController(vm, paths=paths)
    controller._runtime = FakeRuntime()
    controller._capture_port_available = lambda: True
    session = RematchSession(vm, window, ObservedEngine(tmp_path / "journal.sqlite"),
                             Detector(), reference, dispatch)
    controller.attach_rematch(session)
    vm.attach_rematch(session)
    seq = 0

    def image(index):
        nonlocal seq
        sleep(.035)  # Distinct Windows monotonic ticks, as with actual sample delivery.
        seq += 1
        handled.clear()
        rgb = np.full((100, 120, 3), index, np.uint8)
        window.captured.emit((15, 7, seq, monotonic(), rgb))
        assert handled.wait(2), seq
        session._publish()

    def accepted(label, game, version, phase):
        controller._handle_update(EngineUpdate("state", label, data={
            "phase": phase, "state_version": version, "game_id": game,
            "table": {"session_id": "offline", "game_id": game},
        }))

    try:
        controller._start_impl()
        image(1)
        image(1)
        first_token = session.snapshot["room_token"]
        assert first_token, session.diagnostics()
        session.refresh_room()
        image(1)
        image(1)
        session.arm("count", 1, "", first_token)
        assert not session.snapshot["enabled"]
        token = session.snapshot["room_token"]
        assert token != first_token
        session.arm("count", 1, "", token)
        assert session.snapshot["enabled"]
        accepted("deal", "g1", 1, "waiting_start")
        image(2)
        accepted("previous-result", "g1", 2, "settled")
        image(3)
        image(3)
        assert calls == []
        accepted("settlement", "g1", 3, "settled")
        image(3)
        expected_click = seq + 1
        image(3)
        assert calls == [expected_click]
        image(3)
        assert session.snapshot["confirmed"] == 0 and session.snapshot["reserved"] == 1
        accepted("deal", "g2", 1, "waiting_start")
        image(2)
        assert session.snapshot["confirmed"] == 1 and session.snapshot["reserved"] == 0
        assert not session.snapshot["enabled"] and calls == [expected_click]
        controller.export_diagnostics()
        exported, = paths["exports_dir"].glob("*.zip")
        with ZipFile(exported) as bundle:
            assert set(bundle.namelist()) == {"manifest.json", "recent.jsonl", "续局按钮.png", "续局摘要.txt"}
            assert b"IHDR" in bundle.read("续局按钮.png") and len(bundle.read("续局按钮.png")) < 32768
            assert "本次已确认 1 局" in bundle.read("续局摘要.txt").decode()
            report = json.loads(bundle.read("manifest.json"))["status"]["rematch"]
            assert report["confirmed"] == 1 and report["phase"] == "complete"
        controller._stop_impl()
        session._publish()
        assert not session.snapshot["running"]
        window.captured.emit((15, 7, 100, monotonic(), np.full((100, 120, 3), 3, np.uint8)))
        app.processEvents()
        assert calls == [expected_click]
        # A second capture can reuse the table session label and old game id.
        controller._start_impl()
        image(1)
        image(1)
        session.arm("continuous", 0, "", session.snapshot["room_token"])
        assert session.snapshot["enabled"]
        accepted("deal", "g1", 1, "waiting_start")
        image(2)
        accepted("settlement", "g1", 3, "settled")
        image(3)
        second_click = seq + 1
        image(3)
        assert calls == [expected_click, second_click]
    finally:
        controller.close()
        session.close()
        assert not session._worker.is_alive()
