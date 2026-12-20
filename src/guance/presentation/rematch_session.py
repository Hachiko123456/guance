"""Connect accepted game events and the shared window capture to the rematch settings."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from threading import Condition, Thread
from time import monotonic
from uuid import uuid4

from PySide6.QtCore import QObject, Property, QTimer, Signal, Slot

from guance.application.rematch import RematchEngine
from guance.application.rematch_types import FrameObservation, Venue


def _deadline(text: str, now: datetime) -> float | None:
    if not text:
        return None
    hour, minute = datetime.strptime(text, "%H:%M").timetuple()[3:5]
    if text != f"{hour:02d}:{minute:02d}":
        raise ValueError("expected HH:mm")
    until = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if until <= now:
        until += timedelta(days=1)
    return until.timestamp()


class RematchSession(QObject):
    changed = Signal()

    def __init__(self, vm, source, engine, detector, window_ref, dispatch):
        super().__init__(vm)
        self._vm = vm
        self._source = source
        self._engine = engine
        self._detector = detector
        self._window_ref = window_ref
        self._dispatch = dispatch
        self._instance = uuid4().hex
        self._gate = Condition()
        self._epoch = 0
        self._floor = monotonic()
        self._running = False
        self._closed = False
        self._next = None
        self._last_loss = None
        self._button_capture = None
        self._hint = ""
        self._state = {}
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._publish)
        source.captured.connect(self._capture)
        source.waiting.connect(self.lost)
        if hasattr(source, "add_demand_predicate"):
            source.add_demand_predicate(self.needs_frames)
        self._worker = Thread(target=self._work, name="Guance settlement observer", daemon=True)
        self._worker.start()
        self._publish()
        self._timer.start()

    def _invalidate(self):
        with self._gate:
            self._epoch += 1
            self._floor = monotonic()
            self._next = None

    # These three methods run synchronously on the capture/controller caller.
    # They only touch the engine and the guarded frame queue. Qt reads snapshots.
    def set_running(self, value: bool):
        with self._gate:
            if self._closed:
                return
            self._running = value is True
            self._invalidate()
            self._last_loss = None
        self._engine.set_running(value)

    def lost(self, reason: str):
        with self._gate:
            if self._closed or not self._running or self._last_loss == reason:
                return
            self._invalidate()
            self._last_loss = reason
        self._engine.lost(reason)

    def game(self, kind, session_id, game_id, version):
        if kind in {"deal", "settlement", "ended"}:
            self._invalidate()
        self._engine.game(kind, session_id, game_id, version)

    def needs_frames(self) -> bool:
        with self._gate:
            if self._closed or not self._running:
                return False
        if self._vm.demoMode:
            return False
        return bool(
            self._vm.page == "settings"
            or self._state.get("enabled")
            or self._state.get("reserved")
        )

    @Slot(object)
    def _capture(self, packet):
        with self._gate:
            if self._closed or not self._running or self._vm.demoMode or packet[3] < self._floor:
                return
            if self._vm.page != "settings" and not (
                self._state.get("enabled") or self._state.get("reserved")
            ):
                return
            self._next = self._epoch, packet
            self._gate.notify()

    def _valid(self, epoch):
        with self._gate:
            return self._epoch == epoch and self._running and not self._closed

    def _work(self):
        while True:
            with self._gate:
                self._gate.wait_for(lambda: self._closed or self._next is not None)
                if self._closed:
                    return
                epoch, (hwnd, generation, seq, captured_at, rgb) = self._next
                self._next = None
            try:
                if monotonic() - captured_at > 1.5:
                    continue
                size = (rgb.shape[1], rgb.shape[0])
                window = self._window_ref(hwnd, generation, size)
                if window is None:
                    if self._valid(epoch):
                        self.lost("unavailable_window")
                    continue
                scene = self._detector.detect(rgb)
                with self._gate:
                    if not self._valid(epoch):
                        continue
                    self._last_loss = None
                frame = FrameObservation(window, seq, captured_at, size, scene)
                result = self._engine.frame(frame, lambda observed, guard: self._dispatch(
                    observed, lambda: self._valid(epoch) and guard()))
                if result is not None and scene.kind == "settlement" and scene.button:
                    self._remember_button(rgb, scene.button, result.status)
            except Exception:
                if self._valid(epoch):
                    self.lost("observation_failed")
            finally:
                del rgb

    @Slot()
    def _publish(self):
        current = self._engine.snapshot()
        current.pop("events", None)
        revision = current.pop("room_revision")
        current["room_token"] = f"{self._instance}-{revision}" if current["room_ready"] else ""
        if self._hint and not current["enabled"]:
            current["message"] = self._hint
        if self._state != current:
            self._state = current
            self.changed.emit()

    snapshot = Property("QVariantMap", lambda self: dict(self._state), notify=changed)

    @Slot()
    def refresh_room(self):
        if self._vm.demoMode:
            return
        state = self._engine.snapshot()
        if state["enabled"] or state["reserved"] or not state["running"]:
            return
        self._invalidate()
        self._engine.lost("refresh")
        self._hint = ""
        self._publish()

    @Slot(str, int, str, str)
    def arm(self, mode, count, deadline_local, room_token):
        state = self._engine.snapshot()
        revision = state["room_revision"]
        if self._vm.demoMode or self._closed or not state["running"] or state["enabled"]:
            return
        self._hint = ""
        if not state["room_ready"] or room_token != f"{self._instance}-{revision}":
            self._hint = "场次信息已更新，请重新核对本次续局。"
        elif mode not in {"count", "continuous"} or (mode == "count" and not 1 <= count <= 2147483647):
            self._hint = "请输入有效的续局次数。"
        else:
            try:
                deadline = _deadline(deadline_local, datetime.now())
            except ValueError:
                self._hint = "截止时间请填写两位小时和分钟，例如 22:30。"
            else:
                venue = Venue(state["room"], state["ticket"], state["cap"], state["base_score"])
                if self._engine.arm(venue, count if mode == "count" else None, deadline,
                                    room_revision=revision):
                    with self._gate:
                        self._button_capture = None
                else:
                    self._hint = "本次续局未开启，请查看当前状态并重新核对场次。"
        self._publish()

    @Slot()
    def stop(self):
        self._invalidate()
        self._hint = ""
        self._engine.stop("user")
        self._publish()

    def diagnostics(self):
        return self._engine.snapshot()

    def _remember_button(self, rgb, box, outcome):
        import cv2

        x, y, right, bottom = box
        if not (0 <= x < right <= rgb.shape[1] and 0 <= y < bottom <= rgb.shape[0]):
            return
        # Restrict evidence to the verified text inside the settlement button.
        # Even a malformed detector result cannot turn this into a screen export.
        width, height = right - x, bottom - y
        if width > rgb.shape[1] // 4 or height > rgb.shape[0] // 7:
            return
        gray = cv2.cvtColor(rgb[y:bottom, x:right], cv2.COLOR_RGB2GRAY)
        scale = min(1.0, 240 / width, 72 / height)
        if scale < 1:
            gray = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))))
        ok, encoded = cv2.imencode(".png", gray)
        if ok and encoded.nbytes <= 32 * 1024:
            with self._gate:
                self._button_capture = datetime.now().isoformat(timespec="seconds"), outcome, encoded.tobytes()

    def latest_button(self):
        with self._gate:
            return self._button_capture

    @Slot()
    def close(self):
        with self._gate:
            if self._closed:
                return
            self._closed = True
            self._invalidate()
            self._gate.notify_all()
        if self._source is not None and hasattr(self._source, "remove_demand_predicate"):
            self._source.remove_demand_predicate(self.needs_frames)
        self._timer.stop()
        self._engine.set_running(False)
        self._worker.join(timeout=1.5)
        self._engine.close()


def install_rematch(
    vm,
    controller,
    paths,
    source,
    *,
    detector=None,
    window_ref=None,
    dispatch=None,
):
    if detector is None or window_ref is None or dispatch is None:
        from guance.infrastructure.vision.rematch import RematchDetector
        from guance.infrastructure.windows.rematch_input import WindowsRematchInput, capture_window_ref

        detector = detector or RematchDetector()
        window_ref = window_ref or capture_window_ref
        if dispatch is None:
            dispatch = WindowsRematchInput(detector).click_again

    engine = RematchEngine(Path(paths["data_dir"]) / "rematch.sqlite")
    session = RematchSession(vm, source, engine, detector, window_ref, dispatch)
    controller.attach_rematch(session)
    vm.attach_rematch(session)
    return session
