"""Window-scoped Qt capture. All capture objects stay on the owning Qt thread."""

from __future__ import annotations

from collections.abc import Callable
import sys
from threading import Lock
from time import monotonic

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import QMediaCaptureSession, QVideoFrame, QVideoSink, QWindowCapture


def image_rgb(image: QImage) -> np.ndarray:
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    h, w = image.height(), image.width()
    if not h or not w:
        raise ValueError("empty frame")
    padded = np.frombuffer(image.constBits(), dtype=np.uint8, count=image.sizeInBytes())
    rgb = padded.reshape(h, image.bytesPerLine())[:, : 3 * w].reshape(h, w, 3).copy()
    rgb.setflags(write=False)
    return rgb


def game_title(title: str) -> bool:
    return title.translate(str.maketrans({" ": "", "（": "(", "）": ")"})) == "大掼蛋(腾讯)"


def _visible_hwnd(title):
    import pywintypes
    import win32gui

    try:
        hwnd = win32gui.FindWindow(None, title)
        if hwnd and win32gui.IsWindowVisible(hwnd) and not win32gui.IsIconic(hwnd):
            return hwnd
    except pywintypes.error:
        pass  # The window can disappear between the lookup and visibility check.
    return None


class GameWindowSource(QObject):
    frame = Signal(object)
    waiting = Signal(str)
    captured = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._tick)
        self._session = QMediaCaptureSession(self)
        self._capture = None
        self._sink = None
        self._sink_slot = None
        self._target = None
        self._hwnd = None
        self._frame_lock = Lock()
        self._generation = 0
        self._frame_sequence = 0
        self._latest = None
        self._size = None
        self._last_frame = 0.0
        self._next_lookup = 0.0
        self._demand_predicates: list[Callable[[], bool]] = []

    @property
    def current_hwnd(self) -> int:
        return int(self._hwnd or 0)

    def add_demand_predicate(self, predicate: Callable[[], bool]) -> None:
        """Register a consumer predicate; when all return False, skip RGB conversion."""
        if predicate not in self._demand_predicates:
            self._demand_predicates.append(predicate)

    def remove_demand_predicate(self, predicate: Callable[[], bool]) -> None:
        try:
            self._demand_predicates.remove(predicate)
        except ValueError:
            pass

    def _has_frame_demand(self) -> bool:
        if not self._demand_predicates:
            return True
        for predicate in tuple(self._demand_predicates):
            try:
                if predicate():
                    return True
            except Exception:
                return True
        return False

    def start(self):
        self.stop()
        self._next_lookup = 0.0
        self._timer.start()
        self._tick()

    def stop(self):
        self._timer.stop()
        self._release()

    def _release(self):
        cap, sink, slot = self._capture, self._sink, self._sink_slot
        self._capture = self._sink = self._sink_slot = self._target = self._size = self._hwnd = None
        with self._frame_lock:
            self._generation += 1
            self._latest = None
        if sink is not None and slot is not None:
            try:
                sink.videoFrameChanged.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        if cap is not None:
            cap.stop()
            self._session.setVideoSink(None)
            self._session.setWindowCapture(None)
            cap.deleteLater()
        if sink is not None:
            sink.deleteLater()

    def discard_pending(self):
        """A frame received before a new turn/window epoch cannot confirm that epoch."""
        with self._frame_lock:
            self._latest = None

    def _connect_target(self, target, hwnd):
        cap = QWindowCapture(self)
        sink = QVideoSink(self)
        self._target, self._capture, self._sink = target, cap, sink
        self._hwnd = hwnd
        self._session.setWindowCapture(cap)
        self._session.setVideoSink(sink)
        # The multimedia backend can outpace the Qt event loop. Retain one frame
        # reference at delivery time. Window checks and toImage stay on the Qt thread.
        generation = self._generation
        slot = lambda frame: self._receive(generation, frame)
        self._sink_slot = slot
        sink.videoFrameChanged.connect(slot, Qt.ConnectionType.DirectConnection)
        cap.setWindow(target)
        with self._frame_lock:
            self._last_frame = monotonic()
        cap.start()

    def _receive(self, generation, frame):
        with self._frame_lock:
            if generation == self._generation:
                self._latest = QVideoFrame(frame)
                if frame.isValid():
                    self._last_frame = monotonic()

    def _tick(self):
        now = monotonic()
        if now >= self._next_lookup:
            self._next_lookup = now + 1
            candidates = [
                w
                for w in QWindowCapture.capturableWindows()
                if w.isValid() and game_title(w.description())
            ]
            if len(candidates) != 1:
                self._release()
                self.waiting.emit("ambiguous_window" if candidates else "waiting_window")
                return
            hwnd = _visible_hwnd(candidates[0].description()) if sys.platform == "win32" else None
            if sys.platform == "win32" and hwnd is None:
                self._release()
                self.waiting.emit("unavailable_window")
                return
            if self._capture is None or candidates[0] != self._target or hwnd != self._hwnd:
                self._release()
                self.waiting.emit("waiting_frame")
                self._connect_target(candidates[0], hwnd)
        if self._capture is None:
            return
        if sys.platform == "win32" and _visible_hwnd(self._target.description()) != self._hwnd:
            self._release()
            self.waiting.emit("unavailable_window")
            return
        if self._capture.error() != QWindowCapture.Error.NoError:
            self.waiting.emit("capture_error")
            self._release()
            return
        demand = self._has_frame_demand()
        with self._frame_lock:
            current, self._latest = self._latest, None
            last_frame = self._last_frame
        if not demand:
            if current is not None and current.isValid():
                self._size = (current.width(), current.height())
            return
        if now - last_frame > 1.5:
            self.waiting.emit("waiting_frame")
            self._release()
            return
        if current is None:
            return
        if not current.isValid():
            self.waiting.emit("waiting_frame")
            return
        size = (current.width(), current.height())
        if self._size is not None and self._size != size:
            self._size = size
            self.waiting.emit("resizing")
            return
        self._size = size
        image = current.toImage()
        if image.isNull():
            self.waiting.emit("waiting_frame")
            return
        rgb = image_rgb(image)
        self._frame_sequence += 1
        self.captured.emit((self._hwnd, self._generation, self._frame_sequence, last_frame, rgb))
        self.frame.emit(rgb)
