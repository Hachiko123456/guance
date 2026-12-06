"""Scheduling, privacy, and the real main-page hand detail."""

import json
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from guance.contracts import AdviceCandidate, CanonicalAdviceResult, CanonicalPublicGameView, PublicAction
from guance.infrastructure.vision import recognition
from guance.presentation import live_hand
from guance.presentation.app import create_ui
from guance.presentation.live_hand import LiveHandPresenter
from guance.presentation.viewmodel import GuanceViewModel

from test_window_replay import _paint_symbol, synthetic_hand

cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def presenter(app):
    presenter = LiveHandPresenter(source_factory=None)
    presenter.set_running(True)
    yield presenter
    presenter.close()
    app.processEvents()


def advice(version=1):
    # Deliberately different from the actual left-to-right order of the window.
    hand = (0x38, 0x4C, 0x1C, 0x2C, 0x3C)
    lead = PublicAction(1, 1, "play", (0x12,), 1, 0, 0)
    view = CanonicalPublicGameView("visual", "game", version, 0, 0, 0, 2, 7, 0, hand,
                                   (5, 26, 27, 27), (lead,), lead, False)
    choices = tuple(AdviceCandidate(cards, kind, kind, score_kind="policy") for kind, cards in (
        ("single", hand[:1]), ("bomb", hand[1:]), ("pass", ()),
    ))
    result = CanonicalAdviceResult(*view.key, f"r{version}", choices, score_kind="policy",
                                   provider="danks_v3", model_version="v3")
    return view, result


def until(app, predicate, timeout=4):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        app.processEvents()
        if predicate():
            return
        sleep(0.004)
    assert predicate(), "Timed out waiting for the Qt event or frame"


def send(app, presenter, rgb):
    previous = presenter.snapshot["frame_seq"]
    presenter.offer_frame(rgb)
    until(app, lambda: presenter.snapshot["frame_seq"] > previous)
    return presenter.snapshot


def assert_empty(state, reason):
    assert (state["status"], state["reason"]) == ("waiting", reason)
    for key in ("faces", "target_slots", "selected_slots", "target_faces", "crop_box", "corners"):
        assert state[key] == []


def test_verified_crop_selection_alternatives_pass_and_change_evidence(app, presenter):
    events = []
    presenter.evidence.connect(events.append)
    view, result = advice()
    presenter.set_context(view.to_dict(), result.to_dict())
    rgb, faces = synthetic_hand([])
    assert_empty(send(app, presenter, rgb), "confirming_hand")
    assert not any("png" in event for event in events)
    reusable = rgb.copy()
    presenter.offer_frame(reusable)
    reusable[:] = 0
    until(app, lambda: presenter.snapshot["status"] == "ready")
    snapshot = presenter.snapshot
    assert snapshot["faces"] == faces and not snapshot["selected_slots"]
    assert (snapshot["target_slots"], snapshot["target_faces"]) == ([5], ["8C"])
    assert snapshot["comparison"] == "mismatch" and snapshot["missing"] == ["8C"]
    first = events[-1]
    left, top, right, bottom = first["crop_box"]
    corners = np.array(first["corners"])
    assert first["crop_box"] == [corners[:, 0].min() - 4, corners[:, 1].min() - 4,
                                 corners[:, 2].max() + 4, corners[:, 3].max() + 4]
    png = cv2.imdecode(np.frombuffer(first["png"], np.uint8), cv2.IMREAD_UNCHANGED)
    assert png.shape == (bottom - top, right - left, 4)
    allowed = np.zeros(png.shape[:2], bool)
    for x, y, r, b in corners:
        allowed[y-top:b-top, x-left:r-left] = True
    assert np.array_equal(png[:, :, 3] == 255, allowed)
    assert np.array_equal(png[:, :, 2::-1][allowed], rgb[top:bottom, left:right][allowed])
    assert not np.any(png[~allowed])
    assert (first["width"], first["height"]) == (861, 484)
    assert (first["request_id"], first["edge"]) == ("r1", "after")
    assert "png" not in snapshot

    count = len(events)
    send(app, presenter, rgb)
    assert len(events) == count
    presenter.choose_candidate(1)
    assert presenter.snapshot["target_slots"] == [1, 2, 3, 4]
    assert [e["edge"] for e in events[count:]] == ["before", "after"]
    presenter.set_context(view, result)
    assert presenter.snapshot["candidate_index"] == 1
    presenter.choose_candidate(2)
    assert (presenter.snapshot["status"], presenter.snapshot["comparison"]) == ("pass", "match")
    assert presenter.snapshot["target_slots"] == []
    presenter.choose_candidate(-1)
    presenter.choose_candidate(3)
    assert presenter.snapshot["candidate_index"] == 2
    raised, _ = synthetic_hand([2])
    assert_empty(send(app, presenter, raised), "confirming_hand")
    changed = send(app, presenter, raised)
    assert (changed["status"], changed["comparison"]) == ("pass", "mismatch")
    assert (changed["selected_slots"], changed["extra"]) == ([3], ["QH"])

    obscured = raised.copy()
    obscured[377:407, 295:565] //= 2
    assert_empty(send(app, presenter, obscured), "hand_obscured")
    assert "png" not in events[-1] and not presenter.previewUrl
    count = len(events)
    send(app, presenter, obscured)
    assert len(events) == count


@pytest.mark.parametrize("different", ["suit", "level", "other_seat", "foreign_result", "provider", "empty"])
def test_only_entire_authoritative_hand_and_valid_current_source_can_release_pixels(app, presenter, different):
    view, result = advice()
    if different == "suit":
        view = replace(view, hand=(0x18, *view.hand[1:]))
        result = replace(result, candidates=(replace(result.candidates[0], cards=(0x18,)),))
    elif different == "level":
        view = replace(view, level=12)  # visible QH lacks the required level mark
    elif different == "other_seat":
        view = replace(view, current_seat=1)
    elif different == "foreign_result":
        result = replace(result, game_id="other")
    elif different == "provider":
        result = replace(result, provider="other")
    else:
        result = replace(result, candidates=(), status="unavailable")
    events = []
    presenter.evidence.connect(events.append)
    presenter.set_context(view, result)
    rgb, _ = synthetic_hand([])
    if different in ("suit", "level"):
        assert_empty(send(app, presenter, rgb), "hand_changed")
        assert_empty(send(app, presenter, rgb), "hand_changed")
    else:
        presenter.offer_frame(rgb)
        assert_empty(presenter.snapshot, "no_candidates" if different == "empty" else "invalid_context")
    assert not presenter.previewUrl and not any("png" in event for event in events)


class WindowFeed(QObject):
    frame = Signal(object)
    waiting = Signal(str)

    def __init__(self, parent):
        super().__init__(parent)
        self.starts = self.stops = 0

    def start(self):
        self.starts += 1

    def stop(self):
        self.stops += 1


def test_window_loss_size_pause_and_frame_expiry_reconfirm(app, monkeypatch):
    presenter = LiveHandPresenter(source_factory=WindowFeed)
    events = []
    presenter.evidence.connect(events.append)
    rgb, _ = synthetic_hand([])
    try:
        presenter.set_running(True)
        source = presenter.findChild(WindowFeed)
        presenter.set_running(True)
        assert source.starts == 1
        presenter.set_context(*advice())
        source.frame.emit(rgb)
        until(app, lambda: presenter.snapshot["reason"] == "confirming_hand")
        source.frame.emit(rgb)
        until(app, lambda: presenter.snapshot["target_slots"] == [5])
        source.waiting.emit("unavailable_window")
        assert_empty(presenter.snapshot, "unavailable_window")
        assert events[-1]["reason"] == "unavailable_window" and "png" not in events[-1]
        old_epoch = presenter.snapshot["epoch"]
        source.waiting.emit("unavailable_window")
        assert presenter.snapshot["epoch"] == old_epoch
        assert_empty(send(app, presenter, rgb), "confirming_hand")
        assert send(app, presenter, rgb)["target_slots"] == [5]
        resized = cv2.resize(rgb, None, fx=1.33, fy=1.33)
        presenter.offer_frame(resized)
        assert_empty(presenter.snapshot, "resizing")
        until(app, lambda: presenter.snapshot["reason"] == "confirming_hand")
        monkeypatch.setattr(live_hand, "_MAX_FRAME_AGE", 0.60)
        assert send(app, presenter, resized)["target_slots"] == [5]
        until(app, lambda: presenter.snapshot["reason"] == "frame_stale")
        assert_empty(presenter.snapshot, "frame_stale")
        assert_empty(send(app, presenter, resized), "confirming_hand")
        assert send(app, presenter, resized)["target_slots"] == [5]
        presenter.set_running(False)
        assert source.stops == 1
        assert_empty(presenter.snapshot, "paused")
        source.frame.emit(rgb)
        source.waiting.emit("waiting_window")
        assert_empty(presenter.snapshot, "paused")
    finally:
        presenter.close()


def test_busy_worker_applies_newest_completion_and_only_keeps_last_pending(app, presenter, monkeypatch):
    monkeypatch.setattr(live_hand, "_MAX_FRAME_AGE", 8)
    real_read = recognition._read_verified
    gates = {1: threading.Event(), 5: threading.Event(), 7: threading.Event()}
    processed, thread_ids, snapshots = [], set(), []
    gui_thread = threading.get_ident()

    def gated(reader, job):
        thread_ids.add(threading.get_ident())
        processed.append(job.seq)
        gates[job.seq].wait(6)
        return real_read(reader, job)

    def presented():
        assert threading.get_ident() == gui_thread
        snapshots.append(presenter.snapshot)

    monkeypatch.setattr(recognition, "_read_verified", gated)
    presenter.changed.connect(presented)
    presenter.set_context(*advice())
    rgb, _ = synthetic_hand([])
    try:
        presenter.offer_frame(rgb)
        until(app, lambda: processed == [1])
        for _ in range(4):
            presenter.offer_frame(rgb)
        gates[1].set()
        until(app, lambda: processed == [1, 5] and presenter.snapshot["frame_seq"] == 1)
        assert_empty(presenter.snapshot, "confirming_hand")
        presenter.offer_frame(rgb)
        presenter.offer_frame(rgb)
        gates[5].set()
        until(app, lambda: processed == [1, 5, 7] and presenter.snapshot["frame_seq"] == 5)
        assert presenter.snapshot["target_slots"] == [5]
        gates[7].set()
        until(app, lambda: presenter.snapshot["frame_seq"] == 7)
        assert [s["frame_seq"] for s in snapshots if s["frame_seq"]] == [1, 5, 7]
        assert len(thread_ids) == 1 and gui_thread not in thread_ids
    finally:
        for gate in gates.values():
            gate.set()


def test_late_results_cannot_restore_cleared_turn_even_with_same_hand(app, presenter, monkeypatch):
    rgb, _ = synthetic_hand([])
    first = advice()
    presenter.set_context(*first)
    send(app, presenter, rgb)
    assert send(app, presenter, rgb)["target_slots"] == [5]
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    real_read = recognition._read_verified

    def late(reader, job):
        started.set()
        release.wait(5)
        answer = real_read(reader, job)
        finished.set()
        return answer

    monkeypatch.setattr(recognition, "_read_verified", late)
    presenter.offer_frame(rgb)
    until(app, started.is_set)
    presenter.clear_context("turn_changed")
    assert_empty(presenter.snapshot, "turn_changed")
    presenter.set_context(*first)
    assert_empty(presenter.snapshot, "turn_changed")
    try:
        presenter.set_context(*advice(2))
        presenter.set_context(*first)
        release.set()
        until(app, finished.is_set)
        assert_empty(presenter.snapshot, "waiting_frame")
        assert_empty(send(app, presenter, rgb), "confirming_hand")
        assert send(app, presenter, rgb)["target_slots"] == [5]
    finally:
        release.set()


def test_completed_occlusion_is_delivered_before_pending_recovery(app, presenter):
    rgb, _ = synthetic_hand([])
    presenter.set_context(*advice())
    send(app, presenter, rgb)
    assert send(app, presenter, rgb)["target_slots"] == [5]
    occluded = rgb.copy()
    occluded[377:407, 295:565] //= 2
    completed = threading.Event()
    presenter._recognized.connect(completed.set, Qt.ConnectionType.DirectConnection)
    observations = []
    presenter.changed.connect(lambda: observations.append(presenter.snapshot))
    presenter.offer_frame(occluded)
    assert completed.wait(2)
    # The GUI is still occupied. A fresh clear frame arrives before the GUI
    # gets to consume the occlusion. Both decisions must reach the same UI.
    presenter.offer_frame(rgb)
    sleep(0.20)
    until(app, lambda: presenter.snapshot["frame_seq"] == 4)
    assert [(s["reason"], s["target_slots"]) for s in observations] == [
        ("hand_obscured", []), ("confirming_hand", []),
    ]
    assert send(app, presenter, rgb)["target_slots"] == [5]


def test_close_is_bounded_with_native_recognition_still_in_flight(app, presenter, monkeypatch):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    real_read = recognition._read_verified

    def blocked(reader, job):
        started.set()
        release.wait(5)
        try:
            return real_read(reader, job)
        finally:
            finished.set()

    monkeypatch.setattr(recognition, "_read_verified", blocked)
    presenter.set_context(*advice())
    rgb, _ = synthetic_hand([])
    presenter.offer_frame(rgb)
    until(app, started.is_set)
    try:
        before = monotonic()
        presenter.close()
        assert monotonic() - before < 0.7
        assert_empty(presenter.snapshot, "paused")
        release.set()
        until(app, finished.is_set)
        assert_empty(presenter.snapshot, "paused")
    finally:
        release.set()


def quick_item(root, name):
    if root.objectName() == name:
        return root
    for child in root.childItems():
        found = quick_item(child, name)
        if found is not None:
            return found
    return None


def assert_painted_corners(root, strip, count):
    from guance.infrastructure.vision.window import image_rgb

    screen = image_rgb(root.grabWindow())
    scale = screen.shape[1] / root.width()
    for index in range(1, count + 1):
        slot = quick_item(strip, f"liveHandSlot-{index}")
        picture = quick_item(slot, f"liveHandImage-{index}")
        clipped = picture.parentItem()
        bounds = clipped.mapRectToScene(clipped.boundingRect())
        slot_bounds = slot.mapRectToScene(slot.boundingRect())
        assert slot_bounds.contains(bounds) and bounds.width() > 5 and bounds.height() > 8
        assert 0 <= bounds.x() < bounds.right() <= root.width()
        assert 0 <= bounds.y() < bounds.bottom() <= root.height()
        x, y, right, bottom = [round(v * scale) for v in
                               (bounds.x(), bounds.y(), bounds.right(), bounds.bottom())]
        pixels = screen[y:bottom, x:right]
        # A framed white rectangle also has nonzero geometry. Require both the
        # printed glyph ink and the paper in the interior of every rendered corner.
        assert np.count_nonzero(pixels.max(axis=2) < 168) >= 4, index
        assert np.count_nonzero(pixels.min(axis=2) > 185) >= 4, index
        box = screen[round(slot_bounds.y()*scale):round(slot_bounds.bottom()*scale),
                     round(slot_bounds.x()*scale):round(slot_bounds.right()*scale)]
        for flag, color in (("targetVisible", "targetColor"), ("selectionVisible", "selectedColor")):
            red, green, blue, _ = strip.property(color).getRgb()
            present = np.count_nonzero(np.all(box == (red, green, blue), axis=2)) >= 2
            assert present == slot.property(flag), (index, flag)


@pytest.mark.parametrize(("width", "height"), [(440, 438), (900, 295)])
def test_main_page_displays_real_corners_acknowledges_selection_and_marks_case(app, presenter, width, height):
    view, result = advice()
    vm = GuanceViewModel()
    vm.attach_live_hand(presenter)
    engine = create_ui(app, vm)
    root = engine.rootObjects()[0]
    events, marks = [], []
    presenter.evidence.connect(events.append)
    vm.markHandCaseRequested.connect(lambda: marks.append(True))
    table = dict(view.to_dict(), phase="ready", seat_confirmed=True)
    def acknowledgements():
        return [e for e in events if e.get("kind") == "display"]
    try:
        root.resize(width, height)
        vm.apply_status({"phase": "ready", "running": True})
        vm.apply_table_state(table)
        vm.apply_observation(table)
        vm.apply_advice(result.to_dict())
        presenter.set_context(view, result)
        rgb, _ = synthetic_hand([2])
        send(app, presenter, rgb)
        send(app, presenter, rgb)
        until(app, lambda: any(e["target_slots"] == [5] for e in acknowledgements()))
        strip = root.findChild(QQuickItem, "liveHandStrip")
        fallback = root.findChild(QQuickItem, "displayHandFlow")
        assert strip.isVisible() and not fallback.isVisible()
        assert quick_item(strip, "liveHandSlot-3").property("selectionVisible")
        assert quick_item(strip, "liveHandSlot-5").property("targetVisible")
        assert_painted_corners(root, strip, len(view.hand))
        ack = acknowledgements()[-1]
        assert (ack["selected_slots"], ack["display_width"], ack["display_height"]) == ([3], width, height)
        assert ack["request_id"] == "r1" and ack["epoch"] == presenter.snapshot["epoch"]
        assert not any("png" in e for e in acknowledgements())
        page = root.findChild(QQuickItem, "assistantPage")
        for name in ("mainHandPanel", "mainAdvicePanel", "publicGameBoard", "markHandCaseButton"):
            item = root.findChild(QQuickItem, name)
            corner = item.mapToItem(page, QPointF(item.width(), item.height()))
            assert item.isVisible() and corner.x() <= page.width() + 1 and corner.y() <= page.height() + 1
        alternative = quick_item(page, "adviceCandidate-1")
        point = alternative.mapToScene(QPointF(alternative.width()/2, alternative.height()/2))
        QTest.mouseClick(root, Qt.MouseButton.LeftButton, pos=point.toPoint())
        until(app, lambda: acknowledgements()[-1]["target_slots"] == [1, 2, 3, 4])
        assert alternative.property("chosen") and presenter.snapshot["candidate_index"] == 1
        count = len(acknowledgements())
        send(app, presenter, rgb)
        app.processEvents()
        assert len(acknowledgements()) == count
        button = root.findChild(QQuickItem, "markHandCaseButton")
        button.click()
        assert marks == [True]
        vm.navigate("settings")
        until(app, lambda: not page.isVisible())
        presenter.choose_candidate(2)
        app.processEvents()
        assert len(acknowledgements()) == count
        vm.navigate("assistant")
        until(app, lambda: acknowledgements()[-1]["status"] == "pass")
        assert "过牌" in root.findChild(QQuickItem, "liveHandStatus").property("text")
        presenter.clear_context("turn_changed")
        until(app, lambda: acknowledgements()[-1]["reason"] == "turn_changed")
        assert fallback.isVisible() and not strip.isVisible()
        assert acknowledgements()[-1]["selected_slots"] == acknowledgements()[-1]["target_slots"] == []
    finally:
        root.hide()
        vm.attach_live_hand(None)
        engine.deleteLater()
        QCoreApplication.sendPostedEvents(engine, QEvent.Type.DeferredDelete)
        app.processEvents()


@pytest.mark.windows_integration
def test_native_window_capture_is_read_only_and_recovers_after_window_loss(app, monkeypatch):
    if sys.platform != "win32" or app.platformName() != "windows":
        pytest.skip("Requires an interactive Windows desktop and QT_QPA_PLATFORM=windows")
    from guance.infrastructure.vision import window

    title = f"Guance hand capture test {os.getpid()}"
    # Restrict the real Windows capturer to this process's test window.
    monkeypatch.setattr(window, "game_title", lambda description: description == title)
    label = QLabel()
    label.setWindowTitle(title)
    label.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    rgb, faces = synthetic_hand([2])
    height, width = rgb.shape[:2]
    label.setFixedSize(width, height)
    label.setPixmap(QPixmap.fromImage(QImage(rgb.data, width, height, rgb.strides[0],
                                             QImage.Format.Format_RGB888)))
    timer = QTimer(label)
    timer.timeout.connect(label.update)
    timer.start(80)
    presenter = LiveHandPresenter()
    try:
        label.show()
        presenter.set_context(*advice())
        presenter.set_running(True)
        until(app, lambda: presenter.snapshot["status"] == "ready", timeout=10)
        assert presenter.snapshot["faces"] == faces and presenter.snapshot["selected_slots"] == [3]
        assert presenter.snapshot["target_slots"] == [5]
        label.hide()
        until(app, lambda: presenter.snapshot["reason"] in {"unavailable_window", "waiting_window"})
        assert not presenter.previewUrl and presenter.snapshot["target_slots"] == []
        label.show()
        until(app, lambda: presenter.snapshot["status"] == "ready", timeout=10)
        assert presenter.snapshot["selected_slots"] == [3]
    finally:
        timer.stop()
        presenter.close()
        label.close()
        app.processEvents()


def test_complete_27_card_window_hand_fits_both_main_layouts(app, presenter):
    rgb = np.full((484, 861, 3), (5, 117, 110), np.uint8)
    faces = [rank + suit for rank in "3456789" for suit in "SCDH"][:27]
    codes = []
    for i, (rank, suit) in enumerate(faces):
        x, y = 32 + i * 28, 341
        rgb[y:y+91, x:x+69] = (227, 227, 228)
        _paint_symbol(rgb, y, x, "rank", rank, 14, 3, 28)
        _paint_symbol(rgb, y, x, "suit", suit, 13, 35, 17)
        codes.append((" SHCD".index(suit) << 4) | int(rank))
    source, result = advice()
    view = replace(source, level=12, hand=tuple(reversed(codes)), remaining=(27, 26, 27, 27))
    candidates = tuple(AdviceCandidate((c,), "single", "单张", score_kind="policy")
                       for c in codes[-5:])
    result = replace(result, candidates=candidates)
    vm = GuanceViewModel()
    vm.attach_live_hand(presenter)
    engine = create_ui(app, vm)
    root = engine.rootObjects()[0]
    receipts = []
    presenter.evidence.connect(lambda e: receipts.append(e) if e.get("kind") == "display" else None)
    try:
        vm.apply_status({"phase": "ready", "running": True})
        table = dict(view.to_dict(), phase="ready", seat_confirmed=True)
        vm.apply_table_state(table)
        vm.apply_observation(table)
        vm.apply_advice(result.to_dict())
        panels = ("mainCardCounter", "mainHandPanel", "mainAdvicePanel", "publicGameBoard")
        sizes = ((440, 438), (900, 295))
        protocol_bottoms = {}
        for size in sizes:
            root.resize(*size)
            QTest.qWait(80)
            for name in panels:
                panel = root.findChild(QQuickItem, name)
                protocol_bottoms[size, name] = panel.mapRectToScene(panel.boundingRect()).bottom()
        presenter.set_context(view, result)
        send(app, presenter, rgb)
        assert send(app, presenter, rgb)["faces"] == faces
        strip = root.findChild(QQuickItem, "liveHandStrip")
        for width, height in sizes:
            root.resize(width, height)
            until(app, lambda: receipts and receipts[-1]["display_width"] == width
                  and receipts[-1]["target_slots"] == [23])
            assert_painted_corners(root, strip, 27)
            for name in panels:
                panel = root.findChild(QQuickItem, name)
                end = panel.mapRectToScene(panel.boundingRect())
                assert 0 <= end.x() < end.right() <= width, name
                assert 0 <= end.y() < end.bottom() <= height, name
                # The native protocol board can use the bottom 4 px of layout
                # margin. Preserve its clearance at both sizes including that case.
                assert end.bottom() <= protocol_bottoms[(width, height), name] + 1, name
    finally:
        root.hide()
        vm.attach_live_hand(None)
        engine.deleteLater()
        QCoreApplication.sendPostedEvents(engine, QEvent.Type.DeferredDelete)
        app.processEvents()


def test_hand_reader_handles_primary_room_tight_suit_wide_pitch_and_rightmost_level_badge():
    from guance.infrastructure.vision.hand import HandReader

    reader = HandReader()

    # 1. Primary-room 15-card layout: wide pitch (~54.2px) and high suit (y+31, ~1px gap that can bridge).
    rgb = np.full((484, 861, 3), (5, 117, 110), np.uint8)
    faces = ["7D", "AH", "JH", "JD", "JC", "JS", "10D", "10D", "9H", "9C", "8H", "8H", "8D", "8C", "6H"]
    xs = np.linspace(15, 842 - 68, len(faces))
    y = 344
    for xf, face in zip(xs, faces):
        x = int(round(xf))
        rank, suit = face[:-1], face[-1]
        rgb[y:y + 122, x:x + 69] = (232, 232, 234)
        _paint_symbol(rgb, y, x, "rank", rank, 14, 2, 28)
        _paint_symbol(rgb, y, x, "suit", suit, 13, 31, 16)
        # Deliberately bridge a 1px dark antialias pixel at y+30..31 on black clubs/spades.
        if suit in ("C", "S"):
            rgb[y + 29:y + 33, x + 12:x + 15] = (30, 30, 32)
    reading = reader.read(rgb)
    assert reading.readable is True, reading.wait_reason
    assert [c.printed for c in reading.cards] == faces

    # 2. Endgame 2-card hand where rightmost level card carries a green top-right '级' badge.
    rgb2 = np.full((484, 861, 3), (5, 117, 110), np.uint8)
    for i, (rank, suit) in enumerate([("A", "S"), ("2", "S")]):
        x, y2 = 372 + i * 50, 342
        rgb2[y2:y2 + 122, x:x + 69] = (232, 232, 234)
        _paint_symbol(rgb2, y2, x, "rank", rank, 14, 3, 28)
        _paint_symbol(rgb2, y2, x, "suit", suit, 13, 35, 17)
    # Paint green '级' ribbon covering the top-right 8px of the rightmost card (x=483..491, y=342..370).
    rgb2[342:371, 483:491] = (104, 202, 122)
    reading2 = reader.read(rgb2)
    assert reading2.readable is True, reading2.wait_reason
    assert [c.printed for c in reading2.cards] == ["AS", "2S"]


def test_local_three_real_window_frames_and_five_accepted_candidates(app, presenter):
    directory = os.environ.get("GUANCE_HAND_EVIDENCE_DIR")
    if not directory:
        pytest.skip("Set GUANCE_HAND_EVIDENCE_DIR to the local masked three-frame evidence directory")
    evidence = Path(directory)
    candidate_file = evidence / "five-card-synthetic-lead-danks.json"
    context = json.loads(candidate_file.read_text(encoding="utf-8"))
    presenter.set_context(context["view"], context["result"], context["declared_facts"])
    expectations = (("before", []), ("raised", [1]), ("released", []))
    for stage, selected in expectations:
        path = evidence / f"live-hand-20261126-205836-{stage}.png"
        rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR),
                           cv2.COLOR_BGR2RGB)
        assert_empty(send(app, presenter, rgb), "confirming_hand")
        observed = send(app, presenter, rgb)
        assert observed["faces"] == ["5C", "5C", "5S", "5S", "JD"]
        assert (observed["width"], observed["height"]) == (1293, 771)
        for i, slots in enumerate(([5], [1, 2, 3, 4], [1, 3, 4], [1, 2, 3], [3, 4])):
            presenter.choose_candidate(i)
            state = presenter.snapshot
            assert state["target_slots"] == slots and state["selected_slots"] == selected
