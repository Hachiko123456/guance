"""Exercise the shipped QML with a local QObject. All input goes to its own Qt window."""
from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPointF, Property, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QFontDatabase
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QTest

from guance.application.rematch import RematchEngine
from guance.application.rematch_types import DispatchResult, FrameObservation, Scene, Venue, WindowRef
from guance.domain.cards import full_deck
from guance.presentation.app import _qml_root, create_ui
from guance.presentation.rematch_session import RematchSession
from guance.presentation.viewmodel import GuanceViewModel


ROOM = dict(room="经典高级场", ticket=710, cap=450000, base_score=85,
            room_ready=True, room_token="capture-1/room-7")


class OfflineSession(QObject):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.values = dict(available=True, running=False, enabled=False, phase="idle",
                           message="连续对局未开启", room="", ticket=None, cap=None, base_score=None,
                           room_ready=False, room_token="", confirmed=0, reserved=0,
                           limit=None, mode="continuous", deadline=None)
        self.refreshes = 0
        self.requests = []
        self.accepted = []
        self.stops = 0
        self.authoritative_token = ""

    @Property("QVariantMap", notify=changed)
    def snapshot(self):
        return dict(self.values)

    def publish(self, **values):
        self.values.update(values)
        self.authoritative_token = self.values["room_token"]
        self.changed.emit()

    @Slot()
    def refresh_room(self):
        self.refreshes += 1

    @Slot(str, int, str, str)
    def arm(self, mode, count, deadline_local, room_token):
        self.requests.append((mode, count, deadline_local, room_token))
        if room_token != self.authoritative_token:
            self.publish(room_ready=False, room_token="", message="场次已变更，请重新读取。")
            return
        self.accepted.append(room_token)
        self.publish(enabled=True, mode=mode, limit=count if mode == "count" else None,
                     deadline=deadline_local, phase="armed", message="本次连续对局已开启")

    @Slot()
    def stop(self):
        self.stops += 1
        self.publish(enabled=False, message="后续自动续局已关闭")


@pytest.fixture(scope="module")
def ui_fonts(qapp):
    font_ids = []
    if os.name == "nt" and qapp.platformName() == "offscreen":
        for filename in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf"):
            path = Path(os.environ["WINDIR"]) / "Fonts" / filename
            if path.is_file():
                font_ids.append(QFontDatabase.addApplicationFont(str(path)))
    yield
    for font_id in font_ids:
        if font_id >= 0:
            QFontDatabase.removeApplicationFont(font_id)


_STANDALONE_REMATCH_HARNESS_QML = b"""
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import "."

ApplicationWindow {
    id: window
    visible: true
    width: 440
    height: 600
    color: Theme.canvas

    Binding {
        target: Theme
        property: "dark"
        value: viewModel.themeMode === "dark"
            || (viewModel.themeMode === "system" && Qt.styleHints.colorScheme === Qt.Dark)
    }

    ScrollView {
        id: settings
        objectName: "settingsPage"
        anchors.fill: parent
        anchors.margins: 12
        clip: true
        contentWidth: availableWidth

        RematchSettings {
            width: Math.max(0, settings.availableWidth - 6)
            session: viewModel ? (viewModel.rematch || null) : null
            liveMode: viewModel ? (!viewModel.demoMode && !viewModel.busy) : false
        }
    }
}
"""


@pytest.fixture
def ui(qapp, ui_fonts):
    """Mount standalone `RematchSettings.qml` directly to verify its safety contract in full."""
    vm = GuanceViewModel()
    session = OfflineSession()
    vm.attach_rematch(session)
    engine = QQmlApplicationEngine(qapp)
    warnings = []
    engine.warnings.connect(lambda items: warnings.extend(item.toString() for item in items))
    engine.rootContext().setContextProperty("viewModel", vm)
    base_url = QUrl.fromLocalFile(str(_qml_root() / "RematchSettingsHarness.qml"))
    engine.loadData(_STANDALONE_REMATCH_HARNESS_QML, base_url)
    assert engine.rootObjects(), warnings
    root = engine.rootObjects()[0]
    root.resize(440, 600)
    QTest.qWait(20)
    try:
        yield vm, root, session
    finally:
        root.hide()
        engine.deleteLater()
        QCoreApplication.sendPostedEvents(engine, QEvent.Type.DeferredDelete)
        assert not warnings, warnings


@pytest.fixture
def main_ui(qapp, ui_fonts):
    """Mount full shipped `Main.qml` for Settings removal & conditional Assistant header checks."""
    vm = GuanceViewModel()
    session = OfflineSession()
    engine = create_ui(qapp, vm)
    root = engine.rootObjects()[0]
    warnings = []
    engine.warnings.connect(lambda items: warnings.extend(item.toString() for item in items))
    root.resize(440, 600)
    QTest.qWait(20)
    try:
        yield vm, root, session
    finally:
        root.hide()
        engine.deleteLater()
        QCoreApplication.sendPostedEvents(engine, QEvent.Type.DeferredDelete)
        assert not warnings, warnings


def test_settings_page_omits_rematch_settings_and_default_assistant_has_no_rematch_header(main_ui):
    vm, root, session = main_ui
    # Default startup without attached RematchSession hides showRematchHeader cleanly.
    vm.navigate("assistant")
    QTest.qWait(20)
    status = root.findChild(QQuickItem, "rematchStatusText")
    assert status is None or not status.isVisible()

    # SettingsPage no longer embeds RematchSettings even if a session is explicitly attached.
    vm.navigate("settings")
    QTest.qWait(20)
    assert root.findChild(QQuickItem, "rematchSettings") is None
    vm.attach_rematch(session)
    QTest.qWait(20)
    assert root.findChild(QQuickItem, "rematchSettings") is None


def item(root, name):
    obj = root.findChild(QQuickItem, name)
    assert obj is not None, name
    return obj


def click(root, name):
    obj = item(root, name)
    assert obj.isVisible(), name
    point = obj.mapToScene(QPointF(obj.width() / 2, obj.height() / 2)).toPoint()
    assert 0 <= point.x() < root.width() and 0 <= point.y() < root.height(), (name, point)
    QTest.mouseClick(root, Qt.MouseButton.LeftButton, pos=point)
    QTest.qWait(15)


def ready(ui):
    vm, root, session = ui
    vm.apply_status({"phase": "ready", "running": True})
    session.publish(**ROOM, running=True, message="已读取候场条款")
    QTest.qWait(15)
    return root, session


def test_unavailable_capture_stopped_and_explicit_refresh(ui):
    vm, root, session = ui
    refresh = item(root, "rematchRefreshButton")
    review = item(root, "rematchReviewButton")
    assert item(root, "rematchCountMode").property("checked")
    assert item(root, "rematchCountInput").property("text") == "1"
    assert item(root, "rematchDeadlineInput").property("text") == ""
    assert "游戏候场页" in item(root, "rematchRoomHint").property("text")
    assert not refresh.isEnabled() and not review.isEnabled()
    vm.attach_rematch(None)
    assert not refresh.isEnabled() and not review.isEnabled()
    assert not item(root, "rematchSettingsStopButton").isVisible()
    vm.attach_rematch(session)
    session.publish(**ROOM, available=False, running=True)
    assert not refresh.isEnabled() and not review.isEnabled()
    session.publish(available=True, room_ready=False)
    assert not item(root, "rematchRoomTerms").isVisible() and not review.isEnabled()
    assert refresh.isEnabled()
    count = session.refreshes
    click(root, "rematchRefreshButton")
    assert session.refreshes == count + 1 and not session.requests
    session.publish(**ROOM)
    assert review.isEnabled() and not session.requests
    assert not session.values["enabled"]


@pytest.mark.parametrize("invalid", [
    {"room": " "}, {"ticket": None}, {"cap": -1}, {"cap": 0}, {"base_score": None},
    {"base_score": 0}, {"room_token": ""}, {"can_arm": False},
])
def test_incomplete_detected_terms_never_open_confirmation(ui, invalid):
    root, session = ready(ui)
    session.publish(**invalid)
    click(root, "rematchReviewButton")
    assert not item(root, "rematchReviewButton").isEnabled()
    assert not root.findChild(QObject, "rematchConfirmDialog").property("visible")
    assert not session.requests


@pytest.mark.parametrize(("mode", "count", "deadline"), [
    ("count", 3, "23:41"), ("count", 1, ""), ("continuous", 0, "00:00"), ("continuous", 0, ""),
])
def test_frozen_terms_plan_cancel_and_explicit_arm(ui, mode, count, deadline):
    root, session = ready(ui)
    if mode == "continuous":
        click(root, "rematchContinuousMode")
        assert not item(root, "rematchCountInput").isVisible()
    else:
        item(root, "rematchCountInput").setProperty("text", str(count))
    item(root, "rematchDeadlineInput").setProperty("text", deadline)
    click(root, "rematchReviewButton")
    expected_terms = "经典高级场\n每局门票 710 豆　·　底分 85\n单局输赢封顶 450000 豆"
    assert item(root, "rematchRoomTerms").property("text") == expected_terms
    assert item(root, "rematchConfirmTerms").property("text") == expected_terms
    plan = item(root, "rematchConfirmPlan").property("text")
    if mode == "count":
        assert f"当前局之后再续 {count} 局" in plan
        assert f"额外门票最多 {710 * count} 豆" in plan
    else:
        assert "持续到我停止" in plan and "额外门票最多" not in plan
    assert ("截止" in plan) == bool(deadline)
    if deadline:
        assert f"下次到达本地时间 {deadline} 时截止" in plan
        assert "若今天已到该时刻，截止时间顺延至明天" in plan
    assert "实时结算页" in plan and "再来一局" in plan
    click(root, "rematchCancelButton")
    assert not session.requests
    click(root, "rematchReviewButton")
    session.publish(message="候场证据仍有效")
    click(root, "rematchConfirmButton")
    assert session.requests == [(mode, count, deadline, ROOM["room_token"])]
    assert session.accepted == [ROOM["room_token"]]
    assert item(root, "rematchSettingsStopButton").isVisible()
    click(root, "rematchSettingsStopButton")
    assert session.stops == 1 and not session.values["enabled"]


@pytest.mark.parametrize("changed", [
    {"room": "经典中级场"}, {"ticket": 711}, {"cap": 450001}, {"base_score": 86},
    {"room_token": "capture-1/room-8"}, {"room_ready": False}, {"running": False},
    {"available": False},
])
def test_changed_then_restored_terms_require_a_new_review(ui, changed):
    root, session = ready(ui)
    click(root, "rematchReviewButton")
    original = item(root, "rematchConfirmTerms").property("text")
    session.publish(**changed)
    assert item(root, "rematchConfirmTerms").property("text") == original
    assert item(root, "rematchConfirmChanged").isVisible()
    assert not item(root, "rematchConfirmButton").isEnabled()
    session.publish(**ROOM, running=True, available=True)
    click(root, "rematchConfirmButton")
    assert not session.requests
    click(root, "rematchCancelButton")
    session.publish(room="经典中级场", ticket=160, room_token="capture-1/room-9")
    click(root, "rematchReviewButton")
    updated = item(root, "rematchConfirmTerms").property("text")
    assert "经典中级场" in updated and "门票 160 豆" in updated and updated != original
    click(root, "rematchConfirmButton")
    assert session.requests == [("count", 1, "", "capture-1/room-9")]


def test_replaced_qobject_cannot_inherit_an_open_confirmation(ui):
    vm, root, old = ui
    ready(ui)
    click(root, "rematchReviewButton")
    new = OfflineSession()
    new.publish(**ROOM, running=True)
    vm.attach_rematch(new)
    click(root, "rematchConfirmButton")
    assert item(root, "rematchConfirmChanged").isVisible()
    assert not old.requests and not new.requests
    vm.attach_rematch(None)


def test_change_between_mouse_press_and_release_cancels_confirmation(ui):
    root, session = ready(ui)
    click(root, "rematchReviewButton")
    button = item(root, "rematchConfirmButton")
    point = button.mapToScene(QPointF(button.width() / 2, button.height() / 2)).toPoint()
    QTest.mousePress(root, Qt.MouseButton.LeftButton, pos=point)
    assert button.property("down")
    session.publish(room_token="capture-2/room-1")
    QTest.mouseRelease(root, Qt.MouseButton.LeftButton, pos=point)
    assert not session.requests and item(root, "rematchConfirmChanged").isVisible()


def test_atomic_slot_gets_the_rendered_token_despite_an_unpublished_change(ui):
    root, session = ready(ui)
    click(root, "rematchReviewButton")
    session.authoritative_token = "capture-2/room-1"
    click(root, "rematchConfirmButton")
    assert session.requests == [("count", 1, "", ROOM["room_token"])]
    assert not session.accepted and not session.values["enabled"]
    assert "重新读取" in item(root, "rematchSessionMessage").property("text")


def test_recovered_reservation_can_be_reviewed_against_the_real_engine(ui, tmp_path):
    vm, root, _ = ui
    path = tmp_path / "rematch.sqlite"
    venue = Venue(ROOM["room"], ROOM["ticket"], ROOM["cap"], ROOM["base_score"])
    room = Scene("room", venue=venue)
    window = WindowRef(7, 42, (0, 0, 800, 600), 96, 1)
    seq = 0
    dispatched = []

    def now():
        return 100 + seq * 0.05

    def uncertain(observation, guard):
        assert guard()
        dispatched.append(observation.seq)
        return DispatchResult("uncertain")

    def observe(engine, scene):
        nonlocal seq
        seq += 1
        return engine.frame(FrameObservation(window, seq, now(), (800, 600), scene), uncertain)

    with closing(RematchEngine(path, clock=now)) as original:
        original.set_running(True)
        observe(original, room)
        observe(original, room)
        assert original.arm(venue, 1)
        original.game("deal", "ui-test", "old", 1)
        observe(original, Scene("playing", room_name=venue.name, base_score=venue.base_score,
                                reason="venue_visible"))
        original.game("settlement", "ui-test", "old", 2)
        settlement = Scene("settlement", button=(500, 410, 670, 445))
        observe(original, settlement)
        assert observe(original, settlement).status == "uncertain"
        assert original.snapshot()["reserved"] == 1

    class OfflineSource(QObject):
        captured = Signal(object)
        waiting = Signal(str)

    source = OfflineSource()
    engine = RematchEngine(path, clock=now)
    with closing(RematchSession(vm, source, engine, None, None, uncertain)) as session:
        vm.attach_rematch(session)
        vm.apply_status({"phase": "ready", "running": True})
        session.set_running(True)
        observe(engine, room)
        observe(engine, room)
        QTest.qWait(250)
        assert session.snapshot["reserved"] == 1 and not session.snapshot["enabled"]
        review = item(root, "rematchReviewButton")
        assert review.isVisible() and item(root, "rematchRoomHint").isVisible()
        # A presenter exposing can_arm may already disable this attempt in QML.
        if review.isEnabled():
            click(root, "rematchReviewButton")
            click(root, "rematchConfirmButton")
        assert not engine.snapshot()["enabled"]
        session.game("deal", "ui-test", "new", 1)
        observe(engine, Scene("playing", room_name=venue.name, base_score=venue.base_score))
        QTest.qWait(250)
        assert session.snapshot["reserved"] == 1 and review.isEnabled()
        click(root, "rematchReviewButton")
        assert "上次续局仍待确认" in item(root, "rematchConfirmPlan").property("text")
        click(root, "rematchConfirmButton")
        state = engine.snapshot()
        assert state["enabled"] and state["reserved"] == 0 and state["prior_reserved"] == 1
        assert len(dispatched) == 1
        vm.attach_rematch(None)


@pytest.mark.parametrize(("control", "value"), [
    ("rematchCountInput", "0"), ("rematchCountInput", ""), ("rematchCountInput", "2147483648"),
    ("rematchDeadlineInput", "9:30"), ("rematchDeadlineInput", "24:00"),
    ("rematchDeadlineInput", "12:60"), ("rematchDeadlineInput", "23:59x"),
])
def test_invalid_plan_cannot_be_reviewed(ui, control, value):
    root, session = ready(ui)
    item(root, control).setProperty("text", value)
    assert not item(root, "rematchReviewButton").isEnabled() and not session.requests


@pytest.mark.parametrize(("width", "height"), [(360, 260), (440, 438), (900, 295)])
def test_assistant_progress_stop_and_pending_survive_capture_loss(main_ui, width, height):
    vm, root, session = main_ui
    vm.attach_rematch(session)
    ready(main_ui)
    vm.navigate("assistant")
    root.resize(width, height)
    session.publish(enabled=True, confirmed=1, mode="count", limit=3, message="对局中")
    QTest.qWait(30)
    status = item(root, "rematchStatusText")
    stop = item(root, "rematchStopButton")
    assert status.isVisible() and "已续 1/3 局" in status.property("text")
    assert ROOM["room"] in status.property("text")
    assert stop.property("text") == "本局后停止" and stop.isEnabled()
    bounds = stop.mapRectToScene(stop.boundingRect())
    assert 0 <= bounds.left() < bounds.right() <= width
    assert 0 <= bounds.top() < bounds.bottom() <= height
    assert status.mapRectToScene(status.boundingRect()).right() <= bounds.left()
    session.publish(running=False, available=False, reserved=1)
    click(root, "rematchStopButton")
    assert session.stops == 1 and not session.values["enabled"]
    assert "待确认 1 局" in status.property("text") and "已续 1/3 局" in status.property("text")
    assert "后续自动续局已关闭" in status.property("text")
    session.publish(reserved=0, confirmed=2)
    assert "已续 2/3 局" in status.property("text") and not stop.isEnabled()


def test_dense_hand_remains_reachable_and_stop_stays_pinned(main_ui):
    vm, root, session = main_ui
    vm.attach_rematch(session)
    ready(main_ui)
    vm.navigate("assistant")
    session.publish(enabled=True, mode="count", limit=3)
    hand = list(full_deck()[:27])
    table = dict(session_id="ui", game_id="fixture", state_version=1, phase="ready",
                 level=5, first_seat=2, current_seat=2, my_seat=2, seat_confirmed=True,
                 hand=hand, remaining=[20, 20, 20, 20],
                 history=[{"player": 2, "kind": "play", "cards": hand[:6], "trick": 1}])
    vm.apply_table_state(table)
    vm.apply_observation(table)
    vm.apply_advice({**table, "status": "ready", "candidates": [
        {"kind": "play", "cards": hand[index:index + 6]} for index in range(5)
    ]})
    viewport = item(root, "assistantGameViewport")
    board = item(root, "publicGameBoard")
    for width, height in ((440, 438), (900, 295)):
        root.resize(width, height)
        QTest.qWait(35)
        assert item(root, "assistantStatusTitle").isVisible()
        for name in ("mainHandPanel", "mainAdvicePanel", "publicGameBoard", "rematchStopButton"):
            panel = item(root, name)
            assert panel.isVisible() and panel.mapRectToScene(panel.boundingRect()).bottom() <= height
    root.resize(360, 260)
    QTest.qWait(35)
    bottom = viewport.property("contentHeight") - viewport.height()
    assert bottom > 0
    before = item(root, "rematchStopButton").mapToScene(QPointF())
    viewport.setProperty("contentY", bottom)
    QTest.qWait(20)
    assert board.mapRectToScene(board.boundingRect()).bottom() <= root.height()
    assert item(root, "rematchStopButton").mapToScene(QPointF()) == before
    stop_requests = []
    vm.stopRequested.connect(lambda: stop_requests.append(True))
    click(root, "rematchStopButton")
    assert session.stops == 1 and not stop_requests
    click(root, "startButton")
    assert stop_requests == [True]


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_minimum_window_renders_scrollable_terms_and_pinned_actions(ui, tmp_path, theme):
    vm, root, session = ui
    ready(ui)
    vm.set_theme(theme)
    root.resize(360, 260)
    session.publish(room="经典高级场", ticket=0)
    QTest.qWait(30)
    review_button = item(root, "rematchReviewButton")
    settings = item(root, "settingsPage")
    viewport = settings.property("contentItem")
    target_y = review_button.mapToItem(settings, QPointF()).y()
    viewport.setProperty("contentY", max(0, target_y - settings.height() / 2))
    QTest.qWait(20)
    click(root, "rematchReviewButton")
    terms = item(root, "rematchConfirmTerms")
    for name in ("rematchConfirmTerms", "rematchConfirmPlan", "rematchCancelButton", "rematchConfirmButton"):
        control = item(root, name)
        bounds = control.mapRectToScene(control.boundingRect())
        assert control.isVisible() and 0 <= bounds.left() < bounds.right() <= root.width(), name
        assert 0 <= bounds.top() < bounds.bottom() <= root.height(), name
    assert "每局门票 0 豆" in terms.property("text")
    frame = root.grabWindow()
    assert not frame.isNull() and frame.save(str(tmp_path / f"rematch-{theme}.png"))
    # Check actual glyph pixels in the terms region of the rendered Qt window.
    edges = terms.mapRectToScene(terms.boundingRect())
    scale = frame.width() / root.width()
    text_color = terms.property("color")
    ink = 0
    for y in range(round(edges.top() * scale), round(edges.bottom() * scale)):
        for x in range(round(edges.left() * scale), round(edges.right() * scale)):
            pixel = frame.pixelColor(x, y)
            if max(abs(a - b) for a, b in zip(pixel.getRgb()[:3], text_color.getRgb()[:3])) < 12:
                ink += 1
    assert ink > 35
    click(root, "rematchConfirmButton")
    assert session.accepted == [ROOM["room_token"]]
