"""Offscreen QML smoke tests for user-facing presentation interactions."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from PySide6.QtCore import QObject, QMetaObject, Qt
from PySide6.QtQuick import QQuickItem
from PySide6.QtTest import QTest
from PySide6.QtGui import QFontDatabase, QGuiApplication
from PySide6.QtWidgets import QApplication

from guance.presentation.app import create_ui
from guance.presentation.viewmodel import GuanceViewModel
from guance.domain.cards import full_deck

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def ui(qapp: QApplication):
    vm = GuanceViewModel()
    engine = create_ui(qapp, vm)
    qapp.processEvents()
    root = engine.rootObjects()[0]
    yield qapp, engine, root, vm
    root.hide()
    qapp.processEvents()


def _child(root: QObject, name: str) -> QObject:
    child = root.findChild(QObject, name)
    assert child is not None, f"QML object {name!r} was not created"
    return child


def _maybe_child(root: QObject, name: str) -> QObject | None:
    return root.findChild(QObject, name)


def _click(obj: QObject) -> None:
    assert QMetaObject.invokeMethod(obj, "click", Qt.ConnectionType.DirectConnection)


def _settle(app: QApplication, milliseconds: int = 220) -> None:
    deadline = time.monotonic() + milliseconds / 1000
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()


def test_floating_trigger_opens_closes_and_reopens(ui) -> None:
    app, _engine, root, vm = ui
    floating = _child(root, "floatingAdviceWindow")
    trigger = _child(root, "floatingButton")

    assert floating.property("visible") is False
    _click(trigger)
    app.processEvents()
    assert vm.floatingVisible is True
    assert floating.property("visible") is True

    floating.close()
    app.processEvents()
    assert vm.floatingVisible is False
    assert floating.property("visible") is False

    _click(trigger)
    app.processEvents()
    assert vm.floatingVisible is True
    assert floating.property("visible") is True


def test_opening_floating_window_hides_main_window(ui) -> None:
    app, _engine, root, vm = ui
    floating = _child(root, "floatingAdviceWindow")
    _click(_child(root, "floatingButton"))
    app.processEvents()

    assert vm.floatingVisible is True
    assert floating.property("visible") is True
    assert root.property("visible") is False

    floating.close()
    app.processEvents()
    assert root.property("visible") is True


def test_debug_capture_switch_emits_setting_change(ui) -> None:
    app, _engine, root, vm = ui
    vm.navigate("diagnostics")
    app.processEvents()
    switch = _child(root, "debugCaptureSwitch")
    values: list[bool] = []
    vm.debugCaptureRequested.connect(values.append)

    assert switch.property("checked") is False
    _click(switch)
    app.processEvents()

    assert values == [True]
    assert switch.property("checked") is True

def test_start_button_requests_start_when_certificate_is_trusted(ui) -> None:
    app, _engine, root, vm = ui
    requests: list[bool] = []
    vm.startRequested.connect(lambda: requests.append(True))
    vm.apply_status({"certificate_state": "trusted"})
    app.processEvents()

    _click(_child(root, "startButton"))
    app.processEvents()
    assert requests == [True]
    assert not _child(root, "consentDialog").property("opened")


def test_start_button_opens_consent_when_certificate_is_not_trusted(ui) -> None:
    app, _engine, root, vm = ui
    requests: list[bool] = []
    vm.startRequested.connect(lambda: requests.append(True))

    _click(_child(root, "startButton"))
    app.processEvents()
    assert requests == []
    assert _child(root, "consentDialog").property("opened") is True


def test_authorize_button_emits_true_only_after_checkbox_consent(ui) -> None:
    app, _engine, root, vm = ui
    values: list[bool] = []
    vm.authorizeRequested.connect(values.append)
    consent = _child(root, "certificateConsent")
    authorize = _child(root, "authorizeButton")

    assert authorize.property("enabled") is False
    consent.setProperty("checked", True)
    app.processEvents()
    assert authorize.property("enabled") is True
    _click(authorize)
    app.processEvents()
    assert values == [True]


def test_visual_screenshot_is_available_when_requested(ui, tmp_path: Path) -> None:
    """Optional artifact for local GUI review; does not affect normal CI."""
    app, _engine, root, _vm = ui
    directory = os.environ.get("GUANCE_QML_SCREENSHOT_DIR")
    if not directory:
        pytest.skip("set GUANCE_QML_SCREENSHOT_DIR to save a visual artifact")
    app.processEvents()
    screen = QGuiApplication.primaryScreen()
    assert screen is not None
    image = screen.grabWindow(root.winId())
    assert not image.isNull()
    destination = Path(directory) / "guance-main.png"
    destination.parent.mkdir(parents=True, exist_ok=True)
    assert image.save(str(destination))


def test_game_and_floating_surfaces_keep_key_information_in_demo(ui) -> None:
    app, _engine, root, vm = ui
    vm.enable_demo()
    app.processEvents()

    board = _child(root, "publicGameBoard")
    seats = _child(root, "gameOverviewSeats")
    floating = _child(root, "floatingAdviceWindow")
    assert board.property("visible") is True
    assert seats.property("visible") is True

    _click(_child(root, "floatingButton"))
    app.processEvents()
    floating_board = _child(root, "floatingGameBoard")
    floating_grid = _child(root, "floatingRecentPlayGrid")
    assert floating.property("visible") is True
    assert floating_board.property("visible") is True
    assert floating_grid.property("visible") is True
    assert float(floating.property("width")) >= float(floating.property("minimumWidth"))
    floating.close()


def test_diagnostics_action_row_is_present_and_right_aligned(ui) -> None:
    app, _engine, root, vm = ui
    vm.navigate("diagnostics")
    app.processEvents()
    action_row = _child(root, "diagnosticsActionRow")
    export_button = _child(root, "exportDiagnosticsButton")
    assert action_row.property("visible") is True
    assert export_button.property("x") >= action_row.property("x")
    root.hide()


def test_diagnostics_actions_provide_visible_feedback(ui) -> None:
    app, _engine, root, vm = ui
    vm.navigate("diagnostics")
    app.processEvents()

    feedback = _child(root, "diagnosticsActionFeedback")
    assert feedback.property("visible") is False

    _click(_child(root, "exportDiagnosticsButton"))
    app.processEvents()
    assert feedback.property("visible") is True
    assert "导出" in str(feedback.property("text"))

    vm.apply_status({"phase": "error", "error_message": "同步失败"})
    app.processEvents()
    _click(_child(root, "clearErrorButton"))
    app.processEvents()
    assert feedback.property("visible") is True
    assert "清除" in str(feedback.property("text"))


def test_floating_surface_exposes_unified_game_metrics(ui) -> None:
    app, _engine, root, vm = ui
    vm.enable_demo()
    app.processEvents()
    _click(_child(root, "floatingButton"))
    app.processEvents()

    metrics = _child(root, "floatingGameMetrics")
    assert metrics.property("visible") is True
    assert _child(root, "floatingGameBoard").property("visible") is True
    assert _child(root, "floatingRecentPlayGrid").property("visible") is True


def test_floating_board_scrolls_all_five_eight_and_ten_cards(ui) -> None:
    app, _engine, root, vm = ui
    _click(_child(root, "floatingButton"))

    for count in (5, 8, 10):
        cards = list(full_deck()[:count])
        vm.apply_observation({
            "session_id": "s", "game_id": f"cards-{count}", "state_version": count,
            "level": 5, "my_seat": 0, "current_seat": 0, "hand": [0x15],
            "remaining": [1, 20, 20, 20],
            "history": [{"index": 1, "player": 0, "kind": "play", "cards": cards, "trick": 1}],
        })
        app.processEvents()
        grid = _child(root, "floatingRecentPlayGrid")
        assert grid.property("visible") is True
        assert len(vm.recentPlays[0]["cards"]) == count


def test_end_state_is_visible_and_next_observation_restores_floating_board(ui) -> None:
    app, _engine, root, vm = ui
    _click(_child(root, "floatingButton"))
    vm.apply_observation({
        "session_id": "s", "game_id": "first", "state_version": 1,
        "level": 5, "my_seat": 0, "current_seat": 0, "hand": [0x15],
        "remaining": [1, 20, 20, 20],
    })
    app.processEvents()
    board = _child(root, "floatingGameBoard")
    assert board.property("visible") is True

    vm.apply_status({"phase": "ended"})
    app.processEvents()
    assert vm.observationAvailable is False
    assert board.property("visible") is False
    assert "本局已结束" in str(_child(root, "floatingAdviceWindow").property("title")) or vm.statusTitle == "本局已结束"

    vm.apply_observation({
        "session_id": "s", "game_id": "second", "state_version": 1,
        "level": 6, "my_seat": 0, "current_seat": 0, "hand": [0x31, 0x32],
        "remaining": [2, 20, 20, 20],
    })
    app.processEvents()
    assert vm.observationAvailable is True
    assert board.property("visible") is True


def test_error_text_is_selectable_without_copy_buttons_and_directories_stay_wired(ui) -> None:
    app, _engine, root, vm = ui
    vm.apply_status({"phase": "error", "error_message": "同步失败\n详细原因"})
    app.processEvents()

    # Copy is provided by normal text selection/Ctrl+C/right-click, not by
    # adding more action buttons to either page.
    for name in ("copyStatusErrorButton", "copyDiagnosticsErrorButton", "copyDiagnosticButton"):
        assert _maybe_child(root, name) is None

    assistant_error = _child(root, "statusErrorText")
    assert assistant_error.property("readOnly") is True
    assert assistant_error.property("selectByMouse") is True
    assert assistant_error.property("persistentSelection") is True
    assert assistant_error.findChild(QObject, "selectableTextPointerSurface") is not None

    selectable_source = Path(__file__).parents[2] / "src" / "guance" / "presentation" / "qml" / "SelectableText.qml"
    source = selectable_source.read_text(encoding="utf-8")
    assert "onDoubleTapped" in source
    assert "control.selectAll()" in source
    # Native synthetic mouse double-clicks can crash the Windows offscreen
    # TextArea backend. Invoke the same QML helper used by TapHandler instead;
    # this verifies the production select-all path without a platform crash.
    assert QMetaObject.invokeMethod(assistant_error, "selectAllText", Qt.ConnectionType.DirectConnection)
    app.processEvents()
    assert assistant_error.property("selectedText") == assistant_error.property("text")

    # Native keyboard copy must still target the focused, read-only editor.
    app.clipboard().clear()
    QTest.keyClick(root, Qt.Key_C, Qt.ControlModifier)
    assert app.clipboard().text() == assistant_error.property("text")

    vm.navigate("diagnostics")
    vm.apply_status({"phase": "error", "error_message": "同步失败\n详细原因",
                     "diagnostics": {"命令": "3007"}})
    app.processEvents()
    assert _child(root, "diagnosticsList").property("visible") is True

    summary_error = _child(root, "diagnosticsErrorText")
    assert summary_error.property("readOnly") is True
    assert summary_error.property("selectByMouse") is True
    assert summary_error.findChild(QObject, "selectableTextPointerSurface") is not None

    # Repeater delegates are visual children of the list and are not always
    # QObject descendants of the window, so inspect the named entry directly.
    diagnostics_list = root.findChild(QQuickItem, "diagnosticsList")
    assert diagnostics_list is not None
    entries = [item for item in diagnostics_list.childItems()
               if item.objectName() == "diagnosticEntry"]
    assert entries
    detail_value = entries[0].findChild(QObject, "diagnosticValueText")
    assert detail_value is not None
    assert detail_value.property("readOnly") is True
    assert detail_value.property("selectByMouse") is True
    assert detail_value.findChild(QObject, "selectableTextPointerSurface") is not None

    directory_requests: list[str] = []
    vm.openDiagnosticsDirectoryRequested.connect(lambda: directory_requests.append("exports"))
    vm.openCaptureDirectoryRequested.connect(lambda: directory_requests.append("captures"))
    _click(_child(root, "openDiagnosticsDirectoryButton"))
    _click(_child(root, "openCaptureDirectoryButton"))
    assert directory_requests == ["exports", "captures"]


def _walk_quick_items(item: QQuickItem):
    yield item
    for child in item.childItems():
        yield from _walk_quick_items(child)


def _quick_named(item: QQuickItem, name: str) -> QQuickItem | None:
    for child in _walk_quick_items(item):
        if child.objectName() == name:
            return child
    return None


def _table_fixture(card_count: int = 27) -> dict:
    ranks = list(range(1, 14)) + [14, 15]
    return {
        "session_id": "ui",
        "game_id": "table-ui",
        "state_version": 1,
        "phase": "ready",
        "level": 5,
        "my_seat": 2,
        "seat_confirmed": True,
        "first_seat": 2,
        "current_seat": 2,
        "finish_ranks_by_seat": [-1, 2, 1, -1],
        "hand": [0x15, 0x25],
        "remaining": [20, 20, 20, 20],
        "history": [{"player": 2, "kind": "play", "cards": list(full_deck()[:card_count]), "trick": 1}],
        "card_counter": [{"rank": rank, "total": 4, "played": 1, "in_hand": 0, "unseen": 3, "is_level": rank == 5} for rank in ranks],
        "counter_unseen_total": 45,
    }


@pytest.fixture
def split_ui(qapp: QApplication):
    font_ids = []
    if os.name == "nt" and qapp.platformName() == "offscreen":
        fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        for filename in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf", "seguisym.ttf", "georgia.ttf"):
            source = fonts / filename
            if source.is_file():
                font_ids.append(QFontDatabase.addApplicationFont(str(source)))
    vm = GuanceViewModel()
    engine = create_ui(qapp, vm)
    root = engine.rootObjects()[0]
    qapp.processEvents()
    try:
        yield qapp, engine, root, vm
    finally:
        root.hide()
        qapp.processEvents()
        for font_id in font_ids:
            if font_id >= 0:
                QFontDatabase.removeApplicationFont(font_id)


@pytest.mark.parametrize(("layout", "width", "height", "columns"), [
    ("side", 440, 438, 8),
    ("side", 520, 545, 15),
    ("side", 745, 800, 15),
    ("stacked", 900, 295, 15),
    ("stacked", 1080, 325, 15),
    ("stacked", 1360, 350, 15),
])
def test_split_exposes_all_game_content_and_counter_colors(split_ui, layout, width, height, columns) -> None:
    app, _engine, root, vm = split_ui
    vm.set_split_layout(layout)
    root.setWidth(width)
    root.setHeight(height)
    vm.apply_status({"phase": "ready", "running": True})
    table = _table_fixture(5)
    table["hand"] = list(full_deck()[:27])
    quantities = [0, 1, 2, 3, 4, 5, 8]
    for item, quantity in zip(table["card_counter"], quantities):
        item["remaining"] = quantity
    vm.apply_table_state(table)
    vm.apply_observation(table)
    vm.apply_advice({**table, "status": "ready", "candidates": [
        {"kind": "play", "cards": table["hand"][i:i + 6]} for i in range(5)
    ]})
    _settle(app, 80)

    page = _child(root, "assistantPage")
    counter = _child(root, "mainCardCounter")
    advice = _child(root, "mainAdvicePanel")
    content = _child(root, "assistantContent")
    assert _child(root, "startButton").isVisible()
    assert counter.y() < advice.mapToItem(content, 0, 0).y()
    assert _child(counter, "cardCounterGrid").property("columns") == columns
    colors = [
        _quick_named(counter, f"cardCounterValue-{rank}").property("color").name()
        for rank in range(1, 8)
    ]
    assert colors[1] == colors[2] == colors[3] == colors[4] and colors[5] == colors[6]
    assert len(set(colors)) == 3
    assert _quick_named(counter, "cardCounterCell-1").property("opacity") < 0.5
    assert _quick_named(counter, "cardCounterCell-2").property("opacity") == 1.0
    hand = _child(root, "displayHandFlow")
    assert sum("CardFace" in item.metaObject().className() for item in hand.childItems()) == 27
    candidates = _child(root, "visibleAdviceCandidates")
    rows = [item for item in candidates.childItems() if item.objectName().startswith("adviceCandidate-")]
    assert len(rows) == 5 and all(item.isVisible() for item in rows)
    for name in ("mainCardCounter", "mainAdvicePanel", "mainHandPanel", "publicGameBoard"):
        item = _child(root, name)
        position = item.mapToItem(page, 0, 0)
        assert position.x() + item.width() <= page.width() + 1
        assert position.y() + item.height() <= page.height() + 1, name


def test_resize_reflows_the_same_live_page_and_centers_counter_rows(split_ui) -> None:
    app, _engine, root, vm = split_ui
    table = _table_fixture(6)
    table["hand"] = list(full_deck()[:27])
    vm.apply_status({"phase": "ready", "running": True})
    vm.apply_table_state(table)
    vm.apply_observation(table)
    vm.apply_advice({**table, "status": "ready", "candidates": [
        {"kind": "play", "cards": table["hand"][index:index + 6]} for index in range(5)
    ]})
    page = _child(root, "assistantPage")
    counter = _child(_child(root, "mainCardCounter"), "cardCounterGrid")
    advice = _child(root, "mainAdvicePanel")
    board = _child(root, "publicGameBoard")
    hand = _child(root, "mainHandPanel")
    alternates = _child(root, "visibleAdviceCandidates")

    for width, height, ranks_per_row, panels_per_row in (
            (440, 438, 8, 1), (1222, 1278, 15, 2), (900, 295, 15, 3), (440, 438, 8, 1)):
        root.resize(width, height)
        _settle(app, 110)
        assert vm.splitLayout == "side"
        assert page.property("panelColumns") == panels_per_row
        assert counter.property("columns") == ranks_per_row
        rows = {}
        for cell in counter.childItems():
            if cell.objectName().startswith("cardCounterCell-"):
                rows.setdefault(round(cell.y()), []).append(cell)
        assert sum(map(len, rows.values())) == 15
        for row in rows.values():
            left = min(cell.x() for cell in row)
            right = max(cell.x() + cell.width() for cell in row)
            assert abs(left - (counter.width() - right)) <= 2
        cards = [item for item in alternates.childItems() if item.objectName().startswith("adviceCandidate-")]
        assert len(cards) == 5 and all(item.isVisible() for item in cards)
        for item in (advice, hand, board):
            pos = item.mapToItem(page, 0, 0)
            assert pos.x() + item.width() <= page.width() + 1
            assert pos.y() + item.height() <= page.height() + 1
        if panels_per_row == 2:
            assert abs(advice.width() - board.width()) <= 1
            assert advice.y() == board.y() and abs(advice.height() - board.height()) <= 1

    vm.apply_table_state({**table, "state_version": 2, "hand": [], "phase": "settled"})
    vm.apply_status({"phase": "settled", "running": True})
    _settle(app, 90)
    assert not hand.isVisible()
    assert not vm.adviceVisible and counter.isVisible()


def test_table_snapshot_renders_counterclockwise_rows_counter_and_wrapped_cards(ui) -> None:
    app, _engine, root, vm = ui
    vm.apply_table_state(_table_fixture())
    app.processEvents()

    seats = root.findChild(QQuickItem, "gameOverviewSeats")
    assert seats is not None and seats.property("visible") is True
    rows = [child for child in _walk_quick_items(seats) if child.objectName().startswith("seatPlayRow-")]
    assert [row.objectName() for row in rows] == ["seatPlayRow-2", "seatPlayRow-1", "seatPlayRow-0", "seatPlayRow-3"]
    assert _quick_named(rows[0], "finishRankBadge-2").property("visible") is True
    assert _quick_named(rows[1], "finishRankBadge-1").property("visible") is True
    active_flow = _quick_named(rows[0], "seatPlayFlow-2")
    assert active_flow is not None
    cards = [child for child in active_flow.childItems() if "CardFace" in child.metaObject().className()]
    assert len(cards) == 27
    assert active_flow.height() > cards[0].height()
    assert all(card.x() >= -0.5 and card.x() + card.width() <= active_flow.width() + 0.5 for card in cards)

    counter = root.findChild(QQuickItem, "mainCardCounter")
    assert counter is not None and counter.property("visible") is True
    grid = _quick_named(counter, "cardCounterGrid")
    assert grid is not None
    cells = [child for child in grid.childItems() if child.objectName().startswith("cardCounterCell-")]
    assert len(cells) == 15

    _click(_child(root, "floatingButton"))
    app.processEvents()
    floating = _child(root, "floatingAdviceWindow")
    for width in (400, 560, 800):
        floating.setProperty("width", width)
        app.processEvents()
        floating_rows_root = root.findChild(QQuickItem, "floatingRecentPlayGrid")
        assert floating_rows_root is not None
        floating_rows = [child for child in _walk_quick_items(floating_rows_root) if child.objectName().startswith("seatPlayRow-")]
        assert len(floating_rows) == 4
        flow = _quick_named(floating_rows[0], "seatPlayFlow-2")
        assert flow is not None
        cards = [child for child in flow.childItems() if "CardFace" in child.metaObject().className()]
        assert len(cards) == 27
        assert flow.height() > cards[0].height()
        assert all(card.x() >= -0.5 and card.x() + card.width() <= flow.width() + 0.5 for card in cards)
    assert floating.property("minimumWidth") == 400
    assert floating.property("minimumHeight") >= 200


def test_floating_header_close_icon_is_shared_and_counter_is_pinned(ui) -> None:
    app, _engine, root, vm = ui
    vm.apply_table_state(_table_fixture(8))
    _click(_child(root, "floatingButton"))
    app.processEvents()

    floating = _child(root, "floatingAdviceWindow")
    close_button = _child(root, "floatingCloseButton")
    middle = _child(root, "floatingMiddleScroll")
    counter = _child(root, "floatingCardCounter")
    assert close_button.property("text") == "×"
    assert middle.property("objectName") == "floatingMiddleScroll"
    assert counter.property("visible") is True
    assert counter.property("y") > middle.property("y")

    _click(close_button)
    app.processEvents()
    assert vm.floatingVisible is False
    assert floating.property("visible") is False
    assert root.property("visible") is True
    assert _child(root, "floatingLayoutSaveTimer").property("running") is False
    assert _child(root, "floatingFitTimer").property("running") is False
    _settle(app)
    assert floating.property("visible") is False


def test_floating_play_cards_render_rank_and_suit_for_eight_valid_cards(ui) -> None:
    app, _engine, root, vm = ui
    table = _table_fixture(8)
    table["history"] = [{
        "player": 2,
        "kind": "play",
        "cards": [0x11, 0x12, 0x21, 0x22, 0x31, 0x32, 0x41, 0x42],
        "trick": 1,
    }]
    vm.apply_table_state(table)
    _click(_child(root, "floatingButton"))
    app.processEvents()

    rows_root = _child(root, "floatingRecentPlayGrid")
    flow = _quick_named(rows_root, "seatPlayFlow-2")
    assert flow is not None
    cards = [child for child in flow.childItems() if "CardFace" in child.metaObject().className()]
    assert len(cards) == 8
    assert all(card.y() == 0 for card in cards)
    for card in cards:
        rank = _quick_named(card, "cardRank")
        suit = _quick_named(card, "cardSuit")
        assert rank is not None and suit is not None
        assert rank.property("visible") is True
        assert suit.property("visible") is True
        assert str(rank.property("text"))
        assert str(suit.property("text"))
        for text in (rank, suit):
            assert 0 <= text.x() and text.x() + text.width() <= card.width()
            assert 0 <= text.y() and text.y() + text.height() <= card.height()
        assert rank.y() + rank.height() <= suit.y()
        assert card.x() + card.width() <= flow.width()


def test_floating_board_switches_between_two_columns_and_one_column(ui) -> None:
    app, _engine, root, vm = ui
    vm.apply_table_state(_table_fixture(8))
    _click(_child(root, "floatingButton"))
    app.processEvents()
    layout = _quick_named(_child(root, "floatingRecentPlayGrid"), "seatPlayLayout")
    assert layout is not None
    floating = _child(root, "floatingAdviceWindow")
    floating.setProperty("width", 560)
    app.processEvents()
    assert layout.property("columns") == 2
    floating.setProperty("width", 400)
    app.processEvents()
    assert layout.property("columns") == 1


def test_floating_fit_grows_only_and_manual_close_flushes_geometry(ui, tmp_path: Path) -> None:
    app, _engine, root, vm = ui
    table = _table_fixture(8)
    deck = full_deck()
    table["hand"] = list(deck[:27])
    table["history"] = [{"player": seat, "kind": "play", "cards": list(deck[27 + seat * 8:35 + seat * 8]), "trick": 1} for seat in range(4)]
    vm.apply_status({"phase": "ready", "running": True})
    vm.apply_table_state(table)
    stopped = []
    vm.stopRequested.connect(lambda: stopped.append(True))
    _click(_child(root, "floatingButton"))
    _settle(app)
    floating = _child(root, "floatingAdviceWindow")
    assert floating.transientParent() is None
    assert floating.property("sizeMode") == "fit"
    assert floating.width() == 560
    bounds = vm.screen_work_area(floating)
    assert floating.x() >= bounds["x"] and floating.y() >= bounds["y"]
    assert floating.x() + floating.width() <= bounds["x"] + bounds["width"]
    assert floating.y() + floating.height() <= bounds["y"] + bounds["height"]
    height = floating.height()
    middle = _child(root, "floatingMiddleScroll")
    counter = _child(root, "floatingCardCounter")
    header = _child(root, "floatingHeader")
    assert header.y() + header.height() <= middle.y()
    assert middle.y() + middle.height() <= counter.y()
    assert counter.y() + counter.height() <= floating.height()
    assert floating.grabWindow().save(str(tmp_path / "floating-full-pressure.png"))
    print(f"Floating screenshot: {tmp_path / 'floating-full-pressure.png'}")

    table["hand"] = table["hand"][:1]
    table["history"] = []
    table["state_version"] += 1
    vm.apply_table_state(table)
    _settle(app)
    assert floating.height() == height
    _click(_child(root, "floatingAutoFitMenuItem"))
    _settle(app)
    assert floating.height() < height

    floating.setWidth(480)
    floating.setHeight(420)
    assert floating.property("sizeMode") == "manual"
    _click(_child(root, "floatingCloseButton"))
    assert vm.floatingLayout["width"] == 480
    assert vm.floatingLayout["height"] == 420
    assert vm.floatingLayout["sizeMode"] == "manual"
    _settle(app)
    assert not floating.isVisible() and root.isVisible()
    assert vm.running and not stopped
    _click(_child(root, "floatingButton"))
    _settle(app)
    assert (floating.width(), floating.height()) == (480, 420)
    assert not _child(root, "floatingFitTimer").property("running")
    assert not _child(root, "floatingLayoutSaveTimer").property("running")


def test_finish_badge_requires_valid_rank_and_keeps_rank_four_readable(ui) -> None:
    app, _engine, root, vm = ui
    table = _table_fixture()
    table["finish_ranks_by_seat"] = [4, 0, 5, -1]
    vm.apply_table_state(table)
    app.processEvents()

    seats = root.findChild(QQuickItem, "gameOverviewSeats")
    assert seats is not None
    rows = {
        row.objectName(): row
        for row in _walk_quick_items(seats)
        if row.objectName().startswith("seatPlayRow-")
    }
    invalid_badge = _quick_named(rows["seatPlayRow-1"], "finishRankBadge-1")
    assert invalid_badge is not None
    assert invalid_badge.property("visible") is False

    rank_four_badge = _quick_named(rows["seatPlayRow-0"], "finishRankBadge-0")
    assert rank_four_badge is not None
    assert rank_four_badge.property("visible") is True
    rank_four_text = rank_four_badge.findChild(QObject)
    assert rank_four_text is not None
    assert rank_four_text.property("text") == "末游"
    assert rank_four_text.property("color") != rank_four_badge.property("color")
    source = (Path(__file__).parents[2] / "src" / "guance" / "presentation"
              / "qml" / "SeatPlayRows.qml").read_text(encoding="utf-8")
    assert 'modelData.finishRank === 4 ? Theme.ink : "#17202A"' in source


def test_floating_menu_close_restores_main_and_reopens(ui) -> None:
    app, _engine, root, vm = ui
    floating = _child(root, "floatingAdviceWindow")
    _click(_child(root, "floatingButton"))
    app.processEvents()
    assert vm.floatingVisible is True
    assert floating.property("visible") is True

    # Native close remains equivalent to the fixed in-window close control.
    _click(_child(root, "floatingMenuButton"))
    assert root.findChild(QObject, "closeFloatingMenuItem") is None
    floating.close()
    app.processEvents()
    assert vm.floatingVisible is False
    assert floating.property("visible") is False
    assert root.property("visible") is True

    _click(_child(root, "floatingButton"))
    app.processEvents()
    assert vm.floatingVisible is True
    assert floating.property("visible") is True

def test_floating_menu_manual_seat_confirmation_is_visible_only_before_confirmation(ui) -> None:
    app, _engine, root, vm = ui
    vm.apply_table_state({
        "session_id": "s", "game_id": "manual-seat", "state_version": 1,
        "phase": "confirming_seat", "level": 5, "my_seat": -1,
        "seat_confirmed": False, "first_seat": 1, "current_seat": 1,
        "hand": [0x15], "remaining": [27, 27, 27, 27], "history": [],
    })
    app.processEvents()
    _click(_child(root, "floatingButton"))
    _click(_child(root, "floatingMenuButton"))
    menu = _child(root, "confirmSeatMenu")
    assert menu.property("visible") is True
    assert menu.property("enabled") is True
    assert _child(root, "confirmSeatSelfMenuItem").property("text") == "首家是我"
    assert _child(root, "confirmSeatLeftMenuItem").property("text") == "首家是左家"
    assert _child(root, "confirmSeatPartnerMenuItem").property("text") == "首家是对家"
    assert _child(root, "confirmSeatRightMenuItem").property("text") == "首家是右家"
    assert all(str(_child(root, name).property("text")).find("座位") < 0 for name in (
        "confirmSeatSelfMenuItem", "confirmSeatLeftMenuItem",
        "confirmSeatPartnerMenuItem", "confirmSeatRightMenuItem"))

    requested: list[str] = []
    vm.confirmSeatRequested.connect(requested.append)
    _click(_child(root, "confirmSeatRightMenuItem"))
    assert requested == ["right"]

    vm.apply_table_state({
        "session_id": "s", "game_id": "manual-seat", "state_version": 2,
        "phase": "active", "level": 5, "my_seat": 2,
        "seat_confirmed": True, "first_seat": 1, "current_seat": 2,
        "hand": [0x15], "remaining": [27, 27, 27, 27], "history": [],
    })
    app.processEvents()
    assert menu.property("visible") is False
    assert menu.property("enabled") is False


def test_phase6_settings_show_experimental_unavailable_metadata_without_win_rate(ui) -> None:
    app, _engine, root, vm = ui
    vm.apply_status({
        "model_state": "unavailable",
        "model_summary": "guandan_marvel_v2 / experimental / unavailable",
        "model_metadata": {
            "status": "unavailable", "provider": "guandan_marvel_v2",
            "backend": "guandan", "runtime": "torch-cpu",
            "runtime_version": "2.13.0+cpu",
            "model_version": "MARVEL-V2-v1.3-iter000100",
            "model_sha256": "4" * 64, "deployment_fingerprint": "3" * 64,
            "score_kind": "marvel_v2_policy_path_score",
            "classification": "evaluation_only",
            "formal_evaluation_status": "not_run", "champion_status": "not_established",
            "experimental": True, "production_ready": False,
            "strength_claim": False, "public_self_supported": False,
            "capabilities": {"next_token_policy": True},
        },
    })
    vm.navigate("settings")
    app.processEvents()
    assert "guandan_marvel_v2" in str(_child(root, "modelProviderField").property("text"))
    assert "实验性" in str(_child(root, "modelExperimentalField").property("text"))
    assert "生产就绪：否" in str(_child(root, "modelExperimentalField").property("text"))
    assert "evaluation_only" in str(_child(root, "modelExperimentalField").property("text"))
    score = str(_child(root, "modelScoreField").property("text"))
    assert "非胜率" in score and "胜率：" not in score
    assert "not_run" in str(_child(root, "modelEvaluationField").property("text"))
    assert "3" * 12 in str(_child(root, "modelDeploymentFingerprintField").property("text"))


def _catalog_entry(model_id: str) -> dict:
    return {"model_id": model_id, "directory": model_id, "provider": "fabledan",
            "backend": "numpy", "runtime_contract": "fabledan.numpy.v1",
            "classification": "legacy", "experimental": False,
            "production_ready": False, "strength_claim": False, "fingerprint": "aaaa" * 3}


def test_settings_catalog_lists_selects_and_reports_problems(ui) -> None:
    app, _engine, root, vm = ui
    vm.navigate("settings")
    app.processEvents()
    assert root.findChild(QQuickItem, "catalogList").property("visible") is False
    assert _child(root, "catalogEmptyField").property("visible") is False

    # Expand advanced catalog drawer to inspect empty/populated list items.
    _click(_child(root, "modelDetailsToggleButton"))
    app.processEvents()
    assert root.findChild(QQuickItem, "catalogList").property("visible") is False
    assert _child(root, "catalogEmptyField").property("visible") is True

    vm.set_catalog([_catalog_entry("fabledan-default")], [], "fabledan-default",
                   "catalog：fabledan-default")
    app.processEvents()
    catalog_list = root.findChild(QQuickItem, "catalogList")
    assert catalog_list.property("visible") is True
    assert _child(root, "catalogEmptyField").property("visible") is False
    select_button = _quick_named(catalog_list, "catalogSelectButton-fabledan-default")
    assert select_button is not None
    requested: list[str] = []
    vm.catalogModelRequested.connect(requested.append)
    _click(select_button)
    assert requested == ["fabledan-default"]
    assert "fabledan-default" in str(_child(root, "activeModelField").property("text"))

    refreshes: list[bool] = []
    vm.catalogRefreshRequested.connect(lambda: refreshes.append(True))
    _click(_child(root, "catalogRefreshButton"))
    assert refreshes == [True]

    vm.set_catalog([_catalog_entry("fabledan-default")],
                   [{"directory": "bad-bundle", "code": "MANIFEST_INVALID"}], "", "")
    app.processEvents()
    problems = _child(root, "catalogProblemsField")
    assert problems.property("visible") is True
    assert "MANIFEST_INVALID" in str(problems.property("text"))
    assert "1 个不可用条目" in str(problems.property("text"))


def test_card_counter_updates_in_place_without_recreating_tile_delegates(split_ui) -> None:
    app, _engine, root, vm = split_ui
    vm.apply_status({"phase": "ready", "running": True})
    table = _table_fixture(2)
    vm.apply_table_state(table)
    _settle(app, 40)

    counter = _child(root, "mainCardCounter")
    before_cells = [_quick_named(counter, f"cardCounterCell-{rank}") for rank in range(1, 16)]
    assert all(cell is not None for cell in before_cells)

    # Trigger both an observation update and a counter value update.
    vm.apply_observation(table)
    updated = dict(table)
    updated["state_version"] = 2
    updated["card_counter"] = [dict(row) for row in table["card_counter"]]
    updated["card_counter"][0]["remaining"] = 2
    updated["card_counter"][0]["unseen"] = 2
    updated["counter_unseen_total"] = 44
    vm.apply_table_state(updated)
    _settle(app, 40)

    after_cells = [_quick_named(counter, f"cardCounterCell-{rank}") for rank in range(1, 16)]
    assert after_cells == before_cells
    assert _quick_named(counter, "cardCounterValue-1").property("text") == "2"
    assert _child(counter, "cardCounterTotal").property("text") == "44"


def test_display_hand_updates_in_place_without_recreating_card_delegates_on_opponent_turns(split_ui) -> None:
    app, _engine, root, vm = split_ui
    vm.apply_status({"phase": "ready", "running": True})
    table = _table_fixture(2)
    table["hand"] = list(full_deck()[:12])
    vm.apply_table_state(table)
    _settle(app, 40)

    hand = _child(root, "displayHandFlow")
    before_cards = [_quick_named(hand, f"displayHandCard-{idx}") for idx in range(12)]
    assert all(card is not None for card in before_cards)

    hand_signals: list[bool] = []
    vm.handChanged.connect(lambda: hand_signals.append(True))

    # Opponent plays a card -> tableChanged fires, but our hand did not change!
    opponent_turn = dict(table)
    opponent_turn["state_version"] = 2
    opponent_turn["current_seat"] = 3
    opponent_turn["remaining"] = [12, 20, 20, 19]
    vm.apply_table_state(opponent_turn)
    vm.apply_observation(opponent_turn)
    _settle(app, 40)

    assert hand_signals == []
    after_cards = [_quick_named(hand, f"displayHandCard-{idx}") for idx in range(12)]
    assert after_cards == before_cards

    # Now our own hand shrinks by 2 cards -> remaining 10 delegates stay the same objects!
    played_turn = dict(opponent_turn)
    played_turn["state_version"] = 3
    played_turn["hand"] = list(table["hand"][2:])
    vm.apply_table_state(played_turn)
    _settle(app, 40)

    assert len(hand_signals) == 1
    shrunk_cards = [_quick_named(hand, f"displayHandCard-{idx}") for idx in range(10)]
    assert shrunk_cards == before_cards[:10]
    assert all(card.property("visible") is True for card in shrunk_cards)
    assert all(_quick_named(hand, f"displayHandCard-{idx}").property("visible") is False for idx in range(10, 12))


def test_assistant_page_shows_compact_summary_and_stats_page_shows_detailed_win_stats(split_ui) -> None:
    from guance.domain.win_stats import MatchRecord, build_win_stats_snapshot

    app, _engine, root, vm = split_ui
    root.resize(480, 620)
    rec = MatchRecord(
        session_id="s1", game_id="g1", recorded_at="2026-11-29T07:00:00+00:00",
        model_id="danks-v3-phase2-s1-u000150", model_version="v12-p2",
        level=2, won=True, grade_delta=3, tier="double_win",
        my_rank=1, partner_rank=2, autoplay_used=True,
    )
    snap = build_win_stats_snapshot([rec], [rec], current_model_id="danks-v3-phase2-s1-u000150")
    snap["by_level"] = [{"level": 2, "games": 1, "wins": 1, "win_rate_text": "100.0%"}]
    snap["telemetry"] = {
        "decisions": 5, "deferred": 1, "p50_ms": 110.0, "p95_ms": 210.0,
        "summary_text": "推理 4 次 (P50 110ms · P95 210ms) · 未出建议 1 次",
        "top_pauses": [],
    }
    vm.apply_win_stats(snap)
    vm.set_win_stats_export_feedback("已导出：win-stats.csv")
    _settle(app, 60)

    # Assistant page stays clean: compact 1-line summary + jump button only.
    mini_bar = _child(root, "winStatsMiniBar")
    assert mini_bar.isVisible()
    assert "1胜0负" in str(_quick_named(mini_bar, "winStatsQuickText").property("text"))
    _click(_quick_named(mini_bar, "winStatsDetailsButton"))
    _settle(app, 60)
    assert vm.page == "stats"

    # Dedicated StatsPage holds full detailed tiles, breakdown, telemetry, and action buttons.
    stats_page = _child(root, "statsPage")
    card = _quick_named(stats_page, "winStatsCard")
    assert card.isVisible()
    assert _quick_named(card, "winStatsSessionTileRate").property("text") == "100.0%"
    assert _quick_named(card, "winStatsTotalTileRate").property("text") == "100.0%"
    assert "双上 (+3)" in str(_quick_named(card, "winStatsLastResultText").property("text"))
    assert "P50 110ms" in str(_quick_named(card, "winStatsTelemetryText").property("text"))
    assert "已导出" in str(_quick_named(card, "winStatsExportFeedbackText").property("text"))
    assert _quick_named(card, "winStatsByLevelFlow").property("visible") is True

    reset_hits: list[bool] = []
    clear_hits: list[bool] = []
    export_hits: list[bool] = []
    vm.winStatsResetSessionRequested.connect(lambda: reset_hits.append(True))
    vm.winStatsClearAllRequested.connect(lambda: clear_hits.append(True))
    vm.winStatsExportRequested.connect(lambda: export_hits.append(True))
    _click(_quick_named(card, "winStatsExportButton"))
    _click(_quick_named(card, "winStatsResetSessionButton"))
    _click(_quick_named(card, "winStatsClearAllButton"))
    assert export_hits == [True]
    assert reset_hits == [True]
    assert clear_hits == [True]


def test_main_window_starts_compact_autofits_height_and_respects_manual_resize(split_ui) -> None:
    app, _engine, root, vm = split_ui
    _settle(app, 90)

    # Starts compact-yet-spacious (>= 380px idle floor, not squashed to 220px and not over-padded) in auto-fit mode.
    assert root.property("mainSizeMode") == "fit"
    assert int(root.width()) <= 520
    idle_height = int(root.height())
    assert 380 <= idle_height <= 430

    # Entering a live game with 27 cards auto-expands height cleanly to fit content.
    table = _table_fixture(5)
    table["hand"] = list(full_deck()[:27])
    vm.apply_status({"phase": "ready", "running": True})
    vm.apply_table_state(table)
    vm.apply_observation(table)
    _settle(app, 120)
    assert root.property("mainSizeMode") == "fit"
    assert int(root.height()) > idle_height
    assert _child(root, "assistantPage").property("tight") is False

    # Manual user resize switches to manual mode, emits save intent, and stays fixed.
    saved: list[dict] = []
    vm.mainLayoutSaveRequested.connect(lambda payload: saved.append(dict(payload)))
    root.resize(410, 490)
    _settle(app, 220)
    assert root.property("mainSizeMode") == "manual"
    assert int(root.width()) == 410 and int(root.height()) == 490
    assert saved and saved[-1]["sizeMode"] == "manual" and saved[-1]["width"] == 410

    # Re-enabling auto-fit returns to fit mode.
    QMetaObject.invokeMethod(root, "enableAutoFit", Qt.ConnectionType.DirectConnection)
    _settle(app, 100)
    assert root.property("mainSizeMode") == "fit"


def test_settings_model_dropdown_switches_models_and_shows_running_lock(ui) -> None:
    app, _engine, root, vm = ui
    vm.navigate("settings")
    app.processEvents()

    vm.set_catalog(
        [_catalog_entry("model-v1"), _catalog_entry("model-v2")],
        [],
        "model-v2",
        "默认最新：model-v2",
        catalog_directory="D:/project/guance/local_data/models/catalog",
        latest_model_id="model-v2",
        options=[
            {"model_id": "model-v2", "directory": "model-v2", "label": "model-v2（最新 · 2026-11-29）", "is_latest": True, "updated_date": "2026-11-29"},
            {"model_id": "model-v1", "directory": "model-v1", "label": "model-v1（2026-11-22）", "is_latest": False, "updated_date": "2026-11-22"},
        ],
    )
    _settle(app, 80)

    combo = _child(root, "modelSelectorCombo")
    assert combo.property("count") == 2
    assert combo.property("currentIndex") == 0
    assert combo.property("enabled") is True
    assert _child(root, "useLatestModelButton").property("visible") is False
    assert "local_data/models/catalog" in str(_child(root, "catalogDirectoryField").property("text"))
    assert _child(root, "modelTechDetails").property("visible") is False

    # Expanding technical details toggles visibility cleanly.
    _click(_child(root, "modelDetailsToggleButton"))
    app.processEvents()
    assert _child(root, "modelTechDetails").property("visible") is True

    # Activating another model in the dropdown emits catalogModelRequested.
    requested: list[str] = []
    vm.catalogModelRequested.connect(requested.append)
    combo.setProperty("currentIndex", 1)
    combo.activated.emit(1)
    app.processEvents()
    assert requested == ["model-v1"]

    # When an older model is active, the "默认最新" quick button becomes visible and selects latest.
    vm.set_catalog(
        [_catalog_entry("model-v1"), _catalog_entry("model-v2")],
        [],
        "model-v1",
        "catalog：model-v1",
        catalog_directory="D:/project/guance/local_data/models/catalog",
        latest_model_id="model-v2",
        options=[
            {"model_id": "model-v2", "directory": "model-v2", "label": "model-v2（最新 · 2026-11-29）", "is_latest": True, "updated_date": "2026-11-29"},
            {"model_id": "model-v1", "directory": "model-v1", "label": "model-v1（2026-11-22）", "is_latest": False, "updated_date": "2026-11-22"},
        ],
    )
    _settle(app, 80)
    assert combo.property("currentIndex") == 1
    use_latest = _child(root, "useLatestModelButton")
    assert use_latest.property("visible") is True
    _click(use_latest)
    app.processEvents()
    assert requested == ["model-v1", "model-v2"]

    # Open catalog directory button emits openCatalogDirectoryRequested.
    opened: list[bool] = []
    vm.openCatalogDirectoryRequested.connect(lambda: opened.append(True))
    _click(_child(root, "openCatalogDirButton"))
    app.processEvents()
    assert opened == [True]

    # While running, the dropdown locks cleanly and surfaces the explicit hint.
    vm.apply_status({"phase": "waiting", "running": True})
    app.processEvents()
    assert combo.property("enabled") is False
    assert _child(root, "modelSwitchLockedHint").property("visible") is True


def test_theme_toggle_and_settings_theme_buttons_emit_save_request(ui) -> None:
    app, _engine, root, vm = ui
    saved: list[str] = []
    vm.themeSaveRequested.connect(saved.append)

    assert vm.themeMode == "dark"
    _click(_child(root, "themeQuickToggleButton"))
    app.processEvents()
    assert vm.themeMode == "light"
    assert saved == ["light"]

    vm.navigate("settings")
    app.processEvents()
    selector = _child(root, "themeModeSelector")
    _click(_quick_named(selector, "themeSystemOption"))
    app.processEvents()
    assert vm.themeMode == "system"
    assert saved == ["light", "system"]

    _click(_quick_named(selector, "themeDarkOption"))
    app.processEvents()
    assert vm.themeMode == "dark"
    assert saved == ["light", "system", "dark"]


def test_stats_visual_cards_and_assistant_history_drawer_render_cleanly(ui) -> None:
    app, _engine, root, vm = ui
    root.resize(620, 820)
    _settle(app, 60)

    table = _table_fixture(5)
    vm.apply_status({"phase": "ready", "running": True})
    vm.apply_table_state(table)
    vm.apply_observation(table)
    vm.apply_advice({
        **table,
        "status": "ready",
        "elapsed_ms": 42,
        "candidates": [
            {"kind": "pair", "cards": [5, 18], "claims": [5, 5], "score": 1.25},
            {"kind": "pass", "cards": [], "score": -0.3},
        ],
    })
    _settle(app, 60)

    page = _child(root, "assistantPage")
    drawer = _child(root, "handHistoryDrawer")
    assert drawer.isVisible()
    assert page.property("historyExpanded") is False
    page.setProperty("historyExpanded", True)
    _settle(app, 40)
    assert page.property("historyExpanded") is True

    vm.apply_win_stats({
        "session": {"games": 8, "wins": 6, "losses": 2, "draws": 0, "win_rate": 75.0, "win_rate_text": "75.0%", "grade_sum_text": "+10", "mean_grade_text": "+1.25", "streak_label": "3连胜"},
        "current_model_id": "guance-v3",
        "current_model": {"games": 24, "wins": 17, "losses": 7, "draws": 0, "win_rate": 70.8, "win_rate_text": "70.8%", "grade_sum_text": "+22", "mean_grade_text": "+0.92"},
        "total": {"games": 32, "wins": 21, "losses": 11, "draws": 0, "win_rate": 65.6, "win_rate_text": "65.6%", "grade_sum_text": "+26", "mean_grade_text": "+0.81", "autoplay_games": 18, "double_wins": 7, "single_wins": 9, "regular_wins": 5, "regular_losses": 3, "single_losses": 5, "double_losses": 3},
        "last_result": "上一局：双下胜 (+3级)",
        "trend": [
            {"index": i + 1, "cum_grade": i * 2 - (i // 3) * 3, "grade_delta": 2 if i % 3 != 0 else -1, "outcome": "win" if i % 3 != 0 else "loss", "tier": "double_win" if i % 3 != 0 else "single_loss"}
            for i in range(12)
        ],
        "recent_matches": [
            {"match_id": "m1", "time_text": "12-01 22:15", "outcome": "win", "tier": "double_win", "rank_text": "头游", "grade_delta": 3, "grade_delta_text": "+3", "level": 5, "duration_text": "4m12s", "play_mode": "autoplay", "autoplay_pauses": 0, "model_id": "guance-v3"},
            {"match_id": "m2", "time_text": "12-01 22:08", "outcome": "loss", "tier": "single_loss", "rank_text": "三游", "grade_delta": -2, "grade_delta_text": "-2", "level": 5, "duration_text": "3m45s", "play_mode": "assisted", "autoplay_pauses": 1, "model_id": "guance-v3"},
        ],
        "mode_comparison": {
            "autoplay": {"games": 18, "wins": 12, "win_rate": 66.7, "win_rate_text": "66.7%", "mean_grade_text": "+0.94"},
            "assisted": {"games": 14, "wins": 9, "win_rate": 64.3, "win_rate_text": "64.3%", "mean_grade_text": "+0.64"},
        },
        "combo_distribution": [
            {"kind": "单张", "count": 48, "ratio": 0.38},
            {"kind": "对子", "count": 32, "ratio": 0.25},
            {"kind": "炸弹", "count": 12, "ratio": 0.095},
        ],
        "by_level": [
            {"level": 2, "games": 6, "wins": 4, "win_rate": 66.7, "win_rate_text": "66.7%", "mean_grade_text": "+0.50"},
            {"level": 5, "games": 10, "wins": 7, "win_rate": 70.0, "win_rate_text": "70.0%", "mean_grade_text": "+1.10"},
        ],
        "by_model": [
            {"model_id": "guance-v3", "games": 24, "wins": 17, "win_rate": 70.8, "win_rate_text": "70.8%", "mean_grade_text": "+0.92"},
        ],
        "telemetry": {
            "total_turns": 240, "my_turns": 120, "avg_inference_ms": 38.4, "p95_inference_ms": 72.0,
            "autoplay_turns": 84, "autoplay_completed": 80, "autoplay_paused": 4,
            "pass_rate": 28.0, "top_pauses": [{"reason": "hand_mismatch", "count": 2}],
        },
        "storage_error": "",
    })
    vm.navigate("stats")
    _settle(app, 80)
    assert _child(root, "statsPage").isVisible()
    assert _child(root, "winStatsCard").isVisible()
    assert _child(root, "winStatsTrendChart").isVisible()


def test_recoverable_game_paused_surfaces_amber_banner_and_floating_hud_alert(ui) -> None:
    app, _engine, root, vm = ui
    vm.apply_status({"running": True, "connected": True, "phase": "ready"})
    vm.apply_table_state({
        "session_id": "s1", "game_id": "game-0037", "state_version": 28,
        "phase": "active", "level": 11, "my_seat": 1, "first_seat": 2,
        "current_seat": 1, "seat_confirmed": True, "hand": [0x31, 0x32],
        "remaining": [25, 16, 12, 26], "history": [],
    })
    vm.set_floating(True)
    _settle(app, 60)

    floating_win = _child(root, "floatingAdviceWindow")
    floating_badge = _child(floating_win, "floatingStatusBadge")
    assert floating_badge.property("text") == "对局中"
    assert _child(root, "statusErrorBanner").property("visible") is False
    assert _child(floating_win, "floatingErrorBanner").property("visible") is False

    # Recoverable mid-game sync failure must clear stale board and surface prominent warning banners.
    vm.apply_status({
        "phase": "game_paused",
        "tone": "warning",
        "error_message": "protocol frame rejected",
        "error_code": "protocol_rejected",
        "game_id": "game-0037",
        "diagnostics": {
            "primary_error": "protocol_rejected",
            "protocol_detail": "cmd=3005 shape=4:0",
        },
    })
    _settle(app, 60)

    assert vm.phase == "game_paused"
    assert vm.statusTone == "warning"
    assert vm.boardAvailable is False
    assert vm.myTurn is False
    assert vm.statusLabel == "同步异常"
    assert "本局协议数据未通过校验" in vm.lastError

    banner = _child(root, "statusErrorBanner")
    banner_txt = _child(root, "statusErrorText")
    guide = _child(root, "waitingConnectionGuide")
    assert banner.property("visible") is True
    assert "本局协议数据未通过校验" in str(banner_txt.property("text"))
    assert guide.property("visible") is False

    assert floating_badge.property("text") == "同步异常"
    assert floating_badge.property("tone") == "warning"
    float_banner = _child(floating_win, "floatingErrorBanner")
    float_txt = _child(floating_win, "floatingErrorText")
    assert float_banner.property("visible") is True
    assert "本局协议数据未通过校验" in str(float_txt.property("text"))

    # Next fresh deal clears error banners cleanly.
    vm.apply_table_state({
        "session_id": "s1", "game_id": "game-0038", "state_version": 1,
        "phase": "waiting_start", "level": 2, "my_seat": -1, "first_seat": -1,
        "current_seat": -1, "seat_confirmed": False, "hand": [0x31],
        "remaining": [27, 27, 27, 27], "history": [],
    })
    vm.apply_status({
        "phase": "waiting_start", "running": True, "connected": True,
        "error_message": "", "error_code": "",
    })
    _settle(app, 60)
    assert banner.property("visible") is False
    assert float_banner.property("visible") is False
    assert vm.lastError == ""


def test_single_row_overlapped_hand_combat_counter_and_zero_scroll_layout(split_ui) -> None:
    app, _engine, root, vm = split_ui
    root.resize(560, 680)
    vm.apply_status({"phase": "ready", "running": True})
    table = _table_fixture(6)
    table["hand"] = list(full_deck()[:27])
    table["card_counter"][0]["remaining"] = 0
    table["card_counter"][0]["unseen"] = 0
    vm.apply_table_state(table)
    vm.apply_observation(table)
    vm.apply_advice({
        **table,
        "status": "ready",
        "elapsed_ms": 35,
        "candidates": [
            {"kind": "play", "cards": table["hand"][i:i + 5]} for i in range(5)
        ],
    })
    _settle(app, 120)

    # 1. Zero-scroll viewport: mouse wheel / drag disabled & full 27-card Top-5 fits in 680px.
    viewport = _child(root, "assistantGameViewport")
    assert viewport.property("interactive") is False
    base_content_h = float(viewport.property("contentHeight"))
    assert base_content_h <= float(viewport.height()) + 1

    # Expanding trick history uses a floating Popup instead of stretching page contentHeight.
    page = _child(root, "assistantPage")
    page.setProperty("historyExpanded", True)
    _settle(app, 50)
    assert float(viewport.property("contentHeight")) == base_content_h
    page.setProperty("historyExpanded", False)

    # 2. Guandan-strength-order CardCounter (大王 -> 小王 -> 级牌(5) -> A -> K ... -> 2) in 1 row of 15 columns.
    counter = _child(root, "mainCardCounter")
    grid = _child(counter, "cardCounterGrid")
    assert grid.property("columns") == 15
    cells = [item for item in grid.childItems() if item.objectName().startswith("cardCounterCell-")]
    cells_sorted = sorted(cells, key=lambda c: (round(c.y()), round(c.x())))
    labels = [str(_quick_named(cell, f"cardCounterRank-{cell.objectName().split('-')[1]}").property("text")) for cell in cells_sorted]
    assert labels == ["大王", "小王", "5", "A", "K", "Q", "J", "10", "9", "8", "7", "6", "4", "3", "2"]
    zero_cell = _quick_named(counter, "cardCounterCell-1")
    live_cell = _quick_named(counter, "cardCounterCell-5")
    assert float(zero_cell.property("opacity")) < 0.5
    assert float(live_cell.property("opacity")) == 1.0

    # Verify level promotion updates dynamically when the level card changes (e.g. 打 2 / 打 A).
    for next_lvl, expected_labels in (
        (2, ["大王", "小王", "2", "A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3"]),
        (1, ["大王", "小王", "A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2"]),
    ):
        lvl_table = _table_fixture(6)
        lvl_table["level"] = next_lvl
        lvl_table["card_counter"] = [
            {**row, "is_level": row["rank"] == next_lvl}
            for row in lvl_table["card_counter"]
        ]
        vm.apply_table_state(lvl_table)
        _settle(app, 60)
        dyn_cells = sorted(
            [item for item in grid.childItems() if item.objectName().startswith("cardCounterCell-")],
            key=lambda c: (round(c.y()), round(c.x())),
        )
        dyn_labels = [str(_quick_named(cell, f"cardCounterRank-{cell.objectName().split('-')[1]}").property("text")) for cell in dyn_cells]
        assert dyn_labels == expected_labels

    # Restore level-6 fixture for the hand-strip assertions below.
    vm.apply_table_state(table)
    vm.apply_observation(table)
    vm.apply_advice({
        **table,
        "status": "ready",
        "elapsed_ms": 35,
        "candidates": [
            {"kind": "play", "cards": table["hand"][i:i + 5]} for i in range(5)
        ],
    })
    _settle(app, 120)

    # 3. Tencent Daguandan single-row overlapped hand strip: all 27 cards on 1 line, highlighted pop up.
    hand = _child(root, "displayHandFlow")
    cards = [_quick_named(hand, f"displayHandCard-{i}") for i in range(27)]
    assert all(c is not None and c.isVisible() for c in cards)
    xs = [float(c.x()) for c in cards]
    assert xs == sorted(xs) and len(set(xs)) == 27
    highlighted = [c for c in cards if bool(c.property("highlighted"))]
    normal = [c for c in cards if not bool(c.property("highlighted"))]
    assert len(highlighted) == 5 and len(normal) == 22
    assert len({round(float(c.y())) for c in normal}) == 1
    assert all(float(h.y()) < float(normal[0].y()) for h in highlighted)
    for idx, card in enumerate(cards):
        rank = _quick_named(card, "cardRank")
        suit = _quick_named(card, "cardSuit")
        exposed = float(cards[idx + 1].x() - card.x()) if idx < 26 else float(card.width())
        assert rank.x() + rank.width() <= exposed + 1.5
        assert suit.x() + suit.width() <= exposed + 1.5


def test_qml_exit_teardown_produces_zero_null_viewmodel_typeerrors() -> None:
    """Destroying QML via _destroy_qml_engine before viewModel dies must emit zero
    null-property TypeErrors and zero QObject::disconnect nullptr warnings."""
    import gc
    import shiboken6
    from PySide6.QtCore import qInstallMessageHandler
    from guance.bootstrap import _destroy_qml_engine

    app = QApplication.instance() or QApplication([])
    gc.collect()
    app.processEvents()
    msgs: list[str] = []
    previous = qInstallMessageHandler(lambda _t, _c, m: msgs.append(str(m)))
    try:
        vm = GuanceViewModel()
        engine = create_ui(app, vm)
        _settle(app, 60)
        _destroy_qml_engine(app, engine)
        del engine
        gc.collect()
        shiboken6.delete(vm)
    finally:
        qInstallMessageHandler(previous)

    bad = [m for m in msgs if "TypeError" in m or "QObject::disconnect" in m]
    assert bad == [], f"Unexpected QML teardown warnings: {bad[:5]}"


def test_stats_page_renders_room_filter_room_cards_and_beans_summary(split_ui) -> None:
    from PySide6.QtCore import QPointF
    from guance.domain.win_stats import MatchRecord, build_win_stats_snapshot

    app, _engine, root, vm = split_ui
    root.resize(560, 820)
    rec = MatchRecord(
        session_id="s1", game_id="g1", recorded_at="2026-12-06T07:00:00+00:00",
        model_id="hco-50", model_version="v3",
        level=5, won=False, grade_delta=-2, tier="single_loss",
        my_rank=3, partner_rank=2, autoplay_used=True,
    )
    snap = build_win_stats_snapshot([rec], [rec], current_model_id="hco-50")
    snap["active_room_filter"] = ""
    snap["active_room_label"] = "全部场次"
    snap["room_options"] = [
        {"key": "", "label": "全部场次", "short_label": "全部", "games": 604, "active": True},
        {"key": "classic_entry", "label": "经典初级场", "short_label": "初级", "games": 512, "active": False},
        {"key": "classic_middle", "label": "经典中级场", "short_label": "中级", "games": 92, "active": False},
    ]
    snap["by_room"] = [
        {
            "room_tag": "classic_entry", "room_label": "经典初级场", "room_short_label": "初级",
            "games": 512, "wins": 270, "losses": 242, "win_rate_text": "52.7%",
            "grade_sum": 57, "grade_sum_text": "+57", "beans_tracked_games": 512,
            "beans_net": -46823, "beans_net_text": "-46,823", "beans_compact_text": "-4.68w",
            "table_double_games": 277, "hosted_games": 1, "is_active": False,
        },
        {
            "room_tag": "classic_middle", "room_label": "经典中级场", "room_short_label": "中级",
            "games": 92, "wins": 44, "losses": 48, "win_rate_text": "47.8%",
            "grade_sum": -5, "grade_sum_text": "-5", "beans_tracked_games": 92,
            "beans_net": -181815, "beans_net_text": "-181,815", "beans_compact_text": "-18.18w",
            "table_double_games": 57, "hosted_games": 0, "is_active": False,
        },
    ]
    snap["beans_summary"] = {
        "tracked_games": 604, "beans_gross": -122238, "beans_net": -228638,
        "beans_net_text": "-228,638", "beans_compact_text": "-22.86w",
        "summary_text": "净豆 -228,638（604局 · 毛 -122,238 · 票 106,400） ｜ 桌加倍 334 局（含4× 51 局）",
    }
    snap["recent_matches"] = [{
        "game_id": "g1", "level": 5, "won": False, "grade_delta": -2,
        "tier": "single_loss", "label": "单下", "short_label": "单下",
        "rank_text": "3/2", "model_id": "hco-50",
        "room_tag": "classic_middle", "room_short_label": "中级",
        "net_bean_delta": -16600, "net_bean_compact": "-1.66w",
        "any_hosted": True, "autoplay_used": True,
        "doubled": False, "double_decision": "", "duration_text": "2分15秒", "time_text": "12-06 16:35",
    }]
    vm.apply_win_stats(snap)
    vm.navigate("stats")
    _settle(app, 80)

    stats_page = _child(root, "statsPage")
    filter_row = _quick_named(stats_page, "winStatsRoomFilterRow")
    assert filter_row is not None and filter_row.isVisible()
    mid_pill = _quick_named(stats_page, "winStatsRoomFilterPill_classic_middle")
    assert mid_pill is not None and mid_pill.isVisible()
    room_section = _quick_named(stats_page, "winStatsByRoomSection")
    assert room_section is not None and room_section.isVisible()
    mid_card = _quick_named(stats_page, "winStatsRoomCard_classic_middle")
    assert mid_card is not None and mid_card.isVisible()
    beans_txt = _quick_named(stats_page, "winStatsBeansSummaryText")
    assert beans_txt is not None and beans_txt.isVisible()
    assert "-228,638" in str(beans_txt.property("text"))

    selected_rooms: list[str] = []
    vm.winStatsRoomFilterRequested.connect(selected_rooms.append)
    center = mid_pill.mapToScene(QPointF(mid_pill.width() / 2, mid_pill.height() / 2)).toPoint()
    QTest.mouseClick(root, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, center)
    _settle(app, 50)
    assert selected_rooms == ["classic_middle"]


def test_settings_data_transfer_card_buttons_rename_and_import_dialog(ui) -> None:
    app, _engine, root, vm = ui
    vm.apply_data_transfer({
        "available": True,
        "busy": False,
        "device_id": "a1b2c3d4e5f60718293a4b5c6d7e8f90",
        "short_id": "a1b2c3d4",
        "device_name": "书房主力机",
        "local_matches": 14,
        "imported_matches": 22,
        "remote_devices": 2,
        "local_captures": 4,
        "imported_captures": 6,
        "local_replays": 12,
        "imported_replays": 18,
        "local_incidents": 3,
        "local_hand_cases": 2,
        "training_episodes": 11,
        "feedback": "增量导出完成：bundle.zip",
        "feedback_tone": "success",
    })
    vm.navigate("settings")
    app.processEvents()

    card = _child(root, "dataTransferCard")
    assert card is not None and card.property("visible") is True
    counts_txt = str(_child(root, "dataTransferCountsText").property("text"))
    assert "本机 14 局" in counts_txt
    assert "牌谱 12 份" in counts_txt
    assert "已导入 22 局" in counts_txt
    assert "牌谱 18 份" in counts_txt
    assert "2 台设备" in counts_txt
    feedback_txt = str(_child(root, "dataTransferFeedbackText").property("text"))
    assert "增量导出完成" in feedback_txt

    inc_check = _child(root, "exportIncludeIncidentsCheck")
    hc_check = _child(root, "exportIncludeHandCasesCheck")
    assert inc_check is not None and inc_check.property("checked") is False
    assert hc_check is not None and hc_check.property("checked") is False

    # Export incremental + full + opt-in options + open dir signals
    exports: list[bool] = []
    export_opts: list[tuple[bool, bool, bool]] = []
    opened: list[bool] = []
    renames: list[str] = []
    imports: list[list[str]] = []
    vm.dataExportRequested.connect(exports.append)
    vm.dataExportOptionsRequested.connect(lambda a, b, c: export_opts.append((a, b, c)))
    vm.openExportsDirRequested.connect(lambda: opened.append(True))
    vm.deviceNameChangeRequested.connect(renames.append)
    vm.dataImportRequested.connect(imports.append)

    _click(_child(root, "exportDataIncrementalButton"))
    inc_check.setProperty("checked", True)
    hc_check.setProperty("checked", True)
    app.processEvents()
    _click(_child(root, "exportDataFullButton"))
    _click(_child(root, "openExportsDirButton"))
    assert exports == [True, False]
    assert export_opts == [(True, False, False), (False, True, True)]
    assert opened == [True]

    # Rename device
    name_input = _child(root, "deviceNameInput")
    assert str(name_input.property("text")) == "书房主力机"
    name_input.setProperty("text", "客厅收集机")
    app.processEvents()
    _click(_child(root, "saveDeviceNameButton"))
    assert renames == ["客厅收集机"]

    # Multi-file import dialog accepts file:/// URLs and emits local paths
    dialog = root.findChild(QObject, "importDataDialog")
    assert dialog is not None
    dialog.setProperty("files", ["file:///D:/tmp/a.zip", "file:///D:/tmp/b.zip"])
    dialog.accepted.emit()
    app.processEvents()
    assert len(imports) == 1
    assert len(imports[0]) == 2
    assert imports[0][0].endswith("a.zip") and imports[0][1].endswith("b.zip")


def test_stats_page_device_filter_pills_and_imported_badge(split_ui) -> None:
    from PySide6.QtCore import QPointF
    from guance.domain.win_stats import MatchRecord, build_win_stats_snapshot

    app, _engine, root, vm = split_ui
    root.resize(560, 820)
    rec = MatchRecord(
        session_id="desktop-sub1", game_id="g1", recorded_at="2026-12-07T07:00:00+00:00",
        model_id="danks_v3", model_version="v3",
        level=2, won=True, grade_delta=3, tier="double_win",
        my_rank=1, partner_rank=2, autoplay_used=True,
    )
    snap = build_win_stats_snapshot([rec], [rec], current_model_id="danks_v3")
    snap["active_device_filter"] = "local"
    snap["active_device_label"] = "仅本机"
    snap["imported_total_games"] = 25
    snap["device_options"] = [
        {"key": "local", "label": "仅本机", "games": 10, "active": True},
        {"key": "all", "label": "全部设备", "games": 35, "active": False},
        {"key": "deadbeef01", "label": "笔记本A", "games": 25, "active": False},
    ]
    snap["recent_matches"] = [{
        "game_id": "g1", "level": 2, "won": True, "grade_delta": 3,
        "tier": "double_win", "label": "双上", "short_label": "双上",
        "rank_text": "1/2", "model_id": "danks_v3",
        "room_tag": "classic_entry", "room_short_label": "初级",
        "net_bean_delta": 4500, "net_bean_compact": "+4500",
        "any_hosted": False, "autoplay_used": True,
        "doubled": False, "double_decision": "", "duration_text": "1分50秒", "time_text": "12-07 14:10",
        "device_id": "deadbeef01", "device_name": "笔记本A", "is_imported": True,
    }]
    vm.apply_win_stats(snap)
    vm.navigate("stats")
    _settle(app, 80)

    stats_page = _child(root, "statsPage")
    dev_row = _quick_named(stats_page, "winStatsDeviceFilterRow")
    assert dev_row is not None and dev_row.isVisible()
    all_pill = _quick_named(stats_page, "winStatsDeviceFilterPill_all")
    assert all_pill is not None and all_pill.isVisible()
    badge = _quick_named(stats_page, "matchImportedDeviceBadge")
    assert badge is not None and badge.isVisible()

    selected_devices: list[str] = []
    vm.winStatsDeviceFilterRequested.connect(selected_devices.append)
    center = all_pill.mapToScene(QPointF(all_pill.width() / 2, all_pill.height() / 2)).toPoint()
    QTest.mouseClick(root, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, center)
    _settle(app, 50)
    assert selected_devices == ["all"]


def test_settings_peer_sync_card_hidden_when_unconfigured_and_pings_when_connected(split_ui) -> None:
    app, _engine, root, vm = split_ui
    vm.navigate("settings")
    _settle(app, 60)

    settings_page = _child(root, "settingsPage")
    card = _quick_named(settings_page, "peerSyncCard")
    assert card is not None
    assert card.property("visible") is False

    pings: list[bool] = []
    vm.peerSyncPingRequested.connect(lambda: pings.append(True))

    vm.apply_peer_sync({
        "configured": True,
        "enabled": True,
        "state": "connected",
        "self_short_id": "aaaa1111",
        "peer_short_id": "bbbb2222",
        "peer_device_name": "PC-Beta",
        "room_id": "0123456789abcdef",
        "last_rtt_ms": 34.0,
        "status_text": "队友在线：PC-Beta · 34 ms",
        "tone": "success",
    })
    _settle(app, 60)
    assert card.property("visible") is True
    status_txt = _quick_named(settings_page, "peerSyncStatusText")
    assert status_txt is not None and "PC-Beta" in str(status_txt.property("text"))
    ping_btn = _quick_named(settings_page, "peerSyncPingButton")
    assert ping_btn is not None and ping_btn.property("enabled") is True
    vm.request_peer_sync_ping()
    assert pings == [True]


def test_enlarged_primary_recommendation_partner_hand_strip_and_peer_sync_badge(split_ui) -> None:
    app, _engine, root, vm = split_ui
    root.resize(560, 820)
    vm.apply_status({"phase": "ready", "running": True})
    table = _table_fixture(6)
    deck = full_deck()
    table["hand"] = list(deck[:27])
    partner_cards = list(deck[54:69])  # 15 teammate cards
    vm.apply_table_state(table)
    vm.apply_observation(table)
    vm.apply_advice({
        **table,
        "status": "ready",
        "elapsed_ms": 42,
        "candidates": [
            {"kind": "full_house", "cards": table["hand"][:5]},
            {"kind": "single", "cards": table["hand"][:1]},
        ],
    })
    _settle(app, 100)

    assistant_page = _child(root, "assistantPage")
    # 1. Primary recommendation cards are enlarged (>= 48px wide, >= 64px tall on tall desktop HUD).
    rec_flow = _quick_named(assistant_page, "currentRecommendationFlow")
    assert rec_flow is not None
    rec_cards = [item for item in rec_flow.childItems() if "CardFace" in item.metaObject().className()]
    assert len(rec_cards) == 5
    assert all(card.width() >= 48 and card.height() >= 64 for card in rec_cards)

    # 2. Partner hand panel is hidden by default (solo mode), then renders sorted cards when synced.
    partner_panel = _quick_named(assistant_page, "partnerHandPanel")
    assert partner_panel is not None
    assert partner_panel.property("visible") is False
    vm.apply_partner_hand({
        "visible": True,
        "synced": True,
        "cards": partner_cards,
        "level": 6,
        "count": len(partner_cards),
        "status": "synced",
        "status_text": "实时同步",
        "seat_label": "对家",
    })
    _settle(app, 90)
    assert partner_panel.property("visible") is True
    partner_flow = _quick_named(assistant_page, "partnerHandFlow")
    assert partner_flow is not None
    visible_partner_cards = [
        item for item in partner_flow.childItems()
        if "CardFace" in item.metaObject().className() and item.property("visible") is True
    ]
    assert len(visible_partner_cards) == len(partner_cards)

    # 3. Assistant HUD live PeerSync status badge displays connected RTT.
    vm.apply_peer_sync({
        "configured": True,
        "enabled": True,
        "state": "connected",
        "last_rtt_ms": 47.0,
        "status_text": "队友在线 · 47 ms",
        "tone": "success",
    })
    _settle(app, 70)
    sync_badge = _quick_named(assistant_page, "assistantPeerSyncBadge")
    sync_text = _quick_named(assistant_page, "assistantPeerSyncText")
    assert sync_badge is not None and sync_badge.property("visible") is True
    assert sync_text is not None and "47ms" in str(sync_text.property("text"))

    # 4. Floating HUD also shows enlarged primary cards and synced partner hand strip.
    _click(_child(root, "floatingButton"))
    _settle(app, 120)
    floating = _child(root, "floatingAdviceWindow")
    float_rec = _quick_named(floating.contentItem(), "floatingRecommendationFlow")
    assert float_rec is not None
    float_cards = [item for item in float_rec.childItems() if "CardFace" in item.metaObject().className()]
    assert len(float_cards) == 5
    assert all(card.width() >= 40 and card.height() >= 54 for card in float_cards)
    float_partner = _quick_named(floating.contentItem(), "floatingPartnerHandPanel")
    assert float_partner is not None and float_partner.property("visible") is True


def test_main_window_always_on_top_pin_and_non_overlapping_snap_beside_game(split_ui) -> None:
    from guance.infrastructure.windows.window_layering import compute_non_overlapping_snap_rect

    # Pure geometry checks across right, left, bottom, and full-screen refusal.
    right = compute_non_overlapping_snap_rect(
        (100, 60, 1050, 640), (0, 0, 1920, 1040), desired_width=540, desired_height=720
    )
    assert right["ok"] is True and right["side"] == "right" and right["x"] >= 1056
    left = compute_non_overlapping_snap_rect(
        (900, 60, 1880, 640), (0, 0, 1920, 1040), desired_width=540, desired_height=720
    )
    assert left["ok"] is True and left["side"] == "left" and left["x"] + left["width"] <= 894
    bottom = compute_non_overlapping_snap_rect(
        (100, 20, 1820, 560), (0, 0, 1920, 1040), desired_width=540, desired_height=360
    )
    assert bottom["ok"] is True and bottom["side"] == "bottom" and bottom["y"] >= 566
    refused = compute_non_overlapping_snap_rect(
        (0, 0, 1920, 1040), (0, 0, 1920, 1040), desired_width=540, desired_height=720
    )
    assert refused["ok"] is False and refused["reason"] == "no_non_overlapping_space"

    # QML Main.qml pin button + snapBesideGame wiring.
    app, _engine, root, vm = split_ui
    topmost_calls: list[tuple[int, bool]] = []
    saved_pins: list[bool] = []
    vm.alwaysOnTopSaveRequested.connect(saved_pins.append)
    vm.attach_window_layering(
        topmost_fn=lambda hwnd, flag: topmost_calls.append((hwnd, flag)) or True,
        game_window_info_fn=lambda: {"hwnd": 777, "rect": (40, 40, 740, 500), "monitor_rect": (0, 0, 1920, 1080)},
    )
    pin_btn = _child(root, "alwaysOnTopButton")
    assert pin_btn.property("visible") is True
    assert vm.alwaysOnTop is False

    _click(pin_btn)
    _settle(app, 80)
    assert vm.alwaysOnTop is True
    assert saved_pins == [True]
    assert any(flag is True for _h, flag in topmost_calls)

    root.snapBesideGame()
    _settle(app, 80)
    assert root.property("snapToastError") is False
    assert "无遮挡" in str(root.property("snapToastText"))


def test_peer_sync_badge_stays_visible_in_tight_mode_conflict_banner_and_settings_room_selector(split_ui) -> None:
    app, _engine, root, vm = split_ui
    room_requests: list[str] = []
    vm.peerSyncRoomRequested.connect(room_requests.append)

    # 1. Short manual window (600x298): while idle (!boardAvailable), tight stays False;
    #    once a live board is active, tight=True STILL shows PeerSync status badge with room label.
    root.setProperty("mainSizeMode", "manual")
    root.resize(600, 298)
    vm.apply_peer_sync({
        "configured": True,
        "enabled": True,
        "state": "connected",
        "room_choice": "1",
        "room_label": "1房",
        "room_id": "6c2e76aa02735671",
        "self_short_id": "aaaa1111",
        "peer_short_id": "bbbb2222",
        "peer_device_name": "PC-Beta",
        "online_peer_count": 1,
        "status_text": "队友在线：PC-Beta",
        "tone": "success",
    })
    _settle(app, 60)

    assistant_page = _child(root, "assistantPage")
    assert assistant_page.property("tight") is False
    vm.apply_status({"phase": "ready", "running": True})
    vm.apply_table_state(_table_fixture(2))
    _settle(app, 80)
    assert assistant_page.property("tight") is True
    sync_badge = _quick_named(assistant_page, "assistantPeerSyncBadge")
    sync_text = _quick_named(assistant_page, "assistantPeerSyncText")
    conflict_banner = _quick_named(assistant_page, "peerSyncConflictBanner")
    assert sync_badge is not None and sync_badge.property("visible") is True
    assert sync_text is not None and "1房" in str(sync_text.property("text"))
    assert conflict_banner is not None and conflict_banner.property("visible") is False

    # 2. >=3 PCs conflict automatically expands the in-window guidance banner with quick room buttons.
    root.resize(560, 760)
    vm.apply_peer_sync({
        "configured": True,
        "enabled": True,
        "state": "conflict",
        "room_choice": "1",
        "room_label": "1房",
        "room_id": "6c2e76aa02735671",
        "online_peer_count": 3,
        "active_peers": [
            {"device_name": "PC-B", "short_id": "bbbb2222"},
            {"device_name": "PC-C", "short_id": "cccc3333"},
            {"device_name": "PC-D", "short_id": "dddd4444"},
        ],
        "status_text": "检测到 4 台设备同时在线（超出 2 台上限，已暂停联控）",
        "tone": "warning",
    })
    _settle(app, 100)
    assert conflict_banner.property("visible") is True
    assert "超员" in str(sync_text.property("text"))
    conflict_txt = _quick_named(assistant_page, "peerSyncConflictText")
    assert conflict_txt is not None and "PC-B" in str(conflict_txt.property("text"))

    room2_btn = _quick_named(assistant_page, "conflictRoomBtn_2")
    assert room2_btn is not None and room2_btn.property("enabled") is True
    _click(room2_btn)
    _settle(app, 60)
    assert room_requests == ["2"]

    # Conflict clears -> banner auto-hides and badge updates to 2房.
    vm.apply_peer_sync({
        "configured": True,
        "enabled": True,
        "state": "connected",
        "room_choice": "2",
        "room_label": "2房",
        "room_id": "fedcba9876543210",
        "online_peer_count": 1,
        "active_peers": [{"device_name": "PC-D", "short_id": "dddd4444"}],
        "status_text": "队友在线：PC-D",
        "tone": "success",
    })
    _settle(app, 80)
    assert conflict_banner.property("visible") is False
    assert "2房" in str(sync_text.property("text"))

    # 3. Settings page peerSyncCard supports quick room switch, solo 'off', and custom room input.
    vm.navigate("settings")
    _settle(app, 80)
    settings_page = _child(root, "settingsPage")
    off_btn = _quick_named(settings_page, "peerSyncRoomBtn_off")
    assert off_btn is not None
    _click(off_btn)
    _settle(app, 60)
    assert room_requests[-1] == "off"

    custom_field = _quick_named(settings_page, "peerSyncCustomRoomField")
    apply_btn = _quick_named(settings_page, "peerSyncCustomRoomApplyButton")
    assert custom_field is not None and apply_btn is not None
    custom_field.setProperty("text", "teamA")
    _settle(app, 40)
    _click(apply_btn)
    _settle(app, 60)
    assert room_requests[-1] == "teamA"


def test_card_counter_duo_display_toggle_syncs_main_and_floating_persists_and_honestly_falls_back(
    split_ui, tmp_path: Path
) -> None:
    """CardCounter '双排' button changes display only (外剩 -> 敌剩), syncs main+floating, and persists."""
    from guance.application.controller import GuanceController
    from guance.config import load_preferences
    from guance.domain.card_counter import count_visible_cards
    from guance.domain.cards import full_deck

    app, _engine, root, vm = split_ui
    deck = list(full_deck())
    own_hand = deck[:27]
    partner_hand = deck[27:54]

    saved_flags: list[bool] = []
    vm.counterExcludePartnerSaveRequested.connect(lambda v: saved_flags.append(bool(v)))

    vm.apply_status({"phase": "ready", "running": True})
    vm.apply_table_state({
        "session_id": "s-duo-cc",
        "game_id": "g-duo-cc-1",
        "state_version": 2,
        "phase": "active",
        "level": 5,
        "my_seat": 0,
        "first_seat": 0,
        "current_seat": 0,
        "hand": own_hand,
        "remaining": [27, 27, 27, 27],
        "history": [],
        "free_lead": True,
        "trick": 1,
        "seat_confirmed": True,
        "card_counter": count_visible_cards(own_hand, [], level=5),
        "counter_unseen_total": 81,
        "counter_public_remaining_total": 81,
    })
    _settle(app, 90)

    main_cc = _child(root, "mainCardCounter")
    duo_btn = _quick_named(main_cc, "cardCounterDuoButton")
    total_lbl = _quick_named(main_cc, "cardCounterTotalLabel")
    total_val = _quick_named(main_cc, "cardCounterTotal")
    assert duo_btn is not None and duo_btn.property("visible") is True
    assert total_lbl is not None and str(total_lbl.property("text")) == "外剩"
    assert str(total_val.property("text")) == "81"
    assert vm.counterExcludePartner is False
    assert vm.counterExcludingPartnerActive is False

    # 1. Click '双排' BEFORE partner hand syncs -> preference ON, but honestly stays '外剩' (81).
    _click(duo_btn)
    _settle(app, 70)
    assert vm.counterExcludePartner is True
    assert vm.counterExcludingPartnerActive is False
    assert saved_flags == [True]
    assert str(total_lbl.property("text")) == "外剩"
    assert str(total_val.property("text")) == "81"

    # 2. Sync teammate's 27-card hand -> immediately switches to '敌剩' (54) on BOTH main and floating HUD!
    vm.apply_partner_hand({
        "visible": True,
        "synced": True,
        "cards": partner_hand,
        "level": 5,
        "count": 27,
        "status": "synced",
        "status_text": "实时同步",
        "seat_label": "对家",
    })
    _settle(app, 90)
    assert vm.counterExcludingPartnerActive is True
    assert str(total_lbl.property("text")) == "敌剩"
    assert str(total_val.property("text")) == "54"
    # Domain table snapshot stored in ViewModel stays strictly public (81, untouched by partner cards).
    assert vm._table["counter_public_remaining_total"] == 81

    # Open floating HUD and verify synchronized '双排' toggle & '敌剩 54'.
    _click(_child(root, "floatingButton"))
    _settle(app, 120)
    floating = _child(root, "floatingAdviceWindow")
    float_cc = _quick_named(floating.contentItem(), "floatingCardCounter")
    float_duo_btn = _quick_named(float_cc, "cardCounterDuoButton")
    float_lbl = _quick_named(float_cc, "cardCounterTotalLabel")
    float_val = _quick_named(float_cc, "cardCounterTotal")
    assert float_duo_btn is not None and float_duo_btn.property("visible") is True
    assert str(float_lbl.property("text")) == "敌剩"
    assert str(float_val.property("text")) == "54"

    # 3. Toggle OFF on floating HUD -> immediately restores '外剩 81' on BOTH windows.
    _click(float_duo_btn)
    _settle(app, 80)
    assert vm.counterExcludePartner is False
    assert vm.counterExcludingPartnerActive is False
    assert saved_flags == [True, False]
    assert str(float_lbl.property("text")) == "外剩"
    assert str(float_val.property("text")) == "81"
    assert str(total_lbl.property("text")) == "外剩"
    assert str(total_val.property("text")) == "81"
    _click(_child(floating, "floatingCloseButton"))
    _settle(app, 80)

    # 4. Verify Controller restores and persists 'card_counter_exclude_partner' in preferences.json.
    paths = {
        "data_dir": tmp_path,
        "config_dir": tmp_path / "config",
        "logs_dir": tmp_path / "logs",
        "cert_dir": tmp_path / "config" / "mitmproxy",
        "runtime_dir": tmp_path / "runtime",
        "exports_dir": tmp_path / "exports",
        "models_dir": tmp_path / "models",
        "catalog_dir": tmp_path / "models" / "catalog",
        "active_model_file": tmp_path / "models" / "active_model.json",
        "root_dir": tmp_path,
    }
    vm_p = GuanceViewModel()
    ctrl = GuanceController(vm_p, paths=paths)
    try:
        assert vm_p.counterExcludePartner is False
        vm_p.set_counter_exclude_partner(True)
        assert load_preferences(paths)["card_counter_exclude_partner"] is True
    finally:
        ctrl.close()
    vm_p2 = GuanceViewModel()
    ctrl2 = GuanceController(vm_p2, paths=paths)
    try:
        assert vm_p2.counterExcludePartner is True
    finally:
        ctrl2.close()


def test_main_window_defaults_to_autofit_on_launch_side_snap_and_width_resize(qapp: QApplication) -> None:
    vm = GuanceViewModel()
    # Even if a prior run saved main_layout with sizeMode='manual', launching defaults to 'fit'
    # while preserving the saved width/position.
    vm.restore_main_layout({
        "saved": True,
        "sizeMode": "manual",
        "x": 120,
        "y": 80,
        "width": 540,
        "height": 720,
    })
    game_rect = [(20, 40, 380, 500)]
    vm.attach_window_layering(
        topmost_fn=lambda _h, _f: True,
        game_window_info_fn=lambda: {
            "hwnd": 777,
            "rect": game_rect[0],
            "monitor_rect": (0, 0, 800, 800),
        },
    )
    engine = create_ui(qapp, vm)
    root = engine.rootObjects()[0]
    try:
        _settle(qapp, 120)
        auto_item = _child(root, "autoFitMenuItem")
        assert root.property("mainSizeMode") == "fit"
        assert int(root.width()) == 540
        assert 380 <= int(root.height()) <= 430
        assert auto_item.property("checkable") is True
        assert auto_item.property("checked") is True

        # Pure horizontal width change preserves auto-fit height mode.
        root.setWidth(500)
        _settle(qapp, 120)
        assert root.property("mainSizeMode") == "fit"
        assert auto_item.property("checked") is True

        # Snapping horizontally beside Daguandan (right/left column) keeps auto-fit height mode.
        root.snapBesideGame()
        _settle(qapp, 120)
        assert root.property("snapToastError") is False
        assert "右侧" in str(root.property("snapToastText"))
        assert root.property("mainSizeMode") == "fit"
        assert auto_item.property("checked") is True

        # Snapping vertically below Daguandan fixes height ('manual') to avoid expanding into game.
        game_rect[0] = (40, 40, 740, 500)
        root.snapBesideGame()
        _settle(qapp, 120)
        assert root.property("snapToastError") is False
        assert "下方" in str(root.property("snapToastText"))
        assert root.property("mainSizeMode") == "manual"
        assert auto_item.property("checked") is False

        # Re-enabling via menu restores auto-fit height; toggling again switches to manual.
        auto_item.triggered.emit()
        _settle(qapp, 80)
        assert root.property("mainSizeMode") == "fit"
        assert auto_item.property("checked") is True

        auto_item.triggered.emit()
        _settle(qapp, 80)
        assert root.property("mainSizeMode") == "manual"
        assert auto_item.property("checked") is False
    finally:
        root.hide()
        qapp.processEvents()


def test_floating_window_allows_app_exit_after_being_shown_while_preserving_close_to_main(qapp: QApplication) -> None:
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtGui import QCloseEvent

    vm = GuanceViewModel()
    engine = create_ui(qapp, vm)
    root = engine.rootObjects()[0]
    try:
        qapp.processEvents()
        floating = _child(root, "floatingAdviceWindow")
        trigger = _child(root, "floatingButton")

        # 1) While floating window is visible, closeEvent returns to main window and ignores close.
        _click(trigger)
        qapp.processEvents()
        assert floating.property("visible") is True
        assert floating.property("allowClose") is False

        ev_visible = QCloseEvent()
        QCoreApplication.sendEvent(floating, ev_visible)
        qapp.processEvents()
        assert ev_visible.isAccepted() is False
        assert floating.property("visible") is False
        assert root.property("visible") is True

        # 2) Once hidden (after having been shown), closeAllWindows() sending QCloseEvent must be accepted
        #    so Qt's quitOnLastWindowClosed / app.quit() is never aborted.
        ev_hidden = QCloseEvent()
        QCoreApplication.sendEvent(floating, ev_hidden)
        assert ev_hidden.isAccepted() is True

        # 3) Re-opening floating resets allowClose=False; closing main window sets allowClose=True
        #    so even a visible floating window accepts QCloseEvent during shutdown.
        _click(trigger)
        qapp.processEvents()
        assert floating.property("visible") is True
        assert floating.property("allowClose") is False

        prev_quit = qapp.quitOnLastWindowClosed()
        qapp.setQuitOnLastWindowClosed(False)
        try:
            root.close()
            qapp.processEvents()
            assert floating.property("allowClose") is True
            assert floating.property("visible") is False
            ev_after_main_close = QCloseEvent()
            QCoreApplication.sendEvent(floating, ev_after_main_close)
            assert ev_after_main_close.isAccepted() is True
        finally:
            qapp.setQuitOnLastWindowClosed(prev_quit)
    finally:
        root.hide()
        qapp.processEvents()


def test_settings_page_displays_model_hub_sync_status_progress_and_emits_request(ui) -> None:
    app, _engine, root, vm = ui
    vm.navigate("settings")
    app.processEvents()

    bar = _child(root, "modelHubSyncBar")
    status_txt = _child(root, "modelHubStatusText")
    check_btn = _child(root, "modelHubCheckButton")
    prog_bar = _child(root, "modelHubProgressBar")

    # Hidden by default when unconfigured
    assert bar.property("visible") is False

    # Configured idle state shows status and enables Check Updates button
    vm.apply_model_hub({
        "configured": True,
        "enabled": True,
        "state": "up_to_date",
        "status_text": "云端模型已是最新：danks-v5-p3-3",
        "tone": "success",
        "progress": 1.0,
    })
    app.processEvents()
    assert bar.property("visible") is True
    assert "danks-v5-p3-3" in str(status_txt.property("text"))
    assert prog_bar.property("visible") is False
    assert check_btn.property("enabled") is True

    sync_requests: list[bool] = []
    vm.modelHubSyncRequested.connect(lambda: sync_requests.append(True))
    _click(check_btn)
    app.processEvents()
    assert sync_requests == [True]

    # Downloading state shows progress bar and disables button while busy
    vm.apply_model_hub({
        "configured": True,
        "enabled": True,
        "state": "downloading",
        "status_text": "正在同步 danks-v5-p3-4：55% (复用 82.0 MB)",
        "tone": "info",
        "progress": 0.55,
    })
    app.processEvents()
    assert prog_bar.property("visible") is True
    assert check_btn.property("enabled") is False


def test_idle_command_cabin_autofit_height_no_tight_and_consent_first_buttons(qapp: QApplication) -> None:
    from PySide6.QtCore import Property, Signal, Slot

    class IdleAutoPlayStub(QObject):
        changed = Signal()

        def __init__(self) -> None:
            super().__init__()
            self._state: dict[str, object] = {
                "enabled": False,
                "running": False,
                "pending_arm": False,
                "stop_after_game": False,
                "phase": "idle",
                "continue_mode": "continuous",
                "double_mode": "selective_2x",
                "team_settlement_role": "auto",
                "message": "自动出牌未开启",
            }

        @Property("QVariant", notify=changed)
        def snapshot(self) -> dict[str, object]:
            return dict(self._state)

        @Slot(result=bool)
        def arm_after_capture(self) -> bool:
            if bool(self._state["enabled"]):
                return False
            self._state["pending_arm"] = True
            self.changed.emit()
            return True

        @Slot()
        def cancel_pending_arm(self) -> None:
            if bool(self._state["pending_arm"]):
                self._state["pending_arm"] = False
                self.changed.emit()

        @Slot()
        def toggle(self) -> None:
            if bool(self._state["pending_arm"]):
                self._state["pending_arm"] = False
            else:
                self._state["enabled"] = not bool(self._state["enabled"])
            self.changed.emit()

    vm = GuanceViewModel()
    autoplay_session = IdleAutoPlayStub()
    vm.attach_autoplay(autoplay_session)
    vm.apply_status({
        "phase": "idle",
        "running": False,
        "certificate_state": "untrusted",
        "model_state": "ready",
    })

    engine = create_ui(qapp, vm)
    root = engine.rootObjects()[0]
    try:
        _settle(qapp, 100)
        page = _child(root, "assistantPage")
        guide = _child(root, "waitingConnectionGuide")
        ap_hero_btn = _child(root, "idleAutoplayHeroButton")
        cap_hero_btn = _child(root, "idleCaptureHeroButton")
        hero_title = _child(root, "idleHeroTitle")
        model_val = _child(root, "idleModelStatusValue")
        peer_val = _child(root, "idlePeerSyncValue")
        strat_val = _child(root, "idleStrategyValue")

        # 1. Default idle state: !boardAvailable, auto-fit height >= 380, tight is False, AutoPlay default-off.
        assert vm.boardAvailable is False
        auto_h = root.desiredAutoHeight(800)
        assert 380 <= int(auto_h) <= 430
        assert 380 <= int(root.height()) <= 430
        assert page.property("tight") is False
        assert guide.property("visible") is True
        assert ap_hero_btn.isVisible() is True
        assert cap_hero_btn.isVisible() is True
        assert ap_hero_btn.width() < guide.width() * 0.45
        assert cap_hero_btn.width() < guide.width() * 0.45
        assert ap_hero_btn.property("text") == "开启自动连打"
        assert cap_hero_btn.property("text") == "仅开记牌推荐"
        assert hero_title.property("text") == "准备就绪 · 开启对局战术辅助"
        assert model_val.property("text") == "已就绪"
        assert peer_val.property("text") == "单机模式"
        assert strat_val.property("text") == "持续连打 · 2×"
        assert autoplay_session.snapshot["enabled"] is False
        assert autoplay_session.snapshot["pending_arm"] is False

        demo_btn = _child(root, "demoButton")
        exit_demo_btn = _child(root, "exitDemoButton")
        assert demo_btn.isVisible() is True
        assert exit_demo_btn.isVisible() is False

        # Even if manually resized to a small height while idle (!boardAvailable), `tight` stays False.
        root.resize(420, 360)
        _settle(qapp, 60)
        assert vm.boardAvailable is False
        assert page.property("tight") is False

        # 2. Dual-PC readiness tile updates cleanly when peerSync is configured.
        vm.apply_peer_sync({
            "configured": True,
            "enabled": True,
            "state": "connected",
            "tone": "success",
            "room_choice": "1",
            "room_label": "1房",
            "status_text": "双机已连",
        })
        _settle(qapp, 40)
        assert "1房" in str(peer_val.property("text"))

        # 3. Clicking `idleAutoplayHeroButton` while untrusted follows exact Consent-First flow (never auto-arms without consent).
        start_requests: list[bool] = []
        vm.startRequested.connect(lambda: start_requests.append(True))
        _click(ap_hero_btn)
        _settle(qapp, 60)
        assert autoplay_session.snapshot["enabled"] is False
        assert autoplay_session.snapshot["pending_arm"] is True
        assert ap_hero_btn.property("text") == "启动中 · 取消"
        assert start_requests == []  # gated by ConsentDialog first!

        # Clicking again cancels pending arm cleanly.
        _click(ap_hero_btn)
        _settle(qapp, 40)
        assert autoplay_session.snapshot["enabled"] is False
        assert autoplay_session.snapshot["pending_arm"] is False
        assert ap_hero_btn.property("text") == "开启自动连打"

        # 4. Once certificate is trusted, `idleCaptureHeroButton` starts/stops capture cleanly.
        stop_requests: list[bool] = []
        vm.stopRequested.connect(lambda: stop_requests.append(True))
        vm.apply_status({"certificate_state": "trusted", "running": False, "phase": "idle"})
        _settle(qapp, 40)
        _click(cap_hero_btn)
        _settle(qapp, 40)
        assert start_requests == [True]

        vm.apply_status({"certificate_state": "trusted", "running": True, "phase": "waiting_start"})
        _settle(qapp, 40)
        assert hero_title.property("text") == "采集监听已开启 · 请进入大掼蛋牌桌"
        assert cap_hero_btn.property("text") == "停止采集"
        _click(cap_hero_btn)
        _settle(qapp, 40)
        assert stop_requests == [True]
    finally:
        root.hide()
        qapp.processEvents()


def test_diagnostics_storage_governance_card_display_and_button_signals(qapp) -> None:
    vm = GuanceViewModel()
    refresh_signals: list[bool] = []
    clean_signals: list[bool] = []
    prune_signals: list[bool] = []
    vm.storageRefreshRequested.connect(lambda: refresh_signals.append(True))
    vm.storageCleanTempRequested.connect(lambda: clean_signals.append(True))
    vm.storagePruneModelsRequested.connect(lambda: prune_signals.append(True))

    engine = create_ui(qapp, vm)
    root = engine.rootObjects()[0]
    try:
        _settle(qapp, 60)
        vm.navigate("diagnostics")
        _settle(qapp, 80)
        assert refresh_signals == [True]

        card = _child(root, "storageGovernanceCard")
        total_txt = _child(root, "storageTotalText")
        prot_txt = _child(root, "storageProtectedText")
        kept_txt = _child(root, "storageKeptModelsText")
        reclaim_txt = _child(root, "storageReclaimableText")
        clean_btn = _child(root, "cleanTempStorageButton")
        prune_btn = _child(root, "pruneOldModelsButton")
        refresh_btn = _child(root, "refreshStorageSummaryButton")

        assert card.isVisible() is True
        assert clean_btn.property("text") == "清理调试与临时缓存"
        assert prune_btn.property("text") == "清理退役旧模型"
        # Initially 0 reclaimable bytes -> cleanup buttons disabled
        assert clean_btn.isEnabled() is False
        assert prune_btn.isEnabled() is False
        assert refresh_btn.isEnabled() is True

        vm.apply_storage_summary({
            "available": True,
            "busy": False,
            "total_bytes": 684_720_128,
            "total_text": "653.0 MB",
            "protected_bytes": 46_137_344,
            "protected_text": "44.0 MB",
            "kept_models_bytes": 171_966_464,
            "kept_models_text": "164.0 MB",
            "kept_models_label": "保留 2 套（当前 + 备用）",
            "reclaimable_temp_bytes": 218_103_808,
            "reclaimable_temp_text": "208.0 MB",
            "reclaimable_models_bytes": 248_512_512,
            "reclaimable_models_text": "237.0 MB",
            "reclaimable_total_bytes": 466_616_320,
            "reclaimable_total_text": "445.0 MB",
            "retired_models_count": 3,
            "feedback": "",
            "feedback_tone": "neutral",
        })
        _settle(qapp, 60)

        assert total_txt.property("text") == "653.0 MB"
        assert prot_txt.property("text") == "44.0 MB"
        assert kept_txt.property("text") == "164.0 MB"
        assert reclaim_txt.property("text") == "445.0 MB"
        assert clean_btn.isEnabled() is True
        assert prune_btn.isEnabled() is True

        _click(clean_btn)
        _click(prune_btn)
        _click(refresh_btn)
        _settle(qapp, 60)
        assert clean_signals == [True]
        assert prune_signals == [True]
        assert len(refresh_signals) == 2

        # When capture is running, destructive buttons automatically disable
        vm.apply_status({"running": True, "phase": "ready"})
        _settle(qapp, 60)
        assert clean_btn.isEnabled() is False
        assert prune_btn.isEnabled() is False
    finally:
        root.hide()
        qapp.processEvents()
