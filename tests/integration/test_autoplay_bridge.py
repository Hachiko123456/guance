"""Integration tests for AutoPlaySession, GuanceViewModel, and AssistantPage QML."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import time

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QObject, Signal
from PySide6.QtWidgets import QApplication

from guance.application.autoplay import SETTLEMENT_SETTLE_SECONDS, AutoPlayEngine
from guance.application.hand_review import HandReading, VisibleCard
from guance.application.rematch_types import WindowRef
from guance.contracts import AdviceCandidate, CanonicalAdviceResult, CanonicalPublicGameView
from guance.domain.cards import encode_card
from guance.infrastructure.vision.play_buttons import ActionButtons
from guance.presentation.app import create_ui
from guance.presentation.autoplay_session import AutoPlaySession
from guance.presentation.viewmodel import GuanceViewModel


class FakeWindowSource(QObject):
    captured = Signal(object)
    waiting = Signal(str)


def _wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    QCoreApplication.processEvents()
    return bool(predicate())


def _make_danks_source(
    *,
    session_id: str = "s1",
    game_id: str = "g1",
    state_version: int = 1,
    request_id: str = "req-1",
) -> tuple[dict, CanonicalPublicGameView]:
    hand = (encode_card(1, 3, 0), encode_card(2, 4, 0), encode_card(3, 5, 0))
    view = CanonicalPublicGameView(
        session_id=session_id,
        game_id=game_id,
        state_version=state_version,
        my_seat=0,
        current_seat=0,
        first_seat=0,
        partner_seat=2,
        level=2,
        trick=1,
        hand=hand,
        remaining=(3, 27, 27, 27),
        public_history=(),
        lead_action=None,
        free_lead=True,
    )
    result = CanonicalAdviceResult(
        session_id=session_id,
        game_id=game_id,
        state_version=state_version,
        request_id=request_id,
        status="ready",
        candidates=(
            AdviceCandidate(
                cards=(encode_card(1, 3, 0),),
                kind="play",
                label="单张",
                score=1.0,
                score_kind="danks_v3_logit",
                rank=1,
            ),
        ),
        elapsed_ms=12.0,
        model_fingerprint="a" * 64,
        score_kind="danks_v3_logit",
        provider="danks_v3",
        model_version="v3",
    )
    return {"view": view.to_dict(), "result": result.to_dict()}, view


def test_autoplay_session_selects_submits_and_stops_on_f9() -> None:
    app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    raised = [False]
    clicks: list[tuple[tuple[int, int], ...]] = []
    f9_pressed = [False]
    fg_hwnd = [555]

    class FakeHandReader:
        def read(self, _rgb):
            y = 315 if raised[0] else 340
            return HandReading(
                cards=(
                    VisibleCard("3S", raised[0], (200, y, 228, y + 55)),
                    VisibleCard("4H", False, (230, 340, 258, 395)),
                    VisibleCard("5C", False, (260, 340, 288, 395)),
                )
            )

    class FakeButtonDetector:
        def detect(self, _rgb):
            return ActionButtons(play_box=(540, 165, 660, 205), play_enabled=True, layout="lead")

    def fake_click(points, *, guard):
        assert guard() is True
        clicks.append(tuple(points))
        if points == ((100 + 213, 50 + 367),):
            raised[0] = True

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        FakeHandReader(),
        FakeButtonDetector(),
        lambda hwnd, gen, size: ref if hwnd == 555 else None,
        fake_click,
        hotkey_poll=lambda: f9_pressed[0],
        foreground_fn=lambda: fg_hwnd[0],
    )
    vm.attach_autoplay(session)

    try:
        # Load real production QML and verify autoplay bar + toggle button exist.
        qml_engine = create_ui(app, vm)
        root = qml_engine.rootObjects()[0]
        bar = root.findChild(QObject, "autoplayBar")
        toggle_btn = root.findChild(QObject, "autoplayToggleButton")
        status_txt = root.findChild(QObject, "autoplayStatusText")
        assert bar is not None and toggle_btn is not None and status_txt is not None

        # Running assistant + verified DanKS turn
        danks_source, view = _make_danks_source()
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_observation({
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": view.state_version,
            "phase": "active",
            "level": view.level,
            "my_seat": 0,
            "current_seat": 0,
            "first_seat": 0,
            "free_lead": True,
            "trick": 1,
            "hand": list(view.hand),
            "remaining": list(view.remaining),
            "history": [],
            "lead_action": None,
            "seat_confirmation_source": "3019",
        })
        vm.apply_advice({
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": view.state_version,
            "request_id": "req-1",
            "status": "ready",
            "candidates": danks_source["result"]["candidates"],
            "elapsed_ms": 12.0,
            "_hand_review_source": danks_source,
        })
        session.set_enabled(True)
        assert session.snapshot["enabled"] is True

        clock_now[0] = max(clock_now[0], time.monotonic())
        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        # Two coherent frames -> triggers card selection click.
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1)
        assert clicks[0] == ((313, 417),) and raised[0] is True

        # Wait settle window, send 2 coherent post-select frames -> triggers 出牌 click.
        clock_now[0] += 0.5
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 4, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 2)
        assert clicks[1] == ((699, 234),)

        # Protocol confirms play (current_seat moves to 3) -> plays increments to 1!
        vm.apply_observation({
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": 2,
            "phase": "active",
            "level": view.level,
            "my_seat": 0,
            "current_seat": 3,
            "first_seat": 0,
            "free_lead": False,
            "trick": 1,
            "hand": list(view.hand[1:]),
            "remaining": [2, 27, 27, 27],
            "history": [],
            "lead_action": None,
            "seat_confirmation_source": "3019",
        })
        assert _wait_until(lambda: session.snapshot["plays"] == 1)

        # Pressing F9 immediately stops auto-play.
        f9_pressed[0] = True
        assert _wait_until(lambda: session.snapshot["enabled"] is False)
        assert "F9" in str(session.snapshot["message"])
    finally:
        with closing(session):
            pass


def test_autoplay_session_refuses_click_when_window_not_foreground() -> None:
    _app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []

    class FakeHandReader:
        def read(self, _rgb):
            return HandReading(
                cards=(
                    VisibleCard("3S", False, (200, 340, 228, 395)),
                    VisibleCard("4H", False, (230, 340, 258, 395)),
                    VisibleCard("5C", False, (260, 340, 288, 395)),
                )
            )

    class FakeButtonDetector:
        def detect(self, _rgb):
            return ActionButtons(play_box=(540, 165, 660, 205), play_enabled=True, layout="lead")

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        FakeHandReader(),
        FakeButtonDetector(),
        lambda hwnd, gen, size: ref,
        lambda pts, *, guard: clicks.append(tuple(pts)),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 999,  # another window is foreground
    )
    vm.attach_autoplay(session)
    try:
        danks_source, view = _make_danks_source()
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_observation({
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": view.state_version,
            "phase": "active",
            "level": view.level,
            "my_seat": 0,
            "current_seat": 0,
            "first_seat": 0,
            "free_lead": True,
            "trick": 1,
            "hand": list(view.hand),
            "remaining": list(view.remaining),
            "history": [],
            "lead_action": None,
            "seat_confirmation_source": "3019",
        })
        vm.apply_advice({
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": view.state_version,
            "request_id": "req-1",
            "status": "ready",
            "candidates": danks_source["result"]["candidates"],
            "elapsed_ms": 12.0,
            "_hand_review_source": danks_source,
        })
        session.set_enabled(True)
        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "paused")
        assert clicks == []
        assert "前台" in str(session.snapshot["message"])
    finally:
        with closing(session):
            pass


def test_autoplay_bridge_no_double_and_continuous_rematch_with_qml_controls() -> None:
    from guance.application.rematch_types import Scene

    app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []

    class FakeHandReader:
        def read(self, _rgb):
            return HandReading()

    class FakeButtonDetector:
        def detect(self, _rgb):
            return ActionButtons(no_double_box=(596, 163, 723, 207), no_double_enabled=True, layout="double")

    class FakeSettlementDetector:
        def detect(self, _rgb):
            return Scene("settlement", button=(650, 538, 811, 583), reason="verified_again")

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        FakeHandReader(),
        FakeButtonDetector(),
        lambda hwnd, gen, size: ref,
        lambda pts, *, guard: (assert_guard(guard), clicks.append(tuple(pts))),
        settlement_detector=FakeSettlementDetector(),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 555,
    )

    def assert_guard(guard) -> None:
        assert guard() is True

    vm.attach_autoplay(session)
    try:
        qml_engine = create_ui(app, vm)
        root = qml_engine.rootObjects()[0]
        toggle_btn = root.findChild(QObject, "autoplayToggleButton")
        mode_btn = root.findChild(QObject, "autoplayModeMenuButton")
        assistant_page = root.findChild(QObject, "assistantPage")
        assert toggle_btn is not None and mode_btn is not None and assistant_page is not None
        # Unified strategy capsule is strictly read-only with no dropdown menu items.
        assert mode_btn.property("enabled") is False
        assert str(mode_btn.property("text")) == "持续连打 · 强牌2× · 自动队长"
        assert root.findChild(QObject, "autoplayModeMenu") is None
        assert root.findChild(QObject, "autoplayModeItem-continuous") is None
        assert root.findChild(QObject, "autoplayModeItem-single") is None
        assert root.findChild(QObject, "autoplayNoDoubleMenuItem") is None
        assert root.findChild(QObject, "autoplayDoubleSelectiveMenuItem") is None
        assert "持续连打" in str(toggle_btn.property("text"))

        # Verify isDualModelActive recognizes danks.v5.dual_native_s1.v1 as well as Blade.
        vm.apply_status({"model_metadata": {"runtime_contract": "danks.v5.dual_native_s1.v1"}})
        app.processEvents()
        assert assistant_page.property("isDualModelActive") is True

        # Even if underlying modes were altered while idle, arm_after_capture() immediately locks
        # the unified preset (continuous + selective_2x + auto team settlement role).
        session.set_continue_mode("single", 0)
        session.set_double_mode("always_no_double")
        session.set_team_settlement_role("teammate")
        assert session.arm_after_capture() is True
        assert session.snapshot["continue_mode"] == "continuous"
        assert session.snapshot["game_limit"] == 0
        assert session.snapshot["double_mode"] == "selective_2x"
        assert session.snapshot["team_settlement_role"] == "auto"
        session.cancel_pending_arm()

        # Mutate modes again, then enable AutoPlay via set_enabled(True) -> immediately enforces unified preset!
        session.set_continue_mode("count", 2)
        session.set_double_mode("manual")
        session.set_team_settlement_role("captain")
        vm.apply_status({"running": True, "phase": "waiting_start"})
        vm.apply_table_state({
            "session_id": "s1", "game_id": "g1", "state_version": 1,
            "phase": "waiting_start", "level": 2, "my_seat": -1,
            "first_seat": -1, "current_seat": -1, "seat_confirmed": False,
            "hand": [encode_card(1, 3, 0)], "remaining": [27, 27, 27, 27], "history": [],
        })
        session.set_enabled(True)
        app.processEvents()
        assert session.snapshot["continue_mode"] == "continuous"
        assert session.snapshot["game_limit"] == 0
        assert session.snapshot["double_mode"] == "selective_2x"
        assert session.snapshot["team_settlement_role"] == "auto"
        assert mode_btn.property("enabled") is False
        assert str(mode_btn.property("text")) == "持续连打 · 强牌2× · 自动队长"
        assert "停止自动" in str(toggle_btn.property("text"))

        # Two stable frames during pre-play (incomplete 1-card hand fails closed under selective_2x) -> clicks 不加倍 once!
        clock_now[0] = max(clock_now[0], time.monotonic())
        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["no_doubles"] == 1)
        assert clicks[0] == ((100 + 659, 50 + 184),)

        # Game 1 settles -> two stable settlement frames click 再来一局 once!
        clock_now[0] += 0.5
        vm.apply_table_state({
            "session_id": "s1", "game_id": "g1", "state_version": 20,
            "phase": "settled", "level": 2, "my_seat": 0,
            "first_seat": 0, "current_seat": -1, "seat_confirmed": True,
            "hand": [], "remaining": [0, 5, 0, 6], "history": [],
        })
        vm.apply_status({"running": True, "phase": "settled"})
        app.processEvents()
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.25
        source.captured.emit((555, 1, 4, clock_now[0], rgb))
        time.sleep(0.05)
        assert session.snapshot["rematches"] == 0
        clock_now[0] += SETTLEMENT_SETTLE_SECONDS
        source.captured.emit((555, 1, 5, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["rematches"] == 1)
        assert clicks[1] == ((100 + 730, 50 + 560),)

        # Game 2 active -> clicking toggle once arms stop_after_game ("局末停"), then settling stops cleanly!
        clock_now[0] += 1.0
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_table_state({
            "session_id": "s1", "game_id": "g2", "state_version": 2,
            "phase": "active", "level": 3, "my_seat": 0,
            "first_seat": 0, "current_seat": 1, "seat_confirmed": True,
            "hand": [encode_card(1, 3, 0)], "remaining": [10, 10, 10, 10], "history": [],
        })
        app.processEvents()
        session.toggle()
        app.processEvents()
        assert session.snapshot["enabled"] is True
        assert session.snapshot["stop_after_game"] is True
        assert "局末停" in str(toggle_btn.property("text"))

        vm.apply_table_state({
            "session_id": "s1", "game_id": "g2", "state_version": 15,
            "phase": "settled", "level": 3, "my_seat": 0,
            "first_seat": 0, "current_seat": -1, "seat_confirmed": True,
            "hand": [], "remaining": [0, 3, 0, 4], "history": [],
        })
        assert _wait_until(lambda: session.snapshot["enabled"] is False)
        assert session.snapshot["games_completed"] == 2
        assert len(clicks) == 2
    finally:
        with closing(session):
            pass


def test_autoplay_waits_for_foreground_handoff_from_guance_clicks_cant_beat_and_emits_safe_events() -> None:
    _app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    events: list[tuple[str, dict]] = []
    fg_hwnd = [777]  # Guance's own window is foreground right after clicking enable

    class FakeObscuredHandReader:
        def read(self, _rgb):
            # Reproduces Tencent's "没有牌大过上家" overlay during forced pass.
            return HandReading(wait_reason="hand_obscured")

    class FakeCantBeatDetector:
        def detect(self, _rgb):
            return ActionButtons(pass_box=(409, 163, 534, 207), pass_enabled=True, layout="forced_pass")

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        FakeObscuredHandReader(),
        FakeCantBeatDetector(),
        lambda hwnd, gen, size: ref,
        lambda pts, *, guard: (assert_true(guard()), clicks.append(tuple(pts))),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: fg_hwnd[0],
        own_window_fn=lambda h: h == 777,
        event_callback=lambda ev, fields: events.append((ev, dict(fields))),
    )

    def assert_true(value: bool) -> None:
        assert value is True

    vm.attach_autoplay(session)
    try:
        from guance.contracts import PublicAction

        hand = (encode_card(1, 3, 0), encode_card(2, 4, 0), encode_card(3, 5, 0))
        lead = PublicAction(
            index=1, player=1, kind="play", cards=(encode_card(1, 13, 0),),
            combo_type=1, next_player=0, trick=5,
        )
        view = CanonicalPublicGameView(
            session_id="s-fg",
            game_id="g-fg",
            state_version=63,
            my_seat=0,
            current_seat=0,
            first_seat=1,
            partner_seat=2,
            level=2,
            trick=5,
            hand=hand,
            remaining=(3, 10, 10, 10),
            public_history=(lead,),
            lead_action=lead,
            free_lead=False,
        )
        result = CanonicalAdviceResult(
            session_id="s-fg",
            game_id="g-fg",
            state_version=63,
            request_id="req-63",
            status="ready",
            candidates=(
                AdviceCandidate(
                    cards=(),
                    kind="pass",
                    label="过牌",
                    score=1.0,
                    score_kind="danks_v3_logit",
                    rank=1,
                ),
            ),
            elapsed_ms=14.0,
            model_fingerprint="a" * 64,
            score_kind="danks_v3_logit",
            provider="danks_v3",
            model_version="v3",
        )
        danks_source = {"view": view.to_dict(), "result": result.to_dict()}
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_observation({
            "session_id": view.session_id, "game_id": view.game_id,
            "state_version": view.state_version, "phase": "active",
            "level": view.level, "my_seat": 0, "current_seat": 0,
            "first_seat": 1, "free_lead": False, "trick": 5,
            "hand": list(view.hand), "remaining": list(view.remaining),
            "history": [], "lead_action": None, "seat_confirmation_source": "3019",
        })
        vm.apply_advice({
            "session_id": view.session_id, "game_id": view.game_id,
            "state_version": view.state_version, "request_id": "req-63",
            "status": "ready", "candidates": danks_source["result"]["candidates"],
            "elapsed_ms": 14.0, "_hand_review_source": danks_source,
        })
        session.set_enabled(True)

        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        # While Guance itself is still foreground, auto-play holds without disarming or clicking.
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "waiting_foreground")
        assert session.snapshot["enabled"] is True
        assert clicks == []

        # User clicks back to 大掼蛋 -> two stable frames click 「要不起」 immediately!
        fg_hwnd[0] = 555
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1)
        assert clicks[0] == ((100 + 471, 50 + 184),)

        # Verify privacy-safe events recorded (no hand cards or secrets).
        names = [name for name, _ in events]
        assert "autoplay_enabled" in names
        assert "autoplay_action" in names
        action_fields = [fields for name, fields in events if name == "autoplay_action"][-1]
        assert action_fields["kind"] == "pass"
        assert action_fields["layout"] == "forced_pass"
        assert action_fields["ok"] is True
        assert action_fields["state_version"] == 63
        assert "cards" not in action_fields

        # Clicking back onto Guance's own window on a later turn holds cleanly in
        # waiting_foreground (never clicking while Guance is focused and never falsely
        # killing mid-game stop_after_game). Switching to any THIRD-PARTY window MUST
        # still pause immediately with window_not_foreground!
        lead2 = PublicAction(
            index=2, player=1, kind="play", cards=(encode_card(2, 13, 0),),
            combo_type=1, next_player=0, trick=6,
        )
        view2 = CanonicalPublicGameView(
            session_id="s-fg", game_id="g-fg", state_version=67,
            my_seat=0, current_seat=0, first_seat=1, partner_seat=2,
            level=2, trick=6, hand=hand, remaining=(3, 9, 10, 10),
            public_history=(lead, lead2), lead_action=lead2, free_lead=False,
        )
        result2 = CanonicalAdviceResult(
            session_id="s-fg", game_id="g-fg", state_version=67,
            request_id="req-67", status="ready",
            candidates=result.candidates, elapsed_ms=11.0,
            model_fingerprint="a" * 64, score_kind="danks_v3_logit",
            provider="danks_v3", model_version="v3",
        )
        danks_source2 = {"view": view2.to_dict(), "result": result2.to_dict()}
        vm.apply_observation({
            "session_id": view2.session_id, "game_id": view2.game_id,
            "state_version": view2.state_version, "phase": "active",
            "level": view2.level, "my_seat": 0, "current_seat": 0,
            "first_seat": 1, "free_lead": False, "trick": 6,
            "hand": list(view2.hand), "remaining": list(view2.remaining),
            "history": [], "lead_action": None, "seat_confirmation_source": "3019",
        })
        vm.apply_advice({
            "session_id": view2.session_id, "game_id": view2.game_id,
            "state_version": view2.state_version, "request_id": "req-67",
            "status": "ready", "candidates": danks_source2["result"]["candidates"],
            "elapsed_ms": 11.0, "_hand_review_source": danks_source2,
        })
        fg_hwnd[0] = 777  # Guance own window -> safe hold, zero clicks, no false pause
        clock_now[0] += 0.2
        source.captured.emit((555, 1, 4, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "waiting_foreground")
        assert session.snapshot["enabled"] is True
        assert len(clicks) == 1

        fg_hwnd[0] = 888  # External third-party window -> immediate window_not_foreground pause!
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 5, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 6, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "paused")
        assert session.snapshot["enabled"] is False
        assert session.snapshot["last_pause_reason"] == "window_not_foreground"
        assert len(clicks) == 1
        assert any(name == "autoplay_paused" and f.get("reason") == "window_not_foreground" for name, f in events)
    finally:
        with closing(session):
            pass


def test_autoplay_bridge_dismisses_settlement_popup_then_rematches_and_reenables_cleanly() -> None:
    from guance.application.rematch_types import Scene

    _app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    events: list[tuple[str, dict]] = []
    popup_open = [True]

    class FakeSettlementWithPopupDetector:
        def detect(self, _rgb):
            return Scene("other", reason="insufficient_visual")

        def detect_for_autoplay(self, _rgb):
            if popup_open[0]:
                return Scene("other", button=(643, 116, 667, 140), reason="settlement_ad_popup")
            return Scene("settlement", button=(650, 538, 811, 583), reason="verified_again")

    def fake_click(points, *, guard):
        assert guard() is True
        clicks.append(tuple(points))
        if points == ((100 + 654, 50 + 127),):
            popup_open[0] = False

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: HandReading()})(),
        type("BD", (), {"detect": lambda self, _rgb: ActionButtons()})(),
        lambda hwnd, gen, size: ref,
        fake_click,
        settlement_detector=FakeSettlementWithPopupDetector(),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 555,
        own_window_fn=lambda _h: False,
        event_callback=lambda ev, fields: events.append((ev, dict(fields))),
    )
    vm.attach_autoplay(session)
    try:
        vm.apply_status({"running": True, "phase": "settled"})
        vm.apply_table_state({
            "session_id": "s1", "game_id": "g1", "state_version": 50,
            "phase": "settled", "level": 4, "my_seat": 0,
            "first_seat": 0, "current_seat": -1, "seat_confirmed": True,
            "hand": [], "remaining": [0, 3, 0, 4], "history": [],
        })
        session.set_continue_mode("continuous", 0)
        # Toggle enable -> disable -> re-enable cleanly!
        session.set_enabled(True)
        session.set_enabled(False)
        assert session.snapshot["enabled"] is False
        session.set_enabled(True)
        assert session.snapshot["enabled"] is True

        clock_now[0] = max(clock_now[0], time.monotonic())
        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        # 2 coherent popup frames -> clicks × close button.
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1)
        assert clicks[0] == ((100 + 654, 50 + 127),)
        assert popup_open[0] is False

        # After settle delay, 2 coherent verified_again frames -> clicks 再来一局!
        clock_now[0] += 0.5
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.25
        source.captured.emit((555, 1, 4, clock_now[0], rgb))
        time.sleep(0.05)
        assert session.snapshot["rematches"] == 0
        clock_now[0] += SETTLEMENT_SETTLE_SECONDS
        source.captured.emit((555, 1, 5, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["rematches"] == 1)
        assert clicks[1] == ((100 + 730, 50 + 560),)
        assert any(n == "autoplay_action" and f.get("kind") == "dismiss_popup" and f.get("ok") for n, f in events)
        assert any(n == "autoplay_action" and f.get("kind") == "rematch" and f.get("ok") for n, f in events)
    finally:
        with closing(session):
            pass


def test_game_window_source_emits_first_frame_on_connect_and_flags_real_resize() -> None:
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtMultimedia import QVideoFrame
    from guance.infrastructure.vision import window as win_mod

    _app = QApplication.instance() or QApplication([])
    src = win_mod.GameWindowSource()
    captured: list[tuple] = []
    waits: list[str] = []
    src.captured.connect(captured.append)
    src.waiting.connect(waits.append)

    class FakeTarget:
        def description(self) -> str:
            return "大掼蛋(腾讯)"

    class FakeCapture:
        def error(self):
            from PySide6.QtMultimedia import QWindowCapture
            return QWindowCapture.Error.NoError

    def make_frame(w: int, h: int) -> QVideoFrame:
        img = QImage(w, h, QImage.Format.Format_RGB888)
        img.fill(QColor(20, 120, 100))
        return QVideoFrame(img)

    orig_visible = win_mod._visible_hwnd
    win_mod._visible_hwnd = lambda _title: 555
    try:
        src._target = FakeTarget()
        src._capture = FakeCapture()
        src._hwnd = 555
        src._next_lookup = time.monotonic() + 60.0

        # 1. First frame right after connect (self._size is None) MUST be emitted, not dropped!
        src._receive(src._generation, make_frame(320, 180))
        src._tick()
        assert len(captured) == 1
        assert waits == []
        assert captured[0][4].shape == (180, 320, 3)

        # 2. Actual window resize MUST still emit "resizing" and drop the mid-resize frame.
        src._receive(src._generation, make_frame(400, 225))
        src._tick()
        assert len(captured) == 1
        assert waits == ["resizing"]

        # 3. Subsequent frame at the new stable size emits cleanly.
        src._receive(src._generation, make_frame(400, 225))
        src._tick()
        assert len(captured) == 2
        assert captured[1][4].shape == (225, 400, 3)
    finally:
        win_mod._visible_hwnd = orig_visible
        src._capture = None
        src._target = None


def test_game_window_source_skips_conversion_when_idle_and_disconnects_sink_on_release() -> None:
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtMultimedia import QVideoFrame
    from guance.infrastructure.vision import window as win_mod

    _app = QApplication.instance() or QApplication([])
    src = win_mod.GameWindowSource()
    captured: list[tuple] = []
    src.captured.connect(captured.append)

    class FakeTarget:
        def description(self) -> str:
            return "大掼蛋(腾讯)"

    class FakeCapture:
        def __init__(self) -> None:
            self.stopped = False

        def error(self):
            from PySide6.QtMultimedia import QWindowCapture
            return QWindowCapture.Error.NoError

        def stop(self) -> None:
            self.stopped = True

        def deleteLater(self) -> None:
            pass

    class FakeSignal:
        def __init__(self) -> None:
            self.disconnected = False

        def disconnect(self, _slot) -> None:
            self.disconnected = True

    class FakeSink:
        def __init__(self) -> None:
            self.videoFrameChanged = FakeSignal()

        def deleteLater(self) -> None:
            pass

    def make_frame(w: int, h: int) -> QVideoFrame:
        img = QImage(w, h, QImage.Format.Format_RGB888)
        img.fill(QColor(20, 120, 100))
        return QVideoFrame(img)

    demand_flag = [False]
    src.add_demand_predicate(lambda: demand_flag[0])
    orig_visible = win_mod._visible_hwnd
    win_mod._visible_hwnd = lambda _title: 555
    fake_cap = FakeCapture()
    fake_sink = FakeSink()
    try:
        src._target = FakeTarget()
        src._capture = fake_cap
        src._sink = fake_sink
        src._sink_slot = lambda _f: None
        src._hwnd = 555
        src._next_lookup = time.monotonic() + 60.0

        # When all demand predicates return False, frame conversion & emission are skipped.
        src._receive(src._generation, make_frame(320, 180))
        src._tick()
        assert captured == []

        # Once a consumer demands frames, emission resumes immediately.
        demand_flag[0] = True
        src._receive(src._generation, make_frame(320, 180))
        src._tick()
        assert len(captured) == 1

        # Releasing disconnects sink.videoFrameChanged before teardown.
        src._release()
        assert fake_sink.videoFrameChanged.disconnected is True
        assert fake_cap.stopped is True
    finally:
        win_mod._visible_hwnd = orig_visible
        src._capture = None
        src._sink = None
        src._target = None


def test_debug_frame_recorder_materializes_games_incrementally_without_rewriting_prior_games(
    tmp_path: Path,
) -> None:
    from guance.application.controller import DebugFrameRecorder
    from guance.contracts import SourceFrame

    rec = DebugFrameRecorder(tmp_path)
    rec.start()
    try:
        # Game 1: frames 1..2
        rec.append(SourceFrame("hlxyxws.huanle.qq.com", b"g1-f1", 1.0, "c1", 1, "server"))
        rec.begin_game("game-0001", 1)
        rec.append(SourceFrame("hlxyxws.huanle.qq.com", b"g1-f2", 2.0, "c1", 2, "server"))
        rec.finish_game("game-0001", 2, "settled")

        g1_file = rec.games_dir / "game-0001" / "frames.jsonl"
        assert g1_file.is_file()
        g1_lines = g1_file.read_text(encoding="utf-8").splitlines()
        assert len(g1_lines) == 2

        # Track whether game-0001 gets rewritten when game-0002 settles.
        sentinel_mtime = g1_file.stat().st_mtime_ns - 10_000_000_000
        import os
        os.utime(g1_file, ns=(sentinel_mtime, sentinel_mtime))

        # Game 2: frames 3..4
        rec.append(SourceFrame("hlxyxws.huanle.qq.com", b"g2-f1", 3.0, "c1", 3, "server"))
        rec.begin_game("game-0002", 3)
        rec.append(SourceFrame("hlxyxws.huanle.qq.com", b"g2-f2", 4.0, "c1", 4, "server"))
        rec.finish_game("game-0002", 4, "settled")

        g2_file = rec.games_dir / "game-0002" / "frames.jsonl"
        assert len(g2_file.read_text(encoding="utf-8").splitlines()) == 2
        # game-0001 was NOT rewritten when game-0002 settled!
        assert g1_file.stat().st_mtime_ns == sentinel_mtime
    finally:
        rec.close()
    assert g1_file.stat().st_mtime_ns == sentinel_mtime


def test_autoplay_session_emits_privacy_safe_turn_wait_diagnostics() -> None:
    _app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    engine = AutoPlayEngine()
    clicks: list[tuple] = []
    events: list[tuple[str, dict]] = []

    class UnreadableHandReader:
        def read(self, _rgb):
            return HandReading(wait_reason="inconsistent_hand")

    class FakeButtonDetector:
        def detect(self, _rgb):
            return ActionButtons(layout="lead", play_box=(100, 100, 180, 140), play_enabled=True)

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        UnreadableHandReader(),
        FakeButtonDetector(),
        lambda hwnd, gen, size: ref,
        lambda pts, guard=None: clicks.append(pts),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 555,
        own_window_fn=lambda _hwnd: False,
        event_callback=lambda ev, fields: events.append((ev, dict(fields))),
    )
    try:
        src_payload, view = _make_danks_source(state_version=7)
        vm.apply_status({"running": True, "phase": "ready", "connected": True})
        vm.apply_observation({
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": view.state_version,
            "phase": "active",
            "level": view.level,
            "my_seat": view.my_seat,
            "current_seat": view.current_seat,
            "first_seat": view.first_seat,
            "free_lead": True,
            "trick": view.trick,
            "hand": list(view.hand),
            "remaining": list(view.remaining),
            "history": [],
            "lead_action": None,
            "seat_confirmation_source": "3019",
        })
        vm.apply_advice({**src_payload["result"], "_hand_review_source": src_payload})
        QCoreApplication.processEvents()
        session.set_enabled(True)
        QCoreApplication.processEvents()
        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        now = time.monotonic() + 0.05
        source.captured.emit((555, 1, 1, now, rgb))
        assert _wait_until(lambda: any(ev == "autoplay_turn_wait" for ev, _ in events))
        wait_fields = next(fields for ev, fields in events if ev == "autoplay_turn_wait")
        assert wait_fields["reason"] == "hand:inconsistent_hand"
        assert wait_fields["visible_cards"] == 0
        assert wait_fields["expected_cards"] == 3
        assert "cards" not in wait_fields and "faces" not in wait_fields
        assert clicks == []
    finally:
        with closing(session):
            pass


def test_autoplay_session_forwards_window_local_cursor_pos_to_settlement_detector() -> None:
    from guance.application.rematch_types import Scene

    _app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    seen_cursors: list[tuple[int, int] | None] = []
    clicks: list[tuple] = []

    class FakeHandReader:
        def read(self, _rgb):
            return HandReading()

    class FakeButtonDetector:
        def detect(self, _rgb):
            return ActionButtons()

    class CursorAwareSettlementDetector:
        def detect(self, _rgb):
            return Scene("other", reason="settlement_unverified")

        def detect_for_autoplay(self, _rgb, *, cursor_pos=None):
            seen_cursors.append(cursor_pos)
            if cursor_pos == (600, 400):
                return Scene("settlement", button=(650, 538, 811, 583), reason="verified_again")
            return Scene("other", reason="settlement_unverified")

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        FakeHandReader(),
        FakeButtonDetector(),
        lambda hwnd, gen, size: ref,
        lambda pts, guard=None: clicks.append(pts),
        settlement_detector=CursorAwareSettlementDetector(),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 555,
        own_window_fn=lambda _hwnd: False,
        cursor_pos_fn=lambda: (700, 450),  # 700-100=600, 450-50=400 window-local
    )
    try:
        vm.apply_status({"running": True, "phase": "settled", "connected": True})
        vm.apply_table_state({
            "session_id": "s-cur",
            "game_id": "g-cur",
            "state_version": 90,
            "phase": "settled",
            "level": 2,
            "my_seat": 0,
            "seat_confirmed": True,
            "first_seat": 0,
            "current_seat": -1,
            "hand": [],
            "remaining": [0, 3, 0, 4],
            "history": [],
        })
        QCoreApplication.processEvents()
        session.set_continue_mode("continuous")
        session.set_enabled(True)
        QCoreApplication.processEvents()
        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        clock_now[0] = max(clock_now[0], time.monotonic()) + 0.1
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.25
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        time.sleep(0.05)
        assert len(clicks) == 0
        clock_now[0] += SETTLEMENT_SETTLE_SECONDS
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1)
        assert (600, 400) in seen_cursors
    finally:
        with closing(session):
            pass


def test_autoplay_session_parks_cursor_safely_and_captures_stalled_incident_snapshot(
    tmp_path: Path, monkeypatch,
) -> None:
    import guance.presentation.autoplay_session as session_mod
    from guance.infrastructure.vision.incident_snapshots import IncidentSnapshotStore

    _app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    fake_mono = [1000.0]
    monkeypatch.setattr(session_mod, "monotonic", lambda: fake_mono[0])
    engine = AutoPlayEngine(clock=lambda: fake_mono[0])
    parked_positions: list[tuple[int, int] | None] = []
    clicks: list[tuple[tuple[int, int], ...]] = []
    events: list[tuple[str, dict]] = []

    class ReadableThenUnreadableHandReader:
        def __init__(self) -> None:
            self.fail = False

        def read(self, _rgb):
            if self.fail:
                return HandReading(wait_reason="uncertain_corner")
            return HandReading(
                cards=(
                    VisibleCard("3S", False, (100, 340, 128, 395)),
                    VisibleCard("4H", False, (140, 340, 168, 395)),
                    VisibleCard("5C", False, (180, 340, 208, 395)),
                )
            )

    class FakeButtonDetector:
        def detect(self, _rgb):
            return ActionButtons(layout="lead", play_box=(360, 260, 480, 310), play_enabled=True)

    def fake_click(pts, *, guard=None, park_pos=None):
        if guard is not None:
            assert guard() is True
        clicks.append(tuple(pts))
        parked_positions.append(park_pos)

    reader = ReadableThenUnreadableHandReader()
    store = IncidentSnapshotStore(
        tmp_path, max_files=5, min_interval_seconds=0.0, clock=lambda: fake_mono[0]
    )
    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)  # w=861, h=484
    session = AutoPlaySession(
        vm,
        source,
        engine,
        reader,
        FakeButtonDetector(),
        lambda hwnd, gen, size: ref,
        fake_click,
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 555,
        own_window_fn=lambda _hwnd: False,
        incident_store=store,
        event_callback=lambda ev, fields: events.append((ev, dict(fields))),
    )
    try:
        # 1. Normal select step must forward safe top-left park_pos (14% w, 10% h) inside game rect.
        src_payload, view = _make_danks_source(state_version=14)
        vm.apply_status({"running": True, "phase": "ready", "connected": True})
        vm.apply_observation({
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": view.state_version,
            "phase": "active",
            "level": view.level,
            "my_seat": view.my_seat,
            "current_seat": view.current_seat,
            "first_seat": view.first_seat,
            "free_lead": True,
            "trick": view.trick,
            "hand": list(view.hand),
            "remaining": list(view.remaining),
            "history": [],
            "lead_action": None,
            "seat_confirmation_source": "3019",
        })
        vm.apply_advice({**src_payload["result"], "_hand_review_source": src_payload})
        QCoreApplication.processEvents()
        session.set_enabled(True)
        QCoreApplication.processEvents()

        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        fake_mono[0] += 0.1
        source.captured.emit((555, 1, 1, fake_mono[0], rgb))
        time.sleep(0.05)
        fake_mono[0] += 0.1
        source.captured.emit((555, 1, 2, fake_mono[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1)
        expected_park = (100 + int(round(861 * 0.14)), 50 + int(round(484 * 0.10)))
        assert parked_positions == [expected_park]
        # No incident snapshot during healthy play.
        assert not any(ev == "autoplay_incident_snapshot" for ev, _ in events)

        # 2. Simulate post-select uncertain_corner stall >= 4.0s -> logs hand_detail and saves 1 JPEG.
        reader.fail = True
        fake_mono[0] += 0.5
        source.captured.emit((555, 1, 3, fake_mono[0], rgb))
        assert _wait_until(lambda: any(ev == "autoplay_turn_wait" for ev, _ in events))
        wait_fields = [fields for ev, fields in events if ev == "autoplay_turn_wait"][-1]
        assert wait_fields["reason"] == "hand:uncertain_corner"
        assert wait_fields["hand_detail"] == "no_table"
        assert not any(ev == "autoplay_incident_snapshot" for ev, _ in events)

        fake_mono[0] += 4.5
        source.captured.emit((555, 1, 4, fake_mono[0], rgb))
        assert _wait_until(lambda: any(ev == "autoplay_incident_snapshot" for ev, _ in events))
        snap_events = [fields for ev, fields in events if ev == "autoplay_incident_snapshot"]
        assert len(snap_events) == 1
        assert snap_events[0]["trigger"] == "turn_wait_stalled"
        assert snap_events[0]["hand_detail"] == "no_table"
        snap_name = str(snap_events[0]["snapshot_file"])

        # Another frame on the same stalled turn must NOT duplicate the incident snapshot.
        fake_mono[0] += 5.0
        source.captured.emit((555, 1, 5, fake_mono[0], rgb))
        time.sleep(0.1)
        assert len([ev for ev, _ in events if ev == "autoplay_incident_snapshot"]) == 1
    finally:
        with closing(session):
            pass

    assert (tmp_path / snap_name).is_file()


def test_autoplay_session_emits_visual_turn_seat_confirm_when_3019_missing() -> None:
    app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    confirm_requests: list[tuple[str, int, bool]] = []
    events: list[tuple[str, dict]] = []
    vm.visualTurnSeatConfirmRequested.connect(
        lambda gid, sv, free: confirm_requests.append((gid, sv, free))
    )

    class LeadButtons:
        def detect(self, _rgb):
            return ActionButtons(play_box=(540, 165, 660, 205), play_enabled=True, layout="lead")

    class EmptyReader:
        def read(self, _rgb):
            return HandReading()

    ref = WindowRef(555, 1, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        EmptyReader(),
        LeadButtons(),
        lambda hwnd, gen, size: ref if hwnd == 555 else None,
        lambda pts, *, guard: None,
        foreground_fn=lambda: 555,
        own_window_fn=lambda _hwnd: False,
        event_callback=lambda ev, fields: events.append((ev, dict(fields))),
    )
    vm.attach_autoplay(session)
    try:
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_table_state({
            "session_id": "s1",
            "game_id": "game-0001",
            "state_version": 2,
            "phase": "active",
            "level": 7,
            "my_seat": -1,
            "seat_confirmed": False,
            "current_seat": 3,
            "first_seat": 3,
            "free_lead": True,
            "trick": 1,
            "hand": [encode_card(1, 3, 0)] * 27,
            "remaining": [27, 27, 27, 27],
            "history": [],
        })
        QCoreApplication.processEvents()
        session.set_enabled(True)
        QCoreApplication.processEvents()
        assert session.needs_frames() is True

        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: len(confirm_requests) == 1)
        assert confirm_requests == [("game-0001", 2, True)]
        assert any(ev == "autoplay_visual_seat_confirm" for ev, _ in events)
    finally:
        with closing(session):
            pass


def test_manual_mode_confirms_first_turn_seat_read_only_and_emits_zero_clicks() -> None:
    app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    confirm_requests: list[tuple[str, int, bool]] = []
    events: list[tuple[str, dict]] = []
    vm.visualTurnSeatConfirmRequested.connect(
        lambda gid, sv, free: confirm_requests.append((gid, sv, free))
    )

    class EmptyReader:
        def read(self, _rgb):
            return HandReading()

    class FollowButtons:
        def detect(self, _rgb):
            return ActionButtons(
                play_box=(540, 165, 660, 205),
                play_enabled=True,
                pass_box=(200, 165, 320, 205),
                pass_enabled=True,
                layout="follow",
            )

    ref = WindowRef(555, 1, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        EmptyReader(),
        FollowButtons(),
        lambda hwnd, gen, size: ref if hwnd == 555 else None,
        lambda pts, *, guard: clicks.append(tuple(pts)),
        foreground_fn=lambda: 555,
        own_window_fn=lambda _hwnd: False,
        event_callback=lambda ev, fields: events.append((ev, dict(fields))),
    )
    vm.attach_autoplay(session)
    try:
        # Auto-play intentionally remains OFF (manual recommendation-only mode).
        assert session.snapshot["enabled"] is False
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_table_state({
            "session_id": "s1",
            "game_id": "game-no3019",
            "state_version": 4,
            "phase": "active",
            "level": 2,
            "my_seat": -1,
            "seat_confirmed": False,
            "current_seat": 1,
            "first_seat": 3,
            "free_lead": False,
            "trick": 1,
            "hand": [encode_card(1, 3, 0)] * 27,
            "remaining": [27, 27, 26, 26],
            "history": [
                {"player": 3, "kind": "play", "cards": [encode_card(1, 5, 0)], "trick": 1},
                {"player": 2, "kind": "pass", "cards": [], "trick": 1},
            ],
        })
        QCoreApplication.processEvents()
        assert session.snapshot["enabled"] is False
        assert session.needs_frames() is True

        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: len(confirm_requests) == 1)
        assert confirm_requests == [("game-no3019", 4, False)]
        assert clicks == []
        assert session.snapshot["enabled"] is False
        assert any(ev == "autoplay_visual_seat_confirm" for ev, _ in events)

        # Once seat is confirmed, manual mode immediately drops frame demand to zero.
        vm.apply_table_state({
            "session_id": "s1",
            "game_id": "game-no3019",
            "state_version": 4,
            "phase": "active",
            "level": 2,
            "my_seat": 1,
            "seat_confirmed": True,
            "current_seat": 1,
            "first_seat": 3,
            "free_lead": False,
            "trick": 1,
            "hand": [encode_card(1, 3, 0)] * 27,
            "remaining": [27, 27, 26, 26],
            "history": [
                {"player": 3, "kind": "play", "cards": [encode_card(1, 5, 0)], "trick": 1},
                {"player": 2, "kind": "pass", "cards": [], "trick": 1},
            ],
        })
        QCoreApplication.processEvents()
        assert session.needs_frames() is False
        assert clicks == []
    finally:
        with closing(session):
            pass


def test_paused_autoplay_bar_shows_prominent_pause_status_and_reopen_button() -> None:
    app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    engine = AutoPlayEngine()
    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)

    class NullReader:
        def read(self, _rgb):
            return HandReading()

    class NullButtons:
        def detect(self, _rgb):
            return ActionButtons()

    session = AutoPlaySession(
        vm,
        source,
        engine,
        NullReader(),
        NullButtons(),
        lambda hwnd, gen, size: ref,
        lambda pts, *, guard: None,
        foreground_fn=lambda: 555,
        own_window_fn=lambda _hwnd: False,
    )
    vm.attach_autoplay(session)
    qml_engine = create_ui(app, vm)
    assert qml_engine.rootObjects()
    root = qml_engine.rootObjects()[0]
    try:
        vm.apply_status({"running": True, "phase": "ready"})
        QCoreApplication.processEvents()
        session.set_enabled(True)
        # Simulate prior plays/rematches followed by a rematch_timeout pause.
        engine._plays = 9
        engine._passes = 8
        engine._no_doubles = 1
        engine._rematches = 1
        engine.pause("rematch_timeout")
        session._publish()
        QCoreApplication.processEvents()

        bar = root.findChild(QObject, "autoplayBar")
        status_txt = root.findChild(QObject, "autoplayStatusText")
        toggle_btn = root.findChild(QObject, "autoplayToggleButton")
        assert bar is not None and status_txt is not None and toggle_btn is not None
        assert bar.property("autoplayPaused") is True
        text = str(status_txt.property("text"))
        assert text.startswith("已暂停 · ")
        assert "换桌" in text
        assert "出 9/过 8" not in text
        assert str(toggle_btn.property("text")).startswith("重新开启 · ")
    finally:
        with closing(session):
            pass
        root.close()
        root.deleteLater()
        qml_engine.deleteLater()
        app.processEvents()


def test_autoplay_lifecycle_single_mode_window_loss_and_reopen_new_hwnd() -> None:
    """End-to-end lifecycle: single-game stop -> client close pauses -> client reopen new HWND resumes."""
    app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    abort_move_flags: list[bool] = []
    fg_hwnd = [555]
    active_ref = [WindowRef(555, 42, (100, 50, 961, 534), 96, 1)]

    class FakeButtons:
        def detect(self, _rgb):
            return ActionButtons(
                no_double_box=(596, 163, 723, 207), no_double_enabled=True, layout="double"
            )

    def fake_click(points, *, guard, abort_on_mouse_move=True):
        assert guard() is True
        abort_move_flags.append(bool(abort_on_mouse_move))
        clicks.append(tuple(points))

    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: HandReading()})(),
        FakeButtons(),
        lambda hwnd, gen, size: active_ref[0] if hwnd == active_ref[0].hwnd else None,
        fake_click,
        hotkey_poll=lambda: False,
        foreground_fn=lambda: fg_hwnd[0],
        own_window_fn=lambda h: h == 999,
    )
    vm.attach_autoplay(session)
    qml_engine = create_ui(app, vm)
    root = qml_engine.rootObjects()[0]
    try:
        # 1. Unified continuous mode + mid-game stop_after_game ("局末停") finishes game 1 and auto-stops cleanly on settlement (no rematch clicks).
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_table_state({
            "session_id": "s1", "game_id": "g1", "state_version": 2,
            "phase": "active", "level": 2, "my_seat": 0,
            "first_seat": 0, "current_seat": 1, "seat_confirmed": True,
            "hand": [encode_card(1, 3, 0)], "remaining": [10, 10, 10, 10], "history": [],
        })
        session.set_enabled(True)
        assert session.snapshot["enabled"] is True
        assert session.snapshot["continue_mode"] == "continuous"
        session.toggle()
        assert session.snapshot["stop_after_game"] is True

        vm.apply_table_state({
            "session_id": "s1", "game_id": "g1", "state_version": 20,
            "phase": "settled", "level": 2, "my_seat": 0,
            "first_seat": 0, "current_seat": -1, "seat_confirmed": True,
            "hand": [], "remaining": [0, 3, 0, 4], "history": [],
        })
        assert _wait_until(lambda: session.snapshot["phase"] == "completed")
        assert session.snapshot["enabled"] is False
        assert len(clicks) == 0
        status_txt = root.findChild(QObject, "autoplayStatusText")
        assert status_txt is not None
        assert "自动停止" in str(status_txt.property("text"))

        # 2. User switches to continuous, re-enables, then CLOSES 大掼蛋 -> immediate window_lost pause!
        session.set_continue_mode("continuous", 0)
        session.set_enabled(True)
        assert session.snapshot["enabled"] is True
        source.waiting.emit("waiting_window")
        assert _wait_until(
            lambda: session.snapshot["enabled"] is False
            and session.snapshot["last_pause_reason"] == "window_lost"
        )
        assert "关闭或最小化" in str(session.snapshot["message"])

        # 3. Guance stays running; user reopens 大掼蛋 with a BRAND-NEW HWND & rect, re-enables,
        #    switches foreground from Guance (999) to new game window (777), and game 2 deals -> clicks 不加倍!
        active_ref[0] = WindowRef(777, 99, (220, 80, 1081, 564), 96, 2)
        fg_hwnd[0] = 999  # Guance currently focused while clicking re-enable
        vm.apply_table_state({
            "session_id": "s1", "game_id": "g2", "state_version": 1,
            "phase": "waiting_start", "level": 3, "my_seat": -1,
            "first_seat": -1, "current_seat": -1, "seat_confirmed": False,
            "hand": [encode_card(1, 3, 0)], "remaining": [27, 27, 27, 27], "history": [],
        })
        session.set_enabled(True)
        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        clock_now[0] = max(clock_now[0], time.monotonic()) + 0.2
        source.captured.emit((777, 2, 1, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "waiting_foreground")

        # User clicks newly reopened 大掼蛋 window (777) -> auto-play seamlessly resumes & clicks 不加倍!
        fg_hwnd[0] = 777
        clock_now[0] += 0.2
        source.captured.emit((777, 2, 2, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.25
        source.captured.emit((777, 2, 3, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["no_doubles"] == 1)
        assert clicks[-1] == ((220 + 659, 80 + 184),)
        assert abort_move_flags == [False]
    finally:
        with closing(session):
            pass
        root.close()
        root.deleteLater()
        qml_engine.deleteLater()
        app.processEvents()


def test_autoplay_pauses_explicitly_on_recoverable_game_sync_error_and_recovers_on_next_deal() -> None:
    app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [100.0]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    events: list[tuple[str, dict]] = []

    class DummyHandReader:
        def read(self, rgb):
            return HandReading()

    class DummyButtonDetector:
        def detect(self, rgb):
            return ActionButtons()

    ref = WindowRef(555, 1, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        DummyHandReader(),
        DummyButtonDetector(),
        lambda hwnd, gen, size: ref if hwnd == 555 else None,
        lambda *args, **kwargs: None,
        foreground_fn=lambda: 555,
        event_callback=lambda ev, payload: events.append((ev, dict(payload))),
    )
    vm.attach_autoplay(session)
    qml_engine = create_ui(app, vm)
    root = qml_engine.rootObjects()[0]
    try:
        vm.apply_status({"running": True, "connected": True, "phase": "ready"})
        vm.apply_table_state({
            "session_id": "s1", "game_id": "game-0037", "state_version": 28,
            "phase": "active", "level": 11, "my_seat": 1, "first_seat": 2,
            "current_seat": 0, "seat_confirmed": True,
            "hand": [encode_card(1, 3, 0)], "remaining": [25, 16, 12, 26], "history": [],
        })
        session.set_continue_mode("continuous", 0)
        session.set_enabled(True)
        assert _wait_until(lambda: session.snapshot["enabled"] is True)

        # Recoverable engine sync error enters phase="game_paused" -> AutoPlay must pause explicitly.
        vm.apply_status({
            "phase": "game_paused",
            "tone": "warning",
            "error_message": "protocol frame rejected",
            "error_code": "protocol_rejected",
            "game_id": "game-0037",
        })
        assert _wait_until(
            lambda: session.snapshot["enabled"] is False
            and session.snapshot["phase"] == "paused"
            and session.snapshot["last_pause_reason"] == "sync_error"
        )
        pause_events = [p for ev, p in events if ev == "autoplay_paused"]
        assert pause_events
        assert pause_events[-1]["reason"] == "sync_error"
        assert pause_events[-1]["game_id"] == "game-0037"

        status_txt = root.findChild(QObject, "autoplayStatusText")
        assert status_txt is not None
        assert "已暂停" in str(status_txt.property("text"))
        assert "本局同步异常" in str(status_txt.property("text"))

        # Next fresh deal resets sync_error latch and lets the user re-enable cleanly.
        vm.apply_table_state({
            "session_id": "s1", "game_id": "game-0038", "state_version": 1,
            "phase": "waiting_start", "level": 2, "my_seat": -1, "first_seat": -1,
            "current_seat": -1, "seat_confirmed": False,
            "hand": [encode_card(1, 3, 0)], "remaining": [27, 27, 27, 27], "history": [],
        })
        vm.apply_status({
            "phase": "waiting_start", "running": True, "connected": True,
            "error_message": "", "error_code": "",
        })
        assert _wait_until(lambda: vm.phase == "waiting_start")
        session.set_enabled(True)
        assert _wait_until(
            lambda: session.snapshot["enabled"] is True
            and session.snapshot["phase"] == "armed"
        )
    finally:
        with closing(session):
            pass
        root.close()
        root.deleteLater()
        qml_engine.deleteLater()
        app.processEvents()


def test_autoplay_captures_post_click_incident_snapshot_on_ack_timeout(tmp_path: Path) -> None:
    from guance.application.autoplay import ACK_TIMEOUT_SECONDS
    from guance.infrastructure.vision.incident_snapshots import IncidentSnapshotStore

    _app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    raised = [False]
    clicks: list[tuple[tuple[int, int], ...]] = []
    events: list[tuple[str, dict]] = []
    vision_calls = {"hand": 0, "btn": 0}

    class CountingHandReader:
        def read(self, _rgb):
            vision_calls["hand"] += 1
            y = 315 if raised[0] else 340
            return HandReading(
                cards=(
                    VisibleCard("3S", raised[0], (200, y, 228, y + 55)),
                    VisibleCard("4H", False, (230, 340, 258, 395)),
                    VisibleCard("5C", False, (260, 340, 288, 395)),
                )
            )

    class CountingButtonDetector:
        def detect(self, _rgb):
            vision_calls["btn"] += 1
            return ActionButtons(play_box=(540, 165, 660, 205), play_enabled=True, layout="lead")

    def fake_click(points, *, guard):
        assert guard() is True
        clicks.append(tuple(points))
        if points == ((100 + 213, 50 + 367),):
            raised[0] = True

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    store = IncidentSnapshotStore(tmp_path, min_interval_seconds=0.0)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        CountingHandReader(),
        CountingButtonDetector(),
        lambda hwnd, gen, size: ref if hwnd == 555 else None,
        fake_click,
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 555,
        incident_store=store,
        event_callback=lambda ev, payload: events.append((ev, dict(payload))),
    )
    vm.attach_autoplay(session)
    try:
        danks_source, view = _make_danks_source(game_id="game-0129", state_version=6)
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_observation({
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": view.state_version,
            "phase": "active",
            "level": view.level,
            "my_seat": 0,
            "current_seat": 0,
            "first_seat": 0,
            "free_lead": True,
            "trick": 1,
            "hand": list(view.hand),
            "remaining": list(view.remaining),
            "history": [],
            "lead_action": None,
            "seat_confirmation_source": "3019",
        })
        vm.apply_advice({
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": view.state_version,
            "request_id": "req-1",
            "status": "ready",
            "candidates": danks_source["result"]["candidates"],
            "elapsed_ms": 12.0,
            "_hand_review_source": danks_source,
        })
        session.set_enabled(True)

        # 1. Select card + submit play (2 clicks total).
        pre_rgb = np.full((484, 861, 3), 20, dtype=np.uint8)
        clock_now[0] = max(clock_now[0], time.monotonic())
        source.captured.emit((555, 1, 1, clock_now[0], pre_rgb))
        time.sleep(0.04)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 2, clock_now[0], pre_rgb))
        assert _wait_until(lambda: len(clicks) == 1)

        clock_now[0] += 0.5
        source.captured.emit((555, 1, 3, clock_now[0], pre_rgb))
        time.sleep(0.04)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 4, clock_now[0], pre_rgb))
        assert _wait_until(lambda: len(clicks) == 2 and engine.needs_ack_watch() is True)
        assert session.needs_frames() is True

        # 2. Emit a distinct post-click frame during awaiting_ack: must cache WITHOUT running vision detectors.
        calls_before = dict(vision_calls)
        post_rgb = np.full((484, 861, 3), (210, 140, 40), dtype=np.uint8)
        clock_now[0] = max(clock_now[0], time.monotonic())
        source.captured.emit((555, 1, 5, clock_now[0], post_rgb))
        assert _wait_until(lambda: session._last_ack_watch_frame is not None)
        assert vision_calls == calls_before

        # 3. No protocol ack arrives -> ack_timeout pauses and writes the post-click incident JPEG (NO re-click!).
        clock_now[0] += ACK_TIMEOUT_SECONDS + 0.2
        assert _wait_until(
            lambda: session.snapshot["enabled"] is False
            and session.snapshot["last_pause_reason"] == "ack_timeout"
        )
        assert len(clicks) == 2
        snap_events = [p for ev, p in events if ev == "autoplay_incident_snapshot"]
        assert snap_events
        snap = snap_events[-1]
        assert snap["trigger"] == "pause_ack_timeout"
        assert snap["reason"] == "ack_timeout"
        assert snap["game_id"] == "game-0129"
        assert snap["state_version"] == 6
        jpg_path = tmp_path / str(snap["snapshot_file"])
        assert _wait_until(lambda: jpg_path.is_file() and jpg_path.stat().st_size > 0)
        assert session._last_ack_watch_frame is None
    finally:
        with closing(session):
            pass


def test_autoplay_session_selective_2x_and_dry_run_qml_end_to_end() -> None:
    app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    events: list[tuple[str, dict[str, object]]] = []

    class DoubleButtonDetector:
        def detect(self, _rgb):
            return ActionButtons(
                no_double_box=(596, 163, 723, 207),
                no_double_enabled=True,
                layout="double",
                double_box=(168, 163, 296, 207),
                double_enabled=True,
                double_guard_reason="",
            )

    class EmptyHandReader:
        def read(self, _rgb):
            return HandReading()

    def fake_click(points, *, guard):
        assert guard() is True
        clicks.append(tuple(points))

    # Build a confirmed 27-card strong hand (Formula-A = 7.45 >= 7.30) for level 2.
    base_strong = [
        encode_card(1, 9, 0), encode_card(2, 9, 0), encode_card(3, 9, 0),
        encode_card(4, 9, 0), encode_card(1, 9, 1),
        encode_card(1, 13, 0), encode_card(2, 13, 0), encode_card(3, 13, 0),
        encode_card(4, 13, 0),
        encode_card(2, 2, 0), encode_card(1, 2, 0), encode_card(0, 15, 0),
    ]
    chosen = set(base_strong)
    rank_used: dict[int, int] = {}
    for c in base_strong:
        if (c >> 4) in (1, 2, 3, 4):
            r = c & 0x0F
            rank_used[r] = rank_used.get(r, 0) + 1
    for rank in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1):
        suits = (1, 3) if (rank % 2 == 1) else (2, 4)
        for suit in suits:
            for copy in (0, 1):
                if len(chosen) >= 27 or rank_used.get(rank, 0) >= 3:
                    break
                code = encode_card(suit, rank, copy)
                if code not in chosen:
                    chosen.add(code)
                    rank_used[rank] = rank_used.get(rank, 0) + 1
    strong_27 = sorted(chosen)
    assert len(strong_27) == 27

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        EmptyHandReader(),
        DoubleButtonDetector(),
        lambda hwnd, gen, size: ref if hwnd == 555 else None,
        fake_click,
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 555,
        event_callback=lambda ev, payload: events.append((ev, dict(payload))),
    )
    vm.attach_autoplay(session)
    try:
        qml_engine = create_ui(app, vm)
        root = qml_engine.rootObjects()[0]
        mode_btn = root.findChild(QObject, "autoplayModeMenuButton")
        assert mode_btn is not None
        assert mode_btn.property("enabled") is False
        assert str(mode_btn.property("text")) == "持续连打 · 强牌2× · 自动队长"
        assert root.findChild(QObject, "autoplayDoubleDryRunMenuItem") is None
        assert root.findChild(QObject, "autoplayDoubleSelectiveMenuItem") is None
        assert root.findChild(QObject, "autoplayNoDoubleMenuItem") is None
        assert root.findChild(QObject, "autoplayDoubleManualMenuItem") is None

        # 1. Internal engine dry-run mode on strong hand -> clicks no_double (659+100), emits dry_run_would_double.
        vm.apply_status({"running": True, "phase": "waiting_start"})
        vm.apply_table_state({
            "session_id": "s-dbl", "game_id": "g-dry", "state_version": 1,
            "phase": "waiting_start", "exchange_status": "none", "level": 2,
            "my_seat": -1, "first_seat": -1, "current_seat": -1, "seat_confirmed": False,
            "hand": strong_27, "remaining": [27, 27, 27, 27], "history": [],
        })
        engine.set_double_mode("selective_2x_dry_run")
        engine.set_enabled(True)
        session._publish()
        app.processEvents()
        assert session.snapshot["double_mode"] == "selective_2x_dry_run"
        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        clock_now[0] = max(clock_now[0], time.monotonic())
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.04)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1)
        # Clicked right-side no_double, NOT left-side double_2x!
        assert clicks[0][0][0] > 700
        dbl_evs = [p for ev, p in events if ev == "autoplay_double_decision"]
        assert len(dbl_evs) == 1
        assert dbl_evs[0]["double_decision"] == "dry_run_would_double"
        assert dbl_evs[0]["clicked_double"] is False
        assert dbl_evs[0]["opening_strength"] == 7.45

        # 2. Re-enabling AutoPlay on new game automatically resets double_mode to live selective_2x -> clicks left-side 加倍x2!
        session.set_enabled(False)
        vm.apply_table_state({
            "session_id": "s-dbl", "game_id": "g-live", "state_version": 1,
            "phase": "waiting_start", "exchange_status": "none", "level": 2,
            "my_seat": -1, "first_seat": -1, "current_seat": -1, "seat_confirmed": False,
            "hand": strong_27, "remaining": [27, 27, 27, 27], "history": [],
        })
        session.set_enabled(True)
        assert session.snapshot["double_mode"] == "selective_2x"
        clock_now[0] = max(clock_now[0] + 0.5, time.monotonic())
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        time.sleep(0.04)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 4, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 2)
        # Clicked left-side 加倍x2 (100 + 231 = 331)!
        assert clicks[1][0] == (100 + 231, 50 + 184)
        dbl_evs = [p for ev, p in events if ev == "autoplay_double_decision"]
        assert len(dbl_evs) == 2
        assert dbl_evs[1]["double_decision"] == "double_2x"
        assert dbl_evs[1]["clicked_double"] is True
        assert dbl_evs[1]["opening_strength"] == 7.45
        assert _wait_until(lambda: session.snapshot["doubles"] == 1)
    finally:
        with closing(session):
            pass


def test_autoplay_bridge_stale_settlement_retries_switch_table_once_and_never_loops() -> None:
    """P1 bridge test: swallowed first '换桌' click triggers exactly one bounded
    retry after >=5s + >=1s stability, then never clicks a 3rd time."""
    from guance.application.autoplay import (
        REMATCH_NEW_GAME_TIMEOUT_SECONDS,
        REMATCH_STALE_RETRY_SECONDS,
        SETTLEMENT_SETTLE_SECONDS,
    )
    from guance.application.rematch_types import Scene

    _app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    events: list[tuple[str, dict]] = []

    again_box = (650, 538, 811, 583)
    switch_box = (316, 538, 478, 583)
    settled_scene = Scene(
        "settlement", button=again_box, reason="verified_again", switch_button=switch_box
    )

    class FakeStaleSettlementDetector:
        def detect(self, _rgb):
            return Scene("other", reason="insufficient_visual")

        def detect_for_autoplay(self, _rgb, cursor_pos=None):
            return settled_scene

    def fake_click(points, *, guard):
        assert guard() is True
        clicks.append(tuple(points))

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: HandReading()})(),
        type("BD", (), {"detect": lambda self, _rgb: ActionButtons()})(),
        lambda hwnd, gen, size: ref,
        fake_click,
        settlement_detector=FakeStaleSettlementDetector(),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 555,
        own_window_fn=lambda _h: False,
        event_callback=lambda ev, fields: events.append((ev, dict(fields))),
    )
    vm.attach_autoplay(session)
    try:
        vm.apply_status({"running": True, "phase": "settled"})
        vm.apply_table_state({
            "session_id": "s-p1", "game_id": "g-zero-bean", "state_version": 60,
            "phase": "settled", "level": 12, "my_seat": 0,
            "first_seat": 0, "current_seat": -1, "seat_confirmed": True,
            "hand": [], "remaining": [0, 2, 0, 5], "history": [],
        })
        session.set_continue_mode("continuous", 0)
        session.set_enabled(True)

        rgb = np.zeros((484, 861, 3), dtype=np.uint8)
        expected_pt = ((100 + (316 + 478 - 1) // 2, 50 + (538 + 583 - 1) // 2),)

        # 1. First verified '换桌' click after >=1.0s stability.
        clock_now[0] = max(clock_now[0], time.monotonic())
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "confirming_settlement")
        clock_now[0] += SETTLEMENT_SETTLE_SECONDS + 0.05
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1)
        assert clicks[0] == expected_pt
        assert _wait_until(lambda: session.snapshot["phase"] == "awaiting_new_game")

        # 2. Still on the same settlement screen after >=5.0s -> 1.0s stability -> 1 retry click.
        clock_now[0] += REMATCH_STALE_RETRY_SECONDS + 0.1
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "confirming_settlement")
        clock_now[0] += SETTLEMENT_SETTLE_SECONDS + 0.05
        source.captured.emit((555, 1, 4, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 2)
        assert clicks[1] == expected_pt

        # 3. Further frames on the same settlement screen NEVER trigger a 3rd click.
        clock_now[0] += 8.0
        source.captured.emit((555, 1, 5, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 2.0
        source.captured.emit((555, 1, 6, clock_now[0], rgb))
        time.sleep(0.08)
        assert len(clicks) == 2

        # 4. Still no new deal past 30s -> cleanly pauses with rematch_timeout.
        clock_now[0] += REMATCH_NEW_GAME_TIMEOUT_SECONDS
        engine.tick()
        assert engine.snapshot()["enabled"] is False
        assert engine.snapshot()["last_pause_reason"] == "rematch_timeout"
    finally:
        with closing(session):
            pass


def test_dual_switch_stop_after_game_and_high_signal_status_bar() -> None:
    """Modern dual-switch dock supports 1st-click stop-after-game, 2nd-click/stopNowButton
    immediate stop, and replaces play/pass counters with progress + opening score telemetry."""
    app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: HandReading()})(),
        type("BD", (), {"detect": lambda self, _rgb: ActionButtons()})(),
        lambda hwnd, gen, size: ref,
        lambda pts, **kw: None,
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 555,
    )
    vm.attach_autoplay(session)
    stop_signals: list[str] = []
    vm.stopRequested.connect(lambda: stop_signals.append("graceful"))
    vm.stopNowRequested.connect(lambda: stop_signals.append("immediate"))
    qml_engine = create_ui(app, vm)
    root = qml_engine.rootObjects()[0]
    try:
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_table_state({
            "session_id": "s-ui", "game_id": "g1", "state_version": 5,
            "phase": "active", "level": 2, "my_seat": 0,
            "first_seat": 0, "current_seat": 1, "seat_confirmed": True,
            "hand": [encode_card(1, 3, 0)], "remaining": [15, 15, 15, 15], "history": [],
        })
        session.set_enabled(True)
        # Simulate plays/passes + opening strength 7.85 doubled 2x.
        engine._plays = 6
        engine._passes = 4
        engine._games_completed = 2
        engine._current_double_decision = "double_2x"
        engine._current_opening_strength = 7.85
        session._publish()
        QCoreApplication.processEvents()

        status_txt = root.findChild(QObject, "autoplayStatusText")
        stop_now_btn = root.findChild(QObject, "stopNowButton")
        assert status_txt is not None and stop_now_btn is not None
        text = str(status_txt.property("text"))
        assert "出 6/过 4" not in text
        assert "已完 2 局" in text
        assert "本局 2× (7.85分)" in text
        assert stop_now_btn.property("visible") is False

        # 1st toggle during active game -> enters stop_after_game (amber) and shows 立即停止!
        session.toggle()
        QCoreApplication.processEvents()
        assert session.snapshot["enabled"] is True
        assert session.snapshot["stop_after_game"] is True
        assert stop_now_btn.property("visible") is True
        assert "本局结束后自动停止" in str(status_txt.property("text"))

        # 2nd toggle -> immediate stop!
        session.toggle()
        QCoreApplication.processEvents()
        assert session.snapshot["enabled"] is False
        assert session.snapshot["stop_after_game"] is False

        # Capture pending stop_after_game automatically arms AutoPlay stop_after_game too!
        session.set_enabled(True)
        vm.apply_status({"running": True, "phase": "ready", "stop_after_game": True})
        QCoreApplication.processEvents()
        assert vm.stopAfterGame is True
        assert session.snapshot["stop_after_game"] is True
        assert stop_now_btn.property("visible") is True

        # Clicking stopNowButton while capture is pending stop emits stopNowRequested!
        stop_now_btn.clicked.emit()
        QCoreApplication.processEvents()
        assert stop_signals == ["immediate"]
    finally:
        with closing(session):
            pass
        from guance.bootstrap import _destroy_qml_engine
        _destroy_qml_engine(app, qml_engine)


def test_autoplay_bridge_arming_stop_after_game_from_guance_refocuses_and_finishes_game() -> None:
    """Clicking Guance UI to arm stop_after_game must NOT pause with window_not_foreground;
    it refocuses the game window, finishes remaining turns, and stops cleanly on settlement.
    """
    from guance.contracts import PublicAction

    _app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    refocused: list[int] = []
    fg_hwnd = [555]  # Starts focused on 大掼蛋

    class FakePassButtons:
        def detect(self, _rgb):
            return ActionButtons(pass_box=(409, 163, 534, 207), pass_enabled=True, layout="forced_pass")

    def fake_refocus(target_hwnd: int) -> bool:
        refocused.append(target_hwnd)
        fg_hwnd[0] = target_hwnd
        return True

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: HandReading(wait_reason="hand_obscured")})(),
        FakePassButtons(),
        lambda hwnd, gen, size: ref,
        lambda pts, *, guard: (assert_true(guard()), clicks.append(tuple(pts))),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: fg_hwnd[0],
        own_window_fn=lambda h: h == 777,
        refocus_fn=fake_refocus,
    )

    def assert_true(value: bool) -> None:
        assert value is True

    vm.attach_autoplay(session)
    try:
        hand = (encode_card(1, 3, 0), encode_card(2, 4, 0), encode_card(3, 5, 0))
        lead1 = PublicAction(
            index=1, player=1, kind="play", cards=(encode_card(1, 13, 0),),
            combo_type=1, next_player=0, trick=5,
        )
        view1 = CanonicalPublicGameView(
            session_id="s-stop", game_id="g-stop", state_version=20,
            my_seat=0, current_seat=0, first_seat=1, partner_seat=2,
            level=2, trick=5, hand=hand, remaining=(3, 10, 10, 10),
            public_history=(lead1,), lead_action=lead1, free_lead=False,
        )
        res1 = CanonicalAdviceResult(
            session_id="s-stop", game_id="g-stop", state_version=20,
            request_id="req-20", status="ready",
            candidates=(
                AdviceCandidate(cards=(), kind="pass", label="过牌", score=1.0, score_kind="danks_v3_logit", rank=1),
            ),
            elapsed_ms=9.0, model_fingerprint="a" * 64, score_kind="danks_v3_logit",
            provider="danks_v3", model_version="v3",
        )
        src1 = {"view": view1.to_dict(), "result": res1.to_dict()}
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_observation({
            "session_id": "s-stop", "game_id": "g-stop", "state_version": 20, "phase": "active",
            "level": 2, "my_seat": 0, "current_seat": 0, "first_seat": 1, "free_lead": False,
            "trick": 5, "hand": list(hand), "remaining": [3, 10, 10, 10],
            "history": [], "lead_action": None, "seat_confirmation_source": "3019",
        })
        vm.apply_advice({
            "session_id": "s-stop", "game_id": "g-stop", "state_version": 20,
            "request_id": "req-20", "status": "ready",
            "candidates": src1["result"]["candidates"], "elapsed_ms": 9.0,
            "_hand_review_source": src1,
        })
        session.set_enabled(True)
        rgb = np.zeros((484, 861, 3), dtype=np.uint8)

        # Turn 1 completes normally while 大掼蛋 is foreground.
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1)

        # Turn 2 begins; user presses mouse down on Guance (fg switches to 777 BEFORE toggle fires).
        lead2 = PublicAction(
            index=2, player=1, kind="play", cards=(encode_card(2, 13, 0),),
            combo_type=1, next_player=0, trick=6,
        )
        view2 = CanonicalPublicGameView(
            session_id="s-stop", game_id="g-stop", state_version=24,
            my_seat=0, current_seat=0, first_seat=1, partner_seat=2,
            level=2, trick=6, hand=hand, remaining=(3, 9, 10, 10),
            public_history=(lead1, lead2), lead_action=lead2, free_lead=False,
        )
        res2 = CanonicalAdviceResult(
            session_id="s-stop", game_id="g-stop", state_version=24,
            request_id="req-24", status="ready",
            candidates=res1.candidates, elapsed_ms=8.0, model_fingerprint="a" * 64,
            score_kind="danks_v3_logit", provider="danks_v3", model_version="v3",
        )
        src2 = {"view": view2.to_dict(), "result": res2.to_dict()}
        vm.apply_observation({
            "session_id": "s-stop", "game_id": "g-stop", "state_version": 24, "phase": "active",
            "level": 2, "my_seat": 0, "current_seat": 0, "first_seat": 1, "free_lead": False,
            "trick": 6, "hand": list(hand), "remaining": [3, 9, 10, 10],
            "history": [], "lead_action": None, "seat_confirmation_source": "3019",
        })
        vm.apply_advice({
            "session_id": "s-stop", "game_id": "g-stop", "state_version": 24,
            "request_id": "req-24", "status": "ready",
            "candidates": src2["result"]["candidates"], "elapsed_ms": 8.0,
            "_hand_review_source": src2,
        })
        fg_hwnd[0] = 777
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "waiting_foreground")
        assert session.snapshot["enabled"] is True
        assert session.snapshot["pauses"] == 0

        # MouseUp triggers toggle() -> arms stop_after_game and refocuses 大掼蛋 (555)!
        session.toggle()
        assert session.snapshot["enabled"] is True
        assert session.snapshot["stop_after_game"] is True
        assert refocused == [555]
        assert fg_hwnd[0] == 555

        # AutoPlay seamlessly finishes Turn 2!
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 4, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 5, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 2)
        assert session.snapshot["pauses"] == 0

        # Game settles -> AutoPlay stops cleanly as completed without clicking 换桌!
        vm.apply_table_state({
            "session_id": "s-stop", "game_id": "g-stop", "state_version": 40,
            "phase": "settled", "level": 2, "my_seat": 0, "first_seat": 1,
            "current_seat": -1, "seat_confirmed": True, "hand": [],
            "remaining": [0, 2, 0, 3], "history": [],
        })
        assert _wait_until(lambda: session.snapshot["phase"] == "completed")
        assert session.snapshot["enabled"] is False
        assert session.snapshot["stop_after_game"] is False
        assert session.snapshot["pauses"] == 0

        # Also verify capture switch stopAfterGame arms AutoPlay stop_after_game & refocuses 大掼蛋!
        vm.apply_table_state({
            "session_id": "s-stop", "game_id": "g-stop-2", "state_version": 2,
            "phase": "active", "level": 3, "my_seat": 0, "first_seat": 0,
            "current_seat": 1, "seat_confirmed": True, "hand": list(hand),
            "remaining": [3, 10, 10, 10], "history": [],
        })
        session.set_enabled(True)
        fg_hwnd[0] = 777
        vm.apply_status({"running": True, "phase": "ready", "stop_after_game": True})
        assert session.snapshot["stop_after_game"] is True
        assert refocused == [555, 555]
        assert fg_hwnd[0] == 555
    finally:
        with closing(session):
            pass


def test_autoplay_bridge_dismisses_two_consecutive_popups_then_switches_table() -> None:
    """Two stacked post-settlement verified popups both dismiss before clicking 换桌."""
    from guance.application.autoplay import POPUP_DISMISS_COOLDOWN_SECONDS
    from guance.application.rematch_types import Scene

    _app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    events: list[tuple[str, dict]] = []
    stage = [0]  # 0=ad_popup, 1=promo_popup, 2=clean settlement

    class FakeTwoPopupDetector:
        def detect(self, _rgb):
            return Scene("other", reason="insufficient_visual")

        def detect_for_autoplay(self, _rgb):
            if stage[0] == 0:
                return Scene("other", button=(643, 116, 667, 140), reason="settlement_ad_popup")
            if stage[0] == 1:
                return Scene("other", button=(1024, 104, 1055, 135), reason="settlement_promo_popup")
            return Scene(
                "settlement",
                button=(650, 538, 811, 583),
                reason="verified_again",
                switch_button=(316, 538, 478, 583),
            )

    def fake_click(points, *, guard):
        assert guard() is True
        clicks.append(tuple(points))
        if points == ((100 + 654, 50 + 127),):
            stage[0] = 1
        elif points == ((100 + 1039, 50 + 119),):
            stage[0] = 2

    ref = WindowRef(555, 42, (100, 50, 1260, 750), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: HandReading()})(),
        type("BD", (), {"detect": lambda self, _rgb: ActionButtons()})(),
        lambda hwnd, gen, size: ref,
        fake_click,
        settlement_detector=FakeTwoPopupDetector(),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 555,
        own_window_fn=lambda _h: False,
        event_callback=lambda ev, fields: events.append((ev, dict(fields))),
    )
    vm.attach_autoplay(session)
    try:
        vm.apply_status({"running": True, "phase": "settled"})
        vm.apply_table_state({
            "session_id": "s-2p", "game_id": "g-2p", "state_version": 50,
            "phase": "settled", "level": 4, "my_seat": 0,
            "first_seat": 0, "current_seat": -1, "seat_confirmed": True,
            "hand": [], "remaining": [0, 3, 0, 4], "history": [],
        })
        session.set_continue_mode("continuous", 0)
        session.set_enabled(True)

        clock_now[0] = max(clock_now[0], time.monotonic())
        rgb = np.zeros((700, 1160, 3), dtype=np.uint8)

        # Popup #1 (ad) -> 2 frames -> clicks first ×.
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1)
        assert stage[0] == 1

        # Popup #2 (promo) after cooldown -> 2 frames -> clicks second ×.
        clock_now[0] += POPUP_DISMISS_COOLDOWN_SECONDS + 0.1
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.1
        source.captured.emit((555, 1, 4, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 2)
        assert stage[0] == 2

        # Clean settlement -> >= SETTLEMENT_SETTLE_SECONDS -> clicks 换桌!
        clock_now[0] += 0.4
        source.captured.emit((555, 1, 5, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += SETTLEMENT_SETTLE_SECONDS + 0.1
        source.captured.emit((555, 1, 6, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["rematches"] == 1)
        assert len(clicks) == 3
        dismiss_events = [f for n, f in events if n == "autoplay_action" and f.get("kind") == "dismiss_popup" and f.get("ok")]
        assert len(dismiss_events) == 2
        assert any(n == "autoplay_action" and f.get("kind") == "rematch" and f.get("ok") for n, f in events)
    finally:
        with closing(session):
            pass

def test_autoplay_focus_forensics_records_pause_detail_to_sqlite_and_never_exposes_title(
    tmp_path,
) -> None:
    """External focus loss pauses immediately with exe/class forensics persisted to turn_telemetry."""
    from guance.application.stats_telemetry_coordinator import StatsTelemetryCoordinator
    from guance.infrastructure.storage import SqliteWinStatsStore

    app = QApplication.instance() or QApplication([])
    _ = app
    vm = GuanceViewModel()
    source = FakeWindowSource()
    engine = AutoPlayEngine()
    events: list[tuple[str, dict]] = []
    store = SqliteWinStatsStore(tmp_path / "guance.db", device_id="1234567890abcdef", device_name="测试机")
    coord = StatsTelemetryCoordinator(
        viewmodel=vm,
        store=store,
        log=None,
        exports_dir=tmp_path / "exports",
        model_identity_provider=lambda: ("danks_v3", "v3", ""),
    )

    def _on_event(ev: str, fields: dict) -> None:
        events.append((ev, dict(fields)))
        coord.record_autoplay_event(ev, fields)

    danks_source, view = _make_danks_source(session_id="s-fg", game_id="g-fg", state_version=4, request_id="r-fg")
    reading = HandReading(
        cards=(
            VisibleCard("3S", True, (200, 315, 228, 370)),
            VisibleCard("4H", False, (230, 340, 258, 395)),
            VisibleCard("5C", False, (260, 340, 288, 395)),
        )
    )
    buttons = ActionButtons(play_box=(540, 165, 660, 205), play_enabled=True, layout="lead")
    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    fg_hwnd = [999]

    def _fake_desc(fg: int, *, game_hwnd: int = 0) -> dict[str, object]:
        assert fg == 999 and game_hwnd == 555
        return {
            "fg_is_zero": False,
            "fg_exe": "WeChat.exe",
            "fg_class": "WeChatMainWndForPC",
            "fg_same_pid": True,
            "fg_overlaps_game": True,
            "fg_minimized": False,
            "summary": "fg=WeChat.exe|cls=WeChatMainWndForPC|same_pid|overlap",
        }

    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: reading})(),
        type("BD", (), {"detect": lambda self, _rgb: buttons})(),
        lambda hwnd, gen, size: ref if hwnd == 555 else None,
        lambda points, *, guard: None,
        hotkey_poll=lambda: False,
        foreground_fn=lambda: fg_hwnd[0],
        own_window_fn=lambda _h: False,
        describe_foreground_fn=_fake_desc,
        event_callback=_on_event,
    )
    vm.attach_autoplay(session)
    try:
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_observation({
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": view.state_version,
            "phase": "active",
            "level": view.level,
            "my_seat": 0,
            "current_seat": 0,
            "first_seat": 0,
            "free_lead": True,
            "seat_confirmed": True,
            "hand": list(view.hand),
            "remaining": list(view.remaining),
            "history": [],
        })
        vm.apply_advice({
            "session_id": view.session_id,
            "game_id": view.game_id,
            "state_version": view.state_version,
            "request_id": "r-fg",
            "status": "ready",
            "provider": "danks_v3",
            "_hand_review_source": danks_source,
            "candidates": danks_source["result"]["candidates"],
        })
        session.set_enabled(True)
        rgb = np.zeros((577, 948, 3), dtype=np.uint8)
        source.captured.emit((555, 1, 1, time.monotonic(), rgb))
        time.sleep(0.05)
        source.captured.emit((555, 1, 2, time.monotonic(), rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "paused")
        snap = session.snapshot
        assert snap["last_pause_reason"] == "window_not_foreground"
        assert snap["last_pause_detail"] == "fg=WeChat.exe|cls=WeChatMainWndForPC|same_pid|overlap"
        assert "WeChat.exe" in str(snap["message"])

        paused_evs = [f for n, f in events if n == "autoplay_paused"]
        assert paused_evs
        assert paused_evs[0]["fg_exe"] == "WeChat.exe"
        assert paused_evs[0]["fg_class"] == "WeChatMainWndForPC"
        assert paused_evs[0]["fg_same_pid"] is True
        assert "window_title" not in paused_evs[0]

        trow = store.database.conn.execute(
            "SELECT autoplay_pause_reason, pause_detail FROM turn_telemetry WHERE session_id = 's-fg' AND game_id = 'g-fg' AND state_version = 4"
        ).fetchone()
        assert trow is not None
        assert trow["autoplay_pause_reason"] == "window_not_foreground"
        assert trow["pause_detail"] == "fg=WeChat.exe|cls=WeChatMainWndForPC|same_pid|overlap"
    finally:
        with closing(session):
            pass
        store.close()


def test_autoplay_transient_blur_grace_recovers_within_450ms_and_pauses_after_timeout() -> None:
    """Brief fg==0 / non-overlapping TextInputHost.exe blur holds passively (<0.45s) then resumes or pauses."""
    from guance.presentation.autoplay_session import TRANSIENT_BLUR_GRACE_SECONDS

    app = QApplication.instance() or QApplication([])
    _ = app
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    events: list[tuple[str, dict]] = []

    danks_source1, view1 = _make_danks_source(session_id="s-grace", game_id="g-grace", state_version=1, request_id="r-grace-1")
    danks_source2, view2 = _make_danks_source(session_id="s-grace", game_id="g-grace", state_version=2, request_id="r-grace-2")
    reading = HandReading(
        cards=(
            VisibleCard("3S", True, (200, 315, 228, 370)),
            VisibleCard("4H", False, (230, 340, 258, 395)),
            VisibleCard("5C", False, (260, 340, 288, 395)),
        )
    )
    buttons = ActionButtons(play_box=(540, 165, 660, 205), play_enabled=True, layout="lead")
    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    fg_hwnd = [0]  # transient fg==0 right as plan is ready

    def _desc_transient(fg: int, *, game_hwnd: int = 0) -> dict[str, object]:
        if fg == 0:
            return {
                "fg_is_zero": True, "fg_exe": "", "fg_class": "",
                "fg_same_pid": False, "fg_overlaps_game": False,
                "fg_minimized": False, "summary": "fg=0(无前台窗口)",
            }
        return {
            "fg_is_zero": False, "fg_exe": "TextInputHost.exe",
            "fg_class": "Windows.UI.Core.CoreWindow",
            "fg_same_pid": False, "fg_overlaps_game": False,
            "fg_minimized": False, "summary": "fg=TextInputHost.exe|cls=Windows.UI.Core.CoreWindow",
        }

    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: reading})(),
        type("BD", (), {"detect": lambda self, _rgb: buttons})(),
        lambda hwnd, gen, size: ref if hwnd == 555 else None,
        lambda points, *, guard: clicks.append(tuple(points)),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: fg_hwnd[0],
        own_window_fn=lambda _h: False,
        describe_foreground_fn=_desc_transient,
        clock_fn=lambda: clock_now[0],
        event_callback=lambda ev, f: events.append((ev, dict(f))),
    )
    vm.attach_autoplay(session)
    try:
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_observation({
            "session_id": view1.session_id,
            "game_id": view1.game_id,
            "state_version": view1.state_version,
            "phase": "active",
            "level": view1.level,
            "my_seat": 0,
            "current_seat": 0,
            "first_seat": 0,
            "free_lead": True,
            "seat_confirmed": True,
            "hand": list(view1.hand),
            "remaining": list(view1.remaining),
            "history": [],
        })
        vm.apply_advice({
            "session_id": view1.session_id,
            "game_id": view1.game_id,
            "state_version": view1.state_version,
            "request_id": "r-grace-1",
            "status": "ready",
            "provider": "danks_v3",
            "_hand_review_source": danks_source1,
            "candidates": danks_source1["result"]["candidates"],
        })
        session.set_enabled(True)
        rgb = np.zeros((577, 948, 3), dtype=np.uint8)
        # 2 stable frames while fg==0 -> enters passive grace (NO pause, NO click!)
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(
            lambda: any(ev == "autoplay_focus_grace" and f.get("reason") == "defer_transient" for ev, f in events)
        )
        assert _wait_until(lambda: session.snapshot["phase"] == "waiting_foreground")
        assert session.snapshot["enabled"] is True
        assert clicks == []

        # Focus returns to game within 0.20s (< 0.45s) -> recovers seamlessly and clicks play!
        clock_now[0] += 0.20
        fg_hwnd[0] = 555
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 4, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1)
        assert any(ev == "autoplay_focus_grace" and f.get("reason") == "recovered" for ev, f in events)

        # Turn 2: non-overlapping TextInputHost.exe lasts >= 0.45s -> MUST hard-pause with detail!
        vm.apply_observation({
            "session_id": view2.session_id,
            "game_id": view2.game_id,
            "state_version": view2.state_version,
            "phase": "active",
            "level": view2.level,
            "my_seat": 0,
            "current_seat": 0,
            "first_seat": 0,
            "free_lead": True,
            "seat_confirmed": True,
            "hand": list(view2.hand),
            "remaining": list(view2.remaining),
            "history": [],
        })
        vm.apply_advice({
            "session_id": view2.session_id,
            "game_id": view2.game_id,
            "state_version": view2.state_version,
            "request_id": "r-grace-2",
            "status": "ready",
            "provider": "danks_v3",
            "_hand_review_source": danks_source2,
            "candidates": danks_source2["result"]["candidates"],
        })
        fg_hwnd[0] = 777  # TextInputHost.exe
        clock_now[0] += 0.10
        source.captured.emit((555, 1, 5, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 6, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "waiting_foreground")
        assert len(clicks) == 1

        clock_now[0] += TRANSIENT_BLUR_GRACE_SECONDS + 0.05
        source.captured.emit((555, 1, 7, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "paused")
        assert session.snapshot["last_pause_reason"] == "window_not_foreground"
        assert "TextInputHost.exe" in str(session.snapshot["last_pause_detail"])
        assert len(clicks) == 1
    finally:
        with closing(session):
            pass

def test_autoplay_team_settlement_clicks_play_again_and_uses_65s_timeout() -> None:
    """Duo team settlement uniformly clicks '再来一局' (button) and allows 65s teammate-ready timeout."""
    from guance.application.autoplay import (
        REMATCH_NEW_GAME_TIMEOUT_SECONDS,
        TEAM_REMATCH_NEW_GAME_TIMEOUT_SECONDS,
    )
    from guance.ports.vision import Scene

    app = QApplication.instance() or QApplication([])
    _ = app
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    team_scene = [
        Scene(
            "settlement",
            button=(488, 416, 605, 449),
            switch_button=(231, 418, 349, 451),
            reason="verified_team_settlement",
        )
    ]

    class TeamDet:
        def detect_for_autoplay(self, _rgb, *, cursor_pos=None):
            return team_scene[0]

        detect = detect_for_autoplay

    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: HandReading()})(),
        type("BD", (), {"detect": lambda self, _rgb: ActionButtons()})(),
        lambda hwnd, gen, size: ref if hwnd == 555 else None,
        lambda points, *, guard: clicks.append(tuple(points)),
        settlement_detector=TeamDet(),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: 555,
        own_window_fn=lambda _h: False,
    )
    vm.attach_autoplay(session)
    try:
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_table_state({
            "session_id": "s-team", "game_id": "g-team-1", "state_version": 1,
            "phase": "active", "level": 2, "my_seat": 0,
            "first_seat": 0, "current_seat": 1, "seat_confirmed": True,
            "hand": [encode_card(1, 3, 0)], "remaining": [1, 1, 1, 1], "history": [],
        })
        session.set_continue_mode("continuous", 0)
        session.set_enabled(True)

        # Game settles -> continuous mode clicks verified '再来一局' (button) for both captain and teammate
        vm.apply_table_state({
            "session_id": "s-team", "game_id": "g-team-1", "state_version": 2,
            "phase": "settled", "level": 2, "my_seat": 0,
            "first_seat": 0, "current_seat": 0, "seat_confirmed": True,
            "hand": [], "remaining": [0, 0, 0, 0], "history": [],
        })
        rgb = np.zeros((577, 948, 3), dtype=np.uint8)
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += SETTLEMENT_SETTLE_SECONDS + 0.1
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["rematches"] == 1)
        assert len(clicks) == 1
        # Clicked center of button ('再来一局': 488..605, 416..449) + window origin (100, 50)
        cx, cy = clicks[0][0]
        assert 100 + 488 <= cx <= 100 + 605
        assert 50 + 416 <= cy <= 50 + 449
        assert "再来一局" in str(session.snapshot["message"])
        assert "换对手" not in str(session.snapshot["message"])

        # Switch to '已准备，等待队友准备' waiting screen: still alive past solo 30s timeout!
        team_scene[0] = Scene("playing", room_name="经典初级场", base_score=1000, reason="team_waiting_ready")
        clock_now[0] += REMATCH_NEW_GAME_TIMEOUT_SECONDS + 5.0
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        time.sleep(0.08)
        assert session.snapshot["enabled"] is True
        assert session.snapshot["phase"] == "awaiting_new_game"

        # Past TEAM_REMATCH_NEW_GAME_TIMEOUT_SECONDS (65s) -> cleanly pauses with teammate timeout!
        clock_now[0] += (TEAM_REMATCH_NEW_GAME_TIMEOUT_SECONDS - REMATCH_NEW_GAME_TIMEOUT_SECONDS) + 1.0
        assert _wait_until(lambda: session.snapshot["phase"] == "paused")
        assert session.snapshot["last_pause_reason"] == "rematch_timeout"
        assert "再来一局" in str(session.snapshot["message"])
        assert "换对手" not in str(session.snapshot["message"])
    finally:
        with closing(session):
            pass


def test_autoplay_wechat_host_focus_recovery_happy_path_and_circuit_breaker() -> None:
    """Unattended WeChatAppEx Chrome_WidgetWin_0 focus steal recovers once safely, then trips breaker."""
    from guance.presentation.autoplay_session import (
        FOCUS_RECOVERY_COOLDOWN_SECONDS,
        FOCUS_RECOVERY_SETTLE_SECONDS,
    )

    app = QApplication.instance() or QApplication([])
    _ = app
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    events: list[tuple[str, dict]] = []
    refocus_calls: list[int] = []
    hit_checks: list[tuple[tuple[int, int], int]] = []

    reading = HandReading(
        cards=(
            VisibleCard("3S", True, (200, 315, 228, 370)),
            VisibleCard("4H", False, (230, 340, 258, 395)),
            VisibleCard("5C", False, (260, 340, 288, 395)),
        )
    )
    buttons = ActionButtons(play_box=(540, 165, 660, 205), play_enabled=True, layout="lead")
    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)
    fg_hwnd = [999]  # WeChatAppEx sibling stole focus

    def _desc_wechat_host(fg: int, *, game_hwnd: int = 0) -> dict[str, object]:
        return {
            "fg_is_zero": False,
            "fg_exe": "WeChatAppEx.exe",
            "fg_class": "Chrome_WidgetWin_0",
            "fg_size": "480x320",
            "fg_same_pid": False,
            "fg_overlaps_game": True,
            "fg_minimized": False,
            "fg_topmost": False,
            "fg_has_title": False,
            "fg_owned_by_game": False,
            "summary": "fg=WeChatAppEx.exe|cls=Chrome_WidgetWin_0|sz=480x320|notitle|overlap",
        }

    def _refocus(hwnd: int) -> bool:
        refocus_calls.append(hwnd)
        fg_hwnd[0] = hwnd
        return True

    def _point_hits(pt: tuple[int, int], hwnd: int) -> bool:
        hit_checks.append((pt, hwnd))
        return True

    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: reading})(),
        type("BD", (), {"detect": lambda self, _rgb: buttons})(),
        lambda hwnd, gen, size: ref if hwnd == 555 else None,
        lambda points, *, guard: clicks.append(tuple(points)),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: fg_hwnd[0],
        own_window_fn=lambda _h: False,
        refocus_fn=_refocus,
        describe_foreground_fn=_desc_wechat_host,
        unattended_check_fn=lambda: True,
        point_hits_game_fn=_point_hits,
        clock_fn=lambda: clock_now[0],
        event_callback=lambda ev, f: events.append((ev, dict(f))),
    )
    vm.attach_autoplay(session)
    rgb = np.zeros((577, 948, 3), dtype=np.uint8)

    def _arm_turn(game_id: str, sv: int, req_id: str) -> None:
        dsrc, vw = _make_danks_source(session_id="s-rec", game_id=game_id, state_version=sv, request_id=req_id)
        vm.apply_observation({
            "session_id": vw.session_id,
            "game_id": vw.game_id,
            "state_version": vw.state_version,
            "phase": "active",
            "level": vw.level,
            "my_seat": 0,
            "current_seat": 0,
            "first_seat": 0,
            "free_lead": True,
            "seat_confirmed": True,
            "hand": list(vw.hand),
            "remaining": list(vw.remaining),
            "history": [],
        })
        vm.apply_advice({
            "session_id": vw.session_id,
            "game_id": vw.game_id,
            "state_version": vw.state_version,
            "request_id": req_id,
            "status": "ready",
            "provider": "danks_v3",
            "_hand_review_source": dsrc,
            "candidates": dsrc["result"]["candidates"],
        })

    try:
        vm.apply_status({"running": True, "phase": "ready"})
        _arm_turn("g-rec-1", 1, "r-rec-1")
        session.set_enabled(True)

        # 1. Two stable frames while WeChatAppEx holds focus -> triggers 6-gate refocus (NO immediate click!).
        clock_now[0] = max(clock_now[0], time.monotonic())
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: any(ev == "autoplay_focus_recovered" for ev, _ in events))
        assert refocus_calls == [555]
        assert len(hit_checks) == 1
        assert clicks == []
        assert session.snapshot["enabled"] is True
        rec_ev = next(f for ev, f in events if ev == "autoplay_focus_recovered")
        assert rec_ev["fg_exe"] == "WeChatAppEx.exe"
        assert rec_ev["fg_class"] == "Chrome_WidgetWin_0"
        assert rec_ev["fg_size"] == "480x320"
        assert rec_ev["fg_topmost"] is False
        assert rec_ev["fg_has_title"] is False
        assert "window_title" not in rec_ev

        # Stale pre-settle frame (< 0.15s) MUST NOT click!
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        time.sleep(0.05)
        assert clicks == []

        # Fresh post-settle frames (>= 0.15s) verify cleanly and click play!
        clock_now[0] += FOCUS_RECOVERY_SETTLE_SECONDS + 0.05
        source.captured.emit((555, 1, 4, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 5, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1)

        # 2. Gate 4 (same-game circuit breaker): 2nd blur in g-rec-1 MUST NOT refocus -> pauses!
        _arm_turn("g-rec-1", 2, "r-rec-2")
        fg_hwnd[0] = 999
        clock_now[0] += 0.10
        source.captured.emit((555, 1, 6, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 7, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "paused")
        assert session.snapshot["last_pause_reason"] == "window_not_foreground"
        assert refocus_calls == [555]
        assert len(clicks) == 1

        # 3. Gate 4 (10-min cooldown across games): g-rec-2 only 120s later MUST NOT refocus -> pauses!
        session.set_enabled(True)
        _arm_turn("g-rec-2", 1, "r-rec-3")
        fg_hwnd[0] = 999
        clock_now[0] += 120.0
        source.captured.emit((555, 1, 8, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 9, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "paused")
        assert refocus_calls == [555]

        # 4. After 600s cooldown on a new game (g-rec-3) -> recovery works again once!
        session.set_enabled(True)
        _arm_turn("g-rec-3", 1, "r-rec-4")
        fg_hwnd[0] = 999
        clock_now[0] += FOCUS_RECOVERY_COOLDOWN_SECONDS + 5.0
        source.captured.emit((555, 1, 10, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 11, clock_now[0], rgb))
        assert _wait_until(lambda: len(refocus_calls) == 2)
        assert session.snapshot["enabled"] is True
    finally:
        with closing(session):
            pass


@pytest.mark.parametrize(
    "case_name,fg_desc,unattended,refocus_ok,point_hits",
    [
        (
            "gate1_non_wechat_app",
            {
                "fg_is_zero": False, "fg_exe": "chrome.exe", "fg_class": "Chrome_WidgetWin_1",
                "fg_size": "1200x800", "fg_same_pid": False, "fg_overlaps_game": True,
                "fg_minimized": False, "fg_topmost": False, "fg_has_title": True,
                "fg_owned_by_game": False, "summary": "fg=chrome.exe|cls=Chrome_WidgetWin_1|overlap",
            },
            True, True, True,
        ),
        (
            "gate2_human_active",
            {
                "fg_is_zero": False, "fg_exe": "WeChatAppEx.exe", "fg_class": "Chrome_WidgetWin_0",
                "fg_size": "480x320", "fg_same_pid": False, "fg_overlaps_game": True,
                "fg_minimized": False, "fg_topmost": False, "fg_has_title": False,
                "fg_owned_by_game": False, "summary": "fg=WeChatAppEx.exe|cls=Chrome_WidgetWin_0|overlap",
            },
            False, True, True,
        ),
        (
            "gate3_topmost_modal",
            {
                "fg_is_zero": False, "fg_exe": "WeChatAppEx.exe", "fg_class": "Chrome_WidgetWin_0",
                "fg_size": "480x320", "fg_same_pid": False, "fg_overlaps_game": True,
                "fg_minimized": False, "fg_topmost": True, "fg_has_title": True,
                "fg_owned_by_game": False,
                "summary": "fg=WeChatAppEx.exe|cls=Chrome_WidgetWin_0|sz=480x320|topmost|titled|overlap",
            },
            True, True, True,
        ),
        (
            "gate5_refocus_rejected",
            {
                "fg_is_zero": False, "fg_exe": "WeChatAppEx.exe", "fg_class": "Chrome_WidgetWin_0",
                "fg_size": "480x320", "fg_same_pid": False, "fg_overlaps_game": True,
                "fg_minimized": False, "fg_topmost": False, "fg_has_title": False,
                "fg_owned_by_game": False, "summary": "fg=WeChatAppEx.exe|cls=Chrome_WidgetWin_0|overlap",
            },
            True, False, True,
        ),
        (
            "gate5_point_occluded",
            {
                "fg_is_zero": False, "fg_exe": "WeChatAppEx.exe", "fg_class": "Chrome_WidgetWin_0",
                "fg_size": "480x320", "fg_same_pid": False, "fg_overlaps_game": True,
                "fg_minimized": False, "fg_topmost": False, "fg_has_title": False,
                "fg_owned_by_game": False, "summary": "fg=WeChatAppEx.exe|cls=Chrome_WidgetWin_0|overlap",
            },
            True, True, False,
        ),
    ],
)
def test_autoplay_wechat_host_focus_recovery_fails_closed_on_negative_gates(
    case_name: str,
    fg_desc: dict[str, object],
    unattended: bool,
    refocus_ok: bool,
    point_hits: bool,
) -> None:
    """Every single safety gate failure MUST fail closed immediately to pause with zero clicks."""
    app = QApplication.instance() or QApplication([])
    _ = app
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    events: list[tuple[str, dict]] = []
    refocus_calls: list[int] = []
    fg_hwnd = [999]

    reading = HandReading(
        cards=(
            VisibleCard("3S", True, (200, 315, 228, 370)),
            VisibleCard("4H", False, (230, 340, 258, 395)),
            VisibleCard("5C", False, (260, 340, 288, 395)),
        )
    )
    buttons = ActionButtons(play_box=(540, 165, 660, 205), play_enabled=True, layout="lead")
    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)

    def _refocus(hwnd: int) -> bool:
        refocus_calls.append(hwnd)
        if refocus_ok:
            fg_hwnd[0] = hwnd
            return True
        return False

    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: reading})(),
        type("BD", (), {"detect": lambda self, _rgb: buttons})(),
        lambda hwnd, gen, size: ref if hwnd == 555 else None,
        lambda points, *, guard: clicks.append(tuple(points)),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: fg_hwnd[0],
        own_window_fn=lambda _h: False,
        refocus_fn=_refocus,
        describe_foreground_fn=lambda _fg, *, game_hwnd=0: dict(fg_desc),
        unattended_check_fn=lambda: unattended,
        point_hits_game_fn=lambda _pt, _h: point_hits,
        clock_fn=lambda: clock_now[0],
        event_callback=lambda ev, f: events.append((ev, dict(f))),
    )
    vm.attach_autoplay(session)
    try:
        dsrc, vw = _make_danks_source(
            session_id="s-neg", game_id=f"g-{case_name}", state_version=1, request_id=f"r-{case_name}"
        )
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_observation({
            "session_id": vw.session_id,
            "game_id": vw.game_id,
            "state_version": vw.state_version,
            "phase": "active",
            "level": vw.level,
            "my_seat": 0,
            "current_seat": 0,
            "first_seat": 0,
            "free_lead": True,
            "seat_confirmed": True,
            "hand": list(vw.hand),
            "remaining": list(vw.remaining),
            "history": [],
        })
        vm.apply_advice({
            "session_id": vw.session_id,
            "game_id": vw.game_id,
            "state_version": vw.state_version,
            "request_id": f"r-{case_name}",
            "status": "ready",
            "provider": "danks_v3",
            "_hand_review_source": dsrc,
            "candidates": dsrc["result"]["candidates"],
        })
        session.set_enabled(True)
        rgb = np.zeros((577, 948, 3), dtype=np.uint8)
        clock_now[0] = max(clock_now[0], time.monotonic())
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "paused")
        assert session.snapshot["last_pause_reason"] == "window_not_foreground"
        assert clicks == []
        assert not any(ev == "autoplay_focus_recovered" for ev, _ in events)
        if case_name in ("gate1_non_wechat_app", "gate2_human_active", "gate3_topmost_modal"):
            assert refocus_calls == []
        if case_name == "gate3_topmost_modal":
            assert "topmost" in str(session.snapshot["last_pause_detail"])
            paused_ev = next(f for ev, f in events if ev == "autoplay_paused")
            assert paused_ev.get("fg_topmost") is True
    finally:
        with closing(session):
            pass


def test_autoplay_arm_returns_focus_taskbar_grace_and_preclick_occlusion_guard() -> None:
    """Verify:
    1. Arming auto-play while Guance is focused returns focus to verified game HWND.
    2. Brief non-overlapping taskbar (Shell_TrayWnd) blur transitioning into Guance holds in
       waiting_foreground instead of pausing; transitioning to an external app still pauses.
    3. Pre-click occlusion by Guance's own window or external window blocks clicks with window_occluded.
    """
    _app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    source.current_hwnd = 555  # type: ignore[attr-defined]
    clock_now = [time.monotonic()]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    events: list[tuple[str, dict]] = []
    refocus_calls: list[int] = []
    fg_hwnd = [777]  # starts focused on Guance's own window
    occlusion_state = [(True, 555)]

    reading = HandReading(
        cards=(
            VisibleCard("3S", True, (200, 315, 228, 370)),
            VisibleCard("4H", False, (230, 340, 258, 395)),
            VisibleCard("5C", False, (260, 340, 288, 395)),
        )
    )
    buttons = ActionButtons(play_box=(540, 165, 660, 205), play_enabled=True, layout="lead")
    ref = WindowRef(555, 42, (100, 50, 961, 534), 96, 1)

    def _refocus(hwnd: int) -> bool:
        refocus_calls.append(hwnd)
        fg_hwnd[0] = hwnd
        return True

    def _describe_fg(fg: int, *, game_hwnd: int = 0) -> dict[str, object]:
        if fg == 880:  # Windows taskbar Shell_TrayWnd (non-overlapping)
            return {
                "fg_is_zero": False,
                "fg_exe": "explorer.exe",
                "fg_class": "Shell_TrayWnd",
                "fg_size": "1920x48",
                "fg_same_pid": False,
                "fg_overlaps_game": False,
                "fg_minimized": False,
                "fg_topmost": True,
                "fg_has_title": False,
                "fg_owned_by_game": False,
                "summary": "fg=explorer.exe|cls=Shell_TrayWnd|sz=1920x48|topmost",
            }
        return {
            "fg_is_zero": False,
            "fg_exe": "chrome.exe",
            "fg_class": "Chrome_WidgetWin_1",
            "fg_size": "1200x800",
            "fg_same_pid": False,
            "fg_overlaps_game": True,
            "fg_minimized": False,
            "fg_topmost": False,
            "fg_has_title": True,
            "fg_owned_by_game": False,
            "summary": "fg=chrome.exe|cls=Chrome_WidgetWin_1|overlap",
        }

    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: reading})(),
        type("BD", (), {"detect": lambda self, _rgb: buttons})(),
        lambda hwnd, gen, size: ref,
        lambda pts, **_kw: clicks.append(tuple(pts)) or len(pts),
        foreground_fn=lambda: fg_hwnd[0],
        own_window_fn=lambda h: h == 777,
        refocus_fn=_refocus,
        describe_foreground_fn=_describe_fg,
        point_occlusion_fn=lambda _pt, _h: occlusion_state[0],
        clock_fn=lambda: clock_now[0],
        event_callback=lambda ev, f: events.append((ev, dict(f))),
    )
    vm.attach_autoplay(session)
    try:
        dsrc, vw = _make_danks_source(session_id="s-ux4", game_id="g-ux4", state_version=1, request_id="r-ux4")
        vm.apply_status({"running": True, "phase": "ready"})
        vm.apply_observation({
            "session_id": vw.session_id,
            "game_id": vw.game_id,
            "state_version": vw.state_version,
            "phase": "active",
            "level": vw.level,
            "my_seat": 0,
            "current_seat": 0,
            "first_seat": 0,
            "free_lead": True,
            "seat_confirmed": True,
            "hand": list(vw.hand),
            "remaining": list(vw.remaining),
            "history": [],
        })
        vm.apply_advice({
            "session_id": vw.session_id,
            "game_id": vw.game_id,
            "state_version": vw.state_version,
            "request_id": "r-ux4",
            "status": "ready",
            "provider": "danks_v3",
            "_hand_review_source": dsrc,
            "candidates": dsrc["result"]["candidates"],
        })

        # 1. Arming auto-play while Guance (777) holds focus hands focus back to 大掼蛋 (555).
        session.set_enabled(True)
        assert session.snapshot["enabled"] is True
        assert refocus_calls == [555]
        assert fg_hwnd[0] == 555

        rgb = np.zeros((577, 948, 3), dtype=np.uint8)
        clock_now[0] = max(clock_now[0], time.monotonic())

        # 2. Taskbar (880) transient blur -> transitions cleanly into own window (777) -> waiting_foreground (no pause).
        fg_hwnd[0] = 880
        source.captured.emit((555, 1, 1, clock_now[0], rgb))
        time.sleep(0.04)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 2, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "waiting_foreground")
        assert session.snapshot["enabled"] is True
        assert clicks == []

        fg_hwnd[0] = 777
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 3, clock_now[0], rgb))
        time.sleep(0.05)
        assert session.snapshot["enabled"] is True
        assert session.snapshot["phase"] == "waiting_foreground"

        # 3. Return to game (555), but Guance's own topmost window (777) occludes click point -> window_occluded!
        fg_hwnd[0] = 555
        occlusion_state[0] = (False, 777)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 4, clock_now[0], rgb))
        time.sleep(0.05)
        clock_now[0] += 0.05
        source.captured.emit((555, 1, 5, clock_now[0], rgb))
        assert _wait_until(lambda: session.snapshot["phase"] == "paused")
        assert session.snapshot["last_pause_reason"] == "window_occluded"
        assert "贴靠大掼蛋旁" in str(session.snapshot["message"])
        assert clicks == []
        assert any(
            ev == "autoplay_action" and f.get("error") == "window_occluded" and f.get("blocked_by_own_window") is True
            for ev, f in events
        )
    finally:
        with closing(session):
            pass


def test_autoplay_one_click_starts_capture_handles_consent_cancel_and_captain_bridge() -> None:
    """Clicking AutoPlay while idle auto-starts capture & arms on ready; captain detection routes '换对手' vs '再来一局'."""
    from PySide6.QtCore import QMetaObject, Qt
    from guance.ports.vision import Scene

    app = QApplication.instance() or QApplication([])
    vm = GuanceViewModel()
    source = FakeWindowSource()
    clock_now = [max(3000.0, time.monotonic())]
    engine = AutoPlayEngine(clock=lambda: clock_now[0])
    clicks: list[tuple[tuple[int, int], ...]] = []
    captain_signal_mode = ["teammate_not_captain"]
    again_box = (488, 416, 605, 449)
    switch_box = (231, 418, 349, 451)
    team_scene = [
        Scene(
            "settlement",
            button=again_box,
            switch_button=switch_box,
            reason="verified_team_settlement",
        )
    ]

    class _CaptainSettlementDetector:
        def detect_for_autoplay(self, rgb, *, cursor_pos=None):
            return team_scene[0]

        def detect_teammate_captain(self, rgb):
            return captain_signal_mode[0]

    start_requests: list[int] = []
    vm.startRequested.connect(lambda: start_requests.append(1))
    refocus_calls: list[int] = []
    fg_hwnd = [555]
    ref = WindowRef(555, 42, (100, 50, 1048, 627), 96, 1)

    session = AutoPlaySession(
        vm,
        source,
        engine,
        type("HR", (), {"read": lambda self, _rgb: HandReading()})(),
        type("BD", (), {"detect": lambda self, _rgb: ActionButtons()})(),
        lambda hwnd, gen, size: ref,
        lambda pts, **_kw: clicks.append(tuple(pts)) or len(pts),
        settlement_detector=_CaptainSettlementDetector(),
        hotkey_poll=lambda: False,
        foreground_fn=lambda: fg_hwnd[0],
        own_window_fn=lambda h: h == 777,
        refocus_fn=lambda h: (refocus_calls.append(h), fg_hwnd.__setitem__(0, h), True)[-1],
        clock_fn=lambda: clock_now[0],
    )
    session.set_continue_mode("continuous", 0)
    vm.attach_autoplay(session)
    qml_engine = create_ui(app, vm)
    try:
        root = qml_engine.rootObjects()[0]
        toggle_btn = root.findChild(QObject, "autoplayToggleButton")
        consent_dlg = root.findChild(QObject, "consentDialog")
        cancel_btn = root.findChild(QObject, "cancelConsentButton")
        assert toggle_btn is not None and consent_dlg is not None and cancel_btn is not None

        def _click(item: QObject) -> None:
            assert QMetaObject.invokeMethod(item, "click", Qt.ConnectionType.DirectConnection)

        # 1. Idle with UNTRUSTED certificate -> clicking Auto queues pending_arm and opens ConsentDialog.
        vm.apply_status({"phase": "idle", "running": False, "busy": False, "certificate_state": "missing"})
        QCoreApplication.processEvents()
        assert toggle_btn.property("enabled") is True
        _click(toggle_btn)
        QCoreApplication.processEvents()
        assert session.snapshot["pending_arm"] is True
        assert session.snapshot["enabled"] is False
        assert start_requests == []
        assert consent_dlg.property("visible") is True

        # Rejecting/cancelling ConsentDialog immediately clears pending_arm with zero side effects.
        _click(cancel_btn)
        QCoreApplication.processEvents()
        assert _wait_until(lambda: session.snapshot["pending_arm"] is False, timeout=1.0)
        assert session.snapshot["enabled"] is False
        assert start_requests == []

        # 2. Idle with TRUSTED certificate -> clicking Auto emits startRequested and arms automatically when running=True.
        vm.apply_status({"phase": "idle", "running": False, "busy": False, "certificate_state": "trusted"})
        QCoreApplication.processEvents()
        _click(toggle_btn)
        QCoreApplication.processEvents()
        assert session.snapshot["pending_arm"] is True
        assert len(start_requests) == 1

        # Capture error clears pending_arm cleanly.
        vm.apply_status({"phase": "error", "running": False, "busy": False, "error_message": "port busy"})
        QCoreApplication.processEvents()
        assert session.snapshot["pending_arm"] is False
        assert session.snapshot["enabled"] is False

        # Retry 1-click Auto -> capture enters preparing then waiting (running=True) -> auto-arms!
        _click(toggle_btn)
        QCoreApplication.processEvents()
        assert session.snapshot["pending_arm"] is True
        assert len(start_requests) == 2
        vm.apply_status({"phase": "preparing", "running": False, "busy": True})
        QCoreApplication.processEvents()
        assert session.snapshot["pending_arm"] is True
        vm.apply_status({"phase": "waiting", "running": True, "busy": False})
        QCoreApplication.processEvents()
        assert session.snapshot["pending_arm"] is False
        assert session.snapshot["enabled"] is True

        # 3. End-to-end captain bridge: active game frames classify captain -> settlement clicks '换对手' (switch_button)!
        vm.apply_observation({
            "session_id": "s-cap-br",
            "game_id": "g-cap-br-1",
            "state_version": 2,
            "phase": "active",
            "level": 5,
            "my_seat": 0,
            "first_seat": 0,
            "current_seat": 1,
            "hand": list(range(0x11, 0x11 + 10)),
            "remaining": [27, 27, 27, 27],
            "history": [],
            "seat_confirmed": True,
        })
        QCoreApplication.processEvents()
        assert session.needs_frames() is True
        rgb = np.zeros((577, 948, 3), dtype=np.uint8)
        for seq in range(1, 5):
            clock_now[0] = max(clock_now[0] + 0.05, time.monotonic())
            source.captured.emit((555, 1, seq, clock_now[0], rgb))
            time.sleep(0.04)
        assert _wait_until(lambda: session.snapshot["detected_team_role"] == "captain")

        vm.apply_observation({
            "session_id": "s-cap-br",
            "game_id": "g-cap-br-1",
            "state_version": 80,
            "phase": "settled",
            "level": 5,
            "my_seat": 0,
            "first_seat": 0,
            "current_seat": -1,
            "hand": [],
            "remaining": [0, 2, 0, 3],
            "history": [],
            "seat_confirmed": True,
        })
        QCoreApplication.processEvents()

        # Emit 2 settlement frames separated by >=SETTLEMENT_SETTLE_SECONDS to trigger captain click on '换对手'.
        source.captured.emit((555, 1, 10, clock_now[0], rgb))
        time.sleep(0.06)
        clock_now[0] += SETTLEMENT_SETTLE_SECONDS + 0.1
        source.captured.emit((555, 1, 11, clock_now[0], rgb))
        assert _wait_until(lambda: len(clicks) == 1, timeout=2.5)
        sx, sy = clicks[0][0]
        assert 100 + switch_box[0] <= sx <= 100 + switch_box[2]
        assert 50 + switch_box[1] <= sy <= 50 + switch_box[3]
        assert _wait_until(lambda: "换对手" in str(session.snapshot["message"]), timeout=1.5)
    finally:
        with closing(session):
            qml_engine.deleteLater()
            QCoreApplication.processEvents()
