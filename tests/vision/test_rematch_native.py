"""Settlement dispatch tests. Native messages can only reach a window created by this test."""

from __future__ import annotations

import os
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from guance.application.rematch_types import DispatchResult, FrameObservation, Scene, WindowRef
from guance.infrastructure.windows import rematch_input as native

windows = pytest.mark.skipif(sys.platform != "win32", reason="uses native Windows APIs")
SIZE = (160, 96)
BOX = (70, 50, 130, 80)
SETTLED = Scene("settlement", BOX, room_name="经典中级场", base_score=60)
WINDOW = WindowRef(111, 42, (-900, 20, -740, 116), 144, 7)


def _pixels():
    surface = np.zeros((96, 160, 3), np.uint8)
    surface[50:80, 70:130] = [231, 79, 13]
    return surface


class FixtureDetector:
    """Independently read the colored fixture's full RGB image, including the non-button area."""

    def __init__(self):
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        assert not image.flags.writeable
        assert image.flags.c_contiguous
        expected = _pixels()
        expected[:4, :6] = image[:4, :6]  # known animation margin of the private fixture
        if np.array_equal(image, expected):
            return SETTLED
        return Scene("other")


class Port:
    def __init__(self, patch):
        self.now = 100.0
        self.frame = FrameObservation(WINDOW, 3, 99.98, SIZE, SETTLED)
        self.detector = FixtureDetector()
        self.driver = native.WindowsRematchInput(self.detector)
        self.target = native._Recipient(222, 999, (99, 64), 77, 4)
        self.pixels = _pixels()
        self.messages = []
        self.cancels = []
        self.reads = 0
        self.patch_reads = 0
        patch.setattr(native, "sys", SimpleNamespace(platform="win32"))
        patch.setattr(native, "monotonic", lambda: self.now)
        patch.setattr(native, "_dpi_context", lambda ctx: nullcontext())
        patch.setattr(native, "_recipient", lambda frame, allow_capture=None: self.target)
        gui = SimpleNamespace(GetForegroundWindow=lambda: self.frame.window.hwnd,
                              WindowFromPoint=lambda point: self.target.hwnd)
        patch.setattr(native, "win32gui", gui, raising=False)
        patch.setattr(native, "_input_tick", lambda _: self.target.input_tick)
        patch.setattr(native, "_cancel_press", self.cancel)
        patch.setattr(native, "_screen", self.screen)
        patch.setattr(native, "_button_message", self.message)
        patch.setattr(native.mouse_input, "key_pressed", lambda vk: False)
        patch.setattr(native.mouse_input, "check_user_interrupt", lambda *a, **kw: "")
        patch.setattr(native.mouse_input, "get_cursor_pos", lambda: (0, 0))
        patch.setattr(native.mouse_input, "cursor_near", lambda *a, **kw: True)
        patch.setattr(native.mouse_input, "move_to", lambda x, y: None)

    def screen(self, rect):
        if rect == self.frame.window.rect:
            self.reads += 1
            return self.pixels.copy()
        assert native._inside(rect, self.frame.window.rect)
        self.patch_reads += 1
        ox, oy = self.frame.window.rect[:2]
        l, t, r, b = rect
        return self.pixels[t-oy:b-oy, l-ox:r-ox].copy()

    def message(self, target, down):
        self.messages.append((target, down))
        return True

    def cancel(self, frame, target):
        self.cancels.append(target)
        return True

    def send(self, guard=lambda: True, frame=None):
        return self.driver.click_again(self.frame if frame is None else frame, guard)


@pytest.fixture
def port(monkeypatch):
    return Port(monkeypatch)


def test_one_bound_pair_and_no_duplicate_or_older_frame(port):
    assert port.send() == DispatchResult("sent")
    assert port.detector.calls == 2 and port.reads == 3 and port.patch_reads == 1
    assert port.messages == [(port.target, True), (port.target, False)]
    assert port.send().reason == "frame_already_used"
    assert port.send(frame=replace(port.frame, captured_at=99.9, seq=2)).status == "not_sent"
    assert len(port.messages) == 2


@pytest.mark.parametrize("fields", [
    {"captured_at": 98.49}, {"captured_at": 100.1}, {"captured_at": float("nan")},
    {"captured_at": float("inf")}, {"seq": -1}, {"size": (0, 96)}, {"size": (160, 95)},
    {"scene": Scene("playing", BOX)}, {"scene": Scene("other", BOX)},
    {"scene": Scene("settlement")}, {"scene": Scene("settlement", (-1, 50, 130, 80))},
    {"scene": Scene("settlement", (70, 50, 161, 80))}, {"scene": Scene("settlement", (4, 4, 4, 6))},
    {"scene": Scene("settlement", (4, 4, 5, 5))},
    {"scene": Scene("settlement", (True, 50, 130, 80))}, {"window": replace(WINDOW, hwnd=0)},
    {"window": replace(WINDOW, generation=-1)}, {"window": replace(WINDOW, dpi=0)},
])
def test_invalid_observation_never_reads_or_sends(port, fields):
    assert port.send(frame=replace(port.frame, **fields)).status == "not_sent"
    assert port.reads == 0 and port.messages == []


@pytest.mark.parametrize("scene", [
    Scene("other", reason="popup"), Scene("other", reason="replay"), Scene("playing"),
    Scene("room"), Scene("settlement"), replace(SETTLED, button=(71, 50, 131, 80)),
    replace(SETTLED, base_score=120), replace(SETTLED, room_name="经典高级场"),
    replace(SETTLED, reason="replay"),
])
def test_live_detector_supersedes_the_earlier_scene(port, monkeypatch, scene):
    monkeypatch.setattr(port.detector, "detect", lambda rgb: scene)
    assert port.send() == DispatchResult("not_sent", "settlement_changed")
    assert port.messages == []


def test_popup_during_recognition_even_outside_the_button(port, monkeypatch):
    original_detect = port.detector.detect

    def detect(before):
        result = original_detect(before)
        port.pixels[5, 8] = 123
        return result

    monkeypatch.setattr(port.detector, "detect", detect)
    assert port.send() == DispatchResult("not_sent", "settlement_changed")
    assert port.messages == []
    assert port.send().reason == "frame_already_used"


@pytest.mark.parametrize("change", ["contact", "glyph", "countdown"])
def test_click_region_and_animated_margin_are_checked_separately(port, monkeypatch, change):
    def screen(rect):
        pixels = port.screen(rect)
        if rect == port.frame.window.rect and port.reads > 1:
            if change == "contact":
                pixels[64, 99] = 0
            elif change == "glyph":
                pixels[53:59, 73:82] = 0
            else:
                pixels[:4, :6] = 20 * port.reads
        return pixels

    monkeypatch.setattr(native, "_screen", screen)
    if change != "countdown":
        # Even an overconfident detector cannot legitimize a changed glyph or contact point.
        monkeypatch.setattr(port.detector, "detect", lambda rgb: SETTLED)
    result = port.send()
    if change == "countdown":
        assert result.status == "sent" and port.detector.calls == 2
    else:
        assert result == DispatchResult("not_sent", "button_changed") and port.messages == []


@pytest.mark.parametrize("issue", ["shape", "dtype", "detector_exception", "expired"])
def test_last_read_failure_and_time_spent_in_detector(port, monkeypatch, issue):
    if issue == "shape":
        port.pixels = port.pixels[1:, :, :]
    elif issue == "dtype":
        port.pixels = port.pixels.astype(np.float32)
    else:
        def detect(image):
            if issue == "detector_exception":
                raise RuntimeError("private exception details")
            port.now += 2
            return SETTLED

        monkeypatch.setattr(port.detector, "detect", detect)
    result = port.send()
    assert result.status == "not_sent" and port.cancels == []
    assert "private" not in result.reason
    assert port.messages == []


@pytest.mark.parametrize("field,value", [
    ("hwnd", 777), ("thread", 888), ("client", (99, 65)), ("monitor", 45), ("input_tick", 9),
])
def test_recipient_or_user_activity_changes_at_last_guard(port, field, value):
    calls = 0

    def guard():
        nonlocal calls
        calls += 1
        if calls == 3:
            port.target = replace(port.target, **{field: value})
        return True

    assert port.send(guard) == DispatchResult("not_sent", "target_changed")
    assert port.messages == []


@pytest.mark.parametrize("change", ["patch", "slow_guard"])
def test_last_moment_repaint_or_slow_final_guard_cannot_submit(port, change):
    def guard():
        if port.reads == 2:
            if change == "patch":
                port.pixels[64, 99] = 0
            else:
                port.now += 0.27
        return True

    result = port.send(guard)
    assert result == DispatchResult("not_sent", "button_changed" if change == "patch" else
                                   "stale_final_read")
    assert port.messages == []


@pytest.mark.parametrize("when", [1, 2, 3, 4, 5, 6, 7])
def test_stop_at_each_guard(port, when):
    calls = 0

    def guard():
        nonlocal calls
        calls += 1
        return calls < when

    assert port.send(guard).status == ("not_sent" if when <= 4 else "uncertain")
    assert port.messages == ([] if when <= 4 else [(port.target, True)])


@pytest.mark.parametrize("stage", ["down_false", "down_throw", "up_false", "up_throw", "popup"])
def test_partial_delivery_is_uncertain_and_never_retried(port, monkeypatch, stage):
    def message(target, down):
        port.message(target, down)
        if stage == "popup":
            port.pixels[:] = 128
            return True
        if stage.startswith("down" if down else "up"):
            if stage.endswith("throw"):
                raise OSError("private details")
            return False
        return True

    monkeypatch.setattr(native, "_button_message", message)
    assert port.send().status == "uncertain"
    expected = [(port.target, True)]
    if stage.startswith("up"):
        expected.append((port.target, False))
    assert port.messages == expected
    assert port.cancels == [port.target]
    assert port.send().reason == "previous_delivery_uncertain"
    assert port.send(frame=replace(port.frame, captured_at=99.99, seq=4)).reason == (
        "previous_delivery_uncertain"
    )
    assert port.messages == expected


@pytest.mark.parametrize("feedback", ["darken", "shrink_halo"])
def test_pressed_button_visual_feedback_after_down_completes_click(port, monkeypatch, feedback):
    def message(target, down):
        port.message(target, down)
        if down:
            if feedback == "darken":
                port.pixels[50:80, 70:130] = [120, 40, 6]
            else:
                # Button shrinks slightly and draws a pressed highlight halo around its edge.
                port.pixels[47:83, 66:134] = [180, 70, 20]
                port.pixels[53:77, 74:126] = [140, 45, 8]
        return True

    monkeypatch.setattr(native, "_button_message", message)
    assert port.send() == DispatchResult("sent")
    assert port.messages == [(port.target, True), (port.target, False)]
    assert port.cancels == []


def test_outside_button_popup_after_down_still_cancels(port, monkeypatch):
    def message(target, down):
        port.message(target, down)
        if down:
            # Keep the button pixels intact while a modal dims/covers the rest of the window.
            port.pixels[:42, :] = 128
            port.pixels[:, :55] = 128
        return True

    monkeypatch.setattr(native, "_button_message", message)
    assert port.send() == DispatchResult("uncertain", "settlement_changed")
    assert port.messages == [(port.target, True)]
    assert port.cancels == [port.target]


def test_concurrent_attempt_cannot_enter_dispatch(port, monkeypatch):
    nested = []

    def message(target, down):
        if down:
            with ThreadPoolExecutor(max_workers=1) as executor:
                nested.append(executor.submit(port.send).result(2))
        return port.message(target, down)

    monkeypatch.setattr(native, "_button_message", message)
    assert port.send().status == "sent"
    assert nested == [DispatchResult("not_sent", "dispatch_busy")]
    assert len(port.messages) == 2


def test_non_windows_never_calls_native_api(monkeypatch):
    monkeypatch.setattr(native, "sys", SimpleNamespace(platform="linux"))
    assert native.capture_window_ref(123, 1, SIZE) is None
    assert native.WindowsRematchInput(None).click_again(None, None).reason == "windows_required"


def test_fresh_import_without_windows_or_qt_modules(monkeypatch):
    import importlib.util

    name = "_guance_rematch_portability_test"
    spec = importlib.util.spec_from_file_location(name, native.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, name, module)
    for dependency in ("win32gui", "win32con", "win32api", "win32file", "win32process",
                       "win32service", "PySide6"):
        monkeypatch.setitem(sys.modules, dependency, None)
    spec.loader.exec_module(module)
    assert module.capture_window_ref(1, 0, SIZE) is None
    assert module.WindowsRematchInput(None).click_again(None, None).status == "not_sent"


def test_ambiguous_equal_sized_capture_origins_are_rejected():
    a, b = (10, -60, 170, 36), (11, -62, 171, 34)
    assert native._matching_rect([a, a], SIZE) == a
    with pytest.raises(native._Refused, match="capture_bounds_unknown"):
        native._matching_rect([a, b], SIZE)
    with pytest.raises(native._Refused, match="capture_bounds_unknown"):
        native._matching_rect([a], (161, 96))


def test_tolerant_matching_rect_accepts_unique_small_dpi_delta_only():
    a = (10, 20, 170, 116)  # 160x96
    b = (12, 22, 173, 119)  # 161x97
    # Exact match still wins when present alongside a near match.
    assert native._matching_rect([a, b], (160, 96), max_delta=2) == a
    # Unique +-1..2px rounding difference succeeds under tolerance.
    assert native._matching_rect([a], (161, 97), max_delta=2) == a
    assert native._matching_rect([a], (158, 96), max_delta=2) == a
    # >2px difference is still refused.
    with pytest.raises(native._Refused, match="capture_bounds_unknown"):
        native._matching_rect([a], (163, 96), max_delta=2)
    # Two equidistant near matches with different origins remain ambiguous and refused.
    c = (11, 20, 171, 116)  # same 160x96 size at shifted origin
    with pytest.raises(native._Refused, match="capture_bounds_unknown"):
        native._matching_rect([a, c], (161, 96), max_delta=2)


@pytest.mark.parametrize("key", [1, 2, 4, 5, 6, 0x10, 0x11, 0x12, 0x5b, 0x5c])
def test_each_held_mouse_button_or_modifier_prevents_delivery(monkeypatch, key):
    api = SimpleNamespace(GetAsyncKeyState=lambda keycode: -32768 if keycode == key else 0)
    monkeypatch.setattr(native, "win32api", api, raising=False)
    with pytest.raises(native._Refused, match="input_held"):
        native._input_tick(0.0)


@pytest.mark.parametrize("last, tick, ok", [(730, 1000, False), (499, 1000, True),
                                             (1250, 1000, False), (0xffffff00, 400, True)])
def test_completed_manual_input_and_tick_wraparound(monkeypatch, last, tick, ok):
    monkeypatch.setattr(native, "monotonic", lambda: 100.0)
    api = SimpleNamespace(GetAsyncKeyState=lambda key: 0, GetTickCount=lambda: tick,
                          GetLastInputInfo=lambda: last)
    monkeypatch.setattr(native, "win32api", api, raising=False)
    if ok:
        assert native._input_tick(99.8) == last
    else:
        with pytest.raises(native._Refused, match="user_input"):
            native._input_tick(99.8)


@pytest.mark.local_capture
@pytest.mark.parametrize("file,seconds,inside", [
    ("2026-11-23 13-08-46.mp4", 262.4, (630, 560, 831, 624)),
    ("2026-11-25 21-22-53.mp4", 238.15, (500, 440, 682, 520)),
])
@pytest.mark.parametrize("cover", [False, True])
def test_recorded_animated_settlement_through_dispatch(port, monkeypatch, file, seconds, inside, cover):
    import cv2

    from guance.infrastructure.vision.rematch import RematchDetector

    # An explicit offline check against the local source clips. Only the in-memory port gets input.
    path = Path("E:/obs-video") / file
    assert path.is_file(), f"missing offline settlement recording {file}"
    video = cv2.VideoCapture(str(path))
    try:
        assert video.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
        frames = []
        for index in range(11):
            ok, bgr = video.read()
            assert ok
            if index in (0, 3, 6, 7, 9, 10):
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        video.release()
    assert all(not np.array_equal(a, b) for a, b in zip(frames, frames[1:]))
    source, *reads = frames
    detector = RematchDetector()
    scene = detector.detect(source)
    assert scene.kind == "settlement" and native._inside(scene.button, inside)
    width, height = source.shape[1], source.shape[0]
    port.frame = FrameObservation(replace(WINDOW, rect=(0, 0, width, height)),
                                  10, 99.98, (width, height), scene)
    port.target = replace(port.target, client=native._center(port.frame))
    port.driver = native.WindowsRematchInput(detector)
    if cover:
        l, t, r, b = scene.button
        reads[1][t:b, l:r] = 44
    images = deque(reads)

    def read(rect):
        image = images.popleft()
        l, t, r, b = rect
        return image[t:b, l:r].copy()

    monkeypatch.setattr(native, "_screen", read)
    result = port.send()
    assert result.status == ("not_sent" if cover else "sent")
    assert port.messages == ([] if cover else [(port.target, True), (port.target, False)])


@windows
@pytest.mark.windows_integration
def test_host_binary_verification_offline(tmp_path, monkeypatch):
    import shutil

    path = tmp_path / "WeChatAppEx.exe"
    shutil.copyfile(sys.executable, path)
    monkeypatch.setenv("GUANCE_REMATCH_ALLOWED_HOST", str(path))
    assert not native._official_host(os.getpid())
    assert not native._official_file(str(path), ("python_copy",))
    path.write_bytes(b"plain fixture without version resource")
    assert not native._official_file(str(path), ("no_version_info",))


@windows
@pytest.mark.windows_integration
def test_installed_miniapp_binary_signature_without_launching_it(monkeypatch):
    import ctypes

    base = Path(os.environ["APPDATA"]) / "Tencent/xwechat/XPlugin/Plugins/RadiumWMPF"
    files = [base / version / "extracted/runtime/WeChatAppEx.exe" for version in ("26134", "26514")]
    installed = [p for p in files if p.is_file()]
    if not installed:
        pytest.skip("no known local Tencent fixture binary installed")
    for path in installed:
        assert native._official_file(str(path), (path.stat().st_mtime_ns,))
        # Exercise the production process-handle, file-lock and file-identity checks as well.
        # Substitute only the answer to QueryFullProcessImageName for this test's own PID.
        def fixture_image_name(process, flags, name, length):
            name.value = str(path)
            ctypes.cast(length, ctypes.POINTER(native.W.DWORD)).contents.value = len(str(path))
            return 1

        original = native._fn
        with monkeypatch.context() as m:
            m.setattr(native, "_fn", lambda dll, api, *args: fixture_image_name
                      if api == "QueryFullProcessImageNameW" else original(dll, api, *args))
            assert native._official_host(os.getpid())


def _paint_fixture_into_owned_dc(hwnd, tick):
    """Paint into private test memory; never read from or draw onto the user's screen."""
    gui, con = native.win32gui, native.win32con
    reference = gui.GetDC(hwnd)
    try:
        memory = gui.CreateCompatibleDC(reference)
        try:
            bitmap = gui.CreateCompatibleBitmap(reference, *SIZE)
            try:
                old = gui.SelectObject(memory, bitmap)
                try:
                    gui.FillRect(memory, (0, 0, *SIZE), gui.GetStockObject(con.BLACK_BRUSH))
                    brush = gui.CreateSolidBrush(native.win32api.RGB(231, 79, 13))
                    try:
                        gui.FillRect(memory, BOX, brush)
                        gui.SetPixel(memory, 2, 2, native.win32api.RGB(tick, tick, tick))
                        return native._copy_rgb(memory, (0, 0, *SIZE))
                    finally:
                        gui.DeleteObject(brush)
                finally:
                    gui.SelectObject(memory, old)
            finally:
                gui.DeleteObject(bitmap)
        finally:
            gui.DeleteDC(memory)
    finally:
        gui.ReleaseDC(hwnd, reference)


def _private_window_suite(patch):
    """Two threads on an unswitched private desktop, with a real window procedure as receiver."""
    import win32api as api
    import win32con as con
    import win32gui as gui
    import win32process as proc
    import win32service as svc

    name = "GuanceOfflineRematch" + uuid4().hex
    rights = (con.DESKTOP_CREATEWINDOW | con.DESKTOP_ENUMERATE
              | con.DESKTOP_READOBJECTS | con.DESKTOP_WRITEOBJECTS)
    desktop = svc.CreateDesktop(name, 0, rights, None)
    previous = svc.GetThreadDesktop(api.GetCurrentThreadId())
    messages = []
    cancelled = []

    def wndproc(hwnd, msg, wparam, lparam):
        if msg in (con.WM_LBUTTONDOWN, con.WM_LBUTTONUP):
            messages.append((hwnd, msg, wparam, lparam & 0xffff, (lparam >> 16) & 0xffff))
            if msg == con.WM_LBUTTONDOWN:
                gui.SetCapture(hwnd)
            elif gui.GetCapture() == hwnd:
                gui.ReleaseCapture()
            return 0  # A zero window-procedure result is a successfully delivered mouse message.
        if msg == con.WM_CANCELMODE:
            cancelled.append(hwnd)
        return gui.DefWindowProc(hwnd, msg, wparam, lparam)

    def exercise(hwnd):
        thread, pid = proc.GetWindowThreadProcessId(hwnd)
        foreground = [None]
        assert not native._input_desktop(thread)
        assert native.capture_window_ref(hwnd, 8, SIZE) is None  # Python is not a signed game host.
        with patch.context() as m:
            m.setattr(native, "_official_host", lambda queried: queried == pid == os.getpid())
            m.setattr(gui, "GetForegroundWindow", lambda: foreground[0])
            ref = native.capture_window_ref(hwnd, 8, SIZE)
            assert ref and ref.hwnd == hwnd and ref.pid == os.getpid() and ref.generation == 8
            assert ref.rect == (80, 80, 240, 176) and ref.dpi > 0
            assert native.capture_window_ref(hwnd, 8, (159, 96)) is None
            driver = native.WindowsRematchInput(FixtureDetector())

            def send(guard=lambda: True, window=ref):
                sleep(0.025)  # Each case represents a distinct frame on Windows' monotonic clock.
                frame = FrameObservation(window, 2, monotonic(), SIZE, SETTLED)
                return driver.click_again(frame, guard)

            ticks = []

            def capture(rect):
                assert native._inside(rect, ref.rect)
                pixels = _paint_fixture_into_owned_dc(hwnd, 5 + len(ticks))
                ticks.append(int(pixels[2, 2, 0]))
                l, t, r, b = rect
                ox, oy = ref.rect[:2]
                return pixels[t-oy:b-oy, l-ox:r-ox].copy()

            receiver = [hwnd]
            cursor = [(10, 10)]
            mouse_events = []

            def fake_move(x, y):
                cursor[0] = (x, y)
                mouse_events.append(("move", x, y))

            def fake_press():
                mouse_events.append(("down", *cursor[0]))
                messages.append((receiver[0], con.WM_LBUTTONDOWN, con.MK_LBUTTON, *cursor[0]))

            def fake_release():
                mouse_events.append(("up", *cursor[0]))
                if cursor[0] == (179, 144):
                    messages.append((receiver[0], con.WM_LBUTTONUP, 0, *cursor[0]))
                else:
                    cancelled.append((receiver[0], *cursor[0]))

            def private_delivery(target, down):
                assert target.hwnd == receiver[0]
                assert target.screen == (179, 144)
                assert tuple(proc.GetWindowThreadProcessId(target.hwnd)) == (thread, pid)
                assert gui.GetAncestor(target.hwnd, con.GA_ROOT) == hwnd
                return button(target, down)

            button = native._button_message
            m.setattr(native, "_button_message", private_delivery)
            m.setattr(native, "_screen", capture)
            m.setattr(native.mouse_input, "move_to", fake_move)
            m.setattr(native.mouse_input, "press_left", fake_press)
            m.setattr(native.mouse_input, "release_left", fake_release)
            m.setattr(native.mouse_input, "get_cursor_pos", lambda: cursor[0])
            m.setattr(native.mouse_input, "key_pressed", lambda vk: False)
            m.setattr(native.mouse_input, "check_user_interrupt", lambda *a, **kw: "")
            m.setattr(native.time, "sleep", lambda _s: None)
            foreground[0] = hwnd
            for changed in (replace(ref, dpi=ref.dpi + 24), replace(ref, pid=ref.pid + 1)):
                assert send(window=changed) == DispatchResult("not_sent", "window_changed")
            assert send() == DispatchResult("not_sent", "game_not_foreground")  # private desktop
            m.setattr(native, "_input_desktop", lambda tid: tid == thread)
            m.setattr(native, "_input_tick", lambda captured: 481)
            m.setattr(api, "GetAsyncKeyState", lambda key: 0)  # no physical input on this desktop
            for foreground[0] in (None, gui.GetDesktopWindow()):
                assert send() == DispatchResult("not_sent", "game_not_foreground")
            foreground[0] = hwnd

            # Native z-order guard must notice this even when a screenshot omits it and it
            # would pass a pointer through. Only windows on this private desktop are used.
            overlay = gui.CreateWindowEx(
                con.WS_EX_NOACTIVATE | con.WS_EX_TOPMOST | con.WS_EX_LAYERED | con.WS_EX_TRANSPARENT,
                "STATIC", "masked fixture", con.WS_VISIBLE | con.WS_POPUP,
                150, 130, 60, 30, 0, 0, api.GetModuleHandle(None), None,
            )
            try:
                gui.SetLayeredWindowAttributes(overlay, 0, 0, con.LWA_ALPHA)
                gui.SetActiveWindow(hwnd)
                assert send() == DispatchResult("not_sent", "window_obscured")
            finally:
                gui.DestroyWindow(overlay)

            child = gui.CreateWindowEx(0, "BUTTON", "unexpected widget", con.WS_VISIBLE | con.WS_CHILD,
                                       70, 50, 60, 30, hwnd, 0, api.GetModuleHandle(None), None)
            try:
                assert send() == DispatchResult("not_sent", "unknown_receiver")
                gui.EnableWindow(child, False)
                assert gui.WindowFromPoint((179, 144)) == hwnd
                assert send() == DispatchResult("not_sent", "window_obscured")
            finally:
                gui.DestroyWindow(child)
            assert messages == []

            # Exercise cross-thread window/z-order checks and SendInput coordinate delivery.
            def dispatch_from_worker():
                prev = svc.GetThreadDesktop(api.GetCurrentThreadId())
                desktop.SetThreadDesktop()
                try:
                    return send()
                finally:
                    prev.SetThreadDesktop()

            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(dispatch_from_worker)
                deadline = monotonic() + 5.0
                while not future.done() and monotonic() < deadline:
                    gui.PumpWaitingMessages()
                    sleep(0.001)
                assert future.result(timeout=1) == DispatchResult("sent")
            assert messages == [(hwnd, con.WM_LBUTTONDOWN, con.MK_LBUTTON, 179, 144),
                                (hwnd, con.WM_LBUTTONUP, 0, 179, 144)]
            assert cursor[0] == (10, 10)  # cursor restored after click
            assert len(set(ticks)) == 4 and cancelled == []
            renderer = gui.WNDCLASS()
            renderer.lpszClassName = "Chrome_RenderWidgetHostHWND"
            renderer.hInstance, renderer.lpfnWndProc = api.GetModuleHandle(None), wndproc
            atom = gui.RegisterClass(renderer)
            try:
                child = gui.CreateWindowEx(0, atom, "", con.WS_VISIBLE | con.WS_CHILD,
                                           45, 30, 100, 60, hwnd, 0, renderer.hInstance, None)
                try:
                    receiver[0] = child
                    assert send() == DispatchResult("sent")
                    assert messages[2:] == [(child, con.WM_LBUTTONDOWN, con.MK_LBUTTON, 179, 144),
                                            (child, con.WM_LBUTTONUP, 0, 179, 144)]
                finally:
                    receiver[0] = hwnd
                    gui.DestroyWindow(child)
            finally:
                gui.UnregisterClass(atom, renderer.hInstance)
            gui.MoveWindow(hwnd, 90, 80, *SIZE, False)
            assert send() == DispatchResult("not_sent", "window_changed")
            assert len(messages) == 4
            gui.MoveWindow(hwnd, 80, 80, *SIZE, False)
            assert send(guard=lambda: len(messages) == 4) == DispatchResult(
                "uncertain", "interrupted_after_down"
            )
            assert len(cancelled) == 1 and cancelled[0][0] == hwnd and cancelled[0][1:] != (179, 144)
            assert messages[4:] == [(hwnd, con.WM_LBUTTONDOWN, con.MK_LBUTTON, 179, 144)]
            assert send().reason == "previous_delivery_uncertain" and len(messages) == 5

    try:
        desktop.SetThreadDesktop()
        assert svc.GetUserObjectInformation(svc.GetThreadDesktop(api.GetCurrentThreadId()),
                                            con.UOI_NAME) == name
        with native._dpi_context(-4):
            wc = gui.WNDCLASS()
            wc.lpszClassName, wc.hInstance, wc.lpfnWndProc = name, api.GetModuleHandle(None), wndproc
            cls = gui.RegisterClass(wc)
            try:
                hwnd = gui.CreateWindowEx(0, cls, "大掼蛋（腾讯）", con.WS_VISIBLE | con.WS_POPUP,
                                          80, 80, *SIZE, 0, 0, wc.hInstance, None)
                try:
                    gui.SetActiveWindow(hwnd)  # thread-local activation on the private desktop
                    exercise(hwnd)
                finally:
                    gui.DestroyWindow(hwnd)
            finally:
                gui.UnregisterClass(cls, wc.hInstance)
    finally:
        previous.SetThreadDesktop()
        desktop.CloseDesktop()


@windows
@pytest.mark.windows_integration
def test_private_native_window_receives_one_pair_at_the_verified_client_point():
    # Start with a clean GUI thread. Qt/OpenCV tests in the parent may already own windows
    # and a message queue on the user's desktop. They must not participate in this fixture.
    code = (
        "import runpy,sys,pytest\n"
        "sys.path.insert(0,'src')\n"
        "suite=runpy.run_path('tests/vision/test_rematch_native.py')['_private_window_suite']\n"
        "with pytest.MonkeyPatch.context() as patch: suite(patch)\n"
    )
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[2],
                            capture_output=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode == 0, result.stderr.decode(errors="replace")


def test_capture_window_ref_records_bounded_last_error_reason(monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(native.sys, "platform", "win32")
    monkeypatch.setattr(native, "_dpi_context", lambda _ctx: nullcontext())

    monkeypatch.setattr(native, "_window_ref", lambda *a, **k: (_ for _ in ()).throw(native._Refused("untrusted_host")))
    assert native.capture_window_ref_tolerant(1, 0, SIZE) is None
    assert native.capture_window_ref_tolerant.last_error() == "untrusted_host"

    monkeypatch.setattr(
        native,
        "_window_ref",
        lambda *a, **k: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'win32timezone'")),
    )
    assert native.capture_window_ref_tolerant(1, 0, SIZE) is None
    assert native.capture_window_ref_tolerant.last_error() == "ModuleNotFoundError"

    err = OSError("secret/path")
    err.winerror = 32
    monkeypatch.setattr(native, "_window_ref", lambda *a, **k: (_ for _ in ()).throw(err))
    assert native.capture_window_ref(1, 0, SIZE) is None
    assert native.capture_window_ref.last_error() == "OSError:32"

    ok_ref = WindowRef(1, 2, (0, 0, *SIZE), 96, 0)
    monkeypatch.setattr(native, "_window_ref", lambda *a, **k: ok_ref)
    assert native.capture_window_ref_tolerant(1, 0, SIZE) == ok_ref
    assert native.capture_window_ref_tolerant.last_error() == ""
