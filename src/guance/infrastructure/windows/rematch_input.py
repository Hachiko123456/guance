"""Win32 delivery of one verified settlement click. The caller owns game/venue authorization."""

from __future__ import annotations

import ctypes as C
import math
import sys
from collections.abc import Callable
from contextlib import contextmanager
from ctypes import wintypes as W
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PureWindowsPath
from threading import Lock, local
import time
from time import monotonic

import numpy as np

from guance.ports.vision import Box, DispatchResult, FrameObservation, Scene, WindowRef
from guance.infrastructure.windows import mouse_input

if sys.platform == "win32":
    import win32api
    import win32con
    import win32file
    import win32gui
    import win32process
    import win32service


class _Refused(Exception):
    """Bounded diagnostic code for a condition known to preclude safe delivery."""


def _require(condition, reason: str) -> None:
    if not condition:
        raise _Refused(reason)


def _ints(value, length: int) -> bool:
    return isinstance(value, tuple) and len(value) == length and all(type(v) is int for v in value)


def _size_ok(size) -> bool:
    return _ints(size, 2) and min(size) > 0 and size[0] * size[1] <= 8192 * 4320


def _inside(box: Box, outer: Box) -> bool:
    l, t, r, b = box
    return outer[0] <= l < r <= outer[2] and outer[1] <= t < b <= outer[3]


def _fresh(frame: FrameObservation) -> bool:
    return (
        type(frame.captured_at) in (int, float) and math.isfinite(frame.captured_at)
        and 0 <= monotonic() - frame.captured_at <= 1.5
    )


@lru_cache
def _fn(dll, name, result, *args):
    # All libraries here are Windows system DLLs. Declare pointer-sized arguments on x64.
    lib = C.WinDLL(dll, use_last_error=True, winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


@contextmanager
def _dpi_context(context):
    set_context = _fn("user32", "SetThreadDpiAwarenessContext", W.HANDLE, W.HANDLE)
    previous = set_context(context)
    _require(previous, "dpi_unknown")
    try:
        yield
    finally:
        _require(set_context(previous), "dpi_unknown")


def _dwm(hwnd, attribute, value) -> bool:
    get = _fn("dwmapi", "DwmGetWindowAttribute", W.LONG, W.HWND, W.DWORD, C.c_void_p, W.DWORD)
    return get(hwnd, attribute, C.byref(value), C.sizeof(value)) == 0


@lru_cache(maxsize=16)
def _official_file(path: str, file_identity: tuple) -> bool:
    # The caller pins the named file against replacement/write while using the cache.
    try:
        translations = win32api.GetFileVersionInfo(path, r"\VarFileInfo\Translation") or ()
    except Exception:
        return False
    for lang, codepage in translations:
        key = rf"\StringFileInfo\{lang:04x}{codepage:04x}\OriginalFilename"
        try:
            name = win32api.GetFileVersionInfo(path, key)
        except Exception:
            continue
        if (name or "").casefold() == "wechatappex.exe":
            return True
    return False


def _official_host(pid: int) -> bool:
    process = win32api.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    try:
        name = C.create_unicode_buffer(32768)
        length = W.DWORD(len(name))
        query = _fn("kernel32", "QueryFullProcessImageNameW", W.BOOL, W.HANDLE,
                    W.DWORD, W.LPWSTR, C.POINTER(W.DWORD))
        if not query(int(process), 0, name, C.byref(length)):
            return False
        path = PureWindowsPath(name.value)
        if (not path.is_absolute() or len(path.drive) != 2 or path.name.casefold() != "wechatappex.exe"
                or win32file.GetDriveType(path.anchor) != win32file.DRIVE_FIXED):
            return False
        file = win32file.CreateFile(str(path), win32con.GENERIC_READ, win32con.FILE_SHARE_READ,
                                    None, win32con.OPEN_EXISTING, 0, None)
        try:
            info = win32file.GetFileInformationByHandle(file)
            # Volume, file index, size, creation and last-write times (exclude last access).
            identity = (info[4], info[8], info[9], info[5], info[6], info[1], info[3])
            return _official_file(str(path), identity)
        finally:
            file.Close()
    finally:
        process.Close()


def _matching_rect(candidates, size, *, max_delta: int = 0) -> Box:
    matches = {(l, t, r, b) for l, t, r, b in candidates if (r - l, b - t) == size}
    if len(matches) == 1:
        return matches.pop()
    _require(not matches, "capture_bounds_unknown")
    if max_delta > 0:
        near: list[tuple[int, Box]] = []
        seen: set[Box] = set()
        for l, t, r, b in candidates:
            rect = (l, t, r, b)
            if rect in seen:
                continue
            seen.add(rect)
            dw = abs((r - l) - size[0])
            dh = abs((b - t) - size[1])
            if dw <= max_delta and dh <= max_delta:
                near.append((dw + dh, rect))
        if near:
            best = min(dist for dist, _ in near)
            closest = [rect for dist, rect in near if dist == best]
            _require(len(closest) == 1, "capture_bounds_unknown")
            return closest[0]
    _require(False, "capture_bounds_unknown")
    raise AssertionError("unreachable")


def _client_bounds(hwnd) -> Box:
    client = win32gui.GetClientRect(hwnd)
    return (*win32gui.ClientToScreen(hwnd, client[:2]), *win32gui.ClientToScreen(hwnd, client[2:]))


def _window_ref(hwnd, generation, size, *, max_delta: int = 0) -> WindowRef:
    from guance.infrastructure.vision.window import game_title

    _require(type(hwnd) is int and hwnd > 0 and type(generation) is int and generation >= 0
             and _size_ok(size), "invalid_window")
    _require(win32gui.IsWindow(hwnd) and win32gui.GetAncestor(hwnd, win32con.GA_ROOT) == hwnd
             and win32gui.IsWindowVisible(hwnd) and not win32gui.IsIconic(hwnd)
             and game_title(win32gui.GetWindowText(hwnd)), "invalid_window")
    cloaked = W.DWORD()
    _require(_dwm(hwnd, 14, cloaked) and not cloaked.value, "window_cloaked")
    thread, pid = win32process.GetWindowThreadProcessId(hwnd)
    _require(pid and _official_host(pid), "untrusted_host")
    candidates = [win32gui.GetWindowRect(hwnd), _client_bounds(hwnd)]
    extended = W.RECT()
    if _dwm(hwnd, 9, extended):
        candidates.append((extended.left, extended.top, extended.right, extended.bottom))
    rect = _matching_rect(candidates, size, max_delta=max_delta)
    monitor = win32api.MonitorFromWindow(hwnd, win32con.MONITOR_DEFAULTTONULL)
    dpi_x, dpi_y = W.UINT(), W.UINT()
    dpi = _fn("shcore", "GetDpiForMonitor", W.LONG, W.HANDLE, W.UINT,
              C.POINTER(W.UINT), C.POINTER(W.UINT))
    _require(monitor and dpi(int(monitor), 0, C.byref(dpi_x), C.byref(dpi_y)) == 0
             and dpi_x.value == dpi_y.value > 0, "dpi_unknown")
    _require(tuple(win32process.GetWindowThreadProcessId(hwnd)) == (thread, pid), "window_changed")
    return WindowRef(hwnd, pid, rect, dpi_x.value, generation)


_LAST_WINDOW_REF_ERROR = local()


def _format_window_ref_error(exc: Exception) -> str:
    """Return a bounded, privacy-safe token describing why window_ref failed."""
    if isinstance(exc, _Refused):
        return str(exc.args[0]) if exc.args else "refused"
    winerror = getattr(exc, "winerror", None)
    if isinstance(winerror, int):
        return f"{type(exc).__name__}:{winerror}"
    return type(exc).__name__


def last_window_ref_error() -> str:
    """Return the most recent window_ref refusal code on the calling thread."""
    return str(getattr(_LAST_WINDOW_REF_ERROR, "reason", "") or "")


def capture_window_ref(hwnd: int, generation: int, size: tuple[int, int]) -> WindowRef | None:
    """Bind a Qt capture to unique physical bounds. Settings may be in the foreground."""
    _LAST_WINDOW_REF_ERROR.reason = ""
    if sys.platform != "win32":
        _LAST_WINDOW_REF_ERROR.reason = "unsupported_platform"
        return None
    try:
        with _dpi_context(-4):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            return _window_ref(hwnd, generation, size)
    except Exception as exc:
        _LAST_WINDOW_REF_ERROR.reason = _format_window_ref_error(exc)
        return None


def capture_window_ref_tolerant(
    hwnd: int, generation: int, size: tuple[int, int], *, max_delta: int = 2
) -> WindowRef | None:
    """Bind a Qt capture to physical bounds, tolerating 1-2px DPI/WGC rounding differences."""
    _LAST_WINDOW_REF_ERROR.reason = ""
    if sys.platform != "win32":
        _LAST_WINDOW_REF_ERROR.reason = "unsupported_platform"
        return None
    try:
        with _dpi_context(-4):  # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            return _window_ref(hwnd, generation, size, max_delta=max_delta)
    except Exception as exc:
        _LAST_WINDOW_REF_ERROR.reason = _format_window_ref_error(exc)
        return None


capture_window_ref.last_error = last_window_ref_error  # type: ignore[attr-defined]
capture_window_ref_tolerant.last_error = last_window_ref_error  # type: ignore[attr-defined]


def _input_desktop(thread: int) -> bool:
    def name(handle):
        return win32service.GetUserObjectInformation(handle, win32con.UOI_NAME).casefold()

    if name(win32service.GetProcessWindowStation()) != "winsta0":
        return False
    current = win32service.OpenInputDesktop(0, False, win32con.DESKTOP_READOBJECTS)
    try:
        return (name(current) == name(win32service.GetThreadDesktop(thread)) == "default"
                and name(win32service.GetThreadDesktop(win32api.GetCurrentThreadId())) == "default")
    finally:
        current.CloseDesktop()


class _GuiThread(C.Structure):
    _fields_ = [
        ("size", W.DWORD), ("flags", W.DWORD), ("active", W.HWND), ("focus", W.HWND),
        ("capture", W.HWND), ("menu", W.HWND), ("move_size", W.HWND), ("caret", W.HWND),
        ("caret_rect", W.RECT),
    ]


def _gui_state(thread):
    state = _GuiThread()
    state.size = C.sizeof(state)
    get = _fn("user32", "GetGUIThreadInfo", W.BOOL, W.DWORD, C.POINTER(_GuiThread))
    _require(get(thread, C.byref(state)), "foreground_unknown")
    return state


def _idle_gui(state, allow_capture):
    _require(not (state.flags & 0x1e or state.menu or state.move_size)
             and state.capture in (None, allow_capture), "mouse_or_menu_busy")


def _interactive(hwnd, thread, allow_capture):
    _require(_input_desktop(thread) and win32gui.GetForegroundWindow() == hwnd,
             "game_not_foreground")
    state = _gui_state(thread)
    _require(state.active == hwnd, "foreground_unknown")
    _idle_gui(state, allow_capture)


def _input_tick(captured_at: float) -> int:
    # A completed manual click can leave all mouse buttons up while the old image is visible.
    keys = (0x01, 0x02, 0x04, 0x05, 0x06, 0x10, 0x11, 0x12, 0x5B, 0x5C)
    _require(not any(win32api.GetAsyncKeyState(key) & 0x8000 for key in keys), "input_held")
    last = win32api.GetLastInputInfo() & 0xffffffff
    idle_ms = (win32api.GetTickCount() - last) & 0xffffffff
    _require((monotonic() - captured_at) * 1000 + 250 < idle_ms < 0x80000000, "user_input")
    return last


def _clear_windows(window, direction, rect):
    # Hit-testing and CAPTUREBLT alone both miss some layered/click-through/protected overlays.
    get = _fn("user32", "GetWindow", W.HWND, W.HWND, W.UINT)
    seen = set()
    while window:
        _require(window not in seen, "z_order_changed")
        seen.add(window)
        if win32gui.IsWindowVisible(window) and not win32gui.IsIconic(window):
            l, t, r, b = win32gui.GetWindowRect(window)
            if l < rect[2] and rect[0] < r and t < rect[3] and rect[1] < b:
                cloaked = W.DWORD()
                _require(_dwm(window, 14, cloaked) and cloaked.value, "window_obscured")
        window = get(window, direction)


def _clear_children(root, hit, rect):
    get = _fn("user32", "GetWindow", W.HWND, W.HWND, W.UINT)
    # A disabled/transparent child of the hit or a higher sibling on its ancestry can cover
    # the control. A backing surface BELOW the actual renderer does not cover it.
    _clear_windows(get(hit, win32con.GW_CHILD), win32con.GW_HWNDNEXT, rect)
    seen = set()
    while hit != root:
        _require(hit and hit not in seen, "z_order_changed")
        seen.add(hit)
        _clear_windows(get(hit, win32con.GW_HWNDPREV), win32con.GW_HWNDPREV, rect)
        hit = win32gui.GetAncestor(hit, win32con.GA_PARENT)


def _client_point(hwnd: int, screen: tuple[int, int]) -> tuple[int, int]:
    # WM_LBUTTON* coordinates use the receiving window's client coordinate system.
    # An unaware receiver on a scaled monitor may use different units from the captured frame.
    get = _fn("user32", "GetWindowDpiAwarenessContext", W.HANDLE, W.HWND)
    to_logical = _fn("user32", "PhysicalToLogicalPointForPerMonitorDPI", W.BOOL, W.HWND, W.LPPOINT)
    to_physical = _fn("user32", "LogicalToPhysicalPointForPerMonitorDPI", W.BOOL, W.HWND, W.LPPOINT)
    with _dpi_context(get(hwnd)):
        point = W.POINT(*screen)
        _require(to_logical(hwnd, C.byref(point)), "dpi_unknown")
        client = win32gui.ScreenToClient(hwnd, (point.x, point.y))
        x, y = client
        _require(0 <= x <= 32767 and 0 <= y <= 32767 and
                 _inside((x, y, x + 1, y + 1), win32gui.GetClientRect(hwnd)), "outside_client")
        back = W.POINT(*win32gui.ClientToScreen(hwnd, client))
        _require(to_physical(hwnd, C.byref(back)) and (back.x, back.y) == screen, "dpi_mismatch")
        return client


@dataclass(frozen=True)
class _Recipient:
    hwnd: int
    thread: int
    client: tuple[int, int]
    monitor: int
    input_tick: int
    screen: tuple[int, int] = (0, 0)


def _center(frame):
    left, top, right, bottom = frame.scene.button
    ox, oy = frame.window.rect[:2]
    return ox + (left + right - 1) // 2, oy + (top + bottom - 1) // 2


def _same_target(current: _Recipient, target: _Recipient) -> bool:
    return (
        current.hwnd == target.hwnd
        and current.thread == target.thread
        and current.client == target.client
        and current.monitor == target.monitor
        and current.screen == target.screen
    )


def _recipient(frame: FrameObservation, allow_capture=None) -> _Recipient:
    ref = frame.window
    _require(_window_ref(ref.hwnd, ref.generation, frame.size) == ref, "window_changed")
    root_thread, _ = win32process.GetWindowThreadProcessId(ref.hwnd)
    _interactive(ref.hwnd, root_thread, allow_capture)
    _require(win32gui.IsWindowEnabled(ref.hwnd), "game_disabled")
    monitor = win32api.MonitorFromWindow(ref.hwnd, win32con.MONITOR_DEFAULTTONULL)
    _require(monitor and _inside(ref.rect, win32api.GetMonitorInfo(monitor)["Monitor"]),
             "monitor_bounds_unknown")
    get = _fn("user32", "GetWindow", W.HWND, W.HWND, W.UINT)
    _clear_windows(get(ref.hwnd, win32con.GW_HWNDPREV), win32con.GW_HWNDPREV, ref.rect)
    left, top, right, bottom = frame.scene.button
    ox, oy = ref.rect[:2]
    center = _center(frame)
    points = [center, (ox + left, oy + top), (ox + right - 1, oy + top),
              (ox + left, oy + bottom - 1), (ox + right - 1, oy + bottom - 1)]
    hits = {win32gui.WindowFromPoint(point) for point in points}
    _require(len(hits) == 1, "button_obscured")
    hit = hits.pop()
    _require(hit and win32gui.GetAncestor(hit, win32con.GA_ROOT) == ref.hwnd
             and win32gui.IsWindowEnabled(hit) and win32gui.IsWindowVisible(hit), "wrong_hit")
    hit_thread, hit_pid = win32process.GetWindowThreadProcessId(hit)
    _require(hit_pid == ref.pid and (hit == ref.hwnd
             or win32gui.GetClassName(hit) == "Chrome_RenderWidgetHostHWND"), "unknown_receiver")
    if hit_thread != root_thread:
        _idle_gui(_gui_state(hit_thread), allow_capture)
    button = ox + left, oy + top, ox + right, oy + bottom
    _require(_inside(button, _client_bounds(hit)), "outside_client")
    _clear_children(ref.hwnd, hit, button)
    client = _client_point(hit, center)
    tick = _input_tick(frame.captured_at) if allow_capture is None else 0
    return _Recipient(hit, hit_thread, client, int(monitor), tick, center)


class _BitmapHeader(C.Structure):
    _fields_ = [
        ("size", W.DWORD), ("width", W.LONG), ("height", W.LONG), ("planes", W.WORD),
        ("bits", W.WORD), ("compression", W.DWORD), ("image_size", W.DWORD), ("xppm", W.LONG),
        ("yppm", W.LONG), ("used", W.DWORD), ("important", W.DWORD),
    ]


def _copy_rgb(source_dc, rect):
    l, t, r, b = rect
    width, height = r - l, b - t
    header = _BitmapHeader(C.sizeof(_BitmapHeader), width, -height, 1, 32)  # top-down BGRX DIB
    bits = C.c_void_p()
    create = _fn("gdi32", "CreateDIBSection", W.HBITMAP, W.HDC, C.POINTER(_BitmapHeader),
                 W.UINT, C.POINTER(C.c_void_p), W.HANDLE, W.DWORD)
    memory_dc = win32gui.CreateCompatibleDC(source_dc)
    try:
        bitmap = create(source_dc, C.byref(header), 0, C.byref(bits), None, 0)
        _require(bitmap, "screen_unavailable")
        try:
            old = win32gui.SelectObject(memory_dc, bitmap)
            try:
                blit = _fn("gdi32", "BitBlt", W.BOOL, W.HDC, C.c_int, C.c_int, C.c_int, C.c_int,
                           W.HDC, C.c_int, C.c_int, W.DWORD)
                _require(bits.value and blit(memory_dc, 0, 0, width, height, source_dc, l, t,
                                             win32con.SRCCOPY | 0x40000000), "screen_unavailable")
                _require(_fn("gdi32", "GdiFlush", W.BOOL)(), "screen_unavailable")
                pixels = (C.c_ubyte * (width * height * 4)).from_address(bits.value)
                return np.frombuffer(pixels, np.uint8).reshape(height, width, 4)[:, :, 2::-1].copy()
            finally:
                win32gui.SelectObject(memory_dc, old)
        finally:
            win32gui.DeleteObject(bitmap)
    finally:
        win32gui.DeleteDC(memory_dc)


def _screen(rect):
    desktop_dc = win32gui.GetDC(0)
    try:
        return _copy_rgb(desktop_dc, rect)
    finally:
        win32gui.ReleaseDC(0, desktop_dc)


def _button_message(target: _Recipient, down: bool) -> bool:
    """Deliver left mouse press/release at the verified physical screen point via SendInput."""
    try:
        if down:
            mouse_input.move_to(*target.screen)
            time.sleep(0.025)
            if mouse_input.check_user_interrupt(target.screen):
                return False
            mouse_input.press_left()
            time.sleep(0.045)
        else:
            if mouse_input.check_user_interrupt(target.screen, left_is_program_pressed=True):
                return False
            mouse_input.release_left()
        return True
    except mouse_input.MouseInputError:
        return False


def _cancel_press(frame, target) -> bool:
    """Move cursor off the button and release left button so no click activates and no press sticks."""
    try:
        ox, oy = frame.window.rect[:2]
        l, t, r, b = frame.scene.button
        safe_x = ox + (2 if l > 4 else max(0, r + 4))
        safe_y = oy + (2 if t > 4 else max(0, b + 4))
        try:
            mouse_input.move_to(safe_x, safe_y)
        except Exception:
            pass
        mouse_input.release_left()
        return True
    except Exception:
        return False


def _stable_button(first, second, box):
    # A countdown/particle away from the button may animate. The final full scene is detected
    # separately. Compare the verified glyph/button and protect the exact 3x3 contact patch.
    l, t, r, b = box
    diff = np.abs(first[t:b, l:r].astype(np.int16) - second[t:b, l:r])
    changed = np.max(diff, axis=2) > 16
    cy, cx = (b - t - 1) // 2, (r - l - 1) // 2
    contact = changed[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2]
    return not contact.any() and np.count_nonzero(changed) * 100 <= changed.size


def _stable_outside_button(first, second, box):
    # After WM_LBUTTONDOWN, a real button may darken, shrink, or draw a press halo.
    # Reject full-window scene switches or popups outside the button region while
    # tolerating button press feedback and small animations (countdown/particles).
    h, w = first.shape[:2]
    l, t, r, b = box
    pad_x = max(4, (r - l) // 5)
    pad_y = max(4, (b - t) // 4)
    ml, mt = max(0, l - pad_x), max(0, t - pad_y)
    mr, mb = min(w, r + pad_x), min(h, b + pad_y)
    diff = np.abs(first.astype(np.int16) - second)
    changed = np.max(diff, axis=2) > 24
    changed[mt:mb, ml:mr] = False
    outside = h * w - (mb - mt) * (mr - ml)
    if outside <= 0:
        return True
    return np.count_nonzero(changed) * 100 <= outside * 15


def _at_send_edge(frame, target, verified, read_at, guard, *, allow_capture=None):
    # Recheck after the application's final guard, including pass-through/masked occluders.
    _require(_recipient(frame, allow_capture) == target, "target_changed")
    _require(not mouse_input.key_pressed(mouse_input.VK_EMERGENCY_STOP), "user_input")
    l, t, r, b = frame.scene.button
    ox, oy = frame.window.rect[:2]
    patch = _screen((ox + l, oy + t, ox + r, oy + b))
    _require(patch.shape == (b - t, r - l, 3) and patch.dtype == np.uint8
             and _stable_button(verified[t:b, l:r], patch, (0, 0, r - l, b - t)), "button_changed")
    _require(guard() is True, "guard_closed")
    _require(win32gui.GetForegroundWindow() == frame.window.hwnd
             and win32gui.WindowFromPoint(_center(frame)) == target.hwnd
             and _input_tick(frame.captured_at) == target.input_tick, "target_changed")
    _require(_fresh(frame) and 0 <= monotonic() - read_at <= 0.25, "stale_final_read")


def _at_release_edge(frame, target, read_at, guard):
    # Recheck window/guard invariants before release without penalizing pressed-button pixels
    # or our own SendInput activity.
    _require(_same_target(_recipient(frame, allow_capture=target.hwnd), target), "target_changed")
    _require(guard() is True, "guard_closed")
    _require(win32gui.GetForegroundWindow() == frame.window.hwnd
             and win32gui.WindowFromPoint(_center(frame)) == target.hwnd, "target_changed")
    expected_pos = target.screen if target.screen != (0, 0) else None
    _require(
        not mouse_input.check_user_interrupt(expected_pos, left_is_program_pressed=True),
        "user_input",
    )
    _require(_fresh(frame) and 0 <= monotonic() - read_at <= 0.25, "stale_final_read")


def _validate(frame: FrameObservation) -> None:
    _require(isinstance(frame, FrameObservation) and isinstance(frame.window, WindowRef)
             and isinstance(frame.scene, Scene) and _size_ok(frame.size)
             and type(frame.seq) is int and frame.seq >= 0, "invalid_frame")
    ref = frame.window
    _require(type(ref.hwnd) is int and ref.hwnd > 0 and type(ref.pid) is int and ref.pid > 0
             and type(ref.generation) is int and ref.generation >= 0
             and type(ref.dpi) is int and ref.dpi > 0 and _ints(ref.rect, 4)
             and (ref.rect[2] - ref.rect[0], ref.rect[3] - ref.rect[1]) == frame.size,
             "invalid_window")
    button = frame.scene.button
    _require(frame.scene.kind == "settlement" and frame.scene.reason in ("", "verified_again")
             and _ints(button, 4)
             and _inside(button, (0, 0, *frame.size)) and button[2] - button[0] >= 3
             and button[3] - button[1] >= 3, "unverified_button")
    _require(_fresh(frame), "stale_frame")


class WindowsRematchInput:
    """The guard must revalidate the current intent (including the capture generation) on each call."""

    def __init__(self, detector):
        self._detector = detector
        self._lock = Lock()
        self._last_attempt = -math.inf
        self._unresolved = False

    def _verified_screen(self, frame):
        visible = _screen(frame.window.rect)
        _require(visible.shape == (frame.size[1], frame.size[0], 3)
                 and visible.dtype == np.uint8, "screen_unavailable")
        visible.setflags(write=False)
        live = self._detector.detect(visible)
        old = frame.scene
        _require(isinstance(live, Scene) and live.kind == "settlement"
                 and live.reason in ("", "verified_again")
                 and live.button == old.button and live.venue == old.venue
                 and live.room_name == old.room_name and live.base_score == old.base_score,
                 "settlement_changed")
        return visible

    def click_again(self, frame: FrameObservation, guard: Callable[[], bool]) -> DispatchResult:
        if sys.platform != "win32":
            return DispatchResult("not_sent", "windows_required")
        if not self._lock.acquire(blocking=False):
            return DispatchResult("not_sent", "dispatch_busy")
        attempted = False
        completed = False
        origin: tuple[int, int] | None = None
        target: _Recipient | None = None
        try:
            _require(not self._unresolved, "previous_delivery_uncertain")
            _validate(frame)
            _require(frame.captured_at > self._last_attempt, "frame_already_used")
            self._last_attempt = frame.captured_at  # single-use, including a rejected reservation
            _require(guard() is True, "guard_closed")
            with _dpi_context(-4):
                target = _recipient(frame)
                first = self._verified_screen(frame)
                _require(guard() is True and _fresh(frame), "guard_or_frame_expired")
                _require(_recipient(frame) == target, "target_changed")
                read_at = monotonic()
                latest = self._verified_screen(frame)
                _require(_stable_button(first, latest, frame.scene.button), "button_changed")
                _require(guard() is True and _fresh(frame), "guard_or_frame_expired")
                _at_send_edge(frame, target, latest, read_at, guard)
                try:
                    origin = mouse_input.get_cursor_pos()
                except Exception:
                    origin = None
                attempted = True
                _require(_button_message(target, True), "down_unconfirmed")
                _require(guard() is True and _fresh(frame), "interrupted_after_down")
                _require(_same_target(_recipient(frame, allow_capture=target.hwnd), target),
                         "target_changed")
                read_at = monotonic()
                after_down = _screen(frame.window.rect)
                _require(after_down.shape == (frame.size[1], frame.size[0], 3)
                         and after_down.dtype == np.uint8, "screen_unavailable")
                _require(_stable_outside_button(latest, after_down, frame.scene.button),
                         "settlement_changed")
                _require(guard() is True and _fresh(frame), "interrupted_after_down")
                _at_release_edge(frame, target, read_at, guard)
                _require(_button_message(target, False), "up_unconfirmed")
                completed = True
                if origin is not None and target.screen != (0, 0):
                    try:
                        if mouse_input.cursor_near(target.screen):
                            mouse_input.move_to(*origin)
                    except Exception:
                        pass
            return DispatchResult("sent")
        except Exception as exc:
            reason = str(exc) if isinstance(exc, _Refused) else "native_exception"
            if attempted:
                self._unresolved = True
                if not completed and target is not None and not _cancel_press(frame, target):
                    reason = "press_cleanup_unconfirmed"
                return DispatchResult("uncertain", reason)
            return DispatchResult("not_sent", reason)
        finally:
            self._lock.release()
