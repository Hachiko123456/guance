"""Unified Windows SendInput mouse delivery with DPI/multi-monitor mapping and user-abort guards."""
from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from functools import lru_cache
import sys
import time

VK_EMERGENCY_STOP = 0x78  # VK_F9
MOUSE_DRIFT_PX = 12

_INPUT_MOUSE = 0
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_VIRTUALDESK = 0x4000
_MOUSEEVENTF_ABSOLUTE = 0x8000

_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79

_DPI_PER_MONITOR_V2 = -4
_BLOCKING_KEYS_IDLE = (0x01, 0x02, 0x04, 0x05, 0x06, 0x10, 0x11, 0x12, 0x5B, 0x5C)
_BLOCKING_KEYS_PRESSED = (0x02, 0x04, 0x05, 0x06, 0x10, 0x11, 0x12, 0x5B, 0x5C)


class MouseInputError(RuntimeError):
    """Raised with a bounded diagnostic code when mouse input cannot safely proceed."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class _MOUSEINPUT(C.Structure):
    _fields_ = [
        ("dx", W.LONG),
        ("dy", W.LONG),
        ("mouseData", W.DWORD),
        ("dwFlags", W.DWORD),
        ("time", W.DWORD),
        ("dwExtraInfo", C.c_size_t),
    ]


class _KEYBDINPUT(C.Structure):
    _fields_ = [
        ("wVk", W.WORD),
        ("wScan", W.WORD),
        ("dwFlags", W.DWORD),
        ("time", W.DWORD),
        ("dwExtraInfo", C.c_size_t),
    ]


class _HARDWAREINPUT(C.Structure):
    _fields_ = [("uMsg", W.DWORD), ("wParamL", W.WORD), ("wParamH", W.WORD)]


class _INPUT_UNION(C.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(C.Structure):
    _fields_ = [("type", W.DWORD), ("union", _INPUT_UNION)]


@lru_cache
def _user32(name: str, result, *args):
    lib = C.WinDLL("user32", use_last_error=True, winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


@contextmanager
def dpi_aware_v2():
    """Temporarily set thread DPI awareness to Per-Monitor V2 for physical coordinates."""
    if sys.platform != "win32":
        yield
        return
    set_context = _user32("SetThreadDpiAwarenessContext", W.HANDLE, W.HANDLE)
    previous = set_context(_DPI_PER_MONITOR_V2)
    if not previous:
        raise MouseInputError("dpi_unknown")
    try:
        yield
    finally:
        set_context(previous)


def normalize_virtual_point(
    x: int, y: int, virtual_bounds: tuple[int, int, int, int]
) -> tuple[int, int]:
    """Map one physical screen pixel onto SendInput's [0..65535] virtual desktop grid."""
    vx, vy, vw, vh = virtual_bounds
    if vw <= 0 or vh <= 0:
        raise MouseInputError("monitor_bounds_unknown")
    if not (vx <= x < vx + vw and vy <= y < vy + vh):
        raise MouseInputError("outside_virtual_screen")
    # Center-rounded mapping matches both floor(n * w / 65536) and round(n * (w-1) / 65535).
    nx = min(65535, max(0, ((x - vx) * 65536 + 32768) // vw))
    ny = min(65535, max(0, ((y - vy) * 65536 + 32768) // vh))
    return nx, ny


def virtual_screen_bounds() -> tuple[int, int, int, int]:
    if sys.platform != "win32":
        raise MouseInputError("windows_required")
    metric = _user32("GetSystemMetrics", C.c_int, C.c_int)
    return (
        int(metric(_SM_XVIRTUALSCREEN)),
        int(metric(_SM_YVIRTUALSCREEN)),
        int(metric(_SM_CXVIRTUALSCREEN)),
        int(metric(_SM_CYVIRTUALSCREEN)),
    )


def get_cursor_pos() -> tuple[int, int]:
    if sys.platform != "win32":
        raise MouseInputError("windows_required")
    point = W.POINT()
    get_pos = _user32("GetCursorPos", W.BOOL, C.POINTER(W.POINT))
    if not get_pos(C.byref(point)):
        raise MouseInputError("cursor_unavailable")
    return int(point.x), int(point.y)


def key_pressed(vk: int) -> bool:
    """Return True if the virtual key is currently held down."""
    if sys.platform != "win32":
        return False
    state = _user32("GetAsyncKeyState", C.c_short, C.c_int)(int(vk))
    return bool(state & 0x8000)


def poll_hotkey_edge(vk: int = VK_EMERGENCY_STOP) -> bool:
    """Return True if the hotkey is down or was pressed since the previous poll."""
    if sys.platform != "win32":
        return False
    state = _user32("GetAsyncKeyState", C.c_short, C.c_int)(int(vk))
    return bool(state & 0x8001)


def _send_mouse(flags: int, dx: int = 0, dy: int = 0) -> None:
    if sys.platform != "win32":
        raise MouseInputError("windows_required")
    item = _INPUT(type=_INPUT_MOUSE)
    item.union.mi = _MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0)
    send = _user32("SendInput", W.UINT, W.UINT, C.POINTER(_INPUT), C.c_int)
    sent = int(send(1, C.byref(item), C.sizeof(_INPUT)))
    if sent != 1:
        raise MouseInputError("send_input_blocked")


def move_to(x: int, y: int) -> None:
    nx, ny = normalize_virtual_point(int(x), int(y), virtual_screen_bounds())
    _send_mouse(_MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK, nx, ny)


def press_left() -> None:
    _send_mouse(_MOUSEEVENTF_LEFTDOWN)


def release_left() -> None:
    _send_mouse(_MOUSEEVENTF_LEFTUP)


def check_user_interrupt(
    expected_pos: tuple[int, int] | None = None,
    *,
    drift_px: int = MOUSE_DRIFT_PX,
    stop_vk: int = VK_EMERGENCY_STOP,
    left_is_program_pressed: bool = False,
) -> str:
    """Return a non-empty reason code if the user requested stop or touched input."""
    if stop_vk and key_pressed(stop_vk):
        return "hotkey_stop"
    keys = _BLOCKING_KEYS_PRESSED if left_is_program_pressed else _BLOCKING_KEYS_IDLE
    if any(key_pressed(vk) for vk in keys):
        return "input_held"
    if expected_pos is not None:
        cx, cy = get_cursor_pos()
        if max(abs(cx - expected_pos[0]), abs(cy - expected_pos[1])) > drift_px:
            return "user_mouse_moved"
    return ""


def cursor_near(target: tuple[int, int], *, drift_px: int = MOUSE_DRIFT_PX) -> bool:
    cx, cy = get_cursor_pos()
    return max(abs(cx - target[0]), abs(cy - target[1])) <= drift_px


def click_points(
    points: Sequence[tuple[int, int]],
    *,
    guard: Callable[[], bool] = lambda: True,
    hover_delay: float = 0.025,
    hold_delay: float = 0.045,
    between_delay: float = 0.085,
    restore_cursor: bool = True,
    park_pos: tuple[int, int] | None = None,
    drift_px: int = MOUSE_DRIFT_PX,
    abort_on_mouse_move: bool = True,
    stop_vk: int = VK_EMERGENCY_STOP,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Click a sequence of physical screen points via SendInput, aborting on stop/input guards.

    Returns the number of completed clicks. Raises MouseInputError if aborted before
    finishing all points. Always releases a pressed button and parks/restores the
    cursor unless the user moved the cursor away. When ``abort_on_mouse_move`` is
    False, passive cursor movement does not abort; if cursor drifts during pre-click
    hover, the pointer is re-centered onto the verified target once before pressing.
    """
    if sys.platform != "win32":
        raise MouseInputError("windows_required")
    if not points:
        return 0
    completed = 0
    with dpi_aware_v2():
        origin = get_cursor_pos()
        last_pos: tuple[int, int] | None = None
        try:
            for index, (x, y) in enumerate(points):
                if guard() is not True:
                    raise MouseInputError("guard_closed")
                expected = last_pos if abort_on_mouse_move else None
                reason = check_user_interrupt(expected, drift_px=drift_px, stop_vk=stop_vk)
                if reason:
                    raise MouseInputError(reason)
                move_to(x, y)
                last_pos = (int(x), int(y))
                if hover_delay > 0:
                    sleep(hover_delay)
                if guard() is not True:
                    raise MouseInputError("guard_closed")
                expected_after = last_pos if abort_on_mouse_move else None
                reason = check_user_interrupt(expected_after, drift_px=drift_px, stop_vk=stop_vk)
                if reason:
                    raise MouseInputError(reason)
                if not abort_on_mouse_move and not cursor_near(last_pos, drift_px=drift_px):
                    # Re-center onto the verified target once so accidental mouse bumps never misclick.
                    move_to(x, y)
                    if guard() is not True:
                        raise MouseInputError("guard_closed")
                    reason = check_user_interrupt(None, drift_px=drift_px, stop_vk=stop_vk)
                    if reason:
                        raise MouseInputError(reason)
                pressed = False
                try:
                    press_left()
                    pressed = True
                    if hold_delay > 0:
                        sleep(hold_delay)
                finally:
                    if pressed:
                        release_left()
                completed += 1
                if index + 1 < len(points) and between_delay > 0:
                    sleep(between_delay)
        finally:
            if restore_cursor and last_pos is not None:
                try:
                    if cursor_near(last_pos, drift_px=drift_px):
                        target = park_pos if park_pos is not None else origin
                        move_to(int(target[0]), int(target[1]))
                except Exception:
                    pass
    return completed
