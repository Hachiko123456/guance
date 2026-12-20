"""Unified Windows SendInput mouse delivery with DPI/multi-monitor mapping and user-abort guards."""
from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from functools import lru_cache
import os
import re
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
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_GW_OWNER = 4
_GWL_EXSTYLE = -20
_WS_EX_TOPMOST = 0x00000008
_GA_ROOT = 2
_SAFE_TECH_TOKEN_RE = re.compile(r"[^A-Za-z0-9._:-]+")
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


class _LASTINPUTINFO(C.Structure):
    _fields_ = [("cbSize", W.UINT), ("dwTime", W.DWORD)]


@lru_cache
def _user32(name: str, result, *args):
    lib = C.WinDLL("user32", use_last_error=True, winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


@lru_cache
def _kernel32(name: str, result, *args):
    lib = C.WinDLL("kernel32", use_last_error=True, winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


def _sanitize_tech_token(raw: str, *, limit: int = 64) -> str:
    cleaned = _SAFE_TECH_TOKEN_RE.sub("", str(raw or "").strip())
    return cleaned[:limit]


def describe_foreground_window(fg_hwnd: int, *, game_hwnd: int = 0) -> dict[str, object]:
    """Return privacy-safe Win32 technical fingerprint of the foreground window.

    Strictly read-only and privacy-safe:
      - NEVER reads window title text (no ``GetWindowTextW``; uses ``GetWindowTextLengthW``
        only as a boolean ``fg_has_title`` indicator).
      - NEVER exposes full filesystem paths (process executable basename only).
      - NEVER exposes raw PIDs or HWNDs in logs/UI summaries.
    """
    fg_int = int(fg_hwnd or 0) if isinstance(fg_hwnd, int) and not isinstance(fg_hwnd, bool) else 0
    game_int = int(game_hwnd or 0) if isinstance(game_hwnd, int) and not isinstance(game_hwnd, bool) else 0
    fg_is_zero = fg_int <= 0
    fg_exe = ""
    fg_class = ""
    fg_size = ""
    fg_same_pid = False
    fg_overlaps_game = False
    fg_minimized = False
    fg_topmost = False
    fg_has_title = False
    fg_owned_by_game = False
    queried_win32 = False

    if sys.platform == "win32":
        if game_int > 0:
            try:
                fg_minimized = bool(_user32("IsIconic", W.BOOL, W.HWND)(game_int))
            except Exception:
                fg_minimized = False

        if not fg_is_zero:
            queried_win32 = True
            try:
                cls_buf = C.create_unicode_buffer(128)
                n_cls = int(_user32("GetClassNameW", C.c_int, W.HWND, W.LPWSTR, C.c_int)(fg_int, cls_buf, 128))
                if n_cls > 0:
                    fg_class = _sanitize_tech_token(cls_buf.value, limit=64)
            except Exception:
                fg_class = ""

            try:
                ex_style = int(_user32("GetWindowLongW", W.LONG, W.HWND, C.c_int)(fg_int, _GWL_EXSTYLE))
                fg_topmost = bool(ex_style & _WS_EX_TOPMOST)
            except Exception:
                fg_topmost = False

            try:
                # Length check ONLY — never reads or copies any window title text.
                fg_has_title = int(_user32("GetWindowTextLengthW", C.c_int, W.HWND)(fg_int)) > 0
            except Exception:
                fg_has_title = False

            if game_int > 0:
                try:
                    owner = int(_user32("GetWindow", W.HWND, W.HWND, W.UINT)(fg_int, _GW_OWNER) or 0)
                    fg_owned_by_game = owner == game_int
                except Exception:
                    fg_owned_by_game = False

            fg_pid = W.DWORD(0)
            game_pid = W.DWORD(0)
            try:
                _user32("GetWindowThreadProcessId", W.DWORD, W.HWND, C.POINTER(W.DWORD))(
                    fg_int, C.byref(fg_pid)
                )
            except Exception:
                pass
            if game_int > 0:
                try:
                    _user32("GetWindowThreadProcessId", W.DWORD, W.HWND, C.POINTER(W.DWORD))(
                        game_int, C.byref(game_pid)
                    )
                except Exception:
                    pass
            if fg_pid.value > 0 and game_pid.value > 0 and fg_pid.value == game_pid.value:
                fg_same_pid = True

            if fg_pid.value > 0:
                handle = None
                try:
                    handle = _kernel32("OpenProcess", W.HANDLE, W.DWORD, W.BOOL, W.DWORD)(
                        _PROCESS_QUERY_LIMITED_INFORMATION, False, fg_pid.value
                    )
                    if handle:
                        path_buf = C.create_unicode_buffer(512)
                        size = W.DWORD(512)
                        ok = bool(
                            _kernel32(
                                "QueryFullProcessImageNameW",
                                W.BOOL,
                                W.HANDLE,
                                W.DWORD,
                                W.LPWSTR,
                                C.POINTER(W.DWORD),
                            )(handle, 0, path_buf, C.byref(size))
                        )
                        if ok and path_buf.value:
                            fg_exe = _sanitize_tech_token(os.path.basename(path_buf.value), limit=64)
                except Exception:
                    fg_exe = ""
                finally:
                    if handle:
                        try:
                            _kernel32("CloseHandle", W.BOOL, W.HANDLE)(handle)
                        except Exception:
                            pass

            try:
                fg_rect = W.RECT()
                get_rect = _user32("GetWindowRect", W.BOOL, W.HWND, C.POINTER(W.RECT))
                if get_rect(fg_int, C.byref(fg_rect)):
                    fw = max(0, int(fg_rect.right) - int(fg_rect.left))
                    fh = max(0, int(fg_rect.bottom) - int(fg_rect.top))
                    fg_size = f"{fw}x{fh}"
                    if game_int > 0 and not fg_minimized:
                        game_rect = W.RECT()
                        if get_rect(game_int, C.byref(game_rect)):
                            ix0 = max(int(fg_rect.left), int(game_rect.left))
                            iy0 = max(int(fg_rect.top), int(game_rect.top))
                            ix1 = min(int(fg_rect.right), int(game_rect.right))
                            iy1 = min(int(fg_rect.bottom), int(game_rect.bottom))
                            fg_overlaps_game = (ix1 > ix0) and (iy1 > iy0)
            except Exception:
                fg_overlaps_game = False

    if fg_minimized:
        summary = "游戏窗口已最小化"
    elif fg_is_zero:
        summary = "fg=0(无前台窗口)"
    else:
        parts: list[str] = [f"fg={fg_exe}" if fg_exe else "fg=unknown"]
        if fg_class:
            parts.append(f"cls={fg_class}")
        if fg_size:
            parts.append(f"sz={fg_size}")
        if fg_topmost:
            parts.append("topmost")
        if fg_owned_by_game:
            parts.append("owned")
        if queried_win32 and (fg_size or fg_class):
            parts.append("titled" if fg_has_title else "notitle")
        if fg_same_pid:
            parts.append("same_pid")
        if fg_overlaps_game:
            parts.append("overlap")
        summary = "|".join(parts)[:140]

    return {
        "fg_is_zero": fg_is_zero,
        "fg_exe": fg_exe,
        "fg_class": fg_class,
        "fg_size": fg_size,
        "fg_same_pid": fg_same_pid,
        "fg_overlaps_game": fg_overlaps_game,
        "fg_minimized": fg_minimized,
        "fg_topmost": fg_topmost,
        "fg_has_title": fg_has_title,
        "fg_owned_by_game": fg_owned_by_game,
        "summary": summary,
    }


def system_tick_ms() -> int | None:
    """Return 32-bit Windows tick count in ms matching ``LASTINPUTINFO.dwTime``."""
    if sys.platform != "win32":
        return None
    try:
        val = int(_kernel32("GetTickCount64", C.c_uint64)())
        return val & 0xFFFFFFFF
    except Exception:
        try:
            return int(_kernel32("GetTickCount", W.DWORD)()) & 0xFFFFFFFF
        except Exception:
            return None


def last_input_tick_ms() -> int | None:
    """Return ``GetLastInputInfo().dwTime`` (32-bit ms tick), or None off Windows."""
    if sys.platform != "win32":
        return None
    try:
        info = _LASTINPUTINFO(cbSize=C.sizeof(_LASTINPUTINFO), dwTime=0)
        ok = bool(_user32("GetLastInputInfo", W.BOOL, C.POINTER(_LASTINPUTINFO))(C.byref(info)))
        return int(info.dwTime) & 0xFFFFFFFF if ok else None
    except Exception:
        return None


def last_input_idle_seconds() -> float | None:
    """Return seconds elapsed since the last system-wide mouse/keyboard input."""
    now_ms = system_tick_ms()
    last_ms = last_input_tick_ms()
    if now_ms is None or last_ms is None:
        return None
    elapsed_ms = (now_ms - last_ms) & 0xFFFFFFFF
    if elapsed_ms >= 0x80000000:
        return 0.0
    return float(elapsed_ms) / 1000.0


def human_input_since_tick(own_tick_ms: int, *, grace_ms: int = 400) -> bool | None:
    """Return True if a physical input event occurred strictly after ``own_tick_ms + grace_ms``."""
    last_ms = last_input_tick_ms()
    if last_ms is None:
        return None
    delta = (last_ms - (int(own_tick_ms) & 0xFFFFFFFF)) & 0xFFFFFFFF
    if delta == 0 or delta >= 0x80000000:
        return False
    return delta > max(0, int(grace_ms))


def check_point_occlusion(point: tuple[int, int], game_hwnd: int) -> tuple[bool, int]:
    """Return ``(hits_game, root_hwnd)`` for the topmost visible window at physical ``point``."""
    if sys.platform != "win32" or not isinstance(game_hwnd, int) or game_hwnd <= 0:
        return (False, 0)
    try:
        with dpi_aware_v2():
            pt = W.POINT(int(point[0]), int(point[1]))
            hit = int(_user32("WindowFromPoint", W.HWND, W.POINT)(pt) or 0)
            if hit <= 0:
                return (False, 0)
            if hit == game_hwnd:
                return (True, game_hwnd)
            root = int(_user32("GetAncestor", W.HWND, W.HWND, W.UINT)(hit, _GA_ROOT) or 0)
            effective_root = root if root > 0 else hit
            return (effective_root == game_hwnd, effective_root)
    except Exception:
        return (False, 0)


def point_hits_window(point: tuple[int, int], game_hwnd: int) -> bool:
    """Return True only if the topmost visible window at physical ``point`` belongs to ``game_hwnd``."""
    hits, _root = check_point_occlusion(point, game_hwnd)
    return hits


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
