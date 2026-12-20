"""Win32 always-on-top layering and zero-overlap side-dock geometry helpers.

Strictly infrastructure/platform-only: zero imports from ``guance.application``
or ``guance.presentation``. Pure geometry math stays directly unit-testable on
all platforms.
"""
from __future__ import annotations

import ctypes as C
from ctypes import wintypes as W
from functools import lru_cache
import sys
from typing import Any

_HWND_TOPMOST = W.HWND(-1)
_HWND_NOTOPMOST = W.HWND(-2)
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_DPI_PER_MONITOR_V2 = -4
_TITLE_TRANSLATION = str.maketrans({" ": "", "（": "(", "）": ")"})


@lru_cache
def _user32(name: str, result, *args):
    lib = C.WinDLL("user32", use_last_error=True, winmode=0x800)
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


@lru_cache
def _dwmapi(name: str, result, *args):
    lib = C.WinDLL("dwmapi", use_last_error=True, winmode=0x800)
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


def _is_game_title(title: str) -> bool:
    return str(title or "").translate(_TITLE_TRANSLATION) == "大掼蛋(腾讯)"


def set_window_topmost(hwnd: int, topmost: bool) -> bool:
    """Toggle HWND_TOPMOST / HWND_NOTOPMOST without recreating the window or stealing focus."""
    if sys.platform != "win32" or not isinstance(hwnd, int) or hwnd <= 0:
        return False
    try:
        is_win = _user32("IsWindow", W.BOOL, W.HWND)
        if not is_win(hwnd):
            return False
        set_pos = _user32(
            "SetWindowPos",
            W.BOOL,
            W.HWND,
            W.HWND,
            C.c_int,
            C.c_int,
            C.c_int,
            C.c_int,
            W.UINT,
        )
        insert_after = _HWND_TOPMOST if topmost else _HWND_NOTOPMOST
        flags = _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE
        return bool(set_pos(hwnd, insert_after, 0, 0, 0, 0, flags))
    except Exception:
        return False


def _window_physical_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    if sys.platform != "win32" or not isinstance(hwnd, int) or hwnd <= 0:
        return None
    set_dpi = _user32("SetThreadDpiAwarenessContext", W.HANDLE, W.HANDLE)
    prev = set_dpi(_DPI_PER_MONITOR_V2)
    try:
        rect = W.RECT()
        try:
            hr = int(
                _dwmapi("DwmGetWindowAttribute", W.LONG, W.HWND, W.DWORD, C.c_void_p, W.DWORD)(
                    hwnd, _DWMWA_EXTENDED_FRAME_BOUNDS, C.byref(rect), C.sizeof(rect)
                )
            )
            if hr == 0 and rect.right > rect.left and rect.bottom > rect.top:
                return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
        except Exception:
            pass
        if _user32("GetWindowRect", W.BOOL, W.HWND, C.POINTER(W.RECT))(hwnd, C.byref(rect)):
            if rect.right > rect.left and rect.bottom > rect.top:
                return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
        return None
    except Exception:
        return None
    finally:
        if prev:
            try:
                set_dpi(prev)
            except Exception:
                pass


class _MONITORINFO(C.Structure):
    _fields_ = [
        ("cbSize", W.DWORD),
        ("rcMonitor", W.RECT),
        ("rcWork", W.RECT),
        ("dwFlags", W.DWORD),
    ]


def _monitor_physical_rect_for_hwnd(hwnd: int) -> tuple[int, int, int, int] | None:
    if sys.platform != "win32" or not isinstance(hwnd, int) or hwnd <= 0:
        return None
    set_dpi = _user32("SetThreadDpiAwarenessContext", W.HANDLE, W.HANDLE)
    prev = set_dpi(_DPI_PER_MONITOR_V2)
    try:
        hmon = _user32("MonitorFromWindow", W.HANDLE, W.HWND, W.DWORD)(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        if not hmon:
            return None
        info = _MONITORINFO()
        info.cbSize = C.sizeof(_MONITORINFO)
        if not _user32("GetMonitorInfoW", W.BOOL, W.HANDLE, C.POINTER(_MONITORINFO))(hmon, C.byref(info)):
            return None
        r = info.rcMonitor
        return (int(r.left), int(r.top), int(r.right), int(r.bottom))
    except Exception:
        return None
    finally:
        if prev:
            try:
                set_dpi(prev)
            except Exception:
                pass


def find_game_window_info(game_hwnd: int = 0) -> dict[str, Any] | None:
    """Return physical rect and monitor bounds of the visible Daguandan window, or None."""
    if sys.platform != "win32":
        return None
    try:
        is_win = _user32("IsWindow", W.BOOL, W.HWND)
        is_vis = _user32("IsWindowVisible", W.BOOL, W.HWND)
        is_iconic = _user32("IsIconic", W.BOOL, W.HWND)
        target_hwnd = 0
        if isinstance(game_hwnd, int) and game_hwnd > 0:
            if is_win(game_hwnd) and is_vis(game_hwnd) and not is_iconic(game_hwnd):
                target_hwnd = game_hwnd
        if target_hwnd <= 0:
            matches: list[int] = []
            enum_proc = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
            get_len = _user32("GetWindowTextLengthW", C.c_int, W.HWND)
            get_text = _user32("GetWindowTextW", C.c_int, W.HWND, W.LPWSTR, C.c_int)

            def _cb(hwnd: int, _lparam: int) -> bool:
                if not is_vis(hwnd) or is_iconic(hwnd):
                    return True
                n = int(get_len(hwnd))
                if n <= 0 or n > 128:
                    return True
                buf = C.create_unicode_buffer(n + 1)
                if get_text(hwnd, buf, n + 1) > 0 and _is_game_title(buf.value):
                    matches.append(int(hwnd))
                return True

            _user32("EnumWindows", W.BOOL, enum_proc, W.LPARAM)(enum_proc(_cb), 0)
            if len(matches) != 1:
                return None
            target_hwnd = matches[0]
        rect = _window_physical_rect(target_hwnd)
        if rect is None:
            return None
        return {
            "hwnd": int(target_hwnd),
            "rect": rect,
            "monitor_rect": _monitor_physical_rect_for_hwnd(target_hwnd),
        }
    except Exception:
        return None


def find_game_window_rect(game_hwnd: int = 0) -> tuple[int, int, int, int] | None:
    """Return physical (left, top, right, bottom) of the visible Daguandan window, or None."""
    info = find_game_window_info(game_hwnd)
    if not info:
        return None
    rect = info.get("rect")
    return tuple(rect) if isinstance(rect, tuple) and len(rect) == 4 else None


def compute_non_overlapping_snap_rect(
    game_rect: tuple[int, int, int, int],
    work_area: tuple[int, int, int, int],
    *,
    desired_width: int,
    desired_height: int,
    min_width: int = 340,
    min_height: int = 220,
    gap: int = 6,
) -> dict[str, Any]:
    """Compute a zero-overlap dock placement beside ``game_rect`` inside ``work_area``.

    All coordinates are in the same coordinate space (logical pixels):
    ``game_rect = (left, top, right, bottom)``,
    ``work_area = (x, y, width, height)``.
    """
    gl, gt, gr, gb = (int(v) for v in game_rect)
    wx, wy, ww, wh = (int(v) for v in work_area)
    if ww <= 0 or wh <= 0 or gr <= gl or gb <= gt:
        return {
            "ok": False,
            "reason": "invalid_bounds",
            "message": "无法获取有效屏幕或游戏窗口区域",
        }
    wr = wx + ww
    wb = wy + wh
    gap = max(0, int(gap))
    min_w = max(1, min(int(min_width), ww))
    min_h = max(1, min(int(min_height), wh))
    pref_w = max(min_w, min(int(desired_width), ww))
    pref_h = max(min_h, min(int(desired_height), wh))

    right_avail = wr - (gr + gap)
    left_avail = (gl - gap) - wx
    bottom_avail = wb - (gb + gap)
    top_avail = (gt - gap) - wy

    def _side_result(side: str, avail_w: int) -> dict[str, Any]:
        w = min(pref_w, avail_w)
        h = min(pref_h, wh)
        x = (gr + gap) if side == "right" else (gl - gap - w)
        y = max(wy, min(gt, wb - h))
        return {
            "ok": True,
            "side": side,
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "message": f"已贴靠至大掼蛋{'右侧' if side == 'right' else '左侧'}（无遮挡）",
        }

    def _vertical_result(side: str, avail_h: int) -> dict[str, Any]:
        h = min(pref_h, avail_h)
        w = min(max(pref_w, min(gr - gl, ww)), ww)
        y = (gb + gap) if side == "bottom" else (gt - gap - h)
        x = max(wx, min(gl, wr - w))
        return {
            "ok": True,
            "side": side,
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "message": f"已贴靠至大掼蛋{'下方' if side == 'bottom' else '上方'}（无遮挡）",
        }

    # Prefer horizontal side-by-side placement first (right if it fits desired width, else wider side).
    if right_avail >= pref_w:
        return _side_result("right", right_avail)
    if left_avail >= pref_w:
        return _side_result("left", left_avail)
    if max(right_avail, left_avail) >= min_w:
        if right_avail >= left_avail:
            return _side_result("right", right_avail)
        return _side_result("left", left_avail)

    # Fall back to vertical non-overlapping placement (bottom preferred over top).
    if bottom_avail >= pref_h:
        return _vertical_result("bottom", bottom_avail)
    if top_avail >= pref_h:
        return _vertical_result("top", top_avail)
    if max(bottom_avail, top_avail) >= min_h:
        if bottom_avail >= top_avail:
            return _vertical_result("bottom", bottom_avail)
        return _vertical_result("top", top_avail)

    return {
        "ok": False,
        "reason": "no_non_overlapping_space",
        "message": "大掼蛋窗口占满屏幕，请先稍微缩小大掼蛋窗口后再点「贴靠游戏旁」以防遮挡出牌区",
    }


__all__ = [
    "compute_non_overlapping_snap_rect",
    "find_game_window_info",
    "find_game_window_rect",
    "set_window_topmost",
]
