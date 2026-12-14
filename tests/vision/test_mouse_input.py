"""Unit tests for the unified Windows SendInput mouse delivery module."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from guance.infrastructure.windows import mouse_input


def test_normalize_virtual_point_roundtrips_every_pixel_including_negative_monitor() -> None:
    bounds = (-1920, 0, 3840, 1080)
    for x in (-1920, -1000, -1, 0, 960, 1919):
        for y in (0, 540, 1079):
            nx, ny = mouse_input.normalize_virtual_point(x, y, bounds)
            assert 0 <= nx <= 65535 and 0 <= ny <= 65535
            assert (-1920 + (nx * 3840) // 65536) == x
            assert ((ny * 1080) // 65536) == y


def test_normalize_virtual_point_rejects_out_of_bounds_and_invalid_size() -> None:
    with pytest.raises(mouse_input.MouseInputError, match="monitor_bounds_unknown"):
        mouse_input.normalize_virtual_point(0, 0, (0, 0, 0, 1080))
    with pytest.raises(mouse_input.MouseInputError, match="outside_virtual_screen"):
        mouse_input.normalize_virtual_point(1920, 100, (0, 0, 1920, 1080))
    with pytest.raises(mouse_input.MouseInputError, match="outside_virtual_screen"):
        mouse_input.normalize_virtual_point(-1, 100, (0, 0, 1920, 1080))


def test_click_points_delivers_sequence_and_restores_cursor(monkeypatch) -> None:
    cursor = [50, 60]
    events = []

    monkeypatch.setattr(mouse_input, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(mouse_input, "dpi_aware_v2", lambda: nullcontext())
    monkeypatch.setattr(mouse_input, "get_cursor_pos", lambda: tuple(cursor))
    monkeypatch.setattr(mouse_input, "key_pressed", lambda vk: False)

    def fake_move(x, y):
        cursor[:] = [x, y]
        events.append(("move", x, y))

    monkeypatch.setattr(mouse_input, "move_to", fake_move)
    monkeypatch.setattr(mouse_input, "press_left", lambda: events.append(("down", *cursor)))
    monkeypatch.setattr(mouse_input, "release_left", lambda: events.append(("up", *cursor)))

    count = mouse_input.click_points([(200, 300), (260, 300)], sleep=lambda _s: None)

    assert count == 2
    assert tuple(cursor) == (50, 60)
    assert events == [
        ("move", 200, 300),
        ("down", 200, 300),
        ("up", 200, 300),
        ("move", 260, 300),
        ("down", 260, 300),
        ("up", 260, 300),
        ("move", 50, 60),
    ]


def test_click_points_aborts_on_user_mouse_drift_and_does_not_yank_cursor(monkeypatch) -> None:
    cursor = [50, 60]
    events = []

    monkeypatch.setattr(mouse_input, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(mouse_input, "dpi_aware_v2", lambda: nullcontext())
    monkeypatch.setattr(mouse_input, "get_cursor_pos", lambda: tuple(cursor))
    monkeypatch.setattr(mouse_input, "key_pressed", lambda vk: False)

    def fake_move(x, y):
        cursor[:] = [x, y]
        events.append(("move", x, y))

    def fake_sleep(_s):
        # User moves mouse away during hover on second point.
        if cursor == [260, 300]:
            cursor[:] = [400, 400]

    monkeypatch.setattr(mouse_input, "move_to", fake_move)
    monkeypatch.setattr(mouse_input, "press_left", lambda: events.append(("down", *cursor)))
    monkeypatch.setattr(mouse_input, "release_left", lambda: events.append(("up", *cursor)))

    with pytest.raises(mouse_input.MouseInputError, match="user_mouse_moved"):
        mouse_input.click_points([(200, 300), (260, 300)], sleep=fake_sleep)

    # First click finished, second click never pressed, cursor stayed where user moved it.
    assert ("down", 200, 300) in events and ("up", 200, 300) in events
    assert ("down", 260, 300) not in events
    assert tuple(cursor) == (400, 400)


def test_click_points_aborts_on_f9_hotkey(monkeypatch) -> None:
    monkeypatch.setattr(mouse_input, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(mouse_input, "dpi_aware_v2", lambda: nullcontext())
    monkeypatch.setattr(mouse_input, "get_cursor_pos", lambda: (10, 10))
    monkeypatch.setattr(
        mouse_input, "key_pressed", lambda vk: vk == mouse_input.VK_EMERGENCY_STOP
    )
    with pytest.raises(mouse_input.MouseInputError, match="hotkey_stop"):
        mouse_input.click_points([(200, 300)], sleep=lambda _s: None)


def test_click_points_always_releases_left_button_on_error(monkeypatch) -> None:
    cursor = [10, 10]
    released = []
    monkeypatch.setattr(mouse_input, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(mouse_input, "dpi_aware_v2", lambda: nullcontext())
    monkeypatch.setattr(mouse_input, "get_cursor_pos", lambda: tuple(cursor))
    monkeypatch.setattr(mouse_input, "key_pressed", lambda vk: False)
    monkeypatch.setattr(mouse_input, "move_to", lambda x, y: cursor.__setitem__(slice(None), [x, y]))
    monkeypatch.setattr(mouse_input, "press_left", lambda: None)
    monkeypatch.setattr(mouse_input, "release_left", lambda: released.append(True))

    calls = 0

    def exploding_sleep(_s):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted mid-press")

    with pytest.raises(RuntimeError, match="interrupted mid-press"):
        mouse_input.click_points([(200, 300)], sleep=exploding_sleep)
    assert released == [True]


def test_non_windows_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(mouse_input, "sys", SimpleNamespace(platform="linux"))
    assert not mouse_input.key_pressed(mouse_input.VK_EMERGENCY_STOP)
    assert not mouse_input.poll_hotkey_edge()
    with pytest.raises(mouse_input.MouseInputError, match="windows_required"):
        mouse_input.click_points([(100, 100)])


def test_click_points_parks_cursor_at_safe_spot_when_requested_and_respects_user_move(
    monkeypatch,
) -> None:
    cursor = [50, 60]
    events = []

    monkeypatch.setattr(mouse_input, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(mouse_input, "dpi_aware_v2", lambda: nullcontext())
    monkeypatch.setattr(mouse_input, "get_cursor_pos", lambda: tuple(cursor))
    monkeypatch.setattr(mouse_input, "key_pressed", lambda vk: False)

    def fake_move(x, y):
        cursor[:] = [x, y]
        events.append(("move", x, y))

    monkeypatch.setattr(mouse_input, "move_to", fake_move)
    monkeypatch.setattr(mouse_input, "press_left", lambda: events.append(("down", *cursor)))
    monkeypatch.setattr(mouse_input, "release_left", lambda: events.append(("up", *cursor)))

    count = mouse_input.click_points(
        [(200, 300)], park_pos=(120, 80), sleep=lambda _s: None
    )
    assert count == 1
    assert tuple(cursor) == (120, 80)
    assert events[-1] == ("move", 120, 80)

    # If the user moves the mouse during the click, abort and never yank cursor to park_pos.
    cursor[:] = [50, 60]
    events.clear()

    def drift_sleep(_s):
        if cursor == [200, 300]:
            cursor[:] = [420, 420]

    with pytest.raises(mouse_input.MouseInputError, match="user_mouse_moved"):
        mouse_input.click_points([(200, 300)], park_pos=(120, 80), sleep=drift_sleep)
    assert tuple(cursor) == (420, 420)
    assert ("move", 120, 80) not in events


def test_click_points_ignores_passive_mouse_drift_when_abort_disabled_and_recenters_before_click(
    monkeypatch,
) -> None:
    cursor = [50, 60]
    events = []
    held_vk = [0]

    monkeypatch.setattr(mouse_input, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(mouse_input, "dpi_aware_v2", lambda: nullcontext())
    monkeypatch.setattr(mouse_input, "get_cursor_pos", lambda: tuple(cursor))
    monkeypatch.setattr(mouse_input, "key_pressed", lambda vk: vk == held_vk[0])

    def fake_move(x, y):
        cursor[:] = [x, y]
        events.append(("move", x, y))

    # Simulate accidental mouse brush during hover on point 1 AND between points 1 and 2.
    def drift_sleep(delay):
        if delay == 0.025 and cursor == [200, 300]:
            cursor[:] = [285, 340]
        elif delay == 0.085:
            cursor[:] = [500, 500]

    monkeypatch.setattr(mouse_input, "move_to", fake_move)
    monkeypatch.setattr(mouse_input, "press_left", lambda: events.append(("down", *cursor)))
    monkeypatch.setattr(mouse_input, "release_left", lambda: events.append(("up", *cursor)))

    count = mouse_input.click_points(
        [(200, 300), (260, 300)],
        park_pos=(120, 80),
        abort_on_mouse_move=False,
        sleep=drift_sleep,
    )
    assert count == 2
    # Point 1 drifted to (285, 340) during hover, so it re-centered to (200, 300) before pressing!
    assert ("down", 200, 300) in events and ("up", 200, 300) in events
    assert ("down", 285, 340) not in events
    assert ("down", 260, 300) in events and ("up", 260, 300) in events
    assert events.count(("move", 200, 300)) == 2

    # F9 hotkey and held mouse/modifier keys MUST still abort immediately!
    held_vk[0] = mouse_input.VK_EMERGENCY_STOP
    with pytest.raises(mouse_input.MouseInputError, match="hotkey_stop"):
        mouse_input.click_points([(200, 300)], abort_on_mouse_move=False, sleep=lambda _s: None)

    held_vk[0] = 0x01  # VK_LBUTTON held
    with pytest.raises(mouse_input.MouseInputError, match="input_held"):
        mouse_input.click_points([(200, 300)], abort_on_mouse_move=False, sleep=lambda _s: None)


def test_describe_foreground_window_privacy_safe_and_non_windows_fallback(monkeypatch) -> None:
    info_zero = mouse_input.describe_foreground_window(0, game_hwnd=0)
    assert info_zero["fg_is_zero"] is True
    assert info_zero["summary"] == "fg=0(无前台窗口)"
    assert "title" not in info_zero and "window_title" not in info_zero

    monkeypatch.setattr(mouse_input, "sys", SimpleNamespace(platform="linux"))
    info_non_win = mouse_input.describe_foreground_window(1234, game_hwnd=5678)
    assert info_non_win["fg_is_zero"] is False
    assert info_non_win["fg_exe"] == ""
    assert info_non_win["fg_size"] == ""
    assert info_non_win["fg_topmost"] is False
    assert info_non_win["fg_has_title"] is False
    assert info_non_win["fg_owned_by_game"] is False
    assert info_non_win["summary"] == "fg=unknown"


def test_describe_foreground_window_win32_geometry_style_and_never_reads_title_text(
    monkeypatch,
) -> None:
    called_user32: list[str] = []

    def fake_user32(name, restype, *argtypes):
        called_user32.append(name)
        if name == "IsIconic":
            return lambda hwnd: False
        if name == "GetClassNameW":
            def _cls(hwnd, buf, n):
                buf.value = "Chrome_WidgetWin_0"
                return len(buf.value)
            return _cls
        if name == "GetWindowLongW":
            return lambda hwnd, idx: mouse_input._WS_EX_TOPMOST
        if name == "GetWindowTextLengthW":
            return lambda hwnd: 12
        if name == "GetWindow":
            return lambda hwnd, cmd: 5678
        if name == "GetWindowThreadProcessId":
            def _pid(hwnd, out_ptr):
                out_ptr._obj.value = 1001 if hwnd == 1234 else 2002
                return 1
            return _pid
        if name == "GetWindowRect":
            def _rect(hwnd, out_ptr):
                r = out_ptr._obj
                if hwnd == 1234:
                    r.left, r.top, r.right, r.bottom = 120, 80, 600, 400
                else:
                    r.left, r.top, r.right, r.bottom = 100, 50, 960, 530
                return True
            return _rect
        raise AssertionError(f"unexpected user32 call: {name}")

    def fake_kernel32(name, restype, *argtypes):
        if name == "OpenProcess":
            return lambda access, inherit, pid: 99
        if name == "QueryFullProcessImageNameW":
            def _q(h, flags, buf, size_ptr):
                buf.value = r"C:\Program Files\WeChat\WeChatAppEx.exe"
                return True
            return _q
        if name == "CloseHandle":
            return lambda h: True
        raise AssertionError(f"unexpected kernel32 call: {name}")

    monkeypatch.setattr(mouse_input, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(mouse_input, "_user32", fake_user32)
    monkeypatch.setattr(mouse_input, "_kernel32", fake_kernel32)

    info = mouse_input.describe_foreground_window(1234, game_hwnd=5678)
    assert info["fg_exe"] == "WeChatAppEx.exe"
    assert info["fg_class"] == "Chrome_WidgetWin_0"
    assert info["fg_size"] == "480x320"
    assert info["fg_topmost"] is True
    assert info["fg_has_title"] is True
    assert info["fg_owned_by_game"] is True
    assert info["fg_same_pid"] is False
    assert info["fg_overlaps_game"] is True
    assert "sz=480x320" in str(info["summary"])
    assert "topmost" in str(info["summary"])
    assert "owned" in str(info["summary"])
    assert "titled" in str(info["summary"])
    # Strict privacy guardrail: NEVER call GetWindowTextW or expose full path / title text.
    assert "GetWindowTextW" not in called_user32
    assert "Program Files" not in str(info["summary"])


def test_human_input_since_tick_and_idle_seconds_handle_32bit_wraparound(monkeypatch) -> None:
    tick_now = [10_500]
    tick_last = [10_000]
    monkeypatch.setattr(mouse_input, "system_tick_ms", lambda: tick_now[0])
    monkeypatch.setattr(mouse_input, "last_input_tick_ms", lambda: tick_last[0])

    # Before or equal to own click tick -> no human input
    assert mouse_input.human_input_since_tick(10_000) is False
    assert mouse_input.human_input_since_tick(10_020) is False
    # Within 400ms grace after own click -> no human input
    tick_last[0] = 10_350
    assert mouse_input.human_input_since_tick(10_000, grace_ms=400) is False
    # Strictly after 400ms grace -> human input detected!
    tick_last[0] = 10_401
    assert mouse_input.human_input_since_tick(10_000, grace_ms=400) is True

    # 32-bit wraparound across 0xFFFFFFFF -> 0x00000000
    tick_last[0] = 0x00000050
    assert mouse_input.human_input_since_tick(0xFFFFFF00, grace_ms=400) is False  # delta=0x150=336ms
    tick_last[0] = 0x00000200
    assert mouse_input.human_input_since_tick(0xFFFFFF00, grace_ms=400) is True   # delta=0x300=768ms

    tick_now[0] = 0x00002710  # 10,000
    tick_last[0] = 0xFFFFD8F0  # -10,000 -> 20.0s idle across wraparound
    assert mouse_input.last_input_idle_seconds() == pytest.approx(20.0)


def test_point_hits_window_fail_closed_and_ancestor_matching(monkeypatch) -> None:
    monkeypatch.setattr(mouse_input, "sys", SimpleNamespace(platform="linux"))
    assert mouse_input.point_hits_window((100, 100), 555) is False

    monkeypatch.setattr(mouse_input, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(mouse_input, "dpi_aware_v2", lambda: nullcontext())
    assert mouse_input.point_hits_window((100, 100), 0) is False

    hit_hwnd = [555]
    root_hwnd = [555]

    def fake_user32(name, restype, *argtypes):
        if name == "WindowFromPoint":
            return lambda pt: hit_hwnd[0]
        if name == "GetAncestor":
            return lambda hwnd, flags: root_hwnd[0]
        raise AssertionError(f"unexpected user32 call: {name}")

    monkeypatch.setattr(mouse_input, "_user32", fake_user32)
    # Direct hit on game window
    assert mouse_input.point_hits_window((300, 300), 555) is True
    # Child control belonging to game window root
    hit_hwnd[0] = 777
    root_hwnd[0] = 555
    assert mouse_input.point_hits_window((300, 300), 555) is True
    # Occluded by another top-level window
    hit_hwnd[0] = 888
    root_hwnd[0] = 888
    assert mouse_input.point_hits_window((300, 300), 555) is False
