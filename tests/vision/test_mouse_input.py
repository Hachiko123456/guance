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
