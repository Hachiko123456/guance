"""Minimal live SendInput verification probe for a foreground Tencent Daguandan window.

Default mode is read-only (--dry-run): captures the visible game window, runs HandReader,
and prints the detected slots and physical screen click centers.
Pass --click-slot N (1-based) to toggle slot N up and back down once via SendInput.
Press F9 or move the mouse at any time to abort immediately.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from guance.infrastructure.vision.hand import HandReader
from guance.infrastructure.vision.window import game_title
from guance.infrastructure.windows import mouse_input
from guance.infrastructure.windows.rematch_input import _screen, capture_window_ref


def _find_game_hwnd() -> int | None:
    import win32gui

    found: list[int] = []

    def enum_cb(hwnd, _extra):
        if win32gui.IsWindowVisible(hwnd) and not win32gui.IsIconic(hwnd):
            if game_title(win32gui.GetWindowText(hwnd)):
                found.append(hwnd)

    win32gui.EnumWindows(enum_cb, None)
    return found[0] if len(found) == 1 else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SendInput card click on live game window")
    parser.add_argument("--click-slot", type=int, default=0,
                        help="1-based hand slot to toggle twice (0 = read-only dry-run)")
    parser.add_argument("--toggle-back-delay", type=float, default=0.8,
                        help="seconds to wait between first click and toggle-back click")
    args = parser.parse_args()

    if sys.platform != "win32":
        print("Windows only.", file=sys.stderr)
        return 2

    import win32gui

    hwnd = _find_game_hwnd()
    if hwnd is None:
        print("未找到唯一的可见「大掼蛋（腾讯）」窗口。")
        return 1

    with mouse_input.dpi_aware_v2():
        rect = win32gui.GetWindowRect(hwnd)
        size = (rect[2] - rect[0], rect[3] - rect[1])
        ref = capture_window_ref(hwnd, 0, size)
        if ref is None:
            print(f"窗口校验未通过：hwnd={hwnd}, rect={rect}")
            return 1
        rgb = _screen(ref.rect)

    reading = HandReader().read(rgb)
    if not reading.readable:
        print(f"当前帧未读出清晰手牌：{reading.wait_reason}")
        return 1

    ox, oy = ref.rect[:2]
    print(f"窗口 hwnd={ref.hwnd} rect={ref.rect} dpi={ref.dpi} 识别到 {len(reading.cards)} 张牌：")
    centers: list[tuple[int, int]] = []
    for idx, card in enumerate(reading.cards, 1):
        l, t, r, b = card.corner
        cx, cy = ox + (l + r) // 2, oy + (t + b) // 2
        centers.append((cx, cy))
        mark = "↑已抬起" if card.raised else "  "
        print(f"  [{idx:2d}] {card.face:4s} {mark} corner={card.corner} -> screen=({cx}, {cy})")

    if args.click_slot <= 0:
        print("只读模式完成（如需真机测试点牌，请加参数 --click-slot 1）。")
        return 0
    if not 1 <= args.click_slot <= len(centers):
        print(f"槽位超出范围：1..{len(centers)}")
        return 2
    if win32gui.GetForegroundWindow() != ref.hwnd:
        print("请先将大掼蛋窗口置为前台，2 秒后开始点击……")
        time.sleep(2.0)
        if win32gui.GetForegroundWindow() != ref.hwnd:
            print("大掼蛋窗口仍未在前台，已中止。")
            return 1

    pt = centers[args.click_slot - 1]
    print(f"点击槽位 {args.click_slot} @ {pt}（按 F9 或移动鼠标立即中止）……")
    mouse_input.click_points([pt], guard=lambda: win32gui.GetForegroundWindow() == ref.hwnd)
    time.sleep(max(0.1, args.toggle_back_delay))
    mouse_input.click_points([pt], guard=lambda: win32gui.GetForegroundWindow() == ref.hwnd)
    print("已完成抬起并还原，请核对游戏内是否正常响应。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
