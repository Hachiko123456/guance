"""Build the public in-game action button glyph bank (出牌 / 不出 / 要不起 / 提示 / 加倍 / 不加倍).

Only tight grayscale glyph crops (64x30..88x30) in normalized 861x484 table space
are stored. No whole frame, hand, avatar, player name, or account info is included.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
import zlib

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from guance.infrastructure.vision.hand import HEIGHT, WIDTH, _table  # noqa: E402

DEFAULT_LEAD_VIDEO = Path(r"E:\obs-video\2026-11-23 13-08-46.mp4")
DEFAULT_FOLLOW_VIDEO = Path(r"E:\obs-video\2026-11-25 21-22-53.mp4")
DEFAULT_DOUBLE_VIDEO = Path(r"E:\obs-video\2026-11-22 16-37-21.mp4")
DEFAULT_OUT = ROOT / "src" / "guance" / "infrastructure" / "vision" / "play_button_templates.json"

# Source timestamps (seconds) with clean, cursor-free action buttons.
_SOURCES = {
    "play": ("lead", 22.0, (505, 170, 569, 200)),
    "hint": ("lead", 22.0, (293, 170, 358, 200)),
    "pass": ("follow", 99.5, (229, 170, 293, 200)),
    "cant_beat": ("cant_beat", 134.5, (429, 170, 514, 200)),
    "double": ("double", 8.0, (188, 170, 276, 200)),
    "no_double": ("double", 8.0, (616, 170, 703, 200)),
}


def _normalized_frame(video_path: Path, seconds: float):
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
        ok, bgr = cap.read()
        if not ok:
            raise ValueError(f"failed to read {video_path} at {seconds}s")
    finally:
        cap.release()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    window = _table(rgb)
    if window is None:
        raise ValueError(f"table not detected in {video_path} at {seconds}s")
    return window.rgb


def build_bank(lead_video: Path, follow_video: Path, double_video: Path = DEFAULT_DOUBLE_VIDEO) -> dict:
    frames = {
        "lead": _normalized_frame(lead_video, 22.0),
        "cant_beat": _normalized_frame(lead_video, 134.5),
        "follow": _normalized_frame(follow_video, 99.5),
        "double": _normalized_frame(double_video, 8.0),
    }
    glyphs: dict[str, dict] = {}
    for name, (kind, _sec, (l, t, r, b)) in _SOURCES.items():
        gray = cv2.cvtColor(frames[kind][t:b, l:r], cv2.COLOR_RGB2GRAY)
        if float(gray.std()) < 20.0:
            raise ValueError(f"low-contrast glyph for {name}: std={gray.std():.1f}")
        quantized = gray & 0xFC
        glyphs[name] = {
            "shape": list(quantized.shape),
            "box": [l, t, r, b],
            "data": base64.b64encode(zlib.compress(quantized.tobytes(), level=9)).decode("ascii"),
        }
    return {
        "version": 3,
        "frame_size": [WIDTH, HEIGHT],
        "glyphs": glyphs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build play/pass/double action button glyph templates")
    parser.add_argument("--lead-video", type=Path, default=DEFAULT_LEAD_VIDEO)
    parser.add_argument("--follow-video", type=Path, default=DEFAULT_FOLLOW_VIDEO)
    parser.add_argument("--double-video", type=Path, default=DEFAULT_DOUBLE_VIDEO)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    bank = build_bank(args.lead_video, args.follow_video, args.double_video)
    args.out.write_text(json.dumps(bank, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(bank['glyphs'])} button glyphs to {args.out} ({args.out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
