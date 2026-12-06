"""Build the public UI glyph bank from one OBS game and one verified pregame still.

Use the original 2026-11-23 13-08-46 recording and the 1293x771 window image
saved on 2026-11-26 at 19:44:41 local time. The separate 1394x828 official
replay still (2026-11-25 23:39:51) supplies rejection glyphs only. The 11-25
OBS game is validation only.
No whole frame, player name, avatar, balance or hand is included in the bank.
"""

from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

import cv2
import numpy as np

SETTLEMENT = {
    "再": (661, 543, 697, 580), "来": (696, 543, 732, 580),
    "一": (731, 543, 766, 580), "局": (766, 543, 800, 580),
    "换": (384, 543, 420, 580), "桌": (428, 543, 464, 580),
    "review": (850, 42, 927, 63), "replay_link": (937, 42, 1014, 63),
    "rank_suffix": (693, 184, 721, 214),
    "ad_offer": (837, 493, 920, 512),  # 看广告可领; exclude the variable award.
}
LOBBY = {"classic_tile": (198, 439, 305, 495), "quick_start": (982, 566, 1116, 610)}
PLAYING = {
    "teammate": (536, 75, 571, 92),
    "entry_name": (467, 274, 572, 298), "entry_level": (509, 274, 531, 298),
    "entry_score": (629, 274, 703, 298), "entry_first_digit": (630, 274, 641, 297),
}
ROOM = {
    "middle_name": (466, 274, 572, 298), "middle_level": (509, 274, 531, 298),
    "middle_score": (630, 274, 703, 298), "middle_first_digit": (630, 274, 643, 298),
    "base_label": (581, 274, 630, 298), "start": (500, 407, 654, 449),
    "ticket_label": (978, 514, 1050, 537), "cap_label": (978, 539, 1050, 562),
    "ticket_unit": (1108, 514, 1131, 537), "cap_unit": (1108, 539, 1131, 562),
}


def _frame(video, number, width, bottom):
    video.set(cv2.CAP_PROP_POS_FRAMES, number)
    ok, frame = video.read()
    if not ok:
        raise ValueError(f"missing source frame {number}")
    return cv2.resize(frame[30:bottom, :width], (1152, 648), interpolation=cv2.INTER_AREA)


def _encode(box, pixels):
    encoded = base64.b64encode(zlib.compress(pixels.tobytes(), level=9)).decode("ascii")
    return {"box": box, "shape": pixels.shape, "data": encoded}


def build(video_path: Path, room_bgr: np.ndarray, replay_bgr: np.ndarray) -> dict:
    if room_bgr.shape != (771, 1293, 3):
        raise ValueError("expected the original 1293x771 pregame window")
    if replay_bgr.shape != (828, 1394, 3):
        raise ValueError("expected the original 1394x828 official replay window")
    video = cv2.VideoCapture(str(video_path))
    try:
        lobby = _frame(video, 0, 861, 514)
        entry = _frame(video, 205, 1152, 678)
        playing = _frame(video, 360, 1152, 678)
        settlement = _frame(video, 7890, 1152, 678)
    finally:
        video.release()
    room = cv2.resize(room_bgr[44:], (1152, 648), interpolation=cv2.INTER_AREA)
    replay = cv2.resize(replay_bgr[44:], (1152, 648), interpolation=cv2.INTER_AREA)
    patches = {}
    for frame, regions in ((settlement, SETTLEMENT), (lobby, LOBBY),
                           (playing, PLAYING), (room, ROOM),
                           (entry, {"invite": (548, 18, 604, 80)}),
                           (replay, {"share_replay": (349, 542, 492, 580),
                                     "go_match": (680, 542, 783, 580)})):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        for key, (x, y, r, b) in regions.items():
            glyph = gray[y:b, x:r]
            if glyph.std() < 3:
                raise ValueError(f"missing glyph {key}")
            patches[key] = _encode((x, y, r, b), glyph & 0xFC)

    # Read only the public characters 回/放 from the official replay button and
    # 中 from the verified venue plate. This word can veto, never grant, a target.
    letters = []
    for source, box in ((replay, (422, 543, 454, 579)), (replay, (454, 543, 491, 579)),
                        (room, (509, 274, 531, 298))):
        x, y, r, b = box
        gray = cv2.cvtColor(source[y:b, x:r], cv2.COLOR_BGR2GRAY)
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)
        x, y, w, h = cv2.boundingRect(ink)
        width, height = round(21 * w / max(w, h)), round(21 * h / max(w, h))
        glyph = np.zeros((24, 24), np.uint8)
        left, top = (24 - width) // 2, (24 - height) // 2
        glyph[top:top + height, left:left + width] = cv2.resize(
            ink[y:y + h, x:x + w], (width, height), interpolation=cv2.INTER_AREA)
        letters.append(glyph)
    patches["replay_caption"] = _encode((0, 0, 72, 24), np.hstack(letters))

    for key, box in (("again_face", (641, 535, 819, 585)),
                     ("switch_face", (334, 535, 514, 585))):
        x, y, r, b = box
        face = cv2.resize(settlement[y:b, x:r], (24, 8), interpolation=cv2.INTER_AREA)
        patches[key] = _encode(box, cv2.cvtColor(face, cv2.COLOR_BGR2RGB))

    ticket_slot, cap_slot = (1050, 513, 1108, 537), (1050, 538, 1108, 563)
    for key, frame, box in (("600", room, ticket_slot), ("7万", room, cap_slot),
                            ("100", entry, ticket_slot), ("2万", entry, cap_slot)):
        x, y, r, b = box
        _, green, red = frame[y:b, x:r].astype(np.int16).transpose(2, 0, 1)
        ink = np.clip((red - green - 24) * 4, 0, 255).astype(np.uint8)
        patches[key] = _encode(box, ink)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        split = 1078 if box == ticket_slot else 1081
        left = 1063 if box == ticket_slot else 1067
        for part, a, z in (("first", left, split), ("tail", split, 1103)):
            patches[f"{key}_{part}"] = _encode((a, y, z, b), gray[y:b, a:z] & 0xFC)
    return {"version": 1, "patches": patches}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development_video", type=Path)
    parser.add_argument("verified_room_image", type=Path)
    parser.add_argument("official_replay_image", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    image = cv2.imdecode(np.fromfile(args.verified_room_image, np.uint8), cv2.IMREAD_COLOR)
    replay = cv2.imdecode(np.fromfile(args.official_replay_image, np.uint8), cv2.IMREAD_COLOR)
    bank = build(args.development_video, image, replay)
    args.output.write_text(json.dumps(bank, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
