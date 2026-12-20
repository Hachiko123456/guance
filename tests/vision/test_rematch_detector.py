"""Offline rematch observations. Source frame numbers are zero based at 30 Hz."""

import base64
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import pytest

from guance.application.rematch_types import Scene, Venue
from guance.infrastructure.vision.rematch import RematchDetector

DETECTOR = RematchDetector()
MIDDLE = Venue("经典中级场", 600, 70_000, 4000)
ENTRY = Venue("经典初级场", 100, 20_000, 1000)
VIDEOS = ("2026-11-22 16-37-21", "2026-11-22 20-39-39", "2026-11-22 22-15-29",
          "2026-11-23 13-08-46", "2026-11-25 21-22-53", "2026-11-26 07-37-19")
DEVELOPMENT, HOLDOUT = 3, 4


def _video(index):
    directory = Path(os.environ.get("GUANCE_REMATCH_VIDEO_DIR", "E:/obs-video"))
    path = directory / (VIDEOS[index] + ".mp4")
    if not path.exists() and "GUANCE_REMATCH_VIDEO_DIR" not in os.environ:
        pytest.skip("private OBS input unavailable")
    assert path.is_file()
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened() and capture.get(cv2.CAP_PROP_FPS) == 30
    return capture


@lru_cache(maxsize=24)
def _original(index, number):
    cap = _video(index)
    try:
        start = max(0, number - 45)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for _ in range(number - start + 1):
            ok, bgr = cap.read()
            assert ok
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _resized(frame, scale):
    return cv2.resize(frame, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)


def public_window(*, playing=False):
    """Reassemble only real public labels on a blank 1293x771 window for portable tests.

    Independent Nov 26 room image at 19:45:52 and table at 20:11:06. The five
    chips contain the venue plate, start caption, terms, in-game plate and
    teammate badge. Colors have three bits per channel; all surrounding pixels
    are replaced. The source of the production room templates was 19:44:41.
    """
    image = np.full((771, 1293, 3), (15, 150, 130), np.uint8)
    image[:44] = 244
    bgr = cv2.imdecode(np.frombuffer(base64.b64decode(_PUBLIC_LABELS), np.uint8), 1)
    sprite = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    boxes = ((519, 348, 775, 378), (550, 494, 744, 551), (1090, 617, 1275, 677),
             (519, 348, 775, 378), (600, 127, 642, 149))
    top = 0
    for index, (x, y, r, b) in enumerate(boxes):
        if playing == (index >= 3):
            image[y:b, x:r] = sprite[top:top + b - y, :r - x]
        top += b - y
    return image


@pytest.mark.parametrize("scale", [0.65, 0.75, 1.0, 1.5])
def test_actual_middle_terms_and_continuity(scale):
    assert DETECTOR.detect(_resized(public_window(), scale)) == Scene(
        "room", venue=MIDDLE, room_name=MIDDLE.name, base_score=4000, reason="verified_terms")
    assert DETECTOR.detect(_resized(public_window(playing=True), scale)) == Scene(
        "playing", room_name=MIDDLE.name, base_score=4000, reason="venue_visible")


@pytest.mark.parametrize("index,number", [(0, 60), (1, 172), (2, 173), (DEVELOPMENT, 205)])
def test_real_quick_start_has_visible_entry_terms(index, number):
    result = DETECTOR.detect(_original(index, number))
    assert result == Scene("room", venue=ENTRY, room_name=ENTRY.name, base_score=1000,
                           reason="verified_terms")


@pytest.mark.parametrize("box", [
    (1097, 620, 1184, 645), (1198, 622, 1241, 646), (1197, 648, 1236, 675),
    (1245, 646, 1273, 674), (569, 349, 593, 378), (712, 348, 770, 378),
])
def test_missing_printed_field_revokes_room(box):
    image = public_window()
    x, y, r, b = box
    image[y:b, x:r] = 117
    assert DETECTOR.detect(image) == Scene("other", reason="venue_terms_unverified")


def test_extra_digit_next_to_fee_is_not_read_as_600():
    image = public_window()
    image[622:646, 1183:1194] = image[622:646, 1222:1233]
    assert DETECTOR.detect(image).venue is None


def test_score_suffix_may_not_be_dropped():
    image = public_window()
    image[350:378, 769:783] = image[350:378, 752:766]
    assert DETECTOR.detect(image).venue is None


@pytest.mark.parametrize("field", ["ticket", "score"])
def test_one_added_stroke_changes_a_digit(field):
    image = cv2.resize(public_window()[44:], (1152, 648), interpolation=cv2.INTER_AREA)
    if field == "ticket":
        image[521:525, 1073:1076] = (198, 107, 39)  # Close the top of six.
    else:
        image[284:287, 674:684] = (7, 107, 91)  # Split the last zero.
    assert DETECTOR.detect(image) == Scene("other", reason="venue_terms_unverified")


def test_covered_table_plate_supplies_no_fee_or_new_proof():
    image = public_window(playing=True)
    image[345:382, 518:775] = 185
    assert DETECTOR.detect(image) == Scene("playing", reason="table_visible")


@pytest.mark.parametrize("frame", [None, np.zeros((24, 40, 3), np.uint8),
                                   np.zeros((440, 820), np.uint8),
                                   np.zeros((440, 820, 4), np.uint8),
                                   np.zeros((440, 820, 3), np.float32),
                                   np.zeros((600, 800, 3), np.uint8)])
def test_unreadable_inputs_expose_no_action(frame):
    assert DETECTOR.detect(frame) == Scene("other", reason="insufficient_visual")


@pytest.mark.parametrize("index,number,bounds", [
    (0, 6791, (469, 423, 623, 476)),
    (DEVELOPMENT, 7860, (627, 557, 833, 626)), (HOLDOUT, 7147, (505, 454, 672, 513)),
])
@pytest.mark.parametrize("scale", [0.75, 1.0, 1.25])
def test_real_button_inside_manual_bounds_after_window_and_padding(index, number, bounds, scale):
    native = _original(index, number)
    width, height = {0: (861, 514), DEVELOPMENT: (1152, 678), HOLDOUT: (928, 552)}[index]
    crop = native[:height, :width]
    image = cv2.copyMakeBorder(_resized(crop, scale), 31, 57, 43, 61,
                               cv2.BORDER_CONSTANT, value=(0, 0, 0))
    result = DETECTOR.detect(image)
    assert result.kind == "settlement" and result.reason == "verified_again"
    l, t, r, b = result.button
    x, y, right, bottom = bounds
    assert 43 + x * scale <= l < r <= 43 + right * scale
    assert 31 + y * scale <= t < b <= 31 + bottom * scale


def test_full_qwindow_with_different_toolbar_height():
    game = cv2.resize(_original(DEVELOPMENT, 7890)[30:678, :1152], (1293, 727))
    native = cv2.copyMakeBorder(game, 44, 0, 0, 0, cv2.BORDER_CONSTANT, value=(71, 72, 74))
    result = DETECTOR.detect(native)
    assert result.kind == "settlement"
    l, t, r, b = result.button
    assert 704 <= l < r <= 934 and 635 <= t < b <= 713


@pytest.mark.parametrize("modification", [
    "one_extra_stroke", "wrong_right", "missing_left", "missing_heading", "covered_scoreboard",
    "disabled", "partial_cover", "dimmed", "button_only",
])
def test_modified_settlement_has_no_target(modification):
    image = _original(DEVELOPMENT, 7890).copy()
    if modification == "one_extra_stroke":
        image[575:579, 737:761] = (115, 53, 15)
    elif modification == "wrong_right":
        image[569:611, 659:803] = image[569:611, 388:532]
    elif modification == "missing_left":
        image[556:628, 305:535] = 107
    elif modification == "missing_heading":
        image[67:97, 846:1018] = 113
    elif modification == "covered_scoreboard":
        image[190:510, 606:829] = 116
    elif modification == "disabled":
        chip = image[556:627, 627:833]
        chip[:] = cv2.cvtColor(chip, cv2.COLOR_RGB2GRAY)[:, :, None]
    elif modification == "partial_cover":
        image[569:612, 642:660] = 78
    elif modification == "dimmed":
        image = (image * 0.55).astype(np.uint8)
    else:
        image[:552] = (85, 91, 129)
    result = DETECTOR.detect(image)
    assert result.kind != "settlement" and result.button is None


@pytest.mark.parametrize("caption", ["换桌", "去对局", "重播", "领取奖励"])
def test_wrong_caption_on_original_enabled_button(caption):
    from PIL import Image, ImageDraw, ImageFont

    font_path = Path(os.environ.get("GUANCE_REMATCH_TEST_FONT", "C:/Windows/Fonts/msyhbd.ttc"))
    if not font_path.is_file():
        pytest.skip("Chinese glyph rendering needs the Windows font or GUANCE_REMATCH_TEST_FONT")
    frame = _original(DEVELOPMENT, 7890).copy()
    frame[572:612, 657:804] = frame[572:612, 651:652]
    image = Image.fromarray(frame)
    ImageDraw.Draw(image).text((730, 592), caption, anchor="mm", fill=(117, 45, 11),
                               font=ImageFont.truetype(str(font_path), 30))
    result = DETECTOR.detect(np.asarray(image))
    assert result.kind != "settlement" and result.button is None


@pytest.mark.parametrize("pos,size,ink,background", [
    ((42, 80), 28, "white", "#252b38"), ((140, 431), 16, "yellow", "#303035"),
    ((630, 65), 44, "#ff55dd", None), ((380, 350), 24, "#202020", None),
    ((670, 450), 20, "#2270cc", None), ((74, 42), 58, "#a9f173", "#303433"),
])
def test_replay_caption_veto_on_an_otherwise_enabled_settlement(pos, size, ink, background):
    from PIL import Image, ImageDraw, ImageFont

    path = Path(os.environ.get("GUANCE_REMATCH_TEST_FONT", "C:/Windows/Fonts/msyhbd.ttc"))
    if not path.is_file():
        pytest.skip("requires Chinese glyph rendering")
    image = Image.fromarray(_original(DEVELOPMENT, 7890)[30:678, :1152])
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(path), size)
    label = "对局回放中  1.0×"
    x, y, r, b = draw.textbbox(pos, label, font=font)
    if background:
        draw.rounded_rectangle((x-8, y-7, r+10, b+8), radius=5, fill=background)
    draw.text(pos, label, font=font, fill=ink)
    result = DETECTOR.detect(np.asarray(image))
    assert result.kind == "other" and result.button is None
    assert result.reason in {"settlement_unverified", "blocking_dialog", "replay"}


def test_genuine_changing_countdown_keeps_the_verified_target():
    numbers = (7860, 7890, 7956)
    frames = [_original(DEVELOPMENT, number) for number in numbers]
    countdowns = [frame[570:613, 548:606] for frame in frames]
    assert not np.array_equal(countdowns[0], countdowns[1])
    assert not np.array_equal(countdowns[1], countdowns[2])
    results = [DETECTOR.detect(frame) for frame in frames]
    assert all(scene.reason == "verified_again" and scene.button for scene in results)
    assert len({scene.button for scene in results}) == 1


@pytest.mark.parametrize("replace_red_offer", [False, True])
def test_replay_on_same_small_entry_settlement_with_red_offer(replace_red_offer):
    from PIL import Image, ImageDraw, ImageFont

    path = Path(os.environ.get("GUANCE_REMATCH_TEST_FONT", "C:/Windows/Fonts/msyhbd.ttc"))
    if not path.is_file():
        pytest.skip("requires Chinese glyph rendering")
    obs = _original(0, 6791)[:514, :861]
    small = cv2.copyMakeBorder(_resized(obs, 0.75), 31, 57, 43, 61,
                               cv2.BORDER_CONSTANT, value=(0, 0, 0))
    assert DETECTOR.detect(small).button == (407, 355, 498, 381)
    image = Image.fromarray(small)
    draw = ImageDraw.Draw(image)
    if replace_red_offer:
        # Preserve the genuine red outline and its left-hand color sample. Only
        # replace the offer's printed text inside the existing 646px game view.
        draw.rectangle((511, 329, 601, 342), fill=(214, 78, 69))
        draw.text((511, 327), "回放中  1.0×", fill="white", font=ImageFont.truetype(str(path), 12))
    else:
        draw.rounded_rectangle((81, 89, 295, 127), radius=3, fill=(38, 48, 57))
        draw.text((91, 92), "对局回放中  1.0×", fill="yellow", font=ImageFont.truetype(str(path), 18))
    # Reuse the same buffer and detector, proving that pixels are read again.
    small[:] = np.asarray(image)
    result = DETECTOR.detect(small)
    assert result.kind == "other" and result.button is None


@pytest.mark.parametrize("index,number,reason", [
    (DEVELOPMENT, 0, "lobby"), (DEVELOPMENT, 210, "insufficient_visual"),
    (DEVELOPMENT, 360, "venue_visible"), (0, 6808, "blocking_dialog"),
    (5, 1748, "blocking_dialog"), (5, 5660, "blocking_dialog"),
])
def test_real_lobby_animation_game_and_blocking_panels(index, number, reason):
    result = DETECTOR.detect(_original(index, number))
    assert result.reason == reason and result.button is None


def _paste_template(canvas: np.ndarray, key: str, *, dx: int = 0, dy: int = 0) -> None:
    from guance.infrastructure.vision.rematch import _templates

    patch = _templates()[key]
    x, y, r, b = patch.box
    px = patch.pixels
    if px.ndim == 2:
        px = np.repeat(px[:, :, None], 3, axis=2)
    else:
        px = cv2.resize(px, (r - x, b - y), interpolation=cv2.INTER_LINEAR)
    canvas[y + dy:b + dy, x + dx:r + dx] = px


def test_wechat_expanded_left_sidebar_1440x659_recovers_game_canvas():
    """Expanded WeChat left sidebar (wider than 16:9 + 1px DWM border + 34px titlebar) recovers canvas."""
    from guance.infrastructure.vision.rematch import _content_box

    base = public_window(playing=True)[44:]
    game = cv2.resize(base, (1109, 624), interpolation=cv2.INTER_AREA)
    frame = np.full((659, 1440, 3), 240, np.uint8)
    frame[0, :] = (133, 133, 133)  # 1px Windows DWM top border
    frame[1:35, :] = (255, 255, 255)  # 34px white WeChat titlebar
    frame[35:659, 0:331] = (232, 236, 242)  # WeChat expanded left "福利" sidebar
    frame[35:659, 331:1440] = game

    assert _content_box(frame) == (331, 35, 1440, 659)
    scene = DETECTOR.detect_for_autoplay(frame)
    assert scene == Scene("playing", room_name=MIDDLE.name, base_score=4000, reason="venue_visible")

    # Also verify real local incident JPEGs when present on this machine.
    inc_dir = Path("local_data/diagnostics/autoplay_incidents")
    for fname in (
        "20261212-161808-settlement_wait_stalled-game-0001-v-2-001.jpg",
        "20261212-162751-settlement_wait_stalled-game-0002-v-2-002.jpg",
    ):
        p = inc_dir / fname
        if p.is_file():
            real_rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            res = DETECTOR.detect_for_autoplay(real_rgb)
            assert res.kind == "settlement"
            assert res.reason == "verified_again"
            assert res.switch_button is not None


def test_team_settlement_detects_switch_opponent_and_rejects_non_blue_cta():
    """Duo team settlement ('换对手' blue pill + '再来一局' orange pill) returns verified_team_settlement."""
    # Real settlement surface is bright lit blue-white (non-dimmed, so _blocked() stays False).
    canvas = np.full((648, 1152, 3), (170, 200, 232), np.uint8)
    _paste_template(canvas, "review", dx=31, dy=10)
    _paste_template(canvas, "replay_link", dx=26, dy=10)
    _paste_template(canvas, "again_face", dx=23, dy=-1)
    from guance.infrastructure.vision.rematch import _templates

    for ch in ("再", "来", "一", "局"):
        p = _templates()[ch]
        x, y, r, b = p.box
        roi = canvas[y - 1:b - 1, x + 23:r + 23].astype(np.float32)
        cur_g = cv2.cvtColor(roi.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        scale = (p.pixels.astype(np.float32) + 1.0) / np.maximum(cur_g + 1.0, 20.0)
        canvas[y - 1:b - 1, x + 23:r + 23] = np.clip(roi * scale[:, :, None], 0, 255).astype(np.uint8)

    # Paint sky-blue left pill ('换对手') + dark-navy strokes + shifted '换' glyph at dx=-40, dy=1.
    canvas[536:586, 285:519] = (126, 174, 244)
    # Add dark-navy glyph ink inside [319:481, 538:583] representing '对' and '手'
    canvas[546:574, 392:418] = (24, 52, 102)
    canvas[546:574, 434:460] = (24, 52, 102)
    # Recolor the '换' glyph cleanly onto the sky-blue pill
    huan_box = _templates()["换"].box
    hx1, hy1, hx2, hy2 = huan_box[0] - 40, huan_box[1] + 1, huan_box[2] - 40, huan_box[3] + 1
    huan_g = _templates()["换"].pixels
    huan_rgb = np.full((hy2 - hy1, hx2 - hx1, 3), (126, 174, 244), np.uint8)
    dark_mask = huan_g < 140
    huan_rgb[dark_mask] = (24, 52, 102)
    canvas[hy1:hy2, hx1:hx2] = huan_rgb

    scene = DETECTOR.detect_for_autoplay(canvas)
    assert scene.kind == "settlement"
    assert scene.reason == "verified_team_settlement"
    assert scene.switch_button is not None
    assert scene.button is not None
    assert scene.switch_button[2] < scene.button[0]

    # Fail-closed safety: turning the left pill orange/gold MUST NOT match verified_team_settlement!
    orange_canvas = canvas.copy()
    orange_canvas[536:586, 285:519] = (238, 148, 36)
    orange_canvas[hy1:hy2, hx1:hx2][dark_mask] = (92, 48, 12)
    rejected = DETECTOR.detect_for_autoplay(orange_canvas)
    assert rejected.reason != "verified_team_settlement"


def test_team_waiting_ready_screen_returns_playing_not_exit_scene():
    """Shifted teammate indicator + ticket/cap terms ('已准备，等待队友准备') stays safely in playing."""
    canvas = np.full((648, 1152, 3), (26, 152, 128), np.uint8)
    _paste_template(canvas, "teammate", dx=4, dy=-8)
    _paste_template(canvas, "ticket_label", dx=0, dy=0)
    _paste_template(canvas, "cap_label", dx=0, dy=0)

    scene = DETECTOR.detect_for_autoplay(canvas)
    assert scene.kind == "playing"
    assert scene.reason == "team_waiting_ready"


def test_detect_teammate_captain_badge_separates_captain_non_captain_and_non_table():
    """Top-center teammate avatar '队长' ribbon classifies teammate_captain vs teammate_not_captain cleanly."""
    # 1. Live green felt + captain_badge ribbon -> teammate_captain (even without 'teammate' label, e.g. '剩2张').
    teammate_cap = np.full((648, 1152, 3), (26, 152, 128), np.uint8)
    _paste_template(teammate_cap, "captain_badge")
    assert DETECTOR.detect_teammate_captain(teammate_cap) == "teammate_captain"

    # 2. Live green felt + 'teammate' anchor (dx=4, dy=-7) + NO captain ribbon -> teammate_not_captain (self is captain in duo).
    self_cap = np.full((648, 1152, 3), (26, 152, 128), np.uint8)
    _paste_template(self_cap, "teammate", dx=4, dy=-7)
    assert DETECTOR.detect_teammate_captain(self_cap) == "teammate_not_captain"

    # 3. Live felt with NO 'teammate' anchor and NO captain ribbon -> unknown (never guesses without anchor proof).
    bare_felt = np.full((648, 1152, 3), (26, 152, 128), np.uint8)
    assert DETECTOR.detect_teammate_captain(bare_felt) == "unknown"

    # 4. Bright non-felt settlement/popup surface -> unknown.
    non_felt = np.full((648, 1152, 3), (220, 232, 245), np.uint8)
    _paste_template(non_felt, "captain_badge")
    assert DETECTOR.detect_teammate_captain(non_felt) == "unknown"

    # 5. Verify real local duo incident frames when present on this machine.
    inc_dir = Path("local_data/diagnostics/autoplay_incidents")
    for fname, expected in (
        ("20261217-221120-pause_outside_virtual_screen-game-0001-v7-001.jpg", "teammate_not_captain"),
        ("20261217-221205-pause_window_not_foreground-game-0001-v15-002.jpg", "teammate_not_captain"),
        ("20261218-031002-turn_wait_stalled-game-0011-v64-002.jpg", "teammate_captain"),
        ("20261218-040327-turn_wait_stalled-game-0030-v71-003.jpg", "teammate_captain"),
        ("20261219-021500-pause_selection_failed-game-0018-v28-001.jpg", "teammate_captain"),
    ):
        p = inc_dir / fname
        if p.is_file():
            real_rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            assert DETECTOR.detect_teammate_captain(real_rgb) == expected, fname


@pytest.mark.skipif(os.environ.get("GUANCE_REMATCH_SWEEP") != "1",
                    reason="explicit 4 Hz chronological replay of private OBS files")
@pytest.mark.parametrize("index", range(6))
def test_chronological_capture_cadence(index):
    cap = _video(index)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # These are annotation windows, not values consulted by the detector.
    allowed = {0: (6784, 6799), DEVELOPMENT: (7780, 7965), HOLDOUT: (7080, 7164)}
    counts = Counter()
    stops = []
    sample, number = 0, 0
    previous = None

    def observe(frame, at):
        scene = DETECTOR.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        counts[scene.reason] += 1
        if scene.button:
            assert index in allowed and allowed[index][0] <= at <= allowed[index][1], (at, scene)
        if 20 * 30 <= at and (index != 5 and at < allowed.get(index, (total, total))[0] - 60):
            if scene.reason in {"blocking_dialog", "lobby", "venue_terms_unverified"}:
                stops.append((at, scene.reason))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if number == round(sample * 7.5):
                observe(frame, number)
                sample += 1
            previous = frame
            number += 1
        assert previous is not None and abs(total - number) <= 2
        if number - 1 != round((sample - 1) * 7.5):
            observe(previous, number - 1)
    finally:
        cap.release()
    print(VIDEOS[index], "decoded", number, "observations", dict(counts))
    assert not stops
    assert bool(counts["verified_again"]) == (index in allowed)
    if index != 5:
        assert counts["venue_visible"] + counts["table_visible"] > 50


# Three-bit RGB chips from the independent archived room and playing frames.
_PUBLIC_LABELS = (
    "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"
    "1X3YZ5ZGAQA="
)
