"""Tests for in-game action button (出牌 / 不出) detection."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from guance.infrastructure.vision.hand import HEIGHT, WIDTH
from guance.infrastructure.vision.play_buttons import (
    PlayButtonDetector,
    _templates,
    measure_button_scores,
)


def _synthetic_table() -> np.ndarray:
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    # Green felt background matching _table() constraints.
    img[:, :] = (16, 128, 108)
    return img


def _stamp_button(
    img: np.ndarray, key: str, x: int, y: int, fill_rgb: tuple[int, int, int], *, pad_x: int = 28
) -> None:
    glyph = _templates()[key]
    gh, gw = glyph.shape[:2]
    pl, pt = x - pad_x, y - 7
    pr, pb = x + gw + pad_x, y + gh + 7
    img[pt:pb, pl:pr] = fill_rgb
    # Paint the high-contrast white glyph strokes onto the pill interior.
    fg = glyph > 180
    patch = img[y:y + gh, x:x + gw]
    patch[fg] = (250, 250, 250)
    outline = (glyph < 95) & ~fg
    patch[outline] = (40, 40, 40)


def test_detects_lead_follow_forced_pass_and_disabled_play() -> None:
    detector = PlayButtonDetector()

    # Empty table -> none
    assert detector.detect(_synthetic_table()).layout == "none"

    # Lead layout: 提示 (blue) + 出牌 (orange)
    lead = _synthetic_table()
    _stamp_button(lead, "hint", 293, 170, (115, 165, 245))
    _stamp_button(lead, "play", 505, 170, (245, 170, 35))
    res = detector.detect(lead)
    assert res.layout == "lead"
    assert res.play_enabled and res.play_box is not None
    assert not res.pass_enabled and res.pass_box is None

    # Follow layout: 不出 (blue) + 提示 (blue) + 出牌 (orange)
    follow = _synthetic_table()
    _stamp_button(follow, "pass", 229, 170, (115, 165, 245))
    _stamp_button(follow, "hint", 433, 170, (115, 165, 245))
    _stamp_button(follow, "play", 569, 170, (245, 170, 35))
    res = detector.detect(follow)
    assert res.layout == "follow"
    assert res.play_enabled and res.play_box is not None
    assert res.pass_enabled and res.pass_box is not None


@pytest.mark.parametrize(
    ("skin", "bg_rgb"),
    [
        ("vip_grey_blue", (72, 88, 112)),
        ("royal_purple", (76, 52, 108)),
        ("crimson_red", (112, 38, 44)),
        ("neutral_grey", (96, 98, 100)),
    ],
)
def test_play_buttons_work_across_non_green_vip_table_colors(skin: str, bg_rgb: tuple[int, int, int]) -> None:
    detector = PlayButtonDetector()
    empty = np.full((HEIGHT, WIDTH, 3), bg_rgb, dtype=np.uint8)
    assert detector.detect(empty).layout == "none", skin

    follow = empty.copy()
    _stamp_button(follow, "pass", 229, 170, (115, 165, 245))
    _stamp_button(follow, "hint", 433, 170, (115, 165, 245))
    _stamp_button(follow, "play", 569, 170, (245, 170, 35))
    res = detector.detect(follow)
    assert res.layout == "follow", skin
    assert res.play_enabled and res.play_box is not None
    assert res.pass_enabled and res.pass_box is not None

    # Disabled grey 出牌 in follow layout -> play_enabled=False, pass_enabled=True
    grey_play = _synthetic_table()
    _stamp_button(grey_play, "pass", 229, 170, (115, 165, 245))
    _stamp_button(grey_play, "play", 569, 170, (145, 145, 145))
    res = detector.detect(grey_play)
    assert res.layout == "follow"
    assert not res.play_enabled and res.play_box is not None
    assert res.pass_enabled and res.pass_box is not None

    # Forced pass layout: only 不出 (blue)
    forced = _synthetic_table()
    _stamp_button(forced, "pass", 398, 170, (115, 165, 245))
    res = detector.detect(forced)
    assert res.layout == "forced_pass"
    assert res.pass_enabled and res.pass_box is not None
    assert res.play_box is None

    # Forced pass layout: Tencent 3-char 要不起 (blue pill)
    cant_beat = _synthetic_table()
    _stamp_button(cant_beat, "cant_beat", 429, 170, (115, 165, 245), pad_x=20)
    res_cb = detector.detect(cant_beat)
    assert res_cb.layout == "forced_pass"
    assert res_cb.pass_enabled and res_cb.pass_box is not None
    assert res_cb.play_box is None
    assert res_cb.pass_box[0] < 429 and res_cb.pass_box[2] > 514


def test_rejects_floating_pass_text_without_blue_pill() -> None:
    detector = PlayButtonDetector()
    img = _synthetic_table()
    # Stamp '不出' glyph directly onto green felt (no blue pill background).
    _stamp_button(img, "pass", 398, 170, (16, 128, 108))
    res = detector.detect(img)
    assert res.layout == "none"
    assert res.pass_box is None

    # Stamp '要不起' glyph directly onto green felt or grey fill -> rejected.
    for bg in ((16, 128, 108), (145, 145, 145)):
        cb_bad = _synthetic_table()
        _stamp_button(cb_bad, "cant_beat", 429, 170, bg, pad_x=20)
        res_bad = detector.detect(cb_bad)
        assert res_bad.layout == "none"
        assert res_bad.pass_box is None


def test_handles_scaled_window_and_invalid_frames() -> None:
    detector = PlayButtonDetector()
    follow = _synthetic_table()
    _stamp_button(follow, "pass", 229, 170, (115, 165, 245))
    _stamp_button(follow, "play", 569, 170, (245, 170, 35))
    scaled = cv2.resize(follow, (1152, 648), interpolation=cv2.INTER_LINEAR)
    res = detector.detect(scaled)
    assert res.layout == "follow"
    assert res.play_box is not None and res.pass_box is not None
    assert res.play_box[0] > 700 and res.pass_box[2] < 460

    assert detector.detect(np.zeros((100, 100, 3), dtype=np.uint8)).layout == "none"


def test_detects_double_layout_and_requires_paired_double_button() -> None:
    detector = PlayButtonDetector()

    # Paired orange 加倍 + blue 不加倍 -> layout="double" with verified double_box
    img = _synthetic_table()
    _stamp_button(img, "double", 188, 170, (245, 170, 35), pad_x=20)
    _stamp_button(img, "no_double", 616, 170, (115, 165, 245), pad_x=20)
    res = detector.detect(img)
    assert res.layout == "double"
    assert res.no_double_enabled and res.no_double_box is not None
    assert res.double_enabled and res.double_box is not None
    assert res.double_guard_reason == ""
    assert res.double_box[2] < res.no_double_box[0]
    assert res.play_box is None and res.pass_box is None

    # Disabled grey 加倍 + blue 不加倍 still detects doubling screen, but disables double_box!
    grey_double = _synthetic_table()
    _stamp_button(grey_double, "double", 188, 170, (145, 145, 145), pad_x=20)
    _stamp_button(grey_double, "no_double", 616, 170, (115, 165, 245), pad_x=20)
    res_grey = detector.detect(grey_double)
    assert res_grey.layout == "double" and res_grey.no_double_enabled
    assert res_grey.double_box is None and res_grey.double_enabled is False
    assert res_grey.double_guard_reason == "double_disabled_grey"

    # Adversarial super-double collision: left 加倍x2 is absent/occluded, ONLY center
    # orange '超级加倍x4' (around x=392) + right blue 不加倍 -> layout stays 'double' for
    # safe no_double fallback, while double_box MUST remain None (blocked by firewall!).
    super_only = _synthetic_table()
    _stamp_button(super_only, "double", 392, 170, (245, 170, 35), pad_x=20)
    _stamp_button(super_only, "no_double", 616, 170, (115, 165, 245), pad_x=20)
    res_super = detector.detect(super_only)
    assert res_super.layout == "double" and res_super.no_double_enabled
    assert res_super.double_box is None and res_super.double_enabled is False
    assert res_super.double_guard_reason == "super_double_guard"

    # Adversarial Layer-3 prefix guard: orange 'double' shifted into left ROI WITH bright
    # white prefix strokes ('超级') directly to its left -> rejected by left-margin check!
    prefixed = _synthetic_table()
    _stamp_button(prefixed, "double", 194, 170, (245, 170, 35), pad_x=24)
    prefixed[176:194, 178:188] = (250, 250, 250)  # simulated bright white '超级' strokes
    _stamp_button(prefixed, "no_double", 616, 170, (115, 165, 245), pad_x=20)
    res_prefix = detector.detect(prefixed)
    assert res_prefix.layout == "double" and res_prefix.no_double_enabled
    assert res_prefix.double_box is None and res_prefix.double_enabled is False
    assert res_prefix.double_guard_reason == "super_double_guard"

    # Lone 不加倍 without 加倍 on its left is rejected.
    lone = _synthetic_table()
    _stamp_button(lone, "no_double", 616, 170, (115, 165, 245), pad_x=20)
    assert detector.detect(lone).layout == "none"

    # Floating text without blue pill is rejected.
    no_pill = _synthetic_table()
    _stamp_button(no_pill, "double", 188, 170, (245, 170, 35), pad_x=20)
    _stamp_button(no_pill, "no_double", 616, 170, (16, 128, 108), pad_x=20)
    assert detector.detect(no_pill).layout == "none"


def test_detects_bold_stroke_primary_room_pass_button_and_enforces_left_ordering() -> None:
    detector = PlayButtonDetector()

    # Simulate primary-room heavier dark-blue outline around '不出' (slightly lowers correlation ~0.75-0.77).
    img = _synthetic_table()
    _stamp_button(img, "pass", 227, 173, (115, 165, 245))
    _stamp_button(img, "hint", 434, 173, (115, 165, 245))
    _stamp_button(img, "play", 572, 173, (245, 170, 35))
    # Thicken outline around white strokes on '不出' via 1px dilation of dark pixels.
    gh, gw = _templates()["pass"].shape[:2]
    roi = img[173:173 + gh, 227:227 + gw]
    dark = (roi.max(axis=2) < 100).astype(np.uint8)
    thick = cv2.dilate(dark, np.ones((2, 2), np.uint8)) > 0
    roi[thick & (roi.max(axis=2) < 220)] = (35, 55, 110)

    res = detector.detect(img)
    assert res.layout == "follow"
    assert res.pass_enabled and res.pass_box is not None
    assert res.play_enabled and res.play_box is not None

    # A blue '不出' stamped to the RIGHT of '提示' must NOT be misclassified as follow.
    bad = _synthetic_table()
    _stamp_button(bad, "hint", 293, 170, (115, 165, 245))
    _stamp_button(bad, "play", 505, 170, (245, 170, 35))
    _stamp_button(bad, "pass", 660, 170, (115, 165, 245))
    assert detector.detect(bad).layout == "lead"


def test_detects_all_layouts_across_desktop_widths_with_margin() -> None:
    detector = PlayButtonDetector()
    scenes: list[tuple[str, tuple[str, ...], np.ndarray]] = []

    lead = _synthetic_table()
    _stamp_button(lead, "hint", 293, 170, (115, 165, 245))
    _stamp_button(lead, "play", 505, 170, (245, 170, 35))
    scenes.append(("lead", ("hint", "play"), lead))

    follow = _synthetic_table()
    _stamp_button(follow, "pass", 229, 170, (115, 165, 245))
    _stamp_button(follow, "hint", 433, 170, (115, 165, 245))
    _stamp_button(follow, "play", 569, 170, (245, 170, 35))
    scenes.append(("follow", ("pass", "hint", "play"), follow))

    cant_beat = _synthetic_table()
    _stamp_button(cant_beat, "cant_beat", 429, 170, (115, 165, 245), pad_x=20)
    scenes.append(("forced_pass", ("cant_beat",), cant_beat))

    dbl = _synthetic_table()
    _stamp_button(dbl, "double", 188, 170, (245, 170, 35), pad_x=20)
    _stamp_button(dbl, "no_double", 616, 170, (115, 165, 245), pad_x=20)
    scenes.append(("double", ("double", "no_double"), dbl))

    for width in (900, 960, 1152, 1280, 1330, 1390, 1600, 1920):
        height = round(width * HEIGHT / WIDTH)
        for exp_layout, keys, base in scenes:
            scaled = cv2.resize(base, (width, height), interpolation=cv2.INTER_CUBIC)
            assert detector.detect(scaled).layout == exp_layout
            scores = measure_button_scores(scaled)
            for key in keys:
                assert scores[key][0] >= 0.78, f"width={width} {exp_layout} {key}: {scores[key]}"


@pytest.mark.local_capture
@pytest.mark.parametrize(
    "filename,seconds,expected",
    [
        ("2026-11-22 16-37-21.mp4", 8.0, "double"),
        ("2026-11-25 21-22-53.mp4", 14.0, "double"),
        ("2026-11-28 00-17-24.mp4", 8.0, "double"),
        ("2026-11-23 13-08-46.mp4", 22.0, "lead"),
        ("2026-11-23 13-08-46.mp4", 24.0, "lead"),
        ("2026-11-23 13-08-46.mp4", 18.0, "none"),
        ("2026-11-23 13-08-46.mp4", 31.0, "none"),
        ("2026-11-23 13-08-46.mp4", 262.0, "none"),
        ("2026-11-23 13-08-46.mp4", 134.5, "forced_pass"),
        ("2026-11-25 21-22-53.mp4", 137.5, "forced_pass"),
        ("2026-11-28 00-17-24.mp4", 195.0, "forced_pass"),
        ("2026-11-22 22-15-29.mp4", 165.0, "forced_pass"),
        ("2026-11-25 21-22-53.mp4", 54.0, "follow"),
        ("2026-11-25 21-22-53.mp4", 55.5, "follow"),
        ("2026-11-25 21-22-53.mp4", 99.5, "follow"),
        ("2026-11-25 21-22-53.mp4", 100.5, "follow"),
        ("2026-11-22 16-37-21.mp4", 170.0, "none"),
        # Primary-room recording (2026-12-01 14-48-57.mp4): all 4 layouts + negative frames.
        ("2026-12-01 14-48-57.mp4", 21.0, "double"),
        ("2026-12-01 14-48-57.mp4", 22.5, "double"),
        ("2026-12-01 14-48-57.mp4", 32.0, "follow"),
        ("2026-12-01 14-48-57.mp4", 53.0, "follow"),
        ("2026-12-01 14-48-57.mp4", 102.5, "lead"),
        ("2026-12-01 14-48-57.mp4", 202.5, "lead"),
        ("2026-12-01 14-48-57.mp4", 138.5, "forced_pass"),
        ("2026-12-01 14-48-57.mp4", 230.5, "forced_pass"),
        ("2026-12-01 14-48-57.mp4", 25.0, "none"),
        ("2026-12-01 14-48-57.mp4", 119.0, "none"),
    ],
)
def test_recorded_gameplay_buttons(filename: str, seconds: float, expected: str) -> None:
    path = Path(r"E:\obs-video") / filename
    assert path.is_file(), f"missing recording {path}"
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
        ok, bgr = cap.read()
        assert ok
    finally:
        cap.release()
    res = PlayButtonDetector().detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    assert res.layout == expected


@pytest.mark.local_capture
@pytest.mark.parametrize(
    "filename,seconds",
    [
        ("2026-11-22 16-37-21.mp4", 8.0),
        ("2026-11-25 21-22-53.mp4", 14.0),
        ("2026-12-01 14-48-57.mp4", 21.0),
    ],
)
def test_recorded_double_firewall_hits_2x_and_never_super_double_when_occluded(
    filename: str, seconds: float
) -> None:
    from guance.infrastructure.vision.hand import normalize_table

    path = Path(r"E:\obs-video") / filename
    assert path.is_file(), f"missing recording {path}"
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
        ok, bgr = cap.read()
        assert ok
    finally:
        cap.release()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    detector = PlayButtonDetector()

    # 1. Real unmodified double frame: verifies left 加倍x2 cleanly across widths.
    for width in (960, 1280, 1390, 1920):
        scale = width / rgb.shape[1]
        resized = cv2.resize(rgb, (width, round(rgb.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
        res = detector.detect(resized)
        assert res.layout == "double"
        assert res.no_double_enabled and res.no_double_box is not None
        assert res.double_enabled and res.double_box is not None
        assert res.double_guard_reason == ""
        # Center of double_box must sit in left third of the game table, far from center 超级加倍x4.
        win = normalize_table(resized, interpolation=cv2.INTER_AREA)
        assert win is not None
        dl, _dt, dr, _db = res.double_box
        norm_cx = ((dl + dr) * 0.5 - win.left) * WIDTH / win.width
        assert 190 <= norm_cx <= 275, f"{filename}@{width}: norm_cx={norm_cx:.1f}"

    # 2. Lethal negative test: mask out left 加倍x2 completely while leaving center 超级加倍x4
    #    and right 不加倍 intact. Detector MUST NEVER return double_box targeting 超级加倍x4!
    win0 = normalize_table(rgb, interpolation=cv2.INTER_AREA)
    assert win0 is not None
    occluded = rgb.copy()
    ox1, oy1, ox2, oy2 = win0.native_box(160, 150, 155, 70)
    occluded[oy1:oy2, ox1:ox2] = (16, 128, 108)
    res_occ = detector.detect(occluded)
    assert res_occ.layout == "double"
    assert res_occ.no_double_enabled and res_occ.no_double_box is not None
    assert res_occ.double_box is None
    assert res_occ.double_enabled is False
    assert res_occ.double_guard_reason == "super_double_guard"


@pytest.mark.local_capture
def test_recorded_settlement_ad_popup_and_post_countdown_detection() -> None:
    from guance.infrastructure.vision.rematch import RematchDetector

    detector = RematchDetector()

    def read_frame(filename: str, seconds: float) -> np.ndarray:
        path = Path(r"E:\obs-video") / filename
        assert path.is_file(), f"missing recording {path}"
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
            ok, bgr = cap.read()
            assert ok
        finally:
            cap.release()
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # 1. Post-countdown settlement (no clock digits): strict detect() stays unverified,
    #    while protocol-backed detect_for_autoplay() recovers 再来一局 cleanly.
    expired = read_frame("2026-11-29 21-55-47.mp4", 0.0)
    assert detector.detect(expired).reason == "settlement_unverified"
    sc_expired = detector.detect_for_autoplay(expired)
    assert sc_expired.kind == "settlement" and sc_expired.reason == "verified_again"
    assert sc_expired.button is not None

    # 2. Settlement ad-offer popup (输豆返还): detect_for_autoplay() locates only top-right ×.
    popup = read_frame("2026-11-29 21-55-47.mp4", 387.5)
    sc_popup = detector.detect_for_autoplay(popup)
    assert sc_popup.kind == "other" and sc_popup.reason == "settlement_ad_popup"
    assert sc_popup.button is not None
    l, t, r, b = sc_popup.button
    assert 620 <= l < r <= 690 and 100 <= t < b <= 160

    # 3. Immediately after user dismissed popup: detect_for_autoplay() sees 再来一局.
    cleared = read_frame("2026-11-29 21-55-47.mp4", 390.0)
    sc_cleared = detector.detect_for_autoplay(cleared)
    assert sc_cleared.kind == "settlement" and sc_cleared.reason == "verified_again"

    # 4. Blocking room-limit prompt dialog MUST still pause as blocking_dialog (never dismissed).
    prompt = read_frame("2026-11-26 07-37-19.mp4", 60.0)
    assert detector.detect(prompt).reason == "blocking_dialog"
    assert detector.detect_for_autoplay(prompt).reason == "blocking_dialog"

    # 5. Live hardware mouse cursor resting on 再来一局 (real OBS hover frame t=7.95s):
    #    strict detect() and unlocated occlusion stay rejected, while exact live cursor_pos
    #    allows detect_for_autoplay() to verify 再来一局 safely.
    from guance.infrastructure.vision.rematch import diagnose_settlement_unverified

    hovered = read_frame("2026-11-29 21-55-47.mp4", 7.95)
    assert detector.detect(hovered).reason == "settlement_unverified"
    assert detector.detect_for_autoplay(hovered).reason == "settlement_unverified"
    assert diagnose_settlement_unverified(hovered) == "again_face"
    assert detector.detect_for_autoplay(hovered, cursor_pos=(100, 100)).reason == "settlement_unverified"
    sc_hovered = detector.detect_for_autoplay(hovered, cursor_pos=(585, 450))
    assert sc_hovered.kind == "settlement" and sc_hovered.reason == "verified_again"
    assert sc_hovered.button is not None
