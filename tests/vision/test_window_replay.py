"""Image-only regression fixtures. The vision extra is needed for these tests."""

import base64
import json
from importlib.resources import files

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
from guance.infrastructure.vision.hand import HandReader


def _paint_symbol(image, row, left, kind, face, center, top, height):
    data = json.loads(
        files("guance.infrastructure.vision").joinpath("hand_glyphs.json").read_text()
    )
    h, w = data["sizes"][kind]
    packed = base64.b64decode(data["masks"][kind][face][0])
    mask = np.unpackbits(np.frombuffer(packed, np.uint8))[: h * w].reshape(h, w)
    ys, xs = np.nonzero(mask)
    mask = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    width = round(height * mask.shape[1] / mask.shape[0])
    shape = cv2.resize(
        mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
    offset = left + center - width // 2
    chip = image[row + top : row + top + height, offset : offset + width]
    chip[shape] = (
        (153, 21, 21) if face in ("H", "D") or (kind == "rank" and face == "Q") else (19, 20, 22)
    )


def synthetic_hand(raised):
    image = np.full((484, 861, 3), (5, 117, 110), dtype=np.uint8)
    faces = ["QS", "QC", "QH", "QD", "8C"]
    for i, face in enumerate(faces):
        x = 298 + i * 49
        y = 319 if i in raised else 341
        image[y : y + 91, x : x + 69] = (227, 227, 228)
        _paint_symbol(image, y, x, "rank", face[0], 14, 3, 28)
        _paint_symbol(image, y, x, "suit", face[1], 13, 35, 17)
    return image, faces


@pytest.mark.parametrize("raised", [[], [2], [0, 1, 4], [0, 1, 2, 3, 4]])
@pytest.mark.parametrize("scale", [0.9, 1.33])
def test_full_frame_contains_only_visible_selection(scale, raised):
    original, faces = synthetic_hand(raised)
    game = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = game.shape[:2]
    frame = np.zeros((h + 76, w + 114, 3), dtype=np.uint8)
    frame[17:46, 44 : 44 + w] = 246
    frame[46 : 46 + h, 44 : 44 + w] = game
    result = HandReader().read(frame)
    assert not result.wait_reason, result.wait_reason
    assert [c.face for c in result.cards] == faces
    assert [i for i, c in enumerate(result.cards) if c.raised] == raised
    assert all(44 <= c.corner[0] < c.corner[2] <= 44 + w for c in result.cards)


@pytest.mark.parametrize(
    ("scale", "title_height", "title_rgb"),
    [
        (1.5, 96, (246, 246, 246)),  # 200% DPI tall light titlebar (> 80px)
        (1.0, 34, (32, 32, 32)),     # 100% DPI dark-mode titlebar
        (1.5, 92, (40, 42, 46)),     # 200% DPI tall dark-mode titlebar
    ],
)
def test_hand_reader_strips_tall_and_dark_titlebars(scale, title_height, title_rgb):
    original, faces = synthetic_hand([2])
    game = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = game.shape[:2]
    frame = np.zeros((h + title_height + 24, w + 40, 3), dtype=np.uint8)
    frame[12 : 12 + title_height, 20 : 20 + w] = title_rgb
    # Paint neutral title text strokes inside the center of the titlebar.
    text_y = 12 + title_height // 2 - 4
    text_rgb = (60, 60, 60) if title_rgb[0] > 180 else (215, 215, 215)
    frame[text_y : text_y + 8, 20 + w // 2 - 36 : 20 + w // 2 + 36] = text_rgb
    frame[12 + title_height : 12 + title_height + h, 20 : 20 + w] = game

    result = HandReader().read(frame)
    assert not result.wait_reason, result.wait_reason
    assert [c.face for c in result.cards] == faces
    assert [i for i, c in enumerate(result.cards) if c.raised] == [2]
    assert all(12 + title_height <= c.corner[1] < c.corner[3] <= 12 + title_height + h for c in result.cards)


def test_banner_and_empty_table_clear_all_slots():
    image, _ = synthetic_hand([])
    image[377:407, 295:565] = image[377:407, 295:565] // 2
    result = HandReader().read(image)
    assert result.wait_reason == "hand_obscured" and not result.cards
    blank = np.full((484, 861, 3), (4, 119, 109), dtype=np.uint8)
    assert not HandReader().read(blank).cards
    assert not HandReader().read(np.zeros_like(blank)).cards


@pytest.mark.parametrize(
    ("skin", "bg_rgb"),
    [
        ("classic_green", (5, 117, 110)),
        ("vip_grey_blue", (72, 88, 112)),
        ("royal_purple", (76, 52, 108)),
        ("crimson_red", (112, 38, 44)),
        ("walnut_brown", (92, 66, 44)),
        ("neutral_grey", (96, 98, 100)),
        ("dark_charcoal", (42, 44, 48)),
    ],
)
def test_hand_reader_supports_any_table_felt_color_dark_titlebar_and_sidebar(skin, bg_rgb):
    # 1. Direct 16:9 table with any VIP felt color
    base = np.full((484, 861, 3), bg_rgb, dtype=np.uint8)
    faces = ["QS", "QC", "QH", "QD", "8C"]
    for i, face in enumerate(faces):
        x = 298 + i * 49
        y = 319 if i == 2 else 341
        base[y : y + 91, x : x + 69] = (227, 227, 228)
        _paint_symbol(base, y, x, "rank", face[0], 14, 3, 28)
        _paint_symbol(base, y, x, "suit", face[1], 13, 35, 17)

    reader = HandReader()
    res = reader.read(base)
    assert res.readable, f"{skin} direct failed: {res.wait_reason}"
    assert [c.face for c in res.cards] == faces
    assert [i for i, c in enumerate(res.cards) if c.raised] == [2]

    # 2. Under Windows dark-mode titlebar (32, 32, 32)
    with_title = np.full((484 + 34, 861, 3), (32, 32, 32), dtype=np.uint8)
    with_title[14:22, 390:470] = (215, 215, 215)
    with_title[34:, :] = base
    res_title = reader.read(with_title)
    assert res_title.readable, f"{skin} dark titlebar failed: {res_title.wait_reason}"
    assert [c.face for c in res_title.cards] == faces
    assert [i for i, c in enumerate(res_title.cards) if c.raised] == [2]

    # 3. Wide window with a 220px white WeChat sidebar next to the 16:9 table
    with_sidebar = np.full((484, 861 + 220, 3), (245, 245, 245), dtype=np.uint8)
    with_sidebar[:, 220:] = base
    res_side = reader.read(with_sidebar)
    assert res_side.readable, f"{skin} sidebar failed: {res_side.wait_reason}"
    assert [c.face for c in res_side.cards] == faces
    assert [i for i, c in enumerate(res_side.cards) if c.raised] == [2]

    # 4. Negative safety: pure white and solid dark non-table frames never yield cards.
    assert not reader.read(np.full((484, 861, 3), 250, dtype=np.uint8)).readable
    assert not reader.read(np.full((484 + 34, 861, 3), 32, dtype=np.uint8)).readable


def test_invalid_import_clears_old_target_and_preserves_error_until_new_input(
    tmp_path, monkeypatch
):
    from PySide6.QtWidgets import QApplication
    from guance.hand_preview import ReviewWindow

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = ReviewWindow()
    try:
        frame, _ = synthetic_hand([2])
        window.target.setText("QH")
        window.show_frame(frame)
        assert window.last_check.status == "match"
        file = tmp_path / "invalid.json"
        file.write_text("{}", encoding="utf-8")
        window.load_model(file)
        window.show_frame(frame)
        assert window.last_check is None and not window.strip.targets
        assert "候选文件不可用" in window.feedback.text()
        window.show_wait("resizing")
        assert "候选文件不可用" in window.feedback.text()
        window.target.setText("QS")
        window.target.textEdited.emit("QS")
        window.show_frame(frame)
        assert window.last_check.extra == ("QH",) and window.last_check.missing == ("QS",)
    finally:
        window.close()
        app.processEvents()
