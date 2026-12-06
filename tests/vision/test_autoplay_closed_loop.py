"""Parametric closed-loop auto-play tests: unraised -> select -> raised -> verify -> play.

These tests exercise the full physical cycle (HandReader + PlayButtonDetector +
check_candidate + AutoPlayEngine) across primary and intermediate room layouts,
varying lift heights (6px..24px), card counts (2..27), single/multi/joker/all-raised
selections, rightmost level-card badges, wild card shimmer, and bold-stroke buttons.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from guance.application.autoplay import (
    POST_SELECT_SETTLE_SECONDS,
    SETTLEMENT_SETTLE_SECONDS,
    AutoPlayEngine,
    AutoPlayObservation,
    TurnContext,
)
from guance.application.hand_review import HandReading, check_candidate
from guance.application.rematch_types import Scene
from guance.contracts import AdviceCandidate, CanonicalPublicGameView
from guance.domain.cards import encode_card
from guance.infrastructure.vision.glyphs import _bank, read_corner
from guance.infrastructure.vision.hand import CARD_WIDTH, HEIGHT, WIDTH, HandReader
from guance.infrastructure.vision.play_buttons import PlayButtonDetector, _templates as _btn_templates
from guance.infrastructure.vision.rematch import (
    _AGAIN_INTERIOR,
    _HEIGHT as _REMATCH_H,
    _SWITCH_INTERIOR,
    _WIDTH as _REMATCH_W,
    RematchDetector,
    _popup_close_template,
    _templates as _rematch_templates,
)

_RANK_MAP = {
    "A": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "10": 10, "J": 11, "Q": 12, "K": 13,
}
_SUIT_MAP = {"S": 1, "H": 2, "C": 3, "D": 4}


def _faces_to_wire(faces: list[str]) -> tuple[int, ...]:
    seen: dict[str, int] = {}
    codes: list[int] = []
    for raw in faces:
        face = raw.rstrip("*")
        copy = seen.get(face, 0)
        seen[face] = copy + 1
        if face == "BJ":
            codes.append(encode_card(0, 14, copy))
        elif face == "RJ":
            codes.append(encode_card(0, 15, copy))
        else:
            codes.append(encode_card(_SUIT_MAP[face[-1]], _RANK_MAP[face[:-1]], copy))
    return tuple(codes)


def _paint_symbol(
    rgb: np.ndarray,
    top: int,
    left: int,
    kind: str,
    face: str,
    cx: int,
    dy: int,
    height: int,
    *,
    color: tuple[int, int, int] | None = None,
) -> None:
    (bw, bh), labels = _bank()[kind]
    packed = labels[face][0][0]
    bits = np.unpackbits(packed)[: bw * bh].reshape(bh, bw)
    ys, xs = np.nonzero(bits)
    trimmed = bits[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8) * 255
    th, tw = trimmed.shape
    new_w = max(1, round(tw * height / th))
    resized = cv2.resize(trimmed, (new_w, height), interpolation=cv2.INTER_NEAREST) > 127
    x0 = left + cx - new_w // 2
    y0 = top + dy
    if color is None:
        if face in ("H", "D", "RJ"):
            color = (198, 42, 42)
        elif face == "H*":
            color = (222, 152, 34)
        else:
            color = (28, 30, 34)
    patch = rgb[y0 : y0 + height, x0 : x0 + new_w]
    patch[resized] = color


def _stamp_button(
    img: np.ndarray,
    key: str,
    x: int,
    y: int,
    fill_rgb: tuple[int, int, int],
    *,
    bold_stroke: bool = False,
) -> None:
    glyph = _btn_templates()[key]
    gh, gw = glyph.shape[:2]
    img[y - 7 : y + gh + 7, x - 28 : x + gw + 28] = fill_rgb
    fg = glyph > 180
    patch = img[y : y + gh, x : x + gw]
    patch[fg] = (250, 250, 250)
    outline = (glyph < 95) & ~fg
    patch[outline] = (40, 40, 40)
    if bold_stroke:
        dark = (patch.max(axis=2) < 100).astype(np.uint8)
        thick = cv2.dilate(dark, np.ones((2, 2), np.uint8)) > 0
        patch[thick & (patch.max(axis=2) < 220)] = (35, 55, 110)


def _render_hand_frame(
    faces: list[str],
    *,
    raised_indices: set[int],
    lift: int,
    home_y: int = 344,
    suit_dy: int = 31,
    bridge_black_gap: bool = True,
    rightmost_level_badge: bool = False,
    wild_slot: int | None = None,
    bold_pass: bool = True,
    layout: str = "follow",
) -> np.ndarray:
    """Render a realistic full-table RGB frame with configurable room geometry."""
    rgb = np.full((HEIGHT, WIDTH, 3), (12, 134, 122), np.uint8)
    n = len(faces)
    if n == 1:
        xs = [round((WIDTH - CARD_WIDTH) / 2)]
    else:
        pitch = min(58.0, 759.0 / (n - 1)) if n <= 15 else 759.0 / (n - 1)
        total_span = round(pitch * (n - 1)) + CARD_WIDTH
        left = round((WIDTH - total_span) / 2)
        xs = [round(x) for x in np.linspace(left, left + total_span - CARD_WIDTH, n)]

    for i, (x, face) in enumerate(zip(xs, faces)):
        y = home_y - lift if i in raised_indices else home_y
        card_color = (232, 232, 234)
        rgb[y : y + 122, x : x + CARD_WIDTH] = card_color
        # Draw subtle card left border.
        rgb[y : y + 122, x : x + 1] = (182, 184, 186)
        if face in ("BJ", "RJ"):
            _paint_symbol(rgb, y, x, "joker", face, 10, 3, 62)
        else:
            rank, suit = face[:-1], face[-1]
            is_wild = i == wild_slot
            if is_wild:
                # Warm rose-gold shimmer around the wild 逢人配 heart suit (keeps top white paper intact).
                rgb[y + 1 : y + 29, x + 1 : x + 26] = (235, 226, 224)
                rgb[y + 29 : y + 54, x + 1 : x + 26] = (236, 206, 204)
            rank_color = (198, 42, 42) if suit in ("H", "D") else (28, 30, 34)
            _paint_symbol(rgb, y, x, "rank", rank, 14, 2, 28, color=rank_color)
            _paint_symbol(
                rgb,
                y,
                x,
                "suit",
                "H*" if is_wild else suit,
                13,
                suit_dy,
                16,
            )
            if bridge_black_gap and suit in ("C", "S") and suit_dy <= 32:
                rgb[y + 29 : y + 32, x + 12 : x + 15] = (30, 30, 32)
        if rightmost_level_badge and i == n - 1:
            # Green top-right '级' triangle/ribbon trimming right edge of top band.
            rgb[y : y + 29, x + CARD_WIDTH - 7 : x + CARD_WIDTH] = (104, 202, 122)

    if layout == "follow":
        _stamp_button(rgb, "pass", 227, 173, (115, 165, 245), bold_stroke=bold_pass)
        _stamp_button(rgb, "hint", 434, 173, (115, 165, 245))
        _stamp_button(rgb, "play", 572, 173, (245, 170, 35))
    elif layout == "lead":
        _stamp_button(rgb, "hint", 293, 170, (115, 165, 245))
        _stamp_button(rgb, "play", 505, 170, (245, 170, 35))
    return rgb


@pytest.mark.parametrize(
    "scenario,faces,target_indices,lift,suit_dy,layout,rightmost_badge,wild_slot",
    [
        # Primary room (~8px lift): single raised card in 27-card hand with wild shimmer & QC.
        (
            "primary_27_single_raised_wild",
            [
                "RJ", "10H", "AH", "AD", "KH", "KD", "QH", "QD", "QC",
                "JC", "JC", "JS", "9H", "9D", "9S", "8D", "7D", "7D",
                "7C", "6D", "6C", "5C", "4D", "3H", "3D", "3C", "2D",
            ],
            [4],
            8,
            31,
            "follow",
            False,
            1,
        ),
        # Primary room (~8px lift): 5-card full house raised in 21-card hand.
        (
            "primary_21_fullhouse_raised",
            [
                "RJ", "AH", "AD", "KD", "QH", "QD", "QC", "JC", "JC", "JS",
                "9H", "9D", "7D", "7D", "6D", "5C", "4D", "3H", "3D", "3C", "2D",
            ],
            [4, 5, 6, 17, 19],
            8,
            31,
            "follow",
            False,
            None,
        ),
        # Primary room (~8px lift): leftmost red Joker raised in 15-card wide-pitch hand.
        (
            "primary_15_joker_raised",
            ["RJ", "AH", "AD", "KD", "9H", "9D", "7D", "7D", "6D", "5C", "4D", "3H", "3D", "3C", "2D"],
            [0],
            8,
            31,
            "follow",
            False,
            None,
        ),
        # Ultra-subtle 6px lift on opening lead.
        (
            "subtle_6px_lift_lead",
            ["7D", "AH", "JH", "JD", "JC", "JS", "9H", "9C", "8H", "8D", "6H", "2S"],
            [2, 3, 4, 5],
            6,
            31,
            "lead",
            True,
            None,
        ),
        # Classic intermediate room (21px lift, 5px rank/suit gap) with rightmost level badge.
        (
            "intermediate_21px_lift_endgame",
            ["BJ", "2S"],
            [1],
            21,
            35,
            "follow",
            True,
            None,
        ),
        # Endgame ALL cards raised (2/2 selected -> no unraised row at all!).
        (
            "endgame_all_cards_raised_8px",
            ["AS", "AD"],
            [0, 1],
            8,
            31,
            "lead",
            False,
            None,
        ),
        # Endgame last single card raised by 8px (1/1 selected -> winning play!).
        (
            "endgame_last_single_card_raised_8px",
            ["2S"],
            [0],
            8,
            31,
            "lead",
            True,
            None,
        ),
        # Tall 24px lift multi-card play.
        (
            "tall_24px_lift_pair",
            ["AH", "AD", "KH", "KD", "QH", "QD", "9S", "9C"],
            [6, 7],
            24,
            35,
            "follow",
            False,
            None,
        ),
    ],
)
def test_closed_loop_select_raise_verify_and_submit(
    scenario: str,
    faces: list[str],
    target_indices: list[int],
    lift: int,
    suit_dy: int,
    layout: str,
    rightmost_badge: bool,
    wild_slot: int | None,
) -> None:
    reader = HandReader()
    detector = PlayButtonDetector()
    now = [100.0]
    engine = AutoPlayEngine(clock=lambda: now[0])
    engine.set_running(True)
    engine.set_enabled(True)

    hand_codes = _faces_to_wire(faces)
    target_codes = tuple(hand_codes[i] for i in target_indices)
    view = CanonicalPublicGameView(
        session_id="s1",
        game_id=f"g-{scenario}",
        state_version=5,
        my_seat=0,
        current_seat=0,
        first_seat=0,
        partner_seat=2,
        level=10,
        trick=1,
        hand=hand_codes,
        remaining=(len(hand_codes), 27, 27, 27),
        public_history=(),
        lead_action=None,
        free_lead=(layout == "lead"),
    )
    candidate = AdviceCandidate(
        cards=target_codes,
        kind="play",
        label="出牌",
        score=1.0,
        score_kind="danks_v3_logit",
        rank=1,
    )
    engine.set_turn(
        TurnContext(
            session_id=view.session_id,
            game_id=view.game_id,
            state_version=view.state_version,
            request_id="req-1",
            free_lead=view.free_lead,
            action="play",
            target_cards=target_codes,
            label="出牌",
        )
    )
    win_rect = (100, 50, 100 + WIDTH, 50 + HEIGHT)

    # Step 1: Unraised frame -> 2 stable frames -> must emit exact 'select' ClickPlan.
    unraised_rgb = _render_hand_frame(
        faces,
        raised_indices=set(),
        lift=lift,
        suit_dy=suit_dy,
        rightmost_level_badge=rightmost_badge,
        wild_slot=wild_slot,
        layout=layout,
    )
    reading0 = reader.read(unraised_rgb)
    assert reading0.readable, f"{scenario}: unraised read failed: {reading0.wait_reason}"
    assert [c.printed for c in reading0.cards] == faces
    buttons0 = detector.detect(unraised_rgb)
    assert buttons0.layout == layout and buttons0.play_enabled
    sel0 = check_candidate(reading0, candidate, view)
    assert sel0.status == "mismatch"

    assert engine.observe(AutoPlayObservation(win_rect, 1, now[0], reading0, sel0, buttons0)) is None
    now[0] += 0.1
    select_plan = engine.observe(AutoPlayObservation(win_rect, 2, now[0], reading0, sel0, buttons0))
    assert select_plan is not None and select_plan.kind == "select"
    assert len(select_plan.points) == len(target_indices)
    engine.complete_plan(select_plan, ok=True)

    # Map clicked screen points back to which cards were physically clicked -> raise those exact cards!
    clicked_slots: set[int] = set()
    for px, py in select_plan.points:
        lx, ly = px - win_rect[0], py - win_rect[1]
        matched = [
            idx
            for idx, card in enumerate(reading0.cards)
            if card.corner[0] <= lx < card.corner[2] and card.corner[1] <= ly < card.corner[3]
        ]
        assert len(matched) == 1, f"{scenario}: click ({lx},{ly}) did not uniquely hit 1 card: {matched}"
        clicked_slots.add(matched[0])
    assert clicked_slots == set(target_indices)

    # Step 2: Re-render frame with clicked cards raised by `lift` pixels -> verify & emit 'play'!
    now[0] += POST_SELECT_SETTLE_SECONDS + 0.1
    raised_rgb = _render_hand_frame(
        faces,
        raised_indices=clicked_slots,
        lift=lift,
        suit_dy=suit_dy,
        rightmost_level_badge=rightmost_badge,
        wild_slot=wild_slot,
        layout=layout,
    )
    reading1 = reader.read(raised_rgb)
    assert reading1.readable, f"{scenario}: raised read failed: {reading1.wait_reason}"
    assert [c.printed for c in reading1.cards] == faces
    assert {i for i, c in enumerate(reading1.cards) if c.raised} == clicked_slots
    buttons1 = detector.detect(raised_rgb)
    assert buttons1.layout == layout and buttons1.play_enabled
    sel1 = check_candidate(reading1, candidate, view)
    assert sel1.status == "match", f"{scenario}: post-select check failed: {sel1}"

    assert engine.observe(AutoPlayObservation(win_rect, 3, now[0], reading1, sel1, buttons1)) is None
    now[0] += 0.1
    play_plan = engine.observe(AutoPlayObservation(win_rect, 4, now[0], reading1, sel1, buttons1))
    assert play_plan is not None and play_plan.kind == "play"
    engine.complete_plan(play_plan, ok=True)
    assert engine.snapshot()["phase"] == "awaiting_ack"


def test_shifted_primary_settlement_and_ad_popup_fail_closed() -> None:
    """Verify shifted primary-room settlement & post-settlement ad-popup close."""
    tpls = _rematch_templates()
    rgb = np.full((_REMATCH_H, _REMATCH_W, 3), (235, 224, 200), np.uint8)
    sw_shift = (-27, 0)
    ag_shift = (24, 0)
    hdr_shift = (28, 11)

    for key, (sx, sy) in (("switch_face", sw_shift), ("again_face", ag_shift)):
        p = tpls[key]
        x, y, r, b = p.box
        face = cv2.resize(p.pixels, (r - x, b - y), interpolation=cv2.INTER_CUBIC)
        rgb[y + sy : b + sy, x + sx : r + sx] = face

    for key, (sx, sy) in (("review", hdr_shift), ("replay_link", hdr_shift)):
        p = tpls[key]
        x, y, r, b = p.box
        gray_rgb = np.repeat(p.pixels[:, :, None], 3, axis=2)
        rgb[y + sy : b + sy, x + sx : r + sx] = gray_rgb

    # Stamp button glyphs onto the colored button faces by setting Y luminance while keeping chroma.
    for key, (sx, sy) in (
        ("换", sw_shift),
        ("桌", sw_shift),
        ("再", ag_shift),
        ("来", ag_shift),
        ("一", ag_shift),
        ("局", ag_shift),
    ):
        p = tpls[key]
        x, y, r, b = p.box
        roi = rgb[y + sy : b + sy, x + sx : r + sx]
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = p.pixels
        rgb[y + sy : b + sy, x + sx : r + sx] = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)

    detector = RematchDetector()
    # Standalone detect() must fail closed on shifted layout without protocol confirmation.
    assert detector.detect(rgb).kind != "settlement"

    # Protocol-confirmed auto-play settlement must locate BOTH shifted '再来一局' AND '换桌'.
    scene = detector.detect_for_autoplay(rgb)
    assert scene.kind == "settlement"
    assert scene.reason == "verified_again"
    expected_btn = (
        _AGAIN_INTERIOR[0] + ag_shift[0],
        _AGAIN_INTERIOR[1] + ag_shift[1],
        _AGAIN_INTERIOR[2] + ag_shift[0],
        _AGAIN_INTERIOR[3] + ag_shift[1],
    )
    expected_switch = (
        _SWITCH_INTERIOR[0] + sw_shift[0],
        _SWITCH_INTERIOR[1] + sw_shift[1],
        _SWITCH_INTERIOR[2] + sw_shift[0],
        _SWITCH_INTERIOR[3] + sw_shift[1],
    )
    assert scene.button == expected_btn
    assert scene.switch_button == expected_switch

    # Dimmed shifted settlement behind '输豆返还' ad modal -> detect white × close ONLY, never CTA!
    dimmed = (rgb.astype(np.float32) * 0.35).astype(np.uint8)
    dimmed[465:520, 450:700] = (45, 130, 235)  # Blue ad CTA (must NOT be clicked)
    close_tpl = _popup_close_template()
    cx, cy = 820, 120
    dimmed[cy : cy + 39, cx : cx + 39] = np.maximum(
        dimmed[cy : cy + 39, cx : cx + 39],
        np.repeat(close_tpl[:, :, None], 3, axis=2),
    )
    assert detector.detect(dimmed).reason != "settlement_ad_popup"
    popup = detector.detect_for_autoplay(dimmed)
    assert popup.kind == "other"
    assert popup.reason == "settlement_ad_popup"
    assert popup.button is not None
    # Verified close box must land squarely on the white × (y around 120..159), never the CTA (y~492).
    assert abs((popup.button[0] + popup.button[2]) / 2 - (cx + 19.5)) <= 3
    assert abs((popup.button[1] + popup.button[3]) / 2 - (cy + 19.5)) <= 3

    # Dimmed shifted settlement behind '首充超值加赠600% / 3元购买' promo modal ->
    # standalone detect() must return blocking_dialog (fail-closed), while detect_for_autoplay()
    # locates ONLY the isolated upper-right white × (>350px above the gold purchase CTA).
    promo = (rgb.astype(np.float32) * 0.25).astype(np.uint8)
    promo[:90, :220] = (18, 22, 34)
    promo[:90, -220:] = (18, 22, 34)
    promo[485:585, 370:740] = (242, 198, 52)  # Bright gold purchase CTA (must NEVER be clicked!)
    px, py = 1020, 100
    promo[py : py + 39, px : px + 39] = (22, 26, 38)
    promo[py : py + 39, px : px + 39] = np.maximum(
        promo[py : py + 39, px : px + 39],
        np.repeat(close_tpl[:, :, None], 3, axis=2),
    )
    assert detector.detect(promo).reason == "blocking_dialog"
    promo_sc = detector.detect_for_autoplay(promo)
    assert promo_sc.kind == "other"
    assert promo_sc.reason == "settlement_promo_popup"
    assert promo_sc.button is not None
    assert abs((promo_sc.button[0] + promo_sc.button[2]) / 2 - (px + 19.5)) <= 3
    assert abs((promo_sc.button[1] + promo_sc.button[3]) / 2 - (py + 19.5)) <= 3
    assert promo_sc.button[3] < 240  # Strictly upper-right close zone, never near y~535 CTA.

    # Occluded promo modal (e.g. '开运豆 1元购买' where flying beans cover 'review' and the wide
    # stage covers all bottom button text, leaving only 'replay_link' on the dimmed header) +
    # scaled 31px white × -> detect() stays blocking_dialog, detect_for_autoplay() finds white ×.
    occluded_promo = promo.copy()
    # Keep dimmed 'replay_link' visible on the top-right header (line 489 darkened -220px).
    rl = tpls["replay_link"]
    rx1, ry1, rx2, ry2 = rl.box
    rl_rgb = (np.repeat(rl.pixels[:, :, None], 3, axis=2).astype(np.float32) * 0.25).astype(np.uint8)
    occluded_promo[ry1 + hdr_shift[1] : ry2 + hdr_shift[1], rx1 + hdr_shift[0] : rx2 + hdr_shift[0]] = rl_rgb
    # Cover 'review' header and all bottom '换桌再来一局' text with dark/stage pixels.
    occluded_promo[35:90, 820:955] = (30, 32, 46)
    occluded_promo[525:605, 300:860] = (42, 34, 72)
    occluded_promo[485:585, 370:740] = (242, 198, 52)
    # Replace the 39px × with a smaller 31px white × near x=960, y=110.
    occluded_promo[py : py + 39, px : px + 39] = (22, 26, 38)
    small_x = np.zeros((31, 31), dtype=np.uint8)
    cv2.line(small_x, (6, 6), (24, 24), 255, 4, cv2.LINE_AA)
    cv2.line(small_x, (24, 6), (6, 24), 255, 4, cv2.LINE_AA)
    sx, sy = 960, 110
    occluded_promo[sy : sy + 31, sx : sx + 31] = (20, 24, 36)
    occluded_promo[sy : sy + 31, sx : sx + 31] = np.maximum(
        occluded_promo[sy : sy + 31, sx : sx + 31],
        np.repeat(small_x[:, :, None], 3, axis=2),
    )
    assert detector.detect(occluded_promo).reason == "blocking_dialog"
    occ_sc = detector.detect_for_autoplay(occluded_promo)
    assert occ_sc.kind == "other" and occ_sc.reason == "settlement_promo_popup"
    assert occ_sc.button is not None
    assert abs((occ_sc.button[0] + occ_sc.button[2]) / 2 - (sx + 15.0)) <= 3
    assert abs((occ_sc.button[1] + occ_sc.button[3]) / 2 - (sy + 15.0)) <= 3

    # Adversarial safety check 1: a colored (yellow) × shape MUST NOT be treated as white ×.
    yellow_x = occluded_promo.copy()
    yellow_x[sy : sy + 31, sx : sx + 31] = (20, 24, 36)
    yellow_mask = small_x > 200
    yellow_x[sy : sy + 31, sx : sx + 31][yellow_mask] = (250, 220, 30)
    assert detector.detect_for_autoplay(yellow_x).reason == "blocking_dialog"

    # Adversarial safety check 2: a pale system prompt (exit/room-limit/bean-shortage) MUST stay
    # blocking_dialog even if a dimmed settlement header and top-right white × are present!
    pale_prompt = promo.copy()
    pale_prompt[160:395, 240:900] = (225, 232, 248)  # Pale blue-white system prompt card
    pale_prompt[400:470, 345:545] = (80, 155, 240)
    pale_prompt[400:470, 600:790] = (240, 185, 50)
    assert detector.detect(pale_prompt).reason == "blocking_dialog"
    assert detector.detect_for_autoplay(pale_prompt).reason == "blocking_dialog"

    # Adversarial safety check 3: full-width pale reward banner ('恭喜获得 ... 确认', no ×) MUST
    # immediately fail closed as blocking_dialog in BOTH detect() and detect_for_autoplay().
    reward_banner = (rgb.astype(np.float32) * 0.25).astype(np.uint8)
    reward_banner[:70, :] = (22, 26, 38)
    reward_banner[530:, :] = (22, 26, 38)
    reward_banner[185:485, :] = (232, 238, 250)
    reward_banner[490:580, 410:740] = (242, 188, 44)
    assert detector.detect(reward_banner).reason == "blocking_dialog"
    assert detector.detect_for_autoplay(reward_banner).reason == "blocking_dialog"
    assert detector.detect_for_autoplay(reward_banner).button is None

    # Unified color-agnostic modal (e.g. '转运锦鲤 · 6元购买' with red/orange CTA, glowing side
    # artwork intruding into right margin, and far-right white × at x=1080) -> standalone detect()
    # stays blocking_dialog while detect_for_autoplay() locates ONLY the far-right white ×.
    koi_promo = occluded_promo.copy()
    koi_promo[485:585, 370:740] = (228, 72, 48)  # Red/orange CTA (neither gold nor blue)
    koi_promo[160:460, 1020:1152] = (235, 130, 60)  # Glowing koi artwork intruding on right edge
    koi_promo[sy : sy + 31, sx : sx + 31] = (20, 24, 36)
    kx, ky = 1080, 100
    koi_promo[ky : ky + 39, kx : kx + 39] = (20, 24, 36)
    koi_promo[ky : ky + 39, kx : kx + 39] = np.maximum(
        koi_promo[ky : ky + 39, kx : kx + 39],
        np.repeat(close_tpl[:, :, None], 3, axis=2),
    )
    assert detector.detect(koi_promo).reason == "blocking_dialog"
    koi_sc = detector.detect_for_autoplay(koi_promo)
    assert koi_sc.kind == "other" and koi_sc.reason == "settlement_promo_popup"
    assert koi_sc.button is not None
    assert abs((koi_sc.button[0] + koi_sc.button[2]) / 2 - (kx + 19.5)) <= 3
    assert abs((koi_sc.button[1] + koi_sc.button[3]) / 2 - (ky + 19.5)) <= 3

    # Adversarial safety check 4: neutral-white payment/QR dialog card MUST NOT be dismissed even
    # when a dimmed settlement header and upper-right white × are present.
    pay_card = koi_promo.copy()
    pay_card[160:450, 290:860] = (242, 242, 242)
    assert detector.detect_for_autoplay(pay_card).reason == "blocking_dialog"


def test_autoplay_clicks_switch_table_and_handles_post_switch_promo_popup_at_most_once() -> None:
    """Verify continuous auto-play clicks '换桌', dismisses post-switch promo × once, and never loops."""
    now = [20.0]
    engine = AutoPlayEngine(clock=lambda: now[0])
    engine.set_running(True)
    engine.set_continue_mode("continuous")
    engine.set_game_state("s1", "g1", "settled", history_len=20)
    engine.set_enabled(True)

    win = (100, 50, 100 + _REMATCH_W, 50 + _REMATCH_H)
    again_box = (650, 538, 811, 583)
    switch_box = (316, 538, 478, 583)
    settled_sc = Scene("settlement", button=again_box, reason="verified_again", switch_button=switch_box)
    btns = PlayButtonDetector().detect(np.zeros((HEIGHT, WIDTH, 3), np.uint8))

    # 1. Verified '换桌' requires continuous >= SETTLEMENT_SETTLE_SECONDS stability before clicking!
    assert engine.observe(AutoPlayObservation(win, 1, now[0], HandReading(), None, btns, settled_sc)) is None
    now[0] += 0.25
    assert engine.observe(AutoPlayObservation(win, 2, now[0], HandReading(), None, btns, settled_sc)) is None
    now[0] += SETTLEMENT_SETTLE_SECONDS
    plan = engine.observe(AutoPlayObservation(win, 3, now[0], HandReading(), None, btns, settled_sc))
    assert plan is not None and plan.kind == "rematch" and plan.label == "换桌"
    assert plan.points == ((100 + (316 + 478 - 1) // 2, 50 + (538 + 583 - 1) // 2),)
    engine.complete_plan(plan, ok=True)
    assert engine.needs_rematch_watch() is True

    # 2. A promo modal pops up AFTER clicking '换桌' -> 2 stable frames dismiss white × once!
    now[0] += POST_SELECT_SETTLE_SECONDS + 0.1
    promo_sc = Scene("other", button=(1024, 104, 1055, 135), reason="settlement_promo_popup")
    assert engine.observe(AutoPlayObservation(win, 4, now[0], HandReading(), None, btns, promo_sc)) is None
    now[0] += 0.1
    dismiss = engine.observe(AutoPlayObservation(win, 5, now[0], HandReading(), None, btns, promo_sc))
    assert dismiss is not None and dismiss.kind == "dismiss_popup"
    assert dismiss.points == ((100 + (1024 + 1055 - 1) // 2, 50 + (104 + 135 - 1) // 2),)
    engine.complete_plan(dismiss, ok=True)
    # Returns to waiting_settlement for at most ONE follow-up '换桌' click.
    assert engine.snapshot()["phase"] == "waiting_settlement"

    # 3. Settlement screen clears -> respects 1.0s settle window, then clicks '换桌' once more.
    now[0] += POST_SELECT_SETTLE_SECONDS + 0.1
    assert engine.observe(AutoPlayObservation(win, 6, now[0], HandReading(), None, btns, settled_sc)) is None
    now[0] += 0.25
    assert engine.observe(AutoPlayObservation(win, 7, now[0], HandReading(), None, btns, settled_sc)) is None
    now[0] += SETTLEMENT_SETTLE_SECONDS
    retry_sw = engine.observe(AutoPlayObservation(win, 8, now[0], HandReading(), None, btns, settled_sc))
    assert retry_sw is not None and retry_sw.kind == "rematch" and retry_sw.label == "换桌"
    engine.complete_plan(retry_sw, ok=True)
    assert engine.needs_rematch_watch() is True

    # 4. A second promo modal for the same game MUST NEVER be clicked again (no infinite loop!).
    now[0] += POST_SELECT_SETTLE_SECONDS + 0.1
    assert engine.observe(AutoPlayObservation(win, 9, now[0], HandReading(), None, btns, promo_sc)) is None
    now[0] += 0.1
    assert engine.observe(AutoPlayObservation(win, 10, now[0], HandReading(), None, btns, promo_sc)) is None

    # 5. An unknown/blocking dialog pauses immediately with exit_scene.
    now[0] += 0.1
    blocked_sc = Scene("other", reason="blocking_dialog")
    assert engine.observe(AutoPlayObservation(win, 11, now[0], HandReading(), None, btns, blocked_sc)) is None
    assert engine.snapshot()["phase"] == "paused"
    assert engine.snapshot()["last_pause_reason"] == "exit_scene"


def test_all_54_faces_zero_misreads_under_subpixel_jitter() -> None:
    """Stress-test all 54 faces (+ wild 6H*/10H*) under dx,dy in {-1,0,+1} across room gaps."""
    all_ranks = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
    all_suits = ["S", "H", "C", "D"]
    batches = [
        [f"{r}{s}" for r in all_ranks[:7] for s in all_suits[:2]],  # 14 cards
        [f"{r}{s}" for r in all_ranks[7:] for s in all_suits[:2]] + ["RJ", "BJ"],  # 14 cards
        [f"{r}{s}" for r in all_ranks[:7] for s in all_suits[2:]],  # 14 cards
        [f"{r}{s}" for r in all_ranks[7:] for s in all_suits[2:]] + ["6H", "10H"],  # 14 cards
    ]
    reader = HandReader()
    for suit_dy in (31, 35):
        for batch_idx, faces in enumerate(batches):
            wild_slot = len(faces) - 1 if batch_idx == 3 else None
            rgb = _render_hand_frame(
                faces,
                raised_indices=set(),
                lift=8,
                suit_dy=suit_dy,
                bridge_black_gap=(suit_dy == 31),
                wild_slot=wild_slot,
                layout="lead",
            )
            reading = reader.read(rgb)
            assert reading.readable, f"suit_dy={suit_dy} batch={batch_idx}: {reading.wait_reason}"
            assert [c.printed for c in reading.cards] == faces
            for slot_idx, card in enumerate(reading.cards):
                x, y = card.corner[0], card.corner[1]
                expected_printed = faces[slot_idx]
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        got, _ = read_corner(rgb, x + dx, y + dy)
                        if got:
                            assert got.removesuffix("*") == expected_printed, (
                                f"suit_dy={suit_dy} face={expected_printed} shift=({dx},{dy}) misread as {got}"
                            )


def test_rematch_watch_pauses_on_blocking_dialog_and_waiting_hand_alerts_after_6s() -> None:
    """Verify post-rematch exit-scene watch and 6s waiting-hand user alert."""
    now = [10.0]
    engine = AutoPlayEngine(clock=lambda: now[0])
    engine.set_running(True)
    engine.set_continue_mode("continuous")
    engine.set_enabled(True)

    # 1. waiting_hand alert after >= 6s of stall.
    hand_codes = _faces_to_wire(["AS", "KD"])
    engine.set_turn(TurnContext("s1", "g1", 1, "r1", True, "play", (hand_codes[0],), "出牌"))
    unreadable_obs = AutoPlayObservation(
        (0, 0, WIDTH, HEIGHT), 1, now[0], HandReading(wait_reason="inconsistent_hand"), None,
        PlayButtonDetector().detect(np.zeros((HEIGHT, WIDTH, 3), np.uint8)),
    )
    engine.observe(unreadable_obs)
    assert "持续异常" not in str(engine.snapshot()["message"])
    now[0] += 6.2
    unreadable_obs2 = AutoPlayObservation(
        (0, 0, WIDTH, HEIGHT), 2, now[0], HandReading(wait_reason="inconsistent_hand"), None,
        unreadable_obs.buttons,
    )
    engine.observe(unreadable_obs2)
    assert "持续异常" in str(engine.snapshot()["message"])

    # 2. rematch_watch catches blocking_dialog immediately after rematch click.
    engine.set_turn(None)
    engine.set_game_state("s1", "g1", "settled", history_len=20)
    sc = Scene("settlement", button=(650, 538, 811, 583), reason="verified_again")
    now[0] += 1.0
    engine.observe(AutoPlayObservation((0, 0, 1152, 648), 3, now[0], HandReading(), None, unreadable_obs.buttons, sc))
    now[0] += SETTLEMENT_SETTLE_SECONDS
    plan = engine.observe(AutoPlayObservation((0, 0, 1152, 648), 4, now[0], HandReading(), None, unreadable_obs.buttons, sc))
    assert plan is not None and plan.kind == "rematch"
    engine.complete_plan(plan, ok=True)
    assert engine.needs_rematch_watch() is True
    assert engine.observe_rematch_watch(Scene("other", reason="insufficient_visual")) is False
    assert engine.snapshot()["enabled"] is True
    assert engine.observe_rematch_watch(Scene("other", reason="blocking_dialog")) is True
    assert engine.snapshot()["phase"] == "paused"
    assert engine.snapshot()["last_pause_reason"] == "exit_scene"
    assert engine.needs_rematch_watch() is False


def test_raised_bomb_golden_aura_closed_loop_verifies_and_plays() -> None:
    """Verify raised 4-card bombs with golden top-border glow pass HandReader -> match -> play."""
    faces = ["RJ", "3C", "AS", "KD", "KC", "KC", "KS", "10C", "9H", "7H", "6C", "6C", "6S", "2D", "2S", "2S"]
    target = {3, 4, 5, 6}
    hand_codes = _faces_to_wire(faces)
    target_codes = tuple(hand_codes[i] for i in sorted(target))

    rgb = _render_hand_frame(
        faces,
        raised_indices=target,
        lift=7,
        suit_dy=31,
        bridge_black_gap=True,
        layout="follow",
    )
    # Paint Tencent's warm golden-pink bomb frame directly over the top 2px of raised bomb cards
    # (matching primary OBS t=70.5s KD top edge RGB ~218,183,180 where neutral paper drops to 0.16).
    reader = HandReader()
    base_reading = reader.read(rgb)
    assert base_reading.readable
    for idx in sorted(target):
        x1, y1, x2, _y2 = base_reading.cards[idx].corner
        rgb[y1 : y1 + 2, x1 : x2] = (218, 183, 180)

    reading = reader.read(rgb)
    assert reading.readable, f"bomb-aura hand failed: {reading.wait_reason}"
    assert [c.printed for c in reading.cards] == faces
    assert [i for i, c in enumerate(reading.cards) if c.raised] == sorted(target)

    btns = PlayButtonDetector().detect(rgb)
    assert btns.layout == "follow" and btns.play_enabled

    view = CanonicalPublicGameView(
        session_id="s1", game_id="g1", state_version=10,
        my_seat=0, current_seat=0, first_seat=0, partner_seat=2,
        level=3, trick=4, hand=hand_codes,
        remaining=(len(hand_codes), 18, 18, 18),
        public_history=(), lead_action=None, free_lead=False,
    )
    cand = AdviceCandidate(
        cards=target_codes, kind="play", label="炸弹 KKKK",
        score=1.0, score_kind="danks_v3_logit", rank=1,
    )
    sel = check_candidate(reading, cand, view)
    assert sel.status == "match"

    now = [40.0]
    engine = AutoPlayEngine(clock=lambda: now[0])
    engine.set_running(True)
    engine.set_enabled(True)
    engine.set_turn(TurnContext("s1", "g1", 10, "r10", False, "play", target_codes, "炸弹 KKKK"))
    rect = (0, 0, WIDTH, HEIGHT)
    assert engine.observe(AutoPlayObservation(rect, 1, now[0], reading, sel, btns)) is None
    now[0] += 0.25
    plan = engine.observe(AutoPlayObservation(rect, 2, now[0], reading, sel, btns))
    assert plan is not None and plan.kind == "play"


def test_raised_bomb_leftmost_rounded_gold_corner_and_suit_sliver_reads_and_plays() -> None:
    """Verify leftmost raised bomb cards with rounded warm-gold border arc + left suit sliver read cleanly."""
    from guance.infrastructure.vision.glyphs import read_corner
    from guance.infrastructure.vision.hand import _table

    faces = ["RJ", "QH", "10C", "10S", "8D", "6H", "2H", "2D", "2C", "2C"]
    expected_faces = ["RJ", "QH*", "10C", "10S", "8D", "6H", "2H", "2D", "2C", "2C"]
    target = {6, 7, 8, 9}
    hand_codes = _faces_to_wire(faces)
    target_codes = tuple(hand_codes[i] for i in sorted(target))

    rgb = _render_hand_frame(
        faces,
        raised_indices=target,
        lift=7,
        suit_dy=31,
        bridge_black_gap=True,
        wild_slot=1,
        layout="follow",
    )
    reader = HandReader()
    base = reader.read(rgb)
    assert base.readable
    # Paint Tencent's exact rounded warm-gold corner arc RGB(205,198,159)..(173,170,121)
    # on the leftmost raised bomb card (slot 6 = 2H) + a 1px vertical left sliver along suit_rgb.
    x1, y1, _x2, _y2 = base.cards[6].corner
    arc_offsets = (
        (0, 3), (1, 1), (1, 2), (2, 0), (2, 1),
        (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (10, 0), (11, 0), (12, 0),
    )
    for dy, dx in arc_offsets:
        rgb[y1 + 1 + dy, x1 + 1 + dx] = (182, 174, 130)
    # Also draw a slightly darker 1px vertical left sliver extending down into suit_rgb (dx=-1 case).
    for dy in range(33, 47):
        rgb[y1 + dy, x1 + 1] = (140, 128, 102)

    reading = reader.read(rgb)
    assert reading.readable, f"leftmost gold-corner bomb failed: {reading.wait_reason}"
    assert [c.face for c in reading.cards] == expected_faces
    assert [i for i, c in enumerate(reading.cards) if c.raised] == sorted(target)

    # Verify +-1px subpixel shifts on the leftmost bomb slot (including dx=-1 touching left sliver)
    # and on 10C / QH* stay rock-solid.
    win = _table(rgb)
    assert win is not None
    img = win.rgb
    for sidx, exp_face in ((1, "QH*"), (2, "10C"), (3, "10S"), (6, "2H")):
        cx, cy = base.cards[sidx].corner[0], base.cards[sidx].corner[1]
        for dx in (-1, 0, 1):
            got, sc = read_corner(img, cx + dx, cy)
            if dx == 0 or sidx == 6:
                assert got == exp_face and sc >= 0.55, f"slot {sidx} dx={dx}: got={got!r} sc={sc:.3f}"

    btns = PlayButtonDetector().detect(rgb)
    assert btns.layout == "follow" and btns.play_enabled
    view = CanonicalPublicGameView(
        session_id="s1", game_id="g20", state_version=21,
        my_seat=2, current_seat=2, first_seat=0, partner_seat=0,
        level=12, trick=5, hand=hand_codes,
        remaining=(10, 10, len(hand_codes), 10),
        public_history=(), lead_action=None, free_lead=False,
    )
    cand = AdviceCandidate(
        cards=target_codes, kind="play", label="炸弹 2222",
        score=1.0, score_kind="danks_v3_logit", rank=1,
    )
    sel = check_candidate(reading, cand, view)
    assert sel.status == "match"
    now = [80.0]
    engine = AutoPlayEngine(clock=lambda: now[0])
    engine.set_running(True)
    engine.set_enabled(True)
    engine.set_turn(TurnContext("s1", "g20", 21, "r21", False, "play", target_codes, "炸弹 2222"))
    rect = (0, 0, WIDTH, HEIGHT)
    assert engine.observe(AutoPlayObservation(rect, 1, now[0], reading, sel, btns)) is None
    now[0] += 0.25
    plan = engine.observe(AutoPlayObservation(rect, 2, now[0], reading, sel, btns))
    assert plan is not None and plan.kind == "play"


def test_wild_heart_orange_badge_intrusion_and_intermediate_room_preservation() -> None:
    """Primary-room wild H* touching the orange '逢人配' badge reads cleanly without harming intermediate rooms."""
    from guance.infrastructure.vision.glyphs import _strip_wild_badge, diagnose_corner, read_corner
    from guance.infrastructure.vision.hand import _table

    # 1. Primary room (suit_dy=31): two wild 7H* cards rendered with a clean golden heart (template #1)
    #    plus Tencent's orange '逢人配' vertical badge directly touching the bottom heart tip at y+47..55.
    faces = ["RJ", "BJ", "7H", "7H", "7C", "AD", "KH", "QS", "10S", "5D"]
    expected = ["RJ", "BJ", "7H*", "7H*", "7C", "AD", "KH", "QS", "10S", "5D"]
    rgb = _render_hand_frame(
        faces,
        raised_indices=set(),
        lift=7,
        suit_dy=31,
        bridge_black_gap=True,
        wild_slot=None,
        layout="follow",
    )
    reader = HandReader()
    base = reader.read(rgb)
    assert base.readable
    (bw, bh), suit_labels = _bank()["suit"]
    clean_bits = np.unpackbits(suit_labels["H*"][0][1])[: bw * bh].reshape(bh, bw)
    cys, cxs = np.nonzero(clean_bits)
    clean_heart = clean_bits[cys.min() : cys.max() + 1, cxs.min() : cxs.max() + 1].astype(np.uint8) * 255
    th, tw = clean_heart.shape
    heart_h = 16
    heart_w = max(1, round(tw * heart_h / th))
    heart_mask = cv2.resize(clean_heart, (heart_w, heart_h), interpolation=cv2.INTER_NEAREST) > 127
    for widx in (2, 3):
        wx, wy, _, _ = base.cards[widx].corner
        # Rose-gold shimmer + clean golden heart at y+31..46 + orange '逢人配' badge at y+47..55.
        rgb[wy + 29 : wy + 55, wx + 1 : wx + 26] = (236, 206, 204)
        hx0 = wx + 12 - heart_w // 2
        rgb[wy + 31 : wy + 31 + heart_h, hx0 : hx0 + heart_w][heart_mask] = (222, 152, 34)
        rgb[wy + 47 : wy + 49, wx + 4 : wx + 20] = (224, 132, 38)
        rgb[wy + 49 : wy + 55, wx + 4 : wx + 6] = (224, 132, 38)
        rgb[wy + 49 : wy + 55, wx + 18 : wx + 20] = (224, 132, 38)
        rgb[wy + 50 : wy + 54, wx + 8 : wx + 16] = (218, 120, 34)

    reading = reader.read(rgb)
    assert reading.readable, f"wild H* with orange badge failed: {reading.wait_reason}"
    assert [c.face for c in reading.cards] == expected
    win = _table(rgb)
    assert win is not None
    for widx in (2, 3):
        wx, wy = base.cards[widx].corner[0], base.cards[widx].corner[1]
        assert diagnose_corner(win.rgb, wx, wy) == "ok"
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                got, sc = read_corner(win.rgb, wx + dx, wy + dy)
                assert got == "7H*" and sc >= 0.75, f"slot {widx} d=({dx},{dy}): got={got!r} sc={sc:.3f}"

    # 2. Intermediate room (suit_dy=34, lift=21): normal suits span y+34..51, wild H* has no intruding badge.
    inter_rgb = _render_hand_frame(
        faces,
        raised_indices={5, 6},
        lift=21,
        suit_dy=34,
        bridge_black_gap=False,
        wild_slot=2,
        layout="follow",
    )
    inter_reading = reader.read(inter_rgb)
    assert inter_reading.readable, f"intermediate room regressed: {inter_reading.wait_reason}"
    assert [c.face for c in inter_reading.cards] == ["RJ", "BJ", "7H*", "7H", "7C", "AD", "KH", "QS", "10S", "5D"]
    assert [i for i, c in enumerate(inter_reading.cards) if c.raised] == [5, 6]

    # 3. Adversarial solid golden occlusion bar (no narrow heart tip) must NOT be carved into a fake heart.
    solid_bar = np.ones((24, 19), dtype=bool)
    assert np.array_equal(_strip_wild_badge(solid_bar), solid_bar)


def test_real_zero_bean_settlement_screenshots_trigger_single_bounded_switch_retry() -> None:
    """Verify real 0-bean hosted-win timeout screenshots detect verified '换桌' and
    emit at most one bounded stale-settlement retry, while promo modals still dismiss ×."""
    from pathlib import Path
    from PIL import Image
    from guance.application.autoplay import REMATCH_STALE_RETRY_SECONDS
    from guance.infrastructure.vision.rematch import RematchDetector

    inc_dir = Path(__file__).resolve().parents[2] / "local_data/diagnostics/autoplay_incidents"
    zero_bean_shots = [
        inc_dir / "20261205-030725-pause_rematch_timeout-game-0006-v-2-002.jpg",
        inc_dir / "20261201-133517-pause_rematch_timeout-game-0001-v-2-002.jpg",
    ]
    present = [p for p in zero_bean_shots if p.is_file()]
    if not present:
        pytest.skip("local 0-bean settlement incident screenshots not present")

    detector = RematchDetector()
    empty_btns = PlayButtonDetector().detect(np.zeros((HEIGHT, WIDTH, 3), np.uint8))
    for idx, shot_path in enumerate(present, 1):
        rgb = np.asarray(Image.open(shot_path).convert("RGB"))
        h, w = rgb.shape[:2]
        scene = detector.detect_for_autoplay(rgb)
        assert scene.kind == "settlement" and scene.reason == "verified_again", f"{shot_path.name}: {scene}"
        assert scene.switch_button is not None, f"{shot_path.name}: missing switch_button"

        now = [100.0]
        engine = AutoPlayEngine(clock=lambda: now[0])
        engine.set_running(True)
        engine.set_continue_mode("continuous")
        engine.set_game_state("s1", f"zero-{idx}", "settled", history_len=20)
        engine.set_enabled(True)
        win = (0, 0, w, h)

        # First verified '换桌' click.
        assert engine.observe(AutoPlayObservation(win, 1, now[0], HandReading(), None, empty_btns, scene)) is None
        now[0] += SETTLEMENT_SETTLE_SECONDS
        first = engine.observe(AutoPlayObservation(win, 2, now[0], HandReading(), None, empty_btns, scene))
        assert first is not None and first.kind == "rematch" and first.label == "换桌"
        engine.complete_plan(first, ok=True)

        # Stays on the exact same 0-bean settlement screen >=5s -> emits exactly 1 retry.
        now[0] += REMATCH_STALE_RETRY_SECONDS + 0.1
        assert engine.observe(AutoPlayObservation(win, 3, now[0], HandReading(), None, empty_btns, scene)) is None
        now[0] += SETTLEMENT_SETTLE_SECONDS
        retry = engine.observe(AutoPlayObservation(win, 4, now[0], HandReading(), None, empty_btns, scene))
        assert retry is not None and retry.kind == "rematch" and retry.label == "换桌"
        assert retry.points == first.points
        engine.complete_plan(retry, ok=True)

        # Strictly no 3rd click.
        now[0] += 8.0
        assert engine.observe(AutoPlayObservation(win, 5, now[0], HandReading(), None, empty_btns, scene)) is None
        now[0] += 2.0
        assert engine.observe(AutoPlayObservation(win, 6, now[0], HandReading(), None, empty_btns, scene)) is None

    promo_shot = inc_dir / "20261201-104903-pause_rematch_timeout-game-0001-v-2-001.jpg"
    if promo_shot.is_file():
        promo_rgb = np.asarray(Image.open(promo_shot).convert("RGB"))
        promo_scene = detector.detect_for_autoplay(promo_rgb)
        assert promo_scene.kind == "other" and promo_scene.reason == "settlement_promo_popup"
        assert promo_scene.button is not None
