"""Classify a localized printed card corner using the frozen rank, suit and joker masks."""

from __future__ import annotations

import base64
from functools import lru_cache
from importlib.resources import files
import json

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _bank():
    data = json.loads(files(__package__).joinpath("hand_glyphs.json").read_text(encoding="utf-8"))
    bank = {}
    for kind, labels in data["masks"].items():
        height, width = data["sizes"][kind]
        by_face = {}
        for face, encoded in labels.items():
            packed = np.vstack(
                [np.frombuffer(base64.b64decode(s, validate=True), np.uint8) for s in encoded]
            )
            by_face[face] = (packed, np.bitwise_count(packed).sum(axis=1, dtype=np.int32))
        bank[kind] = ((width, height), by_face)
    return bank


def _ink(rgb, *, rank=False):
    low = rgb.min(axis=2)
    high = rgb.max(axis=2)
    mask = (low < 167) & ((high < 176) | (high - low > 34))
    if rank:
        # Exclude neighboring table felt slivers (green, blue/slate, cyan, violet),
        # yellow-green level-card ('级') badge corners, and raised-bomb warm golden
        # corner borders intruding on the left/top edge of tightly packed hands
        # (prevents 8 -> 6 and bomb leftmost-card score collapse to ~0.42).
        # Printed rank ink is strictly black, red, or warm gold (never blue/green dominant).
        r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
        mask &= ~((g - r > 28) & (b - r > 20))
        mask &= ~((b - r > 18) & (b >= g))
        mask &= ~((g - r > 18) & (g - b > 10) & (g > 110))
        mask &= ~((r >= 155) & (g >= 145) & (g - b >= 20) & (r - g <= 30))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    keep = stats[:, cv2.CC_STAT_AREA] >= 3
    keep[0] = False
    if rank:
        x, y, width, height, area = stats.T
        edge = (x == 0) | (x + width == mask.shape[1])
        keep &= ~(edge & (width <= max(1, round(mask.shape[1] * 0.065))) & (height >= 3 * width))
        # Strip disconnected border-touching speckles (card-edge anti-aliasing / neighbor
        # '级' badge tips, area <= 12) and isolated top-left bomb-corner arcs
        # (x == 0, y <= 2, width <= 5, height <= 16, area <= 28) when a real rank glyph
        # (area >= 40) is present, preventing corner artifacts from skewing _normalize().
        if bool((keep & (area >= 40)).any()):
            border = edge | (y == 0)
            keep &= ~(border & (area <= 12))
            keep &= ~((x == 0) & (y <= 2) & (width <= 5) & (height <= 16) & (area <= 28))
    return keep[labels]


def _normalize(mask, size):
    width, height = size
    ys, xs = np.nonzero(mask)
    if len(xs) < 6:
        return None
    trimmed = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1].astype(np.uint8) * 255
    h, w = trimmed.shape
    scale = min((height - 4) / h, (width - 4) / w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    glyph = cv2.resize(trimmed, (new_w, new_h), interpolation=cv2.INTER_LINEAR) >= 110
    out = np.zeros((height, width), bool)
    y, x = (height - new_h) // 2, (width - new_w) // 2
    out[y : y + new_h, x : x + new_w] = glyph
    return out


def _match(kind, mask, allowed=None):
    size, labels = _bank()[kind]
    glyph = _normalize(mask, size)
    if glyph is None:
        return "", 0.0
    h, w = glyph.shape
    padded = np.pad(glyph, 1)
    shifts = np.stack(
        [
            padded[1 + y : 1 + y + h, 1 + x : 1 + x + w].ravel()
            for x, y in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
        ]
    )
    bits = np.packbits(shifts, axis=1)
    pixels = int(glyph.sum())
    best, score = "", 0.0
    for name, (templates, counts) in labels.items():
        if allowed is not None and name not in allowed:
            continue
        overlap = np.bitwise_count(bits[:, None, :] & templates).sum(axis=2, dtype=np.int32)
        value = float(np.max(overlap / np.maximum(1, counts + pixels - overlap)))
        if value > score:
            best, score = name, value
    return best, score


def _score_joker_patch(image, x: int, y: int) -> tuple[str, float]:
    if y + 2 < 0 or x + 3 < 0 or y + 67 > image.shape[0] or x + 18 > image.shape[1]:
        return "", 0.0
    word_rgb = image[y + 2 : y + 67, x + 3 : x + 18]
    word_ink = _ink(word_rgb)
    _, word_score = _match("joker", word_ink)
    if word_score >= 0.66:
        r, g, b = word_rgb.astype(np.int16).transpose(2, 0, 1)
        red = ((r - g > 33) & (r - b > 29) & word_ink).sum() / max(1, int(word_ink.sum()))
        return ("RJ" if red >= 0.5 else "BJ"), word_score
    return "", word_score


def read_joker(image, x, y):
    best_joker, best_score = _score_joker_patch(image, x, y)
    # When grid rounding places the narrow 15px joker crop right on a card edge
    # (borderline score in 0.50..0.72), probe +-1px micro-alignments. Non-joker
    # corners stay <= ~0.42 so this never triggers false joker hits.
    if 0.50 <= best_score < 0.72:
        for dx, dy in ((1, 0), (0, -1), (1, -1), (-1, 0)):
            joker, score = _score_joker_patch(image, x + dx, y + dy)
            if score > best_score:
                best_joker, best_score = joker, score
    return best_joker, best_score


def _split_rank_suit(image, x, y) -> int:
    """Choose the cleanest horizontal split row between rank and suit (y+30..y+33).

    Intermediate rooms leave a wide white gap (y+31..y+35), whereas primary rooms
    place the suit ~4px higher leaving a narrow valley whose exact row can move by
    +-1..2px across window resolutions and rounding. Inspecting the center band
    directly above the suit (excluding Q's far-right tail) locates the true valley
    without chopping off pointed spade/diamond tips or leaking rank bottoms into
    the suit crop.
    """
    strip_full = _ink(image[y + 29 : y + 36, x + 2 : x + 25], rank=True)
    if strip_full.shape[0] < 6:
        return 33
    cf = [int(v) for v in strip_full.sum(axis=1)]
    if cf[4] == 0:
        return 33
    if cf[3] == 0:
        return 32
    if len(cf) > 5 and cf[5] == 0:
        return 34
    strip_mid = strip_full[:, 2:16]  # x+4..x+18 centered over suit
    cm = [int(v) for v in strip_mid.sum(axis=1)]
    cand_indices = (1, 2, 3, 4, 5) if len(cm) > 5 else (1, 2, 3, 4)
    min_val = min(cm[i] for i in cand_indices)
    if min_val <= 3:
        for idx in (2, 3, 1, 4, 5):
            if idx < len(cm) and cm[idx] == min_val:
                return 29 + idx
    if cm[0] <= 2 and cm[1] >= 4:
        return 30
    best_idx = min((2, 1), key=lambda idx: cm[idx])
    return 29 + best_idx


def _clean_suit_ink(suit_ink: np.ndarray) -> np.ndarray:
    """Remove disconnected rank-bottom fragments stuck to the top edge of suit_ink."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        suit_ink.astype(np.uint8), connectivity=4
    )
    if num <= 2:
        return suit_ink
    has_main = any(
        int(stats[i, cv2.CC_STAT_AREA]) >= 35
        and (int(stats[i, cv2.CC_STAT_TOP]) + int(stats[i, cv2.CC_STAT_HEIGHT])) >= 8
        for i in range(1, num)
    )
    if not has_main:
        return suit_ink
    keep = np.zeros(num, dtype=bool)
    for i in range(1, num):
        left = int(stats[i, cv2.CC_STAT_LEFT])
        top = int(stats[i, cv2.CC_STAT_TOP])
        width = int(stats[i, cv2.CC_STAT_WIDTH])
        height = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if (top == 0 and height <= 3) or (top <= 2 and area < 20):
            continue
        if (left == 0 or left + width == suit_ink.shape[1]) and width <= 2 and area < 35:
            continue
        keep[i] = True
    cleaned = keep[labels]
    return cleaned if int(cleaned.sum()) >= 35 else suit_ink


def _strip_wild_badge(suit_ink: np.ndarray) -> np.ndarray:
    """Trim the orange '逢人配' vertical badge touching the bottom of a wild heart (H*).

    Normal suit icons across both primary and intermediate rooms are ~16-18px tall.
    On primary-room wild level-heart cards, the orange '逢人配' badge starts directly
    below the heart tip (~y+48) and intrudes into the y+55 crop window, bridging into
    one tall component (~25px) and crushing H* IoU from ~0.85 down to ~0.56.
    Only trim when the ink extends past 18px AND exhibits either a horizontal gap or
    the heart's narrow bottom tip (<= 8px wide) immediately followed by the badge's
    wide horizontal top bar (>= 11px and >= +4px jump), leaving clean hearts,
    intermediate-room layouts, and solid occlusions untouched.
    """
    row_counts = suit_ink.sum(axis=1)
    ys = np.flatnonzero(row_counts > 0)
    if len(ys) == 0:
        return suit_ink
    top, bot = int(ys[0]), int(ys[-1])
    if bot - top + 1 <= 18:
        return suit_ink
    lo = top + 11
    hi = min(bot, top + 19)
    for r in range(lo, hi + 1):
        if int(row_counts[r]) == 0:
            out = suit_ink.copy()
            out[r:] = False
            return out if int(out.sum()) >= 35 else suit_ink
    for r in range(lo, min(bot, top + 18) + 1):
        cur = int(row_counts[r])
        nxt = int(row_counts[r + 1]) if r + 1 < len(row_counts) else 0
        if cur <= 8 and nxt >= max(11, cur + 4):
            out = suit_ink.copy()
            out[r + 1 :] = False
            return out if int(out.sum()) >= 35 else suit_ink
    return suit_ink


def read_corner(image, x, y):
    joker, score = read_joker(image, x, y)
    if joker:
        return joker, score
    split = _split_rank_suit(image, x, y)
    rank_rgb = image[y + 1 : y + split, x + 1 : x + 28]
    suit_rgb = image[y + split : y + 55, x + 2 : x + 23]
    # This narrow strip beside the suit must contain white card paper. It
    # also catches neutral translucent banners, which a hue test alone misses.
    margin_end = min(y + 55, y + split + 20)
    margin = image[y + split : margin_end, x + 23 : x + 27].astype(np.int16)
    paper = (margin.min(2) > 173) & (np.ptp(margin, axis=2) < 40)
    if paper.shape[0] < 4 or np.convolve((paper.sum(1) <= 1).astype(int), np.ones(4, int), mode="valid").max() >= 4:
        return "", 0.0
    combined = np.concatenate((rank_rgb.reshape(-1, 3), suit_rgb.reshape(-1, 3))).astype(np.int16)
    r, g, b = combined.T
    light = (combined.min(1) > 131) & (combined.max(1) > 155)
    red_tint = (r - g > 20) & (r - b > 16)
    blue_tint = (b - r > 19) & (b - g > 6)
    light_total = max(1, int(light.sum()))
    tint_ratio = float(((red_tint | blue_tint) & light).sum() / light_total)
    blue_ratio = float((blue_tint & light).sum() / light_total)
    suit_ink = _clean_suit_ink(_ink(suit_rgb))
    sr, sg, sb = suit_rgb.astype(np.int16).transpose(2, 0, 1)
    total = max(1, int(suit_ink.sum()))
    gold = float(((sr >= 158) & (sg >= 103) & (sg - sb >= 25) & suit_ink).sum() / total)
    red = float(((sr - sg > 34) & (sr - sb > 30) & suit_ink).sum() / total)
    # Wild level-heart cards ('逢人配') carry a warm animated rose-gold shimmer.
    max_tint = 0.65 if (gold >= 0.40 and blue_ratio < 0.15) else 0.38
    if tint_ratio >= max_tint:
        return "", 0.0
    if gold >= 0.25:
        allowed = ("H*",)
        suit_ink = _strip_wild_badge(suit_ink)
    elif red >= 0.55:
        allowed = ("H", "D")
    elif red <= 0.16:
        allowed = ("S", "C")
    else:
        return "", 0.0
    rank, rs = _match("rank", _ink(rank_rgb, rank=True))
    suit, ss = _match("suit", suit_ink, allowed)
    return (rank + suit if rs >= 0.55 and ss >= 0.57 else ""), min(rs, ss)


def diagnose_corner(image, x, y) -> str:
    """Return a privacy-safe failure code explaining why read_corner rejected a slot."""
    joker, jscore = read_joker(image, x, y)
    if joker:
        return "ok"
    split = _split_rank_suit(image, x, y)
    rank_rgb = image[y + 1 : y + split, x + 1 : x + 28]
    suit_rgb = image[y + split : y + 55, x + 2 : x + 23]
    margin_end = min(y + 55, y + split + 20)
    margin = image[y + split : margin_end, x + 23 : x + 27].astype(np.int16)
    paper = (margin.min(2) > 173) & (np.ptp(margin, axis=2) < 40)
    if paper.shape[0] < 4 or np.convolve((paper.sum(1) <= 1).astype(int), np.ones(4, int), mode="valid").max() >= 4:
        return "margin"
    combined = np.concatenate((rank_rgb.reshape(-1, 3), suit_rgb.reshape(-1, 3))).astype(np.int16)
    r, g, b = combined.T
    light = (combined.min(1) > 131) & (combined.max(1) > 155)
    red_tint = (r - g > 20) & (r - b > 16)
    blue_tint = (b - r > 19) & (b - g > 6)
    light_total = max(1, int(light.sum()))
    tint_ratio = float(((red_tint | blue_tint) & light).sum() / light_total)
    blue_ratio = float((blue_tint & light).sum() / light_total)
    suit_ink = _clean_suit_ink(_ink(suit_rgb))
    sr, sg, sb = suit_rgb.astype(np.int16).transpose(2, 0, 1)
    total = max(1, int(suit_ink.sum()))
    gold = float(((sr >= 158) & (sg >= 103) & (sg - sb >= 25) & suit_ink).sum() / total)
    red = float(((sr - sg > 34) & (sr - sb > 30) & suit_ink).sum() / total)
    max_tint = 0.65 if (gold >= 0.40 and blue_ratio < 0.15) else 0.38
    if tint_ratio >= max_tint:
        return f"tint({tint_ratio:.2f})"
    if gold >= 0.25:
        allowed = ("H*",)
        suit_ink = _strip_wild_badge(suit_ink)
    elif red >= 0.55:
        allowed = ("H", "D")
    elif red <= 0.16:
        allowed = ("S", "C")
    else:
        return f"suit_color(r={red:.2f},g={gold:.2f},j={jscore:.2f})"
    _rank, rs = _match("rank", _ink(rank_rgb, rank=True))
    _suit, ss = _match("suit", suit_ink, allowed)
    if rs >= 0.55 and ss >= 0.57:
        return "ok"
    return f"glyph(r={rs:.2f},s={ss:.2f})"
