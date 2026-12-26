"""Visual evidence from one RGB window frame. All boxes are half-open.

room/verified_terms carries all four currently visible terms.
playing/venue_visible carries only the printed name and base score.
playing/table_visible and other/insufficient_visual interrupt button evidence,
but can occur throughout a normal game. They cannot revoke or renew venue proof.
other/lobby, other/blocking_dialog and other/venue_terms_unverified are positive
evidence of leaving the authorized flow. other/settlement_unverified has no
target. other/replay identifies official replay controls or a replay indicator.
Only settlement/verified_again supplies a button. Frame origin, game
identity, freshness and whether the settlement is live belong to the caller.
"""

from __future__ import annotations

import base64
from collections import deque
import json
from threading import Event, Lock
import zlib
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import cv2
import numpy as np

from guance.ports.vision import Box, Scene, Venue

_WIDTH, _HEIGHT = 1152, 648
_RESOURCE = "rematch_templates.json"
_AGAIN_INTERIOR: Box = (650, 538, 811, 583)
_SWITCH_INTERIOR: Box = (343, 538, 505, 583)
_TEAM_SWITCH_INTERIOR: Box = (319, 538, 481, 583)
_INSUFFICIENT = Scene("other", reason="insufficient_visual")


@dataclass(frozen=True, slots=True)
class _Patch:
    box: Box
    pixels: np.ndarray


@lru_cache(maxsize=1)
def _templates() -> dict[str, _Patch]:
    data = json.loads(files(__package__).joinpath(_RESOURCE).read_text(encoding="utf-8"))
    result = {}
    for key, entry in data["patches"].items():
        pixels = np.frombuffer(zlib.decompress(base64.b64decode(entry["data"])), np.uint8)
        result[key] = _Patch(tuple(entry["box"]), pixels.reshape(entry["shape"]))
    return result


def _detect_titlebar_height(
    rgb: np.ndarray, left: int, first: int, right: int, bottom: int
) -> int:
    """Detect WeChat light or dark window titlebar height on the right (game) half."""
    width = right - left
    avail_h = bottom - first
    max_bar = min(int(avail_h * 0.16), 96)
    if max_bar < 8 or width < 120:
        return 0
    x0 = left + width // 2
    x1 = max(x0 + 16, right - 40)
    if x1 > right:
        x1 = right
    strip = rgb[first:first + max_bar, x0:x1]
    if strip.size == 0:
        return 0
    white_row = (strip.min(axis=2) > 211).mean(axis=1) > 0.72
    dark_row = ((strip.max(axis=2) < 62) & (np.ptp(strip, axis=2) < 18)).mean(axis=1) > 0.75
    start = -1
    mask = None
    # Windows DWM draws a 1-2px neutral window border above the titlebar at y=0.
    for row_idx in range(min(3, len(white_row))):
        if bool(white_row[row_idx]):
            start = row_idx
            mask = white_row
            break
        if bool(dark_row[row_idx]):
            start = row_idx
            mask = dark_row
            break
    if start < 0 or mask is None:
        return 0
    bar_h = start
    while bar_h < len(mask) and bool(mask[bar_h]):
        bar_h += 1
    return bar_h if (bar_h - start) >= 12 else 0


@dataclass(slots=True)
class _ContentBoxFlight:
    frame: np.ndarray
    done: Event
    box: Box | None = None
    failed: bool = False


_CONTENT_BOX_LOCK = Lock()
_CONTENT_BOX_CACHE: deque[_ContentBoxFlight] = deque(maxlen=2)


def _content_box_uncached(rgb: np.ndarray) -> Box | None:
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 240):
        return None
    # Find the displayed window, including a possible toolbar, inside OBS padding.
    # The client draws its 16:9 surface against the *bottom* of that window.
    # Keep the physical origin for returning an interior point in the source frame.
    def lit(sample):
        r, g, b = sample.transpose(2, 0, 1)
        return (r > 24) | (g > 24) | (b > 24)

    rows = np.flatnonzero(lit(rgb[:, ::8]).sum(1) >= 12)
    cols = np.flatnonzero(lit(rgb[::8]).sum(0) >= 12)
    if not len(cols) or not len(rows):
        return None
    left, right = int(cols[0]), int(cols[-1]) + 1
    first, bottom = int(rows[0]), int(rows[-1]) + 1
    width = right - left
    height = round(width * _HEIGHT / _WIDTH)
    top = bottom - height
    if width < 480:
        return None
    if -2 <= top - first <= height * 0.19:
        return left, max(first, top), right, bottom
    # Expanded WeChat left sidebar (e.g. "福利" side panel) widens the outer window
    # beyond 16:9 while keeping the 16:9 game canvas anchored bottom-right below the titlebar.
    if top < first - 2:
        avail_h = bottom - first
        if avail_h < 240:
            return None
        bar_h = _detect_titlebar_height(rgb, left, first, right, bottom)
        gh = avail_h - bar_h
        gw = round(gh * _WIDTH / _HEIGHT)
        sidebar_w = width - gw
        if gw >= 480 and 20 < sidebar_w <= int(gw * 0.55) and 0 <= bar_h <= gh * 0.19:
            return right - gw, first + bar_h, right, bottom
    return None


def _content_box(rgb: np.ndarray) -> Box | None:
    if not isinstance(rgb, np.ndarray) or rgb.flags.writeable:
        return _content_box_uncached(rgb)
    flight: _ContentBoxFlight | None = None
    is_leader = False
    with _CONTENT_BOX_LOCK:
        for entry in _CONTENT_BOX_CACHE:
            if entry.frame is rgb:
                flight = entry
                break
        if flight is None:
            flight = _ContentBoxFlight(frame=rgb, done=Event())
            _CONTENT_BOX_CACHE.append(flight)
            is_leader = True
    if not is_leader:
        flight.done.wait()
        if not flight.failed:
            return flight.box
        return _content_box_uncached(rgb)
    try:
        box = _content_box_uncached(rgb)
    except BaseException:
        flight.failed = True
        with _CONTENT_BOX_LOCK:
            try:
                _CONTENT_BOX_CACHE.remove(flight)
            except ValueError:
                pass
        flight.done.set()
        raise
    flight.box = box
    flight.done.set()
    return box


def _region(image: np.ndarray, box: Box) -> np.ndarray:
    x, y, r, b = box
    return image[y:b, x:r]


def _matches(gray: np.ndarray, key: str, threshold: float = 0.82, *, dx: int = 3,
             dy: int = 3, at_y: int | None = None, small_print: bool = False) -> bool:
    patch = _templates()[key]
    x, y, r, b = patch.box
    if at_y is not None:
        b, y = at_y + b - y, at_y
    area = gray[y - dy:b + dy, x - dx:r + dx]
    # At small window sizes the 17px header text has been optically low-passed.
    template = cv2.GaussianBlur(patch.pixels, (5, 5), 0.9) if small_print else patch.pixels
    scores = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)
    _, peak, _, (px, py) = cv2.minMaxLoc(scores)
    if peak < threshold:
        return False
    # Normalized correlation alone would accept a barely visible dimmed dialog.
    crop = area[py:py + b - y, px:px + r - x]
    return float(crop.std()) >= 0.56 * float(template.std())


def _boxes_overlap(a: Box, b: Box) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _cursor_canvas_box(
    source: Box, cursor_pos: tuple[int, int] | None
) -> Box | None:
    if cursor_pos is None:
        return None
    left, top, right, bottom = source
    cw, ch = right - left, bottom - top
    if cw <= 0 or ch <= 0:
        return None
    lx, ly = int(cursor_pos[0]), int(cursor_pos[1])
    if not (left - 24 <= lx <= right + 24 and top - 24 <= ly <= bottom + 24):
        return None
    cx = (lx - left) * _WIDTH / cw
    cy = (ly - top) * _HEIGHT / ch
    x1, y1 = max(0, int(cx) - 6), max(0, int(cy) - 6)
    x2, y2 = min(_WIDTH, int(cx) + 26), min(_HEIGHT, int(cy) + 34)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def _appearance(
    rgb: np.ndarray,
    key: str,
    *,
    cursor_box: Box | None = None,
    shift: tuple[int, int] = (0, 0),
) -> bool:
    patch = _templates()[key]
    sx, sy = shift
    bx, by, br, bb = patch.box
    box = (bx + sx, by + sy, br + sx, bb + sy)
    if box[0] < 0 or box[1] < 0 or box[2] > _WIDTH or box[3] > _HEIGHT:
        return False
    h, w = patch.pixels.shape[:2]
    observed = cv2.resize(_region(rgb, box), (w, h), interpolation=cv2.INTER_AREA)
    delta = cv2.absdiff(observed, patch.pixels).max(2)
    if cursor_box is not None:
        ix1, iy1 = max(box[0], cursor_box[0]), max(box[1], cursor_box[1])
        ix2, iy2 = min(box[2], cursor_box[2]), min(box[3], cursor_box[3])
        if ix2 > ix1 and iy2 > iy1:
            bw, bh = box[2] - box[0], box[3] - box[1]
            c1 = max(0, int((ix1 - box[0]) * w / bw))
            c2 = min(w, int(np.ceil((ix2 - box[0]) * w / bw)))
            r1 = max(0, int((iy1 - box[1]) * h / bh))
            r2 = min(h, int(np.ceil((iy2 - box[1]) * h / bh)))
            keep = np.ones((h, w), dtype=bool)
            keep[r1:r2, c1:c2] = False
            if keep.mean() >= 0.65:
                vals = delta[keep]
                return bool(vals.mean() < 15 and vals.max() < 85 and np.mean(vals > 39) < 0.035)
    # Check local cells as well as the whole face. A partial cover may leave
    # both the lettering and the average button color intact.
    return bool(delta.mean() < 15 and delta.max() < 85 and np.mean(delta > 39) < 0.035)


def _unexpected_panel(rgb: np.ndarray, verified_ad: bool) -> bool:
    # A live sheet exposes its gradients and public decorations around the rows.
    # A separate wide caption/media container, wherever placed, interrupts it.
    small = cv2.resize(rgb, (576, 324), interpolation=cv2.INTER_AREA)
    contours, _ = cv2.findContours(cv2.Canny(small, 35, 85), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (w >= 75 and h >= 12 and 2.2 <= w / h <= 16
                and cv2.contourArea(contour) >= 0.86 * (w - 1) * (h - 1)):
            continue
        if (abs(y - 264) < 4 and abs(h - 33) < 4 and abs(w - 104) < 6
                and min(abs(x - 160), abs(x - 314)) < 5):
            continue
        if (verified_ad and abs(x - 411) <= 4 and abs(y - 243) <= 3
                and abs(w - 90) <= 5 and abs(h - 16) <= 3):
            continue
        # Scaling a privacy-masked window can make the edges of the two
        # already-read menu labels form a single contour. Its extent must
        # enclose exactly those controls; the caption veto still scans here.
        if (abs(x - 419) <= 2 and abs(y - 15) <= 2 and abs(w - 96) <= 3
                and abs(h - 21) <= 2):
            continue
        # Pixelated privacy masks and the changing medal artwork need not be
        # flat. A painted banner has a coherent inset border around real ink.
        panel = small[y:y + h, x:x + w].astype(np.int16)
        inset = max(2, min(4, h // 8))
        sides = np.concatenate((panel[inset, 5:-5], panel[-1-inset, 5:-5],
                                panel[4:-4, inset], panel[4:-4, -1-inset]))
        background = np.median(sides, axis=0)
        flat = np.max(np.abs(sides - background), axis=1) < 29
        ink = np.max(np.abs(panel[inset:-inset, inset:-inset] - background), axis=2) > 53
        if flat.mean() > 0.67 and ink.mean() > 0.025:
            return True
    return False


@lru_cache(maxsize=96)
def _caption_at_height(height: int) -> np.ndarray:
    glyphs = _templates()["replay_caption"].pixels
    return cv2.resize(glyphs, (height * 3, height),
                      interpolation=cv2.INTER_AREA if height < 24 else cv2.INTER_LINEAR)


@lru_cache(maxsize=1)
def _stroke_probes() -> tuple[np.ndarray, np.ndarray]:
    # Static glyph coordinates only. Pick six separated stroke interiors and six
    # negative spaces per character, away from the noise at antialiased edges.
    reference = _templates()["replay_caption"].pixels
    points = []
    for foreground in (True, False):
        for index in range(3):
            glyph = reference[:, index * 24:(index + 1) * 24]
            mask = ((glyph > 127) == foreground).astype(np.uint8)
            distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
            distance[:3] = distance[-3:] = 0
            distance[:, :3] = distance[:, -3:] = 0
            for _ in range(6):
                _, _, _, (x, y) = cv2.minMaxLoc(distance)
                points.append((index + (x + 0.5) / 24 - 0.5, (y + 0.5) / 24 - 0.5))
                cv2.circle(distance, (x, y), 3, 0, -1)
    return tuple(np.asarray(points, np.float32).T)


def _ink_colors(rgb, box, count):
    x, y, w, h = box
    bins = rgb[y:y + h, x:x + w].astype(np.uint16) >> 4
    values = (bins[:, :, 0] << 8) | (bins[:, :, 1] << 4) | bins[:, :, 2]
    histogram = np.bincount(values.ravel(), minlength=4096)
    colors = np.argpartition(histogram, -count)[-count:]
    return np.stack((colors >> 8, (colors >> 4) & 15, colors & 15), axis=1) * 16 + 8


def _word_candidates(rgb, squares):
    if not squares:
        return []
    # The inner/outer rectangles of 回 share a center. Test the expected 同色
    # strokes and holes of 回、放、中 together before any sliding correlation.
    boxes = list(squares)
    x, y, w, h = np.asarray(boxes, np.float32).T
    ratios = np.repeat(np.array((0.96, 1.04, 1.13, 1.22, 1.33, 1.44, 1.55,
                                 1.67, 1.80, 1.95, 2.10), np.float32), 2)
    offset = np.tile(np.array((0, 0.07), np.float32), len(ratios) // 2)
    size = h[:, None] * ratios
    cx = (x + w / 2)[:, None] + size * offset
    cy = (y + h / 2)[:, None]
    probe_x, probe_y = _stroke_probes()
    xs = np.rint(cx[:, :, None] + size[:, :, None] * probe_x).astype(np.int32)
    ys = np.rint(cy[:, :, None] + size[:, :, None] * probe_y).astype(np.int32)
    pixels = rgb[ys.clip(0, _HEIGHT - 1), xs.clip(0, _WIDTH - 1)].astype(np.int16)
    colors = np.asarray([_ink_colors(rgb, box, 2) for box in boxes], np.int16)
    strength = np.zeros(len(boxes))
    for color in colors.transpose(1, 0, 2):
        same = np.ones(pixels.shape[:-1], dtype=bool)
        for channel in range(3):
            same &= np.abs(pixels[:, :, :, channel] - color[:, None, None, channel]) < 42
        per_glyph = same.reshape(len(boxes), len(ratios), 2, 3, 6).sum(axis=-1, dtype=np.int16)
        contrast = per_glyph[:, :, 0] - per_glyph[:, :, 1]
        evidence = contrast.min(2) + contrast.sum(2) / 3
        strength = np.maximum(strength, evidence.max(1))
    return [boxes[i] for i in np.argsort(-strength) if strength[i] >= 4]


def _caption_near(rgb: np.ndarray, x: int, y: int, w: int, h: int) -> bool:
    # 回 supplies rectangular contours of several sizes inside the same glyph.
    # Sample their ink and search the adjacent glyphs in that color. This also
    # works for dark or chromatic subtitles over the variable score artwork.
    sx, sy = max(0, x - round(w * 0.54)), max(0, y - round(h * 0.60))
    neighborhood = rgb[sy:y + round(h * 1.66), sx:x + round(w * 4.64)]
    for center in _ink_colors(rgb, (x, y, w, h), 3):
        mask = cv2.inRange(neighborhood, tuple((center - 32).tolist()),
                          tuple((center + 32).tolist()))
        for ratio in (0.98, 1.09, 1.24, 1.44, 1.62, 1.85, 2.10):
            height = round(h * ratio)
            if height > mask.shape[0] or height * 3 > mask.shape[1]:
                continue
            word = _caption_at_height(height)
            scores = cv2.matchTemplate(mask, word, cv2.TM_CCOEFF_NORMED)
            _, peak, _, (left, top) = cv2.minMaxLoc(scores)
            if peak >= 0.49:
                observed = mask[top:top + height, left:left + 3 * height]
                # The live review link already spells 回放. Require ink for
                # each glyph, especially 中, at the SAME alignment and scale.
                if all(cv2.matchTemplate(observed[:, i:i + height], word[:, i:i + height],
                                         cv2.TM_CCOEFF_NORMED)[0, 0] > 0.30
                       for i in (0, height, 2 * height)):
                    return True
    return False


def _replay_caption(rgb: np.ndarray) -> bool:
    squares = set()
    for channel in (rgb[:, :, 0], rgb[:, :, 2]):
        contours, _ = cv2.findContours(cv2.Canny(channel, 28, 75), cv2.RETR_LIST,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if (8 <= w <= 86 and 9 <= h <= 90 and 0.72 < w / h < 1.2
                    and cv2.contourArea(contour) > 0.70 * (w - 1) * (h - 1)):
                squares.add((x, y, w, h))
    return any(_caption_near(rgb, *box) for box in _word_candidates(rgb, squares))


def _settlement_chars_ok(
    gray: np.ndarray, *, cursor_box: Box | None = None
) -> tuple[bool, str]:
    failed = [char for char in ("换", "桌", "再", "来", "一", "局") if not _matches(gray, char, 0.83)]
    if not failed:
        return True, ""
    if (
        cursor_box is not None
        and len(failed) == 1
        and _boxes_overlap(_templates()[failed[0]].box, cursor_box)
    ):
        return True, ""
    return False, ",".join(failed)


def _settlement(
    gray: np.ndarray,
    rgb: np.ndarray,
    source: Box,
    *,
    require_clock: bool = True,
    cursor_box: Box | None = None,
) -> Scene | None:
    # A larger OBS canvas may itself contain a previously reduced game window.
    # The two small header labels can be blurred even on a large input frame.
    review = _matches(gray, "review") or _matches(gray, "review", small_print=True)
    replay = _matches(gray, "replay_link") or _matches(gray, "replay_link", small_print=True)
    if not (review or replay):
        return None
    unavailable = Scene("other", reason="settlement_unverified")
    if not (review and replay):
        return unavailable
    # The last character of each public finishing-rank label is 游 regardless
    # of which team won. Nicknames, avatars, balances and scores are excluded.
    ranks = sum(_matches(gray, "rank_suffix", 0.74, dx=24, dy=7, at_y=y)
                for y in (184, 270, 355, 440))
    if ranks < 3 or not (
        _appearance(rgb, "again_face", cursor_box=cursor_box)
        and _appearance(rgb, "switch_face", cursor_box=cursor_box)
    ):
        return unavailable
    for y in (163, 247, 332, 417):
        row = rgb[y:y + 67:3, 624:811:3]
        if ((row.min(2) > 163) & (np.ptp(row, axis=2) < 72)).mean() < 0.64:
            return unavailable
    chars_ok, _ = _settlement_chars_ok(gray, cursor_box=cursor_box)
    if not chars_ok:
        return unavailable
    if require_clock:
        clock = rgb[540:580, 548:606].min(2) > 211
        ys, xs = np.nonzero(clock)
        if not (90 <= len(xs) <= 740 and 10 <= np.ptp(xs) <= 48 and 18 <= np.ptp(ys) <= 37):
            return unavailable
    # An optional native red tooltip reads 看广告可领 followed by a changing
    # amount. Recognize the printed prefix before allowing its closed outline.
    edge = rgb[493:511, 826:834].astype(np.int16)
    red_hint = ((edge[:, :, 0] - edge[:, :, 1] > 77) & (edge[:, :, 0] > 150)).mean() > 0.68
    verified_ad = red_hint and _matches(gray, "ad_offer", 0.82, dx=6, small_print=True)
    if red_hint and not verified_ad:
        return unavailable
    if _unexpected_panel(rgb, verified_ad):
        return Scene("other", reason="blocking_dialog")
    if _replay_caption(rgb):
        return Scene("other", reason="replay")
    left, top, right, bottom = source
    x, y, r, b = _AGAIN_INTERIOR
    button = (left + round(x * (right - left) / _WIDTH),
              top + round(y * (bottom - top) / _HEIGHT),
              left + round(r * (right - left) / _WIDTH),
              top + round(b * (bottom - top) / _HEIGHT))
    sx, sy, sr, sb = _SWITCH_INTERIOR
    switch_button = (left + round(sx * (right - left) / _WIDTH),
                     top + round(sy * (bottom - top) / _HEIGHT),
                     left + round(sr * (right - left) / _WIDTH),
                     top + round(sb * (bottom - top) / _HEIGHT))
    return Scene("settlement", button=button, reason="verified_again", switch_button=switch_button)


def diagnose_settlement_unverified(
    rgb: np.ndarray,
    *,
    require_clock: bool = False,
    cursor_pos: tuple[int, int] | None = None,
) -> str:
    """Return a short privacy-safe sub-reason code explaining settlement_unverified."""
    box = _content_box(rgb)
    if box is None:
        return "no_box"
    image = cv2.resize(
        _region(rgb, box),
        (_WIDTH, _HEIGHT),
        interpolation=cv2.INTER_AREA if box[2] - box[0] >= _WIDTH else cv2.INTER_LINEAR,
    )
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    cursor_box = _cursor_canvas_box(box, cursor_pos)
    review = _matches(gray, "review") or _matches(gray, "review", small_print=True)
    replay = _matches(gray, "replay_link") or _matches(gray, "replay_link", small_print=True)
    if not (review and replay):
        return f"header(r={int(review)},p={int(replay)})"
    ranks = sum(_matches(gray, "rank_suffix", 0.74, dx=24, dy=7, at_y=y)
                for y in (184, 270, 355, 440))
    if ranks < 3:
        return f"ranks({ranks})"
    if not _appearance(image, "again_face", cursor_box=cursor_box):
        return "again_face"
    if not _appearance(image, "switch_face", cursor_box=cursor_box):
        return "switch_face"
    for idx, y in enumerate((163, 247, 332, 417)):
        row = image[y:y + 67:3, 624:811:3]
        if ((row.min(2) > 163) & (np.ptp(row, axis=2) < 72)).mean() < 0.64:
            return f"row{idx}"
    chars_ok, bad_chars = _settlement_chars_ok(gray, cursor_box=cursor_box)
    if not chars_ok:
        return f"chars({bad_chars})"
    if require_clock:
        clock = image[540:580, 548:606].min(2) > 211
        ys, xs = np.nonzero(clock)
        if not (90 <= len(xs) <= 740 and 10 <= np.ptp(xs) <= 48 and 18 <= np.ptp(ys) <= 37):
            return "clock"
    edge = image[493:511, 826:834].astype(np.int16)
    red_hint = ((edge[:, :, 0] - edge[:, :, 1] > 77) & (edge[:, :, 0] > 150)).mean() > 0.68
    verified_ad = red_hint and _matches(gray, "ad_offer", 0.82, dx=6, small_print=True)
    if red_hint and not verified_ad:
        return "red_hint"
    return "ok"


@lru_cache(maxsize=1)
def _popup_close_template() -> np.ndarray:
    tpl = np.zeros((39, 39), dtype=np.uint8)
    cv2.line(tpl, (7, 7), (31, 31), 255, 5, cv2.LINE_AA)
    cv2.line(tpl, (31, 7), (7, 31), 255, 5, cv2.LINE_AA)
    return tpl


@lru_cache(maxsize=8)
def _popup_close_template_scaled(size: int) -> np.ndarray:
    if size == 39:
        return _popup_close_template()
    tpl = np.zeros((size, size), dtype=np.uint8)
    margin = max(4, round(size * 7 / 39))
    thickness = max(3, round(size * 5 / 39))
    cv2.line(tpl, (margin, margin), (size - 1 - margin, size - 1 - margin), 255, thickness, cv2.LINE_AA)
    cv2.line(tpl, (size - 1 - margin, margin), (margin, size - 1 - margin), 255, thickness, cv2.LINE_AA)
    return tpl


def _find_char_shift(
    gray: np.ndarray,
    key: str,
    threshold: float,
    *,
    dx: int,
    dy: int,
    small_print: bool = False,
) -> tuple[int, int] | None:
    patch = _templates()[key]
    x, y, r, b = patch.box
    sx1, sy1 = max(0, x - dx), max(0, y - dy)
    sx2, sy2 = min(_WIDTH, r + dx), min(_HEIGHT, b + dy)
    area = gray[sy1:sy2, sx1:sx2]
    template = cv2.GaussianBlur(patch.pixels, (5, 5), 0.9) if small_print else patch.pixels
    if area.shape[0] < template.shape[0] or area.shape[1] < template.shape[1]:
        return None
    _, peak, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED))
    if peak < threshold:
        return None
    crop = area[py:py + b - y, px:px + r - x]
    if float(crop.std()) < 0.56 * float(template.std()):
        return None
    return (sx1 + px - x, sy1 + py - y)


def _coherent_button_shift(
    gray: np.ndarray,
    chars: tuple[str, ...],
    *,
    cursor_box: Box | None = None,
    dx: int = 36,
    dy: int = 6,
) -> tuple[int, int] | None:
    hits: list[tuple[int, int]] = []
    missed: list[str] = []
    for ch in chars:
        pos = _find_char_shift(gray, ch, 0.83, dx=dx, dy=dy)
        if pos is not None:
            hits.append(pos)
        else:
            missed.append(ch)
    if len(missed) > 1 or not hits:
        return None
    med_x = int(round(float(np.median([p[0] for p in hits]))))
    med_y = int(round(float(np.median([p[1] for p in hits]))))
    if any(abs(px - med_x) > 3 or abs(py - med_y) > 3 for px, py in hits):
        return None
    if missed:
        if cursor_box is None:
            return None
        bx, by, br, bb = _templates()[missed[0]].box
        shifted = (bx + med_x, by + med_y, br + med_x, bb + med_y)
        if not _boxes_overlap(shifted, cursor_box):
            return None
    return (med_x, med_y)


def _shifted_autoplay_settlement(
    gray: np.ndarray,
    rgb: np.ndarray,
    source: Box,
    *,
    cursor_box: Box | None = None,
) -> Scene | None:
    """Detect newer/primary-room settlement layout where buttons shift ~24-27px outward."""
    review = (
        _find_char_shift(gray, "review", 0.80, dx=40, dy=18) is not None
        or _find_char_shift(gray, "review", 0.80, dx=40, dy=18, small_print=True) is not None
    )
    replay = (
        _find_char_shift(gray, "replay_link", 0.80, dx=40, dy=18) is not None
        or _find_char_shift(gray, "replay_link", 0.80, dx=40, dy=18, small_print=True) is not None
    )
    if not (review and replay):
        return None
    sw_shift = _coherent_button_shift(gray, ("换", "桌"), cursor_box=cursor_box)
    ag_shift = _coherent_button_shift(gray, ("再", "来", "一", "局"), cursor_box=cursor_box)
    if sw_shift is None or ag_shift is None:
        return None
    if not (
        _appearance(rgb, "switch_face", cursor_box=cursor_box, shift=sw_shift)
        and _appearance(rgb, "again_face", cursor_box=cursor_box, shift=ag_shift)
    ):
        return None
    if _replay_caption(rgb):
        return Scene("other", reason="replay")
    left, top, right, bottom = source
    ax, ay, ar, ab = _AGAIN_INTERIOR
    dx_ag, dy_ag = ag_shift
    x, y, r, b = ax + dx_ag, ay + dy_ag, ar + dx_ag, ab + dy_ag
    button = (
        left + round(x * (right - left) / _WIDTH),
        top + round(y * (bottom - top) / _HEIGHT),
        left + round(r * (right - left) / _WIDTH),
        top + round(b * (bottom - top) / _HEIGHT),
    )
    sx0, sy0, sr0, sb0 = _SWITCH_INTERIOR
    dx_sw, dy_sw = sw_shift
    sx, sy, sr, sb = sx0 + dx_sw, sy0 + dy_sw, sr0 + dx_sw, sb0 + dy_sw
    switch_button = (
        left + round(sx * (right - left) / _WIDTH),
        top + round(sy * (bottom - top) / _HEIGHT),
        left + round(sr * (right - left) / _WIDTH),
        top + round(sb * (bottom - top) / _HEIGHT),
    )
    return Scene("settlement", button=button, reason="verified_again", switch_button=switch_button)


def _team_autoplay_settlement(
    gray: np.ndarray,
    rgb: np.ndarray,
    source: Box,
    *,
    cursor_box: Box | None = None,
) -> Scene | None:
    """Detect duo team-play settlement layout ('换对手' left blue pill + '再来一局' right orange pill)."""
    review = (
        _find_char_shift(gray, "review", 0.80, dx=40, dy=18) is not None
        or _find_char_shift(gray, "review", 0.80, dx=40, dy=18, small_print=True) is not None
    )
    replay = (
        _find_char_shift(gray, "replay_link", 0.80, dx=40, dy=18) is not None
        or _find_char_shift(gray, "replay_link", 0.80, dx=40, dy=18, small_print=True) is not None
    )
    if not (review and replay):
        return None
    ag_shift = _coherent_button_shift(gray, ("再", "来", "一", "局"), cursor_box=cursor_box)
    if ag_shift is None:
        return None
    if not _appearance(rgb, "again_face", cursor_box=cursor_box, shift=ag_shift):
        return None
    huan_shift = _find_char_shift(gray, "换", 0.83, dx=52, dy=8)
    if huan_shift is None:
        return None
    dx_huan, dy_huan = huan_shift
    if not (-52 <= dx_huan <= -20 and abs(dy_huan - ag_shift[1]) <= 6):
        return None
    pill_dx = dx_huan + 40
    pill_dy = dy_huan
    sx0, sy0, sr0, sb0 = _TEAM_SWITCH_INTERIOR
    sx, sy, sr, sb = sx0 + pill_dx, sy0 + pill_dy, sr0 + pill_dx, sb0 + pill_dy
    ax, ay, ar, ab = _AGAIN_INTERIOR
    dx_ag, dy_ag = ag_shift
    x, y, r, b = ax + dx_ag, ay + dy_ag, ar + dx_ag, ab + dy_ag
    if sx < 0 or sy < 0 or sr > _WIDTH or sb > _HEIGHT or sr >= x - 20:
        return None
    pill = rgb[sy:sb, sx:sr].astype(np.int16)
    keep = np.ones((sb - sy, sr - sx), dtype=bool)
    if cursor_box is not None:
        ix1, iy1 = max(sx, cursor_box[0]), max(sy, cursor_box[1])
        ix2, iy2 = min(sr, cursor_box[2]), min(sb, cursor_box[3])
        if ix2 > ix1 and iy2 > iy1:
            keep[iy1 - sy:iy2 - sy, ix1 - sx:ix2 - sx] = False
            if keep.mean() < 0.65:
                keep[:] = True
    pr, pg, pb = pill[:, :, 0][keep], pill[:, :, 1][keep], pill[:, :, 2][keep]
    blue_ratio = float(((pb > 170) & (pg > 110) & (pb - pr > 40)).mean())
    ink_ratio = float(((pr < 85) & (pg < 120) & (pb > 70)).mean())
    orange_ratio = float(((pr > 180) & (pr - pb > 60)).mean())
    if not (blue_ratio >= 0.55 and 0.06 <= ink_ratio <= 0.38 and orange_ratio < 0.02):
        return None
    if _replay_caption(rgb):
        return Scene("other", reason="replay")
    left, top, right, bottom = source
    button = (
        left + round(x * (right - left) / _WIDTH),
        top + round(y * (bottom - top) / _HEIGHT),
        left + round(r * (right - left) / _WIDTH),
        top + round(b * (bottom - top) / _HEIGHT),
    )
    switch_button = (
        left + round(sx * (right - left) / _WIDTH),
        top + round(sy * (bottom - top) / _HEIGHT),
        left + round(sr * (right - left) / _WIDTH),
        top + round(sb * (bottom - top) / _HEIGHT),
    )
    return Scene(
        "settlement",
        button=button,
        reason="verified_team_settlement",
        switch_button=switch_button,
    )


@dataclass(frozen=True, slots=True)
class _ModalCloseSpec:
    """Declarative specification for an authorized dismissible post-settlement modal."""

    reason: str
    min_dimmed_hits: int
    cta_box: Box
    cta_mode: str  # "blue_or_gold", "gold", or "vivid"
    min_cta_ratio: float
    close_roi: Box
    min_close_peak: float
    require_contrast: bool = False
    min_strong_header_peak: float | None = None
    close_scales: tuple[int, ...] = (39,)
    allow_corner_scrim: bool = False


_DIMMED_SETTLEMENT_ANCHORS: tuple[tuple[str, float, int, int], ...] = (
    ("review", 0.72, 40, 18),
    ("replay_link", 0.72, 40, 18),
    ("换", 0.74, 36, 8),
    ("桌", 0.74, 36, 8),
    ("再", 0.74, 36, 8),
    ("来", 0.74, 36, 8),
    ("一", 0.74, 36, 8),
    ("局", 0.74, 36, 8),
)

_AD_POPUP_SPEC = _ModalCloseSpec(
    reason="settlement_ad_popup",
    min_dimmed_hits=6,
    cta_box=(435, 455, 715, 530),
    cta_mode="blue_or_gold",
    min_cta_ratio=0.20,
    close_roi=(760, 80, 920, 200),
    min_close_peak=0.78,
    require_contrast=False,
)

_PROMO_POPUP_SPEC = _ModalCloseSpec(
    reason="settlement_promo_popup",
    min_dimmed_hits=2,
    cta_box=(320, 440, 830, 605),
    cta_mode="vivid",
    min_cta_ratio=0.15,
    close_roi=(740, 55, 1148, 245),
    min_close_peak=0.80,
    require_contrast=True,
    min_strong_header_peak=0.80,
    close_scales=(39, 31, 47),
    allow_corner_scrim=True,
)


def _match_popup_close_x(
    gray: np.ndarray, rgb: np.ndarray, spec: _ModalCloseSpec
) -> tuple[int, int, int, int] | None:
    """Locate a crisp isolated white × strictly inside ``spec.close_roi``."""
    rx1, ry1, rx2, ry2 = spec.close_roi
    band = gray[ry1:ry2, rx1:rx2]
    for size in spec.close_scales:
        if band.shape[0] < size or band.shape[1] < size:
            continue
        tpl = _popup_close_template_scaled(size)
        _, peak, _, (px, py) = cv2.minMaxLoc(
            cv2.matchTemplate(band, tpl, cv2.TM_CCOEFF_NORMED)
        )
        min_peak = spec.min_close_peak if size == 39 else max(spec.min_close_peak + 0.04, 0.84)
        if peak < min_peak:
            continue
        crop = band[py:py + size, px:px + size]
        if float(crop.std()) < 55.0 or int(crop.max()) < 220:
            continue
        if spec.require_contrast:
            fg_mask = tpl > 200
            fg_mean = float(crop[fg_mask].mean())
            bg_mean = float(crop[tpl == 0].mean())
            if fg_mean < 180.0 or bg_mean > 95.0 or (fg_mean - bg_mean) < 110.0:
                continue
            rgb_crop = rgb[ry1 + py:ry1 + py + size, rx1 + px:rx1 + px + size]
            fg_rgb = rgb_crop[fg_mask].astype(np.int16)
            fg_chroma = float((fg_rgb.max(axis=1) - fg_rgb.min(axis=1)).mean())
            if fg_chroma > 55.0:
                continue
        inset = max(3, round(size * 4 / 39))
        return (rx1 + px + inset, ry1 + py + inset, rx1 + px + size - inset, ry1 + py + size - inset)
    return None


def _detect_dismissible_modal(
    gray: np.ndarray, rgb: np.ndarray, source: Box, spec: _ModalCloseSpec
) -> Scene | None:
    """Locate the isolated top-right white × for a verified post-settlement modal spec.

    Never clicks any ad/reward/purchase/recharge CTA: verifies full-screen dark scrim,
    rejects pale system prompts and reward banners, verifies dimmed live settlement
    anchors behind the scrim, expected bottom CTA signature, and an isolated crisp
    white × strictly inside ``spec.close_roi``.
    """
    small = cv2.resize(rgb, (72, 40), interpolation=cv2.INTER_AREA).astype(np.int16)
    sr, sg, sb = small.transpose(2, 0, 1)
    dark = small.max(2) < 120
    side_dark = min(float(dark[3:30, :7].mean()), float(dark[3:30, -7:].mean()))
    top_dark = min(float(dark[:4, :13].mean()), float(dark[:4, -13:].mean()))
    bot_dark = min(float(dark[33:39, :10].mean()), float(dark[33:39, -10:].mean()))
    if spec.allow_corner_scrim:
        if top_dark < 0.72 or max(side_dark, bot_dark) < 0.72:
            return None
    else:
        if side_dark < 0.72:
            return None
        if spec.require_contrast and top_dark < 0.72:
            return None
    # Hard safety veto: never dismiss pale system prompts (exit/room-limit/bean-shortage/payment),
    # neutral-white payment/QR dialog cards, or full-width pale reward banners, even if a white ×
    # were painted near the corner.
    pale = (sb > 187) & (sg > 157) & (sr > 137) & (sb >= sr)
    if float(pale[10:24, 15:56].mean()) > 0.45:
        return None
    smx = np.maximum(np.maximum(sr, sg), sb)
    smn = np.minimum(np.minimum(sr, sg), sb)
    if float(((smn > 215) & ((smx - smn) < 25))[10:28, 18:54].mean()) > 0.50:
        return None
    dimmed_hits = 0
    strong_header_peak = 0.0
    for key, thr, dx, dy in _DIMMED_SETTLEMENT_ANCHORS:
        patch = _templates()[key]
        x, y, r, b = patch.box
        area = gray[max(0, y - dy):min(_HEIGHT, b + dy), max(0, x - dx):min(_WIDTH, r + dx)]
        _, peak, _, _ = cv2.minMaxLoc(cv2.matchTemplate(area, patch.pixels, cv2.TM_CCOEFF_NORMED))
        if key in ("review", "replay_link") and float(peak) > strong_header_peak:
            strong_header_peak = float(peak)
        if peak >= thr:
            dimmed_hits += 1
    header_override = (
        spec.min_strong_header_peak is not None
        and strong_header_peak >= spec.min_strong_header_peak
    )
    if dimmed_hits < spec.min_dimmed_hits and not header_override:
        return None
    cx1, cy1, cx2, cy2 = spec.cta_box
    cta = rgb[cy1:cy2, cx1:cx2].astype(np.int16)
    if spec.cta_mode == "vivid":
        cmx = cta.max(axis=2)
        cmn = cta.min(axis=2)
        cta_ratio = float(((cmx >= 150) & ((cmx - cmn) >= 45)).mean())
    else:
        cr, cg, cb = cta.transpose(2, 0, 1)
        if spec.cta_mode == "blue_or_gold":
            blue = (cb > 165) & (cg > 100) & (cb - cr > 22)
            gold = (cr > 175) & (cg > 95) & (cr - cb > 60)
            cta_ratio = max(float(blue.mean()), float(gold.mean()))
        else:
            gold = (cr > 180) & (cg > 120) & (cr - cb > 75)
            cta_ratio = float(gold.mean())
    if cta_ratio < spec.min_cta_ratio:
        return None
    matched = _match_popup_close_x(gray, rgb, spec)
    if matched is None:
        return None
    nx1, ny1, nx2, ny2 = matched
    left, top, right, bottom = source
    close_box = (
        left + round(nx1 * (right - left) / _WIDTH),
        top + round(ny1 * (bottom - top) / _HEIGHT),
        left + round(nx2 * (right - left) / _WIDTH),
        top + round(ny2 * (bottom - top) / _HEIGHT),
    )
    return Scene("other", button=close_box, reason=spec.reason)


def _settlement_ad_popup_close(
    gray: np.ndarray, rgb: np.ndarray, source: Box
) -> Scene | None:
    """Locate the isolated white × close button on Tencent's post-settlement ad modal."""
    return _detect_dismissible_modal(gray, rgb, source, _AD_POPUP_SPEC)


def _settlement_promo_popup_close(
    gray: np.ndarray, rgb: np.ndarray, source: Box
) -> Scene | None:
    """Locate the isolated top-right white × on post-settlement bean-recharge promo modals."""
    return _detect_dismissible_modal(gray, rgb, source, _PROMO_POPUP_SPEC)


def _blocked(rgb: np.ndarray) -> bool:
    # The client's modal dims the entire surrounding surface. A normal deal,
    # an animated play and cards obscuring the central plate keep the felt lit.
    small = cv2.resize(rgb, (72, 40), interpolation=cv2.INTER_AREA).astype(np.int16)
    r, g, b = small.transpose(2, 0, 1)
    dark = small.max(2) < 120
    pale = (b > 187) & (g > 157) & (r > 137) & (b >= r)
    gold = (r > 184) & (g > 93) & (r - b > 72)
    blue = (b > 184) & (g > 108) & (b - r > 32)
    # Full-width pale reward banner ("恭喜获得 ... 确认") covers left/right edges while
    # dimming both the top and bottom settlement strips. Always fail closed.
    top_dark = dark[:4, :13].mean() > 0.80 and dark[:4, -13:].mean() > 0.80
    bot_dark = dark[33:39, :10].mean() > 0.80 and dark[33:39, -10:].mean() > 0.80
    reward_banner = (
        pale[12:28, 6:66].mean() > 0.80
        and gold[30:36, 25:48].mean() > 0.25
        and top_dark
        and bot_dark
    )
    if reward_banner:
        return True
    # Wide promotional recharge overlays (including red/orange CTAs such as "转运锦鲤 · 6元购买")
    # may extend artwork into the left/right edges while still dimming top & bottom strips.
    warm_cta = (r > 175) & (r - b > 60)
    wide_promo_modal = (
        warm_cta[30:36, 23:49].mean() > 0.45
        and top_dark
        and bot_dark
    )
    if wide_promo_modal:
        return True
    if min(dark[3:30, :7].mean(), dark[3:30, -7:].mean()) < 0.69:
        return False
    prompt = (pale[10:24, 15:56].mean() > 0.70 and blue[25:29, 22:34].mean() > 0.41
              and gold[25:29, 38:49].mean() > 0.41)
    reward = (gold[10:26, 20:53].mean() > 0.35 and gold[30:36, 25:48].mean() > 0.32
              and dark[:4, :13].mean() > 0.82 and dark[:4, -13:].mean() > 0.82)
    promo_modal = (gold[30:36, 23:49].mean() > 0.45
                   and dark[:4, :13].mean() > 0.80 and dark[:4, -13:].mean() > 0.80)
    return bool(prompt or reward or promo_modal)


def _felt(rgb: np.ndarray) -> bool:
    """Detect a uniform mid-dark game table felt surface regardless of VIP skin color."""
    sample = rgb[80:405:8, 105:1047:8]
    s16 = sample.astype(np.int16)
    hi = s16.max(2)
    valid = (hi >= 48) & (hi <= 175)
    if float(valid.mean()) < 0.44:
        return False
    pts = sample[valid]
    bins = pts.astype(np.uint16) >> 4
    idx = (bins[:, 0] << 8) | (bins[:, 1] << 4) | bins[:, 2]
    top_bin = int(np.bincount(idx, minlength=4096).argmax())
    dom = np.median(pts[idx == top_bin], axis=0).astype(np.int16)
    near = valid & (np.max(np.abs(s16 - dom), axis=2) <= 32)
    return bool(float(near.mean()) >= 0.44)


def _plate(gray: np.ndarray) -> tuple[str, int | None]:
    # Check the changing name character and leading digit individually. The
    # surrounding shared text must not outvote a different venue or score.
    if not _matches(gray, "base_label"):
        return "", None
    for record, name, score in (("middle", "经典中级场", 4000), ("entry", "经典初级场", 1000)):
        if (all(_matches(gray, f"{record}_{part}", 0.83)
                for part in ("name", "level", "first_digit")) and _score(gray, record)):
            return name, score
    return "", None


def _score(gray: np.ndarray, record: str) -> bool:
    patch = _templates()[f"{record}_score"]
    x, y, r, b = patch.box
    area = gray[y - 3:b + 3, x - 3:r + 3]
    _, score, _, (dx, dy) = cv2.minMaxLoc(
        cv2.matchTemplate(area, patch.pixels, cv2.TM_CCOEFF_NORMED))
    if score < 0.83:
        return False
    read = area[dy:dy + b - y, dx:dx + r - x]
    if _enclosed_spaces(read) != (4 if record == "middle" else 3):
        return False

    def dark_ink(a):
        low, high = np.percentile(a, (7, 82))
        return np.clip((high - a) / max(9.0, high - low), 0, 1).astype(np.float32)

    difference = np.abs(dark_ink(read) - dark_ink(patch.pixels))
    return bool(cv2.boxFilter(difference, -1, (4, 4)).max() < 0.50)


def _enclosed_spaces(gray: np.ndarray) -> int:
    # One extra short stroke can change 600 to 800, or 4000 to 4008,
    # while preserving almost the entire bitmap and its correlation.
    enlarged = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    low, high = np.percentile(enlarged, (6, 83))
    ink = np.pad((enlarged < (low + high) / 2).astype(np.uint8), 1)
    _, _, components, _ = cv2.connectedComponentsWithStats(1 - ink, connectivity=4)
    areas = components[1:, cv2.CC_STAT_AREA]
    return int(np.count_nonzero((areas >= 9) & (areas <= 400)))


def _amount(rgb: np.ndarray, gray: np.ndarray, key: str) -> bool:
    # The complete amount slot includes space on BOTH sides. Extra digits and
    # a changed unit must invalidate the reading even if "600" is a substring.
    patch = _templates()[key]
    holes = {"100": 2, "600": 3}.get(key)
    if holes is not None and _enclosed_spaces(_region(gray, patch.box)) != holes:
        return False
    slot = _region(rgb, patch.box).astype(np.int16)
    ink = np.clip((slot[:, :, 0] - slot[:, :, 1] - 24) * 4, 0, 255).astype(np.uint8)
    # OBS chroma is subsampled separately from glyph luminance. Compare color
    # at its effective resolution and independently test the printed digits.
    if not all(_matches(gray, f"{key}_{part}", 0.83) for part in ("first", "tail")):
        return False
    ink = cv2.GaussianBlur(ink, (5, 5), 0.85)
    expected = cv2.GaussianBlur(patch.pixels, (5, 5), 0.85)
    offsets = cv2.copyMakeBorder(ink, 2, 2, 2, 2, cv2.BORDER_CONSTANT)
    result = cv2.matchTemplate(offsets, expected, cv2.TM_CCORR_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(result)
    if score < 0.94:
        return False
    aligned = offsets[y:y + ink.shape[0], x:x + ink.shape[1]].astype(np.float32) / 255
    reference = expected.astype(np.float32) / 255
    # Bound local extra/missing ink as well as whole-token similarity. This
    # catches a changed single digit or a stroke joining a 6 into an 8.
    difference = np.abs(aligned - reference)
    local = cv2.boxFilter(difference, -1, (4, 4), normalize=True)
    return bool(difference.sum() < reference.sum() * 0.31 and local.max() < 0.46)


def _room(rgb: np.ndarray, gray: np.ndarray, name: str, score: int | None) -> Scene:
    labels = ("ticket_label", "cap_label", "ticket_unit", "cap_unit")
    if score is not None and all(_matches(gray, k, 0.85) for k in labels):
        for room, ticket, cap_wan in (("经典中级场", 600, 7), ("经典初级场", 100, 2)):
            if (name == room and _amount(rgb, gray, str(ticket))
                    and _amount(rgb, gray, f"{cap_wan}万")):
                return Scene("room", venue=Venue(name, ticket, cap_wan * 10_000, score),
                             room_name=name, base_score=score, reason="verified_terms")
    return Scene("other", reason="venue_terms_unverified")


def detect_teammate_captain_badge(rgb: np.ndarray) -> str:
    """Classify the top-center teammate avatar's vertical orange '队长' ribbon on a live table frame.

    Returns:
      - ``"teammate_captain"`` when the live green felt is visible and the top-center
        teammate avatar top-left corner strongly matches the pure ``队长`` ribbon template.
      - ``"teammate_not_captain"`` when the live green felt AND top-center ``队友`` anchor
        are confirmed unoccluded, and the captain ribbon ROI clearly does not match.
      - ``"unknown"`` on non-table/dimmed/occluded/ambiguous frames.
    """
    box = _content_box(rgb)
    if box is None:
        return "unknown"
    image = cv2.resize(
        _region(rgb, box),
        (_WIDTH, _HEIGHT),
        interpolation=cv2.INTER_AREA if box[2] - box[0] >= _WIDTH else cv2.INTER_LINEAR,
    )
    if _blocked(image) or not _felt(image):
        return "unknown"
    patch = _templates().get("captain_badge")
    if patch is None or patch.pixels.ndim != 3 or patch.pixels.shape[2] != 3:
        return "unknown"
    tpl_rgb = patch.pixels
    tpl_gray = cv2.cvtColor(tpl_rgb, cv2.COLOR_RGB2GRAY)
    h, w = tpl_gray.shape[:2]
    x1, y1, x2, y2 = patch.box
    sx1, sy1 = max(0, x1 - 6), max(0, y1 - 6)
    sx2, sy2 = min(_WIDTH, x2 + 6), min(_HEIGHT, y2 + 6)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    area = gray[sy1:sy2, sx1:sx2]
    if area.shape[0] < h or area.shape[1] < w:
        return "unknown"
    _, peak, _, (px, py) = cv2.minMaxLoc(
        cv2.matchTemplate(area, tpl_gray, cv2.TM_CCOEFF_NORMED)
    )
    crop = image[sy1 + py : sy1 + py + h, sx1 + px : sx1 + px + w].astype(np.int16)
    mad = float(np.abs(crop - tpl_rgb.astype(np.int16)).mean())
    orange_ratio = float(
        (
            (crop[:, :, 0] > 180)
            & (crop[:, :, 1] > 95)
            & (crop[:, :, 1] < 215)
            & (crop[:, :, 2] < 95)
        ).mean()
    )
    white_ratio = float(
        (
            (crop[:, :, 0] > 205)
            & (crop[:, :, 1] > 195)
            & (crop[:, :, 2] > 165)
        ).mean()
    )
    if peak >= 0.85 and mad <= 22.0 and orange_ratio >= 0.30 and white_ratio >= 0.14:
        return "teammate_captain"
    teammate_visible = _matches(gray, "teammate", 0.72) or (
        _find_char_shift(gray, "teammate", 0.72, dx=14, dy=16) is not None
    )
    if teammate_visible and peak < 0.72 and mad >= 26.0 and orange_ratio < 0.15:
        return "teammate_not_captain"
    return "unknown"


class RematchDetector:
    """Read the visible controls without carrying authorization or previous-frame state."""

    def detect_teammate_captain(self, rgb: np.ndarray) -> str:
        """Return 'teammate_captain', 'teammate_not_captain', or 'unknown' for a live table frame."""
        return detect_teammate_captain_badge(rgb)

    def detect(self, rgb: np.ndarray) -> Scene:
        return self._detect(rgb, require_clock=True, allow_ad_popup_close=False)

    def detect_for_autoplay(
        self, rgb: np.ndarray, *, cursor_pos: tuple[int, int] | None = None
    ) -> Scene:
        """Detect live settlement controls for protocol-confirmed auto-play rematch."""
        return self._detect(
            rgb,
            require_clock=False,
            allow_ad_popup_close=True,
            cursor_pos=cursor_pos,
        )

    def _detect(
        self,
        rgb: np.ndarray,
        *,
        require_clock: bool,
        allow_ad_popup_close: bool,
        cursor_pos: tuple[int, int] | None = None,
    ) -> Scene:
        box = _content_box(rgb)
        if box is None:
            return _INSUFFICIENT
        image = cv2.resize(_region(rgb, box), (_WIDTH, _HEIGHT),
                           interpolation=cv2.INTER_AREA if box[2] - box[0] >= _WIDTH
                           else cv2.INTER_LINEAR)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if _blocked(image):
            if allow_ad_popup_close:
                popup = _settlement_ad_popup_close(gray, image, box)
                if popup is not None:
                    return popup
                promo = _settlement_promo_popup_close(gray, image, box)
                if promo is not None:
                    return promo
            return Scene("other", reason="blocking_dialog")
        if _felt(image):
            name, score = _plate(gray)
            if _matches(gray, "start"):
                return _room(image, gray, name, score)
            if _matches(gray, "invite") and _matches(gray, "ticket_label"):
                # Quick start can show the plaque for only two frames before
                # dealing. Incomplete transition pixels supply no hard exit.
                room = _room(image, gray, name, score)
                return room if room.venue else _INSUFFICIENT
            if _matches(gray, "teammate", 0.72):
                return Scene("playing", room_name=name, base_score=score,
                             reason="venue_visible" if name else "table_visible")
            if _find_char_shift(gray, "teammate", 0.76, dx=10, dy=14) is not None:
                wait_reason = (
                    "team_waiting_ready"
                    if (_matches(gray, "ticket_label", 0.80) and _matches(gray, "cap_label", 0.80))
                    else ("venue_visible" if name else "table_visible")
                )
                return Scene("playing", room_name=name, base_score=score, reason=wait_reason)
        if _matches(gray, "share_replay") and _matches(gray, "go_match"):
            return Scene("other", reason="replay")
        cursor_box = _cursor_canvas_box(box, cursor_pos) if allow_ad_popup_close else None
        result = _settlement(
            gray, image, box, require_clock=require_clock, cursor_box=cursor_box
        )
        if result is not None:
            if allow_ad_popup_close and result.kind != "settlement":
                popup = _settlement_ad_popup_close(gray, image, box)
                if popup is not None:
                    return popup
                promo = _settlement_promo_popup_close(gray, image, box)
                if promo is not None:
                    return promo
                shifted = _shifted_autoplay_settlement(gray, image, box, cursor_box=cursor_box)
                if shifted is not None:
                    return shifted
                team = _team_autoplay_settlement(gray, image, box, cursor_box=cursor_box)
                if team is not None:
                    return team
            return result
        if allow_ad_popup_close:
            popup = _settlement_ad_popup_close(gray, image, box)
            if popup is not None:
                return popup
            promo = _settlement_promo_popup_close(gray, image, box)
            if promo is not None:
                return promo
            shifted = _shifted_autoplay_settlement(gray, image, box, cursor_box=cursor_box)
            if shifted is not None:
                return shifted
            team = _team_autoplay_settlement(gray, image, box, cursor_box=cursor_box)
            if team is not None:
                return team
        if _matches(gray, "classic_tile") and _matches(gray, "quick_start"):
            return Scene("other", reason="lobby")
        return _INSUFFICIENT
