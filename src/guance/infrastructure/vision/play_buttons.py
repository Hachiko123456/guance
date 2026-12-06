"""Detect in-game action buttons (出牌 / 不出 / 要不起 / 加倍x2 / 不加倍) from one full RGB window frame."""
from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
import json
import zlib

import cv2
import numpy as np

from guance.ports.vision import ActionButtons, Box
from .hand import HEIGHT, WIDTH, normalize_table

_RESOURCE = "play_button_templates.json"
_BAND_X1, _BAND_X2 = 150, 735
_BAND_Y1, _BAND_Y2 = 154, 216
_PILL_PAD_X = 28
_DOUBLE_PILL_PAD_X = 20
_CANT_BEAT_PILL_PAD_X = 20
_PILL_PAD_Y = 7
_MATCH_BLUR_KERNEL = (3, 3)
_MATCH_BLUR_SIGMA = 0.7
_DEFAULT_MATCH_THRESHOLD = 0.78

# Four-layer anti-misclick firewall separating left-side 加倍x2 from center 超级加倍x4.
# Empirical 861x484 measurements on live OBS frames:
#   加倍x2:     hit_x=188..282, gap_to_no_double=300..340px, left_margin_white=0.000
#   超级加倍x4: hit_x=378..492, gap_to_no_double=116..124px, left_margin_white=0.126..0.195
_DOUBLE_LEFT_BAND_X2 = 325
_DOUBLE_HIT_X1_MIN = 160
_DOUBLE_HIT_X1_MAX = 230
_DOUBLE_HIT_X2_MAX = 308
_DOUBLE_TO_NO_DOUBLE_MIN_GAP = 240
_DOUBLE_LEFT_MARGIN_X_START = 18
_DOUBLE_LEFT_MARGIN_X_END = 4
_DOUBLE_LEFT_MARGIN_MAX_WHITE_RATIO = 0.04


@dataclass(frozen=True, slots=True)
class _ButtonSpec:
    key: str
    threshold: float
    pad_x: int
    valid_fills: tuple[str, ...]


_BUTTON_SPECS: dict[str, _ButtonSpec] = {
    "play": _ButtonSpec("play", _DEFAULT_MATCH_THRESHOLD, _PILL_PAD_X, ("orange", "grey")),
    "hint": _ButtonSpec("hint", _DEFAULT_MATCH_THRESHOLD, _PILL_PAD_X, ("blue",)),
    "pass": _ButtonSpec("pass", _DEFAULT_MATCH_THRESHOLD, _PILL_PAD_X, ("blue",)),
    "cant_beat": _ButtonSpec("cant_beat", _DEFAULT_MATCH_THRESHOLD, _CANT_BEAT_PILL_PAD_X, ("blue",)),
    "double": _ButtonSpec("double", _DEFAULT_MATCH_THRESHOLD, _DOUBLE_PILL_PAD_X, ("orange", "grey")),
    "no_double": _ButtonSpec("no_double", _DEFAULT_MATCH_THRESHOLD, _DOUBLE_PILL_PAD_X, ("blue",)),
}


@lru_cache(maxsize=1)
def _templates() -> dict[str, np.ndarray]:
    raw = json.loads(files(__package__).joinpath(_RESOURCE).read_text(encoding="utf-8"))
    result: dict[str, np.ndarray] = {}
    for name, entry in raw["glyphs"].items():
        buf = zlib.decompress(base64.b64decode(entry["data"]))
        result[name] = np.frombuffer(buf, np.uint8).reshape(entry["shape"])
    return result


@lru_cache(maxsize=1)
def _smoothed_template_variants() -> dict[str, tuple[tuple[np.ndarray, float], ...]]:
    """Pre-smooth template variants to remove subpixel aliasing across window scales/rooms."""
    variants: dict[str, tuple[tuple[np.ndarray, float], ...]] = {}
    for name, raw_tpl in _templates().items():
        smooth = cv2.GaussianBlur(raw_tpl, _MATCH_BLUR_KERNEL, _MATCH_BLUR_SIGMA)
        variants[name] = ((smooth, float(smooth.std())),)
    return variants


def _prepare_band(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb[_BAND_Y1:_BAND_Y2, _BAND_X1:_BAND_X2], cv2.COLOR_RGB2GRAY)
    return cv2.GaussianBlur(gray, _MATCH_BLUR_KERNEL, _MATCH_BLUR_SIGMA)


def _best_glyph_match(
    gray_band: np.ndarray, key: str
) -> tuple[int, int, int, int, float] | None:
    variants = _smoothed_template_variants().get(key)
    if not variants:
        return None
    best: tuple[int, int, int, int, float] | None = None
    for template, tpl_std in variants:
        th, tw = template.shape[:2]
        if gray_band.shape[0] < th or gray_band.shape[1] < tw:
            continue
        scores = cv2.matchTemplate(gray_band, template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (px, py) = cv2.minMaxLoc(scores)
        crop = gray_band[py:py + th, px:px + tw]
        if float(crop.std()) < 0.55 * tpl_std:
            continue
        hit = (_BAND_X1 + px, _BAND_Y1 + py, _BAND_X1 + px + tw, _BAND_Y1 + py + th, float(peak))
        if best is None or hit[4] > best[4]:
            best = hit
    return best


def _match_glyph(
    gray_band: np.ndarray, key: str, *, threshold: float | None = None
) -> tuple[int, int, int, int, float] | None:
    spec = _BUTTON_SPECS.get(key)
    min_score = (
        threshold
        if threshold is not None
        else (spec.threshold if spec is not None else _DEFAULT_MATCH_THRESHOLD)
    )
    hit = _best_glyph_match(gray_band, key)
    if hit is None or hit[4] < min_score:
        return None
    return hit


def _match_button(
    rgb: np.ndarray, gray_band: np.ndarray, key: str
) -> tuple[tuple[int, int, int, int, float], Box, str] | None:
    spec = _BUTTON_SPECS[key]
    hit = _match_glyph(gray_band, key, threshold=spec.threshold)
    if hit is None:
        return None
    pill = _pill_box(hit[:4], pad_x=spec.pad_x)
    fill = _pill_fill_kind(rgb, pill)
    if fill not in spec.valid_fills:
        return None
    return hit, pill, fill


def measure_button_scores(frame: np.ndarray) -> dict[str, tuple[float, str]]:
    """Read-only diagnostic scores {button_key: (peak_score, pill_fill)} for margin audits."""
    window = normalize_table(frame, interpolation=cv2.INTER_AREA)
    if window is None:
        return {}
    rgb = window.rgb
    gray_band = _prepare_band(rgb)
    out: dict[str, tuple[float, str]] = {}
    for key, spec in _BUTTON_SPECS.items():
        hit = _best_glyph_match(gray_band, key)
        if hit is None:
            out[key] = (0.0, "other")
            continue
        pill = _pill_box(hit[:4], pad_x=spec.pad_x)
        out[key] = (hit[4], _pill_fill_kind(rgb, pill))
    return out


def _pill_box(glyph: tuple[int, int, int, int], *, pad_x: int = _PILL_PAD_X) -> Box:
    gl, gt, gr, gb = glyph
    return (
        max(0, gl - pad_x),
        max(0, gt - _PILL_PAD_Y),
        min(WIDTH, gr + pad_x),
        min(HEIGHT, gb + _PILL_PAD_Y),
    )


def _pill_fill_kind(rgb: np.ndarray, pill: Box) -> str:
    """Classify the pill fill around the glyph strokes: 'orange', 'blue', 'grey', or 'other'."""
    l, t, r, b = pill
    patch = rgb[t:b, l:r].astype(np.int16)
    if patch.size == 0:
        return "other"
    pr, pg, pb = patch.transpose(2, 0, 1)
    # Exclude white text strokes and green felt so pill classification is crisp.
    not_white = ~((pr > 225) & (pg > 225) & (pb > 225))
    orange = not_white & (pr > 185) & (pg > 95) & (pr - pb > 65)
    blue = not_white & (pb > 175) & (pg > 110) & (pb - pr > 22)
    grey = (
        not_white
        & (np.abs(pr - pg) < 22)
        & (np.abs(pg - pb) < 22)
        & (pg >= 85)
        & (pg <= 205)
    )
    area = float(patch.shape[0] * patch.shape[1])
    if orange.sum() / area >= 0.24:
        return "orange"
    if blue.sum() / area >= 0.24:
        return "blue"
    if grey.sum() / area >= 0.24:
        return "grey"
    return "other"


def _has_clean_double_left_margin(
    rgb: np.ndarray, hit: tuple[int, int, int, int, float]
) -> bool:
    """Reject prefix glyphs (such as '超级' in '超级加倍x4') directly left of the hit box."""
    hx1, hy1, _hx2, hy2, _score = hit
    x1 = max(0, hx1 - _DOUBLE_LEFT_MARGIN_X_START)
    x2 = max(0, hx1 - _DOUBLE_LEFT_MARGIN_X_END)
    y1 = max(0, hy1 + 3)
    y2 = min(HEIGHT, hy2 - 3)
    if x2 <= x1 or y2 <= y1:
        return False
    patch = rgb[y1:y2, x1:x2].astype(np.int16)
    white = (patch[:, :, 0] > 215) & (patch[:, :, 1] > 215) & (patch[:, :, 2] > 205)
    return float(white.mean()) < _DOUBLE_LEFT_MARGIN_MAX_WHITE_RATIO


def _match_verified_double(
    rgb: np.ndarray,
    gray_band: np.ndarray,
    nd_hit: tuple[int, int, int, int, float],
) -> tuple[Box | None, bool, str]:
    """Verify left-side 加倍x2 through the 4-layer anti-超级加倍 firewall.

    Returns ``(pill_box_or_None, enabled, guard_reason)`` in normalized 861x484 coords.
    Never returns a box inside the center 超级加倍x4 zone or with grey fill.
    """
    left_cols = max(0, _DOUBLE_LEFT_BAND_X2 - _BAND_X1)
    if left_cols <= 0:
        return None, False, "super_double_guard"
    left_band = gray_band[:, :left_cols]
    matched_left = _match_button(rgb, left_band, "double")
    if matched_left is None:
        return None, False, "super_double_guard"
    db_hit, db_pill, db_fill = matched_left
    # Layer 1: strict left-zone horizontal coordinates.
    if not (_DOUBLE_HIT_X1_MIN <= db_hit[0] <= _DOUBLE_HIT_X1_MAX and db_hit[2] <= _DOUBLE_HIT_X2_MAX):
        return None, False, "super_double_guard"
    # Layer 2: anchor separation from right-side blue 不加倍.
    if nd_hit[0] - db_hit[2] < _DOUBLE_TO_NO_DOUBLE_MIN_GAP:
        return None, False, "super_double_guard"
    # Layer 3: clean left pill margin (rejects bright white '超级' prefix strokes).
    if not _has_clean_double_left_margin(rgb, db_hit):
        return None, False, "super_double_guard"
    # Layer 4: orange fill gate (grey means disabled / insufficient beans).
    if db_fill != "orange":
        return None, False, "double_disabled_grey"
    return db_pill, True, ""


class PlayButtonDetector:
    """Locate visible in-game 出牌, 不出 / 要不起, 加倍x2, and 不加倍 buttons in native coordinates."""

    def detect(self, frame: np.ndarray) -> ActionButtons:
        window = normalize_table(frame, interpolation=cv2.INTER_AREA)
        if window is None:
            return ActionButtons()
        rgb = window.rgb
        gray_band = _prepare_band(rgb)

        play_box: Box | None = None
        play_enabled = False
        play_hit: tuple[int, int, int, int, float] | None = None
        matched_play = _match_button(rgb, gray_band, "play")
        if matched_play is not None:
            play_hit, pill, fill = matched_play
            pl, pt, pr, pb = pill
            play_box = window.native_box(pl, pt, pr - pl, pb - pt)
            play_enabled = fill == "orange"

        hint_visible = False
        hint_hit: tuple[int, int, int, int, float] | None = None
        matched_hint = _match_button(rgb, gray_band, "hint")
        if matched_hint is not None:
            hint_hit = matched_hint[0]
            hint_visible = True

        pass_box: Box | None = None
        pass_enabled = False
        matched_pass = _match_button(rgb, gray_band, "pass")
        if matched_pass is not None:
            pass_hit, pill, _fill = matched_pass
            left_of_play = play_hit is None or pass_hit[2] < play_hit[0]
            left_of_hint = hint_hit is None or pass_hit[2] < hint_hit[0]
            if left_of_play and left_of_hint:
                pl, pt, pr, pb = pill
                pass_box = window.native_box(pl, pt, pr - pl, pb - pt)
                pass_enabled = True

        if pass_box is None and play_box is None and "cant_beat" in _templates():
            matched_cb = _match_button(rgb, gray_band, "cant_beat")
            if matched_cb is not None:
                _cb_hit, pill, _fill = matched_cb
                pl, pt, pr, pb = pill
                pass_box = window.native_box(pl, pt, pr - pl, pb - pt)
                pass_enabled = True

        if play_box is not None and pass_box is not None:
            layout = "follow"
        elif play_box is not None and hint_visible:
            layout = "lead"
        elif pass_box is not None and play_box is None:
            layout = "forced_pass"
        else:
            matched_nd = _match_button(rgb, gray_band, "no_double")
            if matched_nd is not None:
                nd_hit, nd_pill, _nd_fill = matched_nd
                db_pill, db_enabled, db_guard_reason = _match_verified_double(
                    rgb, gray_band, nd_hit
                )
                has_paired_double = db_pill is not None or db_guard_reason == "double_disabled_grey"
                if not has_paired_double:
                    # Confirm doubling screen via any left-of-no_double match so safe
                    # 不加倍 remains clickable even when left 加倍x2 is occluded, while
                    # double_box stays strictly None (never targeting 超级加倍x4).
                    matched_db_any = _match_button(rgb, gray_band, "double")
                    has_paired_double = (
                        matched_db_any is not None and matched_db_any[0][2] < nd_hit[0]
                    )
                if has_paired_double:
                    nl, nt, nr, nb = nd_pill
                    native_double_box: Box | None = None
                    if db_pill is not None and db_enabled:
                        dl, dt, dr, db = db_pill
                        native_double_box = window.native_box(dl, dt, dr - dl, db - dt)
                    return ActionButtons(
                        no_double_box=window.native_box(nl, nt, nr - nl, nb - nt),
                        no_double_enabled=True,
                        layout="double",
                        double_box=native_double_box,
                        double_enabled=bool(db_enabled and native_double_box is not None),
                        double_guard_reason=db_guard_reason,
                    )
            return ActionButtons()

        return ActionButtons(
            play_box=play_box,
            play_enabled=play_enabled,
            pass_box=pass_box,
            pass_enabled=pass_enabled,
            layout=layout,
        )
