"""Read the player's horizontal hand from one full RGB window frame."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from threading import Event, Lock

import cv2
import numpy as np

from guance.ports.vision import HandReading, VisibleCard
from .glyphs import read_corner, read_joker

# Normalize only the game content. Window decorations and OBS padding do not
# follow the game's scale. These dimensions are the template reference frame.
WIDTH, HEIGHT = 861, 484
CARD_WIDTH = 69
HOME_TOP = round(0.705 * HEIGHT)
LIFT = round(0.044 * HEIGHT)


@dataclass(frozen=True)
class _Window:
    rgb: np.ndarray
    left: int
    top: int
    width: int
    height: int

    def native_box(self, x, y, w, h):
        return (
            self.left + round(x * self.width / WIDTH),
            self.top + round(y * self.height / HEIGHT),
            self.left + round((x + w) * self.width / WIDTH),
            self.top + round((y + h) * self.height / HEIGHT),
        )


def _dominant_surface_mask(sample: np.ndarray) -> np.ndarray | None:
    """Locate the dominant non-white, non-black table surface regardless of felt color."""
    s16 = sample.astype(np.int16)
    lo, hi = s16.min(2), s16.max(2)
    valid = (hi >= 32) & (lo <= 210)
    if float(valid.mean()) < 0.20:
        return None
    pts = sample[valid]
    bins = pts.astype(np.uint16) >> 4
    idx = (bins[:, 0] << 8) | (bins[:, 1] << 4) | bins[:, 2]
    top_bin = int(np.bincount(idx, minlength=4096).argmax())
    dom = np.median(pts[idx == top_bin], axis=0).astype(np.int16)
    surface = valid & (np.max(np.abs(s16 - dom), axis=2) <= 36)
    if float(surface.mean()) < 0.20:
        return None
    return surface


@dataclass(slots=True)
class _BoundsFlight:
    frame: np.ndarray
    done: Event
    bounds: tuple[int, int, int, int] | None = None
    failed: bool = False


_BOUNDS_LOCK = Lock()
_BOUNDS_CACHE: deque[_BoundsFlight] = deque(maxlen=2)


def _locate_table_bounds_uncached(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    if (
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.ndim != 3
        or frame.shape[2] != 3
        or min(frame.shape[:2]) < 60
    ):
        return None
    content = (frame[:, :, 0] > 23) | (frame[:, :, 1] > 23) | (frame[:, :, 2] > 23)
    ys = np.flatnonzero(content.sum(1) >= 24)
    xs = np.flatnonzero(content.sum(0) >= 24)
    if not len(ys) or not len(xs):
        return None
    left, right = int(xs[0]), int(xs[-1]) + 1
    top, bottom = int(ys[0]), int(ys[-1]) + 1
    if right - left < 400 or bottom - top < 210:
        return None
    max_title = min(bottom - top, max(80, int((bottom - top) * 0.22)))
    mid = frame[
        top : top + max_title, left + (right - left) // 4 : left + (right - left) * 3 // 4
    ]
    white = (mid.min(2) > 211).mean(1)
    chroma = mid.max(2) - mid.min(2)
    neutral = (chroma <= 24).mean(1)
    dark_neutral = ((chroma <= 24) & (mid.max(2) < 120)).mean(1)
    taller_than_canvas = (bottom - top) > round((right - left) * HEIGHT / WIDTH) + 8
    if len(white) > 15 and white[8:14].mean() > 0.72:
        dark = np.flatnonzero(white[14:] < 0.35)
        if not len(dark):
            return None
        top += 14 + int(dark[0])
    elif len(neutral) > 15 and neutral[4:12].mean() > 0.78 and dark_neutral[4:12].mean() > 0.55:
        colored = np.flatnonzero(neutral[10:] < 0.45)
        if len(colored):
            top += 10 + int(colored[0])
        elif taller_than_canvas:
            # Pure neutral-grey/charcoal table skin under a dark-mode titlebar:
            # detect where the uniform titlebar color ends.
            tb_med = np.median(mid[4:12], axis=(0, 1)).astype(np.int16)
            diff = np.max(np.abs(mid[10:].astype(np.int16) - tb_med), axis=2).mean(1)
            changed = np.flatnonzero(diff > 8)
            if not len(changed):
                return None
            top += 10 + int(changed[0])
    width, height = right - left, bottom - top
    sample = frame[top + height // 5 : top + height * 3 // 5 : 3, left:right:3]
    if sample.size == 0:
        return None
    if float((sample.min(2) > 220).mean()) > 0.85 or float((sample.max(2) < 24).mean()) > 0.85:
        return None
    if abs(width / height - WIDTH / HEIGHT) > 0.08:
        # The mini-program may display a sidebar alongside the actual table.
        surface = _dominant_surface_mask(sample)
        if surface is None:
            return None
        columns = np.flatnonzero(surface.mean(0) > 0.25)
        if not len(columns):
            return None
        start, end = 3 * int(columns[0]), min(width, 3 * int(columns[-1]) + 3)
        if abs((end - start) / height - WIDTH / HEIGHT) > 0.08:
            return None
        left += start
        width = end - start
    if width < 400 or height < 210:
        return None
    return (left, top, width, height)


def locate_table_bounds(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Locate the active game table bounds ``(left, top, width, height)`` in native coords.

    Read-only frames (``not frame.flags.writeable``) share one singleflight computation
    across concurrent consumers via live object-identity checks (``entry.frame is frame``)
    inside a bounded 2-entry deque. Mutable buffers always bypass the cache.
    """
    if not isinstance(frame, np.ndarray) or frame.flags.writeable:
        return _locate_table_bounds_uncached(frame)
    flight: _BoundsFlight | None = None
    is_leader = False
    with _BOUNDS_LOCK:
        for entry in _BOUNDS_CACHE:
            if entry.frame is frame:
                flight = entry
                break
        if flight is None:
            flight = _BoundsFlight(frame=frame, done=Event())
            _BOUNDS_CACHE.append(flight)
            is_leader = True
    if not is_leader:
        flight.done.wait()
        if not flight.failed:
            return flight.bounds
        return _locate_table_bounds_uncached(frame)
    try:
        bounds = _locate_table_bounds_uncached(frame)
    except BaseException:
        flight.failed = True
        with _BOUNDS_LOCK:
            try:
                _BOUNDS_CACHE.remove(flight)
            except ValueError:
                pass
        flight.done.set()
        raise
    flight.bounds = bounds
    flight.done.set()
    return bounds


def normalize_table(frame, *, interpolation: int = cv2.INTER_LANCZOS4):
    """Locate and normalize the game table (any felt color) into the 861x484 reference frame."""
    bounds = locate_table_bounds(frame)
    if bounds is None:
        return None
    left, top, width, height = bounds
    rgb = cv2.resize(
        frame[top : top + height, left : left + width],
        (WIDTH, HEIGHT),
        interpolation=interpolation,
    )
    return _Window(rgb, left, top, width, height)


def _table(frame):
    return normalize_table(frame, interpolation=cv2.INTER_LANCZOS4)


def _runs(line):
    changes = np.diff(np.pad(line.astype(np.int8), 1))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))


def _paper_extent(paper):
    band = paper[HOME_TOP + 4 : HOME_TOP + 31]
    present = (band.mean(0) > 0.14).astype(np.uint8)[None, :]
    closed = cv2.morphologyEx(present, cv2.MORPH_CLOSE, np.ones((1, 15), np.uint8))[0]
    spans = [(int(l), int(r)) for l, r in _runs(closed) if r - l >= 32]
    if len(spans) != 1:
        return None
    left, right = spans[0]
    # A green level badge ('级') on the top-right corner of the rightmost card
    # can trim a few pixels off the top band; recover the true white card edge
    # directly below the badge when paper continues solidly.
    lower = paper[HOME_TOP + 31 : HOME_TOP + 56]
    lower_present = lower.mean(0) > 0.55
    ext = right
    while ext < min(WIDTH - 1, right + 12) and lower_present[ext]:
        ext += 1
    right = ext
    if (
        left < 2
        or right > WIDTH - 2
        or abs((left + right) / 2 - WIDTH / 2) > 7
        or right - left < CARD_WIDTH - 5
    ):
        return None
    return left - 1, right - 1


def _card_rows(paper, left, right):
    # Count only true top-edge first hits per column inside the hand band:
    # cards sit side-by-side horizontally (never stacked vertically), so once a
    # column has >=2 consecutive card-surface rows above y, any subsequent dark->
    # white edge (such as the bottom stroke of printed '5' glyphs across 5 raised
    # bomb cards at y=341) is internal ink rather than an unraised card's top edge.
    band_top = max(1, HOME_TOP - 32)
    band_bot = min(paper.shape[0], HOME_TOP + 8)
    transitions = (paper[1:, left:right] & ~paper[:-1, left:right]).sum(1)
    if band_bot > band_top + 2:
        sub = paper[band_top:band_bot, left:right]
        two_row_solid = np.zeros_like(sub)
        two_row_solid[1:] = sub[1:] & sub[:-1]
        covered_above = np.zeros_like(sub)
        covered_above[1:] = np.maximum.accumulate(two_row_solid[:-1], axis=0)
        first_hit = sub & ~paper[band_top - 1 : band_bot - 1, left:right] & ~covered_above
        transitions = transitions.copy()
        transitions[band_top - 1 : band_bot - 1] = first_hit.sum(1)
    rows = []
    # Real unraised rows sit at HOME_TOP..HOME_TOP+3 (341..344 across all rooms);
    # keep home_lo at HOME_TOP - 2 (339) so an all-raised primary-room endgame
    # (y=336, ~8px lift) is never misclassified as unraised.
    home_lo, home_hi = HOME_TOP - 2, HOME_TOP + 7
    home_sec = transitions[home_lo - 1 : home_hi - 1]
    home_y = None
    if home_sec.max() >= 11:
        home_y = home_lo + int(np.argmax(home_sec))
        rows.append((home_y, False))
    # Support any realistic lift height (5..28px above the unraised row):
    # primary rooms lift ~7-8px while intermediate rooms lift ~21px.
    raised_lo = max(2, HOME_TOP - 28)
    raised_hi = (home_y - 4) if home_y is not None else (HOME_TOP - 2)
    if raised_hi > raised_lo:
        raised_sec = transitions[raised_lo - 1 : raised_hi - 1]
        peak_val = int(raised_sec.max())
        if peak_val >= 11:
            raised_y = raised_lo + int(np.argmax(raised_sec))
            # If the true flat top edge starts 1px above the rounded-corner peak, snap to top edge.
            if raised_y > raised_lo and int(transitions[raised_y - 2]) >= max(11, int(peak_val * 0.45)):
                raised_y -= 1
            rows.append((raised_y, True))
    return rows


def _banner(paper, image, left, right):
    low = image.min(axis=2)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.int16)
    # A translucent caption has a horizontal top edge crossing the paper
    # between printed symbols. A suit stroke is much narrower than this.
    for y in range(HOME_TOP + 16, HOME_TOP + 62):
        old = paper[y - 2, left:right]
        shaded = (gray[y - 2, left:right] - gray[y + 1, left:right] > 39) & (
            low[y + 1, left:right] < 181
        )
        drop = (old & shaded).astype(np.uint8)[None, :]
        if drop.sum() < max(22, (right - left) * 0.13):
            continue
        joined = cv2.morphologyEx(drop, cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))[0]
        if any(r - l >= 34 for l, r in _runs(joined)):
            return True
    return False


def _anchors(image, paper, rows):
    # Detect potential printed ranks, suits and the small vertically printed
    # joker letters. Their measured centers establish the slot grid.
    band_start = max(0, min(HOME_TOP - 32, min(top for top, _ in rows) - 4))
    band_end = min(image.shape[0], HOME_TOP + 59)
    rgb = image[band_start:band_end].astype(np.int16)
    lo, hi = rgb.min(2), rgb.max(2)
    r, g, b = rgb.transpose(2, 0, 1)
    marks = (
        ((hi < 162) & (hi - lo < 45))
        | ((r - g > 41) & (r - b > 35) & (g < 140))
        | ((r > 190) & (g > 95) & (g - b > 35) & (b < 165))
    )
    near_paper = cv2.boxFilter(paper[band_start:band_end].astype(np.float32), -1, (21, 27)) > 0.24
    fg = marks & near_paper
    _, _, stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
    # Assign each component exclusively to its best-matching row so closely spaced
    # raised/unraised rows (~7-8px lift) never cross-contaminate suit or letter anchors.
    per_row = {row: ([], [], []) for row in rows}
    for x, y, w, h, area in stats[1:]:
        y = int(y) + band_start
        x, w, h, area = int(x), int(w), int(h), int(area)
        if 22 <= h <= 33 and 3 <= w <= 28 and area >= 42:
            cands = [row for row in rows if row[0] <= y <= row[0] + 7]
            if cands:
                best = min(cands, key=lambda row: abs((y - row[0]) - 3.0))
                per_row[best][0].append((x, x + w))
        elif 34 <= h <= 64 and 8 <= w <= 28 and area >= 95:
            # Primary-room cards have a ~1px rank/suit gap that can bridge into one tall
            # component (up to ~60px on wild H* cards touching the orange '逢人配' badge);
            # split at y=top+31 and cap suit slice at top+55 to recover both anchors cleanly.
            cands = [row for row in rows if row[0] <= y <= row[0] + 7]
            if cands:
                best = min(cands, key=lambda row: abs((y - row[0]) - 3.0))
                top = best[0]
                split_y = top + 31 - band_start
                suit_end = min(fg.shape[0], y - band_start + h, top + 55 - band_start)
                sub_top = fg[max(0, y - band_start) : max(0, split_y), x : x + w]
                sub_bot = fg[max(0, split_y) : max(0, suit_end), x : x + w]
                if sub_top.sum() >= 40:
                    xs_t = np.flatnonzero(sub_top.any(0))
                    if len(xs_t):
                        per_row[best][0].append((x + int(xs_t[0]), x + int(xs_t[-1]) + 1))
                if sub_bot.sum() >= 45:
                    xs_b = np.flatnonzero(sub_bot.any(0))
                    if len(xs_b):
                        per_row[best][1].append(x + (int(xs_b[0]) + int(xs_b[-1])) / 2 - 13)
        elif 11 <= h <= 22 and 10 <= w <= 24 and area >= 52:
            cands = [row for row in rows if row[0] + 29 <= y <= row[0] + 40]
            if cands:
                best = min(cands, key=lambda row: abs((y - row[0]) - 33.0))
                per_row[best][1].append(x + (w - 1) / 2 - 13)
        elif 11 <= h <= 18 and 9 <= w <= 18 and area >= 40:
            cands = [row for row in rows if row[0] + 16 <= y <= row[0] + 23]
            if cands:
                best = min(cands, key=lambda row: abs((y - row[0]) - 19.0))
                per_row[best][2].append(x + (w - 1) / 2 - 11)
    results = {}
    for row, (rank_spans, suits, letters) in per_row.items():
        # Adjacent stems of a printed 10 (including wild 10H*) can form two components up to 5px apart.
        merged = []
        for x1, x2 in sorted(rank_spans):
            if merged and x1 - merged[-1][1] <= 5 and x2 - merged[-1][0] <= 28:
                merged[-1] = (merged[-1][0], x2)
            else:
                merged.append((x1, x2))
        ranks = [(x1 + x2 - 1) / 2 - 14 for x1, x2 in merged]
        results[row] = (np.asarray(ranks), np.asarray(suits), np.asarray(letters))
    return results


def _card_top_surface(image, paper):
    """Mask card top-edge surfaces: neutral white paper or warm golden bomb-aura border.

    When 4+ cards forming a bomb are raised, Tencent wraps them in a golden flame frame
    that warms red-rank top edges (RGB ~218,183,180) past neutral paper's chroma limit
    while remaining well separated from green table felt (R ~10..40).
    """
    r = image[:, :, 0]
    g = image[:, :, 1]
    lo = image.min(2)
    return paper | ((lo > 150) & (r > 185) & (g > 150))


def _grid(left, right, anchors, paper, image):
    first, last = left, right - (CARD_WIDTH - 1)
    if last < first - 5:
        return None
    top_surface = _card_top_surface(image, paper)
    candidates = []
    checked_words = {}
    for count in range(1, 28):
        if count == 1:
            if abs(last - first) > 5:
                continue
            positions = np.array([(first + last) / 2])
        else:
            pitch = (last - first) / (count - 1)
            if not 26.5 <= pitch <= 66.0:
                continue
            positions = np.linspace(first, last, count)
        choices = []
        total = 0.0
        for x in positions:
            options = []
            xx = round(x)
            for (y, raised), features in anchors.items():
                # Wide serif tops like 'K' can start at y+2, and raised bombs carry a warm
                # golden top border; accept white paper or warm glow (always 0.0 on green felt).
                if top_surface[y : y + 2, xx + 3 : xx + 25].mean() < 0.45:
                    continue
                distances = [float(np.abs(a - x).min()) if a.size else 100.0 for a in features]
                rank, suit, letter = distances
                if min(distances) > 4.25:
                    continue
                # Rank/suit agreement is stronger than a single joker letter.
                score = max(0.0, 7 - rank) + max(0.0, 5 - suit) + max(0.0, 3 - letter)
                options.append((score, y, raised))
            options.sort(reverse=True)
            if not options or (len(options) > 1 and options[0][0] - options[1][0] < 0.7):
                # At small scales or tight lifts the joker letters can merge or span both rows.
                # Verify the full JOKER word itself to disambiguate cleanly.
                jk_options = []
                for y, raised in anchors:
                    if top_surface[y : y + 2, xx + 3 : xx + 25].mean() < 0.45:
                        continue
                    if (xx, y) not in checked_words:
                        checked_words[xx, y] = read_joker(image, xx, y)
                    joker, word_score = checked_words[xx, y]
                    if joker and word_score >= 0.66:
                        jk_options.append((5 * word_score, y, raised))
                if jk_options:
                    options = jk_options
                    options.sort(reverse=True)
            if not options:
                break
            if len(options) > 1 and options[0][0] - options[1][0] < 0.7:
                break
            score, y, raised = options[0]
            choices.append((xx, y, raised))
            total += score
        if len(choices) == count:
            # Penalize harmonic sub-grids (e.g. picking every 2nd card of a 27-card
            # hand at 2x pitch) that leave measured rank anchors unexplained between slots.
            chosen_xs = np.asarray([c[0] for c in choices], dtype=np.float64)
            unexplained = 0
            for _row_key, (rank_xs, _suit_xs, _letter_xs) in anchors.items():
                if rank_xs.size:
                    min_dist = np.abs(rank_xs[:, None] - chosen_xs[None, :]).min(axis=1)
                    unexplained += int((min_dist > 6.0).sum())
            avg_score = total / count - 3.0 * (unexplained / count)
            candidates.append((avg_score, choices))
    if not candidates:
        return None
    candidates.sort(key=lambda c: c[0], reverse=True)
    if len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 1:
        return None
    return candidates[0][1]


@dataclass(slots=True)
class _HandReadFlight:
    frame: np.ndarray
    done: Event
    reading: HandReading | None = None
    failed: bool = False


class HandReader:
    def __init__(self) -> None:
        self._cache_lock = Lock()
        self._cache: deque[_HandReadFlight] = deque(maxlen=2)

    def read(self, frame: np.ndarray) -> HandReading:
        """Locate the player's horizontal hand, deduplicating concurrent reads on read-only frames."""
        if not isinstance(frame, np.ndarray) or frame.flags.writeable:
            return self._read_uncached(frame)
        flight: _HandReadFlight | None = None
        is_leader = False
        with self._cache_lock:
            for entry in self._cache:
                if entry.frame is frame:
                    flight = entry
                    break
            if flight is None:
                flight = _HandReadFlight(frame=frame, done=Event())
                self._cache.append(flight)
                is_leader = True
        if not is_leader:
            flight.done.wait()
            if not flight.failed and flight.reading is not None:
                return flight.reading
            return self._read_uncached(frame)
        try:
            reading = self._read_uncached(frame)
        except BaseException:
            flight.failed = True
            with self._cache_lock:
                try:
                    self._cache.remove(flight)
                except ValueError:
                    pass
            flight.done.set()
            raise
        flight.reading = reading
        flight.done.set()
        return reading

    def _read_uncached(self, frame: np.ndarray) -> HandReading:
        """Locate the player's horizontal hand, using only the current full frame."""
        window = _table(frame)
        if window is None:
            return HandReading(wait_reason="waiting_table")
        image = window.rgb
        low, high = image.min(2), image.max(2)
        paper = (low > 172) & (high - low < 30)
        extent = _paper_extent(paper)
        if extent is None:
            return HandReading(wait_reason="waiting_hand")
        left, right = extent
        if _banner(paper, image, left, right):
            return HandReading(wait_reason="hand_obscured")
        rows = _card_rows(_card_top_surface(image, paper), left, right)
        if not rows:
            return HandReading(wait_reason="unstable_layout")
        slots = _grid(left, right, _anchors(image, paper, rows), paper, image)
        if not slots:
            return HandReading(wait_reason="unstable_layout")
        cards = []
        for x, y, raised in slots:
            face, _ = read_corner(image, x, y)
            if not face:
                return HandReading(wait_reason="uncertain_corner")
            corner_height = 67 if face in ("RJ", "BJ") else 55
            cards.append(VisibleCard(face, raised, window.native_box(x, y, 28, corner_height)))
        if any(n > 2 for n in Counter(c.printed for c in cards).values()):
            return HandReading(wait_reason="inconsistent_hand")
        return HandReading(tuple(cards))


def diagnose_hand_failure(frame: np.ndarray) -> str:
    """Return a privacy-safe diagnostic code explaining why HandReader rejected a frame."""
    from .glyphs import diagnose_corner

    window = _table(frame)
    if window is None:
        return "no_table"
    image = window.rgb
    low, high = image.min(2), image.max(2)
    paper = (low > 172) & (high - low < 30)
    extent = _paper_extent(paper)
    if extent is None:
        return "no_paper"
    left, right = extent
    if _banner(paper, image, left, right):
        return "banner"
    rows = _card_rows(_card_top_surface(image, paper), left, right)
    if not rows:
        return "no_rows"
    slots = _grid(left, right, _anchors(image, paper, rows), paper, image)
    if not slots:
        return f"no_grid(rows={len(rows)})"
    faces = []
    for idx, (x, y, raised) in enumerate(slots):
        face, _ = read_corner(image, x, y)
        if not face:
            detail = diagnose_corner(image, x, y)
            return f"corner(slot={idx}/{len(slots)},raised={int(raised)},{detail})"
        faces.append(face)
    counts = Counter(faces)
    if any(n > 2 for n in counts.values()):
        dup_slots = [str(i) for i, f in enumerate(faces) if counts[f] > 2]
        return f"duplicate_face(n={len(faces)},slots={'/'.join(dup_slots[:6])})"
    return "ok"
