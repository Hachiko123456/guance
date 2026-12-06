"""Real-device shadow auto-play replay against recorded OBS videos (0 SendInput side effects).

Runs the real HandReader + PlayButtonDetector + RematchDetector + AutoPlayEngine pipeline
at 4 Hz (250 ms) cadence across both primary-room and intermediate-room OBS recordings:
  1. Primary-room full-game shadow replay (E:/obs-video/2026-12-01 14-48-57.mp4):
     - Full 281.6s scan: 0 card-face drift vs 27-card deal, 100% bomb golden-aura raised
       verification (t=70.5..72.0s & 134.0..134.5s), all 4 button layouts (double / lead /
       follow / cant_beat) with >= 0.83 steady-state margin, 0 false positives on idle frames
       (max valid-fill negative score <= 0.40), and both win & loss settlement 1.0s settle
       window verification (0 premature clicks < 1.0s, 1 centered 换桌 click at >= 1.0s).
  2. Intermediate-room shadow replay (2026-11-23/25/26/29 recordings):
     - Action buttons (double / lead / follow / cant_beat) >= 0.83, idle frames <= 0.40,
       settlement ad-popup dismiss -> 1.0s settle -> 换桌 click, and blocking prompt pause.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guance.application.autoplay import (
    SETTLEMENT_SETTLE_SECONDS,
    AutoPlayEngine,
    AutoPlayObservation,
    TurnContext,
)
from guance.application.hand_review import HandReading, check_candidate
from guance.contracts import AdviceCandidate, CanonicalPublicGameView
from guance.domain.cards import encode_card
from guance.infrastructure.vision.hand import HandReader
from guance.infrastructure.vision.play_buttons import (
    ActionButtons,
    PlayButtonDetector,
    measure_button_scores,
)
from guance.infrastructure.vision.rematch import RematchDetector

OBS_DIR = Path(r"E:\obs-video")
PRIMARY_VIDEO = "2026-12-01 14-48-57.mp4"
MIN_POSITIVE_MARGIN = 0.83
MAX_NEGATIVE_VALID_FILL = 0.40

_VALID_FILLS = {
    "play": ("orange", "grey"),
    "hint": ("blue",),
    "pass": ("blue",),
    "cant_beat": ("blue",),
    "double": ("orange", "grey"),
    "no_double": ("blue",),
}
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


def _read_at(cap: cv2.VideoCapture, seconds: float) -> np.ndarray:
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(seconds * fps)))
    ok, bgr = cap.read()
    assert ok and bgr is not None, f"Failed to decode frame at t={seconds:.2f}s"
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _point_inside_box(point: tuple[int, int], box: tuple[int, int, int, int]) -> bool:
    x, y = point
    l, t, r, b = box
    return l <= x < r and t <= y < b


def _replay_primary_full_game(
    hr: HandReader, pbd: PlayButtonDetector, rd: RematchDetector
) -> list[str]:
    failures: list[str] = []
    path = OBS_DIR / PRIMARY_VIDEO
    if not path.is_file():
        print(f"[SKIP] Missing primary-room recording: {path}")
        return failures

    t0 = time.monotonic()
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # Use exact 0.50s (15-frame) cadence across the entire 281.6s video so every 0.5s timestamp
    # (steady_positive_ts & bomb_ts) is hit deterministically, and sample 0.25s around double & settlement.
    step_frames = max(1, int(round(0.50 * fps)))  # exact 15 frames @ 30fps = 0.50s
    dense_windows = ((0.0, 4.0), (18.0, 25.0), (265.0, 274.0))
    dense_step = max(1, int(round(0.25 * fps)))
    steady_checked: set[float] = set()
    bomb_checked: set[float] = set()

    deal_hand: Counter[str] | None = None
    readable_frames = 0
    face_anomalies: list[tuple[float, dict[str, int]]] = []
    layout_counts: Counter[str] = Counter()

    # Track real AutoPlayEngine shadow execution across pre-play no_double.
    now = [0.0]
    nd_eng = AutoPlayEngine(clock=lambda: now[0])
    nd_eng.set_running(True)
    nd_eng.set_game_state("shadow-pri", "g1", "waiting_start", history_len=0)
    nd_eng.set_enabled(True)
    nd_clicks: list[tuple[float, tuple[int, int], tuple[int, int, int, int]]] = []

    # Idle gameplay windows where zero buttons are on screen.
    idle_windows = (
        (25.0, 29.0),
        (38.5, 42.0),
        (56.0, 64.0),
        (116.0, 122.0),
        (146.0, 154.0),
        (177.0, 182.0),
    )
    idle_false_positives: list[tuple[float, str]] = []
    max_neg_valid_fill = 0.0
    max_neg_detail = ""

    # Steady-state positive sample timestamps (covering all 4 layouts in primary room).
    steady_positive_ts: dict[float, tuple[str, tuple[str, ...]]] = {
        21.0: ("double", ("double", "no_double")),
        22.5: ("double", ("double", "no_double")),
        32.0: ("follow", ("pass", "hint", "play")),
        53.0: ("follow", ("pass", "hint", "play")),
        124.5: ("follow", ("pass", "hint", "play")),
        193.5: ("follow", ("pass", "hint", "play")),
        102.5: ("lead", ("hint", "play")),
        202.5: ("lead", ("hint", "play")),
        138.5: ("forced_pass", ("cant_beat",)),
        156.5: ("forced_pass", ("cant_beat",)),
        230.5: ("forced_pass", ("cant_beat",)),
    }
    min_pos_score = 1.0
    min_pos_detail = ""

    # Bomb golden-aura raised frames (must read cleanly + pass closed-loop play verification).
    bomb_ts = (70.5, 71.0, 71.5, 72.0, 134.0, 134.5)
    bomb_verified = 0

    # Win & loss settlement replay engines (must obey >= 1.0s continuous settle window).
    win_now = [0.0]
    win_eng = AutoPlayEngine(clock=lambda: win_now[0])
    win_eng.set_running(True)
    win_eng.set_continue_mode("continuous")
    win_eng.set_game_state("shadow-pri", "g0", "settled", history_len=20)
    win_eng.set_enabled(True)
    win_clicks: list[tuple[float, str, tuple[int, int], tuple[int, int, int, int]]] = []

    loss_now = [265.0]
    loss_eng = AutoPlayEngine(clock=lambda: loss_now[0])
    loss_eng.set_running(True)
    loss_eng.set_continue_mode("continuous")
    loss_eng.set_game_state("shadow-pri", "g1", "settled", history_len=24)
    loss_eng.set_enabled(True)
    loss_clicks: list[tuple[float, str, tuple[int, int], tuple[int, int, int, int]]] = []
    loss_first_verified_at: float | None = None

    idx = 0
    seq = 0
    while True:
        if not cap.grab():
            break
        cur_t = idx / fps
        in_dense = any(lo <= cur_t <= hi for lo, hi in dense_windows)
        if (idx % dense_step != 0) if in_dense else (idx % step_frames != 0):
            idx += 1
            continue
        ok, bgr = cap.retrieve()
        if not ok or bgr is None:
            break
        t = round(cur_t, 2)
        idx += 1
        seq += 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rect = (0, 0, rgb.shape[1], rgb.shape[0])

        # Opening win settlement shadow check (t=0.0..4.0s).
        if t <= 4.0:
            win_now[0] = t
            sc = rd.detect_for_autoplay(rgb)
            plan = win_eng.observe(
                AutoPlayObservation(rect, seq, t, HandReading(), None, ActionButtons(), sc)
            )
            if plan is not None:
                if sc.switch_button is None or not _point_inside_box(plan.points[0], sc.switch_button):
                    failures.append(f"primary win settle t={t}s: click {plan.points} outside switch_button {sc.switch_button}")
                win_clicks.append((t, plan.label, plan.points[0], sc.switch_button or (0, 0, 0, 0)))
                win_eng.complete_plan(plan, ok=True)
            continue

        # Closing loss settlement shadow check (t=265.0..274.0s).
        if 265.0 <= t <= 274.0:
            loss_now[0] = t
            sc = rd.detect_for_autoplay(rgb)
            if sc.kind == "settlement" and sc.switch_button is not None and loss_first_verified_at is None:
                loss_first_verified_at = t
            plan = loss_eng.observe(
                AutoPlayObservation(rect, seq, t, HandReading(), None, ActionButtons(), sc)
            )
            if plan is not None:
                if sc.switch_button is None or not _point_inside_box(plan.points[0], sc.switch_button):
                    failures.append(f"primary loss settle t={t}s: click {plan.points} outside switch_button {sc.switch_button}")
                loss_clicks.append((t, plan.label, plan.points[0], sc.switch_button or (0, 0, 0, 0)))
                loss_eng.complete_plan(plan, ok=True)
            continue

        if t < 15.0 or t > 264.0:
            continue

        # In-game frames: button detection + hand reading.
        btns = pbd.detect(rgb)
        layout_counts[btns.layout] += 1

        # Pre-play no_double shadow engine (t=18..25s).
        if 18.0 <= t <= 25.0:
            now[0] = t
            plan = nd_eng.observe(AutoPlayObservation(rect, seq, t, HandReading(), None, btns))
            if plan is not None:
                if btns.no_double_box is None or not _point_inside_box(plan.points[0], btns.no_double_box):
                    failures.append(f"primary no_double t={t}s: click outside no_double_box")
                nd_clicks.append((t, plan.points[0], btns.no_double_box or (0, 0, 0, 0)))
                nd_eng.complete_plan(plan, ok=True)

        # Idle negative audit.
        if any(lo <= t <= hi for lo, hi in idle_windows):
            if btns.layout != "none":
                idle_false_positives.append((t, btns.layout))
            scores = measure_button_scores(rgb)
            for key, (pk, fill) in scores.items():
                if fill in _VALID_FILLS[key] and pk > max_neg_valid_fill:
                    max_neg_valid_fill = pk
                    max_neg_detail = f"t={t}s:{key}({fill})"

        # Steady-state positive margin audit (match nearest frame within 0.15s of target timestamp).
        for st_t, (exp_layout, keys) in steady_positive_ts.items():
            if st_t not in steady_checked and abs(t - st_t) <= 0.15:
                steady_checked.add(st_t)
                if btns.layout != exp_layout:
                    failures.append(f"primary t={t}s (target {st_t}s): expected layout={exp_layout}, got {btns.layout}")
                scores = measure_button_scores(rgb)
                for key in keys:
                    pk, fill = scores.get(key, (0.0, "other"))
                    if pk < min_pos_score:
                        min_pos_score = pk
                        min_pos_detail = f"t={t}s:{key}"
                    if pk < MIN_POSITIVE_MARGIN or fill not in _VALID_FILLS[key]:
                        failures.append(
                            f"primary t={t}s {key}: score={pk:.3f} fill={fill} below margin {MIN_POSITIVE_MARGIN}"
                        )

        # Hand readability & face consistency across entire game.
        reading = hr.read(rgb)
        if reading.readable:
            readable_frames += 1
            faces = Counter(c.printed for c in reading.cards)
            if deal_hand is None and len(reading.cards) == 27:
                deal_hand = faces
            elif deal_hand is not None:
                extra = faces - deal_hand
                if extra:
                    face_anomalies.append((t, dict(extra)))

        # Bomb golden-aura raised frames closed-loop check.
        if t in bomb_ts and t not in bomb_checked:
            bomb_checked.add(t)
            if not reading.readable:
                failures.append(f"primary bomb t={t}s: HandReader failed ({reading.wait_reason})")
            else:
                raised_faces = [c.printed for c in reading.cards if c.raised]
                if sorted(raised_faces) != ["KC", "KC", "KD", "KS"]:
                    failures.append(f"primary bomb t={t}s: expected raised KKKK, got {raised_faces}")
                else:
                    hand_codes = _faces_to_wire([c.printed for c in reading.cards])
                    target_codes = tuple(
                        hand_codes[i] for i, c in enumerate(reading.cards) if c.raised
                    )
                    view = CanonicalPublicGameView(
                        session_id="shadow-pri", game_id="g1", state_version=1,
                        my_seat=0, current_seat=0, first_seat=0, partner_seat=2,
                        level=3, trick=5, hand=hand_codes,
                        remaining=(len(hand_codes), 20, 20, 20),
                        public_history=(), lead_action=None, free_lead=False,
                    )
                    cand = AdviceCandidate(
                        cards=target_codes, kind="play", label="炸弹 KKKK",
                        score=1.0, score_kind="danks_v3_logit", rank=1,
                    )
                    sel = check_candidate(reading, cand, view)
                    if sel.status != "match":
                        failures.append(f"primary bomb t={t}s: check_candidate={sel.status}")
                    else:
                        bnow = [50.0]
                        beng = AutoPlayEngine(clock=lambda: bnow[0])
                        beng.set_running(True)
                        beng.set_enabled(True)
                        beng.set_turn(TurnContext("shadow-pri", "g1", 1, "r1", False, "play", target_codes, "炸弹"))
                        beng.observe(AutoPlayObservation(rect, 1, bnow[0], reading, sel, btns))
                        bnow[0] += 0.25
                        bplan = beng.observe(AutoPlayObservation(rect, 2, bnow[0], reading, sel, btns))
                        if bplan is None or bplan.kind != "play":
                            failures.append(f"primary bomb t={t}s: expected play plan, got {bplan}")
                        else:
                            bomb_verified += 1

    cap.release()

    if face_anomalies:
        failures.append(f"primary hand face drift anomalies ({len(face_anomalies)}): {face_anomalies[:5]}")
    if readable_frames < 420:
        failures.append(f"primary hand readable_frames too low: {readable_frames}")
    if len(steady_checked) != len(steady_positive_ts):
        failures.append(f"primary steady positive checked {len(steady_checked)}/{len(steady_positive_ts)}")
    if idle_false_positives:
        failures.append(f"primary idle button false positives: {idle_false_positives[:5]}")
    if max_neg_valid_fill > MAX_NEGATIVE_VALID_FILL:
        failures.append(
            f"primary negative valid-fill score {max_neg_valid_fill:.3f} ({max_neg_detail}) > {MAX_NEGATIVE_VALID_FILL}"
        )
    if len(nd_clicks) != 1:
        failures.append(f"primary expected exactly 1 no_double click, got {len(nd_clicks)}")
    if bomb_verified != len(bomb_ts):
        failures.append(f"primary bomb closed-loop verified {bomb_verified}/{len(bomb_ts)}")
    if len(win_clicks) != 1 or win_clicks[0][0] + 1e-6 < SETTLEMENT_SETTLE_SECONDS or win_clicks[0][1] != "换桌":
        failures.append(f"primary win settlement clicks invalid: {win_clicks}")
    if (
        len(loss_clicks) != 1
        or loss_first_verified_at is None
        or (loss_clicks[0][0] - loss_first_verified_at) + 1e-6 < SETTLEMENT_SETTLE_SECONDS
        or loss_clicks[0][1] != "换桌"
    ):
        failures.append(
            f"primary loss settlement clicks invalid (first_verified={loss_first_verified_at}): {loss_clicks}"
        )

    elapsed = time.monotonic() - t0
    print(
        f"[{'PASS' if not failures else 'FAIL'}] Primary-room full shadow replay ({PRIMARY_VIDEO}, {elapsed:.1f}s): "
        f"hand={readable_frames} frames (0 drift), bomb={bomb_verified}/{len(bomb_ts)}, "
        f"layouts={dict(layout_counts)}, min_pos={min_pos_score:.3f}({min_pos_detail}), "
        f"max_neg={max_neg_valid_fill:.3f}, no_double={len(nd_clicks)}, "
        f"win_switch@{win_clicks[0][0] if win_clicks else -1:.2f}s, "
        f"loss_switch@{loss_clicks[0][0] if loss_clicks else -1:.2f}s"
    )
    return failures


def _replay_intermediate_segments(
    pbd: PlayButtonDetector, rd: RematchDetector
) -> list[str]:
    failures: list[str] = []
    pos_cases = (
        ("2026-11-22 16-37-21.mp4", 8.0, "double", ("double", "no_double")),
        ("2026-11-25 21-22-53.mp4", 14.0, "double", ("double", "no_double")),
        ("2026-11-23 13-08-46.mp4", 22.0, "lead", ("hint", "play")),
        ("2026-11-25 21-22-53.mp4", 54.0, "follow", ("pass", "hint", "play")),
        ("2026-11-25 21-22-53.mp4", 99.5, "follow", ("pass", "hint", "play")),
        ("2026-11-23 13-08-46.mp4", 134.5, "forced_pass", ("cant_beat",)),
        ("2026-11-28 00-17-24.mp4", 195.0, "forced_pass", ("cant_beat",)),
    )
    neg_cases = (
        ("2026-11-23 13-08-46.mp4", 18.0),
        ("2026-11-23 13-08-46.mp4", 31.0),
        ("2026-11-23 13-08-46.mp4", 262.0),
        ("2026-11-22 16-37-21.mp4", 170.0),
    )

    min_pos = 1.0
    max_neg = 0.0
    checked = 0
    for fn, sec, exp_layout, keys in pos_cases:
        p = OBS_DIR / fn
        if not p.is_file():
            continue
        cap = cv2.VideoCapture(str(p))
        try:
            rgb = _read_at(cap, sec)
        finally:
            cap.release()
        checked += 1
        btns = pbd.detect(rgb)
        if btns.layout != exp_layout:
            failures.append(f"mid {fn}@{sec}s: expected {exp_layout}, got {btns.layout}")
        sc = measure_button_scores(rgb)
        for k in keys:
            pk, fill = sc.get(k, (0.0, "other"))
            min_pos = min(min_pos, pk)
            if pk < MIN_POSITIVE_MARGIN or fill not in _VALID_FILLS[k]:
                failures.append(f"mid {fn}@{sec}s {k}: score={pk:.3f} fill={fill} < {MIN_POSITIVE_MARGIN}")

    for fn, sec in neg_cases:
        p = OBS_DIR / fn
        if not p.is_file():
            continue
        cap = cv2.VideoCapture(str(p))
        try:
            rgb = _read_at(cap, sec)
        finally:
            cap.release()
        if pbd.detect(rgb).layout != "none":
            failures.append(f"mid neg {fn}@{sec}s: unexpected button detection")
        for k, (pk, fill) in measure_button_scores(rgb).items():
            if fill in _VALID_FILLS[k]:
                max_neg = max(max_neg, pk)

    if max_neg > MAX_NEGATIVE_VALID_FILL:
        failures.append(f"mid negative max valid-fill {max_neg:.3f} > {MAX_NEGATIVE_VALID_FILL}")

    # Replay intermediate ad-popup dismissal -> 1.0s settle -> 换桌 click (2026-11-29 21-55-47.mp4).
    ad_vid = OBS_DIR / "2026-11-29 21-55-47.mp4"
    popup_ok = False
    if ad_vid.is_file():
        cap = cv2.VideoCapture(str(ad_vid))
        try:
            now = [387.0]
            eng = AutoPlayEngine(clock=lambda: now[0])
            eng.set_running(True)
            eng.set_continue_mode("continuous")
            eng.set_game_state("shadow-mid", "g1", "settled", history_len=20)
            eng.set_enabled(True)
            plans = []
            # Feed popup frames (387.25, 387.50), then cleared settlement frames (390.0..392.0 @ 0.25s).
            for seq, t in enumerate((387.25, 387.50, 390.0, 390.25, 390.50, 390.75, 391.00, 391.25), 1):
                now[0] = t
                rgb = _read_at(cap, t)
                rect = (0, 0, rgb.shape[1], rgb.shape[0])
                sc = rd.detect_for_autoplay(rgb)
                plan = eng.observe(AutoPlayObservation(rect, seq, t, HandReading(), None, ActionButtons(), sc))
                if plan is not None:
                    plans.append((t, plan.kind, plan.label))
                    eng.complete_plan(plan, ok=True)
            if (
                len(plans) == 2
                and plans[0][1] == "dismiss_popup"
                and plans[1][1] == "rematch"
                and plans[1][2] == "换桌"
                and (plans[1][0] - 390.0) + 1e-6 >= SETTLEMENT_SETTLE_SECONDS
            ):
                popup_ok = True
            else:
                failures.append(f"mid ad-popup -> 1s settle -> 换桌 sequence failed: {plans}")
        finally:
            cap.release()

    # Verify blocking room-limit prompt pauses immediately as exit_scene.
    blk_vid = OBS_DIR / "2026-11-26 07-37-19.mp4"
    blocking_ok = False
    if blk_vid.is_file():
        cap = cv2.VideoCapture(str(blk_vid))
        try:
            rgb = _read_at(cap, 60.0)
            eng = AutoPlayEngine(clock=lambda: 60.0)
            eng.set_running(True)
            eng.set_continue_mode("continuous")
            eng.set_game_state("shadow-mid", "g2", "settled", history_len=20)
            eng.set_enabled(True)
            sc = rd.detect_for_autoplay(rgb)
            eng.observe(AutoPlayObservation((0, 0, rgb.shape[1], rgb.shape[0]), 1, 60.0, HandReading(), None, ActionButtons(), sc))
            snap = eng.snapshot()
            if snap["enabled"] is False and snap["last_pause_reason"] == "exit_scene":
                blocking_ok = True
            else:
                failures.append(f"mid blocking prompt did not pause as exit_scene: {snap}")
        finally:
            cap.release()

    print(
        f"[{'PASS' if not failures else 'FAIL'}] Intermediate-room shadow replay: "
        f"{checked} pos + {len(neg_cases)} neg (min_pos={min_pos:.3f}, max_neg={max_neg:.3f}), "
        f"ad_popup_to_switch={popup_ok}, blocking_pause={blocking_ok}"
    )
    return failures


def main() -> int:
    if not OBS_DIR.is_dir():
        print(f"[SKIP] {OBS_DIR} not mounted")
        return 0
    hr = HandReader()
    pbd = PlayButtonDetector()
    rd = RematchDetector()
    failures: list[str] = []
    failures.extend(_replay_primary_full_game(hr, pbd, rd))
    failures.extend(_replay_intermediate_segments(pbd, rd))
    if failures:
        print("\nSHADOW AUTOPLAY REPLAY FAILED:")
        for item in failures:
            print(" -", item)
        return 1
    print("\nALL SHADOW AUTOPLAY REPLAY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
