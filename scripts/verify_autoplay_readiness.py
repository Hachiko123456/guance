"""Pre-delivery auto-play readiness gate.

Run before handing off any vision, protocol, auto-play, or UI change:
    python scripts/verify_autoplay_readiness.py

Verifies:
1. All captured real incident JPEGs (raw 960px + sharp-upscaled 1330x792):
   - Unraised hands, raised hands (closed-loop check_candidate + AutoPlayEngine play plan),
     banner rejection, button layouts, and settlement ad-popup dismissal.
2. All local captured WebSocket sessions in local_data/debug/captures/:
   - Full NormalExchangeLiveSubsetProvider + SessionEngine replay with visual-turn seat
     confirmation when pre-start 3019 is absent and trusted-replay fact projection check.
3. Parametric closed-loop pytest suite (tests/vision/test_autoplay_closed_loop.py).
4. Real OBS video button & settlement regression suite (when E:/obs-video is present).
5. Clean silent desktop startup & exit smoke test (python -B -m guance --exit-after 2.5).
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guance.application.autoplay import AutoPlayEngine, AutoPlayObservation, TurnContext
from guance.application.hand_review import check_candidate
from guance.application.trusted_replay import project_trusted_replay_facts
from guance.bootstrap import _discover_dev_rules_source
from guance.config import app_paths
from guance.contracts import AdviceCandidate, CanonicalPublicGameView, SourceFrame
from guance.domain.cards import encode_card
from guance.domain.session import SessionEngine
from guance.infrastructure.capture.live_subset import NormalExchangeLiveSubsetProvider
from guance.infrastructure.protocol.live import GAME_HOST, parse_aggregate
from guance.infrastructure.vision.glyphs import read_corner
from guance.infrastructure.vision.hand import (
    HandReader,
    _anchors,
    _card_rows,
    _card_top_surface,
    _grid,
    _paper_extent,
    _table,
    diagnose_hand_failure,
)
from guance.infrastructure.vision.play_buttons import PlayButtonDetector, measure_button_scores
from guance.infrastructure.vision.rematch import RematchDetector

_DESKTOP_WIDTHS = (900, 960, 1152, 1280, 1330, 1390, 1600, 1920)
_MIN_BUTTON_MARGIN = 0.83
_BUTTON_VALID_FILLS = {
    "play": ("orange", "grey"),
    "hint": ("blue",),
    "pass": ("blue",),
    "cant_beat": ("blue",),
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


def _sharp_1330(rgb, *, strength: float = 0.5, pad_top: int = 0):
    up = cv2.resize(rgb, (1330, 792), interpolation=cv2.INTER_CUBIC)
    if strength > 0.0:
        blur = cv2.GaussianBlur(up, (0, 0), 1.0)
        up = cv2.addWeighted(up, 1.0 + strength, blur, -strength, 0)
    if pad_top > 0:
        up = np.vstack([np.full((pad_top, 1330, 3), 255, np.uint8), up[:-pad_top]])
    elif pad_top < 0:
        up = np.vstack([up[-pad_top:], up[-1:].repeat(-pad_top, axis=0)])
    return up


def _resize_to_width(rgb: np.ndarray, width: int) -> np.ndarray:
    h0, w0 = rgb.shape[:2]
    if w0 == width:
        return rgb
    h = round(width * h0 / w0)
    interp = cv2.INTER_CUBIC if width > w0 else cv2.INTER_AREA
    return cv2.resize(rgb, (width, h), interpolation=interp)


def _check_real_incidents() -> list[str]:
    failures: list[str] = []
    inc_dir = ROOT / "local_data" / "diagnostics" / "autoplay_incidents"
    if not inc_dir.is_dir():
        print("[SKIP] No local_data/diagnostics/autoplay_incidents directory")
        return failures

    hr = HandReader()
    btn_det = PlayButtonDetector()
    rem_det = RematchDetector()

    # Known ground-truth corpus of real recorded incidents (29 screenshots).
    expected = {
        "20261201-045116-turn_wait_stalled-game-0003-v70-001.jpg": ("hand", 2, [], "follow"),
        "20261201-051057-turn_wait_stalled-game-0001-v6-001.jpg": ("hand", 22, [], "follow"),
        "20261201-051243-turn_wait_stalled-game-0001-v34-002.jpg": ("hand", 15, [], "follow"),
        "20261201-051402-pause_user_mouse_moved-game-0001-v54-003.jpg": ("banner", 0, [], "forced_pass"),
        "20261201-091912-turn_wait_stalled-game-0001-v5-001.jpg": ("hand", 27, [4], "follow"),
        "20261201-092011-turn_wait_stalled-game-0001-v33-002.jpg": ("hand", 21, [4, 5, 6, 17, 19], "follow"),
        "20261201-092131-turn_wait_stalled-game-0001-v64-003.jpg": ("hand", 15, [0], "follow"),
        "20261201-092155-settlement_wait_stalled-game-0001-v-2-004.jpg": ("ad_popup", 0, [], ""),
        "20261201-095321-turn_wait_stalled-game-0001-v4-001.jpg": ("hand", 27, [], "follow"),
        "20261201-095356-turn_wait_stalled-game-0001-v8-002.jpg": ("hand", 22, [17], "lead"),
        "20261201-095916-turn_wait_stalled-game-0003-v3-003.jpg": ("hand", 27, [], "lead"),
        "20261201-104903-pause_rematch_timeout-game-0001-v-2-001.jpg": ("promo_popup", 0, [], ""),
        "20261201-133331-turn_wait_stalled-game-0001-v48-001.jpg": ("hand", 16, [], "lead"),
        "20261201-133517-pause_rematch_timeout-game-0001-v-2-002.jpg": ("settlement_switch", 0, [], ""),
        "20261201-162846-turn_wait_stalled-game-0003-v51-001.jpg": ("hand", 5, [0, 1, 2, 3, 4], "follow"),
        "20261201-163827-turn_wait_stalled-game-0005-v84-002.jpg": ("hand", 16, [], "follow"),
        "20261201-163852-turn_wait_stalled-game-0005-v87-003.jpg": ("hand", 15, [5], "follow"),
        "20261201-163901-turn_wait_stalled-game-0005-v90-004.jpg": ("hand", 14, [11], "lead"),
        "20261201-173512-settlement_wait_stalled-game-0003-v-2-001.jpg": ("blocking_reward", 0, [], ""),
        "20261202-124342-settlement_wait_stalled-game-0002-v-2-001.jpg": ("blocking_reward", 0, [], ""),
        "20261202-132443-pause_exit_scene-game-0011-v-2-002.jpg": ("promo_popup", 0, [], ""),
        "20261202-160908-settlement_wait_stalled-game-0010-v-2-001.jpg": ("promo_popup", 0, [], ""),
        "20261202-162449-turn_wait_stalled-game-0001-v9-001.jpg": ("hand", 27, [9, 10, 11, 12], "follow"),
        "20261202-163404-turn_wait_stalled-game-0003-v49-002.jpg": ("hand", 10, [], "lead"),
        "20261202-173023-turn_wait_stalled-game-0020-v21-003.jpg": ("hand", 20, [16, 17, 18, 19], "follow"),
        "20261202-174018-turn_wait_stalled-game-0023-v55-004.jpg": ("hand", 21, [16, 17, 18, 19, 20], "follow"),
        "20261203-021341-turn_wait_stalled-game-0026-v41-002.jpg": ("hand", 10, [], "lead"),
        "20261203-024846-turn_wait_stalled-game-0036-v57-003.jpg": ("hand", 10, [], "follow"),
        "20261203-072934-turn_wait_stalled-game-0121-v5-004.jpg": ("hand", 27, [], "follow"),
        "20261204-234910-turn_wait_stalled-game-0001-v12-001.jpg": ("hand", 23, [], "lead"),
        "20261204-234952-turn_wait_stalled-game-0001-v32-002.jpg": ("hand", 21, [4, 5, 6, 19, 20], "follow"),
        "20261204-235018-turn_wait_stalled-game-0001-v44-003.jpg": ("hand", 12, [2, 3, 4, 5, 6], "lead"),
        "20261204-235059-turn_wait_stalled-game-0001-v64-004.jpg": ("hand", 7, [1, 3, 4, 5, 6], "follow"),
    }
    expected_prefix_faces = {
        "20261201-162846-turn_wait_stalled-game-0003-v51-001.jpg": ["AC", "KC", "QC", "JC", "10C"],
        "20261201-163827-turn_wait_stalled-game-0005-v84-002.jpg": ["8H*", "8D", "8C", "8S", "8S"],
        "20261201-163852-turn_wait_stalled-game-0005-v87-003.jpg": ["8H*", "8D", "8C", "8S", "8S"],
        "20261201-163901-turn_wait_stalled-game-0005-v90-004.jpg": ["8H*", "8D", "8C", "8S", "8S"],
        "20261202-162449-turn_wait_stalled-game-0001-v9-001.jpg": ["BJ", "QH*", "QS", "AD", "KD"],
        "20261202-163404-turn_wait_stalled-game-0003-v49-002.jpg": ["BJ", "7H*", "JH", "JC", "JC"],
        "20261202-173023-turn_wait_stalled-game-0020-v21-003.jpg": ["RJ", "9D", "9C", "QH", "QD"],
        "20261202-174018-turn_wait_stalled-game-0023-v55-004.jpg": ["AC", "KH", "KC", "KC", "8H"],
        "20261203-021341-turn_wait_stalled-game-0026-v41-002.jpg": ["RJ", "QH*", "10H", "10H", "10C"],
        "20261203-024846-turn_wait_stalled-game-0036-v57-003.jpg": ["5H*", "5H*", "QD", "QS", "6H"],
        "20261203-072934-turn_wait_stalled-game-0121-v5-004.jpg": ["RJ", "BJ", "7H*", "7H*", "7C"],
        "20261204-234910-turn_wait_stalled-game-0001-v12-001.jpg": ["RJ", "BJ", "2H*", "2C", "2S"],
        "20261204-234952-turn_wait_stalled-game-0001-v32-002.jpg": ["RJ", "2H*", "2C", "2S", "AH"],
        "20261204-235018-turn_wait_stalled-game-0001-v44-003.jpg": ["RJ", "2H*", "KD", "KC", "KS"],
        "20261204-235059-turn_wait_stalled-game-0001-v64-004.jpg": ["RJ", "2H*", "9S", "7H", "6H"],
    }

    checked = 0
    jitter_checks = 0
    width_checks = 0
    min_btn_score = 1.0
    min_btn_detail = ""
    for name, (kind, exp_n, exp_raised, exp_layout) in expected.items():
        path = inc_dir / name
        if not path.is_file():
            continue
        checked += 1
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        # 1. Verify all 8 desktop window widths (900..1920) + button safety margin >= 0.83.
        for w in _DESKTOP_WIDTHS:
            width_checks += 1
            scaled = _resize_to_width(rgb, w)
            if kind == "ad_popup":
                sc = rem_det.detect_for_autoplay(scaled)
                if sc.reason != "settlement_ad_popup" or sc.button is None:
                    failures.append(f"{name}[w={w}]: expected settlement_ad_popup, got {sc}")
                continue
            if kind == "promo_popup":
                if rem_det.detect(scaled).reason != "blocking_dialog":
                    failures.append(f"{name}[w={w}]: standalone detect() must stay blocking_dialog")
                sc = rem_det.detect_for_autoplay(scaled)
                if sc.reason != "settlement_promo_popup" or sc.button is None:
                    failures.append(f"{name}[w={w}]: expected settlement_promo_popup, got {sc}")
                continue
            if kind == "blocking_reward":
                if rem_det.detect(scaled).reason != "blocking_dialog":
                    failures.append(f"{name}[w={w}]: standalone detect() must fail-closed as blocking_dialog")
                sc = rem_det.detect_for_autoplay(scaled)
                if sc.reason != "blocking_dialog" or sc.button is not None:
                    failures.append(f"{name}[w={w}]: reward modal must stay blocking_dialog without button, got {sc}")
                continue
            if kind == "settlement_switch":
                sc = rem_det.detect_for_autoplay(scaled)
                if sc.kind != "settlement" or sc.switch_button is None:
                    failures.append(f"{name}[w={w}]: expected verified settlement switch_button, got {sc}")
                continue
            btns_w = btn_det.detect(scaled)
            if btns_w.layout != exp_layout:
                failures.append(f"{name}[w={w}]: expected btn={exp_layout}, got {btns_w.layout}")
                continue
            scores_w = measure_button_scores(scaled)
            req_keys = (
                ("pass", "hint", "play")
                if exp_layout == "follow"
                else (("hint", "play") if exp_layout == "lead" else ("cant_beat",))
            )
            for rk in req_keys:
                pk, fill = scores_w.get(rk, (0.0, "other"))
                if pk < min_btn_score:
                    min_btn_score = pk
                    min_btn_detail = f"{name[:15]}[w={w}]:{rk}"
                if pk < _MIN_BUTTON_MARGIN or fill not in _BUTTON_VALID_FILLS[rk]:
                    failures.append(
                        f"{name}[w={w}] {rk}: margin fail score={pk:.3f} fill={fill} < {_MIN_BUTTON_MARGIN}"
                    )

        # 2. Verify sharpness & vertical-offset variants + hand consistency + subpixel jitter.
        variants = (
            ("native", rgb),
            ("sharp1330", _sharp_1330(rgb, strength=0.5, pad_top=0)),
            ("sharp1330_pt+2", _sharp_1330(rgb, strength=1.0, pad_top=2)),
            ("sharp1330_pt-2", _sharp_1330(rgb, strength=1.0, pad_top=-2)),
        )
        base_faces: list[str] | None = None
        for tag, frame in variants:
            if kind == "ad_popup":
                if tag in ("sharp1330_pt+2", "sharp1330_pt-2"):
                    continue
                sc = rem_det.detect_for_autoplay(frame)
                if sc.reason != "settlement_ad_popup" or sc.button is None:
                    failures.append(f"{name}[{tag}]: expected settlement_ad_popup, got {sc}")
                continue

            if kind == "promo_popup":
                if tag in ("sharp1330_pt+2", "sharp1330_pt-2"):
                    continue
                if rem_det.detect(frame).reason != "blocking_dialog":
                    failures.append(f"{name}[{tag}]: standalone detect() must fail-closed as blocking_dialog")
                sc = rem_det.detect_for_autoplay(frame)
                if sc.reason != "settlement_promo_popup" or sc.button is None or sc.button[3] > 280:
                    failures.append(f"{name}[{tag}]: expected upper-right settlement_promo_popup ×, got {sc}")
                continue

            if kind == "blocking_reward":
                if tag in ("sharp1330_pt+2", "sharp1330_pt-2"):
                    continue
                if rem_det.detect(frame).reason != "blocking_dialog":
                    failures.append(f"{name}[{tag}]: standalone detect() must fail-closed as blocking_dialog")
                sc = rem_det.detect_for_autoplay(frame)
                if sc.reason != "blocking_dialog" or sc.button is not None:
                    failures.append(f"{name}[{tag}]: reward modal must stay blocking_dialog without button, got {sc}")
                continue

            if kind == "settlement_switch":
                if tag in ("sharp1330_pt+2", "sharp1330_pt-2"):
                    continue
                sc = rem_det.detect_for_autoplay(frame)
                if sc.kind != "settlement" or sc.switch_button is None:
                    failures.append(f"{name}[{tag}]: expected verified settlement switch_button, got {sc}")
                continue

            btns = btn_det.detect(frame)
            if btns.layout != exp_layout:
                failures.append(f"{name}[{tag}]: expected btn={exp_layout}, got {btns.layout}")

            reading = hr.read(frame)
            if kind == "banner":
                if reading.readable or reading.wait_reason != "hand_obscured":
                    failures.append(f"{name}[{tag}]: expected hand_obscured, got {reading.wait_reason}")
                continue

            if not reading.readable or len(reading.cards) != exp_n:
                failures.append(
                    f"{name}[{tag}]: expected {exp_n} cards, got ok={reading.readable} "
                    f"n={len(reading.cards)} detail={diagnose_hand_failure(frame)}"
                )
                continue
            got_faces = [c.face for c in reading.cards]
            exp_prefix = expected_prefix_faces.get(name)
            if exp_prefix is not None and got_faces[: len(exp_prefix)] != exp_prefix:
                failures.append(
                    f"{name}[{tag}]: expected prefix {exp_prefix}, got {got_faces[: len(exp_prefix)]}"
                )
                continue
            if base_faces is None:
                base_faces = got_faces
            elif got_faces != base_faces:
                diff = [(i, a, b) for i, (a, b) in enumerate(zip(base_faces, got_faces)) if a != b]
                failures.append(f"{name}[{tag}]: face drift vs native baseline: {diff}")
                continue

            got_raised = [i for i, c in enumerate(reading.cards) if c.raised]
            if got_raised != exp_raised:
                failures.append(f"{name}[{tag}]: expected raised={exp_raised}, got {got_raised}")
                continue

            # On the native frame, enforce 0 wrong faces under +-1px subpixel jitter on every card.
            if tag == "native":
                win = _table(frame)
                if win is not None:
                    img = win.rgb
                    lo, hi = img.min(2), img.max(2)
                    p = (lo > 172) & (hi - lo < 30)
                    ext = _paper_extent(p)
                    rows_p = _card_rows(_card_top_surface(img, p), *ext) if ext else []
                    slots = _grid(ext[0], ext[1], _anchors(img, p, rows_p), p, img) if rows_p else []
                    for sidx, (sx, sy, _sr) in enumerate(slots or []):
                        exp_face = got_faces[sidx].removesuffix("*")
                        for dx in (-1, 0, 1):
                            for dy in (-1, 0, 1):
                                jitter_checks += 1
                                jf, _ = read_corner(img, sx + dx, sy + dy)
                                if jf and jf.removesuffix("*") != exp_face:
                                    failures.append(
                                        f"{name}: slot {sidx} ({exp_face}) flipped to {jf} at shift=({dx},{dy})"
                                    )

            # For raised-card incidents, verify closed-loop check_candidate + AutoPlayEngine emits 'play'.
            if exp_raised and tag in ("native", "sharp1330"):
                hand_codes = _faces_to_wire([c.printed for c in reading.cards])
                target_codes = tuple(hand_codes[i] for i in exp_raised)
                wild_lvl = 10
                for c in reading.cards:
                    if c.face.endswith("*"):
                        wild_lvl = _RANK_MAP[c.printed[:-1]]
                        break
                view = CanonicalPublicGameView(
                    session_id="s1", game_id="g1", state_version=1,
                    my_seat=0, current_seat=0, first_seat=0, partner_seat=2,
                    level=wild_lvl, trick=1, hand=hand_codes,
                    remaining=(len(hand_codes), 27, 27, 27),
                    public_history=(), lead_action=None, free_lead=(exp_layout == "lead"),
                )
                cand = AdviceCandidate(
                    cards=target_codes, kind="play", label="出牌",
                    score=1.0, score_kind="danks_v3_logit", rank=1,
                )
                sel = check_candidate(reading, cand, view)
                if sel.status != "match":
                    failures.append(f"{name}[{tag}]: post-select check_candidate={sel.status}")
                    continue
                now = [50.0]
                eng = AutoPlayEngine(clock=lambda: now[0])
                eng.set_running(True)
                eng.set_enabled(True)
                eng.set_turn(TurnContext("s1", "g1", 1, "r1", view.free_lead, "play", target_codes, "出牌"))
                rect = (0, 0, frame.shape[1], frame.shape[0])
                eng.observe(AutoPlayObservation(rect, 1, now[0], reading, sel, btns))
                now[0] += 0.1
                plan = eng.observe(AutoPlayObservation(rect, 2, now[0], reading, sel, btns))
                if plan is None or plan.kind != "play":
                    failures.append(f"{name}[{tag}]: expected play plan after raised cards, got {plan}")

    print(
        f"[{'PASS' if not failures else 'FAIL'}] Real incident corpus: "
        f"{checked} screenshots x 8 widths ({width_checks} checks, min_btn={min_btn_score:.3f}@{min_btn_detail}) "
        f"+ 4 sharpness/offset variants + {jitter_checks} subpixel jitter checks"
    )
    return failures


def _check_all_captures() -> list[str]:
    failures: list[str] = []
    cap_root = ROOT / "local_data" / "debug" / "captures"
    if not cap_root.is_dir():
        print("[SKIP] No local_data/debug/captures directory")
        return failures

    rules_source = _discover_dev_rules_source(app_paths()["root_dir"])
    total_caps = 0
    total_games = 0
    total_visual_confirms = 0
    for cap_dir in sorted(cap_root.iterdir()):
        fp = cap_dir / "frames.jsonl"
        if not fp.is_file():
            continue
        lines = fp.read_text(encoding="utf-8").splitlines()
        if not lines:
            continue
        total_caps += 1
        adapter = NormalExchangeLiveSubsetProvider(
            rules_source, allow_danks_opening=True, strongest_wild_declaration=True
        )
        adapter.bind_runtime_session(f"gate-{cap_dir.name}")
        eng = SessionEngine(
            session_id=f"gate-{cap_dir.name}",
            aggregate_parser=parse_aggregate,
            accepted_host=GAME_HOST,
            event_adapter=adapter.adapt_event,
            event_observer=adapter.observe_applied,
            reset_observer=adapter.reset_session,
            recover_paused_on_next_deal=True,
        )
        # First pass to discover true own seat per game (only for simulating when visual buttons appear).
        true_seats: dict[str, int] = {}
        probe_adapter = NormalExchangeLiveSubsetProvider(
            rules_source, allow_danks_opening=True, strongest_wild_declaration=True
        )
        probe_adapter.bind_runtime_session(f"probe-{cap_dir.name}")
        probe = SessionEngine(
            session_id=f"probe-{cap_dir.name}",
            aggregate_parser=parse_aggregate,
            accepted_host=GAME_HOST,
            event_adapter=probe_adapter.adapt_event,
            event_observer=probe_adapter.observe_applied,
            reset_observer=probe_adapter.reset_session,
            recover_paused_on_next_deal=True,
        )
        parsed_frames = []
        for line in lines:
            row = json.loads(line)
            sf = SourceFrame(
                host=row["host"], received_at=row["received_at"],
                connection_id=row["connection_id"], sequence=row["sequence"],
                direction=row["direction"], payload=base64.b64decode(row["payload_b64"]),
            )
            parsed_frames.append(sf)
            probe.feed(sf)
            if probe.state is not None and probe.state.my_seat in range(4):
                true_seats[probe.state.game_id] = probe.state.my_seat

        seen_games: set[str] = set()
        for sf in parsed_frames:
            eng.feed(sf)
            st = eng.state
            if st is not None:
                seen_games.add(st.game_id)
            if st is not None and st.phase == "active" and st.my_seat == -1:
                if st.current_seat == true_seats.get(st.game_id):
                    ups = eng.confirm_my_seat_from_active_turn(
                        expected_game_id=st.game_id,
                        expected_state_version=st.state_version,
                        expected_free_lead=st.free_lead,
                        captured_at=sf.received_at,
                    )
                    obs_list = [u.observation for u in ups if u.kind == "observation"]
                    if not obs_list or project_trusted_replay_facts(obs_list[0], adapter) is None:
                        failures.append(f"capture {cap_dir.name} {st.game_id}: visual confirm failed trusted projection")
                    total_visual_confirms += 1
            if eng.paused:
                failures.append(f"capture {cap_dir.name}: paused ({eng._paused_reason})")
                break
        total_games += len(seen_games)

    if total_caps > 0 and total_games == 0:
        failures.append("local captures replay found 0 active games")
    print(
        f"[{'PASS' if not failures else 'FAIL'}] Local captures replay: "
        f"{total_caps} captures, {total_games} games, {total_visual_confirms} missing-3019 visual confirms verified"
    )
    return failures


def _run_cmd(label: str, cmd: list[str], *, env: dict[str, str] | None = None) -> list[str]:
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    ok = proc.returncode == 0
    print(f"[{'PASS' if ok else 'FAIL'}] {label}")
    if not ok:
        tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-12:]
        return [f"{label} failed (rc={proc.returncode}): " + " | ".join(tail)]
    return []


def main() -> int:
    all_failures: list[str] = []
    all_failures.extend(_check_real_incidents())
    all_failures.extend(_check_all_captures())
    all_failures.extend(
        _run_cmd(
            "Parametric closed-loop select->raise->play matrix",
            [sys.executable, "-m", "pytest", "tests/vision/test_autoplay_closed_loop.py", "-q"],
        )
    )
    if Path("E:/obs-video").is_dir():
        all_failures.extend(
            _run_cmd(
                "Real OBS video button & settlement regressions",
                [sys.executable, "-m", "pytest", "tests/vision/test_play_buttons.py", "-m", "local_capture", "-q"],
            )
        )
        all_failures.extend(
            _run_cmd(
                "Full primary & intermediate OBS shadow auto-play replay",
                [sys.executable, "-B", str(ROOT / "scripts" / "replay_shadow_autoplay.py")],
            )
        )
    else:
        print("[SKIP] E:/obs-video not mounted")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "guance", "--exit-after", "2.5"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    smoke_ok = proc.returncode == 0 and not proc.stderr.strip()
    print(f"[{'PASS' if smoke_ok else 'FAIL'}] Desktop silent launch & clean exit (--exit-after 2.5)")
    if not smoke_ok:
        all_failures.append(f"desktop smoke failed: rc={proc.returncode} stderr={proc.stderr.strip()[:200]}")

    if all_failures:
        print("\nREADINESS GATE FAILED:")
        for item in all_failures:
            print(" -", item)
        return 1
    print("\nALL AUTOPLAY READINESS GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
