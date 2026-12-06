"""Run the read-only recognizer first, then score its saved predictions separately."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guance.application.hand_review import HandReading, VisibleCard, check_selection


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_images(archive, output):
    import cv2
    import numpy as np
    from guance.infrastructure.vision.hand import HandReader

    reader = HandReader()
    predictions = {}
    with ZipFile(archive) as stream:
        for item in json.loads(stream.read("inputs.json"))["frames"]:
            identity = item["frame_id"]
            if identity in predictions:
                raise ValueError("Duplicate frame ID in inputs")
            data = stream.read(item["image"])
            bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Cannot decode {identity}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            start = perf_counter()
            result = reader.read(rgb)
            predictions[identity] = {
                "sha256": sha256(data).hexdigest(),
                "size": [rgb.shape[1], rgb.shape[0]],
                "elapsed_ms": round((perf_counter() - start) * 1000, 2),
                "wait_reason": result.wait_reason,
                "cards": [
                    {"face": c.face, "raised": c.raised, "corner": list(c.corner)}
                    for c in result.cards
                ],
            }
    save(output, predictions)
    print(f"Read {len(predictions)} full frames.")


def score(predictions_path, key_path, output):
    predictions = load(predictions_path)
    cases = load(key_path)["reference"]
    ids = {row["frame_id"] for row in cases}
    if len(ids) != len(cases) or ids != set(predictions):
        raise ValueError("Frame IDs must match exactly")
    counts = Counter()
    details = []
    for case in cases:
        identity = case["frame_id"]
        saved = predictions[identity]
        if saved["sha256"] != case["sha256"]:
            raise ValueError(f"Frame fingerprint mismatch: {identity}")
        result = HandReading(
            tuple(VisibleCard(c["face"], c["raised"], tuple(c["corner"])) for c in saved["cards"]),
            saved["wait_reason"],
        )
        truth = case["answer"]
        clear = truth["status"] == "readable"
        wanted = truth["hand_faces"] if clear else []
        lifted = truth["selected_slots_1based"] if clear else []
        actual = [c.face for c in result.cards]
        selected = [i + 1 for i, c in enumerate(result.cards) if c.raised]
        w, h = saved["size"]
        boxes = [c.corner for c in result.cards]
        inside = all(0 <= l < r <= w and 0 <= t < b <= h for l, t, r, b in boxes)
        ordered = all(a[0] < b[0] for a, b in zip(boxes, boxes[1:]))
        hand_ok = (
            result.readable == clear
            and actual == wanted
            and selected == lifted
            and inside
            and ordered
        )
        checks = []
        for q in case["checks_after_detection"]:
            verdict = check_selection(result, q["candidate_faces"])
            passed = verdict.status == q["expected"]
            if q["expected"] in ("match", "mismatch"):
                slots = verdict.target_slots
                valid_slots = len(set(slots)) == len(slots) and all(
                    0 <= i < len(wanted) for i in slots
                )
                required = Counter(f.removesuffix("*") for f in q["candidate_faces"])
                raised_faces = Counter(wanted[i - 1].removesuffix("*") for i in lifted)
                passed &= hand_ok and valid_slots
                if valid_slots:
                    passed &= Counter(wanted[i].removesuffix("*") for i in slots) == required
                passed &= Counter(verdict.extra) == raised_faces - required
                passed &= Counter(verdict.missing) == required - raised_faces
            else:
                passed &= not verdict.target_slots
            counts["target_checks"] += 1
            counts["targets_passed"] += passed
            checks.append(
                {
                    "source": q["source"],
                    "expected": q["expected"],
                    "actual": verdict.status,
                    "passed": passed,
                }
            )
        group = "readable" if clear else "wait"
        counts[group + "_frames"] += 1
        counts[group + "_passed"] += hand_ok
        details.append(
            {
                "frame": identity,
                "passed": hand_ok,
                "predicted": actual,
                "expected": wanted,
                "selected": selected,
                "expected_selected": lifted,
                "wait_reason": result.wait_reason,
                "checks": checks,
            }
        )
    ok = all(row["passed"] and all(c["passed"] for c in row["checks"]) for row in details)
    save(output, {"passed": ok, "counts": counts, "frames": details})
    print(json.dumps({"passed": ok, "counts": counts}, ensure_ascii=False))
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    read = cmd.add_parser("read")
    read.add_argument("archive", type=Path)
    read.add_argument("predictions", type=Path)
    evaluate = cmd.add_parser("score")
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("key", type=Path)
    evaluate.add_argument("report", type=Path)
    options = parser.parse_args()
    if options.action == "read":
        read_images(options.archive, options.predictions)
        return 0
    return score(options.predictions, options.key, options.report)


if __name__ == "__main__":
    raise SystemExit(main())
