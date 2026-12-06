"""Run the marked five-card incident through the ordinary viewer and CPU worker offline."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

from run_hand_phase1_acceptance import EVIDENCE, ROOT, prepare


def timeline():
    steps = []

    def add(label, op, arg=None, **expected):
        row = {"id": label, "op": op}
        if arg is not None:
            row["arg"] = arg
        if expected:
            row["expect"] = expected
        steps.append(row)

    def stable(label, frame, slots):
        add(label + "-first", "frame", frame)
        add(label, "frame", frame, selected_slots=slots, target_slots=[5], status="ready")

    add("active", "ready")
    add("own-turn", "observe", "lead")
    add("danks-real", "infer", "lead", candidate_count=5)
    stable("unselected", "before", [])
    add("pre-window", "hold", {"frame": "before", "seconds": 15})
    stable("wrong-five", "raised", [1])
    add("mark-disagreement", "mark")
    add("after-mark-still-raised", "hold", {"frame": "raised", "seconds": 2})
    stable("cancelled", "released", [])
    add("post-window", "hold", {"frame": "released", "seconds": 5})
    add("turn-finished", "away", "lead", target_slots=[])
    add("reopen", "restart")
    add("diagnostics-page", "diagnostics")
    add("read-mark", "summary", "mark-disagreement")
    add("chinese-page", "screenshot")
    add("run-batch", "batch")
    add("after-batch-screen", "screenshot")
    add("issue", "export", "mark-disagreement")
    add("export-same-case-again", "export", "mark-disagreement")
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--evidence", default=EVIDENCE, type=Path)
    parser.add_argument("--exe", type=Path)
    opts = parser.parse_args()
    out, evidence = opts.out.resolve(), opts.evidence.resolve()
    archive = evidence.parent / "selection-state-inputs-20261126.zip"
    manifest = prepare(evidence, archive, out)
    source = json.loads(manifest.read_text(encoding="utf-8"))
    source["steps"] = timeline()
    manifest.write_text(json.dumps(source, ensure_ascii=False), encoding="utf-8")
    report = out / "report.json"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    if opts.exe:
        command = [str(opts.exe.resolve(strict=True))]
    else:
        env["PYTHONPATH"] = str(ROOT / "src")
        command = [sys.executable, "-B", "-m", "guance"]
    proc = subprocess.run([*command, "--hand-review-replay", str(manifest),
                           "--hand-review-report", str(report)], cwd=out, env=env, timeout=180)
    actual = json.loads(report.read_text(encoding="utf-8"))
    if proc.returncode or actual.get("status") != "passed":
        print(actual.get("error", "offline replay failed"), file=sys.stderr)
        return 1
    rows = {v["id"]: v for v in actual["steps"]}
    summary = rows["read-mark"]["summary"]
    assert "方块J" in summary["recommendation"] and "梅花5" in summary["selection"], summary
    assert rows["run-batch"]["batch"]["rows"][0]["status"] == "match"
    assert rows["run-batch"]["ui_pulses"] >= 5
    emitted = out / rows["issue"]["artifact"]["path"]
    repeated = out / rows["export-same-case-again"]["artifact"]["path"]
    assert emitted.read_bytes() == repeated.read_bytes()
    with ZipFile(emitted) as z:
        m = json.loads(z.read("manifest.json"))
        human = z.read("摘要.txt").decode("utf-8-sig")
        assert all(value in human for value in summary.values() if value)
        incidents = m["capture_window"]["triggers"]
        mark = next(w for w in incidents if w["cause"] == "mark")
        assert mark["observed_pre_ms"] >= 12000 and mark["observed_post_ms"] >= 3500, mark
        assert any(v["role"] == "before" for v in mark["frames"]), mark
        assert any(v["role"] == "after" for v in mark["frames"]), mark
        assert emitted.stat().st_size <= 4 * 1024 * 1024 and len(m["frames"]) <= 6
    verdict = {"passed": True, "steps": len(rows), "frozen": actual["frozen"],
               "exe_sha256": actual["executable_sha256"], "summary": summary,
               "batch_status": rows["run-batch"]["batch"]["rows"][0]["status"],
               "ui_pulses": rows["run-batch"]["ui_pulses"],
               "ui_timer_p95_ms": rows["run-batch"]["ui_timer_p95_ms"],
               "ui_timer_max_ms": rows["run-batch"]["ui_timer_max_ms"],
               "pre_ms": mark["observed_pre_ms"], "post_ms": mark["observed_post_ms"],
               "zip": str(emitted.relative_to(out)), "bytes": emitted.stat().st_size,
               "sha256": hashlib.sha256(emitted.read_bytes()).hexdigest()}
    (out / "phase2-verdict.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Passed {len(rows)} steps. Sample {emitted.name}, {emitted.stat().st_size} bytes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
