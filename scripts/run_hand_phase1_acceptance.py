r"""Prepare and run the offline Phase 1 hand-review evidence timeline (Windows, Python 3.12).

From the repository root, choose a new output directory for each preparation.

    python -B scripts/run_hand_phase1_acceptance.py --out "$env:TEMP\guance-hand-first" --exe release/Guance/Guance.exe
    python -B scripts/run_hand_phase1_acceptance.py --out "$env:TEMP\guance-hand-source" --source

Without --exe or --source the command only prepares private-input/manifest.json.
Independent QA can reuse those exact bytes with a new report and compare hashes.
For a Windows GUI executable use Start-Process -Wait or the generator's --exe.

    $bin = (Resolve-Path release/Guance/Guance.exe).Path
    $dir = "$env:TEMP\guance-hand-first"
    $p = Start-Process $bin -Wait -PassThru -ArgumentList "--hand-review-replay `"$dir\private-input\manifest.json`" --hand-review-report `"$dir\qa.json`""
    $p.ExitCode

The generator pins the historical synthetic lead JSON, its three recorded PNGs,
and frame D07 in the frozen replay ZIP. Keep private-input local. The portable
outputs are report.json and the adjacent hand-replay-* directory it references.
Only the application process opens Qt or launches inference. In a frozen run
the shipped Guance.exe handles both the GUI and --model-worker, using its own
catalog. --source uses this Python interpreter/source catalog for both processes.

The manifest's ready/pause/reconnect deliver runtime phases. observe/away
deliver a projection of a named public position or a same-hand other turn.
infer computes and publishes fresh advice. repeat redelivers its original UI
sequence, late delivers the old identity with a fresh sequence, and timeout
injects a labelled failure of a prior request. choose uses a zero-based index.
frame/scaled deliver a pinned image at 100% / 75%. Each confirmation pair
submits the same saved image twice, awaiting both completions individually.
window emits an offline source notification. mark, restart, diagnostics and
export use a fresh session over the same temporary case directory. screenshot
grabs only the production QML root. Completed steps include the observed
status, faces, actual/target slots, frame sequence and any failed expectations.

Operating bounds are 8 seconds per frame, 60 seconds for worker load, 20 for a
recommendation and 180 for the timeline. The launcher adds a 30-second shutdown
allowance. A failed run preserves its report and completed screenshots. Retry
with the same private-input and a new report filename to preserve earlier evidence.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from guance.contracts import decode_canonical_advice
from guance.hand_replay import MAX_SECONDS, SCHEMA, digest_file, local_path, ranks_digest
from guance.public_state_contract import PublicDeclaration


EVIDENCE = Path(r"E:\guance-obs-20261122-163721\evidence\hand-reader-20261126")
LEAD_SHA256 = "5a7a8f4061a29dfb9ae5910259ac4c6ca94bff20937bb6acc2d9fbda86551ef2"
ZIP_SHA256 = "86c101e107e4c6c598568763fae93b0870ba241780a763d755be15d51a0c04b6"
D07_SHA256 = "2c73336c78d0f8a3ca4c1b42a3de05063249d18a030cf72c6541d617d363453f"
FACES = ["5C", "5C", "5S", "5S", "JD"]


def timeline():
    steps = []

    def add(name, op, arg=None, **expect):
        step = {"id": name, "op": op}
        if arg is not None:
            step["arg"] = arg
        if expect:
            step["expect"] = expect
        steps.append(step)

    def pair(name, frame, selected, target, *, op="frame", comparison="mismatch", status="ready"):
        add(name + "-first", op, frame)
        add(name, op, frame, faces=FACES, selected_slots=selected, target_slots=target,
            status=status, comparison=comparison)

    clear = {"target_slots": [], "target_faces": []}
    no_advice = {**clear, "advice_visible": False}
    add("running", "ready", phase="ready")
    add("five-card-own-turn", "observe", "lead", my_turn=True, **no_advice)
    add("lead-cpu", "infer", "lead", candidate_count=5, advice_visible=True)
    pair("before-stable", "before", [], [5])
    add("lead-screen", "screenshot")
    add("choose-four-fives", "choose", 1, target_slots=[1, 2, 3, 4])
    pair("first-club-raised", "raised", [1], [1, 2, 3, 4])
    add("raised-screen", "screenshot")
    add("duplicate-advice", "repeat", "lead-cpu", selected_slots=[1], target_slots=[1, 2, 3, 4])
    pair("club-released", "released", [], [1, 2, 3, 4])
    add("new-lead-request", "infer", "lead", advice_visible=True)
    pair("new-lead-display", "before", [], [5])
    add("choose-spade-pair", "choose", 4, target_slots=[3, 4])
    add("older-same-turn", "repeat", "lead-cpu", candidate_index=4, target_slots=[3, 4])
    add("same-hand-other-turn", "away", "lead", my_turn=False, **no_advice)
    add("late-other-turn", "late", "lead-cpu", **no_advice)
    add("same-hand-follow", "observe", "follow", my_turn=True, **no_advice)
    add("late-prior-version", "late", "lead-cpu", **no_advice)
    add("follow-cpu", "infer", "follow", candidate_count=5, advice_visible=True)
    pair("follow-before", "before", [], [5])
    add("choose-club-five", "choose", 4, target_slots=[1])
    pair("one-raised-match", "raised", [1], [1], comparison="match")
    add("matched-screen", "screenshot")
    add("mark-match", "mark")
    add("choose-pass", "choose", 1, target_slots=[])
    pair("pass-release", "released", [], [], status="pass", comparison="match")
    add("lost-window", "window", "waiting_window", **clear)
    add("choose-jack", "choose", 0, **clear)
    pair("reacquired", "before", [], [5])
    add("resizing-window", "window", "resizing", **clear)
    pair("smaller-window", "before", [], [5], op="scaled")
    add("frozen-d07", "frame", "occluded", **clear)
    add("occluded-stable", "frame", "occluded", reason="hand_obscured", **clear)
    add("occlusion-screen", "screenshot")
    pair("recovered", "released", [], [5])
    add("timeout-turn", "observe", "timeout-turn", my_turn=True, **no_advice)
    add("timeout-turn-cpu", "infer", "timeout-turn", advice_visible=True)
    add("injected-model-timeout", "timeout", "timeout-turn-cpu", candidate_count=0, **no_advice)
    add("mark-timeout", "mark")
    add("late-before-timeout", "repeat", "timeout-turn-cpu", **no_advice)
    add("stopped", "pause", phase="stopped", **no_advice)
    add("late-while-stopped", "late", "follow-cpu", **no_advice)
    add("reconnecting", "reconnect", phase="waiting", **no_advice)
    add("running-again", "ready")
    add("new-game", "observe", "new-game", my_turn=True, **no_advice)
    add("late-other-game", "late", "lead-cpu", **no_advice)
    add("new-game-cpu", "infer", "new-game", advice_visible=True)
    pair("new-game-stable", "released", [], [5])
    add("reopen-saved-cases", "restart", **no_advice)
    add("open-diagnostics", "diagnostics")
    add("export-earlier-game", "export", "mark-match")
    add("export-timeout", "export", "mark-timeout")
    add("case-list-screen", "screenshot")
    return steps


def positions(reference):
    view, facts = reference["view"], reference["declared_facts"]
    lead = {"view": view, "declared_facts": facts,
            "ranks_sha256": ranks_digest(decode_canonical_advice(reference["result"]))}
    # Independent synthetic follow branch. Seat 1 beats the preceding 8 with
    # a declared 9D at the end of the last trick, returning play to seat 0.
    nine = 0x49
    last = {**view["public_history"][-1], "kind": "play", "cards": [nine], "combo_type": 1}
    declaration = PublicDeclaration("SINGLE", (9,), 9, None, 1, (nine,),
                                    canonical_action_cards=(nine,))
    follow = {
        "view": {**view, "state_version": view["state_version"] + 2, "free_lead": False,
                 "trick": last["trick"], "public_history": [*view["public_history"][:-1], last],
                 "lead_action": last, "remaining": [5, 26, 27, 27]},
        "declared_facts": {**facts, "current_winning_declaration": {
            "status": "known", "declaration": declaration.to_dict()}},
    }
    return {"lead": lead, "follow": follow,
            "timeout-turn": {**follow, "view": {**follow["view"], "state_version": view["state_version"] + 3}},
            "new-game": {**lead, "view": {**view, "game_id": "offline-second-game"}}}


def prepare(evidence, archive, out):
    reference = evidence / "five-card-synthetic-lead-danks.json"
    if digest_file(reference) != LEAD_SHA256 or digest_file(archive) != ZIP_SHA256:
        raise ValueError("historical reference or replay ZIP SHA-256 mismatch")
    saved = json.loads(reference.read_text(encoding="utf-8-sig"))
    images = {name: (evidence / f"live-hand-20261126-205836-{name}.png").read_bytes()
              for name in ("before", "raised", "released")}
    with ZipFile(archive) as z:
        images["occluded"] = z.read("frames/D07.png")
    hashes = {name: sha256(data).hexdigest() for name, data in images.items()}
    if hashes != {**saved["source_sha256"], "occluded": D07_SHA256}:
        raise ValueError("historical full-frame PNG SHA-256 mismatch")
    manifest = {"schema": SCHEMA, "provenance": {"lead_reference": LEAD_SHA256, "frozen_zip": ZIP_SHA256},
                "positions": positions(saved), "frames": hashes, "steps": timeline()}
    out.mkdir(parents=True, exist_ok=False)
    private = out / "private-input"
    private.mkdir()
    for name, data in images.items():
        (private / (name + ".png")).write_bytes(data)
    path = private / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="new private working directory")
    parser.add_argument("--evidence", type=Path, default=EVIDENCE, help="relocated hand-reader evidence")
    parser.add_argument("--archive", type=Path, help="relocated frozen selection-state input ZIP")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--exe", type=Path, help="candidate Guance.exe with hand replay entry")
    mode.add_argument("--source", action="store_true", help="exercise the source CLI and source worker")
    args = parser.parse_args(argv)
    try:
        out, evidence = local_path(args.out), local_path(args.evidence)
        archive = local_path(args.archive or evidence.parent / "selection-state-inputs-20261126.zip")
        if args.exe:
            args.exe = local_path(args.exe)
        if args.exe and not args.exe.is_file():
            parser.error("candidate executable missing")
        if args.exe:
            help_output = subprocess.run([str(args.exe.resolve()), "--help"], capture_output=True,
                                         stdin=subprocess.DEVNULL, timeout=15)
            if help_output.returncode or any(flag not in help_output.stdout for flag in
                                             (b"--hand-review-replay", b"--hand-review-report")):
                raise ValueError("candidate CLI does not advertise both hand replay flags")
        manifest = prepare(evidence, archive, out)
        print(f"Prepared {manifest}", flush=True)
        if args.exe is None and not args.source:
            return 0
        command = [str(args.exe.resolve())] if args.exe else [sys.executable, "-B", "-m", "guance"]
        env = {**os.environ, "QT_QPA_PLATFORM": "offscreen", "QT_QUICK_BACKEND": "software",
               "PYTHONDONTWRITEBYTECODE": "1"}
        if args.source:
            env["PYTHONPATH"] = str(ROOT / "src")
        report = out / "report.json"
        process = subprocess.run([*command, "--hand-review-replay", str(manifest),
                                  "--hand-review-report", str(report)], cwd=out, env=env,
                                 stdin=subprocess.DEVNULL, timeout=MAX_SECONDS + 30)
        if not report.is_file():
            raise ValueError(f"candidate exited {process.returncode} without a replay report")
        result = json.loads(report.read_text(encoding="utf-8"))
        print(f"{result['status']} | {len(result['steps'])} steps | {report}")
        if process.returncode or result["status"] != "passed":
            return 2
        if (result["frozen"] != bool(args.exe) or result["manifest_sha256"] != digest_file(manifest)
                or result["executable_sha256"] != digest_file(Path(command[0]))):
            raise ValueError("executed binary or manifest fingerprint mismatch")
        return 0
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
