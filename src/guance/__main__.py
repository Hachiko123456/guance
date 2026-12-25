"""CLI composition entry. Helper dispatch happens before importing Qt."""
from __future__ import annotations

import argparse
import os


def main() -> int:
    parser = argparse.ArgumentParser(prog="guance")
    parser.add_argument("--model-worker", action="store_true")
    parser.add_argument("--model-bundle", default="")
    parser.add_argument("--weights", default="", help="legacy model-source alias")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--screenshot", default="")
    parser.add_argument("--exit-after", type=float, default=0)
    parser.add_argument("--version", action="store_true")
    parser.add_argument(
        "--frozen-smoke", action="store_true",
        help="run a bounded no-network Qt/QML startup smoke for package acceptance",
    )
    parser.add_argument("--smoke-report", default="")
    parser.add_argument(
        "--self-test-model", action="store_true",
        help="run headless end-to-end model & runtime self-test via real --model-worker",
    )
    parser.add_argument("--self-test-report", default="")
    parser.add_argument("--hand-review-replay", metavar="MANIFEST")
    parser.add_argument("--hand-review-report", metavar="JSON")
    parser.add_argument("--rematch-audit", metavar="MANIFEST")
    parser.add_argument("--rematch-report", metavar="JSON")
    parser.add_argument("--case-batch", nargs="+", metavar="ZIP")
    parser.add_argument("--case-batch-report", metavar="JSON")
    parser.add_argument(
        "--smoke-state", choices=("default", "demo", "unavailable", "error"),
        default="default",
    )
    parser.add_argument(
        "--smoke-theme", choices=("system", "light", "dark"), default="system",
    )
    args, extra = parser.parse_known_args()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, str(max(1, min(args.threads, 4))))
    if args.version:
        from guance import __version__
        print(__version__)
        return 0
    if args.model_worker:
        from guance.infrastructure.model.worker import run
        return run(args.model_bundle or args.weights, args.threads,
                   requested_device=args.device)
    if args.self_test_model:
        from guance.model_self_test import run_model_self_test
        return run_model_self_test(
            bundle_override=(args.model_bundle or args.weights or None),
            threads=max(args.threads, 4),
            requested_device=args.device,
            report_path=(args.self_test_report or None),
        )
    if args.case_batch or args.case_batch_report:
        if not args.case_batch or not args.case_batch_report or len(args.case_batch) > 8:
            parser.error("provide one to eight --case-batch ZIP files and a --case-batch-report")
        from pathlib import Path, PureWindowsPath
        import json
        from guance.application.case_batch import recompute_cases
        from guance.config import project_root
        from guance.infrastructure.model.package_assets import DANKS_BUNDLE_DIR_NAME

        if any(PureWindowsPath(p).drive.startswith("\\\\") for p in [*args.case_batch, args.case_batch_report]):
            parser.error("use local files for offline case recomputation")
        archives = [Path(p).resolve() for p in args.case_batch]
        report = Path(args.case_batch_report).resolve()
        if report in archives or report.suffix.lower() != ".json":
            parser.error("the output must be a separate JSON report")
        bundle = project_root() / "data" / "models" / "catalog" / DANKS_BUNDLE_DIR_NAME
        result = recompute_cases(archives, bundle=bundle)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0
    if args.rematch_audit or args.rematch_report:
        if not (args.rematch_audit and args.rematch_report):
            parser.error("rematch audit requires a local manifest and an output report")
        from pathlib import Path
        from guance.rematch_replay import run
        return run(Path(args.rematch_audit), Path(args.rematch_report))
    if args.hand_review_replay or args.hand_review_report:
        if not (args.hand_review_replay and args.hand_review_report):
            parser.error("hand review replay requires both a manifest and an output report")
        from pathlib import Path
        from guance.hand_replay import run
        return run(Path(args.hand_review_replay), Path(args.hand_review_report))
    from guance.config import configure_qt_cache_env

    configure_qt_cache_env()
    from guance.bootstrap import run_gui
    return run_gui(args, extra)


if __name__ == "__main__":
    # Frozen-package multiprocessing: the DanKS V3 partition precompute spawns
    # worker processes; freeze_support intercepts the spawned child bootstrap
    # before the GUI/worker entry runs (no-op unfrozen and on non-Windows).
    import multiprocessing

    multiprocessing.freeze_support()
    raise SystemExit(main())
