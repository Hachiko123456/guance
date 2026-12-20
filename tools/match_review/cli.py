"""CLI entry point for `python -m tools.match_review` (manual file-handoff first)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

from .analyzer import (
    analyze_game,
    compute_l1_batch_summary,
    render_l1_markdown_report,
    render_l1_metrics_csv,
)
from .models import (
    DIMENSIONS,
    MATERIAL_VERSION,
    RULES_VERSION,
    SCHEMA_VERSION,
    TAXONOMY_VERSION,
    TOOL_VERSION,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    read_json,
    read_jsonl,
    utc_now_iso,
)
from .pack_a import build_model_a_packs, import_model_a_results
from .pack_b import (
    build_model_b_blind_packs,
    build_model_b_reveal_packs,
    import_model_b_blind,
    import_model_b_reveal,
)
from .reader import load_prior_watermarks, scan_replays
from .report import compare_batches, finalize_batch

DEFAULT_REPLAYS_DIR = Path("local_data/replays")
DEFAULT_DB_PATH = Path("local_data/data/guance.db")
DEFAULT_OUTPUT_ROOT = Path("reports/guance_analysis")


def _default_batch_id() -> str:
    return "batch_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _resolve_batch_dir(batch_arg: str, output_root: Path) -> Path:
    p = Path(batch_arg)
    if (p / "manifest.json").is_file():
        return p
    candidate = output_root / batch_arg
    if (candidate / "manifest.json").is_file():
        return candidate
    raise FileNotFoundError(f"Batch not found: {batch_arg!r} (looked in {p} and {candidate})")


def _load_timelines(batch_dir: Path) -> dict[str, list[dict[str, Any]]]:
    rows = read_jsonl(batch_dir / "01_data" / "timelines.jsonl")
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        out[r["game_uid"]].append(r)
    for guid in out:
        out[guid].sort(key=lambda x: int(x["step"]))
    return out


def _cmd_analyze(args: argparse.Namespace) -> int:
    output_root = Path(args.output_root)
    sources: list[tuple[str, Path]] = []
    if args.source:
        for idx, raw in enumerate(args.source, start=1):
            if "=" in raw:
                sid, spath = raw.split("=", 1)
                sources.append((sid.strip() or f"src{idx}", Path(spath.strip())))
            else:
                sources.append((f"src{idx}", Path(raw)))
    else:
        sources.append(("local", Path(args.replays_dir)))

    db_path = Path(args.db) if args.db else (DEFAULT_DB_PATH if DEFAULT_DB_PATH.is_file() else None)
    prior_wm = load_prior_watermarks(output_root) if args.new else {}

    scan = scan_replays(
        sources,
        db_path=db_path,
        prior_watermarks=prior_wm,
        only_new=bool(args.new),
        session_filter=args.session or "",
        model_filter=args.model or "",
        room_filter=args.room or "",
        since_iso=args.since or "",
        until_iso=args.until or "",
        include_unsettled=bool(args.include_unsettled),
        limit=args.limit,
        latest=bool(args.latest),
    )

    if not scan.selected:
        summary = {
            "status": "no_new_games",
            "total_files_scanned": scan.total_files_scanned,
            "skipped_existing": len(scan.skipped_existing),
            "pending_unsettled": len(scan.pending_unsettled),
            "anomalies": len(scan.anomalies),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    batch_id = args.batch_id or _default_batch_id()
    batch_dir = output_root / batch_id
    if (batch_dir / "manifest.json").exists():
        raise FileExistsError(f"Batch directory already exists: {batch_dir} (old batches are read-only)")

    games: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    timeline_rows: list[dict[str, Any]] = []
    timelines_by_game: dict[str, list[dict[str, Any]]] = {}
    all_anomalies = list(scan.anomalies)
    watermarks: dict[str, str] = {}

    for loaded in scan.selected:
        ga = analyze_game(loaded)
        games.append(ga.game_summary)
        decisions.extend(ga.decisions)
        timelines_by_game[loaded.game_uid] = ga.timeline
        for t in ga.timeline:
            timeline_rows.append({"game_uid": loaded.game_uid, **t})
        all_anomalies.extend(ga.anomalies)
        watermarks[loaded.game_uid] = loaded.content_sha256

    l1_summary = compute_l1_batch_summary(games, decisions)
    l1_csv = render_l1_metrics_csv(l1_summary)
    l1_md = render_l1_markdown_report(batch_id, l1_summary, games)

    # Write 01_data & 02_metrics
    atomic_write_jsonl(batch_dir / "01_data" / "games.jsonl", games)
    atomic_write_jsonl(batch_dir / "01_data" / "decisions.jsonl", decisions)
    atomic_write_jsonl(batch_dir / "01_data" / "timelines.jsonl", timeline_rows)
    atomic_write_jsonl(batch_dir / "01_data" / "pending_unsettled.jsonl", scan.pending_unsettled)
    atomic_write_jsonl(batch_dir / "01_data" / "anomalies.jsonl", all_anomalies)

    atomic_write_json(batch_dir / "02_metrics" / "l1_summary.json", l1_summary)
    atomic_write_text(batch_dir / "02_metrics" / "l1_metrics.csv", l1_csv)
    atomic_write_text(batch_dir / "02_metrics" / "l1_report.md", l1_md)
    atomic_write_json(batch_dir / "02_metrics" / "dimensions_catalog.json", {
        k: {
            "code": v.code, "name": v.name, "opportunity": v.opportunity,
            "l1_hard_flags": v.l1_hard_flags, "l2_llm_focus": v.l2_llm_focus,
        }
        for k, v in DIMENSIONS.items()
    })

    # Write 03_model_A manual-upload shards
    a_shards = build_model_a_packs(
        batch_dir=batch_dir,
        batch_id=batch_id,
        games=games,
        decisions=decisions,
        timelines_by_game=timelines_by_game,
        games_per_shard=int(args.shard_games),
    )

    manifest = {
        "batch_id": batch_id,
        "created_at": utc_now_iso(),
        "tool_version": TOOL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "rules_version": RULES_VERSION,
        "taxonomy_version": TAXONOMY_VERSION,
        "material_version": MATERIAL_VERSION,
        "stage": "awaiting_model_a",
        "sources": [{"source_id": sid, "path": str(p)} for sid, p in sources],
        "filters": {
            "new_only": bool(args.new),
            "session": args.session or "",
            "model": args.model or "",
            "room": args.room or "",
            "since": args.since or "",
            "until": args.until or "",
            "limit": args.limit,
        },
        "counts": {
            "files_scanned": scan.total_files_scanned,
            "games_selected": len(games),
            "independent_match_groups": l1_summary["overview"]["independent_match_groups"],
            "own_decisions": len(decisions),
            "own_non_forced": l1_summary["overview"]["own_non_forced_decisions"],
            "pending_unsettled": len(scan.pending_unsettled),
            "skipped_existing": len(scan.skipped_existing),
            "anomalies": len(all_anomalies),
            "a_shards": len(a_shards),
        },
        "game_watermarks": watermarks,
    }
    atomic_write_json(batch_dir / "manifest.json", manifest)

    print(json.dumps({
        "batch_id": batch_id,
        "batch_dir": str(batch_dir),
        "games_selected": len(games),
        "independent_match_groups": l1_summary["overview"]["independent_match_groups"],
        "own_decisions": len(decisions),
        "pending_unsettled": len(scan.pending_unsettled),
        "anomalies": len(all_anomalies),
        "l1_report": str(batch_dir / "02_metrics" / "l1_report.md"),
        "next_step": f"Upload {len(a_shards)} shard(s) under {batch_dir / '03_model_A' / 'upload_packs'} to Model A, then run: python -m tools.match_review import-a --batch {batch_id} --input <reply.jsonl>",
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_import_a(args: argparse.Namespace) -> int:
    batch_dir = _resolve_batch_dir(args.batch, Path(args.output_root))
    manifest = read_json(batch_dir / "manifest.json")
    games = read_jsonl(batch_dir / "01_data" / "games.jsonl")
    decisions = read_jsonl(batch_dir / "01_data" / "decisions.jsonl")
    timelines = _load_timelines(batch_dir)

    state = import_model_a_results(
        batch_dir=batch_dir,
        batch_id=manifest["batch_id"],
        input_paths=[Path(p) for p in args.input],
        games=games,
        decisions=decisions,
        timelines_by_game=timelines,
    )
    print(json.dumps(state, ensure_ascii=False, indent=2))
    return 0


def _cmd_build_b(args: argparse.Namespace) -> int:
    batch_dir = _resolve_batch_dir(args.batch, Path(args.output_root))
    manifest = read_json(batch_dir / "manifest.json")
    games = read_jsonl(batch_dir / "01_data" / "games.jsonl")
    decisions = read_jsonl(batch_dir / "01_data" / "decisions.jsonl")
    timelines = _load_timelines(batch_dir)
    a_diags = read_jsonl(batch_dir / "03_model_A" / "a_diagnoses.jsonl")
    a_claims = read_jsonl(batch_dir / "03_model_A" / "a_claims_verified.jsonl")

    res = build_model_b_blind_packs(
        batch_dir=batch_dir,
        batch_id=manifest["batch_id"],
        games=games,
        decisions=decisions,
        timelines_by_game=timelines,
        a_diagnoses=a_diags,
        a_claims=a_claims,
        win_sample_ratio=float(args.win_ratio),
        random_audit_rate=float(args.random_rate),
        seed=int(args.seed),
        cases_per_pack=int(args.cases_per_pack),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_import_b_blind(args: argparse.Namespace) -> int:
    batch_dir = _resolve_batch_dir(args.batch, Path(args.output_root))
    decisions = read_jsonl(batch_dir / "01_data" / "decisions.jsonl")
    timelines = _load_timelines(batch_dir)
    a_claims = read_jsonl(batch_dir / "03_model_A" / "a_claims_verified.jsonl")

    res = import_model_b_blind(
        batch_dir=batch_dir,
        input_paths=[Path(p) for p in args.input],
        decisions=decisions,
        timelines_by_game=timelines,
        a_claims=a_claims,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_reveal_b(args: argparse.Namespace) -> int:
    batch_dir = _resolve_batch_dir(args.batch, Path(args.output_root))
    manifest = read_json(batch_dir / "manifest.json")
    decisions = read_jsonl(batch_dir / "01_data" / "decisions.jsonl")
    timelines = _load_timelines(batch_dir)
    a_claims = read_jsonl(batch_dir / "03_model_A" / "a_claims_verified.jsonl")
    l1_summary = read_json(batch_dir / "02_metrics" / "l1_summary.json")

    res = build_model_b_reveal_packs(
        batch_dir=batch_dir,
        batch_id=manifest["batch_id"],
        decisions=decisions,
        timelines_by_game=timelines,
        a_claims=a_claims,
        l1_summary=l1_summary,
        require_all_locked=not bool(args.allow_partial),
        cases_per_pack=int(args.cases_per_pack),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_import_b_reveal(args: argparse.Namespace) -> int:
    batch_dir = _resolve_batch_dir(args.batch, Path(args.output_root))
    manifest = read_json(batch_dir / "manifest.json")
    res = import_model_b_reveal(
        batch_dir=batch_dir,
        batch_id=manifest["batch_id"],
        input_paths=[Path(p) for p in args.input],
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_finalize(args: argparse.Namespace) -> int:
    batch_dir = _resolve_batch_dir(args.batch, Path(args.output_root))
    res = finalize_batch(batch_dir)
    print(json.dumps({
        "batch_dir": str(batch_dir),
        "final_report": str(batch_dir / "FINAL_REPORT.md"),
        "tuning_backlog": str(batch_dir / "06_optimization" / "tuning_backlog.md"),
        "summary": res,
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    out_root = Path(args.output_root)
    dir_a = _resolve_batch_dir(args.batch_a, out_root)
    dir_b = _resolve_batch_dir(args.batch_b, out_root)
    res = compare_batches(dir_a, dir_b, allow_mixed_scope=bool(args.allow_mixed_scope))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    batch_dir = _resolve_batch_dir(args.batch, Path(args.output_root))
    manifest = read_json(batch_dir / "manifest.json")
    a_state_p = batch_dir / "03_model_A" / "import_state.json"
    b_state_p = batch_dir / "04_model_B" / "b_blind_state.json"
    rev_man_p = batch_dir / "04_model_B" / "reveal_manifest.json"
    rev_res_p = batch_dir / "04_model_B" / "b_reveal_results.jsonl"

    a_state = read_json(a_state_p) if a_state_p.is_file() else None
    b_state = read_json(b_state_p) if b_state_p.is_file() else None
    rev_man = read_json(rev_man_p) if rev_man_p.is_file() else None
    rev_rows = read_jsonl(rev_res_p) if rev_res_p.is_file() else []

    status_doc = {
        "batch_id": manifest["batch_id"],
        "stage": manifest.get("stage"),
        "counts": manifest.get("counts"),
        "model_a": {
            "diagnosed_games": a_state["diagnosed_games"] if a_state else 0,
            "missing_games_count": len(a_state["missing_games"]) if a_state else manifest["counts"]["games_selected"],
            "valid_legal_claims": a_state["valid_legal_claims"] if a_state else 0,
            "invalid_quarantined_claims": a_state["invalid_quarantined_claims"] if a_state else 0,
        },
        "model_b": {
            "locked_cases": b_state["locked_cases"] if b_state else 0,
            "total_cases": b_state["total_cases"] if b_state else 0,
            "auto_consensus": (b_state["auto_consensus_support"] + b_state["auto_consensus_normal"]) if b_state else 0,
            "needs_reveal": b_state["needs_reveal"] if b_state else 0,
            "reveal_packs_generated": len(rev_man["packs"]) if rev_man else 0,
            "reveal_verdicts_imported": len(rev_rows),
        },
        "final_report_exists": (batch_dir / "FINAL_REPORT.md").is_file(),
    }
    print(json.dumps(status_doc, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tools.match_review",
        description="Guance / DanKS read-only match review, dual-LLM file-handoff cross-validation & tuning backlog tool.",
    )
    p.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="Root directory for analysis batches")
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("analyze", help="Read-only scan, L1 D01-D14 analysis, and Model A upload shard generation")
    pa.add_argument("--replays-dir", default=str(DEFAULT_REPLAYS_DIR), help="Guance replays root directory")
    pa.add_argument("--source", action="append", default=[], help="Named source(s): [source_id=]path (repeatable)")
    pa.add_argument("--db", default="", help="Optional read-only guance.db path for metadata enrichment")
    pa.add_argument("--new", action="store_true", help="Incremental mode: only process new or updated replays")
    pa.add_argument("--batch-id", default="", help="Explicit batch ID")
    pa.add_argument("--session", default="", help="Filter by session_id substring")
    pa.add_argument("--model", default="", help="Filter by model_id substring")
    pa.add_argument("--room", default="", help="Filter by exact room_tag")
    pa.add_argument("--since", default="", help="Filter ended_at >= ISO timestamp")
    pa.add_argument("--until", default="", help="Filter ended_at <= ISO timestamp")
    pa.add_argument("--include-unsettled", action="store_true", help="Include non-settled games")
    pa.add_argument("--limit", type=int, default=None, help="Maximum games to include")
    pa.add_argument("--latest", action="store_true", help="When used with --limit, select the most recent N games")
    pa.add_argument("--shard-games", type=int, default=6, help="Games per Model A upload Markdown shard")
    pa.set_defaults(func=_cmd_analyze)

    pia = sub.add_parser("import-a", help="Import Model A reply JSONL/MD file(s) with Stage 2 deterministic rule verification")
    pia.add_argument("--batch", required=True, help="Batch ID or directory")
    pia.add_argument("--input", required=True, nargs="+", help="One or more Model A reply files (.jsonl or .md)")
    pia.set_defaults(func=_cmd_import_a)

    pbb = sub.add_parser("build-b", help="Select stratified cases & generate zero-leakage Stage B1 blind-ranking upload packs")
    pbb.add_argument("--batch", required=True, help="Batch ID or directory")
    pbb.add_argument("--win-ratio", type=float, default=0.20, help="Win game control sampling ratio (default 0.20)")
    pbb.add_argument("--random-rate", type=float, default=0.015, help="Blind random audit rate of A-normal turns (default 0.015)")
    pbb.add_argument("--seed", type=int, default=20261218, help="Fixed RNG seed for reproducible sampling")
    pbb.add_argument("--cases-per-pack", type=int, default=20, help="Anonymized cards per B1 upload pack")
    pbb.set_defaults(func=_cmd_build_b)

    pibb = sub.add_parser("import-b-blind", help="Import & immutably lock Stage B1 blind selections (resolves 1-pass consensus)")
    pibb.add_argument("--batch", required=True, help="Batch ID or directory")
    pibb.add_argument("--input", required=True, nargs="+", help="One or more Model B1 reply files (.jsonl or .md)")
    pibb.set_defaults(func=_cmd_import_b_blind)

    prb = sub.add_parser("reveal-b", help="Generate Stage B2 targeted reveal packs ONLY for locked disputed/high-impact cases")
    prb.add_argument("--batch", required=True, help="Batch ID or directory")
    prb.add_argument("--allow-partial", action="store_true", help="Allow revealing locked cases even if some B1 cases remain unlocked")
    prb.add_argument("--cases-per-pack", type=int, default=15, help="Disputed cases per B2 reveal pack")
    prb.set_defaults(func=_cmd_reveal_b)

    pirb = sub.add_parser("import-b-reveal", help="Import Stage B2 adversarial verdicts (never mutates locked Stage B1 choices)")
    pirb.add_argument("--batch", required=True, help="Batch ID or directory")
    pirb.add_argument("--input", required=True, nargs="+", help="One or more Model B2 reply files (.jsonl or .md)")
    pirb.set_defaults(func=_cmd_import_b_reveal)

    pf = sub.add_parser("finalize", help="Synthesize FINAL_REPORT.md, consensus table, and L0-L3 DanKS v5 tuning backlog")
    pf.add_argument("--batch", required=True, help="Batch ID or directory")
    pf.set_defaults(func=_cmd_finalize)

    pc = sub.add_parser("compare", help="Stratified cross-version batch comparison with comparability checks")
    pc.add_argument("--batch-a", required=True, help="Baseline batch ID or directory")
    pc.add_argument("--batch-b", required=True, help="Candidate batch ID or directory")
    pc.add_argument("--allow-mixed-scope", action="store_true", help="Override rules/taxonomy mismatch blocker")
    pc.set_defaults(func=_cmd_compare)

    ps = sub.add_parser("status", help="Inspect batch completion coverage and next manual-handoff step")
    ps.add_argument("--batch", required=True, help="Batch ID or directory")
    ps.set_defaults(func=_cmd_status)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
