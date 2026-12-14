"""Idempotent offline backfill of standard public replays from local debug captures.

Replays ``local_data/debug/captures/**/games/game-*/frames.jsonl`` (and session-level
``frames.jsonl`` when no ``games/`` split exists), joins against ``guance.db``
(``matches`` + ``turn_telemetry``), writes lightweight privacy-safe public replays under
``local_data/replays/<session_id>/<game_id>.json``, and populates ``matches.replay_rel_path``.

Never reads or retains hidden opponent hands (``3008.field13``) or player profiles
(``3008.field22``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from guance.config import app_paths  # noqa: E402
from guance.infrastructure.storage import (  # noqa: E402
    SqliteWinStatsStore,
    backfill_replays_from_captures,
    load_or_create_device_identity,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Idempotently backfill standard public replays from local debug captures."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Guance local_data directory (defaults to configured app data_dir).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report counts without writing replay files or updating SQLite.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing replay files even if already present with equal richness.",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args(argv)

    paths = app_paths()
    data_dir = Path(args.data_dir) if args.data_dir is not None else paths["data_dir"]
    config_dir = data_dir / "config"
    ident = load_or_create_device_identity(config_dir)

    store: SqliteWinStatsStore | None = None
    db_path = data_dir / "data" / "guance.db"
    if db_path.is_file():
        store = SqliteWinStatsStore(
            db_path,
            device_id=ident.device_id,
            device_name=ident.device_name,
        )
    try:
        res = backfill_replays_from_captures(
            data_dir,
            store=store,
            device_id=ident.device_id,
            device_name=ident.device_name,
            dry_run=bool(args.dry_run),
            overwrite=bool(args.overwrite),
        )
    finally:
        if store is not None:
            store.close()

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        mode = "DRY-RUN" if res["dry_run"] else "APPLIED"
        print(
            f"[backfill-replays {mode}] "
            f"sources={res['sources_scanned']} parsed={res['games_parsed']} "
            f"written={res['replays_written']} updated={res['replays_updated']} "
            f"skipped={res['replays_skipped']} db_linked={res['db_matches_linked']} "
            f"unlinked={res['unlinked_replays']} incomplete={res['incomplete_skipped']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
