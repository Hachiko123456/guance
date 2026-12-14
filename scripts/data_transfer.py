"""Command-line tool for Guance one-click multi-machine dataset export and idempotent import.

Examples:
    python scripts/data_transfer.py status
    python scripts/data_transfer.py export
    python scripts/data_transfer.py export --full --output D:\\usb\\pc2-full.zip
    python scripts/data_transfer.py import D:\\usb\\guance-data-*.zip
    python scripts/data_transfer.py import D:\\usb\\incoming_bundles\\
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from guance.config import app_paths  # noqa: E402
from guance.infrastructure.storage import (  # noqa: E402
    DataTransferError,
    DataTransferService,
    SqliteWinStatsStore,
    backfill_replays_from_captures,
    load_or_create_device_identity,
)


def _resolve_paths(data_dir_override: str | None) -> dict[str, Path]:
    if data_dir_override:
        base = Path(data_dir_override).expanduser().resolve()
        return {
            "data_dir": base,
            "config_dir": base / "config",
            "exports_dir": base / "exports",
        }
    return app_paths()


def _expand_import_targets(raw_targets: Sequence[str]) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()
    for item in raw_targets:
        p = Path(item).expanduser().resolve()
        if p.is_dir():
            for child in sorted(p.glob("*.zip")):
                if child.is_file() and child not in seen:
                    seen.add(child)
                    resolved.append(child)
        else:
            if p not in seen:
                seen.add(p)
                resolved.append(p)
    return resolved


def _build_service(paths: dict[str, Path]) -> tuple[SqliteWinStatsStore, DataTransferService]:
    data_dir = paths["data_dir"]
    config_dir = paths["config_dir"]
    exports_dir = paths["exports_dir"]
    identity = load_or_create_device_identity(config_dir)
    store = SqliteWinStatsStore(
        db_path=data_dir / "data" / "guance.db",
        device_id=identity.device_id,
        device_name=identity.device_name,
    )
    service = DataTransferService(
        data_dir=data_dir,
        config_dir=config_dir,
        exports_dir=exports_dir,
        store=store,
    )
    return store, service


def _print_result(payload: dict, *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    msg = payload.get("message")
    if isinstance(msg, str) and msg:
        print(msg)
        return
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="guance-data-transfer",
        description="Guance multi-machine dataset export / idempotent import CLI",
    )
    parser.add_argument("--data-dir", default=None, help="Override Guance local_data directory")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", help="Show local device ID, match counts, and last sync history")

    p_rename = sub.add_parser("rename", help="Update friendly device name stored in config/device.json")
    p_rename.add_argument("name", help="New friendly device name")

    p_exp = sub.add_parser("export", help="Export dataset bundle ZIP (incremental by default)")
    p_exp.add_argument("--full", action="store_true", help="Export full dataset instead of incremental delta")
    p_exp.add_argument("--output", "-o", default=None, help="Explicit output ZIP path")
    p_exp.add_argument("--no-captures", action="store_true", help="Exclude debug/captures raw sessions")
    p_exp.add_argument("--no-training", action="store_true", help="Exclude training_data trajectories")
    p_exp.add_argument("--no-replays", action="store_true", help="Exclude lightweight standard public replays")
    p_exp.add_argument("--include-incidents", action="store_true", help="Include PII-redacted autoplay incident JPEGs")
    p_exp.add_argument("--include-hand-cases", action="store_true", help="Include sanitized portable hand-case ZIPs")
    p_exp.add_argument("--include-imported", action="store_true", help="Also include previously imported matches/captures/replays")

    p_bf = sub.add_parser("backfill-replays", help="Idempotently reconstruct standard replays from local debug captures")
    p_bf.add_argument("--dry-run", action="store_true", help="Preview backfill counts without writing files or DB")
    p_bf.add_argument("--overwrite", action="store_true", help="Overwrite existing replay JSON files")

    p_imp = sub.add_parser("import", help="Validate and idempotently import one or more bundle ZIPs or folders")
    p_imp.add_argument("paths", nargs="+", help="ZIP bundle file(s) or directory containing *.zip files")

    args = parser.parse_args(argv)
    paths = _resolve_paths(args.data_dir)
    store, service = _build_service(paths)
    try:
        if args.command == "status":
            summary = service.status_summary()
            if args.as_json:
                print(json.dumps(summary, ensure_ascii=False, indent=2))
            else:
                print(
                    f"设备：{summary['device_name']} ({summary['short_id']})\n"
                    f"对局：本机 {summary['local_matches']} 局 / 已导入 {summary['imported_matches']} 局（来自 {summary['remote_devices']} 台设备）\n"
                    f"牌谱：本机 {summary['local_replays']} 份 / 已导入 {summary['imported_replays']} 份\n"
                    f"素材：本机抓包 {summary['local_captures']} 组 / 导入抓包 {summary['imported_captures']} 组 / 训练轨迹 {summary['training_episodes']} 条\n"
                    f"可选：异常现场图 {summary['local_incidents']} 张 / 手牌案例 {summary['local_hand_cases']} 份\n"
                    f"导出目录：{summary['exports_dir']}"
                )
            return 0

        if args.command == "rename":
            ident = service.rename_device(args.name)
            _print_result(
                {
                    "ok": True,
                    "device_id": ident.device_id,
                    "short_id": ident.short_id,
                    "device_name": ident.device_name,
                    "message": f"设备名称已更新为：{ident.device_name} ({ident.short_id})",
                },
                as_json=args.as_json,
            )
            return 0

        if args.command == "export":
            res = service.export_bundle(
                destination=args.output,
                incremental=not args.full,
                include_captures=not args.no_captures,
                include_training=not args.no_training,
                include_replays=not args.no_replays,
                include_incidents=bool(args.include_incidents),
                include_hand_cases=bool(args.include_hand_cases),
                include_imported=bool(args.include_imported),
            )
            _print_result(res, as_json=args.as_json)
            return 0

        if args.command == "backfill-replays":
            res = backfill_replays_from_captures(
                paths["data_dir"],
                store=store,
                dry_run=bool(args.dry_run),
                overwrite=bool(args.overwrite),
            )
            res["message"] = (
                f"历史牌谱回填{'预览' if res['dry_run'] else '完成'}："
                f"扫描 {res['sources_scanned']} 份抓包，解析 {res['games_parsed']} 局，"
                f"新写 {res['replays_written']} 份 / 更新 {res['replays_updated']} 份 / 跳过 {res['replays_skipped']} 份，"
                f"关联战绩 {res['db_matches_linked']} 条"
            )
            _print_result(res, as_json=args.as_json)
            return 0

        if args.command == "import":
            targets = _expand_import_targets(args.paths)
            if not targets:
                payload = {"ok": False, "message": "未找到可导入的 .zip 数据包"}
                _print_result(payload, as_json=args.as_json)
                return 2
            res = service.import_bundles(targets)
            _print_result(res, as_json=args.as_json)
            return 0 if res.get("ok") else 1

        return 2
    except DataTransferError as exc:
        err_payload = {"ok": False, "error": str(exc), "message": f"操作失败：{exc}"}
        _print_result(err_payload, as_json=args.as_json)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
