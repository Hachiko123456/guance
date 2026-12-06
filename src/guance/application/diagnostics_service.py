"""Bounded diagnostic snapshot assembly, ZIP export, and safe local directory opening."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


def open_local_directory(path: Path) -> bool:
    """Open a local directory in the platform file manager without using a shell."""
    target = Path(path)
    if not target.is_dir():
        return False
    try:
        if hasattr(os, "startfile"):
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
    except (OSError, ValueError):
        return False
    return True


def build_diagnostic_snapshot(
    *,
    runtime: Any,
    viewmodel: Any,
    session: Any,
    primary_engine_error: dict[str, Any] | None,
    engine_error_repeats: int,
    rematch: Any,
    debug_capture_stats: dict[str, Any],
    training_stats: dict[str, Any],
) -> dict[str, Any]:
    """Build a bounded, metadata-only diagnostic snapshot excluding private hands/payloads."""
    runtime_status: dict[str, Any]
    if runtime is None:
        runtime_status = {"state": "uninitialized"}
    else:
        try:
            inspected = runtime.inspect()
            runtime_status = inspected if isinstance(inspected, dict) else {"state": str(inspected)}
        except Exception as exc:
            runtime_status = {"state": "inspect_failed", "error": type(exc).__name__}

    vm_logs = []
    for item in list(getattr(viewmodel, "logs", []) or [])[-50:]:
        if isinstance(item, dict):
            vm_logs.append({
                "time": str(item.get("time", "")),
                "level": str(item.get("level", "INFO")),
                "code": str(item.get("code", "")),
                "message": str(item.get("message", "")),
            })
    vm_diagnostics = []
    for item in list(getattr(viewmodel, "diagnostics", []) or [])[-40:]:
        if isinstance(item, dict):
            vm_diagnostics.append({
                "label": str(item.get("label", "")),
                "value": str(item.get("value", "")),
            })

    session_state = session.state
    session_summary: dict[str, Any] = {
        "paused": bool(session.paused),
        "paused_reason": getattr(session, "_paused_reason", ""),
        "state_version": None,
        "primary_engine_error": dict(primary_engine_error) if primary_engine_error else None,
        "engine_error_repeats": engine_error_repeats,
    }
    if session_state is not None:
        snapshot = session_state.snapshot()
        session_summary.update({
            "game_id": snapshot.game_id,
            "phase": snapshot.phase,
            "state_version": snapshot.state_version,
            "level": snapshot.level,
            "my_seat": snapshot.my_seat,
            "first_seat": snapshot.first_seat,
            "current_seat": snapshot.current_seat,
            "remaining_counts": list(snapshot.remaining),
            "history_length": len(snapshot.history),
            "trick": snapshot.trick,
            "free_lead": snapshot.free_lead,
        })

    return {
        "runtime": runtime_status,
        "view_model": {
            "phase": str(getattr(viewmodel, "phase", "")),
            "status_title": str(getattr(viewmodel, "statusTitle", "")),
            "status_detail": str(getattr(viewmodel, "statusDetail", "")),
            "last_error": str(getattr(viewmodel, "lastError", "")),
            "diagnostics": vm_diagnostics,
            "recent_logs": vm_logs,
        },
        "session": session_summary,
        "rematch": rematch.diagnostics() if rematch is not None else {},
        "debug_capture": dict(debug_capture_stats),
        "training_data": dict(training_stats),
    }


def export_diagnostics_zip(
    *,
    exports_dir: Path,
    log: Any,
    viewmodel: Any,
    snapshot: dict[str, Any],
    rematch: Any,
) -> Path | None:
    """Export a sanitized diagnostics ZIP archive atomically."""
    destination = Path(exports_dir) / f"diagnostics-{time.time_ns()}.zip"
    temporary = destination.with_suffix(".tmp.zip")
    try:
        log.export(temporary, status=snapshot)
        if rematch is not None:
            from .rematch_report import append_summary
            append_summary(temporary, snapshot["rematch"], rematch.latest_button())
        temporary.replace(destination)
    except Exception as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        log.write(
            "diagnostics_export_failed",
            level="ERROR",
            message=type(exc).__name__,
        )
        viewmodel.append_log({
            "level": "ERROR",
            "code": "DIAGNOSTICS_EXPORT_FAILED",
            "message": f"诊断包导出失败：{type(exc).__name__}",
        })
        return None

    log.write(
        "diagnostics_exported",
        message="诊断包已生成",
        path=str(destination),
    )
    viewmodel.append_log({
        "level": "INFO",
        "code": "DIAGNOSTICS_EXPORTED",
        "message": f"诊断包已生成：{destination}",
    })
    return destination


__all__ = [
    "build_diagnostic_snapshot",
    "export_diagnostics_zip",
    "open_local_directory",
]
