"""Model catalog scanning, dropdown formatting, and legacy selection migration."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from guance.ports.model import ActiveSelectionDTO, ModelBackendError, ModelCatalogPort


@dataclass(frozen=True, slots=True)
class CatalogPresentation:
    entries: list[dict[str, Any]]
    problems: list[dict[str, Any]]
    active_model_id: str
    active_summary: str
    catalog_directory: str
    latest_model_id: str
    options: list[dict[str, Any]]


def build_catalog_presentation(
    catalog: ModelCatalogPort,
    *,
    catalog_directory: Path,
    active_catalog_id: str,
    persisted_source: object,
    requested_source: object,
) -> CatalogPresentation:
    """Scan the model catalog and build ViewModel-ready entries and dropdown options."""
    scan_entries: list[Any] = []
    try:
        scan = catalog.scan()
        scan_entries = list(scan.entries)
        entries = [
            {
                "model_id": entry.model_id,
                "directory": entry.directory,
                "provider": entry.provider,
                "backend": entry.backend,
                "runtime_contract": entry.runtime_contract,
                "classification": entry.classification,
                "experimental": entry.experimental,
                "production_ready": entry.production_ready,
                "strength_claim": entry.strength_claim,
                "artifact_sha256": entry.artifact_sha256,
            }
            for entry in scan.entries
        ]
        problems = [
            {"directory": problem.directory, "code": problem.code}
            for problem in scan.problems
        ]
    except ModelBackendError as exc:
        entries, problems = [], [{"directory": "", "code": exc.code}]
    except Exception:
        entries, problems = [], [{"directory": "", "code": "CATALOG_BUNDLE_INVALID"}]

    order_fn = getattr(catalog, "order_newest_first", None)
    ts_fn = getattr(catalog, "entry_updated_timestamp", None)
    ordered_entries = (
        list(order_fn(scan_entries))
        if (scan_entries and callable(order_fn))
        else list(scan_entries)
    )
    dropdown_options: list[dict[str, Any]] = []
    for idx, entry in enumerate(ordered_entries):
        is_latest = idx == 0
        ts = 0.0
        if callable(ts_fn):
            try:
                ts = float(ts_fn(entry))
            except Exception:
                ts = 0.0
        updated_date = datetime.fromtimestamp(ts).strftime("%Y-%m-%d") if ts > 0.0 else ""
        name = (
            entry.model_id
            if entry.directory == entry.model_id
            else f"{entry.model_id} [{entry.directory}]"
        )
        tags: list[str] = []
        if is_latest:
            tags.append("最新")
        if updated_date:
            tags.append(updated_date)
        label = f"{name}（{' · '.join(tags)}）" if tags else name
        dropdown_options.append({
            "model_id": entry.model_id,
            "directory": entry.directory,
            "label": label,
            "is_latest": is_latest,
            "updated_date": updated_date,
        })
    latest_model_id = ordered_entries[0].model_id if ordered_entries else ""

    source = persisted_source or requested_source
    effective_active_id = active_catalog_id
    if effective_active_id:
        active_summary = "catalog：" + effective_active_id
    elif isinstance(source, (str, Path)) and str(source).strip():
        matched_entry = None
        try:
            resolved_source = Path(str(source)).resolve()
            for entry in scan_entries:
                if entry.source.resolve() == resolved_source:
                    matched_entry = entry
                    break
        except OSError:
            matched_entry = None
        if matched_entry is not None:
            effective_active_id = matched_entry.model_id
            prefix = "默认最新：" if matched_entry.model_id == latest_model_id else "catalog："
            active_summary = prefix + matched_entry.model_id
        else:
            active_summary = "legacy：" + Path(str(source)).name
    else:
        active_summary = ""

    return CatalogPresentation(
        entries=entries,
        problems=problems,
        active_model_id=effective_active_id,
        active_summary=active_summary,
        catalog_directory=str(catalog_directory),
        latest_model_id=latest_model_id,
        options=dropdown_options,
    )


def migrate_legacy_selection(
    catalog: ModelCatalogPort | None,
    legacy_path: str,
    *,
    timestamp: str,
    log: Any,
) -> bool:
    """Record a pre-catalog legacy model_path as a committed active_model.json document."""
    if catalog is None:
        return False
    selection = ActiveSelectionDTO(kind="legacy", path=legacy_path, selected_at=timestamp)
    snapshot: object | None = None
    try:
        snapshot = catalog.stage_active(selection)
        catalog.commit_active()
    except Exception:
        if snapshot is not None:
            try:
                catalog.restore_active(snapshot)
            except Exception:
                pass
        log.write(
            "model_selection_migration_failed",
            level="ERROR",
            message="legacy model_path could not be recorded as active selection",
        )
        return False
    log.write(
        "model_selection_migrated",
        message="legacy model_path recorded as active selection",
    )
    return True


__all__ = ["CatalogPresentation", "build_catalog_presentation", "migrate_legacy_selection"]
