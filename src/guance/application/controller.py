"""Qt-agnostic application controller connecting runtime, state, and model."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any
from collections.abc import Callable, Mapping

from guance.config import (
    app_paths,
    default_model_source,
    ensure_app_paths,
    load_preferences,
    save_preferences,
)
from guance.contracts import (
    CanonicalAdviceResult, EngineUpdate, ModelLifecycleState, ModelStatusSnapshot,
    PartnerEvalObservationWire, PublicRecommendationRequestV2, SourceFrame,
    TableMultObservationWire,
)
from guance.domain.cards import CardCodecError, card_label
from guance.domain.session import AggregateParser, SessionEngine
from guance.domain.state import OfflineEvalPeerObservation, StateError
from guance.domain.table_economics import parse_four_ints
from guance.domain.win_stats import MatchRecord
from guance.diagnostics import DiagnosticLog
from guance.application.debug_capture import DebugCaptureError, DebugFrameRecorder
from guance.application.diagnostics_service import (
    build_diagnostic_snapshot,
    export_diagnostics_zip,
    open_local_directory,
)
from guance.application.model_catalog_coordinator import (
    build_catalog_presentation,
    migrate_legacy_selection,
)
from guance.application.model_service import ModelService
from guance.application.stats_telemetry_coordinator import (
    InMemoryWinStats as _InMemoryWinStats,
    StatsTelemetryCoordinator,
)
from guance.application.trusted_replay import project_trusted_replay_facts
from guance.application.runtime.service import RuntimeOptions
from guance.ports.capture import RuntimePaths
from guance.ports.model import ActiveSelectionDTO, DANKS_PROVIDERS, ModelBackendError, ModelCatalogPort, ModelClientFactory
from guance.ports.peer_sync import is_offline_eval_host

# Test/embedding compatibility hook; production supplies factories from bootstrap.
TrainingDataRecorder = None


def _trace_hand_model(viewmodel, observation, kind: str, *, verified=None, reason="") -> None:
    notify = getattr(viewmodel, "trace_hand_event", None)
    if notify is None:
        return
    event = {"kind": kind, "session_id": observation.session_id, "game_id": observation.game_id,
             "state_version": observation.state_version, "reason": reason,
             "request_id": getattr(observation, "request_id", "")}
    if verified is not None:
        view, facts = verified
        event["source"] = {"view": view.to_dict(), "declared_facts": facts.to_dict()}
    notify(event)


class _NoLiveSubsetProvider:
    def adapt_event(self, event: object, _state: object, _session_id: str):
        return (event,)
    def observe_applied(self, _event: object, _state: object, _session_id: str) -> None:
        return None
    def reset_session(self) -> None:
        return None
    def bind_capture(self, _capture_id: str) -> None:
        return None
    def unbind_capture(self) -> None:
        return None
    def bind_runtime_session(self, _session_id: str) -> None:
        return None
    def unbind_runtime_session(self) -> None:
        return None
    def drain_decisions(self) -> tuple[object, ...]:
        return ()


class GuanceController:
    def __init__(self, viewmodel: Any, *, paths: dict[str, Path] | None = None,
                 model_client_factory: ModelClientFactory | None = None,
                 aggregate_parser: AggregateParser | None = None,
                 accepted_host: str | None = None,
                 runtime_factory: Callable[..., Any] | None = None,
                 diagnostics_factory: Callable[[], Any] | None = None,
                 training_recorder_factory: Callable[..., Any] | None = None,
                 certificate_inspector: Callable[[Path], Any] | None = None,
                 live_subset_provider: Any | None = None,
                 canonical_converter_factory: Callable[[Path, str], Any] | None = None,
                 confirmed_decision_projector: Callable[..., Any] | None = None,
                 catalog: ModelCatalogPort | None = None,
                 win_stats_store: Any | None = None,
                 data_transfer_service: Any | None = None,
                 storage_lifecycle_service: Any | None = None,
                 replay_recorder: Any | None = None,
                 initial_packaged_model: Path | None = None,
                 recover_paused_on_next_deal: bool = False,
                 session_id: str = "desktop",
                 screen_info: str = "",
                 strategy_metadata_provider: Callable[[], Mapping[str, Any]] | None = None,
                 offline_eval_sync: Any | None = None):
        self.viewmodel = viewmodel
        self._rematch = None
        self._accepted_host = accepted_host
        self._rematch_host = accepted_host
        self._rematch_connection: str | None = None
        self._rematch_generation = 0
        self._rematch_interrupted = False
        self.paths = paths or app_paths()
        ensure_app_paths(self.paths)
        self.log = DiagnosticLog(self.paths["logs_dir"])
        self.preferences = load_preferences(self.paths)
        # The application layer owns orchestration; the composition root injects
        # the concrete process/client adapter. Without one, model use is explicit
        # unavailable rather than an implicit provider fallback.
        self._model_client_factory = model_client_factory
        self._runtime_factory = runtime_factory
        self._diagnostics_factory = diagnostics_factory
        self._training_recorder_factory = training_recorder_factory
        self._certificate_inspector = certificate_inspector
        self._canonical_converter_factory = canonical_converter_factory
        self._decision_projector = confirmed_decision_projector
        self._catalog = catalog
        self._strategy_metadata_provider = strategy_metadata_provider
        self._win_stats = win_stats_store if win_stats_store is not None else _InMemoryWinStats()
        self._data_transfer = data_transfer_service
        self._storage_lifecycle = storage_lifecycle_service
        self._storage_lock = threading.Lock()
        self._storage_busy = False
        self._storage_feedback = ""
        self._storage_feedback_tone = "neutral"
        self._replay_recorder = replay_recorder
        self._data_transfer_lock = threading.Lock()
        self._data_transfer_busy = False
        self._data_transfer_feedback = ""
        self._data_transfer_tone = "neutral"
        if self._data_transfer is not None:
            setter = getattr(self._data_transfer, "set_active_capture_dir_provider", None)
            if callable(setter):
                setter(self._active_capture_session_dir)
        self._stats_coordinator = StatsTelemetryCoordinator(
            store=self._win_stats,
            viewmodel=self.viewmodel,
            log=self.log,
            exports_dir=self.paths["exports_dir"],
            model_identity_provider=self._current_model_identity_for_stats,
        )
        self._current_game_autoplay_used = False
        self._current_game_deferred_turns = 0
        self._current_game_autoplay_baseline: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._current_game_autoplay_double_baseline = 0
        self._current_game_started_at = ""
        register_session_fn = getattr(self._win_stats, "register_session", None)
        if callable(register_session_fn):
            try:
                from guance import __version__ as _app_version
            except Exception:
                _app_version = ""
            try:
                register_session_fn(
                    session_id,
                    app_version=str(_app_version),
                    screen_info=str(screen_info or "")[:120],
                )
            except TypeError:
                try:
                    register_session_fn(session_id, app_version=str(_app_version))
                except Exception:
                    pass
            except Exception:
                pass
        self._live_subset = live_subset_provider or _NoLiveSubsetProvider()
        identity_hook = getattr(self._live_subset, "set_model_artifact_identity_provider", None)
        if callable(identity_hook):
            identity_hook(self._model_artifact_identity)
        self._recover_paused_on_next_deal = bool(recover_paused_on_next_deal)
        self.session = SessionEngine(
            session_id, aggregate_parser=aggregate_parser, accepted_host=accepted_host,
            event_adapter=self._live_subset.adapt_event,
            event_observer=self._live_subset.observe_applied,
            reset_observer=self._live_subset.reset_session,
            recover_paused_on_next_deal=self._recover_paused_on_next_deal,
        )
        self._lock = threading.RLock()
        self._runtime: Any | None = None
        self._operation_lock = threading.Lock()
        self._debug_recorder: DebugFrameRecorder | None = None
        self._canonical_converter: Any | None = None
        self._last_canonical_close: Any | None = None
        self._debug_capture_failed = False
        self._training_recorder: Any | None = None
        self._training_failed = False
        self._training_stopped = False
        self._training_last_stats: dict[str, Any] = {}
        self._last_debug_capture_stats: dict[str, Any] = {}
        self._current_game_id = ""
        self._table_game_key: tuple[str, str] | None = None
        self._table_seat_confirmed = False
        self._last_frame_received_at: float | None = None
        self._active_advice_key: tuple[str, str, int] | None = None
        self._latest_model_observation = None
        self._pending_model_observation = None
        self._pending_model_generation: int | None = None
        self._pending_confirmed_key: tuple[str, str, int] | None = None
        # Replay-recommendation scheduling (V2): identities already submitted
        # (one advice per confirmed turn, ever) and turns awaiting a trusted
        # confirmation that arrived after their observation update.
        self._advice_submitted: set[tuple[str, str, int]] = set()
        self._advice_pending: dict[tuple[str, str, int], int | None] = {}
        self._primary_engine_error: dict[str, Any] | None = None
        self._engine_error_repeats = 0
        self._model_selection_lock = threading.RLock()
        self._selection_generation = 0
        self._model_ui_sequence = 0
        self._selection_failed = bool(self.preferences.get('model_selection_failed', False))
        self._selection_failure_code = 'MODEL_NOT_LOADED'
        self._no_selection = False
        self._active_catalog_id = ""
        self._selection_in_progress = False
        # Generation that most recently reached a verified ready. Used to keep a
        # mid-session (post-ready) inference error in-session only: it must not
        # persist a durable selection-failure latch that would block the next
        # launch, whereas a genuine load failure (the generation never became
        # ready) does.
        self._ready_generation = -1
        self._controller_closed = False
        self._stop_after_game = False
        self._model_hub: Any | None = None
        self._pending_hot_switch_model_id: str = ""
        from .blade_health import BladeHealthMonitor

        self._blade_health = BladeHealthMonitor()
        # Offline evaluation ONLY: opt-in peer observation sync coordinator & pre-deal buffer.
        self._peer_sync: Any | None = None
        self._peer_win_stats_sync: Any | None = None
        self._offline_eval_sync: Any | None = None
        self._offline_eval_peer_cache: dict[str, dict[str, OfflineEvalPeerObservation]] = {}
        self._offline_eval_peer_meta: dict[tuple[str, str], tuple[int, int | None, float]] = {}
        self._offline_eval_remote_to_local: dict[tuple[str, str, str], str] = {}
        self._offline_eval_local_to_remotes: dict[str, set[tuple[str, str, str]]] = {}
        self._offline_eval_closed_matches: list[str] = []
        self._offline_eval_closed_remotes: list[tuple[str, str, str]] = []
        self._current_game_deal_wall_ts: float = 0.0
        if self._selection_failed:
            self._requested_source = self.preferences.get('requested_model_path', '')
        else:
            resolved = self._resolve_startup_source(initial_packaged_model)
            if self._selection_failed:
                # Tampered/broken active selection: fail-closed latch, explicit retry only.
                self._requested_source = ""
            elif resolved is None:
                self._no_selection = True
                self._requested_source = ""
            else:
                self._requested_source = resolved
        self._persisted_source = self.preferences.get('model_path', '')
        self._create_model_service()
        if hasattr(self.viewmodel, "set_theme"):
            self.viewmodel.set_theme(str(self.preferences.get("theme", "dark") or "dark"))
        if hasattr(self.viewmodel, "set_split_layout"):
            self.viewmodel.set_split_layout(self.preferences.get("split_layout", "side"))
        if hasattr(self.viewmodel, "restore_always_on_top"):
            self.viewmodel.restore_always_on_top(bool(self.preferences.get("always_on_top", False)))
        if hasattr(self.viewmodel, "restore_counter_exclude_partner"):
            self.viewmodel.restore_counter_exclude_partner(
                bool(self.preferences.get("card_counter_exclude_partner", False))
            )
        if hasattr(self.viewmodel, "set_autoplay_incident_directory"):
            self.viewmodel.set_autoplay_incident_directory(
                str(self.paths["data_dir"] / "diagnostics" / "autoplay_incidents")
            )
        self._attach_signals()
        if self._storage_lifecycle is not None:
            bind_fn = getattr(self._storage_lifecycle, "bind_runtime_context", None)
            if callable(bind_fn):
                log_paths = [self.log.path] if hasattr(self.log, "path") else []
                bind_fn(
                    active_session_id=self.session.session_id,
                    active_capture_dir_provider=self._active_capture_session_dir,
                    protected_models_provider=self._protected_models_for_storage,
                    active_log_paths=log_paths,
                )
        self._refresh_catalog_ui()
        self._publish_win_stats()
        self._publish_data_transfer()
        self.viewmodel.set_debug_capture_enabled(
            bool(self.preferences.get("debug_capture_enabled", False))
        )
        saved_layout = self.preferences.get("floating_layout", {})
        if isinstance(saved_layout, dict):
            self.viewmodel.restore_floating_layout(saved_layout)
        saved_main_layout = self.preferences.get("main_layout", {})
        if isinstance(saved_main_layout, dict) and hasattr(self.viewmodel, "restore_main_layout"):
            self.viewmodel.restore_main_layout(saved_main_layout)
        if offline_eval_sync is not None:
            self.attach_offline_eval_sync(offline_eval_sync)

    def _resolve_startup_source(self, initial_packaged_model: Path | None) -> Path | None:
        """Honor the explicit selection before using the full package's initial model."""
        override = os.environ.get("GUANCE_MODEL_BUNDLE") or os.environ.get("GUANCE_MODEL_PATH")
        if isinstance(override, str) and override.strip():
            return Path(override)
        if self._catalog is None:
            # Legacy embedding compatibility only; the production composition root
            # always injects a catalog, so real startup is selection-driven.
            return default_model_source(self.paths, self.preferences)
        try:
            document = self._catalog.load_active()
        except ModelBackendError as exc:
            # A tampered/corrupt selection document is explicit failure, not "no selection".
            self._selection_failed = True
            self._selection_failure_code = exc.code if exc.code in (
                'ACTIVE_SELECTION_INVALID', 'MODEL_PREFERENCES_FAILED') else 'ACTIVE_SELECTION_INVALID'
            self._persist_startup_selection_failure("")
            return None
        except Exception:
            self._selection_failed = True
            self._selection_failure_code = 'ACTIVE_SELECTION_INVALID'
            self._persist_startup_selection_failure("")
            return None
        if document is None:
            legacy = self.preferences.get('model_path', '')
            if isinstance(legacy, str) and legacy.strip():
                # The pre-catalog explicit choice is adopted only after the active
                # document is committed; migration failure is explicit unavailable.
                if not self._migrate_legacy_selection(legacy.strip()):
                    return None
                return Path(legacy.strip())
            return initial_packaged_model
        if document.kind == "catalog":
            try:
                source = self._catalog.resolve_bundle(document.model_id, document.bundle)
            except ModelBackendError:
                self._selection_failed = True
                self._selection_failure_code = 'ACTIVE_SELECTION_INVALID'
                self._persist_startup_selection_failure(document.model_id)
                return None
            except Exception:
                self._selection_failed = True
                self._selection_failure_code = 'ACTIVE_SELECTION_INVALID'
                self._persist_startup_selection_failure(document.model_id)
                return None
            self._active_catalog_id = document.model_id
            return source
        return Path(document.path)

    def _migrate_legacy_selection(self, legacy: str) -> bool:
        """Record the pre-catalog explicit choice as a committed active document."""
        return migrate_legacy_selection(
            self._catalog,
            legacy,
            timestamp=self._selection_timestamp(),
            log=self.log,
        )

    @staticmethod
    def _selection_timestamp() -> str:
        return datetime.now(timezone.utc).isoformat(timespec='seconds')

    def _persist_startup_selection_failure(self, requested: object) -> None:
        """Persist the fail-closed latch for a broken/ambiguous startup selection.

        The durable latch forces an explicit user re-selection even after the
        external cause (tamper, duplicate, reparse) has been removed; best effort
        only when storage itself is unavailable.
        """
        try:
            preferences = {**self.preferences,
                           'model_selection_failed': True,
                           'requested_model_path': str(requested)}
            save_preferences(self.paths, preferences)
        except Exception:
            return
        self.preferences = preferences

    def _catalog_directory_path(self) -> Path:
        root = getattr(self._catalog, "catalog_root", None)
        if isinstance(root, Path):
            return root
        return self.paths.get("catalog_dir", self.paths["models_dir"] / "catalog")

    def _refresh_catalog_ui(self) -> None:
        if self._catalog is None:
            return
        pres = build_catalog_presentation(
            self._catalog,
            catalog_directory=self._catalog_directory_path(),
            active_catalog_id=self._active_catalog_id,
            persisted_source=self._persisted_source,
            requested_source=self._requested_source,
        )
        try:
            self.viewmodel.set_catalog(
                pres.entries,
                pres.problems,
                pres.active_model_id,
                pres.active_summary,
                catalog_directory=pres.catalog_directory,
                latest_model_id=pres.latest_model_id,
                options=pres.options,
            )
        except TypeError:
            self.viewmodel.set_catalog(
                pres.entries, pres.problems, pres.active_model_id, pres.active_summary
            )
        except AttributeError:
            return
        self._publish_win_stats()

    def _current_model_identity_for_stats(self) -> tuple[str, str, str]:
        model_id = str(self._active_catalog_id or "").strip()
        model_version = ""
        model_sha256 = ""
        model = getattr(self, "_model", None)
        if isinstance(model, ModelService):
            metadata = dict(model.status.metadata or {})
            model_version = str(metadata.get("model_version", "") or "").strip()
            model_sha256 = str(
                metadata.get("model_sha256", "")
                or metadata.get("artifact_sha256", "")
                or metadata.get("fingerprint", "")
                or ""
            ).strip()
        if not model_version:
            try:
                identity = self._model_artifact_identity()
            except Exception:
                identity = None
            if isinstance(identity, tuple) and len(identity) >= 2:
                model_version = str(identity[0] or "").strip()
                if not model_sha256:
                    model_sha256 = str(identity[1] or "").strip()
        if not model_id:
            source = self._persisted_source or self._requested_source
            if isinstance(source, (str, Path)) and str(source).strip():
                model_id = Path(str(source)).name
            elif model_version:
                model_id = model_version
            else:
                model_id = "unknown"
        return model_id, model_version, model_sha256

    def _autoplay_currently_enabled(self) -> bool:
        return self._stats_coordinator.autoplay_currently_enabled()

    def _autoplay_counters(self) -> tuple[int, int, int, int]:
        return self._stats_coordinator.autoplay_counters()

    def _autoplay_double_count(self) -> int:
        return self._stats_coordinator.autoplay_double_count()

    def _current_strategy_snapshot_for_stats(self) -> str:
        """Build a bounded, privacy-safe JSON snapshot of active inference/strategy config."""
        payload: dict[str, Any] = {
            "vote_split_guard": os.environ.get("GUANCE_DANKS_VOTE_SPLIT_GUARD", "0"),
            "native_env": os.environ.get("GUANCE_DANKS_NATIVE", "auto"),
            "threads": int(self.preferences.get("inference_threads", 2) or 2),
        }
        provider = getattr(self, "_strategy_metadata_provider", None)
        if callable(provider):
            try:
                extra = provider()
                if isinstance(extra, Mapping):
                    for k, v in extra.items():
                        if isinstance(k, str) and isinstance(v, (str, int, float, bool)):
                            payload[k[:32]] = v[:64] if isinstance(v, str) else v
            except Exception:
                pass
        model = getattr(self, "_model", None)
        if isinstance(model, ModelService):
            meta = dict(model.status.metadata or {})
            for src_key, dst_key in (
                ("provider", "provider"),
                ("backend", "backend"),
                ("runtime", "runtime"),
                ("device_evidence", "device"),
            ):
                val = str(meta.get(src_key, "") or "").strip()
                if val:
                    payload[dst_key] = val[:48]
        autoplay = getattr(self.viewmodel, "autoplay", None)
        ap_snap = getattr(autoplay, "snapshot", None)
        if isinstance(ap_snap, dict):
            dm = str(ap_snap.get("double_mode", "") or "").strip()
            if dm:
                payload["double_mode"] = dm[:32]
        try:
            return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))[:512]
        except Exception:
            return ""

    def _capture_rel_path_for_game(self, game_id: str) -> str:
        rec = self._debug_recorder
        if rec is None or rec.session_dir is None or not game_id:
            return ""
        safe_game = DebugFrameRecorder._safe_game_name(game_id)
        return f"{rec.session_dir.name}/games/{safe_game}"

    def _episode_id_for_game(self, session_id: str, game_id: str) -> str:
        rec = self._training_recorder
        fn = getattr(rec, "episode_id_for_game", None)
        if callable(fn):
            try:
                return str(fn(session_id, game_id) or "")
            except Exception:
                return ""
        return ""

    def _record_win_stats_from_table(
        self,
        table: dict[str, Any],
        *,
        started_at: str = "",
        model_id: str,
        model_version: str,
        model_sha256: str,
        autoplay_used: bool,
        autoplay_plays: int,
        autoplay_passes: int,
        autoplay_no_double: int,
        autoplay_pauses: int,
        deferred_turns: int,
        autoplay_double: int = 0,
        episode_id: str = "",
        capture_rel_path: str = "",
        replay_rel_path: str = "",
        strategy_snapshot: str = "",
    ) -> MatchRecord | None:
        coord = getattr(self, "_stats_coordinator", None)
        if coord is None:
            return None
        recorded = coord.record_from_table(
            table,
            started_at=started_at,
            model_id=model_id,
            model_version=model_version,
            model_sha256=model_sha256,
            autoplay_used=autoplay_used,
            autoplay_plays=autoplay_plays,
            autoplay_passes=autoplay_passes,
            autoplay_no_double=autoplay_no_double,
            autoplay_double=autoplay_double,
            autoplay_pauses=autoplay_pauses,
            deferred_turns=deferred_turns,
            episode_id=episode_id,
            capture_rel_path=capture_rel_path,
            replay_rel_path=replay_rel_path,
            strategy_snapshot=strategy_snapshot,
        )
        if recorded is not None and self._data_transfer is not None:
            self._publish_data_transfer()
        return recorded

    def record_autoplay_event(self, event: str, payload: Mapping[str, Any] | None = None) -> None:
        """Record privacy-safe auto-play lifecycle/action/pause diagnostics and turn telemetry."""
        coord = getattr(self, "_stats_coordinator", None)
        if coord is not None:
            coord.record_autoplay_event(event, payload)
        rec = getattr(self, "_replay_recorder", None)
        if rec is not None and not getattr(self.viewmodel, "demoMode", False):
            obs_fn = getattr(rec, "observe_autoplay_event", None)
            if callable(obs_fn):
                try:
                    obs_fn(event, payload)
                except Exception:
                    pass

    def _record_turn_telemetry(
        self,
        *,
        session_id: str,
        game_id: str,
        state_version: int,
        trick: int = 0,
        is_free_lead: bool = False,
        hand_size: int = 0,
        advice_status: str = "ready",
        defer_code: str = "",
        top1_kind: str = "",
        top1_cards: str = "",
        top1_labels: str = "",
        top1_score: float | None = None,
        top1_top2_gap: float | None = None,
        candidates_json: str = "",
        elapsed_ms: float | None = None,
    ) -> None:
        coord = getattr(self, "_stats_coordinator", None)
        if coord is None:
            return
        coord.record_turn_telemetry(
            session_id=session_id,
            game_id=game_id,
            state_version=state_version,
            trick=trick,
            is_free_lead=is_free_lead,
            hand_size=hand_size,
            advice_status=advice_status,
            defer_code=defer_code,
            top1_kind=top1_kind,
            top1_cards=top1_cards,
            top1_labels=top1_labels,
            top1_score=top1_score,
            top1_top2_gap=top1_top2_gap,
            candidates_json=candidates_json,
            elapsed_ms=elapsed_ms,
        )

    def _publish_win_stats(self) -> None:
        coord = getattr(self, "_stats_coordinator", None)
        if coord is not None:
            coord.publish()

    def reset_session_win_stats(self) -> None:
        self._stats_coordinator.reset_session()

    def clear_all_win_stats(self) -> None:
        self._stats_coordinator.clear_all()
        if self._data_transfer is not None:
            self._publish_data_transfer()

    def export_win_stats_csv(self) -> Path | None:
        return self._stats_coordinator.export_csv()

    def set_win_stats_room_filter(self, room_tag: str) -> None:
        self._stats_coordinator.set_room_filter(room_tag)

    def set_win_stats_device_filter(self, device_key: str) -> None:
        self._stats_coordinator.set_device_filter(device_key)

    def _active_capture_session_dir(self) -> Path | None:
        recorder = self._debug_recorder
        if recorder is not None and getattr(recorder, "enabled", False):
            return getattr(recorder, "session_dir", None)
        return None

    def _publish_data_transfer(
        self,
        *,
        busy: bool | None = None,
        feedback: str | None = None,
        feedback_tone: str | None = None,
    ) -> None:
        apply_fn = getattr(self.viewmodel, "apply_data_transfer", None)
        if not callable(apply_fn):
            return
        if feedback is not None:
            self._data_transfer_feedback = feedback
        if feedback_tone is not None:
            self._data_transfer_tone = feedback_tone
        if busy is not None:
            self._data_transfer_busy = busy
        svc = self._data_transfer
        if svc is None:
            apply_fn({
                "available": False,
                "busy": False,
                "feedback": self._data_transfer_feedback,
                "feedback_tone": self._data_transfer_tone,
            })
            return
        try:
            summary = dict(svc.status_summary())
        except Exception:
            summary = {}
        summary.update({
            "available": True,
            "busy": self._data_transfer_busy,
            "feedback": self._data_transfer_feedback,
            "feedback_tone": self._data_transfer_tone,
        })
        apply_fn(summary)

    def rename_device(self, new_name: str) -> None:
        svc = self._data_transfer
        if svc is None:
            return
        try:
            ident = svc.rename_device(new_name)
        except Exception as exc:
            self.log.write("device_rename_failed", level="ERROR", message=type(exc).__name__)
            self._publish_data_transfer(feedback="设备名称保存失败", feedback_tone="danger")
            return
        rec = getattr(self, "_replay_recorder", None)
        if rec is not None:
            set_id = getattr(rec, "set_device_identity", None)
            if callable(set_id):
                try:
                    set_id(ident.device_id, ident.device_name)
                except Exception:
                    pass
        self._publish_data_transfer(
            feedback=f"设备名称已更新为：{ident.device_name}（{ident.short_id}）",
            feedback_tone="success",
        )
        self._publish_win_stats()

    def export_data_bundle(
        self,
        incremental: bool = True,
        include_incidents: bool = False,
        include_hand_cases: bool = False,
    ) -> None:
        svc = self._data_transfer
        if svc is None:
            self._publish_data_transfer(feedback="当前存储模式不支持数据包导出", feedback_tone="warning")
            return
        with self._data_transfer_lock:
            if self._data_transfer_busy:
                return
            self._data_transfer_busy = True
        mode_text = "增量" if incremental else "全量"
        self._publish_data_transfer(busy=True, feedback=f"正在打包{mode_text}数据包，请稍候…", feedback_tone="info")

        def _worker() -> None:
            try:
                try:
                    res = svc.export_bundle(
                        incremental=bool(incremental),
                        include_incidents=bool(include_incidents),
                        include_hand_cases=bool(include_hand_cases),
                    )
                except TypeError:
                    res = svc.export_bundle(incremental=bool(incremental))
                msg = str(res.get("message") or f"{mode_text}导出完成")
                tone = "neutral" if res.get("empty") else "success"
                self.log.write(
                    "data_bundle_exported",
                    mode=str(res.get("mode", "")),
                    empty=bool(res.get("empty", False)),
                    archive_name=str(res.get("archive_name", "")),
                )
                self.viewmodel.append_log({
                    "level": "INFO",
                    "code": "DATA_BUNDLE_EXPORTED",
                    "message": msg,
                })
                with self._data_transfer_lock:
                    self._data_transfer_busy = False
                self._publish_data_transfer(busy=False, feedback=msg, feedback_tone=tone)
            except Exception as exc:
                self.log.write("data_bundle_export_failed", level="ERROR", message=str(exc)[:200])
                with self._data_transfer_lock:
                    self._data_transfer_busy = False
                self._publish_data_transfer(
                    busy=False,
                    feedback=f"导出失败：{exc}",
                    feedback_tone="danger",
                )

        threading.Thread(target=_worker, name="guance-data-export", daemon=True).start()

    def import_data_bundles(self, paths: list[str]) -> None:
        svc = self._data_transfer
        if svc is None:
            self._publish_data_transfer(feedback="当前存储模式不支持数据包导入", feedback_tone="warning")
            return
        clean_paths = [str(p).strip() for p in (paths or []) if str(p).strip()]
        if not clean_paths:
            return
        with self._data_transfer_lock:
            if self._data_transfer_busy:
                return
            self._data_transfer_busy = True
        self._publish_data_transfer(
            busy=True,
            feedback=f"正在校验并合并 {len(clean_paths)} 个数据包…",
            feedback_tone="info",
        )

        def _worker() -> None:
            try:
                res = svc.import_bundles(clean_paths)
                msg = str(res.get("message") or "导入完成")
                ok = bool(res.get("ok", False))
                totals = res.get("totals") or {}
                self.log.write(
                    "data_bundles_imported",
                    ok=ok,
                    bundles_ok=int(totals.get("bundles_ok", 0) or 0),
                    bundles_failed=int(totals.get("bundles_failed", 0) or 0),
                    matches_added=int(totals.get("matches_added", 0) or 0),
                    matches_updated=int(totals.get("matches_updated", 0) or 0),
                    matches_skipped=int(totals.get("matches_skipped", 0) or 0),
                )
                self.viewmodel.append_log({
                    "level": "INFO" if ok else "WARNING",
                    "code": "DATA_BUNDLES_IMPORTED",
                    "message": msg,
                })
                with self._data_transfer_lock:
                    self._data_transfer_busy = False
                self._publish_data_transfer(
                    busy=False,
                    feedback=msg,
                    feedback_tone="success" if ok else "danger",
                )
                self._publish_win_stats()
            except Exception as exc:
                self.log.write("data_bundles_import_failed", level="ERROR", message=str(exc)[:200])
                with self._data_transfer_lock:
                    self._data_transfer_busy = False
                self._publish_data_transfer(
                    busy=False,
                    feedback=f"导入失败：{exc}",
                    feedback_tone="danger",
                )

        threading.Thread(target=_worker, name="guance-data-import", daemon=True).start()

    def open_exports_directory(self) -> None:
        self.open_export_directory()

    def _protected_models_for_storage(self) -> tuple[list[str], list[Path | str]]:
        model_ids: list[str] = []
        dirs: list[Path | str] = []
        with self._model_selection_lock:
            for mid in (self._active_catalog_id, self._pending_hot_switch_model_id):
                if isinstance(mid, str) and mid.strip():
                    model_ids.append(mid.strip())
            for src in (self._requested_source, self._persisted_source):
                if src:
                    dirs.append(src)
        return (model_ids, dirs)

    def _publish_storage_summary(
        self,
        snapshot: Mapping[str, Any] | None = None,
        *,
        busy: bool | None = None,
        feedback: str | None = None,
        feedback_tone: str | None = None,
    ) -> None:
        apply_fn = getattr(self.viewmodel, "apply_storage_summary", None)
        if not callable(apply_fn):
            return
        if busy is not None:
            self._storage_busy = bool(busy)
        if feedback is not None:
            self._storage_feedback = str(feedback)
        if feedback_tone is not None:
            self._storage_feedback_tone = str(feedback_tone)
        payload: dict[str, Any] = dict(snapshot) if isinstance(snapshot, Mapping) else {}
        if self._storage_lifecycle is None and not payload:
            payload["available"] = False
        payload["busy"] = self._storage_busy
        payload["feedback"] = self._storage_feedback
        payload["feedback_tone"] = self._storage_feedback_tone
        apply_fn(payload)

    def refresh_storage_summary(self) -> None:
        svc = self._storage_lifecycle
        if svc is None or self._controller_closed:
            self._publish_storage_summary(busy=False)
            return
        with self._storage_lock:
            if self._storage_busy:
                return
            self._storage_busy = True
        self._publish_storage_summary(busy=True)

        def _worker() -> None:
            snap: dict[str, Any] | None = None
            try:
                snap = dict(svc.scan_storage_usage())
            except Exception as exc:
                self.log.write("storage_scan_failed", level="WARNING", message=type(exc).__name__)
            finally:
                with self._storage_lock:
                    self._storage_busy = False
                self._publish_storage_summary(snap, busy=False)

        threading.Thread(target=_worker, name="guance-storage-scan", daemon=True).start()

    def start_background_storage_maintenance(self) -> None:
        """Run gentle startup quota rotation once on a background daemon thread."""
        svc = self._storage_lifecycle
        if svc is None or self._controller_closed:
            return

        def _worker() -> None:
            if self._controller_closed:
                return
            try:
                maint = dict(svc.run_startup_maintenance())
                reclaimed = int(maint.get("reclaimed_bytes", 0) or 0)
                if reclaimed > 0:
                    self.log.write(
                        "storage_startup_maintenance",
                        reclaimed_bytes=reclaimed,
                        captures_removed=int(maint.get("captures_removed", 0) or 0),
                        logs_removed=int(maint.get("logs_removed", 0) or 0),
                        incidents_removed=int(maint.get("incidents_removed", 0) or 0),
                        staging_removed=int(maint.get("staging_removed", 0) or 0),
                    )
                snap = dict(svc.scan_storage_usage())
                self._publish_storage_summary(snap, busy=False)
            except Exception as exc:
                self.log.write(
                    "storage_startup_maintenance_failed",
                    level="WARNING",
                    message=type(exc).__name__,
                )

        threading.Thread(target=_worker, name="guance-startup-storage-maint", daemon=True).start()

    def clean_temp_storage(self) -> None:
        svc = self._storage_lifecycle
        if svc is None or self._controller_closed:
            return
        if bool(getattr(self.viewmodel, "running", False)) or bool(getattr(self.viewmodel, "busy", False)):
            self._publish_storage_summary(
                busy=False,
                feedback="采集中或系统忙碌时禁止执行清理，请先停止采集。",
                feedback_tone="warning",
            )
            return
        with self._storage_lock:
            if self._storage_busy:
                return
            self._storage_busy = True
        self._publish_storage_summary(
            busy=True,
            feedback="正在扫描并清理非活跃调试与临时缓存…",
            feedback_tone="info",
        )

        def _worker() -> None:
            snap: dict[str, Any] | None = None
            msg = "临时缓存清理完成"
            tone = "neutral"
            try:
                res = dict(svc.clean_temp_storage())
                reclaimed = int(res.get("reclaimed_bytes", 0) or 0)
                msg = str(res.get("message") or msg)
                tone = "success" if reclaimed > 0 else "neutral"
                self.log.write(
                    "storage_temp_cleaned",
                    reclaimed_bytes=reclaimed,
                    items_removed=int(res.get("items_removed", 0) or 0),
                )
                snap = dict(svc.scan_storage_usage())
            except Exception as exc:
                self.log.write("storage_temp_clean_failed", level="ERROR", message=type(exc).__name__)
                msg = f"清理临时缓存失败：{type(exc).__name__}"
                tone = "danger"
            finally:
                with self._storage_lock:
                    self._storage_busy = False
                self._publish_storage_summary(snap, busy=False, feedback=msg, feedback_tone=tone)
                if self._data_transfer is not None:
                    self._publish_data_transfer()

        threading.Thread(target=_worker, name="guance-clean-temp-storage", daemon=True).start()

    def prune_retired_models(self) -> None:
        svc = self._storage_lifecycle
        if svc is None or self._controller_closed:
            return
        if (
            bool(getattr(self.viewmodel, "running", False))
            or bool(getattr(self.viewmodel, "busy", False))
            or self._selection_in_progress
        ):
            self._publish_storage_summary(
                busy=False,
                feedback="采集中或切换模型时禁止清理模型，请先停止采集。",
                feedback_tone="warning",
            )
            return
        with self._storage_lock:
            if self._storage_busy:
                return
            self._storage_busy = True
        self._publish_storage_summary(
            busy=True,
            feedback="正在校验当前与备用模型保护集并清理退役模型…",
            feedback_tone="info",
        )

        def _worker() -> None:
            snap: dict[str, Any] | None = None
            msg = "退役模型检查完成"
            tone = "neutral"
            pruned_any = False
            try:
                res = dict(svc.prune_retired_models())
                reclaimed = int(res.get("reclaimed_bytes", 0) or 0)
                pruned = list(res.get("pruned_models") or [])
                pruned_any = len(pruned) > 0
                msg = str(res.get("message") or msg)
                tone = "success" if reclaimed > 0 else "neutral"
                self.log.write(
                    "storage_retired_models_pruned",
                    reclaimed_bytes=reclaimed,
                    pruned_count=len(pruned),
                )
                snap = dict(svc.scan_storage_usage())
            except Exception as exc:
                self.log.write("storage_prune_models_failed", level="ERROR", message=type(exc).__name__)
                msg = f"清理退役模型失败：{type(exc).__name__}"
                tone = "danger"
            finally:
                with self._storage_lock:
                    self._storage_busy = False
                if pruned_any:
                    try:
                        self.refresh_catalog()
                    except Exception:
                        pass
                self._publish_storage_summary(snap, busy=False, feedback=msg, feedback_tone=tone)

        threading.Thread(target=_worker, name="guance-prune-retired-models", daemon=True).start()

    def _attach_signals(self) -> None:
        self.viewmodel.startRequested.connect(self.start)
        self.viewmodel.stopRequested.connect(self.request_stop_graceful)
        if hasattr(self.viewmodel, "stopNowRequested"):
            self.viewmodel.stopNowRequested.connect(self.stop)
        self.viewmodel.authorizeRequested.connect(self.authorize)
        self.viewmodel.repairRequested.connect(self.repair)
        self.viewmodel.removeCertificateRequested.connect(self.remove_certificate)
        self.viewmodel.exportDiagnosticsRequested.connect(self.export_diagnostics)
        self.viewmodel.openDiagnosticsDirectoryRequested.connect(self.open_export_directory)
        self.viewmodel.openCaptureDirectoryRequested.connect(self.open_capture_directory)
        if hasattr(self.viewmodel, "openAutoplayIncidentsRequested"):
            self.viewmodel.openAutoplayIncidentsRequested.connect(
                self.open_autoplay_incidents_directory
            )
        if hasattr(self.viewmodel, "themeSaveRequested"):
            self.viewmodel.themeSaveRequested.connect(self.save_theme)
        self.viewmodel.floatingLayoutSaveRequested.connect(self.save_floating_layout)
        if hasattr(self.viewmodel, "mainLayoutSaveRequested"):
            self.viewmodel.mainLayoutSaveRequested.connect(self.save_main_layout)
        if hasattr(self.viewmodel, "splitLayoutSaveRequested"):
            self.viewmodel.splitLayoutSaveRequested.connect(self.save_split_layout)
        if hasattr(self.viewmodel, "alwaysOnTopSaveRequested"):
            self.viewmodel.alwaysOnTopSaveRequested.connect(self.save_always_on_top)
        if hasattr(self.viewmodel, "counterExcludePartnerSaveRequested"):
            self.viewmodel.counterExcludePartnerSaveRequested.connect(
                self.save_counter_exclude_partner
            )
        self.viewmodel.confirmSeatRequested.connect(self.confirm_seat)
        if hasattr(self.viewmodel, "visualTurnSeatConfirmRequested"):
            self.viewmodel.visualTurnSeatConfirmRequested.connect(
                self.confirm_seat_from_visual_turn
            )
        self.viewmodel.modelImportRequested.connect(self.import_model)
        self.viewmodel.debugCaptureRequested.connect(self.set_debug_capture_enabled)
        if hasattr(self.viewmodel, "catalogModelRequested"):
            self.viewmodel.catalogModelRequested.connect(self.select_catalog_model)
        if hasattr(self.viewmodel, "catalogRefreshRequested"):
            self.viewmodel.catalogRefreshRequested.connect(self.refresh_catalog)
        if hasattr(self.viewmodel, "openCatalogDirectoryRequested"):
            self.viewmodel.openCatalogDirectoryRequested.connect(self.open_catalog_directory)
        if hasattr(self.viewmodel, "winStatsResetSessionRequested"):
            self.viewmodel.winStatsResetSessionRequested.connect(self.reset_session_win_stats)
        if hasattr(self.viewmodel, "winStatsClearAllRequested"):
            self.viewmodel.winStatsClearAllRequested.connect(self.clear_all_win_stats)
        if hasattr(self.viewmodel, "winStatsExportRequested"):
            self.viewmodel.winStatsExportRequested.connect(self.export_win_stats_csv)
        if hasattr(self.viewmodel, "winStatsRoomFilterRequested"):
            self.viewmodel.winStatsRoomFilterRequested.connect(self.set_win_stats_room_filter)
        if hasattr(self.viewmodel, "winStatsDeviceFilterRequested"):
            self.viewmodel.winStatsDeviceFilterRequested.connect(self.set_win_stats_device_filter)
        if hasattr(self.viewmodel, "dataExportOptionsRequested"):
            self.viewmodel.dataExportOptionsRequested.connect(self.export_data_bundle)
        elif hasattr(self.viewmodel, "dataExportRequested"):
            self.viewmodel.dataExportRequested.connect(self.export_data_bundle)
        if hasattr(self.viewmodel, "dataImportRequested"):
            self.viewmodel.dataImportRequested.connect(self.import_data_bundles)
        if hasattr(self.viewmodel, "deviceNameChangeRequested"):
            self.viewmodel.deviceNameChangeRequested.connect(self.rename_device)
        if hasattr(self.viewmodel, "openExportsDirRequested"):
            self.viewmodel.openExportsDirRequested.connect(self.open_exports_directory)
        if hasattr(self.viewmodel, "storageRefreshRequested"):
            self.viewmodel.storageRefreshRequested.connect(self.refresh_storage_summary)
        if hasattr(self.viewmodel, "storageCleanTempRequested"):
            self.viewmodel.storageCleanTempRequested.connect(self.clean_temp_storage)
        if hasattr(self.viewmodel, "storagePruneModelsRequested"):
            self.viewmodel.storagePruneModelsRequested.connect(self.prune_retired_models)

    def refresh_catalog(self) -> None:
        with self._lock:
            if self._controller_closed:
                return
        self._refresh_catalog_ui()


    def confirm_seat(self, relation: Any) -> None:
        """Apply a GUI-requested relative first-seat confirmation safely.

        The presentation layer intentionally exposes only relative labels. This
        handler validates that boundary again before calling the domain engine,
        serializes the call with frame handling, and routes every resulting
        update through the normal update path so an own-turn confirmation can
        submit exactly the same observation as a captured frame.
        """
        allowed = {"self", "left", "partner", "right"}
        if not isinstance(relation, str) or relation.strip().lower() not in allowed:
            self._handle_update(EngineUpdate(
                kind="error",
                message="invalid seat relation; expected self, left, partner, or right",
                error_code="manual_seat_invalid",
            ))
            return
        relation = relation.strip().lower()
        with self._lock:
            updates = self.session.confirm_my_seat_relative(
                relation,
                captured_at=self._last_frame_received_at,
            )
            for update in updates:
                self._handle_update(update)

    def confirm_seat_from_visual_turn(
        self, game_id: Any, state_version: Any, free_lead: Any
    ) -> None:
        """Confirm unconfirmed seat as current_seat from verified active-turn buttons."""
        if not isinstance(game_id, str) or not game_id:
            return
        try:
            expected_sv = int(state_version)
        except (TypeError, ValueError):
            return
        with self._lock:
            if self._controller_closed:
                return
            updates = self.session.confirm_my_seat_from_active_turn(
                expected_game_id=game_id,
                expected_state_version=expected_sv,
                expected_free_lead=bool(free_lead),
                captured_at=self._last_frame_received_at,
            )
            for update in updates:
                self._handle_update(update)

    def save_theme(self, theme: str) -> None:
        if theme not in ("dark", "light", "system"):
            return
        with self._lock:
            self.preferences["theme"] = theme
            try:
                save_preferences(self.paths, self.preferences)
            except OSError:
                self.viewmodel.append_log({
                    "level": "ERROR",
                    "code": "THEME_SAVE_FAILED",
                    "message": "外观主题保存失败。",
                })

    def save_split_layout(self, layout: str) -> None:
        if layout not in ("side", "stacked"):
            return
        with self._lock:
            self.preferences["split_layout"] = layout
            try:
                save_preferences(self.paths, self.preferences)
            except OSError:
                self.viewmodel.append_log({"level": "ERROR", "code": "SPLIT_LAYOUT_SAVE_FAILED",
                                           "message": "分屏布局保存失败。"})

    def save_always_on_top(self, enabled: bool) -> None:
        flag = bool(enabled)
        with self._lock:
            self.preferences["always_on_top"] = flag
            try:
                save_preferences(self.paths, self.preferences)
            except OSError:
                self.viewmodel.append_log({"level": "ERROR", "code": "ALWAYS_ON_TOP_SAVE_FAILED",
                                           "message": "窗口置顶偏好保存失败。"})

    def save_counter_exclude_partner(self, enabled: bool) -> None:
        flag = bool(enabled)
        with self._lock:
            self.preferences["card_counter_exclude_partner"] = flag
            try:
                save_preferences(self.paths, self.preferences)
            except OSError:
                self.viewmodel.append_log({"level": "ERROR", "code": "CARD_COUNTER_PREF_SAVE_FAILED",
                                           "message": "记牌器双排展示偏好保存失败。"})

    def save_peer_sync_room(self, room_choice: str) -> None:
        """Persist the selected peer-sync room choice ('1'..'4', custom tag, or 'off')."""
        from guance.ports.peer_sync import normalize_peer_sync_room
        clean = normalize_peer_sync_room(room_choice)
        with self._lock:
            self.preferences["peer_sync_room"] = clean
            try:
                save_preferences(self.paths, self.preferences)
            except OSError:
                self.viewmodel.append_log({
                    "level": "ERROR",
                    "code": "PEER_SYNC_ROOM_SAVE_FAILED",
                    "message": "双机房间号偏好保存失败。",
                })

    def save_floating_layout(self, layout: dict[str, Any]) -> None:
        """Persist a bounded sidecar layout without affecting runtime state."""
        if not isinstance(layout, dict):
            return
        self.preferences["floating_layout"] = dict(layout)
        try:
            save_preferences(self.paths, self.preferences)
        except OSError as exc:
            self.viewmodel.append_log({
                "level": "ERROR",
                "code": "FLOATING_LAYOUT_SAVE_FAILED",
                "message": f"小窗口布局保存失败：{type(exc).__name__}",
            })

    def save_main_layout(self, layout: dict[str, Any]) -> None:
        """Persist main window size/position/auto-fit preference cleanly."""
        if not isinstance(layout, dict):
            return
        with self._lock:
            self.preferences["main_layout"] = dict(layout)
            try:
                save_preferences(self.paths, self.preferences)
            except OSError as exc:
                self.viewmodel.append_log({
                    "level": "ERROR",
                    "code": "MAIN_LAYOUT_SAVE_FAILED",
                    "message": f"主窗口布局保存失败：{type(exc).__name__}",
                })

    def set_debug_capture_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self.preferences["debug_capture_enabled"] = enabled
        try:
            save_preferences(self.paths, self.preferences)
        except OSError as exc:
            self.viewmodel.append_log({
                "level": "ERROR",
                "code": "DEBUG_CAPTURE_PREFERENCE_FAILED",
                "message": f"调试报文开关保存失败：{type(exc).__name__}",
            })
            return
        self.viewmodel.append_log({
            "level": "INFO",
            "code": "DEBUG_CAPTURE_ENABLED" if enabled else "DEBUG_CAPTURE_DISABLED",
            "message": "调试报文保存将在下一次开始使用时生效。" if enabled
            else "已关闭调试报文保存。",
        })

    def _debug_capture_root(self) -> Path:
        return self.paths["data_dir"] / "debug" / "captures"

    @staticmethod
    def _capture_port_available(host: str = "127.0.0.1", port: int = 18080) -> bool:
        """Reject stale/foreign listeners instead of mistaking them for readiness."""
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, port))
            return True
        except OSError:
            return False
        finally:
            probe.close()

    def _open_debug_recorder(self) -> None:
        self._debug_capture_failed = False
        self._last_canonical_close = None
        # Recommendation runtime/session identity is independent of optional
        # debug-evidence recording: the confirmed-decision producer is bound on
        # every capture run, whether or not raw frames are written.
        self._bind_recommendation_session()
        if not bool(self.preferences.get("debug_capture_enabled", False)):
            self._debug_recorder = None
            self._canonical_converter = None
            return
        recorder = DebugFrameRecorder(self._debug_capture_root())
        path = recorder.start()
        try:
            converter = (self._canonical_converter_factory(path.parent, path.parent.name)
                         if self._canonical_converter_factory is not None else None)
            self._live_subset.bind_capture(path.parent.name)
        except Exception:
            recorder.close()
            raise
        self._debug_recorder = recorder
        self._canonical_converter = converter
        self.viewmodel.append_log({
            "level": "INFO",
            "code": "DEBUG_CAPTURE_STARTED",
            "message": f"调试报文保存已启动：{path}",
        })

    def _bind_recommendation_session(self) -> None:
        """Bind the real decision producer even when debug recording is disabled.

        Recommendation decisions need a stable runtime/session identity that is
        independent of the optional evidence recorder (no raw frame file or
        converter is required).
        """
        try:
            self._live_subset.bind_runtime_session("runtime-session")
        except Exception:
            pass  # provider stays unbindable -> no decisions (fail closed)

    def _clear_recommendation_state_locked(self) -> None:
        """Clear every recommendation identity together (caller holds the lock)."""
        self._active_advice_key = None
        self._pending_confirmed_key = None
        self._pending_model_observation = None
        self._pending_model_generation = None
        self._latest_model_observation = None
        # Pending deferred confirmations die with the recommendation state;
        # submitted identities stay, so an already-answered turn is never
        # answered twice even after a reset.
        self._advice_pending.clear()

    def _clear_pending_model_requests(self) -> None:
        """Clear every stale/pending recommendation identity (never partially)."""
        with self._lock:
            self._clear_recommendation_state_locked()

    def _close_debug_recorder(self) -> None:
        recorder, self._debug_recorder = self._debug_recorder, None
        converter, self._canonical_converter = self._canonical_converter, None
        source_error: Exception | None = None
        path = recorder.path if recorder is not None else None
        if recorder is not None:
            try:
                recorder.close()
            except Exception as exc:  # source must close before the converter
                source_error = exc
            self._last_debug_capture_stats = recorder.stats
        if converter is not None:
            if source_error is not None:
                converter.block("SOURCE_CLOSE_FAILED")
            try:
                self._last_canonical_close = converter.close()
            except Exception:
                self._last_canonical_close = None
        self._live_subset.unbind_capture()
        self._live_subset.unbind_runtime_session()
        if path is not None and self._last_debug_capture_stats.get("frames", 0):
            self.viewmodel.append_log({
                "level": "INFO",
                "code": "DEBUG_CAPTURE_STOPPED",
                "message": f"调试报文已保存：{path}",
            })
        if source_error is not None:
            raise source_error

    def _ensure_training_recorder(self) -> None:
        # The capture callback and asynchronous start thread can race here.
        # Use the existing RLock so only one recorder owns a capture run.
        with self._lock:
            if (self._training_recorder is not None or self._training_failed or self._training_stopped
                    or os.environ.get("GUANCE_TRAINING_DATA", "1").lower() in {"0", "false", "off"}):
                return
            try:
                factory = self._training_recorder_factory or TrainingDataRecorder
                if factory is None:
                    raise RuntimeError("training recorder composition is unavailable")
                self._training_recorder = factory(
                    self.paths["data_dir"], rule_profile="tencent_daguandan",
                    rule_revision="guance-observed-v1",
                )
            except Exception:
                self._training_failed = True

    def _training_update(self, update: EngineUpdate) -> None:
        """Optional subscriber: bounded in-memory copy/queue, never disk or model work.

        Recording is enabled by default and independent of debug frame recording.
        A failure must never escape into the verified state/recommendation path.
        """
        if self._training_stopped or self._training_failed:
            return
        if os.environ.get("GUANCE_TRAINING_DATA", "1").lower() in {"0", "false", "off"}:
            return
        try:
            if update.kind == "error":
                self._training_invalidate("state_error")
                return
            if update.kind != "state":
                return
            self._ensure_training_recorder()
            if self._training_recorder is not None:
                self._training_recorder.observe_update(update)
        except Exception:
            # Do not synchronously log private exception text or touch UI/model.
            self._training_failed = True
            self._training_invalidate("external_loss")

    def _training_invalidate(self, reason: str) -> None:
        try:
            if self._training_recorder is not None:
                self._training_recorder.invalidate_current(reason)
        except Exception:
            self._training_failed = True

    def _close_training_recorder(self) -> None:
        recorder, self._training_recorder = self._training_recorder, None
        if recorder is not None:
            try:
                # Existing network/model cleanup always precedes a stop call.
                # Daemon drains asynchronously; application shutdown never waits on disk.
                self._training_last_stats = recorder.close(timeout=0.0)
            except Exception:
                self._training_failed = True

    def _training_stats(self) -> dict[str, Any]:
        try:
            value = self._training_recorder.stats() if self._training_recorder else self._training_last_stats
            # Metadata-only diagnostics; never include decisions or file paths.
            return {k: v for k, v in value.items() if type(v) in (int, bool)} | {
                "subscriber_failed": self._training_failed,
            }
        except Exception:
            return {"subscriber_failed": True}

    @staticmethod
    def _open_directory(path: Path) -> bool:
        """Open a local directory without passing it through a shell."""
        return open_local_directory(path)

    def open_catalog_directory(self) -> bool:
        """Open the unified local model catalog directory in the platform file manager."""
        catalog_dir = self._catalog_directory_path()
        try:
            catalog_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        opened = self._open_directory(catalog_dir)
        if not opened:
            self.viewmodel.append_log({
                "level": "ERROR",
                "code": "CATALOG_DIRECTORY_OPEN_FAILED",
                "message": f"无法打开模型目录：{catalog_dir}",
            })
        return opened

    def open_export_directory(self) -> bool:
        """Open the diagnostics export directory in the platform file manager."""
        opened = self._open_directory(self.paths["exports_dir"])
        if not opened:
            self.viewmodel.append_log({
                "level": "ERROR",
                "code": "EXPORT_DIRECTORY_OPEN_FAILED",
                "message": f"无法打开导出目录：{self.paths['exports_dir']}",
            })
        return opened

    def open_capture_directory(self) -> bool:
        """Open the current or most recent local capture directory."""
        directory = ""
        if self._debug_recorder is not None and self._debug_recorder.session_dir is not None:
            directory = str(self._debug_recorder.session_dir)
        else:
            directory = str(self._last_debug_capture_stats.get("session_directory", ""))
        opened = bool(directory) and self._open_directory(Path(directory))
        if not opened:
            self.viewmodel.append_log({
                "level": "ERROR",
                "code": "CAPTURE_DIRECTORY_OPEN_FAILED",
                "message": "当前没有可打开的调试报文目录。",
            })
        return opened

    def open_autoplay_incidents_directory(self) -> bool:
        """Open the local auto-play incident snapshots directory."""
        incident_dir = self.paths["data_dir"] / "diagnostics" / "autoplay_incidents"
        try:
            incident_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        opened = self._open_directory(incident_dir)
        if not opened:
            self.viewmodel.append_log({
                "level": "ERROR",
                "code": "AUTOPLAY_INCIDENTS_DIRECTORY_OPEN_FAILED",
                "message": f"无法打开事故截图目录：{incident_dir}",
            })
        return opened


    def recover_stale_runtime_proxy(self) -> dict[str, Any]:
        """Recover a previous crash lease before building live capture options."""
        lease_path = self.paths["config_dir"] / "proxy-lease.json"
        if not lease_path.is_file():
            return {"ok": True, "state": "no_stale_lease"}
        runtime = self._build_runtime()
        try:
            result = runtime.recover_stale_proxy()
        finally:
            runtime.close()
        self._runtime = None
        if not result.get("ok"):
            self._status({
                "phase": "error",
                "error_message": result.get("message", "上次代理接管状态未能恢复"),
                "detail": "为避免覆盖其他程序的代理设置，当前未启动采集。",
            })
        return result

    def _mode_options(self) -> RuntimeOptions:
        from guance.ports.capture import resolve_bundled_capture_helper

        helper, addon = resolve_bundled_capture_helper(self.paths["runtime_dir"])
        # A frozen no-capture package must remain explicitly unavailable.  It must
        # never discover an unrelated system helper or source-tree addon after the
        # package audit deliberately excluded its controlled runtime.
        if not getattr(sys, "frozen", False):
            if not helper.is_file():
                helper = Path(r"C:\Program Files\mitmproxy\bin\mitmdump.exe")
            if not addon.is_file():
                addon = Path(__file__).resolve().parents[1] / "infrastructure" / "capture" / "addon.py"
        default_hosts = (
            "hlxyxws.huanle.qq.com",
            "hlsjwshall.huanle.qq.com",
            "long.wxagame.weixin.qq.com",
            "guandangamelog.huanle.qq.com",
        )
        if (
                self._offline_eval_sync is not None
                and isinstance(self._accepted_host, str)
                and is_offline_eval_host(self._accepted_host)
                and self._accepted_host not in default_hosts
        ):
            allowed_hosts = (self._accepted_host,)
        else:
            allowed_hosts = default_hosts
        return RuntimeOptions(
            helper_path=helper, addon_path=addon, scoped_proxy=True,
            allowed_hosts=allowed_hosts,
            require_certificate=True,
        )

    def _build_runtime(self) -> Any:
        if self._runtime_factory is None:
            raise RuntimeError("runtime composition is unavailable")
        options = self._mode_options()
        paths = RuntimePaths.from_mapping(self.paths)
        diagnostics = self._diagnostics_factory() if self._diagnostics_factory is not None else None
        return self._runtime_factory(
            paths, on_frame=self._on_frame, on_status=self._on_runtime_status,
            options=options, diagnostics=diagnostics)

    @staticmethod
    def _allocate_ephemeral_loopback_port(fallback: int = 18080) -> int:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind(("127.0.0.1", 0))
            return int(probe.getsockname()[1])
        except OSError:
            return fallback
        finally:
            probe.close()

    def _ensure_certificate_material(self) -> None:
        """Start the helper briefly so the capture runtime creates its per-install CA.

        This never changes Windows proxy settings. Trust is installed only later
        by RuntimeService after the user has explicitly consented.
        """
        conf = self.paths["cert_dir"]
        cert = conf / "mitmproxy-ca-cert.cer"
        ca_key = conf / "mitmproxy-ca.pem"
        if cert.is_file() and cert.stat().st_size > 128 and ca_key.is_file() and ca_key.stat().st_size > 128:
            return
        options = self._mode_options()
        helper = options.helper_path
        if helper is None or not helper.is_file():
            raise RuntimeError("采集组件未安装")
        conf.mkdir(parents=True, exist_ok=True)
        port = self._allocate_ephemeral_loopback_port()
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        process = subprocess.Popen(
            [
                str(helper),
                "--mode", "regular",
                "--listen-host", "127.0.0.1",
                "--listen-port", str(port),
                "--set", f"confdir={conf}",
                "--quiet",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        try:
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                if (
                    cert.is_file()
                    and cert.stat().st_size > 128
                    and ca_key.is_file()
                    and ca_key.stat().st_size > 128
                ):
                    return
                if process.poll() is not None:
                    raise RuntimeError("采集组件无法生成本机证书")
                time.sleep(.1)
            raise RuntimeError("本机证书准备超时")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()

    @staticmethod
    def _certificate_summary(state: str, message: str = "") -> str:
        """Translate certificate lifecycle states into actionable UI text."""
        state = str(state or "unknown").lower()
        if state in {"trusted", "ready", "installed", "already_trusted", "ok"}:
            return "本机网络组件已授权"
        if state == "missing":
            return "尚未生成本机网络证书，点击“开始使用”完成准备"
        if state in {"untrusted", "error"}:
            return "本机证书未被当前 Windows 用户信任，请重新授权或查看诊断"
        if state in {"consent_required", "unknown"}:
            return "首次使用需要你确认授权"
        return message or "本机网络组件状态异常，请打开诊断"

    def refresh_preflight(self) -> None:
        """Refresh side-effect-free certificate state for the first-use UI."""
        try:
            if self._certificate_inspector is None:
                return
            status = self._certificate_inspector(self.paths["cert_dir"])
            state = str(getattr(status, "state", "unknown"))
            message = str(getattr(status, "message", ""))
            self._status({
                "certificate_state": state,
                "certificate_summary": self._certificate_summary(state, message),
                "certificate_fingerprint": str(getattr(status, "fingerprint", "")),
            })
        except Exception as exc:
            self.log.write("certificate_preflight_failed", level="ERROR", message=type(exc).__name__)
            self._status({
                "certificate_state": "error",
                "certificate_summary": "无法检查本机网络证书，请打开诊断",
                "error_message": "证书状态检查失败",
            })

    def authorize(self, consent: bool) -> None:
        if not consent:
            self._status({"phase":"idle","busy":False,"title":"尚未连接","detail":"未授权，网络设置没有修改。"})
            return
        self._run_async("certificate", self._authorize_impl, consent)

    def _authorize_impl(self, consent: bool) -> None:
        self._status({"phase":"preparing","busy":True,"title":"正在准备","detail":"正在准备本机网络组件，请稍候。"})
        try:
            self._ensure_certificate_material()
            if self._runtime is None:
                self._runtime=self._build_runtime()
            result=self._runtime.prepare_certificate(bool(consent))
            certificate = result.get("certificate") or {}
            certificate_state = str(certificate.get("state", result.get("state", "unknown")))
            certificate_message = str(certificate.get("message", result.get("message", "")))
            certificate_data = {
                "certificate_state": certificate_state,
                "certificate_summary": self._certificate_summary(certificate_state, certificate_message),
                "certificate_fingerprint": str(certificate.get("fingerprint", "")),
            }
            if not result.get("ok"):
                self.log.write(
                    "certificate_prepare_rejected",
                    level="ERROR",
                    state=certificate_state,
                    message=str(result.get("message", "证书初始化失败"))[:200],
                )
                self._status({"phase":"error","busy":False,
                              "error_message":result.get("message","证书初始化失败"),
                              "detail":self._certificate_summary(certificate_state, certificate_message),
                              **certificate_data})
                return
            self._status(certificate_data)
            self._start_impl()
        except Exception as exc:
            self.log.write("certificate_prepare_failed", level="ERROR", message=type(exc).__name__)
            self._status({"phase":"error","busy":False,"error_message":"网络组件初始化失败","detail":"请打开诊断查看处理建议。"})
    @property
    def accepted_host(self) -> str | None:
        return self._accepted_host

    def attach_rematch(self, observer) -> None:
        self._rematch = observer

    def _clear_offline_eval_tracking_locked(self) -> None:
        self._offline_eval_peer_cache.clear()
        self._offline_eval_peer_meta.clear()
        self._offline_eval_remote_to_local.clear()
        self._offline_eval_local_to_remotes.clear()
        self._offline_eval_closed_matches.clear()
        self._offline_eval_closed_remotes.clear()
        self._current_game_deal_wall_ts = 0.0

    def attach_peer_sync(self, service: Any | None) -> None:
        """Attach the transport peer-sync service for redacted diagnostics visibility."""
        with self._lock:
            self._peer_sync = service

    @property
    def win_stats_store(self) -> Any:
        return self._win_stats

    def attach_peer_win_stats_sync(self, coordinator: Any | None) -> None:
        """Attach or detach the real-time E2EE settled win-stats sync coordinator."""
        with self._lock:
            prev = self._peer_win_stats_sync
            self._peer_win_stats_sync = coordinator
        if prev is not None and prev is not coordinator:
            close_fn = getattr(prev, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        coord = getattr(self, "_stats_coordinator", None)
        if coord is not None:
            attach_fn = getattr(coord, "attach_peer_win_stats_sync", None)
            if callable(attach_fn):
                attach_fn(coordinator)

    def on_peer_win_stats_merged(self, merged_games: int = 0) -> None:
        """Thread-safely refresh win-stats & data-transfer UI after remote match merge."""
        if int(merged_games or 0) <= 0:
            return
        self._publish_win_stats()
        if self._data_transfer is not None:
            self._publish_data_transfer()

    def _close_peer_win_stats_sync(self) -> None:
        with self._lock:
            sync = self._peer_win_stats_sync
            self._peer_win_stats_sync = None
        coord = getattr(self, "_stats_coordinator", None)
        if coord is not None:
            attach_fn = getattr(coord, "attach_peer_win_stats_sync", None)
            if callable(attach_fn):
                attach_fn(None)
        if sync is not None:
            close_fn = getattr(sync, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def clear_offline_eval_partner_cache(self) -> None:
        """Clear stale peer observations on room switch without disrupting the local match."""
        with self._lock:
            self._offline_eval_peer_cache.clear()
            self._offline_eval_peer_meta.clear()
            self._offline_eval_remote_to_local.clear()
            self._offline_eval_local_to_remotes.clear()
            self._offline_eval_closed_remotes.clear()
            state = self.session.state
            if state is not None:
                state.clear_offline_eval_peer_observations()
            partner_payload = self._build_partner_hand_payload_locked()
        self._emit_partner_hand(partner_payload)

    def attach_offline_eval_sync(self, coordinator: Any | None) -> None:
        """Attach or detach the explicit offline-evaluation peer observation coordinator."""
        with self._lock:
            prev = self._offline_eval_sync
            self._offline_eval_sync = coordinator
            self._clear_offline_eval_tracking_locked()
            partner_payload = self._build_partner_hand_payload_locked()
        if prev is not None and prev is not coordinator:
            set_obs = getattr(prev, "set_observation_callback", None)
            if callable(set_obs):
                set_obs(None)
            set_del = getattr(prev, "set_delivery_callback", None)
            if callable(set_del):
                set_del(None)
        if coordinator is not None:
            set_obs = getattr(coordinator, "set_observation_callback", None)
            if callable(set_obs):
                set_obs(self._on_offline_eval_peer_observation)
            set_del = getattr(coordinator, "set_delivery_callback", None)
            if callable(set_del):
                set_del(self._on_offline_eval_delivery)
        self._emit_partner_hand(partner_payload)

    def _emit_partner_hand(self, payload: dict[str, Any] | None) -> None:
        if payload is None:
            return
        apply_fn = getattr(self.viewmodel, "apply_partner_hand", None)
        if callable(apply_fn):
            try:
                apply_fn(payload)
            except Exception:
                pass

    def _build_partner_hand_payload_locked(self) -> dict[str, Any]:
        """Project ephemeral teammate hand for UI display ONLY (never persisted/exported)."""
        empty = {
            "visible": False,
            "synced": False,
            "cards": [],
            "level": 0,
            "count": 0,
            "status": "idle",
            "status_text": "",
            "seat_label": "对家",
        }
        if self._offline_eval_sync is None or getattr(self.viewmodel, "demoMode", False):
            return empty
        if self._peer_sync is not None and not getattr(self._peer_sync, "configured", True):
            return empty
        state = self.session.state
        if state is None or state.phase not in {"waiting_start", "active"}:
            return empty

        my_seat = int(state.my_seat) if isinstance(state.my_seat, int) else -1
        partner_seat = (my_seat + 2) % 4 if my_seat in range(4) else -1
        level = int(state.level or 0)
        peer_map = state.offline_eval_peer_observations
        chosen: OfflineEvalPeerObservation | None = None
        if peer_map:
            if partner_seat in range(4):
                for candidate in peer_map.values():
                    if candidate.seat == partner_seat:
                        chosen = candidate
                        break
                if chosen is None and len(peer_map) == 1:
                    sole = next(iter(peer_map.values()))
                    if sole.seat == -1 and sole.seat != my_seat:
                        chosen = sole
            elif len(peer_map) == 1:
                sole = next(iter(peer_map.values()))
                if sole.seat == -1 or my_seat == -1 or sole.seat != my_seat:
                    chosen = sole

        if chosen is not None and str(chosen.phase).strip().lower() != "ended":
            cards = list(chosen.cards)
            finished = len(cards) == 0 and str(chosen.phase).strip().lower() == "playing"
            return {
                "visible": True,
                "synced": True,
                "cards": cards,
                "level": level,
                "count": len(cards),
                "status": "finished" if finished else "synced",
                "status_text": "已出完" if finished else "实时同步",
                "seat_label": "对家",
            }

        if partner_seat in range(4):
            rem = state.remaining
            if isinstance(rem, (list, tuple)) and len(rem) == 4 and int(rem[partner_seat]) == 0:
                return {
                    "visible": True,
                    "synced": True,
                    "cards": [],
                    "level": level,
                    "count": 0,
                    "status": "finished",
                    "status_text": "已出完",
                    "seat_label": "对家",
                }
            known_rem = int(rem[partner_seat]) if isinstance(rem, (list, tuple)) and len(rem) == 4 else 0
            return {
                "visible": True,
                "synced": False,
                "cards": [],
                "level": level,
                "count": max(0, known_rem),
                "status": "waiting",
                "status_text": "等待队友同步",
                "seat_label": "对家",
            }

        return {
            "visible": True,
            "synced": False,
            "cards": [],
            "level": level,
            "count": 0,
            "status": "waiting",
            "status_text": "等待队友同步",
            "seat_label": "对家",
        }

    def offline_eval_peer_observations(self) -> dict[str, OfflineEvalPeerObservation]:
        """Return current game's isolated offline-eval peer observations (empty in live mode)."""
        with self._lock:
            state = self.session.state
            if state is not None:
                return state.offline_eval_peer_observations
            if self._current_game_id and self._current_game_id in self._offline_eval_peer_cache:
                return dict(self._offline_eval_peer_cache[self._current_game_id])
            return {}

    def _mark_offline_eval_match_closed_locked(self, match_id: str) -> None:
        clean = str(match_id or "").strip()
        if not clean:
            return
        if clean in self._offline_eval_closed_matches:
            self._offline_eval_closed_matches.remove(clean)
        self._offline_eval_closed_matches.append(clean)
        while len(self._offline_eval_closed_matches) > 64:
            self._offline_eval_closed_matches.pop(0)

    def _mark_offline_eval_remote_closed_locked(
        self, sender_id: str, sender_boot_id: str, remote_match_id: str
    ) -> None:
        clean_sender = str(sender_id or "").strip()
        clean_boot = str(sender_boot_id or "").strip()
        clean_match = str(remote_match_id or "").strip()
        if not clean_sender or not clean_match:
            return
        key = (clean_sender, clean_boot, clean_match)
        if key in self._offline_eval_closed_remotes:
            self._offline_eval_closed_remotes.remove(key)
        self._offline_eval_closed_remotes.append(key)
        while len(self._offline_eval_closed_remotes) > 128:
            self._offline_eval_closed_remotes.pop(0)

    def _is_offline_eval_remote_closed_locked(
        self, sender_id: str, sender_boot_id: str, remote_match_id: str
    ) -> bool:
        clean_sender = str(sender_id or "").strip()
        clean_boot = str(sender_boot_id or "").strip()
        clean_match = str(remote_match_id or "").strip()
        if clean_boot:
            return (clean_sender, clean_boot, clean_match) in self._offline_eval_closed_remotes
        if clean_match in self._offline_eval_closed_matches:
            return True
        return any(
            s == clean_sender and m == clean_match
            for s, _b, m in self._offline_eval_closed_remotes
        )

    def _bind_offline_eval_remote_locked(
        self, sender_id: str, sender_boot_id: str, remote_match_id: str, local_game_id: str
    ) -> None:
        key = (sender_id, sender_boot_id, remote_match_id)
        self._offline_eval_remote_to_local[key] = local_game_id
        self._offline_eval_local_to_remotes.setdefault(local_game_id, set()).add(key)

    def _close_offline_eval_local_game_locked(self, local_game_id: str) -> None:
        clean_local = str(local_game_id or "").strip()
        if not clean_local:
            return
        self._mark_offline_eval_match_closed_locked(clean_local)
        bound_remotes = self._offline_eval_local_to_remotes.pop(clean_local, set())
        for remote_key in bound_remotes:
            s_id, b_id, r_match = remote_key
            self._mark_offline_eval_remote_closed_locked(s_id, b_id, r_match)
            if self._offline_eval_remote_to_local.get(remote_key) == clean_local:
                self._offline_eval_remote_to_local.pop(remote_key, None)
            per_match = self._offline_eval_peer_cache.get(r_match)
            if per_match is not None:
                cached_obs = per_match.get(s_id)
                if cached_obs is not None and (not b_id or cached_obs.sender_boot_id == b_id):
                    per_match.pop(s_id, None)
                    self._offline_eval_peer_meta.pop((r_match, s_id), None)
                if not per_match:
                    self._offline_eval_peer_cache.pop(r_match, None)
        direct_cached = self._offline_eval_peer_cache.pop(clean_local, None)
        if direct_cached:
            for s_id, obs in direct_cached.items():
                self._mark_offline_eval_remote_closed_locked(s_id, obs.sender_boot_id, clean_local)
                self._offline_eval_peer_meta.pop((clean_local, s_id), None)
        state = self.session.state
        if state is not None and state.game_id == clean_local:
            for obs in state.offline_eval_peer_observations.values():
                self._mark_offline_eval_remote_closed_locked(
                    obs.sender_id, obs.sender_boot_id, clean_local
                )

    def _can_align_offline_eval_remote_locked(
        self,
        *,
        state: GameState,
        sender_id: str,
        sender_boot_id: str,
        remote_match_id: str,
        seat: int,
        phase: str,
        cards: tuple[int, ...],
        level: int,
        first_seat: int | None,
        deal_ts: float,
    ) -> bool:
        """6-gate fail-closed cross-PC match_id alignment when local game counters are offset."""
        # Gate 1: active/waiting local game with no existing bound observation from this sender.
        if state.phase not in {"waiting_start", "active"}:
            return False
        if sender_id in state.offline_eval_peer_observations:
            return False
        # Gate 2: remote match must not have been closed previously.
        if self._is_offline_eval_remote_closed_locked(sender_id, sender_boot_id, remote_match_id):
            return False
        # Gate 6: remote match must not already be bound to another local game.
        alias_key = (sender_id, sender_boot_id, remote_match_id)
        existing_local = self._offline_eval_remote_to_local.get(alias_key)
        if existing_local is not None and existing_local != state.game_id:
            return False
        # Gate 3: public table level must match strictly.
        if level <= 0 or level != state.level:
            return False
        # Gate 4: physical 108-card disjointness, distinct confirmed seats, consistent first_seat.
        if seat in range(4) and state.my_seat in range(4) and seat == state.my_seat:
            return False
        if first_seat is not None and state.first_seat is not None and first_seat != state.first_seat:
            return False
        if cards:
            card_set = set(cards)
            if not card_set.isdisjoint(state.hand):
                return False
            if not card_set.isdisjoint(state._played_public):
                return False
        else:
            if phase != "playing" or first_seat is None or state.first_seat != first_seat:
                return False
        # Gate 5: deal wall-clock timestamp must fall within ±60s of this local game's deal.
        local_deal_ts = self._current_game_deal_wall_ts
        if deal_ts <= 0.0 or local_deal_ts <= 0.0 or abs(deal_ts - local_deal_ts) > 60.0:
            return False
        return True

    def _reset_offline_eval_sync_locked(self) -> None:
        self._clear_offline_eval_tracking_locked()
        state = self.session.state
        if state is not None:
            state.clear_offline_eval_peer_observations()
        coord = self._offline_eval_sync
        if coord is not None:
            reset_fn = getattr(coord, "reset", None)
            if callable(reset_fn):
                reset_fn()
        self._emit_partner_hand(self._build_partner_hand_payload_locked())

    def _invalidate_offline_eval_current_game_locked(self) -> None:
        """Invalidate and notify peer when the current local game pauses on an engine error."""
        coord = self._offline_eval_sync
        if coord is None or getattr(self.viewmodel, "demoMode", False):
            return
        state = self.session.state
        gid = self._current_game_id or (state.game_id if state is not None else "")
        if not gid:
            return
        self._close_offline_eval_local_game_locked(gid)
        if state is not None:
            state.clear_offline_eval_peer_observations()
        seat_end = int(state.my_seat) if state is not None else -1
        level_end = int(state.level) if state is not None else 0
        sv_end = int(state.state_version) if state is not None else 0
        coord.end_match(
            gid,
            seat=seat_end,
            level=level_end,
            state_version=sv_end,
        )
        self._emit_partner_hand(self._build_partner_hand_payload_locked())

    def _close_offline_eval_sync(self) -> None:
        with self._lock:
            coord = self._offline_eval_sync
            self._offline_eval_sync = None
            self._clear_offline_eval_tracking_locked()
            partner_payload = self._build_partner_hand_payload_locked()
        self._emit_partner_hand(partner_payload)
        if coord is not None:
            close_fn = getattr(coord, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def _hydrate_offline_eval_peer_cache_locked(self, match_id: str) -> list[tuple[str, str, str, int]]:
        state = self.session.state
        if state is None or state.game_id != match_id:
            return []
        aligned_events: list[tuple[str, str, str, int]] = []
        # Pass 1: exact match_id fast path.
        cached = self._offline_eval_peer_cache.get(match_id)
        if cached:
            for obs in cached.values():
                if self._is_offline_eval_remote_closed_locked(
                    obs.sender_id, obs.sender_boot_id, match_id
                ):
                    continue
                try:
                    applied = state.apply_offline_eval_peer_observation(
                        match_id=match_id,
                        sender_id=obs.sender_id,
                        seat=obs.seat,
                        phase=obs.phase,
                        rev=obs.rev,
                        cards=obs.cards,
                        received_at=obs.received_at,
                        sender_boot_id=obs.sender_boot_id,
                    )
                    if applied:
                        self._bind_offline_eval_remote_locked(
                            obs.sender_id, obs.sender_boot_id, match_id, match_id
                        )
                except StateError:
                    continue
        # Pass 2: cross-PC match_id offset auto-alignment for any unbound sender.
        for remote_match_id, per_match in reversed(list(self._offline_eval_peer_cache.items())):
            if remote_match_id == match_id:
                continue
            for sender_id, obs in per_match.items():
                level, first_seat, deal_ts = self._offline_eval_peer_meta.get(
                    (remote_match_id, sender_id), (0, None, 0.0)
                )
                if not self._can_align_offline_eval_remote_locked(
                    state=state,
                    sender_id=sender_id,
                    sender_boot_id=obs.sender_boot_id,
                    remote_match_id=remote_match_id,
                    seat=obs.seat,
                    phase=obs.phase,
                    cards=obs.cards,
                    level=level,
                    first_seat=first_seat,
                    deal_ts=deal_ts,
                ):
                    continue
                try:
                    applied = state.apply_offline_eval_peer_observation(
                        match_id=match_id,
                        sender_id=obs.sender_id,
                        seat=obs.seat,
                        phase=obs.phase,
                        rev=obs.rev,
                        cards=obs.cards,
                        received_at=obs.received_at,
                        sender_boot_id=obs.sender_boot_id,
                    )
                except StateError:
                    continue
                if applied:
                    self._bind_offline_eval_remote_locked(
                        obs.sender_id, obs.sender_boot_id, remote_match_id, match_id
                    )
                    aligned_events.append((sender_id[:8], remote_match_id, match_id, level))
        return aligned_events

    def _on_offline_eval_delivery(self, snap: Any, ok: bool, reason: str) -> None:
        # Card-free metadata only so diagnostics exports remain strictly free of hands.
        self.log.write(
            "offline_eval_obs_tx",
            level="INFO" if ok else "WARNING",
            match_id=str(getattr(snap, "match_id", "")),
            seat=int(getattr(snap, "seat", -1)),
            phase=str(getattr(snap, "phase", "")),
            rev=int(getattr(snap, "rev", 0)),
            card_count=len(getattr(snap, "cards", ()) or ()),
            ok=bool(ok),
            reason=str(reason or "")[:96],
        )

    def _on_offline_eval_peer_observation(self, obs: Any) -> None:
        """Apply parsed inbound peer seat observation to isolated offline-eval state."""
        match_id = str(getattr(obs, "match_id", "") or "").strip()
        sender_id = str(getattr(obs, "sender_id", "") or "").strip()
        sender_boot_id = str(getattr(obs, "sender_boot_id", "") or "").strip()
        phase = str(getattr(obs, "phase", "") or "").strip().lower()
        seat = int(getattr(obs, "seat", -1))
        rev = int(getattr(obs, "rev", 0))
        cards = tuple(getattr(obs, "cards", ()) or ())
        received_at = float(getattr(obs, "received_at", 0.0) or 0.0)
        level = int(getattr(obs, "level", 0) or 0)
        raw_first = getattr(obs, "first_seat", None)
        first_seat = int(raw_first) if type(raw_first) is int and 0 <= raw_first <= 3 else None
        deal_ts = float(getattr(obs, "deal_ts", 0.0) or 0.0)
        if not match_id or not sender_id or rev < 1:
            return

        applied_to_state = False
        buffered = False
        ignored_closed = False
        aligned_local_id = ""
        alias_conflict_revoked = False
        with self._lock:
            if self._controller_closed or self._offline_eval_sync is None:
                return
            if self._is_offline_eval_remote_closed_locked(sender_id, sender_boot_id, match_id):
                ignored_closed = True
            else:
                state = self.session.state
                alias_key = (sender_id, sender_boot_id, match_id)
                target_local_id = self._offline_eval_remote_to_local.get(alias_key)
                if phase == "ended":
                    self._mark_offline_eval_remote_closed_locked(sender_id, sender_boot_id, match_id)
                    if target_local_id is not None:
                        self._offline_eval_remote_to_local.pop(alias_key, None)
                        rem_set = self._offline_eval_local_to_remotes.get(target_local_id)
                        if rem_set is not None:
                            rem_set.discard(alias_key)
                    per_match = self._offline_eval_peer_cache.get(match_id)
                    if per_match is not None:
                        per_match.pop(sender_id, None)
                        self._offline_eval_peer_meta.pop((match_id, sender_id), None)
                        if not per_match:
                            self._offline_eval_peer_cache.pop(match_id, None)
                    effective_local_id = target_local_id or match_id
                    if state is not None and state.game_id == effective_local_id:
                        try:
                            applied_to_state = state.apply_offline_eval_peer_observation(
                                match_id=effective_local_id,
                                sender_id=sender_id,
                                seat=seat,
                                phase="ended",
                                rev=rev,
                                cards=(),
                                received_at=received_at,
                                sender_boot_id=sender_boot_id,
                            )
                        except StateError:
                            applied_to_state = False
                else:
                    peer_obs = OfflineEvalPeerObservation(
                        match_id=match_id,
                        sender_id=sender_id,
                        seat=seat,
                        phase=phase,
                        rev=rev,
                        cards=cards,
                        received_at=received_at,
                        sender_boot_id=sender_boot_id,
                    )
                    per_match = self._offline_eval_peer_cache.setdefault(match_id, {})
                    existing = per_match.get(sender_id)
                    same_boot = (
                        existing is not None
                        and (
                            not sender_boot_id
                            or not existing.sender_boot_id
                            or sender_boot_id == existing.sender_boot_id
                        )
                    )
                    if existing is None or not same_boot or rev > existing.rev:
                        per_match[sender_id] = peer_obs
                        self._offline_eval_peer_meta[(match_id, sender_id)] = (
                            level,
                            first_seat,
                            deal_ts,
                        )
                    while len(self._offline_eval_peer_cache) > 8:
                        oldest_key = next(iter(self._offline_eval_peer_cache))
                        if oldest_key == match_id:
                            break
                        dropped = self._offline_eval_peer_cache.pop(oldest_key, None) or {}
                        for dropped_sender in dropped:
                            self._offline_eval_peer_meta.pop((oldest_key, dropped_sender), None)

                    effective_local_id = ""
                    if (
                        state is not None
                        and state.phase not in {"ended", "settled"}
                    ):
                        if state.game_id == match_id:
                            effective_local_id = state.game_id
                            self._bind_offline_eval_remote_locked(
                                sender_id, sender_boot_id, match_id, state.game_id
                            )
                        elif target_local_id == state.game_id:
                            if seat in range(4) and state.my_seat in range(4) and seat == state.my_seat:
                                # Dynamic fail-closed: confirmed same seat invalidates cross-match alias.
                                self._offline_eval_remote_to_local.pop(alias_key, None)
                                rem_set = self._offline_eval_local_to_remotes.get(state.game_id)
                                if rem_set is not None:
                                    rem_set.discard(alias_key)
                                state.clear_offline_eval_peer_observations()
                                alias_conflict_revoked = True
                            else:
                                effective_local_id = state.game_id
                        elif target_local_id is None and self._can_align_offline_eval_remote_locked(
                            state=state,
                            sender_id=sender_id,
                            sender_boot_id=sender_boot_id,
                            remote_match_id=match_id,
                            seat=seat,
                            phase=phase,
                            cards=cards,
                            level=level,
                            first_seat=first_seat,
                            deal_ts=deal_ts,
                        ):
                            effective_local_id = state.game_id
                            self._bind_offline_eval_remote_locked(
                                sender_id, sender_boot_id, match_id, state.game_id
                            )
                            aligned_local_id = state.game_id

                    if effective_local_id and state is not None:
                        try:
                            applied_to_state = state.apply_offline_eval_peer_observation(
                                match_id=effective_local_id,
                                sender_id=sender_id,
                                seat=seat,
                                phase=phase,
                                rev=rev,
                                cards=cards,
                                received_at=received_at,
                                sender_boot_id=sender_boot_id,
                            )
                        except StateError:
                            applied_to_state = False
                    elif not alias_conflict_revoked:
                        buffered = True
            partner_payload = self._build_partner_hand_payload_locked()

        self._emit_partner_hand(partner_payload)

        # Card-free structured metadata in DiagnosticLog; detailed cards stay in
        # the isolated guance.offline_eval_sync Python debug logger.
        if aligned_local_id:
            self.log.write(
                "offline_eval_match_aligned",
                sender_id=sender_id[:8],
                remote_match_id=match_id,
                local_game_id=aligned_local_id,
                game_level=level,
            )
        self.log.write(
            "offline_eval_obs_rx",
            match_id=match_id,
            sender_id=sender_id[:8],
            seat=seat,
            phase=phase,
            rev=rev,
            card_count=len(cards),
            applied=applied_to_state,
            buffered=buffered,
            ignored_closed=ignored_closed,
        )

    def _sync_offline_eval_state_update(
        self,
        *,
        game_id: str,
        prev_game_id: str,
        state_phase: str,
        update: EngineUpdate,
        table: dict[str, Any] | None,
    ) -> None:
        coord = self._offline_eval_sync
        if coord is None or getattr(self.viewmodel, "demoMode", False) or not game_id:
            return
        if update.message == "information":
            return

        aligned_events: list[tuple[str, str, str, int]] = []
        with self._lock:
            if prev_game_id and prev_game_id != game_id:
                self._close_offline_eval_local_game_locked(prev_game_id)
                now_wall = time.time()
                for stale_id in list(self._offline_eval_peer_cache):
                    if stale_id == game_id:
                        continue
                    per_match = self._offline_eval_peer_cache.get(stale_id) or {}
                    keep_any = False
                    for s_id, cached_obs in list(per_match.items()):
                        _lvl, _fs, d_ts = self._offline_eval_peer_meta.get(
                            (stale_id, s_id), (0, None, 0.0)
                        )
                        is_fresh = d_ts > 0.0 and abs(now_wall - d_ts) <= 60.0
                        if is_fresh and not self._is_offline_eval_remote_closed_locked(
                            s_id, cached_obs.sender_boot_id, stale_id
                        ):
                            keep_any = True
                        else:
                            per_match.pop(s_id, None)
                            self._offline_eval_peer_meta.pop((stale_id, s_id), None)
                    if not keep_any:
                        self._offline_eval_peer_cache.pop(stale_id, None)
                if game_id in self._offline_eval_closed_matches:
                    self._offline_eval_closed_matches.remove(game_id)

            if state_phase in {"ended", "settled"}:
                self._close_offline_eval_local_game_locked(game_id)
                state = self.session.state
                if state is not None and state.game_id == game_id:
                    state.clear_offline_eval_peer_observations()
                try:
                    seat_end = int(update.data.get("my_seat", -1))
                except (TypeError, ValueError):
                    seat_end = -1
                level_end = int(update.data.get("level", 0) or 0)
                sv_end = int(update.data.get("state_version", 0) or 0)
                coord.end_match(
                    game_id,
                    seat=seat_end,
                    level=level_end,
                    state_version=sv_end,
                )
                partner_payload = self._build_partner_hand_payload_locked()
                self._emit_partner_hand(partner_payload)
                return

            if state_phase not in {"waiting_start", "active"}:
                partner_payload = self._build_partner_hand_payload_locked()
                self._emit_partner_hand(partner_payload)
                return

            if prev_game_id != game_id or self._current_game_deal_wall_ts <= 0.0:
                self._current_game_deal_wall_ts = time.time()

            if prev_game_id != game_id:
                aligned_events = self._hydrate_offline_eval_peer_cache_locked(game_id)

            state = self.session.state
            # Dynamic fail-closed: if local seat just confirmed and conflicts with an aliased remote seat, revoke it.
            if state is not None and state.game_id == game_id and state.my_seat in range(4):
                bound_remotes = self._offline_eval_local_to_remotes.get(game_id, set())
                for s_id, peer_obs in list(state.offline_eval_peer_observations.items()):
                    if peer_obs.seat == state.my_seat:
                        is_aliased = any(
                            rs == s_id and rm != game_id
                            for rs, _rb, rm in bound_remotes
                        )
                        if is_aliased:
                            for rk in [k for k in bound_remotes if k[0] == s_id and k[2] != game_id]:
                                self._offline_eval_remote_to_local.pop(rk, None)
                                bound_remotes.discard(rk)
                            state.clear_offline_eval_peer_observations()
                            break

            cards: list[int] | None = None
            if isinstance(table, dict) and isinstance(table.get("hand"), (list, tuple)):
                cards = list(table["hand"])
            else:
                if state is not None and state.game_id == game_id:
                    cards = sorted(state.hand)
            if cards is None:
                return
            try:
                seat = int(update.data.get("my_seat", -1))
            except (TypeError, ValueError):
                seat = -1
            level = int(update.data.get("level", 0) or 0)
            state_version = int(update.data.get("state_version", 0) or 0)
            remaining = update.data.get("remaining")
            raw_first = update.data.get("first_seat")
            first_seat = (
                int(raw_first)
                if type(raw_first) is int and 0 <= raw_first <= 3
                else (state.first_seat if state is not None else None)
            )
            eval_phase = "deal" if state_phase == "waiting_start" else "playing"
            coord.publish_snapshot(
                match_id=game_id,
                seat=seat,
                phase=eval_phase,
                cards=cards,
                level=level,
                state_version=state_version,
                remaining=remaining if isinstance(remaining, (list, tuple)) else None,
                first_seat=first_seat,
                deal_ts=self._current_game_deal_wall_ts,
            )
            partner_payload = self._build_partner_hand_payload_locked()

        self._emit_partner_hand(partner_payload)

        for short_sender, remote_mid, local_gid, lvl in aligned_events:
            self.log.write(
                "offline_eval_match_aligned",
                sender_id=short_sender,
                remote_match_id=remote_mid,
                local_game_id=local_gid,
                game_level=lvl,
            )

    def _rematch_capture(self, running: bool) -> None:
        if self._rematch is not None:
            if not running:
                # A model/capture callback holding _lock must not delay revocation.
                self._rematch.set_running(False)
                return
            with self._lock:
                self._rematch_generation += 1
                self._rematch_interrupted = False
                self._rematch.set_running(True)

    def preload_model(self) -> bool:
        """Warm up the currently selected model worker in the background without starting capture.

        Intentionally NOT invoked inside ``__init__`` so headless/construction callers
        preserve the lazy ``uninitialized`` contract until explicitly started or preloaded
        by the desktop GUI after window presentation.
        """
        with self._lock:
            if (
                self._controller_closed
                or self._selection_failed
                or self._selection_in_progress
                or getattr(self, "_no_selection", False)
                or getattr(self.viewmodel, "demoMode", False)
            ):
                return False
            model = self._model
        if isinstance(model, ModelService):
            state = model.status.get("model_status")
            if state == "closed":
                model = self._create_model_service()
                state = model.status.get("model_status")
            if state in {"ready", "loading"}:
                return True
            if state != "uninitialized":
                return False
        try:
            model.start()
        except Exception:
            return False
        self.log.write("model_preload_started")
        return True

    def start(self) -> None:
        self._run_async("start", self._start_impl)

    def _start_impl(self) -> None:
        self._rematch_capture(False)
        self._status({"phase":"preparing","busy":True,"title":"正在准备","detail":"正在启动对局采集。"})
        try:
            # A new capture run starts a fresh transport/session boundary. This
            # is also the explicit recovery path after an active reconnect or
            # protocol error has put the previous engine into fail-closed mode.
            with self._lock:
                self._close_training_recorder()
                self._training_failed = False
                self._training_stopped = False
                self.session.reset()
                self._reset_offline_eval_sync_locked()
                self._rematch_connection = None
                self._last_frame_received_at = None
                self._clear_recommendation_state_locked()
                self._table_game_key = None
                self._table_seat_confirmed = False
                self._stop_after_game = False
                self.viewmodel.apply_table_state({})
            self.viewmodel.apply_observation({})
            self._current_game_id = ""
            self._primary_engine_error = None
            self._engine_error_repeats = 0
            self._model.invalidate()
            self.viewmodel.clear_advice("新的采集会话已开始，等待新局。")
            if not self._capture_port_available():
                self._close_training_recorder()
                self._status({"phase":"error","running":False,"connected":False,"busy":False,
                              "error_message":"采集端口 18080 已被占用",
                              "detail":"请关闭旧的掼策/mitmdump 进程后再开始使用。"})
                return
            self._open_debug_recorder()
            if self._runtime is None:self._runtime=self._build_runtime()
            result=self._runtime.start()
            if result.get("ok"):
                self._rematch_capture(True)
                self._ensure_training_recorder()
                if isinstance(self._model, ModelService) and self._model.status.get("model_status") == "closed":
                    self._create_model_service()
                if not self._selection_failed and not self._selection_in_progress \
                        and not getattr(self, '_no_selection', False):
                    self._model.start()
                self._status({"phase":"waiting","running":True,"connected":True,"busy":False,"stop_after_game":False,"network_mode":result.get("mode","direct"),"detail":"采集已启动。请关闭当前大掼蛋小程序，重新打开大掼蛋并进入“经典玩法”实际对局；只停留在首页或大厅不会产生局面。"})
                self._publish_blade_health(self._blade_health.reset_session())
            else:
                self._close_debug_recorder()
                self._close_training_recorder()
                self.log.write(
                    "runtime_start_rejected",
                    level="ERROR",
                    error_code=str(result.get("error_code", "")),
                    message=str(result.get("message", "采集启动失败"))[:200],
                )
                self._status({"phase":"error","running":False,"connected":False,"busy":False,"error_message":result.get("message","采集启动失败"),"detail":"当前无法安全启动采集。"})
        except Exception as exc:
            self._rematch_capture(False)
            self._close_debug_recorder()
            self._close_training_recorder()
            self.log.write("runtime_start_failed", level="ERROR", message=type(exc).__name__)
            self._status({"phase":"error","running":False,"connected":False,"busy":False,"error_message":"采集服务启动失败","detail":"请打开诊断。"})
    def _has_active_game_in_progress(self) -> bool:
        state = getattr(self.session, "state", None)
        if state is None:
            return False
        return bool(getattr(state, "game_id", "")) and getattr(state, "phase", "") not in {"ended", "settled"}

    def request_stop_graceful(self) -> None:
        """Stop after current game on 1st click mid-game; 2nd click or idle stops immediately."""
        with self._lock:
            if self._stop_after_game:
                self._stop_after_game = False
                stop_now = True
            elif self._has_active_game_in_progress():
                self._stop_after_game = True
                stop_now = False
            else:
                stop_now = True
        if not stop_now:
            self._rematch_capture(False)
            self._status({
                "stop_after_game": True,
                "detail": "本局结束后自动停止采集并恢复代理（再次点击立即停止）",
            })
            return
        self.stop()

    def stop(self) -> None:
        self._stop_after_game = False
        self._rematch_capture(False)
        self._run_async("stop", self._stop_impl)

    def _stop_impl(self, recovery_message: str = "") -> None:
        self._stop_after_game = False
        self._rematch_capture(False)
        with self._lock:
            last_turn = self._latest_model_observation
            self._selection_generation += 1
            generation = self._selection_generation
            self._model_ui_sequence = 0
            if self._selection_in_progress:
                self._selection_failed = True
            self._active_advice_key = None
        self.viewmodel.set_model_selection_generation(generation)
        result = self._runtime.stop() if self._runtime is not None else {"ok": True}
        if last_turn is not None and last_turn.current_seat == last_turn.my_seat:
            _trace_hand_model(self.viewmodel, last_turn, "runtime",
                              reason="capture_stopped" if result.get("ok") else "failed")
        self.log.write("capture_stop_result", ok=bool(result.get("ok")),
                       runtime_state=result.get("state", ""), error_code=result.get("error_code", ""))
        with self._lock:
            self._training_stopped = True
            self._close_debug_recorder()
            self.session.reset()
            self._reset_offline_eval_sync_locked()
            self._last_frame_received_at = None
            self._clear_recommendation_state_locked()
            self._table_game_key = None
            self._table_seat_confirmed = False
            self.viewmodel.apply_table_state({})
            self.viewmodel.apply_observation({})
            self._current_game_id = ""
            self._primary_engine_error = None
            self._engine_error_repeats = 0
            self._model.invalidate()
        self._model.close()
        self._close_training_recorder()
        status = {"running": False, "connected": False, "busy": False, "stop_after_game": False}
        if result.get("ok"):
            status.update(phase="stopped", error_message="", error_code="")
            if recovery_message:
                status.update(detail=recovery_message)
        else:
            status.update(phase="error", error_code=result.get("error_code", "CAPTURE_STOP_FAILED"),
                          error_message=result.get("message", "停止采集或恢复网络失败"))
        self._status(status)
        if not self._controller_closed and self._pending_hot_switch_model_id:
            self._apply_pending_hot_switch(async_run=True)

    def _run_async(self, operation: str, callback, *args) -> None:
        if not self._operation_lock.acquire(blocking=False):
            self._status({"phase":"error","busy":False,"error_message":"已有操作正在执行","detail":"请稍候再试。"})
            return
        def runner() -> None:
            try:
                callback(*args)
            finally:
                self._operation_lock.release()
        threading.Thread(target=runner, name=f"guance-{operation}", daemon=True).start()

    def repair(self) -> None:
        result=self._runtime.repair() if self._runtime else {"ok":True}
        self._status({"phase":"idle" if result.get("ok") else "error","detail":result.get("message","修复完成"),"error_message":"" if result.get("ok") else result.get("message","")})

    def remove_certificate(self, consent: bool) -> None:
        result=self._runtime.remove_certificate(consent) if self._runtime else {"ok":False,"message":"助手尚未初始化"}
        certificate = result.get("certificate") or {}
        state = str(certificate.get("state", "missing" if result.get("ok") else "error"))
        self._status({"phase":"idle" if result.get("ok") else "error",
                      "detail":result.get("message", "证书处理完成"),
                      "certificate_state":state,
                      "certificate_summary":self._certificate_summary(state, str(result.get("message", ""))),
                      "certificate_fingerprint":str(certificate.get("fingerprint", "")),
                      "error_message":"" if result.get("ok") else result.get("message", "证书处理失败")})

    @property
    def requested_source(self):
        return self._requested_source

    @property
    def persisted_source(self):
        return self._persisted_source

    @property
    def active_source(self):
        return self._model.active_source if isinstance(self._model, ModelService) else None

    @property
    def selection_generation(self) -> int:
        return self._selection_generation

    def _model_artifact_identity(self) -> tuple[str, str] | None:
        """Selected MARVEL model artifact identity for decision/cache binding."""
        model = self._model
        if not isinstance(model, ModelService) or model.status.get("model_status") != "ready":
            return None
        metadata = dict(model.status.metadata)
        if metadata.get("provider") != "guandan_marvel_v2":
            return None
        artifact_id = str(metadata.get("model_version", ""))
        artifact_sha = str(metadata.get("model_sha256", ""))
        if (not artifact_id or len(artifact_id) > 128
                or not all(c.isalnum() or c in "._:-" for c in artifact_id)
                or len(artifact_sha) != 64
                or any(c not in "0123456789abcdef" for c in artifact_sha)):
            return None
        return artifact_id, artifact_sha

    def _marvel_confirmed_active(self) -> bool:
        return (self._decision_projector is not None
                and self._model_artifact_identity() is not None)

    def _maybe_submit_confirmed(self, decision: Any) -> None:
        """Submit the confirmed-decision request for the current MARVEL turn only."""
        if not self._marvel_confirmed_active():
            return
        identity = decision.public_state.identity
        key = (identity.session_id, identity.game_id, identity.state_version)
        latest = (self._latest_model_observation.key
                  if self._latest_model_observation is not None else None)
        with self._lock:
            pending = self._pending_confirmed_key
            active = self._active_advice_key
        if pending is None or key != pending or latest != key or active != key:
            return
        model_identity = self._model_artifact_identity()
        if model_identity is None:
            return
        try:
            payload = self._decision_projector(decision, model_identity[0], model_identity[1])
            with self._lock:
                if self._controller_closed or key != self._active_advice_key:
                    return
                self._pending_confirmed_key = None
            self._model.submit_confirmed(payload, timeout_seconds=120.0)
        except Exception:
            self._clear_pending_model_requests()
            self._model.invalidate()
            self.viewmodel.clear_advice("严格模型输入不可用，推荐已暂停。")

    def _drain_live_decisions(self) -> None:
        """Drain provider decisions every frame; evidence recording is optional.

        Recommendation submission never depends on debug-capture recording:
        the canonical capture converter only records evidence when enabled.
        Deferred trusted confirmations are flushed first (they can arrive on
        a frame without an observation update).
        """
        self._flush_deferred_advice()
        for decision in self._live_subset.drain_decisions():
            if self._canonical_converter is not None:
                try:
                    self._canonical_converter.observe_decision_opportunity(
                        frame_sequence=decision.frame_sequence,
                        state_version=decision.public_state.identity.state_version,
                        public_action_index=len(decision.public_state.history.actions),
                    )
                    self._canonical_converter.record_decision(decision)
                except Exception as exc:
                    self._canonical_converter.block(getattr(exc, "code", "DECISION_WRITE_FAILED"))
                    self._clear_pending_model_requests()
                    self._model.invalidate()
                    self.viewmodel.clear_advice("严格模型输入不可用，推荐已暂停。")
                    continue
            self._maybe_submit_confirmed(decision)
        self._flush_confirmed_pending()

    def _flush_confirmed_pending(self) -> None:
        """Fail closed when an eligible MARVEL turn produced no confirmed decision."""
        with self._lock:
            if self._pending_confirmed_key is None:
                return
            self._clear_recommendation_state_locked()
        self._model.invalidate()
        self.viewmodel.clear_advice("严格模型输入不可用，推荐已暂停。")

    def _requested_model_device(self) -> str:
        """Explicit device preference; environment override is operator-scoped."""
        env_value = os.environ.get("GUANCE_MODEL_DEVICE", "")
        for value in (env_value, self.preferences.get("model_device", "auto")):
            if isinstance(value, str) and value in ("auto", "cpu", "cuda"):
                return value
        return "auto"

    def _new_model_service(self, generation: int) -> ModelService:
        timeout = self.preferences.get('advice_timeout_ms', 2000)
        threads = self.preferences.get('inference_threads', 2)
        timeout = timeout if type(timeout) in (int, float) and 0 < timeout <= 60000 else 2000
        threads = threads if type(threads) is int and 1 <= threads <= 4 else 2
        return ModelService(on_result=lambda value: self._on_advice(value, generation=generation),
            on_danks_result=lambda value, request: self._on_advice(
                value, generation=generation, source_request=request),
            on_danks_discard=self._discarded_hand_advice,
            on_status=lambda value: self._on_model_status(value, generation=generation),
            client_factory=self._model_client_factory,
            timeout_seconds=timeout / 1000, threads=threads,
            requested_device=self._requested_model_device())

    def _create_model_service(self) -> ModelService:
        # Restart is session-owned: never re-read an old preference/default after
        # a failed explicit selection. Explicit import is the only retry path.
        with self._lock:
            self._selection_generation += 1
            generation = self._selection_generation
            self._model_ui_sequence = 0
            service = self._new_model_service(generation)
            self._model = service
            blocked = self._selection_failed or self._selection_in_progress or self._controller_closed
            no_selection = self._no_selection
            failure_code = self._selection_failure_code
            requested = self._requested_source
        self.viewmodel.set_model_selection_generation(generation)
        if blocked:
            service.fail_selection(failure_code)
        elif no_selection:
            service.fail_selection('MODEL_NOT_SELECTED', state=ModelLifecycleState.UNAVAILABLE)
        else:
            service._select(requested, start=False)
        return service

    def _model_ui_payload(self, data: dict, generation: int) -> dict | None:
        with self._lock:
            if generation != self._selection_generation:
                return None
            self._model_ui_sequence += 1
            sequence = self._model_ui_sequence
        return {**data, '_model_selection_generation': generation,
                '_model_ui_sequence': sequence}

    def _model_ui(self, data: dict, generation: int) -> None:
        payload = self._model_ui_payload(data, generation)
        if payload is not None:
            self._status(payload)

    def _clear_model_advice(self, reason: str, generation: int) -> None:
        payload = self._model_ui_payload({'reason': reason}, generation)
        if payload is not None:
            self.viewmodel.clear_advice(reason, generation=generation,
                                        sequence=payload['_model_ui_sequence'])

    def _persist_selection_failure_locked(self, generation: int, requested_source: object) -> None:
        """Persist fail-closed intent while the selection commit lock is held."""
        with self._lock:
            if generation != self._selection_generation or self._controller_closed:
                return
            preferences = {**self.preferences,
                'model_selection_failed': True,
                'requested_model_path': str(requested_source)}
        try:
            save_preferences(self.paths, preferences)
        except Exception:
            return
        with self._lock:
            if generation == self._selection_generation and not self._controller_closed:
                self.preferences = preferences
                self._persisted_source = preferences.get('model_path', '')

    def _persist_selection_failure(self, generation: int, requested_source: object) -> None:
        """Persist fail-closed intent when storage is usable.

        If storage itself is unavailable the in-memory latch remains authoritative
        for this application session; no cross-process durability is claimed.
        """
        acquired = self._model_selection_lock.acquire(timeout=2.0)
        if not acquired:
            return
        try:
            self._persist_selection_failure_locked(generation, requested_source)
        finally:
            self._model_selection_lock.release()

    def import_model(self, path: str) -> None:
        # Empty dialog cancellation is not a confirmed selection.
        if path == '':
            return
        self._begin_selection(path, catalog_model_id=None)

    def select_catalog_model(self, model_id: str) -> None:
        """Explicit selection of one discovered catalog model; discovery itself never selects."""
        if not isinstance(model_id, str) or not model_id.strip():
            return
        if self._catalog is None:
            return
        self._begin_selection("", catalog_model_id=model_id.strip())

    def attach_model_hub(self, hub: Any | None) -> None:
        """Attach the optional remote model hub sync service for post-game hot-switch notifications."""
        with self._lock:
            self._model_hub = hub

    def active_catalog_model_id(self) -> str:
        with self._lock:
            return str(self._active_catalog_id or "")

    def handle_remote_model_ready(self, model_id: str, *, auto_apply: bool = True) -> str:
        """Refresh catalog after a verified remote sync and safely apply or defer hot-switch."""
        clean_id = str(model_id or "").strip()
        if not clean_id or self._catalog is None:
            return "ignored"
        self.refresh_catalog()
        with self._lock:
            if self._controller_closed:
                return "closed"
            if (
                self._active_catalog_id == clean_id
                and not self._selection_failed
                and not self._no_selection
            ):
                self._pending_hot_switch_model_id = ""
                return "already_active"
            if not auto_apply:
                return "ready"
            runtime_running = bool(self._runtime is not None and getattr(self._runtime, "running", False))
            vm_running = bool(getattr(self.viewmodel, "running", False))
            if runtime_running or vm_running or self._selection_in_progress:
                self._pending_hot_switch_model_id = clean_id
                self.log.write(
                    "model_hub_hot_switch_deferred",
                    model_id=clean_id,
                    reason="capture_running",
                )
                return "deferred_after_game"
            self._pending_hot_switch_model_id = ""
        self.select_catalog_model(clean_id)
        self.log.write("model_hub_hot_switch_applied", model_id=clean_id, trigger="idle")
        return "switched"

    def _apply_pending_hot_switch(self, *, async_run: bool = True) -> bool:
        with self._lock:
            if self._controller_closed or not self._pending_hot_switch_model_id:
                return False
            target_id = self._pending_hot_switch_model_id
            self._pending_hot_switch_model_id = ""
            hub = self._model_hub

        def _do_switch() -> None:
            with self._lock:
                if self._controller_closed:
                    return
            self.refresh_catalog()
            self.select_catalog_model(target_id)
            self.log.write("model_hub_hot_switch_applied", model_id=target_id, trigger="post_game")
            notify_fn = getattr(hub, "notify_pending_switch_applied", None)
            if callable(notify_fn):
                try:
                    notify_fn(target_id)
                except Exception:
                    pass

        if async_run:
            threading.Thread(
                target=_do_switch,
                name="guance-model-hub-hotswitch",
                daemon=True,
            ).start()
        else:
            _do_switch()
        return True

    def _resolve_catalog_selection(self, model_id: str) -> tuple[Path, ActiveSelectionDTO] | None:
        if self._catalog is None:
            return None
        try:
            scan = self._catalog.scan()
        except Exception:
            return None
        for entry in scan.entries:
            if entry.model_id == model_id:
                document = ActiveSelectionDTO(kind="catalog", model_id=entry.model_id,
                                              bundle=entry.directory,
                                              selected_at=self._selection_timestamp())
                return entry.source, document
        return None

    def _begin_selection(self, path: str, *, catalog_model_id: str | None) -> None:
        requested_label: object = catalog_model_id if catalog_model_id is not None else path
        with self._lock:
            if self._controller_closed:
                return
            self._selection_generation += 1
            generation = self._selection_generation
            self._model_ui_sequence = 0
            self._selection_failed = True
            self._selection_in_progress = True
            self._no_selection = False
            self._requested_source = requested_label
            self._active_advice_key = None
            self._pending_confirmed_key = None
            latest = self._latest_model_observation
            self._pending_model_observation = latest if (
                latest is not None and not self.session.paused
                and latest.current_seat == latest.my_seat) else None
            self._pending_model_generation = (generation
                                              if self._pending_model_observation is not None
                                              else None)
            old = self._model
            service = self._new_model_service(generation)
            self._model = service
        self.viewmodel.set_model_selection_generation(generation)
        self._clear_model_advice('模型已切换，等待校验。', generation)
        self._model_ui({'model_state': 'loading', 'model_metadata': {},
            'model_summary': '正在校验所选模型包', 'error_message': '',
            'detail': '正在校验并保存模型选择。'}, generation)
        # Service.close logically detaches first; no game-state lock is held here.
        old.close()
        if isinstance(old, ModelService) and old.cleanup_errors:
            service.fail_selection('MODEL_CLEANUP_FAILED')
            self._persist_selection_failure(generation, requested_label)
            with self._lock:
                if generation == self._selection_generation:
                    self._selection_in_progress = False
            self._clear_pending_model_requests()
            return
        if not self._model_selection_lock.acquire(timeout=2.0):
            service.fail_selection('MODEL_SELECTION_BUSY')
            self._persist_selection_failure(generation, requested_label)
            with self._lock:
                if generation == self._selection_generation:
                    self._selection_in_progress = False
            self._clear_pending_model_requests()
            return
        activated = False
        try:
            with self._lock:
                if generation != self._selection_generation or self._controller_closed:
                    return
            if catalog_model_id is not None:
                resolved = self._resolve_catalog_selection(catalog_model_id)
                if resolved is None:
                    service.fail_selection('CATALOG_MODEL_UNAVAILABLE')
                    self._persist_selection_failure_locked(generation, requested_label)
                    return
                selected, document = resolved
            else:
                try:
                    if not isinstance(path, (str, Path)) or not str(path).strip():
                        raise ValueError('invalid model source')
                    selected = Path(path).resolve()
                except Exception:
                    service.fail_selection('MODEL_SOURCE_INVALID')
                    self._persist_selection_failure(generation, path)
                    return
                document = ActiveSelectionDTO(kind="legacy", path=str(selected),
                                              selected_at=self._selection_timestamp())
            # The active document is staged first but only committed after the
            # preferences mirror succeeds; a failed later step restores the exact
            # prior bytes, and the commit marker keeps an unrestored state
            # fail-closed across restarts.
            active_snapshot: object | None = None
            if self._catalog is not None:
                try:
                    active_snapshot = self._catalog.stage_active(document)
                except Exception:
                    service.fail_selection('MODEL_PREFERENCES_FAILED')
                    return
            preferences = {**self.preferences, 'model_path': str(selected),
                'model_selection_failed': False, 'requested_model_path': str(selected)}
            try:
                save_preferences(self.paths, preferences)
            except Exception:
                if active_snapshot is not None:
                    self._catalog.restore_active(active_snapshot)
                service.fail_selection('MODEL_PREFERENCES_FAILED')
                return
            with self._lock:
                # The selection commit lock preserves write order. A superseded
                # writer records no in-memory identity and cannot activate; the
                # newest waiting writer commits next. Close also forbids revival.
                if generation != self._selection_generation or self._controller_closed:
                    return
                self._persisted_source = str(selected)
                self.preferences = preferences
                self._requested_source = selected
                self._selection_failed = False
                self._active_catalog_id = catalog_model_id if catalog_model_id is not None else ""
            if active_snapshot is not None:
                try:
                    self._catalog.commit_active()
                except Exception:
                    self._catalog.restore_active(active_snapshot)
                    service.fail_selection('MODEL_PREFERENCES_FAILED')
                    self._persist_selection_failure_locked(generation, requested_label)
                    return
            service.import_model(selected)
            # A real client loads asynchronously: `start()` returns while the
            # worker reports `loading`. Only a *terminal* non-ready outcome is a
            # selection failure. An in-progress load must never persist the
            # durable failure latch, otherwise a successful real provider load
            # would block the next launch (the ready/error callback decides).
            selected_state = service.status.get('model_status')
            activated = selected_state == 'ready'
            if not activated and selected_state in ('error', 'unavailable', 'timeout'):
                self._persist_selection_failure_locked(generation, selected)
        finally:
            with self._lock:
                if generation == self._selection_generation:
                    self._selection_in_progress = False
            self._model_selection_lock.release()
        pending = None
        pending_generation = None
        if activated:
            with self._lock:
                if generation == self._selection_generation and not self._controller_closed:
                    pending, self._pending_model_observation = self._pending_model_observation, None
                    pending_generation, self._pending_model_generation = \
                        self._pending_model_generation, None
        else:
            with self._lock:
                if generation == self._selection_generation:
                    self._pending_model_observation = None
                    self._pending_model_generation = None
            if generation == self._selection_generation:
                self._clear_pending_model_requests()
        if pending is not None and pending_generation == generation:
            with self._lock:
                submit = (generation == self._selection_generation
                          and self._model is service and not self._controller_closed
                          and not self._selection_failed)
                confirmed_path = False
                if submit:
                    self._active_advice_key = pending.key
                    # MARVEL never replays a public turn: wait for the new
                    # generation's matching confirmed decision (same key) instead.
                    if self._marvel_confirmed_active():
                        self._pending_confirmed_key = pending.key
                        confirmed_path = True
            if submit:
                self._model_ui({'phase': 'thinking', 'connected': True, 'running': True}, generation)
                if not confirmed_path:
                    try:
                        service.submit(pending)
                    except Exception:
                        # A concurrent close/new selection already revoked delivery.
                        pass
        self._refresh_catalog_ui()

    def _diagnostic_snapshot(self) -> dict[str, Any]:
        """Build a bounded, metadata-only diagnostic snapshot."""
        capture_stats = (
            self._debug_recorder.stats
            if self._debug_recorder is not None
            else dict(self._last_debug_capture_stats)
        )
        peer_sync_snap: dict[str, Any] | None = None
        if self._peer_sync is not None:
            snap_fn = getattr(self._peer_sync, "snapshot", None)
            if callable(snap_fn):
                try:
                    raw_snap = snap_fn()
                    peer_sync_snap = (
                        raw_snap.to_dict()
                        if hasattr(raw_snap, "to_dict")
                        else (dict(raw_snap) if isinstance(raw_snap, Mapping) else None)
                    )
                except Exception:
                    peer_sync_snap = None
        if isinstance(peer_sync_snap, dict):
            from guance.ports.peer_sync import (
                format_peer_sync_room_label,
                normalize_peer_sync_room,
                PeerSyncError,
            )
            try:
                room_choice = normalize_peer_sync_room(
                    peer_sync_snap.get("room_choice") or self.preferences.get("peer_sync_room", "1")
                )
            except PeerSyncError:
                room_choice = "1"
            peer_sync_snap.setdefault("room_choice", room_choice)
            peer_sync_snap.setdefault("room_label", format_peer_sync_room_label(room_choice))
        offline_stats: dict[str, Any] | None = None
        if self._offline_eval_sync is not None:
            stats_fn = getattr(self._offline_eval_sync, "stats", None)
            if callable(stats_fn):
                try:
                    raw_stats = stats_fn()
                    if isinstance(raw_stats, Mapping):
                        offline_stats = {"enabled": True, **dict(raw_stats)}
                except Exception:
                    offline_stats = {"enabled": True}
        return build_diagnostic_snapshot(
            runtime=self._runtime,
            viewmodel=self.viewmodel,
            session=self.session,
            primary_engine_error=self._primary_engine_error,
            engine_error_repeats=self._engine_error_repeats,
            rematch=self._rematch,
            debug_capture_stats=capture_stats,
            training_stats=self._training_stats(),
            peer_sync_snapshot=peer_sync_snap,
            offline_eval_stats=offline_stats,
        )

    def export_diagnostics(self) -> None:
        snapshot = self._diagnostic_snapshot()
        export_diagnostics_zip(
            exports_dir=self.paths["exports_dir"],
            log=self.log,
            viewmodel=self.viewmodel,
            snapshot=snapshot,
            rematch=self._rematch,
        )

    def _on_frame(self, frame: SourceFrame) -> None:
        # The debug file is the source of truth for this MVP: persist first,
        # then allow the parser to consume the frame. Serialize recorder close
        # and session.feed with this callback so stop cannot close the stream
        # while a capture thread is appending to it.
        with self._lock:
            self._last_frame_received_at = float(frame.received_at)
            if self._rematch is not None and (self._rematch_host is None or frame.host == self._rematch_host):
                if self._rematch_connection is not None and frame.connection_id != self._rematch_connection:
                    self._rematch.lost("connection_changed")
                    self._rematch_generation += 1
                self._rematch_connection = frame.connection_id
            if self._debug_recorder is not None:
                try:
                    self._debug_recorder.append(frame)
                except DebugCaptureError as exc:
                    self._rematch_capture(False)
                    self._debug_capture_failed = True
                    self._training_invalidate("capture_error")
                    self._close_debug_recorder()
                    self._clear_recommendation_state_locked()
                    self._model.invalidate()
                    self.viewmodel.clear_advice("调试报文保存失败，推荐已暂停。")
                    self._status({"phase":"error","error_message":str(exc),"detail":"调试报文未能保存，已暂停继续解析。"})
                    return
            if self._debug_capture_failed:
                return
            updates = self.session.feed(frame)
            for update in updates:
                if self._canonical_converter is not None:
                    self._canonical_converter.observe_engine_update(update)
                self._handle_update(update)
            self._drain_live_decisions()

    def _handle_update(self, update: EngineUpdate) -> None:
        if self._rematch is not None:
            if update.kind == "error":
                if not self._rematch_interrupted:
                    self._rematch.lost("disconnected")
                    self._rematch_generation += 1
                    self._rematch_interrupted = True
            elif update.kind == "state":
                message = update.message
                phase = update.data.get("phase")
                kind = message if message in {"deal", "settlement"} else None
                if message in {"start", "action", "declared-action"}:
                    kind = "ended" if phase == "ended" else "playing" if phase == "active" else None
                table = update.data.get("table")
                if kind and isinstance(table, dict):
                    self._rematch_interrupted = False
                    session_id = table.get("session_id")
                    if isinstance(session_id, str) and session_id:
                        session_id = f"{session_id}/{self._rematch_generation}"
                    self._rematch.game(kind, session_id, update.data.get("game_id"),
                                       update.data.get("state_version"))
        if update.kind == "diagnostic":
            diag_code = str(update.error_code or "engine_diagnostic")
            safe_diag: dict[str, Any] = {}
            for k in ("command", "variant", "shape", "peripheral_fields", "previous_error_code"):
                v = update.data.get(k)
                if isinstance(v, (int, str)) and not isinstance(v, bool):
                    safe_diag[k] = v[:96] if isinstance(v, str) else v
            self.log.write(
                diag_code,
                level="INFO",
                message=str(update.message or ""),
                game_id=self._current_game_id,
                **safe_diag,
            )
            return
        self._training_update(update)
        if update.kind == "error":
            recoverable = bool(update.data.get("recover_on_next_deal")) or (
                update.data.get("scope") == "game"
            )
            with self._lock:
                self._clear_recommendation_state_locked()
                if self.session.paused or recoverable:
                    self._invalidate_offline_eval_current_game_locked()
            self._model.invalidate()
            self.viewmodel.clear_advice(
                "本局同步受限，等待下一局发牌自动恢复。"
                if recoverable
                else "局面无法安全同步，推荐已暂停。"
            )
            if update.error_code == "engine_paused" and self._primary_engine_error is not None:
                self._engine_error_repeats += 1
                return
            protocol_detail = str(update.data.get("protocol_detail", "") or "")
            self._primary_engine_error = {
                "code": update.error_code or "ENGINE_UPDATE_ERROR",
                "message": update.message,
                "game_id": self._current_game_id,
                **({"protocol_detail": protocol_detail} if protocol_detail else {}),
            }
            self.log.write(
                "engine_update_error",
                level="WARNING" if recoverable else "ERROR",
                message=update.message,
                error_code=update.error_code,
                game_id=self._current_game_id,
                recoverable=recoverable,
                **({"protocol_detail": protocol_detail} if protocol_detail else {}),
            )
            self.viewmodel.append_log({
                "level": "WARNING" if recoverable else "ERROR",
                "code": update.error_code or "ENGINE_UPDATE_ERROR",
                "message": f"{update.message} ({protocol_detail})" if protocol_detail else update.message,
            })
            self._status({
                "phase": "game_paused" if recoverable else "error",
                "tone": "warning" if recoverable else "danger",
                "error_message": update.message,
                "error_code": update.error_code,
                "detail": (
                    "本局同步异常，已跳过本局，等待下一局发牌自动恢复。"
                    if recoverable
                    else "局面无法安全同步，推荐已暂停。"
                ),
                "game_id": self._current_game_id,
                "diagnostics": {
                    "primary_error": update.error_code or "ENGINE_UPDATE_ERROR",
                    "engine_error_repeats": self._engine_error_repeats,
                    **({"protocol_detail": protocol_detail} if protocol_detail else {}),
                },
            })
            return
        if update.kind == "state":
            # Display state is independent from recommendation eligibility. A
            # freshly dealt hand and public plays are safe to show even while
            # the observer seat is unknown. Informational 3002/3003 updates
            # must not invalidate a valid recommendation because they do not
            # advance the game observation/state version.
            table = update.data.get("table")
            if isinstance(table, dict):
                self.viewmodel.apply_table_state(table)
                session_id = str(table.get("session_id", ""))
                table_game_id = str(table.get("game_id", update.data.get("game_id", "")))
                self._table_game_key = (session_id, table_game_id) if table_game_id else None
                try:
                    table_seat = int(table.get("my_seat", -1))
                except (TypeError, ValueError):
                    table_seat = -1
                self._table_seat_confirmed = bool(table.get("seat_confirmed")) and table_seat in range(4)
            state_phase = str(update.data.get("phase", ""))
            game_id = str(update.data.get("game_id", ""))
            source_sequence = int(update.data.get("source_sequence", update.data.get("state_version", 0)) or 0)
            is_information = update.message == "information"
            prev_game_id = self._current_game_id
            if game_id and game_id != self._current_game_id:
                self._current_game_id = game_id
                if state_phase not in {"ended", "settled"}:
                    self._current_game_autoplay_used = self._autoplay_currently_enabled()
                    self._current_game_deferred_turns = 0
                    self._current_game_autoplay_baseline = self._autoplay_counters()
                    self._current_game_autoplay_double_baseline = self._autoplay_double_count()
                    self._current_game_started_at = (
                        datetime.now(timezone.utc).replace(microsecond=0).isoformat()
                    )
                else:
                    self._current_game_started_at = ""
                self._primary_engine_error = None
                self._engine_error_repeats = 0
                with self._lock:
                    self._clear_recommendation_state_locked()
                    # Prune finished-game advice keys so long runs stay bounded.
                    self._advice_submitted = {
                        key for key in self._advice_submitted if key[1] == game_id
                    }
                    self._advice_pending = {
                        key: ver for key, ver in self._advice_pending.items() if key[1] == game_id
                    }
                self._model.invalidate()
                self.viewmodel.clear_advice("局面已切换，等待新局推荐。")
            elif self._autoplay_currently_enabled():
                self._current_game_autoplay_used = True
            self._sync_offline_eval_state_update(
                game_id=game_id,
                prev_game_id=prev_game_id,
                state_phase=state_phase,
                update=update,
                table=table if isinstance(table, dict) else None,
            )
            if isinstance(table, dict):
                rec = getattr(self, "_replay_recorder", None)
                if rec is not None and not getattr(self.viewmodel, "demoMode", False):
                    obs_table_fn = getattr(rec, "observe_table", None)
                    if callable(obs_table_fn):
                        try:
                            obs_table_fn(table, started_at=getattr(self, "_current_game_started_at", ""))
                        except Exception:
                            pass
            if not is_information:
                with self._lock:
                    self._clear_recommendation_state_locked()
                self._model.invalidate()
            if state_phase == "waiting_start" and game_id and self._debug_recorder is not None:
                self._debug_recorder.begin_game(game_id, source_sequence)
            if state_phase in {"ended", "settled"}:
                self._model.invalidate()
                self._clear_pending_model_requests()
                if self._debug_recorder is not None and game_id:
                    self._debug_recorder.finish_game(game_id, source_sequence, state_phase)
                if isinstance(table, dict) and not getattr(self.viewmodel, "demoMode", False):
                    model_id, model_version, model_sha256 = self._current_model_identity_for_stats()
                    cur_plays, cur_passes, cur_no_double, cur_pauses = self._autoplay_counters()
                    base_plays, base_passes, base_no_double, base_pauses = self._current_game_autoplay_baseline
                    d_plays = max(0, cur_plays - base_plays)
                    d_passes = max(0, cur_passes - base_passes)
                    d_no_double = max(0, cur_no_double - base_no_double)
                    d_double = max(
                        0,
                        self._autoplay_double_count() - int(getattr(self, "_current_game_autoplay_double_baseline", 0)),
                    )
                    d_pauses = max(0, cur_pauses - base_pauses)
                    autoplay_used = bool(
                        self._current_game_autoplay_used or d_plays or d_passes or d_no_double or d_double
                    )
                    sid_for_stats = str(table.get("session_id", "") or "")
                    gid_for_stats = str(table.get("game_id", game_id) or game_id)
                    ep_id_for_stats = self._episode_id_for_game(sid_for_stats, gid_for_stats)
                    cap_rel_for_stats = self._capture_rel_path_for_game(gid_for_stats)
                    replay_rel_for_stats = ""
                    rec = getattr(self, "_replay_recorder", None)
                    if rec is not None:
                        fin_fn = getattr(rec, "finalize_game", None)
                        if callable(fin_fn):
                            try:
                                replay_rel_for_stats = str(
                                    fin_fn(
                                        table,
                                        started_at=getattr(self, "_current_game_started_at", ""),
                                        model_id=model_id,
                                        model_version=model_version,
                                        model_sha256=model_sha256,
                                        capture_rel_path=cap_rel_for_stats,
                                        episode_id=ep_id_for_stats,
                                    )
                                    or ""
                                )
                            except Exception:
                                replay_rel_for_stats = ""
                    recorded = self._record_win_stats_from_table(
                        table,
                        started_at=getattr(self, "_current_game_started_at", ""),
                        model_id=model_id,
                        model_version=model_version,
                        model_sha256=model_sha256,
                        autoplay_used=autoplay_used,
                        autoplay_plays=d_plays,
                        autoplay_passes=d_passes,
                        autoplay_no_double=d_no_double,
                        autoplay_double=d_double,
                        autoplay_pauses=d_pauses,
                        deferred_turns=self._current_game_deferred_turns,
                        episode_id=ep_id_for_stats,
                        capture_rel_path=cap_rel_for_stats,
                        replay_rel_path=replay_rel_for_stats,
                        strategy_snapshot=self._current_strategy_snapshot_for_stats(),
                    )
                    if recorded is not None:
                        self._publish_win_stats()
                        self.log.write(
                            "game_outcome_recorded",
                            message=f"对局结算：{recorded.label}",
                            game_id=recorded.game_id,
                            model_id=recorded.model_id,
                            room_tag=str(table.get("room_tag", "") or ""),
                            won=recorded.won,
                            grade_delta=recorded.grade_delta,
                            tier=recorded.tier,
                            autoplay_used=recorded.autoplay_used,
                        )
                    elif state_phase == "settled":
                        # Refresh UI snapshot after settled backfill (beans, room, final ranks, plays).
                        self._publish_win_stats()
                        if self._data_transfer is not None:
                            self._publish_data_transfer()
                self.viewmodel.clear_advice("本局已结束，等待下一局。")
                ui_phase = state_phase
                detail = "本局已结算，等待下一局。" if state_phase == "settled" else "本局已结束，等待结算或下一局。"
            elif state_phase == "active" and int(update.data.get("my_seat", -1)) not in range(4):
                ui_phase = "confirming_seat"
                detail = "已收到牌局；等待首次实际出牌确认座位，确认前不推荐。"
            else:
                ui_phase = "ready" if state_phase == "active" else "waiting_start"
                detail = "局面已同步。" if state_phase == "active" else "已收到发牌，等待开局；座位确认前不推荐。"
            status_data = {
                "connected": True,
                "running": True,
                "game_id": game_id,
                "state_phase": state_phase,
                "state_version": update.data.get("state_version", 0),
                "diagnostics": {
                    "game_id": game_id,
                    "state_version": update.data.get("state_version", 0),
                    "座位": "已确认" if update.data.get("my_seat", -1) in range(4) else "待首次实际出牌确认",
                },
            }
            if not is_information or state_phase in {"ended", "settled"}:
                status_data.update({
                    "phase": ui_phase,
                    "detail": detail,
                    "error_message": "",
                    "error_code": "",
                })
            self._status(status_data)
            if state_phase == "settled":
                should_stop = False
                has_pending_switch = False
                with self._lock:
                    if self._stop_after_game:
                        self._stop_after_game = False
                        should_stop = True
                    elif self._pending_hot_switch_model_id:
                        has_pending_switch = True
                if should_stop:
                    self.stop()
                elif has_pending_switch:
                    self._apply_pending_hot_switch(async_run=True)
        if update.kind == "observation" and update.observation:
            observation = update.observation
            self._latest_model_observation = observation
            self.viewmodel.apply_observation(observation.to_dict())
            table_matches = (
                self._table_game_key is None
                or self._table_game_key[1] == observation.game_id
            )
            seat_confirmed = (
                observation.my_seat in range(4)
                and (self._table_game_key is None or self._table_seat_confirmed)
            )
            eligible = (not self.session.paused and table_matches and seat_confirmed
                        and observation.current_seat == observation.my_seat)
            if eligible and getattr(self, '_selection_in_progress', False):
                self._pending_model_observation = observation
                with self._lock:
                    self._pending_model_generation = self._selection_generation
            elif (eligible and not getattr(self, '_selection_failed', False)
                  and not getattr(self, '_no_selection', False)):
                self._active_advice_key = observation.key
                if self._marvel_confirmed_active():
                    self._status({'phase': 'thinking', 'connected': True, 'running': True})
                    # Single-path MARVEL turn: the matching confirmed decision is
                    # submitted from this frame's decision drain; never a second
                    # public-view request for the same turn.
                    with self._lock:
                        self._pending_confirmed_key = observation.key
                else:
                    self._submit_public_advice(observation)

    def _declared_facts_consumer_active(self) -> bool:
        """True when the ready model consumes declared facts (DanKS family)."""
        model = self._model
        if not isinstance(model, ModelService) or model.status.get("model_status") != "ready":
            return False
        metadata = dict(model.status.metadata)
        return metadata.get("provider") in DANKS_PROVIDERS

    def _advice_budget_seconds(self, observation) -> float:
        """Per-turn model timeout budget; extends follow/lead budget for Blade models."""
        is_free_lead = bool(getattr(observation, "free_lead", False))
        model = self._model
        if isinstance(model, ModelService) and model.status.get("model_status") == "ready":
            meta = model.status.metadata
            caps = meta.capabilities if isinstance(meta.capabilities, Mapping) else {}
            is_blade = meta.runtime_contract in (
                "danks.v5.dual_shared_blade.v1",
                "danks.v5.dual_native_s1.v1",
            )
            if is_blade and caps.get("slow_cpu_adapted") is True:
                return 7.3 if is_free_lead else 6.8
            if is_free_lead:
                return 6.0
            if caps.get("search") is True or is_blade:
                return 4.5
            return 2.0
        return 6.0 if is_free_lead else 2.0

    def _extract_partner_eval_obs_wire(self, view) -> PartnerEvalObservationWire | None:
        """Extract ephemeral teammate hand snapshot under ``self._lock`` (offline eval ONLY).

        Never writes to ``DeclaredFacts``, ``DiagnosticLog``, SQLite, ``hand_cases``,
        ``training_data``, or diagnostic exports.
        """
        if self._offline_eval_sync is None or getattr(self.viewmodel, "demoMode", False):
            return None
        with self._lock:
            state = self.session.state
            if state is None or state.game_id != view.game_id:
                return None
            peer_map = state.offline_eval_peer_observations
            if not peer_map:
                return None
            partner_seat = int(view.partner_seat)
            my_seat = int(view.my_seat)
            chosen: OfflineEvalPeerObservation | None = None
            for candidate in peer_map.values():
                if candidate.seat == partner_seat:
                    chosen = candidate
                    break
            if chosen is None and len(peer_map) == 1:
                sole = next(iter(peer_map.values()))
                if sole.seat == -1 and sole.seat != my_seat:
                    chosen = sole
            if chosen is None:
                return None
            if chosen.seat in range(4) and chosen.seat != partner_seat:
                return None
            if chosen.seat == my_seat:
                return None

            phase = str(chosen.phase).strip().lower()
            if phase == "ended":
                return None
            if phase == "deal":
                if int(view.remaining[partner_seat]) == 27 and len(chosen.cards) == 27:
                    phase = "playing"
            elif phase != "playing":
                return None

            meta = self._offline_eval_peer_meta.get((view.game_id, chosen.sender_id))
            if meta is None:
                for s_id, b_id, r_match in self._offline_eval_local_to_remotes.get(view.game_id, ()):
                    if s_id != chosen.sender_id:
                        continue
                    if b_id and chosen.sender_boot_id and b_id != chosen.sender_boot_id:
                        continue
                    meta = self._offline_eval_peer_meta.get((r_match, chosen.sender_id))
                    if meta is not None:
                        break

            meta_level: int | None = None
            meta_first_seat: int | None = None
            meta_deal_ts: float | None = None
            if meta is not None:
                raw_lvl, raw_first, raw_ts = meta
                if isinstance(raw_lvl, int) and 1 <= raw_lvl <= 13:
                    meta_level = raw_lvl
                if isinstance(raw_first, int) and 0 <= raw_first <= 3:
                    meta_first_seat = raw_first
                if isinstance(raw_ts, (int, float)) and float(raw_ts) > 0.0:
                    meta_deal_ts = float(raw_ts)
            local_ts = (
                float(self._current_game_deal_wall_ts)
                if float(self._current_game_deal_wall_ts) > 0.0
                else None
            )
            try:
                wire = PartnerEvalObservationWire(
                    cards=tuple(chosen.cards),
                    seat=partner_seat,
                    phase=phase,
                    match_id=view.game_id,
                    level=meta_level,
                    rev=int(chosen.rev),
                    first_seat=meta_first_seat,
                    deal_ts=meta_deal_ts,
                    local_deal_ts=local_ts,
                )
                wire.validate()
                return wire
            except Exception:
                return None

    def _extract_table_mult_obs_wire(self, view) -> TableMultObservationWire | None:
        """Extract ephemeral cmd=3003 live doubling snapshot + room_tag for S1 V2_PureSearch ONLY.

        Never alters CanonicalPublicGameView.v1, DeclaredFacts, or non-S1 providers.
        """
        if getattr(self.viewmodel, "demoMode", False):
            return None
        model = self._model
        if not isinstance(model, ModelService) or model.status.get("model_status") != "ready":
            return None
        if model.status.metadata.runtime_contract != "danks.v5.dual_native_s1.v1":
            return None
        with self._lock:
            state = self.session.state
            if state is None or state.game_id != view.game_id:
                return None
            raw_snap = parse_four_ints(state.live_seat_snapshot)
            snap = (
                raw_snap
                if (raw_snap is not None and all(0 <= v <= 1024 for v in raw_snap))
                else None
            )
            room_tag = str(state.live_room_tag or "").strip()[:40]
        if snap is None and not room_tag:
            return None
        try:
            wire = TableMultObservationWire(
                seat_double_mults_wire=snap,
                room_tag=room_tag,
            )
            wire.validate()
            return wire
        except Exception:
            return None

    def _submit_public_advice(self, observation) -> None:
        """Public-view submission with verified facts when trusted replay confirms.

        The DanKS family reaches the model through the trusted-replay
        projection: the provider's confirmed public state for this exact turn
        is verified item by item and only the verified facts are projected
        (normalized canonical card order).  One submission per turn identity,
        ever: a repeated observation update or a duplicate confirmation for an
        already-submitted turn never re-submits.

        Without a verified match the evidence is INSUFFICIENT: clear the
        current advice, record the reason, and register the turn for a
        deferred confirmation (the trusted decision may arrive on a later
        frame).  No ineligible request is submitted and nothing latches - the
        model keeps handling later positions.  Real model failures keep the
        original status handling.  Non-DanKS families keep the verbatim
        submission behavior unchanged.
        """
        key = observation.key
        if key in self._advice_submitted:
            return  # already answered once; duplicates never re-submit
        budget = self._advice_budget_seconds(observation)
        if self._declared_facts_consumer_active():
            verified = project_trusted_replay_facts(observation, self._live_subset)
            if verified is not None:
                self._submit_danks_advice(observation, verified, budget)
                return
            if key not in self._advice_pending:
                self._advice_pending[key] = int(getattr(observation, "state_version", 0))
                self._record_advice_deferred(observation)
            return
        if isinstance(self._model, ModelService) and self._model.selected_provider in DANKS_PROVIDERS:
            self._advice_pending[key] = None
            self.viewmodel.clear_advice("DanKS 正在加载，已记录当前回合。")
            return
        self._status({"phase": "thinking", "connected": True, "running": True})
        self._model.submit(observation,
                           declared_facts=self._declared_facts_for(observation),
                           budget_seconds=budget)

    def _submit_danks_advice(self, observation, verified, budget: float) -> None:
        self._advice_submitted = {
            key for key in self._advice_submitted if key[1] == observation.game_id
        }
        self._advice_submitted.add(observation.key)
        self._advice_pending.pop(observation.key, None)
        self._status({"phase": "thinking", "connected": True, "running": True})
        view, facts = verified
        _trace_hand_model(self.viewmodel, observation, "submitted", verified=verified)
        partner_eval_obs = self._extract_partner_eval_obs_wire(view)
        table_mult_obs = self._extract_table_mult_obs_wire(view)
        self.log.write(
            "advice_submitted",
            game_id=observation.game_id,
            state_version=observation.state_version,
            has_partner_obs=bool(partner_eval_obs is not None),
            partner_card_count=(len(partner_eval_obs.cards) if partner_eval_obs is not None else 0),
            partner_rev=(int(partner_eval_obs.rev) if (partner_eval_obs is not None and partner_eval_obs.rev is not None) else 0),
        )
        submit_kwargs: dict[str, Any] = {
            "declared_facts": facts,
            "budget_seconds": budget,
        }
        if partner_eval_obs is not None:
            submit_kwargs["partner_eval_obs"] = partner_eval_obs
        if table_mult_obs is not None:
            submit_kwargs["table_mult_obs"] = table_mult_obs
        self._model.submit(view, **submit_kwargs)

    def _record_advice_deferred(self, observation) -> None:
        """Clear the displayed advice and record why it was withheld."""
        code = getattr(self._live_subset, "danks_defer_code", "")
        reason = {
            "LIVE_RULES_PROVIDER_UNAVAILABLE": "缺少已校验牌规目录（请检查本地规则目录或设置 GUANCE_MARVEL_V2_SOURCE），无法生成推荐。",
            "LIVE_DECLARATION_AMBIGUOUS": "本局有出牌的牌型无法唯一确认，建议暂缓。",
            "LIVE_PLAY_DOES_NOT_BEAT": "本局有出牌与已确认的压制关系冲突，建议暂缓。",
            "LIVE_EXCHANGE_VARIANT_UNSUPPORTED": "当前进贡/还贡阶段暂未覆盖，本局建议暂缓。",
            "LIVE_PROTOCOL_VARIANT_UNSUPPORTED": "检测到未覆盖的协议变体，本局建议暂缓。",
            "EXACT_HISTORY_UNAVAILABLE": "本局未从发牌起连续捕获（或中途断线），等待下一局自动恢复。",
            "LIVE_STATE_UNAVAILABLE": "本局未从发牌起连续捕获，等待下一局自动恢复。",
            "PREVIOUS_RESULT_ASSOCIATION_UNSUPPORTED": "上一局结算结果未连续关联，等待下一局自动恢复。",
        }.get(code, "本回合公开证据不足，正在等待确认。")
        self.viewmodel.clear_advice(reason)
        self._current_game_deferred_turns = getattr(self, "_current_game_deferred_turns", 0) + 1
        self._record_turn_telemetry(
            session_id=str(getattr(observation, "session_id", "") or ""),
            game_id=str(getattr(observation, "game_id", "") or ""),
            state_version=int(getattr(observation, "state_version", 0) or 0),
            trick=int(getattr(observation, "trick", 0) or 0),
            is_free_lead=bool(getattr(observation, "free_lead", False)),
            hand_size=len(getattr(observation, "hand", ()) or ()),
            advice_status="deferred",
            defer_code=str(code or ""),
        )
        self._publish_win_stats()
        _trace_hand_model(self.viewmodel, observation, "deferred", reason=code or "insufficient_public_evidence")
        self.log.write(
            "advice_deferred_insufficient_evidence",
            message=reason,
            game_id=observation.game_id,
            state_version=observation.state_version,
            error_code=code,
        )

    def _turn_still_eligible(self, observation) -> bool:
        """Mirror the observation-update gate for a deferred confirmation."""
        table_matches = (
            self._table_game_key is None
            or self._table_game_key[1] == observation.game_id
        )
        seat_confirmed = (
            observation.my_seat in range(4)
            and (self._table_game_key is None or self._table_seat_confirmed)
        )
        return (not self.session.paused and table_matches and seat_confirmed
                and observation.current_seat == observation.my_seat)

    def _flush_deferred_advice(self) -> None:
        """Submit pending turns exactly once when their confirmation arrives.

        Runs every frame before the decision drain: a trusted confirmation
        queued on a later frame than the observation update (no observation
        update fires for it) still produces exactly one advice, provided the
        turn is still the observer's and the advice key is still active.
        Expired turns (state moved on, no longer my seat, or no longer the
        active advice key) are dropped WITHOUT advice; duplicate
        confirmations for already-submitted identities never re-submit.
        """
        if not self._advice_pending or not self._declared_facts_consumer_active():
            return
        latest = self._latest_model_observation
        latest_game = latest.game_id if latest is not None else None
        for key, version in list(self._advice_pending.items()):
            if latest_game is not None and key[1] != latest_game:
                # A previous game ended while its turn was pending.
                self._advice_pending.pop(key, None)
                continue
            if (latest is None or latest.key != key
                    or not self._turn_still_eligible(latest)
                    or self._active_advice_key != key
                    or key in self._advice_submitted):
                self._advice_pending.pop(key, None)
                continue
            verified = project_trusted_replay_facts(latest, self._live_subset)
            if verified is None:
                if version is None:
                    self._advice_pending[key] = latest.state_version
                    self._record_advice_deferred(latest)
                continue  # confirmation not arrived yet; keep waiting
            budget = self._advice_budget_seconds(latest)
            self._submit_danks_advice(latest, verified, budget)
        # Housekeeping: submitted identities of finished games are never
        # revisited; drop them so the set stays bounded.
        if latest_game is not None:
            self._advice_submitted = {key for key in self._advice_submitted
                                      if key[1] == latest_game}

    def _declared_facts_for(self, observation) -> 'DeclaredFacts | None':
        """Declaration facts from the session state for the pending view.

        The state's own current_winning_declaration Knowledge is projected
        verbatim (known/absent/unsupported/unknown); nothing is inferred from
        zero/False, and a missing or foreign state yields no facts so the
        provider applies its own eligibility gate.
        """
        from guance.contracts import (CurrentWinningDeclarationFact,
                                      DECLARED_FACTS_SCHEMA, DeclaredFacts)
        from guance.domain.state import GameState
        state = self.session.state
        if not isinstance(state, GameState) or                 state.game_id != observation.game_id:
            return None
        winning = state.current_winning_declaration
        if winning is None:
            status = 'absent' if observation.free_lead else 'unsupported'
            fact = CurrentWinningDeclarationFact(
                status=status,
                reason='' if status == 'absent' else 'live_declaration_unverified')
        elif winning.status.value == 'known':
            fact = CurrentWinningDeclarationFact(status='known',
                                                 declaration=winning.value)
        elif winning.status.value == 'absent':
            fact = CurrentWinningDeclarationFact(status='absent')
        else:
            fact = CurrentWinningDeclarationFact(status=winning.status.value,
                                                 reason=winning.reason)
        # History provenance is projected verbatim from the state machine; the
        # machine keeps it unsupported for everything it can observe today
        # (phase 1 finding), so live states stay ineligible until an upstream
        # evidence source exists.
        try:
            v2 = state.public_state_v2(self.session.session_id)
            history = v2.history
            transport_status = history.transport_contiguous.status.value
            transport_value = (history.transport_contiguous.value
                               if history.transport_contiguous.status.value == 'known'
                               else None)
            complete_status = history.public_history_complete.status.value
            complete_value = (history.public_history_complete.value
                              if history.public_history_complete.status.value == 'known'
                              else None)
        except Exception:
            transport_status, transport_value = 'unsupported', None
            complete_status, complete_value = 'unsupported', None
        # Project index-aligned history declarations from the state machine's
        # committed actions (verbatim: known declarations carry the full
        # PublicDeclaration; passes are absent; unsupported stays explicit).
        from guance.contracts import ActionDeclarationFact
        history_declarations = []
        for order, action in enumerate(state.committed_actions_v2, 1):
            decl = action.declaration
            if decl.status.value == 'known':
                history_declarations.append(ActionDeclarationFact(
                    index=order, status='known', declaration=decl.value))
            elif decl.status.value == 'absent':
                history_declarations.append(ActionDeclarationFact(
                    index=order, status='absent'))
            else:
                history_declarations.append(ActionDeclarationFact(
                    index=order, status=decl.status.value, reason=decl.reason))
        return DeclaredFacts(schema=DECLARED_FACTS_SCHEMA,
                             current_winning_declaration=fact,
                             history_declarations=history_declarations,
                             history_origin='live_capture',
                             transport_contiguous=transport_status,
                             public_history_complete=complete_status,
                             history_complete_value=complete_value,
                             transport_value=transport_value)

    def _discarded_hand_advice(self, result: CanonicalAdviceResult, reason: str) -> None:
        _trace_hand_model(self.viewmodel, result, "runtime", reason=reason)

    def _on_advice(self, result: CanonicalAdviceResult | dict, *, generation: int | None = None,
                   source_request: PublicRecommendationRequestV2 | None = None) -> None:
        if generation is not None and (generation != self._selection_generation or self._selection_failed):
            return
        # DTOs stay typed until this presentation boundary. Keep a narrow legacy
        # mapping path for existing injected test/adapters.
        public_result = result.to_dict() if isinstance(result, CanonicalAdviceResult) else result
        if not isinstance(public_result, dict):
            return
        wire = public_result
        # A delayed callback must not resurrect the previous turn/game or
        # replace "confirming seat"/terminal/error status with "ready".
        with self._lock:
            key = (wire.get("session_id"), wire.get("game_id"), wire.get("state_version"))
            if self._active_advice_key is None or key != self._active_advice_key or self.session.paused:
                if isinstance(result, CanonicalAdviceResult) and result.provider in DANKS_PROVIDERS:
                    self._discarded_hand_advice(result, "stale_result")
                return
            if self._table_game_key is not None and key[1] != self._table_game_key[1]:
                return
            if generation is not None and generation != self._selection_generation:
                return
            if generation is not None:
                wire = self._model_ui_payload(wire, generation)
                if wire is None:
                    return
            if wire.get("provider") in DANKS_PROVIDERS and wire.get("status") != "ready":
                messages = {
                    "MODEL_TIMEOUT": "本回合推理超时，等待下一回合。",
                    "MODEL_WORKER_EXITED": "DanKS 进程已退出，下个本人回合会重新启动模型。",
                    "MODEL_INFERENCE_FAILED": "DanKS 本回合计算失败，下个本人回合会继续计算。",
                    "MODEL_OUTPUT_INVALID": "本回合候选格式或牌面不合法，等待下一回合。",
                    "MODEL_OUTPUT_NOT_BEATING": "本回合候选未通过牌型校验，下个本人回合会继续计算。",
                    "MODEL_OUTPUT_AMBIGUOUS": "本回合牌型有歧义，下个本人回合会重新检查。",
                }
                wire = {**wire, "error_message": messages.get(
                    wire.get("error_code"), "本回合牌型或公开历史无法确认，建议暂缓。",
                )}
            if source_request is not None and source_request.view.key == key:
                wire = {**wire, "_hand_review_source": {
                    "view": source_request.view.to_dict(),
                    "declared_facts": source_request.declared_facts.to_dict(),
                    "result": public_result,
                }}
            self.viewmodel.apply_advice(wire)
            data = {'phase': 'ready', 'connected': True, 'running': True}
            if generation is None:
                self._status(data)
            else:
                self._model_ui(data, generation)
        if wire.get("provider") in DANKS_PROVIDERS:
            self.log.write("advice_result", game_id=key[1], state_version=key[2],
                           result_status=wire.get("status", ""), error_code=wire.get("error_code", ""))
        turn_view = (
            source_request.view
            if source_request is not None and source_request.view.key == key
            else self._latest_model_observation
        )
        candidates = wire.get("candidates")
        top1 = candidates[0] if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict) else {}
        raw_score = top1.get("score")
        raw_elapsed = wire.get("elapsed_ms")
        try:
            top1_score = None if raw_score is None else float(raw_score)
        except (TypeError, ValueError):
            top1_score = None
        try:
            elapsed_ms = None if raw_elapsed is None else float(raw_elapsed)
        except (TypeError, ValueError):
            elapsed_ms = None
        cleaned_candidates: list[dict[str, Any]] = []
        cand_scores: list[float | None] = []
        if isinstance(candidates, list):
            for c_idx, c_item in enumerate(candidates[:5], start=1):
                if not isinstance(c_item, Mapping):
                    continue
                c_codes: list[int] = []
                c_labels: list[str] = []
                raw_cards = c_item.get("cards")
                if isinstance(raw_cards, (list, tuple)):
                    for c_val in raw_cards:
                        if isinstance(c_val, int) and not isinstance(c_val, bool):
                            try:
                                c_labels.append(card_label(c_val))
                                c_codes.append(c_val)
                            except CardCodecError:
                                continue
                c_score: float | None = None
                try:
                    raw_cs = c_item.get("score")
                    if raw_cs is not None and not isinstance(raw_cs, bool):
                        fv = float(raw_cs)
                        if fv == fv and abs(fv) != float("inf"):
                            c_score = round(fv, 6)
                except (TypeError, ValueError):
                    c_score = None
                cand_scores.append(c_score)
                entry_c: dict[str, Any] = {
                    "rank": int(c_item.get("rank", c_idx) or c_idx),
                    "kind": str(c_item.get("kind", "") or "")[:48],
                    "cards": c_codes,
                    "labels": c_labels,
                }
                if c_score is not None:
                    entry_c["score"] = c_score
                cleaned_candidates.append(entry_c)
        top1_cards_csv = ",".join(str(c) for c in cleaned_candidates[0]["cards"])[:200] if cleaned_candidates else ""
        top1_labels_csv = " ".join(cleaned_candidates[0]["labels"])[:240] if cleaned_candidates else ""
        top1_top2_gap: float | None = (
            round(float(cand_scores[0]) - float(cand_scores[1]), 6)
            if len(cand_scores) >= 2 and cand_scores[0] is not None and cand_scores[1] is not None
            else None
        )
        candidates_json = (
            json.dumps(cleaned_candidates, ensure_ascii=False, separators=(",", ":"))[:4096]
            if cleaned_candidates
            else ""
        )
        sid_t = str(key[0] or "")
        gid_t = str(key[1] or "")
        sv_t = int(key[2] or 0) if key[2] is not None else 0
        trick_t = int(getattr(turn_view, "trick", 0) or 0) if turn_view is not None else 0
        free_lead_t = bool(getattr(turn_view, "free_lead", False)) if turn_view is not None else False
        hand_size_t = len(getattr(turn_view, "hand", ()) or ()) if turn_view is not None else 0
        status_t = str(wire.get("status", "ready") or "ready")
        defer_t = str(wire.get("error_code", "") or "")
        top1_kind_t = str(top1.get("kind", "") or "")
        self._record_turn_telemetry(
            session_id=sid_t,
            game_id=gid_t,
            state_version=sv_t,
            trick=trick_t,
            is_free_lead=free_lead_t,
            hand_size=hand_size_t,
            advice_status=status_t,
            defer_code=defer_t,
            top1_kind=top1_kind_t,
            top1_cards=top1_cards_csv,
            top1_labels=top1_labels_csv,
            top1_score=top1_score,
            top1_top2_gap=top1_top2_gap,
            candidates_json=candidates_json,
            elapsed_ms=elapsed_ms,
        )
        raw_meta_top = wire.get("metadata")
        decision_meta_top = raw_meta_top if isinstance(raw_meta_top, Mapping) else None
        if not getattr(self.viewmodel, "demoMode", False) and status_t == "ready":
            try:
                bh_snap = self._blade_health.observe_turn(
                    game_id=gid_t,
                    trick=trick_t,
                    elapsed_ms=elapsed_ms,
                    decision_meta=decision_meta_top,
                )
                self._publish_blade_health(bh_snap)
            except Exception:
                pass
        rec = getattr(self, "_replay_recorder", None)
        if rec is not None and not getattr(self.viewmodel, "demoMode", False):
            obs_adv_fn = getattr(rec, "observe_advice", None)
            if callable(obs_adv_fn):
                try:
                    raw_hist = getattr(turn_view, "public_history", None) if turn_view is not None else None
                    if raw_hist is None and turn_view is not None:
                        raw_hist = getattr(turn_view, "history", None)
                    pre_history_len = len(raw_hist) if isinstance(raw_hist, (list, tuple)) else None
                    raw_meta = wire.get("metadata")
                    decision_meta = raw_meta if isinstance(raw_meta, Mapping) else None
                    m_id, m_ver, m_sha = self._current_model_identity_for_stats()
                    obs_adv_fn(
                        session_id=sid_t,
                        game_id=gid_t,
                        state_version=sv_t,
                        trick=trick_t,
                        is_free_lead=free_lead_t,
                        hand_size=hand_size_t,
                        pre_history_len=pre_history_len,
                        model_id=m_id,
                        model_version=m_ver,
                        model_sha256=m_sha,
                        advice_status=status_t,
                        defer_code=defer_t,
                        elapsed_ms=elapsed_ms,
                        candidates=cleaned_candidates,
                        top1_kind=top1_kind_t,
                        top1_score=top1_score,
                        top1_top2_gap=top1_top2_gap,
                        decision_meta=decision_meta,
                    )
                except Exception:
                    pass
        self._publish_win_stats()

    def _publish_blade_health(self, snapshot: Mapping[str, Any] | None = None) -> None:
        fn = getattr(self.viewmodel, "apply_blade_health", None)
        if not callable(fn):
            return
        try:
            fn(dict(snapshot) if isinstance(snapshot, Mapping) else self._blade_health.snapshot())
        except Exception:
            pass

    @staticmethod
    def _model_summary(metadata: dict[str, Any], state: str) -> str:
        if not isinstance(metadata, dict) or not metadata:
            return "模型状态：" + state
        parts = [str(metadata.get("provider", "model")),
                 str(metadata.get("backend", "")), str(metadata.get("runtime", "")),
                 str(metadata.get("model_version", ""))]
        parts = [part for part in parts if part]
        fingerprint = str(metadata.get("model_sha256", ""))
        if fingerprint:
            parts.append("sha256:" + fingerprint[:12])
        if metadata.get("experimental"):
            parts.append("experimental")
        if metadata.get("classification") == "evaluation_only":
            parts.append("evaluation-only")
        if metadata.get("test_only"):
            parts.append("test-only")
        if metadata.get("production_ready") is False:
            parts.append("not-production-ready")
        return " / ".join(parts) + "（" + state + "）"

    def _on_model_status(self, status: ModelStatusSnapshot | dict, *, generation: int | None = None) -> None:
        if status.get("event") == "stale_advice_dropped":
            # The worker status does not identify the discarded request.
            self.log.write("model_stale_result_dropped")
            return
        state = status.get("model_status")
        error_code = status.get("error_code", "")
        no_selection_event = state == "unavailable" and error_code == "MODEL_NOT_SELECTED"
        with self._lock:
            if generation is not None and generation != self._selection_generation:
                return
            ready_generation = self._ready_generation
            failing_turn = self._latest_model_observation
            if (state in {"error", "timeout", "unavailable"} and failing_turn is not None
                    and failing_turn.key == self._active_advice_key):
                _trace_hand_model(self.viewmodel, failing_turn, "model_error",
                                  reason=error_code or "model_unavailable")
            if generation is not None and state in {'error', 'unavailable', 'timeout'}:
                if no_selection_event:
                    requested = None
                else:
                    self._selection_failed = True
                    self._active_advice_key = None
                    # Only a load-phase failure (this generation never reached
                    # ready) persists the durable selection latch. A post-ready
                    # inference error stays in-session fail-closed and must not
                    # block the next launch.
                    requested = (self._requested_source
                                 if generation != ready_generation else None)
            else:
                requested = None
            if generation is not None and state == 'ready' and self._selection_failed:
                return
            if generation is not None and state == 'ready':
                self._ready_generation = generation
        metadata = status.get("metadata", {})
        publish = self._status if generation is None else lambda data: self._model_ui(data, generation)
        if no_selection_event:
            # Discovery never activates; an unselected model is explicitly
            # unavailable and must not become a persistent failure latch.
            publish({"model_state": "unavailable", "model_metadata": {},
                     "model_summary": "尚未选择模型；请在设置中从模型目录选择模型包。",
                     "error_code": "MODEL_NOT_SELECTED", "error_message": ""})
            return
        if state == "ready":
            ready = {"model_state": "ready", "model_summary": self._model_summary(metadata, "ready"),
                     "model_metadata": metadata, "error_message": ""}
            # A prior selection failure moved the presentation into an error
            # phase that deliberately rejects observations. Explicit retry is
            # the only recovery and must reopen observation admission without
            # claiming that a game is already synchronized.
            if generation is not None and getattr(self.viewmodel, "_phase", "") == "error":
                ready.update({"phase": "waiting", "detail": "模型已就绪，等待当前局面。"})
            publish(ready)
            if isinstance(metadata, Mapping):
                try:
                    self._publish_blade_health(self._blade_health.update_model_metadata(metadata))
                except Exception:
                    pass
            if isinstance(metadata, Mapping) and metadata and not getattr(self.viewmodel, "demoMode", False):
                coord = getattr(self, "_stats_coordinator", None)
                upsert_fn = getattr(coord, "upsert_model_metadata", None)
                if callable(upsert_fn):
                    meta_copy = dict(metadata)
                    if not str(meta_copy.get("model_id") or "").strip():
                        m_id, _, _ = self._current_model_identity_for_stats()
                        if m_id and m_id != "unknown":
                            meta_copy["model_id"] = m_id
                    upsert_fn(meta_copy)
            with self._lock:
                if self._advice_pending:
                    self._flush_deferred_advice()
        elif state in {"error", "unavailable", "timeout"}:
            self.log.write("model_lifecycle_failed", level="ERROR", model_state=state,
                           error_code=error_code)
            self._clear_pending_model_requests()
            if generation is None and hasattr(self, '_model'):
                self._model.invalidate()
            if generation is None:
                self.viewmodel.clear_advice('模型不可用，推荐已暂停。')
            else:
                self._clear_model_advice('模型不可用，推荐已暂停。', generation)
                # An asynchronous load failure must persist the durable
                # fail-closed latch here: the selection transaction already
                # returned while the worker was still loading, so only this
                # terminal status callback can record that the explicit
                # selection failed.
                if requested is not None:
                    self._persist_selection_failure(generation, requested)
            update = {"model_state": state, "model_metadata": metadata,
                      "model_summary": self._model_summary(metadata, state or "unavailable"),
                      "error_code": status.get("error_code", ""),
                      "error_message": status.get("message", "模型异常")}
            if state in {"error", "timeout"}:
                update["phase"] = "error"
            publish(update)
        elif state in {"loading", "uninitialized", "closed"}:
            publish({"model_state": state, "model_metadata": {},
                          "model_summary": "正在加载本地模型" if state == "loading" else "尚未加载模型"})

    def _on_runtime_status(self, status: dict) -> None:
        if status.get("state") in {"helper_recovered", "network_settings_changed", "error", "stop_error"}:
            self._rematch_capture(False)
        if status.get("state") in {"helper_recovered", "network_settings_changed"}:
            self._run_async("runtime-recovery", self._stop_impl, str(status.get("message", "")))
        if status.get("state") in {"error","stop_error"}:
            self._training_invalidate("capture_error")
            self._model.invalidate()
            self._clear_pending_model_requests()
            self.viewmodel.clear_advice("采集异常，推荐已暂停。")
            self._status({"phase":"error","error_message":status.get("message","采集异常")})
        self.viewmodel.append_log({"level":"INFO","code":str(status.get("state","RUNTIME")),"message":str(status.get("message",status.get("state","")))})

    def _status(self, data: dict) -> None:
        self.viewmodel.apply_status(data)

    def close(self) -> None:
        """Synchronously release helper, proxy ownership, recorder and model."""
        self._rematch_capture(False)
        with self._lock:
            self._controller_closed = True
        try:
            self._stop_impl()
        finally:
            if self._runtime is not None:
                close_runtime = getattr(self._runtime, "close", None)
                if callable(close_runtime):
                    try:
                        close_runtime()
                    except Exception:
                        pass
            self._close_peer_win_stats_sync()
            self._close_offline_eval_sync()
            self._close_training_recorder()
            finish_fn = getattr(self._win_stats, "finish_session", None)
            if callable(finish_fn):
                try:
                    finish_fn(self.session.session_id)
                except Exception:
                    pass
            close_fn = getattr(self._win_stats, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            self.log.close()
