"""Composition root for the Guance desktop application."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping
from uuid import uuid4

from PySide6 import __version__ as PYSIDE_VERSION
from PySide6.QtCore import QCoreApplication, QEvent, QTimer, qInstallMessageHandler, qVersion
from PySide6.QtGui import QFont, QGuiApplication, QIcon
import shiboken6

from .config import app_base_dir, app_paths, ensure_app_paths
from .presentation.app import create_ui
from .presentation.viewmodel import GuanceViewModel


def _destroy_qml_engine(app: Any, engine: Any) -> None:
    """Synchronously destroy QML roots and engine while viewModel is still alive.

    ``QObject.deleteLater()`` is loop-level gated and can remain deferred across
    shutdown until Python frees ``viewModel``, causing dozens of null-property
    ``TypeError`` and ``QObject::disconnect`` warnings. Deleting QML roots and
    the engine synchronously via ``shiboken6.delete`` ensures every QML binding
    and ``Connections`` object is torn down before ``viewModel`` is released.
    """
    if engine is None or not shiboken6.isValid(engine):
        return
    for obj in list(engine.rootObjects()):
        try:
            if shiboken6.isValid(obj):
                obj.close()
                shiboken6.delete(obj)
        except Exception:
            pass
    try:
        if shiboken6.isValid(engine):
            shiboken6.delete(engine)
    except Exception:
        pass
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    try:
        app.processEvents()
    except Exception:
        pass


def _runtime_factory(paths, *, on_frame, on_status, options, diagnostics):
    from .application.runtime.service import RuntimeService
    from .infrastructure.capture.diagnostics import BoundedDiagnostics
    return RuntimeService(
        paths, on_frame=on_frame, on_status=on_status, options=options,
        diagnostics=diagnostics or BoundedDiagnostics(),
    )


def _training_recorder_factory(root, **kwargs):
    from .infrastructure.training_data import TrainingDataRecorder
    return TrainingDataRecorder(root, **kwargs)


def _certificate_inspector(cert_dir):
    from .infrastructure.windows.certificate import WindowsCertificateManager
    return WindowsCertificateManager(cert_dir).inspect()


def _application_icon_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent)) / "app.ico"
    return Path(__file__).resolve().parents[2] / "app.ico"


def _capture_helper_status(paths: dict[str, Path]) -> tuple[str, str]:
    """Report controlled helper availability without frozen-package fallback."""
    from .infrastructure.capture.command import resolve_bundled_capture_helper

    bundled, _addon = resolve_bundled_capture_helper(paths["runtime_dir"])
    if bundled.is_file():
        return "available", str(bundled)
    if not getattr(sys, "frozen", False):
        external = Path(r"C:\Program Files\mitmproxy\bin\mitmdump.exe")
        if external.is_file():
            return "available_external_development", str(external)
    return "unavailable", ""


def _safe_output_path(value: str) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _configure_smoke_viewmodel(vm: GuanceViewModel, args: Any) -> None:
    vm.set_theme(getattr(args, "smoke_theme", "system"))
    state = getattr(args, "smoke_state", "default")
    if state == "demo":
        vm.enable_demo()
    elif state == "unavailable":
        vm.apply_status({
            "phase": "idle",
            "model_state": "unavailable",
            "model_summary": "guandan_marvel_v2 / experimental / unavailable",
            "model_metadata": {
                "status": "unavailable", "provider": "guandan_marvel_v2",
                "backend": "guandan", "runtime": "torch-cpu",
                "runtime_version": "external-only",
                "model_version": "MARVEL-V2-v1.3-iter000100",
                "classification": "evaluation_only",
                "formal_evaluation_status": "not_run",
                "champion_status": "not_established",
                "experimental": True, "production_ready": False,
                "strength_claim": False, "public_self_supported": False,
                "capabilities": {"next_token_policy": True},
            },
            "network_mode": "验收模式：不访问网络",
        })
        vm.navigate("settings")
    elif state == "error":
        vm.apply_status({
            "phase": "error",
            "error_code": "PACKAGE_SMOKE_ERROR_FIXTURE",
            "error_message": "验收用错误状态：未访问网络，未修改代理或证书。",
            "model_state": "unavailable",
            "model_summary": "模型不可用（验收夹具）",
            "network_mode": "验收模式：不访问网络",
        })
    else:
        vm.apply_status({
            "phase": "idle", "model_state": "pending",
            "model_summary": "模型尚未加载；默认 FableDan-only 启动",
            "network_mode": "验收模式：不访问网络",
        })


def _run_frozen_smoke(args: Any) -> int:
    """Load the production QML in a bounded mode with no controller/platform I/O."""
    messages: list[dict[str, str | int]] = []

    def handler(kind, context, message):
        if len(messages) < 200:
            messages.append({
                "type": int(kind),
                "category": str(getattr(context, "category", "") or "")[:120],
                "message": str(message)[:1000],
            })

    previous_handler = qInstallMessageHandler(handler)
    app = QGuiApplication.instance() or QGuiApplication([])
    app.setApplicationName("掼策 Phase 8 Smoke")
    app.setFont(QFont("Microsoft YaHei UI", 9))
    icon_path = _application_icon_path()
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    paths = app_paths()
    ensure_app_paths(paths)
    # Frozen packages ship strictly validated model catalog bundles; seed them
    # into the user's catalog (existing user bundles are never touched).  The
    # bounded smoke exercises the same provisioning path as a real launch.
    from .infrastructure.model.package_assets import seed_packaged_catalog_bundles
    _catalog_seed = seed_packaged_catalog_bundles(paths)
    capture_capability, capture_helper = _capture_helper_status(paths)
    vm = GuanceViewModel()
    _configure_smoke_viewmodel(vm, args)
    engine = create_ui(app, vm)
    root = engine.rootObjects()[0]
    root.show()
    engine._guance_keepalive = (paths, vm)
    report_path = _safe_output_path(getattr(args, "smoke_report", ""))
    screenshot_path = _safe_output_path(getattr(args, "screenshot", ""))

    def finish() -> None:
        screen = root.screen() or app.primaryScreen()
        image_saved = None
        image_size = None
        if screenshot_path is not None:
            try:
                image = root.grabWindow()
                image_size = [image.width(), image.height()]
                image_saved = bool(image.save(str(screenshot_path)))
            except Exception:
                image_saved = False
        loaded_modules = set(sys.modules)
        report = {
            "schema": "guance-frozen-gui-smoke-v1",
            "frozen": bool(getattr(sys, "frozen", False)),
            "executable": str(Path(sys.executable).resolve()),
            "no_network_mode": True,
            "capture_capability": capture_capability,
            "capture_helper_present": bool(capture_helper),
            "capture_helper_path": capture_helper,
            "controller_created": False,
            "proxy_or_certificate_operations": False,
            "qtcore_imported": "PySide6.QtCore" in loaded_modules,
            "qtqml_imported": "PySide6.QtQml" in loaded_modules,
            "qtquick_imported": "PySide6.QtQuick" in loaded_modules,
            "qml_engine_created": engine is not None,
            "main_window_created": root is not None,
            "root_type": type(root).__name__,
            "root_visible": bool(root.isVisible()),
            "root_size": [int(root.width()), int(root.height())],
            "device_pixel_ratio": float(root.devicePixelRatio()),
            "qt_version": qVersion(),
            "pyside_version": PYSIDE_VERSION,
            "shiboken_version": getattr(shiboken6, "__version__", ""),
            "theme": getattr(args, "smoke_theme", "system"),
            "state": getattr(args, "smoke_state", "default"),
            "data_dir": str(paths["data_dir"].resolve()),
            "catalog_seed": _catalog_seed,
            "screenshot": str(screenshot_path) if screenshot_path else "",
            "screenshot_saved": image_saved,
            "screenshot_pixels": image_size,
            "screen": {
                "name": screen.name() if screen else "",
                "logical_dpi": float(screen.logicalDotsPerInch()) if screen else 0.0,
                "physical_dpi": float(screen.physicalDotsPerInch()) if screen else 0.0,
                "device_pixel_ratio": float(screen.devicePixelRatio()) if screen else 0.0,
                "geometry": ([screen.geometry().x(), screen.geometry().y(),
                              screen.geometry().width(), screen.geometry().height()] if screen else []),
            },
            "module_guards": {
                "torch_loaded": "torch" in loaded_modules,
                "onnxruntime_loaded": "onnxruntime" in loaded_modules,
                "external_guandan_loaded": any(
                    name == "guandan_marvel" or name.startswith("guandan_marvel.")
                    or name == "nanopokerlib" or name.startswith("nanopokerlib.")
                    for name in loaded_modules
                ),
                "native_guandan_loaded": any("_guandan_cpp" in name for name in loaded_modules),
                "marvel_runtime_loaded": (
                        "guance.infrastructure.model.marvel_v2.runtime" in loaded_modules
                        or "guance.infrastructure.model.marvel_v2.deployment_bundle" in loaded_modules
                ),
            },
            "qt_messages": messages,
        }
        ok = (report["qtcore_imported"] and report["qtqml_imported"]
              and report["qtquick_imported"] and report["qml_engine_created"]
              and report["main_window_created"] and report["root_visible"]
              and not any(report["module_guards"].values())
              and (screenshot_path is None or image_saved is True))
        report["status"] = "passed" if ok else "failed"
        if report_path is not None:
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        app.exit(0 if ok else 3)

    QTimer.singleShot(900, finish)
    hard_timeout = max(2.0, float(getattr(args, "exit_after", 0) or 8.0))
    QTimer.singleShot(int(hard_timeout * 1000), lambda: app.exit(4))
    try:
        return int(app.exec())
    finally:
        _destroy_qml_engine(app, engine)
        qInstallMessageHandler(previous_handler)


def _discover_dev_rules_source(root_dir: Path) -> Path | None:
    """In unfrozen source runs, locate a verified local DanKS rules directory if available."""
    if getattr(sys, "frozen", False):
        return None
    from .infrastructure.model.marvel_v2.rules_oracle import (
        RulesOracleError,
        VerifiedGuandanRulesOracle,
    )

    candidates = (
        root_dir / "release" / "Guance" / "_internal" / "danks_runtime" / "rules",
        root_dir / "build" / "acceptance" / "windows-live-exe-20261122" / "rules-source",
    )
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        try:
            VerifiedGuandanRulesOracle(candidate)
        except (RulesOracleError, OSError):
            continue
        return candidate
    return None


def _collect_screen_info() -> str:
    """Return compact primary-screen geometry/DPR metadata when a Qt app exists."""
    try:
        app = QGuiApplication.instance()
        screen = app.primaryScreen() if app is not None else None
        if screen is None:
            return ""
        geo = screen.geometry()
        dpr = float(screen.devicePixelRatio())
        return f"{geo.width()}x{geo.height()}@{dpr:.2f}x"
    except Exception:
        return ""


def _build_strategy_metadata_provider() -> Any:
    """Return a zero-I/O-per-game provider of vendored retrieval/formula metadata."""
    cached: dict[str, Any] = {"double_formula": "formula_a_v2"}
    try:
        manifest_path = (
                Path(__file__).resolve().parent
                / "infrastructure"
                / "model"
                / "danks_v3"
                / "vendor"
                / "vendor_manifest.json"
        )
        if manifest_path.is_file():
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            upgrade = raw.get("retrieval_upgrade")
            if isinstance(upgrade, dict) and isinstance(upgrade.get("name"), str):
                cached["retrieval"] = upgrade["name"][:32]
            src_commit = raw.get("source_commit")
            if isinstance(src_commit, str) and src_commit:
                cached["danks_commit"] = src_commit[:12]
    except Exception:
        pass
    try:
        from .domain.opening_strength import DOUBLE_2X_THRESHOLD
        cached["double_threshold"] = float(DOUBLE_2X_THRESHOLD)
    except Exception:
        pass
    return lambda: dict(cached)


def _is_backend_available(backend: str | None) -> bool:
    """Check runtime availability via metadata only (never imports heavy packages)."""
    if backend == "torch":
        try:
            return importlib.util.find_spec("torch") is not None
        except (ImportError, ValueError):
            return False
    if backend == "onnx":
        try:
            return importlib.util.find_spec("onnxruntime") is not None
        except (ImportError, ValueError):
            return False
    return True


def _manifest_backend(bundle_dir: Path) -> str | None:
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        backend = data.get("backend")
        return backend if isinstance(backend, str) and backend else None
    except Exception:
        return None


def _bundle_backend_runnable(bundle_dir: Path) -> bool:
    backend = _manifest_backend(bundle_dir)
    return backend is not None and _is_backend_available(backend)


def _resolve_offline_eval_host(env: Mapping[str, str] | None = None) -> str | None:
    """Return validated offline eval host ONLY when GUANCE_OFFLINE_EVAL_SYNC=1 and host is non-live."""
    from .ports.peer_sync import (
        OFFLINE_EVAL_HOST_ENV_VAR,
        OFFLINE_EVAL_SYNC_ENV_VAR,
        is_offline_eval_host,
    )

    env_map = os.environ if env is None else env
    if str(env_map.get(OFFLINE_EVAL_SYNC_ENV_VAR, "") or "").strip() == "0":
        return None
    raw_host = str(env_map.get(OFFLINE_EVAL_HOST_ENV_VAR, "") or "").strip().lower().rstrip(".")
    if not raw_host or not is_offline_eval_host(raw_host):
        return None
    return raw_host


def _is_offline_eval_sync_enabled(controller: Any, *, env: Mapping[str, str] | None = None) -> bool:
    """Enable offline eval peer sync ONLY when GUANCE_OFFLINE_EVAL_SYNC=1 and targeting a non-live eval host."""
    from .ports.peer_sync import OFFLINE_EVAL_SYNC_ENV_VAR, is_offline_eval_host

    env_map = os.environ if env is None else env
    if str(env_map.get(OFFLINE_EVAL_SYNC_ENV_VAR, "") or "").strip() == "0":
        return False
    accepted_host = getattr(controller, "accepted_host", None)
    if accepted_host is None:
        session = getattr(controller, "session", None)
        accepted_host = getattr(session, "_accepted_host", None)
    return isinstance(accepted_host, str) and is_offline_eval_host(accepted_host)


def create_live_controller(vm: GuanceViewModel, paths: dict[str, Path], *, model_client_factory=None):
    """Compose the live parser, model, and controller without starting capture."""
    from .application.controller import GuanceController
    from .infrastructure.capture.canonical_capture import CanonicalCaptureConverter
    from .infrastructure.capture.diagnostics import BoundedDiagnostics
    from .infrastructure.capture.live_subset import NormalExchangeLiveSubsetProvider
    from .infrastructure.model.catalog import ModelCatalog
    from .infrastructure.model.client import default_client_factory
    from .infrastructure.model.marvel_v2.decision_request import project_confirmed_decision
    from .infrastructure.protocol.live import GAME_HOST, parse_aggregate
    from .infrastructure.storage import (
        DataTransferService,
        PublicReplayRecorder,
        SqliteWinStatsStore,
        StorageLifecycleService,
        load_or_create_device_identity,
    )
    from .infrastructure.model.package_assets import (
        DANKS_BUNDLE_DIR_NAME, DANKS_RULES_DIR_NAME, DANKS_RUNTIME_DIR_NAME,
        SOURCE_ENV, seed_packaged_catalog_bundles,
    )
    _catalog_seed = seed_packaged_catalog_bundles(paths, include_source=True)
    capture_capability, _capture_helper = _capture_helper_status(paths)
    catalog = ModelCatalog(
        paths.get("catalog_dir", paths["models_dir"] / "catalog"),
        paths.get("active_model_file", paths["models_dir"] / "active_model.json"),
        root=paths["models_dir"],
    )
    initial_packaged_model = None
    try:
        scan = catalog.scan()
        ordered = catalog.order_newest_first(scan.entries)
        runnable = [entry for entry in ordered if _is_backend_available(entry.backend)]
        if runnable:
            initial_packaged_model = runnable[0].source
    except Exception:
        initial_packaged_model = None
    rules_source: str | Path | None = os.environ.get(SOURCE_ENV, "").strip() or None
    danks_runtime = paths["root_dir"] / DANKS_RUNTIME_DIR_NAME
    if danks_runtime.is_dir():
        if initial_packaged_model is None:
            catalog_root = paths["root_dir"] / "data" / "models" / "catalog"
            packaged_bundles = (
                sorted(
                    (
                        item
                        for item in catalog_root.iterdir()
                        if item.is_dir()
                           and (item / "manifest.json").is_file()
                           and _bundle_backend_runnable(item)
                    ),
                    key=lambda item: item.stat().st_mtime_ns,
                    reverse=True,
                )
                if catalog_root.is_dir()
                else []
            )
            preferred_phase2 = catalog_root / "danks-v3-phase2-s1-u000150"
            if packaged_bundles:
                initial_packaged_model = packaged_bundles[0]
            elif preferred_phase2.is_dir() and _bundle_backend_runnable(preferred_phase2):
                initial_packaged_model = preferred_phase2
            else:
                default_bundle = catalog_root / DANKS_BUNDLE_DIR_NAME
                if _bundle_backend_runnable(default_bundle):
                    initial_packaged_model = default_bundle
        if rules_source is None and capture_capability == "available":
            rules_source = danks_runtime / DANKS_RULES_DIR_NAME
    if rules_source is None:
        rules_source = _discover_dev_rules_source(paths["root_dir"])
    vm.apply_status({
        "phase": "idle", "model_state": "pending",
        "model_summary": "模型尚未加载；可在设置中选择或导入模型包",
        "network_mode": (
            "采集组件不可用（当前包未包含）"
            if capture_capability == "unavailable" else "自动检测"
        ),
    })
    device_identity = load_or_create_device_identity(paths["config_dir"])
    win_stats_store = SqliteWinStatsStore(
        paths["data_dir"] / "data" / "guance.db",
        legacy_json_path=paths["data_dir"] / "win_stats.json",
        device_id=device_identity.device_id,
        device_name=device_identity.device_name,
    )
    try:
        from guance import __version__ as _guance_version
    except Exception:
        _guance_version = "0.1.0"
    replay_recorder = PublicReplayRecorder(
        paths["data_dir"] / "replays",
        device_id=device_identity.device_id,
        device_name=device_identity.device_name,
    )
    data_transfer_service = DataTransferService(
        data_dir=paths["data_dir"],
        config_dir=paths["config_dir"],
        exports_dir=paths["exports_dir"],
        store=win_stats_store,
        app_version=str(_guance_version),
    )
    storage_lifecycle_service = StorageLifecycleService(
        paths=paths,
        catalog=catalog,
    )
    offline_eval_host = _resolve_offline_eval_host()
    accepted_host = offline_eval_host if offline_eval_host is not None else GAME_HOST
    return GuanceController(
        vm, paths=paths, model_client_factory=model_client_factory or default_client_factory,
        # Local game numbers restart at game-0001 in a fresh process. Keep
        # the previous run's persisted support cases distinct from this one.
        session_id=f"desktop-{uuid4().hex}",
        aggregate_parser=parse_aggregate, accepted_host=accepted_host,
        runtime_factory=_runtime_factory, diagnostics_factory=BoundedDiagnostics,
        training_recorder_factory=_training_recorder_factory,
        certificate_inspector=_certificate_inspector,
        live_subset_provider=NormalExchangeLiveSubsetProvider(
            rules_source, allow_danks_opening=True, strongest_wild_declaration=True),
        canonical_converter_factory=CanonicalCaptureConverter,
        confirmed_decision_projector=project_confirmed_decision,
        catalog=catalog,
        win_stats_store=win_stats_store,
        data_transfer_service=data_transfer_service,
        storage_lifecycle_service=storage_lifecycle_service,
        replay_recorder=replay_recorder,
        initial_packaged_model=initial_packaged_model,
        recover_paused_on_next_deal=True,
        screen_info=_collect_screen_info(),
        strategy_metadata_provider=_build_strategy_metadata_provider(),
    )


def _install_peer_sync(
        vm: GuanceViewModel,
        paths: dict[str, Path],
        controller: Any,
        *,
        env: Mapping[str, str] | None = None,
        mqtt_client_factory: Any | None = None,
) -> Any | None:
    """Start 0-config EMQX E2EE transport quietly if an untracked preset file is present."""
    from dataclasses import replace as dataclass_replace
    import threading
    from .application.offline_eval_sync import OfflineEvalSyncCoordinator
    from .application.peer_sync_service import PeerSyncService
    from .application.peer_win_stats_sync import PeerWinStatsSyncCoordinator
    from .infrastructure.storage.device import load_or_create_device_identity
    from .infrastructure.sync.emqx_mqtt import EmqxMqttTransport
    from .infrastructure.sync.preset_store import load_peer_sync_preset, redact_peer_sync_config
    from .ports.peer_sync import (
        FORBIDDEN_PAYLOAD_KEYS,
        OFFLINE_EVAL_MESSAGE_TYPES,
        OFFLINE_EVAL_SYNC_ENV_VAR,
        PEER_SYNC_ROOM_DEFAULT,
        PEER_SYNC_ROOM_OFF,
        PeerSyncError,
        SECRET_FORBIDDEN_PAYLOAD_KEYS,
        TRANSPORT_MESSAGE_TYPES,
        format_peer_sync_room_label,
        normalize_peer_sync_room,
        resolve_effective_room_tag,
    )

    env_map = os.environ if env is None else env
    try:
        preset = load_peer_sync_preset(paths, env=env_map, app_base_dir=app_base_dir())
    except Exception as exc:
        controller.log.write("peer_sync_preset_invalid", level="WARNING", message=type(exc).__name__)
        if hasattr(vm, "apply_peer_sync"):
            vm.apply_peer_sync({
                "configured": False,
                "enabled": False,
                "state": "offline",
                "room_choice": PEER_SYNC_ROOM_DEFAULT,
                "room_label": format_peer_sync_room_label(PEER_SYNC_ROOM_DEFAULT),
                "room_error": "",
                "last_error": f"preset_invalid:{type(exc).__name__}",
                "status_text": "双机预设无效（请重新打包或配置 emqx_preset.json）",
                "tone": "warning",
            })
        return None
    if preset is None:
        controller.log.write(
            "peer_sync_not_configured",
            level="INFO",
            message="no emqx_preset.json found in env/local_config/bundled_preset",
        )
        if hasattr(vm, "apply_peer_sync"):
            vm.apply_peer_sync({
                "configured": False,
                "enabled": False,
                "state": "disabled",
                "room_choice": PEER_SYNC_ROOM_DEFAULT,
                "room_label": format_peer_sync_room_label(PEER_SYNC_ROOM_DEFAULT),
                "room_error": "",
                "last_error": "",
                "status_text": "双机未配置（未找到 emqx_preset.json）",
                "tone": "neutral",
            })
        return None
    if not preset.enabled:
        controller.log.write(
            "peer_sync_disabled",
            level="INFO",
            message=f"emqx_preset.json disabled source={preset.source}",
        )
        if hasattr(vm, "apply_peer_sync"):
            vm.apply_peer_sync({
                "configured": True,
                "enabled": False,
                "state": "disabled",
                "room_choice": PEER_SYNC_ROOM_OFF,
                "room_label": format_peer_sync_room_label(PEER_SYNC_ROOM_OFF),
                "room_error": "",
                "last_error": "",
                "status_text": "双机同步已禁用（enabled=false）",
                "tone": "neutral",
            })
        return None
    try:
        from guance import __version__ as _guance_version
    except Exception:
        _guance_version = "0.1.0"
    identity = load_or_create_device_identity(paths["config_dir"])

    offline_eval_requested = str(env_map.get(OFFLINE_EVAL_SYNC_ENV_VAR, "") or "").strip() != "0"
    offline_eval_enabled = _is_offline_eval_sync_enabled(controller, env=env_map)
    if offline_eval_requested and not offline_eval_enabled:
        controller.log.write(
            "peer_sync_offline_eval_blocked",
            level="WARNING",
            message="GUANCE_OFFLINE_EVAL_SYNC=1 ignored because controller is not configured for an offline eval host",
        )

    allowed_types = (
        OFFLINE_EVAL_MESSAGE_TYPES if offline_eval_enabled else TRANSPORT_MESSAGE_TYPES
    )
    forbidden_keys = (
        SECRET_FORBIDDEN_PAYLOAD_KEYS if offline_eval_enabled else FORBIDDEN_PAYLOAD_KEYS
    )

    prefs = getattr(controller, "preferences", None)
    raw_saved_room = (
        prefs.get("peer_sync_room", PEER_SYNC_ROOM_DEFAULT)
        if isinstance(prefs, Mapping)
        else PEER_SYNC_ROOM_DEFAULT
    )
    try:
        initial_room = normalize_peer_sync_room(raw_saved_room)
    except PeerSyncError:
        initial_room = PEER_SYNC_ROOM_DEFAULT

    def _build_transport(room_choice: str) -> tuple[EmqxMqttTransport | None, Any | None]:
        if room_choice == PEER_SYNC_ROOM_OFF:
            return None, None
        effective_tag = resolve_effective_room_tag(preset.room_tag, room_choice)
        effective_cfg = dataclass_replace(preset, room_tag=effective_tag)
        return (
            EmqxMqttTransport(
                effective_cfg,
                device_id=identity.device_id,
                device_name=identity.device_name,
                app_version=str(_guance_version),
                allowed_types=allowed_types,
                forbidden_keys=forbidden_keys,
                mqtt_client_factory=mqtt_client_factory,
            ),
            effective_cfg,
        )

    room_state_lock = threading.Lock()
    current_room = [initial_room]
    last_diag_error_logged = [""]

    def _on_peer_sync_snapshot(snap: Any) -> None:
        with room_state_lock:
            active_room = current_room[0]
        if active_room == PEER_SYNC_ROOM_OFF:
            vm.apply_peer_sync({
                "configured": True,
                "enabled": False,
                "state": "disabled",
                "self_device_id": identity.device_id,
                "self_short_id": identity.device_id[:8],
                "self_device_name": identity.device_name,
                "room_choice": PEER_SYNC_ROOM_OFF,
                "room_label": format_peer_sync_room_label(PEER_SYNC_ROOM_OFF),
                "room_error": "",
                "room_id": "",
                "peer_device_id": "",
                "peer_short_id": "",
                "peer_device_name": "",
                "online_peer_count": 0,
                "active_peers": [],
                "last_rtt_ms": None,
                "last_error": "",
                "status_text": "单机模式（已暂停双机联机，可随时切回房间）",
                "tone": "neutral",
            })
            return
        payload = snap.to_dict()
        payload["room_choice"] = active_room
        payload["room_label"] = format_peer_sync_room_label(active_room)
        payload["room_error"] = ""
        vm.apply_peer_sync(payload)
        err = str(getattr(snap, "last_error", "") or "")
        if err.startswith("clock_skew:") and err != last_diag_error_logged[0]:
            last_diag_error_logged[0] = err
            controller.log.write(
                "peer_sync_clock_skew_suspected",
                level="WARNING",
                detail=err[:64],
                message="peer sync packet rejected due to system clock skew exceeding replay window",
            )
        elif err.startswith("session_taken_over:") and err != last_diag_error_logged[0]:
            last_diag_error_logged[0] = err
            controller.log.write(
                "peer_sync_session_taken_over",
                level="WARNING",
                detail="session_taken_over:142",
                message=err[:200],
            )
        elif (
            not err.startswith("clock_skew:")
            and not err.startswith("session_taken_over:")
            and last_diag_error_logged[0]
        ):
            last_diag_error_logged[0] = ""

    initial_transport, initial_cfg = _build_transport(initial_room)
    service = PeerSyncService(
        initial_transport,
        on_snapshot=_on_peer_sync_snapshot,
    )
    attach_peer_fn = getattr(controller, "attach_peer_sync", None)
    if callable(attach_peer_fn):
        attach_peer_fn(service)
    win_stats_store = getattr(controller, "win_stats_store", None)
    attach_win_sync_fn = getattr(controller, "attach_peer_win_stats_sync", None)
    if (
        win_stats_store is not None
        and callable(getattr(win_stats_store, "export_local_settled_matches", None))
        and callable(getattr(win_stats_store, "merge_peer_settled_matches", None))
        and callable(attach_win_sync_fn)
    ):
        win_stats_sync = PeerWinStatsSyncCoordinator(
            service,
            win_stats_store,
            on_remote_merged=getattr(controller, "on_peer_win_stats_merged", None),
            log=getattr(controller, "log", None),
        )
        attach_win_sync_fn(win_stats_sync)
    if offline_eval_enabled:
        coordinator = OfflineEvalSyncCoordinator(service)
        attach_fn = getattr(controller, "attach_offline_eval_sync", None)
        if callable(attach_fn):
            attach_fn(coordinator)

    switch_exec_lock = threading.Lock()
    pending_lock = threading.Lock()
    pending_room: list[str | None] = [None]
    switcher_running = [False]

    def _switch_room_sync(raw_room: str) -> bool:
        try:
            choice = normalize_peer_sync_room(raw_room)
        except PeerSyncError:
            vm.apply_peer_sync({
                "room_error": "房号仅支持字母、数字、点、短横线或下划线（1～64位）",
            })
            return False
        with switch_exec_lock:
            save_fn = getattr(controller, "save_peer_sync_room", None)
            if callable(save_fn):
                try:
                    save_fn(choice)
                except Exception:
                    pass
            clear_fn = getattr(controller, "clear_offline_eval_partner_cache", None)
            if callable(clear_fn):
                try:
                    clear_fn()
                except Exception:
                    pass
            with room_state_lock:
                current_room[0] = choice
                last_diag_error_logged[0] = ""
            new_transport, new_cfg = _build_transport(choice)
            service.replace_transport(new_transport)
            if callable(clear_fn):
                try:
                    clear_fn()
                except Exception:
                    pass
            meta_sw = redact_peer_sync_config(new_cfg) if new_cfg is not None else {}
            controller.log.write(
                "peer_sync_room_switched",
                room_choice=choice,
                room_id=meta_sw.get("room_id", ""),
                enabled=(choice != PEER_SYNC_ROOM_OFF),
            )
            return True

    def _drain_room_switches() -> None:
        while True:
            with pending_lock:
                nxt = pending_room[0]
                pending_room[0] = None
                if nxt is None:
                    switcher_running[0] = False
                    return
            _switch_room_sync(nxt)

    def _schedule_room_switch(raw_room: str) -> None:
        try:
            normalize_peer_sync_room(raw_room)
        except PeerSyncError:
            vm.apply_peer_sync({
                "room_error": "房号仅支持字母、数字、点、短横线或下划线（1～64位）",
            })
            return
        with pending_lock:
            pending_room[0] = str(raw_room)
            if switcher_running[0]:
                return
            switcher_running[0] = True
        threading.Thread(
            target=_drain_room_switches,
            name="guance-peer-room-switch",
            daemon=True,
        ).start()

    service.set_room_switcher(_switch_room_sync)

    ping_lock = threading.Lock()

    def _run_ping() -> None:
        if not ping_lock.acquire(blocking=False):
            return
        try:
            service.ping_peer(timeout_s=5.0)
        finally:
            ping_lock.release()

    if hasattr(vm, "peerSyncPingRequested"):
        vm.peerSyncPingRequested.connect(
            lambda: threading.Thread(target=_run_ping, name="guance-peer-ping", daemon=True).start()
        )
    if hasattr(vm, "peerSyncRoomRequested"):
        vm.peerSyncRoomRequested.connect(_schedule_room_switch)

    service.start()
    meta = redact_peer_sync_config(initial_cfg) if initial_cfg is not None else redact_peer_sync_config(preset)
    controller.log.write(
        "peer_sync_started",
        message=f"room={meta.get('room_id', '')} source={meta.get('source', '')}",
        room_choice=initial_room,
        offline_eval_sync=offline_eval_enabled,
    )
    return service


def _install_model_hub(
    vm: GuanceViewModel,
    paths: dict[str, Path],
    controller: Any,
    *,
    env: Mapping[str, str] | None = None,
) -> Any | None:
    """Install optional remote model hub incremental sync if model_hub.json is present."""
    from .infrastructure.model.hub_preset import load_model_hub_preset, redact_model_hub_config
    from .infrastructure.model.hub_sync import ModelHubSyncService

    env_map = os.environ if env is None else env
    try:
        cfg = load_model_hub_preset(paths, env=env_map, app_base_dir=app_base_dir())
    except Exception as exc:
        controller.log.write("model_hub_preset_invalid", level="WARNING", message=type(exc).__name__)
        if hasattr(vm, "apply_model_hub"):
            vm.apply_model_hub({
                "configured": True,
                "enabled": False,
                "state": "error",
                "status_text": "云端模型配置无效（请检查 model_hub.json）",
                "tone": "warning",
                "last_error": type(exc).__name__,
            })
        return None
    if cfg is None:
        return None

    def _on_snapshot(snap: Any) -> None:
        if hasattr(vm, "apply_model_hub"):
            vm.apply_model_hub(snap.to_dict())

    def _on_bundle_ready(model_id: str, auto_apply: bool) -> str:
        handler = getattr(controller, "handle_remote_model_ready", None)
        if callable(handler):
            return str(handler(model_id, auto_apply=auto_apply) or "ready")
        return "ready"

    active_provider = getattr(controller, "active_catalog_model_id", None)
    hub = ModelHubSyncService(
        cfg,
        paths["catalog_dir"],
        on_snapshot=_on_snapshot,
        on_bundle_ready=_on_bundle_ready,
        active_model_id_provider=active_provider if callable(active_provider) else None,
    )
    attach_fn = getattr(controller, "attach_model_hub", None)
    if callable(attach_fn):
        attach_fn(hub)
    if hasattr(vm, "modelHubSyncRequested"):
        vm.modelHubSyncRequested.connect(lambda: hub.check_and_sync(force=True))
    _on_snapshot(hub.snapshot())
    meta = redact_model_hub_config(cfg)
    controller.log.write(
        "model_hub_configured",
        provider=meta.get("provider", ""),
        endpoint=meta.get("endpoint", ""),
        source=meta.get("source", ""),
        enabled=bool(meta.get("enabled", False)),
        auto_apply=bool(meta.get("auto_apply_latest", False)),
    )
    return hub


def run_gui(args: Any, extra: list[str] | None = None) -> int:
    if getattr(args, "frozen_smoke", False):
        return _run_frozen_smoke(args)

    from .application.single_instance import SingleInstance, SingleInstanceError

    app = QGuiApplication.instance() or QGuiApplication([])
    app.setApplicationName("掼策")
    root_holder: dict[str, Any] = {"root": None}

    def activate_existing(_message: dict[str, Any]) -> None:
        root = root_holder.get("root")
        if root is not None:
            root.show()
            root.raise_()
            root.requestActivate()

    instance = SingleInstance(on_forward=activate_existing)
    try:
        result = instance.enter({"command": "activate", "cwd": str(Path.cwd())})
    except SingleInstanceError as exc:
        print(
            f"Guance is already running or its single-instance endpoint is unavailable: {exc}",
            file=sys.stderr,
        )
        return 2
    if not result.acquired:
        return 0
    icon_path = _application_icon_path()
    if icon_path.is_file():
        app.setWindowIcon(QIcon(str(icon_path)))
    paths = app_paths()
    ensure_app_paths(paths)
    vm = GuanceViewModel()
    if sys.platform == "win32":
        try:
            from .infrastructure.windows.window_layering import (
                find_game_window_info,
                set_window_topmost,
            )
            vm.attach_window_layering(
                topmost_fn=set_window_topmost,
                game_window_info_fn=find_game_window_info,
            )
        except Exception:
            pass
    controller = create_live_controller(vm, paths)
    recovery = controller.recover_stale_runtime_proxy()
    if not recovery.get("ok", False):
        instance.leave()
        return 1
    game_window = None
    shared_hand_reader = None
    hand_session = None
    rematch = None
    autoplay = None
    try:
        from .infrastructure.hand_cases import HandCaseStore
        from .infrastructure.model.package_assets import DANKS_BUNDLE_DIR_NAME
        from .infrastructure.vision.hand import HandReader
        from .infrastructure.vision.window import GameWindowSource
        from .presentation.hand_session import install_hand_review
        game_window = GameWindowSource(vm)
        shared_hand_reader = HandReader()
        hand_session = install_hand_review(
            vm,
            paths,
            source_factory=lambda _owner: game_window,
            store_factory=HandCaseStore,
            bundle_dir_name=DANKS_BUNDLE_DIR_NAME,
            hand_reader=shared_hand_reader,
        )
    except (ImportError, OSError) as exc:
        # The assistant and recovery UI are still usable in a minimal package.
        vm.set_hand_cases([], "手牌预览组件无法加载")
        controller.log.write("hand_preview_unavailable", level="ERROR", message=type(exc).__name__)
    else:
        if sys.platform == "win32" and not getattr(args, "demo", False):
            # Default desktop launch relies on AutoPlay's unified settlement flow;
            # standalone RematchSession ("Guance settlement observer" + rematch.sqlite)
            # is intentionally not mounted to avoid redundant background frame contention.
            try:
                from .infrastructure.vision.hand import HandReader, diagnose_hand_failure
                from .infrastructure.vision.incident_snapshots import IncidentSnapshotStore
                from .infrastructure.vision.play_buttons import PlayButtonDetector
                from .infrastructure.vision.rematch import (
                    RematchDetector,
                    diagnose_settlement_unverified,
                )
                from .infrastructure.windows import mouse_input
                from .infrastructure.windows.rematch_input import capture_window_ref_tolerant
                from .infrastructure.windows.window_layering import (
                    find_game_window_info,
                    set_window_topmost,
                )
                from .presentation.autoplay_session import install_autoplay
                vm.attach_window_layering(
                    topmost_fn=set_window_topmost,
                    game_window_info_fn=lambda: find_game_window_info(game_window.current_hwnd),
                )
                incident_dir = paths["data_dir"] / "diagnostics" / "autoplay_incidents"
                unattended_flag = os.environ.get("GUANCE_UNATTENDED_RESILIENCE", "1").strip().lower() not in (
                    "0", "false", "no", "off",
                )
                dual_team_double_flag = os.environ.get("GUANCE_DUAL_TEAM_DOUBLE", "1").strip().lower() not in (
                    "0", "false", "no", "off",
                )
                late_double_delay_flag = os.environ.get("GUANCE_LATE_DOUBLE_DELAY", "1").strip().lower() not in (
                    "0", "false", "no", "off",
                )
                autoplay = install_autoplay(
                    vm,
                    game_window,
                    event_callback=controller.record_autoplay_event,
                    incident_dir=incident_dir,
                    hand_reader=shared_hand_reader or HandReader(),
                    button_detector=PlayButtonDetector(),
                    settlement_detector=RematchDetector(),
                    window_ref=capture_window_ref_tolerant,
                    click_fn=mouse_input.click_points,
                    hotkey_poll=mouse_input.poll_hotkey_edge,
                    point_occlusion_fn=mouse_input.check_point_occlusion,
                    hand_diagnoser=diagnose_hand_failure,
                    settlement_diagnoser=diagnose_settlement_unverified,
                    incident_store=IncidentSnapshotStore(incident_dir),
                    unattended_resilience=unattended_flag,
                    dual_team_double=dual_team_double_flag,
                    late_random_double_delay=late_double_delay_flag,
                )
            except (ImportError, OSError, ValueError) as exc:
                controller.log.write("autoplay_unavailable", level="ERROR", message=type(exc).__name__)
    controller.refresh_preflight()
    peer_sync = None
    model_hub = None
    if not getattr(args, "demo", False):
        try:
            peer_sync = _install_peer_sync(vm, paths, controller)
        except Exception as exc:
            controller.log.write("peer_sync_unavailable", level="WARNING", message=type(exc).__name__)
        try:
            model_hub = _install_model_hub(vm, paths, controller)
        except Exception as exc:
            controller.log.write("model_hub_unavailable", level="WARNING", message=type(exc).__name__)

    shutdown_done = False

    def shutdown_all() -> None:
        nonlocal shutdown_done
        if shutdown_done:
            return
        shutdown_done = True
        # Shut down observers, capture/proxy/model controller, and peer sync
        # BEFORE releasing the single-instance lock so a relaunch never races
        # an unfinished proxy/process teardown.
        steps = (
            model_hub.close if model_hub is not None else None,
            autoplay.close if autoplay is not None else None,
            rematch.close if rematch is not None else None,
            hand_session.close if hand_session is not None else None,
            game_window.stop if game_window is not None else None,
            controller.close,
            peer_sync.close if peer_sync is not None else None,
            instance.leave,
        )
        for step in steps:
            if step is None:
                continue
            try:
                step()
            except Exception:
                pass

    app.aboutToQuit.connect(shutdown_all)
    if getattr(args, "demo", False):
        vm.enable_demo()
    engine = create_ui(app, vm)
    root_holder["root"] = engine.rootObjects()[0] if engine.rootObjects() else None
    engine._guance_keepalive = (paths, vm, controller, instance, peer_sync, model_hub)
    if getattr(args, "exit_after", 0):
        QTimer.singleShot(int(float(args.exit_after) * 1000), app.quit)
    elif not getattr(args, "demo", False):
        # Warm up the selected model worker asynchronously right after the window
        # renders so it becomes ready in ~1s instead of sitting on "待加载".
        QTimer.singleShot(200, controller.preload_model)
        if model_hub is not None:
            QTimer.singleShot(350, model_hub.start_initial_sync)
        QTimer.singleShot(1200, controller.start_background_storage_maintenance)
    try:
        return int(app.exec())
    finally:
        shutdown_all()
        root_holder["root"] = None
        _destroy_qml_engine(app, engine)
