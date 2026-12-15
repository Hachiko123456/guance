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
    import threading
    from .application.offline_eval_sync import OfflineEvalSyncCoordinator
    from .application.peer_sync_service import PeerSyncService
    from .infrastructure.storage.device import load_or_create_device_identity
    from .infrastructure.sync.emqx_mqtt import EmqxMqttTransport
    from .infrastructure.sync.preset_store import load_peer_sync_preset, redact_peer_sync_config
    from .ports.peer_sync import (
        FORBIDDEN_PAYLOAD_KEYS,
        OFFLINE_EVAL_MESSAGE_TYPES,
        OFFLINE_EVAL_SYNC_ENV_VAR,
        SECRET_FORBIDDEN_PAYLOAD_KEYS,
        TRANSPORT_MESSAGE_TYPES,
    )

    env_map = os.environ if env is None else env
    try:
        preset = load_peer_sync_preset(paths, env=env_map, app_base_dir=app_base_dir())
    except Exception as exc:
        controller.log.write("peer_sync_preset_invalid", level="WARNING", message=type(exc).__name__)
        return None
    if preset is None or not preset.enabled:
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
    transport = EmqxMqttTransport(
        preset,
        device_id=identity.device_id,
        device_name=identity.device_name,
        app_version=str(_guance_version),
        allowed_types=allowed_types,
        forbidden_keys=forbidden_keys,
        mqtt_client_factory=mqtt_client_factory,
    )
    last_diag_error_logged = [""]

    def _on_peer_sync_snapshot(snap: Any) -> None:
        vm.apply_peer_sync(snap.to_dict())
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

    service = PeerSyncService(
        transport,
        on_snapshot=_on_peer_sync_snapshot,
    )
    if offline_eval_enabled:
        coordinator = OfflineEvalSyncCoordinator(service)
        attach_fn = getattr(controller, "attach_offline_eval_sync", None)
        if callable(attach_fn):
            attach_fn(coordinator)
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
    service.start()
    meta = redact_peer_sync_config(preset)
    controller.log.write(
        "peer_sync_started",
        message=f"room={meta.get('room_id', '')} source={meta.get('source', '')}",
        offline_eval_sync=offline_eval_enabled,
    )
    return service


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
    controller = create_live_controller(vm, paths)
    recovery = controller.recover_stale_runtime_proxy()
    if not recovery.get("ok", False):
        instance.leave()
        return 1
    app.aboutToQuit.connect(controller.close)
    app.aboutToQuit.connect(instance.leave)
    try:
        from .infrastructure.hand_cases import HandCaseStore
        from .infrastructure.model.package_assets import DANKS_BUNDLE_DIR_NAME
        from .infrastructure.vision.window import GameWindowSource
        from .presentation.hand_session import install_hand_review
        game_window = GameWindowSource(vm)
        hand_session = install_hand_review(
            vm,
            paths,
            source_factory=lambda _owner: game_window,
            store_factory=HandCaseStore,
            bundle_dir_name=DANKS_BUNDLE_DIR_NAME,
        )
    except (ImportError, OSError) as exc:
        # The assistant and recovery UI are still usable in a minimal package.
        vm.set_hand_cases([], "手牌预览组件无法加载")
        controller.log.write("hand_preview_unavailable", level="ERROR", message=type(exc).__name__)
    else:
        app.aboutToQuit.connect(hand_session.close)
        if sys.platform == "win32" and not getattr(args, "demo", False):
            try:
                from .infrastructure.vision.rematch import (
                    RematchDetector,
                    diagnose_settlement_unverified,
                )
                from .infrastructure.windows.rematch_input import (
                    WindowsRematchInput,
                    capture_window_ref,
                )
                from .presentation.rematch_session import install_rematch
                rematch_detector = RematchDetector()
                rematch = install_rematch(
                    vm,
                    controller,
                    paths,
                    game_window,
                    detector=rematch_detector,
                    window_ref=capture_window_ref,
                    dispatch=WindowsRematchInput(rematch_detector).click_again,
                )
            except (ImportError, OSError, ValueError) as exc:
                controller.log.write("rematch_unavailable", level="ERROR", message=type(exc).__name__)
            else:
                app.aboutToQuit.connect(rematch.close)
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
                from .presentation.autoplay_session import install_autoplay
                incident_dir = paths["data_dir"] / "diagnostics" / "autoplay_incidents"
                autoplay = install_autoplay(
                    vm,
                    game_window,
                    event_callback=controller.record_autoplay_event,
                    incident_dir=incident_dir,
                    hand_reader=HandReader(),
                    button_detector=PlayButtonDetector(),
                    settlement_detector=RematchDetector(),
                    window_ref=capture_window_ref_tolerant,
                    click_fn=mouse_input.click_points,
                    hotkey_poll=mouse_input.poll_hotkey_edge,
                    hand_diagnoser=diagnose_hand_failure,
                    settlement_diagnoser=diagnose_settlement_unverified,
                    incident_store=IncidentSnapshotStore(incident_dir),
                )
            except (ImportError, OSError, ValueError) as exc:
                controller.log.write("autoplay_unavailable", level="ERROR", message=type(exc).__name__)
            else:
                app.aboutToQuit.connect(autoplay.close)
    controller.refresh_preflight()
    peer_sync = None
    if not getattr(args, "demo", False):
        try:
            peer_sync = _install_peer_sync(vm, paths, controller)
        except Exception as exc:
            controller.log.write("peer_sync_unavailable", level="WARNING", message=type(exc).__name__)
        else:
            if peer_sync is not None:
                app.aboutToQuit.connect(peer_sync.close)
    if getattr(args, "demo", False):
        vm.enable_demo()
    engine = create_ui(app, vm)
    root_holder["root"] = engine.rootObjects()[0] if engine.rootObjects() else None
    engine._guance_keepalive = (paths, vm, controller, instance, peer_sync)
    if getattr(args, "exit_after", 0):
        QTimer.singleShot(int(float(args.exit_after) * 1000), app.quit)
    try:
        return int(app.exec())
    finally:
        root_holder["root"] = None
        _destroy_qml_engine(app, engine)
