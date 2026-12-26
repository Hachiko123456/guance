"""Qt view model. Emits intentions; never performs capture or platform operations.

All controller entry points can be called from background threads. Records are
copied and delivered to the object's Qt thread before notifying bindings.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime
from typing import Any

from PySide6.QtCore import QObject, QPoint, QRect, Property, QThread, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QGuiApplication, QWindow

from .formatting import display_card, hand_display_order, kind_name, public_play_display_order, safe_text, seat_name
from .presenters import (
    DEVICE_REASON_LABELS,
    build_card_counter,
    build_hand_history,
    build_lead_action_summary,
    build_table_rows,
    device_summary,
    display_claims,
    display_rank,
    format_advice_candidates,
    localize_certificate_summary,
    localize_error,
    project_card_counter_excluding_partner,
    project_model_metadata,
)

_PHASES = {
    "idle": ("尚未启动", "点击“开始使用”后，掼策才会等待大掼蛋连接。", "neutral"),
    "preparing": ("正在准备", "正在检查本机组件，请稍候。", "info"),
    "starting": ("正在启动", "网络准备完成后，请关闭当前大掼蛋小程序，重新打开大掼蛋，再进入实际牌桌。", "info"),
    "waiting": ("等待游戏连接", "采集已启动，等待进入实际牌桌。", "info"),
    "connected": ("已连接，等待对局", "已捕获牌桌连接，等待发牌。", "success"),
    "confirming_seat": ("已收到牌局", "已收到牌局，待首次实际出牌确认座位；确认前不推荐。", "info"),
    "waiting_start": ("已收到牌局", "已收到手牌，等待首手实际出牌确认座位；确认前不推荐。", "info"),
    "ready": ("对局已同步", "只显示建议，实际出牌仍由你决定。", "success"),
    "thinking": ("正在计算", "正在根据当前公开局面计算推荐。", "info"),
    "stopping": ("正在停止", "正在恢复之前的网络设置。", "info"),
    "stopped": ("助手已停止", "可再次启动，等待新的对局。", "neutral"),
    "game_paused": ("本局同步异常", "本局同步异常，已跳过本局，等待下一局发牌自动恢复。", "warning"),
    "error": ("需要处理", "请查看诊断中的具体原因，修复后再试。", "danger"),
    "ended": ("本局已结束", "等待下一局，旧推荐已清除。", "neutral"),
    "settled": ("本局已结算", "等待下一局，旧推荐已清除。", "neutral"),
}


class GuanceViewModel(QObject):
    """Small presentation state with bounded diagnostics and no external I/O."""

    startRequested = Signal()
    stopRequested = Signal()
    stopNowRequested = Signal()
    authorizeRequested = Signal(bool)
    repairRequested = Signal()
    removeCertificateRequested = Signal(bool)
    modelImportRequested = Signal(str)
    catalogModelRequested = Signal(str)
    catalogRefreshRequested = Signal()
    openCatalogDirectoryRequested = Signal()
    exportDiagnosticsRequested = Signal()
    markHandCaseRequested = Signal()
    handCaseMarked = Signal(str)
    exportHandCaseRequested = Signal(str)
    refreshHandCasesRequested = Signal()
    describeHandCaseRequested = Signal(str)
    importHandCaseRequested = Signal(str)
    recomputeHandCasesRequested = Signal()
    cancelHandBatchRequested = Signal()
    handCaseSelectionChanged = Signal()
    handCaseSummaryChanged = Signal()
    handCasesChanged = Signal()
    handCaseListLoaded = Signal()
    handBatchChanged = Signal()
    handReviewEvent = Signal(object)
    handCaseStateChanged = Signal()
    liveHandChanged = Signal()
    rematchChanged = Signal()
    autoplayChanged = Signal()
    openDiagnosticsDirectoryRequested = Signal()
    openCaptureDirectoryRequested = Signal()
    openAutoplayIncidentsRequested = Signal()
    demoRequested = Signal()
    debugCaptureRequested = Signal(bool)
    debugCaptureChanged = Signal()
    floatingChanged = Signal(bool)
    pageChanged = Signal()
    themeChanged = Signal()
    themeSaveRequested = Signal(str)
    floatingVisibleChanged = Signal()
    statusChanged = Signal()
    observationChanged = Signal()
    tableChanged = Signal()
    handChanged = Signal()
    counterChanged = Signal()
    counterExcludePartnerChanged = Signal()
    counterExcludePartnerSaveRequested = Signal(bool)
    adviceChanged = Signal()
    logsChanged = Signal()
    diagnosticsChanged = Signal()
    floatingLayoutChanged = Signal()
    floatingLayoutSaveRequested = Signal(dict)
    mainLayoutChanged = Signal()
    mainLayoutSaveRequested = Signal(dict)
    splitLayoutChanged = Signal()
    splitLayoutSaveRequested = Signal(str)
    alwaysOnTopChanged = Signal()
    alwaysOnTopSaveRequested = Signal(bool)
    windowSnapFeedbackChanged = Signal()
    partnerHandChanged = Signal()
    screenWorkAreaChanged = Signal()
    confirmSeatRequested = Signal(str)
    visualTurnSeatConfirmRequested = Signal(str, int, bool)
    catalogChanged = Signal()
    winStatsChanged = Signal()
    winStatsResetSessionRequested = Signal()
    winStatsClearAllRequested = Signal()
    winStatsExportRequested = Signal()
    winStatsRoomFilterRequested = Signal(str)
    winStatsDeviceFilterRequested = Signal(str)
    dataExportRequested = Signal(bool)
    dataExportOptionsRequested = Signal(bool, bool, bool)
    dataImportRequested = Signal(list)
    deviceNameChangeRequested = Signal(str)
    openExportsDirRequested = Signal()
    dataTransferChanged = Signal()
    peerSyncChanged = Signal()
    peerSyncPingRequested = Signal()
    peerSyncRoomRequested = Signal(str)
    modelHubChanged = Signal()
    modelHubSyncRequested = Signal()
    bladeHealthChanged = Signal()
    storageSummaryChanged = Signal()
    storageRefreshRequested = Signal()
    storageCleanTempRequested = Signal()
    storagePruneModelsRequested = Signal()
    _incoming = Signal(str, object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._page = "assistant"
        self._split_layout = "side"
        self._always_on_top = False
        self._window_snap_feedback = ""
        self._topmost_fn: Any | None = None
        self._game_window_info_fn: Any | None = None
        self._theme = "dark"
        self._autoplay_incident_directory = ""
        self._floating = False
        self._demo = False
        self._debug_capture_enabled = False
        self._phase = "idle"
        self._status_title, self._status_detail, self._status_tone = _PHASES["idle"]
        self._network_mode = "自动检测"
        self._certificate_state = "unknown"
        self._certificate_summary = "首次使用需要你确认授权"
        self._certificate_fingerprint = ""
        self._model_state = "pending"
        self._model_summary = "尚未加载模型"
        self._catalog_entries: list[dict[str, Any]] = []
        self._catalog_options: list[dict[str, Any]] = []
        self._catalog_problems: list[dict[str, Any]] = []
        self._active_model_id = ""
        self._active_model_summary = ""
        self._catalog_directory = ""
        self._latest_catalog_model_id = ""
        self._model_metadata: dict[str, Any] = {
            "status": "pending", "provider": "", "backend": "", "runtime": "",
            "runtime_version": "", "model_version": "", "capabilities": {},
            "fingerprint": "", "bundle_fingerprint": "", "deployment_fingerprint": "",
            "score_kind": "", "classification": "", "formal_evaluation_status": "",
            "champion_status": "", "experimental": False, "production_ready": False,
            "strength_claim": False, "public_self_supported": False,
        }
        self._running = False
        self._stop_after_game = False
        self._connected = False
        self._busy = False
        self._observation: dict[str, Any] = {}
        self._table: dict[str, Any] = {}
        self._table_hand: list[dict[str, Any]] = []
        self._table_rows: list[dict[str, Any]] = []
        self._table_counter: list[dict[str, Any]] = []
        self._table_unseen_total = 0
        self._counter_exclude_partner = False
        self._table_counter_excluding_partner = False
        self._table_seat_confirmed = False
        self._table_multiplier_evidence: dict[str, Any] = {}
        self._hand_history_items: list[dict[str, Any]] = []
        self._lead_action_summary = ""
        self._hand: list[dict[str, Any]] = []
        self._remaining: list[dict[str, Any]] = []
        self._recent_plays: list[dict[str, Any]] = []
        self._candidates: list[dict[str, Any]] = []
        self._advice_state = "empty"
        self._advice_message = "进入牌桌后，推荐会显示在这里。"
        self._elapsed_ms = 0.0
        self._logs: list[dict[str, str]] = []
        self._diagnostics: list[dict[str, str]] = []
        self._live_hand: QObject | None = None
        self._rematch: QObject | None = None
        self._autoplay: QObject | None = None
        self._hand_source: dict | None = None
        self._hand_source_cache: tuple[dict, Any, Any, Any, bool] | None = None
        self._hand_cases: list[dict] = []
        self._hand_case_feedback = ""
        self._hand_case_id = ""
        self._hand_summary: dict = {}
        self._batch_busy = False
        self._batch_result: dict = {}
        self._last_error = ""
        self._error_context: dict[str, str] = {}
        self._win_stats: dict[str, Any] = {
            "session": {"games": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "win_rate_text": "—",
                        "grade_sum": 0, "grade_sum_text": "0", "mean_grade": 0.0, "mean_grade_text": "0.00",
                        "double_wins": 0, "single_wins": 0, "narrow_wins": 0,
                        "narrow_losses": 0, "single_losses": 0, "double_losses": 0,
                        "streak": 0, "streak_label": "—", "autoplay_games": 0},
            "total": {"games": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "win_rate_text": "—",
                      "grade_sum": 0, "grade_sum_text": "0", "mean_grade": 0.0, "mean_grade_text": "0.00",
                      "double_wins": 0, "single_wins": 0, "narrow_wins": 0,
                      "narrow_losses": 0, "single_losses": 0, "double_losses": 0,
                      "streak": 0, "streak_label": "—", "autoplay_games": 0},
            "current_model": {"games": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "win_rate_text": "—",
                              "grade_sum": 0, "grade_sum_text": "0", "mean_grade": 0.0, "mean_grade_text": "0.00",
                              "double_wins": 0, "single_wins": 0, "narrow_wins": 0,
                              "narrow_losses": 0, "single_losses": 0, "double_losses": 0,
                              "streak": 0, "streak_label": "—", "autoplay_games": 0},
            "current_model_id": "",
            "by_model": [],
            "by_level": [],
            "recent": [],
            "recent_matches": [],
            "trend": [],
            "mode_comparison": {
                "autoplay": {"games": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "win_rate_text": "—",
                             "grade_sum": 0, "grade_sum_text": "0", "mean_grade": 0.0, "mean_grade_text": "0.00"},
                "assisted": {"games": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "win_rate_text": "—",
                             "grade_sum": 0, "grade_sum_text": "0", "mean_grade": 0.0, "mean_grade_text": "0.00"},
            },
            "combo_distribution": [],
            "telemetry": {
                "decisions": 0, "deferred": 0, "p50_ms": 0.0, "p95_ms": 0.0,
                "summary_text": "", "top_pauses": [],
            },
            "session_games": 0,
            "total_games": 0,
            "last_result": "",
            "quick_summary": "战绩：等待首局结算",
        }
        self._win_stats_export_feedback = ""
        self._data_transfer: dict[str, Any] = {
            "available": False,
            "busy": False,
            "device_id": "",
            "short_id": "",
            "device_name": "",
            "local_matches": 0,
            "imported_matches": 0,
            "remote_devices": 0,
            "local_captures": 0,
            "imported_captures": 0,
            "local_replays": 0,
            "imported_replays": 0,
            "local_incidents": 0,
            "imported_incidents": 0,
            "local_hand_cases": 0,
            "imported_hand_cases": 0,
            "training_episodes": 0,
            "exports_dir": "",
            "last_export": None,
            "last_import": None,
            "feedback": "",
            "feedback_tone": "neutral",
        }
        self._peer_sync: dict[str, Any] = {
            "configured": False,
            "enabled": False,
            "state": "disabled",
            "self_device_id": "",
            "self_short_id": "",
            "self_device_name": "",
            "room_choice": "1",
            "room_label": "1房",
            "room_error": "",
            "room_id": "",
            "peer_device_id": "",
            "peer_short_id": "",
            "peer_device_name": "",
            "online_peer_count": 0,
            "active_peers": [],
            "last_rtt_ms": None,
            "last_error": "",
            "status_text": "未配置双机通道",
            "tone": "neutral",
        }
        self._model_hub: dict[str, Any] = {
            "configured": False,
            "enabled": False,
            "state": "unconfigured",
            "provider": "",
            "endpoint_display": "",
            "latest_model_id": "",
            "pending_switch_model_id": "",
            "status_text": "未配置云端模型源",
            "tone": "neutral",
            "progress": 0.0,
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "reused_bytes": 0,
            "last_error": "",
            "last_checked_at": "",
            "auto_apply": True,
        }
        self._blade_health: dict[str, Any] = {
            "active": False,
            "severity": "ok",
            "slow_cpu_adapted": False,
            "hardware_label": "标准",
            "hardware_detail": "",
            "blade_triggers": 0,
            "blade_fuses": 0,
            "blade_overrides": 0,
            "urgent_fuses": 0,
            "recent10_fuses": 0,
            "recent10_total": 0,
            "recent3g_urgent_fuses": 0,
            "base_p50_ms": None,
            "last_turn_blade": False,
            "last_turn_blade_name": "",
            "last_turn_fused": False,
            "last_turn_blade_text": "",
            "last_fuse_summary": "",
            "badge_text": "标准 · — · 熔断0/0",
            "tooltip": "",
            "banner_visible": False,
            "banner_text": "",
            "auto_stop_requested": False,
            "auto_stop_applied": False,
            "alert_seq": 0,
        }
        self._storage_summary: dict[str, Any] = {
            "available": False,
            "busy": False,
            "total_bytes": 0,
            "total_text": "—",
            "protected_bytes": 0,
            "protected_text": "—",
            "kept_models_bytes": 0,
            "kept_models_text": "—",
            "kept_models": [],
            "kept_models_label": "当前 + 至少 1 套最新备用",
            "reclaimable_temp_bytes": 0,
            "reclaimable_temp_text": "0 B",
            "reclaimable_models_bytes": 0,
            "reclaimable_models_text": "0 B",
            "reclaimable_total_bytes": 0,
            "reclaimable_total_text": "0 B",
            "retired_models": [],
            "retired_models_count": 0,
            "temp_breakdown": {},
            "feedback": "",
            "feedback_tone": "neutral",
        }
        # Ephemeral in-memory partner hand for opt-in E2EE dual evaluation ONLY.
        # Never serialized to diagnostics, SQLite, hand_cases, or replays.
        self._partner_hand: list[dict[str, Any]] = []
        self._partner_raw_codes: tuple[int, ...] = ()
        self._partner_hand_meta: dict[str, Any] = {
            "visible": False,
            "synced": False,
            "count": 0,
            "status": "idle",
            "status_text": "",
            "seat_label": "对家",
        }
        self._terminal_game_key: tuple[Any, Any, Any] | None = None
        self._floating_layout: dict[str, Any] = {
            "saved": False, "mode": "right", "sizeMode": "fit",
            "x": 0, "y": 0, "width": 560, "height": 460,
        }
        self._main_layout: dict[str, Any] = {
            "saved": False, "sizeMode": "fit",
            "x": 0, "y": 0, "width": 460, "height": 340,
        }
        self._incoming.connect(self._receive, Qt.ConnectionType.QueuedConnection)
        app = QGuiApplication.instance()
        if app is not None:
            for screen in app.screens():
                self._watch_screen(screen)
            app.screenAdded.connect(self._watch_screen)
            app.screenRemoved.connect(self.screenWorkAreaChanged)

    # Properties are read-only unless user preferences are explicitly settable.
    page = Property(str, lambda s: s._page, notify=pageChanged)
    themeMode = Property(str, lambda s: s._theme, notify=themeChanged)
    floatingVisible = Property(bool, lambda s: s._floating, notify=floatingVisibleChanged)
    demoMode = Property(bool, lambda s: s._demo, notify=statusChanged)
    debugCaptureEnabled = Property(bool, lambda s: s._debug_capture_enabled, notify=debugCaptureChanged)
    phase = Property(str, lambda s: s._phase, notify=statusChanged)
    statusTitle = Property(str, lambda s: s._status_title, notify=statusChanged)
    statusDetail = Property(str, lambda s: s._status_detail, notify=statusChanged)
    statusTone = Property(str, lambda s: s._status_tone, notify=statusChanged)
    networkMode = Property(str, lambda s: s._network_mode, notify=statusChanged)
    certificateState = Property(str, lambda s: s._certificate_state, notify=statusChanged)
    certificateSummary = Property(str, lambda s: s._certificate_summary, notify=statusChanged)
    certificateFingerprint = Property(str, lambda s: s._certificate_fingerprint, notify=statusChanged)
    modelState = Property(str, lambda s: s._model_state, notify=statusChanged)
    modelSummary = Property(str, lambda s: s._model_summary, notify=statusChanged)
    modelMetadata = Property(dict, lambda s: deepcopy(s._model_metadata), notify=statusChanged)
    catalogEntries = Property(list, lambda s: deepcopy(s._catalog_entries), notify=catalogChanged)
    catalogOptions = Property(list, lambda s: deepcopy(s._catalog_options), notify=catalogChanged)
    catalogProblems = Property(list, lambda s: deepcopy(s._catalog_problems), notify=catalogChanged)
    activeModelId = Property(str, lambda s: s._active_model_id, notify=catalogChanged)
    activeModelSummary = Property(str, lambda s: s._active_model_summary, notify=catalogChanged)
    catalogDirectory = Property(str, lambda s: s._catalog_directory, notify=catalogChanged)
    latestCatalogModelId = Property(str, lambda s: s._latest_catalog_model_id, notify=catalogChanged)
    connected = Property(bool, lambda s: s._connected, notify=statusChanged)
    running = Property(bool, lambda s: s._running, notify=statusChanged)
    stopAfterGame = Property(bool, lambda s: s._stop_after_game, notify=statusChanged)
    busy = Property(bool, lambda s: s._busy, notify=statusChanged)
    level = Property(int, lambda s: int(s._observation.get("level", 0)), notify=observationChanged)
    mySeat = Property(int, lambda s: int(s._observation.get("my_seat", -1)), notify=observationChanged)
    currentSeat = Property(int, lambda s: int(s._observation.get("current_seat", -1)), notify=observationChanged)
    myTurn = Property(bool, lambda s: s._is_my_turn(), notify=tableChanged)
    turnLabel = Property(str, lambda s: s._turn_label(), notify=tableChanged)
    trick = Property(int, lambda s: int(s._observation.get("trick", 0)), notify=observationChanged)
    handCards = Property(list, lambda s: s._hand, notify=observationChanged)
    remainingCards = Property(list, lambda s: s._remaining, notify=observationChanged)
    recentPlays = Property(list, lambda s: s._recent_plays, notify=observationChanged)
    observationAvailable = Property(bool, lambda s: bool(s._observation), notify=observationChanged)
    tableAvailable = Property(bool, lambda s: bool(s._table), notify=tableChanged)
    seatConfirmed = Property(bool, lambda s: s._seat_confirmed(), notify=tableChanged)
    tableLevel = Property(int, lambda s: int(s._table.get("level", 0)), notify=tableChanged)
    tableMySeat = Property(int, lambda s: int(s._table.get("my_seat", -1)), notify=tableChanged)
    tableFirstSeat = Property(int, lambda s: int(s._table.get("first_seat", -1)), notify=tableChanged)
    tableCurrentSeat = Property(int, lambda s: int(s._table.get("current_seat", -1)), notify=tableChanged)
    tableTrick = Property(int, lambda s: int(s._table.get("trick", 0)), notify=tableChanged)
    tableHandCards = Property(list, lambda s: s._table_hand, notify=tableChanged)
    tableSeatRows = Property(list, lambda s: s._table_rows, notify=tableChanged)
    cardCounter = Property(list, lambda s: s._table_counter, notify=counterChanged)
    counterUnseenTotal = Property(int, lambda s: int(s._table_unseen_total), notify=counterChanged)
    counterPublicRemainingTotal = Property(int, lambda s: int(s._table_unseen_total), notify=counterChanged)
    counterExcludePartner = Property(bool, lambda s: s._counter_exclude_partner, notify=counterExcludePartnerChanged)
    counterExcludingPartnerActive = Property(bool, lambda s: s._table_counter_excluding_partner, notify=counterChanged)
    multiplierEvidence = Property(dict, lambda s: deepcopy(s._table_multiplier_evidence), notify=tableChanged)
    multiplierSummary = Property(str, lambda s: s._multiplier_summary(), notify=tableChanged)
    statusLabel = Property(str, lambda s: s._status_label(), notify=statusChanged)
    floatingLayout = Property(dict, lambda s: deepcopy(s._floating_layout), notify=floatingLayoutChanged)
    mainLayout = Property(dict, lambda s: deepcopy(s._main_layout), notify=mainLayoutChanged)
    splitLayout = Property(str, lambda s: s._split_layout, notify=splitLayoutChanged)
    alwaysOnTop = Property(bool, lambda s: s._always_on_top, notify=alwaysOnTopChanged)
    windowSnapFeedback = Property(str, lambda s: s._window_snap_feedback, notify=windowSnapFeedbackChanged)
    partnerHandCards = Property(list, lambda s: list(s._partner_hand), notify=partnerHandChanged)
    partnerHandMeta = Property("QVariantMap", lambda s: dict(s._partner_hand_meta), notify=partnerHandChanged)
    seatOrderLabel = Property(str, lambda s: s._seat_order_label(), notify=tableChanged)
    boardAvailable = Property(bool, lambda s: bool(s._table) or bool(s._observation), notify=tableChanged)
    displayLevel = Property(int, lambda s: int(s._table.get("level", s._observation.get("level", 0))), notify=tableChanged)
    displayHandCards = Property(list, lambda s: s._table_hand if s._table else s._hand, notify=handChanged)
    displaySeatRows = Property(list, lambda s: s._table_rows if s._table else s._recent_plays, notify=tableChanged)
    leadActionSummary = Property(str, lambda s: s._lead_action_summary, notify=tableChanged)
    handHistoryItems = Property(list, lambda s: s._hand_history_items, notify=tableChanged)
    autoplayIncidentDirectory = Property(str, lambda s: s._autoplay_incident_directory, notify=diagnosticsChanged)
    adviceVisible = Property(bool, lambda s: s._advice_is_visible(), notify=adviceChanged)
    adviceState = Property(str, lambda s: s._advice_state, notify=adviceChanged)
    adviceSubtitle = Property(str, lambda s: s._advice_message, notify=adviceChanged)
    adviceCandidates = Property(list, lambda s: s._candidates, notify=adviceChanged)
    adviceElapsedMs = Property(float, lambda s: s._elapsed_ms, notify=adviceChanged)
    logs = Property(list, lambda s: s._logs, notify=logsChanged)
    diagnostics = Property(list, lambda s: s._diagnostics, notify=diagnosticsChanged)
    liveHand = Property(QObject, lambda s: s._live_hand, notify=liveHandChanged)
    rematch = Property(QObject, lambda s: s._rematch, notify=rematchChanged)
    autoplay = Property(QObject, lambda s: s._autoplay, notify=autoplayChanged)
    handCases = Property(list, lambda s: s._hand_cases, notify=handCasesChanged)
    handCaseFeedback = Property(str, lambda s: s._hand_case_feedback, notify=handCaseStateChanged)
    handCaseId = Property(str, lambda s: s._hand_case_id, notify=handCaseSelectionChanged)
    handCaseSummary = Property("QVariantMap", lambda s: s._hand_summary, notify=handCaseSummaryChanged)
    handBatchBusy = Property(bool, lambda s: s._batch_busy, notify=handBatchChanged)
    handBatchResult = Property("QVariantMap", lambda s: s._batch_result, notify=handBatchChanged)
    winStats = Property("QVariantMap", lambda s: deepcopy(s._win_stats), notify=winStatsChanged)
    winStatsSummary = Property(str, lambda s: str(s._win_stats.get("quick_summary", "")), notify=winStatsChanged)
    winStatsExportFeedback = Property(str, lambda s: s._win_stats_export_feedback, notify=winStatsChanged)
    dataTransfer = Property("QVariantMap", lambda s: deepcopy(s._data_transfer), notify=dataTransferChanged)
    dataTransferBusy = Property(bool, lambda s: bool(s._data_transfer.get("busy", False)), notify=dataTransferChanged)
    dataTransferFeedback = Property(str, lambda s: str(s._data_transfer.get("feedback", "")), notify=dataTransferChanged)
    peerSync = Property("QVariantMap", lambda s: deepcopy(s._peer_sync), notify=peerSyncChanged)
    modelHub = Property("QVariantMap", lambda s: deepcopy(s._model_hub), notify=modelHubChanged)
    bladeHealth = Property("QVariantMap", lambda s: deepcopy(s._blade_health), notify=bladeHealthChanged)
    storageSummary = Property("QVariantMap", lambda s: deepcopy(s._storage_summary), notify=storageSummaryChanged)
    lastError = Property(str, lambda s: s._last_error, notify=diagnosticsChanged)

    def attach_live_hand(self, presenter: QObject | None) -> None:
        self._live_hand = presenter
        self.liveHandChanged.emit()

    def attach_rematch(self, presenter: QObject | None) -> None:
        self._rematch = presenter
        self.rematchChanged.emit()

    def attach_autoplay(self, presenter: QObject | None) -> None:
        self._autoplay = presenter
        self.autoplayChanged.emit()

    def attach_window_layering(
        self,
        *,
        topmost_fn: Any | None = None,
        game_window_info_fn: Any | None = None,
    ) -> None:
        """Inject platform-only window topmost & game-rect query callbacks."""
        self._topmost_fn = topmost_fn
        self._game_window_info_fn = game_window_info_fn

    def set_hand_cases(self, entries: list[dict], feedback: str | None = None,
                       preferred: str | None = None) -> None:
        if entries != self._hand_cases:
            self._hand_cases = entries
            self.handCasesChanged.emit()
        ids = [entry["id"] for entry in entries]
        selected = next((k for k in (preferred, self._hand_case_id) if k in ids), ids[0] if ids else "")
        if selected != self._hand_case_id:
            self.request_hand_case_summary(selected)
        if feedback is not None and feedback != self._hand_case_feedback:
            self._hand_case_feedback = feedback
            self.handCaseStateChanged.emit()

    def set_hand_summary(self, case_id: str, summary: dict) -> None:
        if case_id == self._hand_case_id and self._hand_summary != summary:
            self._hand_summary = summary
            self.handCaseSummaryChanged.emit()

    def set_batch_result(self, busy: bool, result: dict) -> None:
        self._batch_busy, self._batch_result = busy, result
        self.handBatchChanged.emit()

    @Slot(str)
    def request_hand_case_summary(self, case_id: str) -> None:
        if case_id and all(c["id"] != case_id for c in self._hand_cases):
            return
        if self._hand_case_id != case_id:
            self._hand_case_id = case_id
            self.set_hand_summary(case_id, {})
            self.handCaseSelectionChanged.emit()
        if case_id:
            self.describeHandCaseRequested.emit(case_id)

    @Slot(str)
    def request_import_hand_case(self, path: str) -> None:
        if path:
            url = QUrl(path)
            self.importHandCaseRequested.emit(url.toLocalFile() if url.isLocalFile() else path)

    @Slot()
    def request_recompute_hand_cases(self) -> None:
        self.recomputeHandCasesRequested.emit()

    @Slot()
    def request_cancel_hand_batch(self) -> None:
        self.cancelHandBatchRequested.emit()

    @Slot()
    def request_mark_hand_case(self) -> None:
        self.markHandCaseRequested.emit()

    @Slot(str)
    def request_export_hand_case(self, case_id: str) -> None:
        self.exportHandCaseRequested.emit(case_id)

    @Slot()
    def request_refresh_hand_cases(self) -> None:
        self.refreshHandCasesRequested.emit()

    def hand_turn(self) -> tuple[str, str, int] | None:
        if (self._demo or not self._running or not self._is_live_phase()
                or not self._observation or not self.myTurn or not self.seatConfirmed):
            return None
        key = self._key(self._observation)
        if self._observation.get("current_seat") != self._observation.get("my_seat"):
            return None
        if self._table and (self._key(self._table) != key
                            or self._table.get("current_seat") != self._table.get("my_seat")):
            return None
        if not (key[0] and key[1] and type(key[2]) is int):
            return None
        return key

    def hand_source(self) -> dict | None:
        return self._hand_source if self._advice_is_visible() else None

    def parse_hand_source(self, source: dict) -> tuple[Any, Any, Any]:
        """Return ``(view, result, declared_facts)`` cached by ``source`` dict identity."""
        cached = self._hand_source_cache
        if cached is not None and cached[0] is source:
            return cached[1], cached[2], cached[3]
        import guance.contracts as _contracts

        view = _contracts.CanonicalPublicGameView.from_dict(source["view"])
        result = _contracts.decode_canonical_advice(source["result"])
        raw_facts = source.get("declared_facts")
        facts = _contracts.DeclaredFacts.from_dict(raw_facts) if raw_facts is not None else None
        if source is self._hand_source:
            self._hand_source_cache = (source, view, result, facts, False)
        return view, result, facts

    def validate_hand_source(
        self,
        source: dict,
        view: Any,
        result: Any,
        declared_facts: Any = None,
    ) -> None:
        """Run ``validate_advice_for_view`` at most once per bound ``source`` dict object."""
        cached = self._hand_source_cache
        if cached is not None and cached[0] is source and cached[4]:
            return
        import guance.contracts as _contracts

        _contracts.validate_advice_for_view(view, result, declared_facts=declared_facts)
        if source is self._hand_source:
            self._hand_source_cache = (source, view, result, declared_facts, True)

    def matches_hand_view(self, view) -> bool:
        """Check the submitted public view against the latest authoritative display."""
        if self.hand_turn() != view.key:
            return False
        expected = sorted(view.hand)
        return all(record.get("level") == view.level and record.get("my_seat") == view.my_seat
                   and sorted(record.get("hand", ())) == expected
                   for record in (self._observation, self._table) if record)

    def autoplay_game_state(self) -> tuple[str, str, str, int]:
        """Return (session_id, game_id, phase, history_len) for auto-play lifecycle sync."""
        record = self._table or self._observation
        session_id = str(record.get("session_id", "") or "")
        game_id = str(record.get("game_id", "") or "")
        table_phase = str(record.get("phase", "") or "")
        if self._phase in {"ended", "settled"} and (
            self._terminal_game_key is None or self._terminal_game_key[:2] == (session_id, game_id)
        ):
            phase = self._phase
        else:
            phase = table_phase or self._phase
        history = record.get("history", ())
        history_len = len(history) if isinstance(history, (list, tuple)) else 0
        return session_id, game_id, phase, history_len

    def autoplay_seat_confirm_state(self) -> tuple[bool, int, bool, bool]:
        """Return (seat_confirmed, state_version, free_lead, current_seat_acted) for auto-play."""
        record = self._table or self._observation
        seat_confirmed = bool(self._seat_confirmed())
        state_version = int(record.get("state_version", 0) or 0)
        free_lead = bool(record.get("free_lead", False))
        current_seat = record.get("current_seat", -1)
        history = record.get("history", ())
        current_seat_acted = isinstance(history, (list, tuple)) and any(
            isinstance(item, Mapping) and item.get("player") == current_seat
            for item in history
        )
        return seat_confirmed, state_version, free_lead, current_seat_acted

    def autoplay_opening_context(self) -> tuple[tuple[int, ...], int, str]:
        """Return (hand_codes, level, exchange_status) for opening-double evaluation."""
        record = self._table or self._observation
        raw_hand = record.get("hand", ())
        hand: tuple[int, ...] = ()
        if isinstance(raw_hand, (list, tuple)):
            try:
                hand = tuple(int(c) for c in raw_hand)
            except (TypeError, ValueError):
                hand = ()
        try:
            level = int(record.get("level", 0) or 0)
        except (TypeError, ValueError):
            level = 0
        exchange_status = str(record.get("exchange_status", "none") or "none")
        return hand, level, exchange_status

    def autoplay_dual_double_context(self) -> tuple[tuple[int, ...], bool, bool]:
        """Return ephemeral (partner_hand_codes, opp_has_4x, both_opps_acted) for opening doubling.

        Strictly in-memory: partner codes come only from an active synced E2EE peer
        session and are never persisted or exported.
        """
        partner_hand: tuple[int, ...] = ()
        if (
            not self._demo
            and bool(self._partner_hand_meta.get("synced", False))
            and len(self._partner_raw_codes) == 27
        ):
            partner_hand = self._partner_raw_codes

        opp_has_4x = False
        both_opps_acted = False
        record = self._table or self._observation
        econ = record.get("table_economics") if isinstance(record, Mapping) else None
        if isinstance(econ, Mapping):
            raw_seat = record.get("my_seat", -1)
            try:
                my_seat = int(raw_seat)
            except (TypeError, ValueError):
                my_seat = -1

            opp_4x_seats = econ.get("opp_4x_seats")
            if isinstance(opp_4x_seats, (list, tuple)) and len(opp_4x_seats) > 0:
                opp_has_4x = True

            seat_mults = econ.get("seat_double_multipliers")
            if not opp_has_4x and isinstance(seat_mults, (list, tuple)) and len(seat_mults) == 4:
                if my_seat in range(4):
                    opp_seats = ((my_seat + 1) % 4, (my_seat + 3) % 4)
                    for s in opp_seats:
                        try:
                            if int(seat_mults[s]) >= 4:
                                opp_has_4x = True
                                break
                        except (TypeError, ValueError):
                            pass
                else:
                    # Before seat confirmation, our bots never click 4x, so any 4x on table is an opponent.
                    for m in seat_mults:
                        try:
                            if int(m) >= 4:
                                opp_has_4x = True
                                break
                        except (TypeError, ValueError):
                            pass

            timeline = econ.get("double_timeline")
            if isinstance(timeline, (list, tuple)) and timeline:
                acted_rel: set[str] = set()
                acted_seats: set[int] = set()
                for item in timeline:
                    if not isinstance(item, Mapping):
                        continue
                    rel = str(item.get("rel_seat") or "").strip().lower()
                    if rel:
                        acted_rel.add(rel)
                    raw_s = item.get("seat")
                    if isinstance(raw_s, int) and not isinstance(raw_s, bool) and raw_s in range(4):
                        acted_seats.add(raw_s)
                    if not opp_has_4x:
                        try:
                            mv = int(item.get("mult", 0) or 0)
                        except (TypeError, ValueError):
                            mv = 0
                        if mv >= 4:
                            if my_seat in range(4):
                                if rel in {"left", "right"} or (
                                    isinstance(raw_s, int)
                                    and raw_s in ((my_seat + 1) % 4, (my_seat + 3) % 4)
                                ):
                                    opp_has_4x = True
                            else:
                                opp_has_4x = True
                if my_seat in range(4):
                    opp_seat_set = {(my_seat + 1) % 4, (my_seat + 3) % 4}
                    both_opps_acted = (
                        {"left", "right"}.issubset(acted_rel)
                        or opp_seat_set.issubset(acted_seats)
                    )
                else:
                    # Fail-closed when my_seat is unconfirmed: we have not clicked yet, so >=3
                    # distinct seats acting implies partner + both opponents have acted.
                    both_opps_acted = len(acted_seats) >= 3

        return partner_hand, opp_has_4x, both_opps_acted

    def trace_hand_event(self, event: dict) -> None:
        self._dispatch("hand_event", event)

    @Slot(str)
    def set_split_layout(self, layout: str) -> None:
        if layout not in ("side", "stacked") or layout == self._split_layout:
            return
        self._split_layout = layout
        self.splitLayoutChanged.emit()
        self.splitLayoutSaveRequested.emit(layout)

    @Slot(bool)
    def restore_always_on_top(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag != self._always_on_top:
            self._always_on_top = flag
            self.alwaysOnTopChanged.emit()

    @Slot(bool)
    def set_always_on_top(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag == self._always_on_top:
            return
        self._always_on_top = flag
        self.alwaysOnTopChanged.emit()
        self.alwaysOnTopSaveRequested.emit(flag)

    @Slot(bool)
    def restore_counter_exclude_partner(self, enabled: bool) -> None:
        """Restore persisted duo card-counter display preference without emitting save."""
        flag = bool(enabled)
        if flag != self._counter_exclude_partner:
            self._counter_exclude_partner = flag
            self.counterExcludePartnerChanged.emit()
            self._recompute_card_counter()

    @Slot(bool)
    def set_counter_exclude_partner(self, enabled: bool) -> None:
        """Toggle display-only duo card counter (excludes synced teammate unplayed cards)."""
        flag = bool(enabled)
        if flag == self._counter_exclude_partner:
            return
        self._counter_exclude_partner = flag
        self.counterExcludePartnerChanged.emit()
        self._recompute_card_counter()
        self.counterExcludePartnerSaveRequested.emit(flag)

    @Slot(QObject, bool, result=bool)
    def apply_window_topmost(self, window: QObject | None, enabled: bool) -> bool:
        """Apply native HWND_TOPMOST/NOTOPMOST without recreating the Qt window."""
        if window is None or not hasattr(window, "winId"):
            return False
        try:
            hwnd = int(window.winId())
        except (TypeError, ValueError, RuntimeError):
            return False
        if hwnd <= 0:
            return False
        fn = self._topmost_fn
        if not callable(fn):
            return False
        try:
            return bool(fn(hwnd, bool(enabled)))
        except Exception:
            return False

    @Slot(QObject, result=dict)
    def compute_snap_beside_game(self, window: QObject | None = None) -> dict[str, Any]:
        """Compute zero-overlap logical bounds to dock ``window`` right beside Daguandan."""
        from guance.infrastructure.windows.window_layering import compute_non_overlapping_snap_rect

        def _fail(reason: str, message: str) -> dict[str, Any]:
            if message != self._window_snap_feedback:
                self._window_snap_feedback = message
                self.windowSnapFeedbackChanged.emit()
            return {"ok": False, "reason": reason, "message": message}

        query_fn = self._game_window_info_fn
        if not callable(query_fn):
            return _fail("unsupported", "当前平台不支持自动贴靠大掼蛋窗口")
        try:
            info = query_fn()
        except Exception:
            info = None
        if not isinstance(info, Mapping) or not isinstance(info.get("rect"), (tuple, list)):
            return _fail("game_window_not_found", "未检测到可见的大掼蛋窗口，请先打开大掼蛋（非最小化）")
        raw_rect = info["rect"]
        if len(raw_rect) != 4:
            return _fail("game_window_not_found", "未检测到有效的大掼蛋窗口区域")

        app = QGuiApplication.instance()
        qwin = window if isinstance(window, QWindow) else None
        gl_p, gt_p, gr_p, gb_p = (int(v) for v in raw_rect)
        mon_rect = info.get("monitor_rect")

        # Match the Qt screen hosting Daguandan so mixed-DPI multi-monitor mapping stays accurate.
        target_screen = None
        if app is not None and app.screens():
            if isinstance(mon_rect, (tuple, list)) and len(mon_rect) == 4:
                ml_p, mt_p, mr_p, mb_p = (int(v) for v in mon_rect)
                mon_w = max(1, mr_p - ml_p)
                mon_h = max(1, mb_p - mt_p)
                for candidate in app.screens():
                    dpr = max(0.5, float(candidate.devicePixelRatio() or 1.0))
                    sg = candidate.geometry()
                    if (
                        abs(round(sg.width() * dpr) - mon_w) <= 8
                        and abs(round(sg.height() * dpr) - mon_h) <= 8
                    ):
                        if len(app.screens()) == 1 or abs(sg.x() - ml_p) <= 8 or abs(round(sg.x() * dpr) - ml_p) <= 8:
                            target_screen = candidate
                            break
            if target_screen is None:
                target_screen = (qwin.screen() if qwin is not None else None) or app.primaryScreen()

        dpr = max(0.5, float(target_screen.devicePixelRatio() or 1.0)) if target_screen is not None else 1.0
        screen_geo = target_screen.geometry() if target_screen is not None else QRect(0, 0, 1920, 1080)
        avail_geo = target_screen.availableGeometry() if target_screen is not None else screen_geo
        if isinstance(mon_rect, (tuple, list)) and len(mon_rect) == 4:
            phys_ox, phys_oy = int(mon_rect[0]), int(mon_rect[1])
        else:
            phys_ox, phys_oy = round(screen_geo.x() * dpr), round(screen_geo.y() * dpr)

        game_logical = (
            int(screen_geo.x() + round((gl_p - phys_ox) / dpr)),
            int(screen_geo.y() + round((gt_p - phys_oy) / dpr)),
            int(screen_geo.x() + round((gr_p - phys_ox) / dpr)),
            int(screen_geo.y() + round((gb_p - phys_oy) / dpr)),
        )

        ml = mt = mr = mb = 0
        if qwin is not None:
            margins = qwin.frameMargins()
            ml, mt, mr, mb = int(margins.left()), int(margins.top()), int(margins.right()), int(margins.bottom())
        # Work in outer-frame coordinates so borders/titlebars also stay 100% non-overlapping.
        work_area = (
            int(avail_geo.x()),
            int(avail_geo.y()),
            max(1, int(avail_geo.width())),
            max(1, int(avail_geo.height())),
        )
        cur_w = int(qwin.width()) if qwin is not None and int(qwin.width()) > 0 else 540
        cur_h = int(qwin.height()) if qwin is not None and int(qwin.height()) > 0 else 720
        min_w = int(qwin.minimumWidth()) if qwin is not None and int(qwin.minimumWidth()) > 0 else 340
        min_h = int(qwin.minimumHeight()) if qwin is not None and int(qwin.minimumHeight()) > 0 else 220

        snapped = compute_non_overlapping_snap_rect(
            game_logical,
            work_area,
            desired_width=cur_w + ml + mr,
            desired_height=cur_h + mt + mb,
            min_width=min_w + ml + mr,
            min_height=min_h + mt + mb,
            gap=6,
        )
        if not snapped.get("ok"):
            return _fail(
                str(snapped.get("reason", "no_space")),
                str(snapped.get("message", "无法无遮挡贴靠大掼蛋窗口")),
            )

        client_x = int(snapped["x"]) + ml
        client_y = int(snapped["y"]) + mt
        client_w = max(min_w, int(snapped["width"]) - ml - mr)
        client_h = max(min_h, int(snapped["height"]) - mt - mb)
        msg = str(snapped.get("message", "已贴靠至大掼蛋旁"))
        if msg != self._window_snap_feedback:
            self._window_snap_feedback = msg
            self.windowSnapFeedbackChanged.emit()
        return {
            "ok": True,
            "side": str(snapped.get("side", "right")),
            "x": client_x,
            "y": client_y,
            "width": client_w,
            "height": client_h,
            "message": msg,
        }

    @Slot(str)
    def navigate(self, page: str) -> None:
        if page in {"assistant", "stats", "settings", "diagnostics"} and self._page != page:
            self._page = page
            self.pageChanged.emit()
            if page == "diagnostics" and not self._demo:
                self.storageRefreshRequested.emit()


    @Slot(bool)
    def set_debug_capture_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if self._debug_capture_enabled == enabled:
            return
        self._debug_capture_enabled = enabled
        self.debugCaptureChanged.emit()
        self.debugCaptureRequested.emit(enabled)


    @Slot(str)
    def set_theme(self, theme: str) -> None:
        if theme in {"system", "light", "dark"} and theme != self._theme:
            self._theme = theme
            self.themeChanged.emit()
            self.themeSaveRequested.emit(theme)

    def set_autoplay_incident_directory(self, path: str) -> None:
        value = safe_text(path, 320).strip()
        if value != self._autoplay_incident_directory:
            self._autoplay_incident_directory = value
            self.diagnosticsChanged.emit()

    @Slot(bool)
    def set_floating(self, visible: bool) -> None:
        if self._floating != visible:
            self._floating = visible
            self.floatingVisibleChanged.emit()
            self.floatingChanged.emit(visible)

    @Slot(str)
    def request_confirm_seat(self, relation: str) -> None:
        """Request a manual relative-seat confirmation from the session engine."""
        relation = str(relation).strip().lower()
        if relation not in {"self", "left", "partner", "right"}:
            return
        if not self._table or self._table_seat_confirmed:
            return
        self.confirmSeatRequested.emit(relation)

    @Slot(str, int, bool)
    def request_visual_turn_seat_confirm(
        self, game_id: str, state_version: int, free_lead: bool
    ) -> None:
        """Confirm own seat as current_seat from verified active-turn visual buttons."""
        if not self._table or self._table_seat_confirmed or not game_id:
            return
        self.visualTurnSeatConfirmRequested.emit(str(game_id), int(state_version), bool(free_lead))

    @Slot()
    def request_start(self) -> None:
        if not self._busy and not self._running and not self._demo:
            self.startRequested.emit()

    @Slot()
    def request_stop(self) -> None:
        if self._demo:
            self.exit_demo()
        elif not self._busy:
            self.stopRequested.emit()

    @Slot()
    def request_stop_immediately(self) -> None:
        if self._demo:
            self.exit_demo()
        elif not self._busy:
            self.stopNowRequested.emit()

    @Slot(bool)
    def request_authorize(self, consent: bool) -> None:
        # A button click alone is not enough: the checkbox must be explicit.
        if consent and not self._demo and not self._busy:
            self.authorizeRequested.emit(bool(consent))

    @Slot()
    def request_repair(self) -> None:
        if not self._demo and not self._busy:
            self.repairRequested.emit()

    @Slot(bool)
    def request_remove_certificate(self, consent: bool) -> None:
        if consent and not self._demo and not self._running and not self._busy:
            self.removeCertificateRequested.emit(bool(consent))

    @Slot(str)
    def request_model_import(self, path: str) -> None:
        if not self._demo and path and not self._running and not self._busy:
            url = QUrl(path)
            self.modelImportRequested.emit(url.toLocalFile() if url.isLocalFile() else path)

    @Slot(str)
    def request_catalog_model(self, model_id: str) -> None:
        value = model_id if isinstance(model_id, str) else ""
        if not self._demo and value.strip() and not self._running and not self._busy:
            self.catalogModelRequested.emit(value.strip())

    @Slot()
    def request_catalog_refresh(self) -> None:
        if not self._demo and not self._busy:
            self.catalogRefreshRequested.emit()

    @Slot()
    def request_open_catalog_directory(self) -> None:
        if not self._demo:
            self.openCatalogDirectoryRequested.emit()

    @Slot()
    def request_reset_session_win_stats(self) -> None:
        if not self._demo:
            self.winStatsResetSessionRequested.emit()

    @Slot()
    def request_clear_all_win_stats(self) -> None:
        if not self._demo:
            self.winStatsClearAllRequested.emit()

    @Slot()
    def request_export_win_stats(self) -> None:
        if not self._demo:
            self.winStatsExportRequested.emit()

    @Slot(str)
    def request_win_stats_room_filter(self, room_tag: str) -> None:
        if not self._demo:
            self.winStatsRoomFilterRequested.emit(str(room_tag or ""))

    @Slot(str)
    def request_win_stats_device_filter(self, device_key: str) -> None:
        if not self._demo:
            self.winStatsDeviceFilterRequested.emit(str(device_key or "local"))

    @Slot(bool)
    def request_data_export(self, incremental: bool = True) -> None:
        if not self._demo and not bool(self._data_transfer.get("busy", False)):
            inc = bool(incremental)
            self.dataExportRequested.emit(inc)
            self.dataExportOptionsRequested.emit(inc, False, False)

    @Slot(bool, bool, bool)
    def request_data_export_with_options(
        self,
        incremental: bool = True,
        include_incidents: bool = False,
        include_hand_cases: bool = False,
    ) -> None:
        if not self._demo and not bool(self._data_transfer.get("busy", False)):
            inc = bool(incremental)
            self.dataExportRequested.emit(inc)
            self.dataExportOptionsRequested.emit(
                inc, bool(include_incidents), bool(include_hand_cases)
            )

    @Slot(list)
    def request_data_import(self, paths: list) -> None:
        if self._demo or bool(self._data_transfer.get("busy", False)):
            return
        cleaned: list[str] = []
        for item in paths or []:
            text = item.toString() if hasattr(item, "toString") else str(item or "")
            text = text.strip()
            if not text:
                continue
            url = QUrl(text)
            cleaned.append(url.toLocalFile() if url.isLocalFile() else text)
        if cleaned:
            self.dataImportRequested.emit(cleaned)

    @Slot(str)
    def request_rename_device(self, name: str) -> None:
        if not self._demo and str(name or "").strip():
            self.deviceNameChangeRequested.emit(str(name).strip())

    @Slot()
    def request_open_exports_dir(self) -> None:
        self.openExportsDirRequested.emit()

    @Slot()
    def request_peer_sync_ping(self) -> None:
        if not self._demo and bool(self._peer_sync.get("configured", False)):
            self.peerSyncPingRequested.emit()

    @Slot(str)
    def request_peer_sync_room(self, room: str) -> None:
        if self._demo or not bool(self._peer_sync.get("configured", False)):
            return
        self.peerSyncRoomRequested.emit(str(room or "").strip())

    @Slot()
    def request_model_hub_sync(self) -> None:
        if (
            not self._demo
            and bool(self._model_hub.get("configured", False))
            and bool(self._model_hub.get("enabled", False))
        ):
            self.modelHubSyncRequested.emit()

    @Slot()
    def request_refresh_storage_summary(self) -> None:
        if not self._demo and not bool(self._storage_summary.get("busy", False)):
            self.storageRefreshRequested.emit()

    @Slot()
    def request_clean_temp_storage(self) -> None:
        if self._demo or bool(self._storage_summary.get("busy", False)):
            return
        if self._running or self._busy:
            self.apply_storage_summary({
                "busy": False,
                "feedback": "采集中或系统忙碌时禁止执行清理，请先停止采集。",
                "feedback_tone": "warning",
            })
            return
        self.storageCleanTempRequested.emit()

    @Slot()
    def request_prune_retired_models(self) -> None:
        if self._demo or bool(self._storage_summary.get("busy", False)):
            return
        if self._running or self._busy:
            self.apply_storage_summary({
                "busy": False,
                "feedback": "采集中或切换模型时禁止清理模型，请先停止采集。",
                "feedback_tone": "warning",
            })
            return
        self.storagePruneModelsRequested.emit()

    def set_catalog(
        self,
        entries: Any,
        problems: Any,
        active_model_id: str,
        active_model_summary: str,
        *,
        catalog_directory: str = "",
        latest_model_id: str = "",
        options: Any = None,
    ) -> None:
        """Project bounded catalog discovery results into read-only QML properties."""
        def text(value: Any, limit: int) -> str:
            return safe_text(value, limit) if isinstance(value, str) else ""

        projected: list[dict[str, Any]] = []
        for entry in entries if isinstance(entries, list) else []:
            if not isinstance(entry, Mapping):
                continue
            projected.append({
                "model_id": text(entry.get("model_id"), 128),
                "directory": text(entry.get("directory"), 128),
                "provider": text(entry.get("provider"), 64),
                "backend": text(entry.get("backend"), 64),
                "runtime_contract": text(entry.get("runtime_contract"), 64),
                "classification": text(entry.get("classification"), 64),
                "experimental": entry.get("experimental") is True,
                "production_ready": entry.get("production_ready") is True,
                "strength_claim": entry.get("strength_claim") is True,
                "fingerprint": text(entry.get("artifact_sha256"), 64)[:12],
            })
        projected_options: list[dict[str, Any]] = []
        if isinstance(options, list):
            for opt in options:
                if not isinstance(opt, Mapping):
                    continue
                mid = text(opt.get("model_id"), 128)
                if not mid:
                    continue
                directory = text(opt.get("directory"), 128)
                label = text(opt.get("label"), 200) or mid
                projected_options.append({
                    "model_id": mid,
                    "directory": directory,
                    "label": label,
                    "is_latest": opt.get("is_latest") is True,
                    "updated_date": text(opt.get("updated_date"), 32),
                })
        else:
            for idx, item in enumerate(projected):
                mid = item["model_id"]
                if not mid:
                    continue
                directory = item["directory"]
                is_latest = idx == 0
                name = mid if (not directory or directory == mid) else f"{mid} [{directory}]"
                label = f"{name}（最新）" if is_latest else name
                projected_options.append({
                    "model_id": mid,
                    "directory": directory,
                    "label": label,
                    "is_latest": is_latest,
                    "updated_date": "",
                })
        bounded_problems: list[dict[str, Any]] = []
        for problem in problems if isinstance(problems, list) else []:
            if not isinstance(problem, Mapping):
                continue
            if len(bounded_problems) >= 32:
                break
            bounded_problems.append({"directory": text(problem.get("directory"), 128),
                                     "code": text(problem.get("code"), 64)})
        self._catalog_entries = projected
        self._catalog_options = projected_options
        self._catalog_problems = bounded_problems
        self._active_model_id = text(active_model_id, 128)
        self._active_model_summary = text(active_model_summary, 200)
        self._catalog_directory = text(catalog_directory, 320)
        resolved_latest = text(latest_model_id, 128)
        if not resolved_latest and projected_options:
            resolved_latest = projected_options[0]["model_id"]
        self._latest_catalog_model_id = resolved_latest
        self.catalogChanged.emit()

    @Slot()
    def request_export_diagnostics(self) -> None:
        self.exportDiagnosticsRequested.emit()

    @Slot()
    def request_open_diagnostics_directory(self) -> None:
        """Ask the application layer to open the diagnostics export directory."""
        self.openDiagnosticsDirectoryRequested.emit()

    @Slot()
    def request_open_capture_directory(self) -> None:
        """Ask the application layer to open the current capture directory."""
        self.openCaptureDirectoryRequested.emit()

    @Slot()
    def request_open_autoplay_incidents(self) -> None:
        """Ask the application layer to open the auto-play incident snapshots directory."""
        self.openAutoplayIncidentsRequested.emit()

    def _watch_screen(self, screen: QObject) -> None:
        screen.availableGeometryChanged.connect(self.screenWorkAreaChanged)
        screen.geometryChanged.connect(self.screenWorkAreaChanged)
        self.screenWorkAreaChanged.emit()

    @Slot(QObject, result=dict)
    @Slot(float, float, result=dict)
    def screen_work_area(self, x: float | QObject = 0, y: float = 0) -> dict[str, int]:
        """Return logical work-area bounds, including frame clearance for windows."""
        app = QGuiApplication.instance()
        window = x if isinstance(x, QWindow) else None
        try:
            point = window.position() if window else QPoint(int(x), int(y))
        except (TypeError, ValueError, OverflowError):
            point = QPoint(0, 0)
        screen = (app.screenAt(point) or app.primaryScreen()) if app else None
        if window and app and app.screens():
            frame = window.frameGeometry()
            def overlap(candidate: Any) -> tuple[int, int]:
                rect = candidate.availableGeometry()
                shared = frame.intersected(rect)
                distance = (frame.center() - rect.center()).manhattanLength()
                return max(0, shared.width()) * max(0, shared.height()), -distance
            screen = max(app.screens(), key=overlap)
        rect = screen.availableGeometry() if screen else QRect(0, 0, 1280, 720)
        if window:
            margins = window.frameMargins()
            rect = rect.adjusted(margins.left() + 6, margins.top() + 6,
                                 -margins.right() - 6, -margins.bottom() - 6)
        return {"x": int(rect.x()), "y": int(rect.y()),
                "width": max(1, int(rect.width())), "height": max(1, int(rect.height()))}

    @staticmethod
    def _normalize_floating_layout(value: Mapping[str, Any]) -> dict[str, Any]:
        mode = str(value.get("mode", "right"))
        if mode not in {"right", "left", "top", "bottom", "free"}:
            mode = "right"
        saved = bool(value.get("saved", False))
        has_size_mode = "sizeMode" in value
        size_mode = str(value.get("sizeMode", "manual" if saved else "fit"))
        if size_mode not in {"fit", "manual"}:
            size_mode = "manual" if saved else "fit"
        def number(key: str, default: int) -> int:
            try:
                return int(value.get(key, default))
            except (TypeError, ValueError, OverflowError):
                return default
        normalized = {"saved": saved, "mode": mode,
                      "x": number("x", 0), "y": number("y", 0),
                      "width": max(1, number("width", 560)),
                      "height": max(1, number("height", 760))}
        # Legacy preferences predate sizeMode. Preserve their exact shape on
        # the persistence path; QML already treats a saved layout without this
        # optional field as manual. New snapshots carry the explicit mode.
        if has_size_mode or not saved:
            normalized["sizeMode"] = size_mode
        return normalized

    @Slot(dict)
    def restore_floating_layout(self, value: dict[str, Any]) -> None:
        """Install saved geometry without emitting a save request."""
        if not isinstance(value, Mapping):
            return
        normalized = self._normalize_floating_layout(value)
        if normalized != self._floating_layout:
            self._floating_layout = normalized
            self.floatingLayoutChanged.emit()

    @Slot(dict)
    def save_floating_layout(self, value: dict[str, Any]) -> None:
        """Expose a bounded persistence intent; the lead/controller owns storage."""
        if not isinstance(value, Mapping):
            return
        normalized = self._normalize_floating_layout(value)
        self._floating_layout = normalized
        self.floatingLayoutChanged.emit()
        self.floatingLayoutSaveRequested.emit(deepcopy(normalized))

    @staticmethod
    def _normalize_main_layout(value: Mapping[str, Any]) -> dict[str, Any]:
        saved = bool(value.get("saved", False))
        size_mode = str(value.get("sizeMode", "fit"))
        if size_mode not in {"fit", "manual"}:
            size_mode = "fit"

        def number(key: str, default: int) -> int:
            try:
                return int(value.get(key, default))
            except (TypeError, ValueError, OverflowError):
                return default

        return {
            "saved": saved,
            "sizeMode": size_mode,
            "x": number("x", 0),
            "y": number("y", 0),
            "width": max(1, number("width", 460)),
            "height": max(1, number("height", 340)),
        }

    @Slot(dict)
    def restore_main_layout(self, value: dict[str, Any]) -> None:
        """Install saved main window geometry without emitting a save request."""
        if not isinstance(value, Mapping):
            return
        normalized = self._normalize_main_layout(value)
        if normalized != self._main_layout:
            self._main_layout = normalized
            self.mainLayoutChanged.emit()

    @Slot(dict)
    def save_main_layout(self, value: dict[str, Any]) -> None:
        """Persist main window geometry/mode via the controller."""
        if not isinstance(value, Mapping):
            return
        normalized = self._normalize_main_layout(value)
        self._main_layout = normalized
        self.mainLayoutChanged.emit()
        self.mainLayoutSaveRequested.emit(deepcopy(normalized))

    @Slot()
    def clear_last_error(self) -> None:
        """Clear only the presentation error banner; never changes runtime state."""
        if self._last_error or self._error_context:
            self._last_error = ""
            self._error_context = {}
            self.diagnosticsChanged.emit()

    @Slot()
    def request_demo(self) -> None:
        if not self._running and not self._busy:
            self.demoRequested.emit()

    @Slot()
    def clear_logs(self) -> None:
        self._logs = []
        self.logsChanged.emit()

    def set_model_selection_generation(self, generation: int) -> None:
        """Revoke already-queued model records before the next UI-thread delivery."""
        current = getattr(self, '_model_selection_generation', 0)
        if generation > current:
            self._model_selection_generation = generation
            self._model_ui_sequence = 0

    def _dispatch(self, name: str, record: dict[str, Any]) -> None:
        value = deepcopy(record)
        if QThread.currentThread() == self.thread():
            self._receive(name, value)
        else:
            self._incoming.emit(name, value)

    def apply_status(self, data: dict[str, Any]) -> None:
        self._dispatch("status", data)

    def apply_observation(self, data: dict[str, Any]) -> None:
        self._dispatch("observation", data)

    def apply_table_state(self, data: dict[str, Any]) -> None:
        """Receive the authoritative display snapshot from the core state engine."""
        self._dispatch("table", data)

    def apply_advice(self, data: dict[str, Any]) -> None:
        self._dispatch("advice", data)

    def append_log(self, data: dict[str, Any]) -> None:
        self._dispatch("log", data)

    def apply_win_stats(self, data: Mapping[str, Any]) -> None:
        self._dispatch("win_stats", dict(data))

    def set_win_stats_export_feedback(self, text: str) -> None:
        self._dispatch("win_stats_feedback", {"text": safe_text(str(text or ""), 240)})

    def apply_data_transfer(self, data: Mapping[str, Any]) -> None:
        self._dispatch("data_transfer", dict(data))

    def apply_peer_sync(self, data: Mapping[str, Any]) -> None:
        self._dispatch("peer_sync", dict(data))

    def apply_model_hub(self, data: Mapping[str, Any]) -> None:
        self._dispatch("model_hub", dict(data))

    def apply_blade_health(self, data: Mapping[str, Any]) -> None:
        """Update live Blade & CPU health telemetry shown in the Assistant view."""
        self._dispatch("blade_health", dict(data))

    def apply_storage_summary(self, data: Mapping[str, Any]) -> None:
        """Update local storage lifecycle metrics shown on DiagnosticsPage."""
        self._dispatch("storage_summary", dict(data))

    def mark_blade_auto_stop_applied(self, applied: bool = True) -> None:
        updated = dict(self._blade_health)
        updated["auto_stop_applied"] = bool(applied)
        if applied and updated.get("severity") == "critical":
            txt = str(updated.get("banner_text") or "")
            old_hint = "电脑算力严重吃紧，建议打完本局暂停挂机并清理后台程序。"
            new_hint = "已自动设定打完本局后暂停挂机，防止继续亏豆。"
            if old_hint in txt:
                updated["banner_text"] = txt.replace(old_hint, new_hint)
        self._dispatch("blade_health", updated)

    def apply_partner_hand(self, data: Mapping[str, Any]) -> None:
        """Update ephemeral in-memory teammate hand display (never persisted/exported)."""
        self._dispatch("partner_hand", dict(data))

    def clear_advice(self, reason: str = '', *, generation: int | None = None,
                     sequence: int | None = None) -> None:
        record = {'reason': reason}
        if generation is not None:
            record['_model_selection_generation'] = generation
        if sequence is not None:
            record['_model_ui_sequence'] = sequence
        self._dispatch('clear', record)

    @Slot(str, object)
    def _receive(self, name: str, data: dict[str, Any]) -> None:
        generation = data.get('_model_selection_generation')
        if generation is not None:
            if generation != getattr(self, '_model_selection_generation', 0):
                return
            sequence = data.get('_model_ui_sequence')
            if type(sequence) is int:
                if sequence <= getattr(self, '_model_ui_sequence', 0):
                    return
                self._model_ui_sequence = sequence
        {"status": self._status, "observation": self._observe, "table": self._table_state,
         "advice": self._advise, "log": self._log, "clear": self._clear,
         "win_stats": self._apply_win_stats,
         "win_stats_feedback": self._apply_win_stats_feedback,
         "data_transfer": self._apply_data_transfer,
         "peer_sync": self._apply_peer_sync,
         "model_hub": self._apply_model_hub,
         "blade_health": self._apply_blade_health,
         "storage_summary": self._apply_storage_summary,
         "partner_hand": self._apply_partner_hand,
         "hand_event": self.handReviewEvent.emit}[name](data)

    def _apply_win_stats(self, data: dict[str, Any]) -> None:
        if not isinstance(data, Mapping):
            return
        updated = deepcopy(dict(data))
        if updated != self._win_stats:
            self._win_stats = updated
            self.winStatsChanged.emit()

    def _apply_win_stats_feedback(self, data: dict[str, Any]) -> None:
        text = str(data.get("text", "") or "")
        if text != self._win_stats_export_feedback:
            self._win_stats_export_feedback = text
            self.winStatsChanged.emit()

    def _apply_data_transfer(self, data: dict[str, Any]) -> None:
        if not isinstance(data, Mapping):
            return
        merged = dict(self._data_transfer)
        for key, value in data.items():
            if key == "feedback":
                merged[key] = safe_text(str(value or ""), 320)
            else:
                merged[key] = deepcopy(value)
        if merged != self._data_transfer:
            self._data_transfer = merged
            self.dataTransferChanged.emit()

    def _apply_peer_sync(self, data: dict[str, Any]) -> None:
        if not isinstance(data, Mapping):
            return
        merged = dict(self._peer_sync)
        for key, value in data.items():
            if key in {
                "status_text",
                "last_error",
                "peer_device_name",
                "self_device_name",
                "room_choice",
                "room_label",
                "room_error",
            }:
                merged[key] = safe_text(str(value or ""), 160)
            else:
                merged[key] = deepcopy(value)
        if merged != self._peer_sync:
            self._peer_sync = merged
            self.peerSyncChanged.emit()

    def _apply_model_hub(self, data: dict[str, Any]) -> None:
        if not isinstance(data, Mapping):
            return
        merged = dict(self._model_hub)
        for key, value in data.items():
            if key in {
                "status_text",
                "last_error",
                "endpoint_display",
                "latest_model_id",
                "pending_switch_model_id",
                "provider",
                "state",
                "tone",
                "last_checked_at",
            }:
                merged[key] = safe_text(str(value or ""), 200)
            else:
                merged[key] = deepcopy(value)
        if merged != self._model_hub:
            self._model_hub = merged
            self.modelHubChanged.emit()

    def _apply_blade_health(self, data: dict[str, Any]) -> None:
        if not isinstance(data, Mapping):
            return
        updated = deepcopy(dict(data))
        if updated != self._blade_health:
            self._blade_health = updated
            self.bladeHealthChanged.emit()

    def _apply_storage_summary(self, data: dict[str, Any]) -> None:
        if not isinstance(data, Mapping):
            return
        merged = dict(self._storage_summary)
        for key, value in data.items():
            if key in {"feedback", "kept_models_label", "feedback_tone"}:
                merged[key] = safe_text(str(value or ""), 280)
            elif key.endswith("_text"):
                merged[key] = safe_text(str(value or ""), 48)
            else:
                merged[key] = deepcopy(value)
        if merged != self._storage_summary:
            self._storage_summary = merged
            self.storageSummaryChanged.emit()

    def _apply_partner_hand(self, data: dict[str, Any]) -> None:
        if not isinstance(data, Mapping):
            return
        visible = bool(data.get("visible", False))
        synced = bool(data.get("synced", False))
        raw_cards = data.get("cards", ())
        level = int(data.get("level", self.displayLevel) or 0)
        cards: list[dict[str, Any]] = []
        raw_codes: list[int] = []
        if visible and synced and isinstance(raw_cards, (list, tuple)) and raw_cards:
            if isinstance(raw_cards[0], Mapping):
                cards = [display_card(dict(item), level) for item in raw_cards]
                for item in raw_cards:
                    c = item.get("code")
                    if type(c) is int and c >= 0:
                        raw_codes.append(c)
            else:
                cards = [
                    display_card(code, level)
                    for code in hand_display_order(list(raw_cards), level)
                ]
                for code in raw_cards:
                    if type(code) is int and code >= 0:
                        raw_codes.append(code)
        raw_codes_tuple = tuple(sorted(set(raw_codes)))
        count = int(data.get("count", len(cards)) or 0)
        if synced and cards:
            count = len(cards)
        meta = {
            "visible": visible,
            "synced": synced,
            "count": max(0, count),
            "status": safe_text(str(data.get("status", "idle") or "idle"), 32),
            "status_text": safe_text(str(data.get("status_text", "") or ""), 64),
            "seat_label": safe_text(str(data.get("seat_label", "对家") or "对家"), 24),
        }
        changed_partner = (
            cards != self._partner_hand
            or meta != self._partner_hand_meta
            or raw_codes_tuple != self._partner_raw_codes
        )
        if changed_partner:
            self._partner_hand = cards
            self._partner_raw_codes = raw_codes_tuple
            self._partner_hand_meta = meta
            self.partnerHandChanged.emit()
            self._recompute_card_counter()

    def _clear_partner_hand(self) -> None:
        self._apply_partner_hand({
            "visible": False,
            "synced": False,
            "cards": [],
            "count": 0,
            "status": "idle",
            "status_text": "",
            "seat_label": "对家",
        })

    @staticmethod
    def _key(data: dict[str, Any]) -> tuple[Any, Any, Any]:
        return (data.get("session_id"), data.get("game_id"), data.get("state_version"))

    def _current_display_hand(self) -> list[dict[str, Any]]:
        return self._table_hand if self._table else self._hand

    def _table_state(self, data: dict[str, Any]) -> None:
        if not isinstance(data, Mapping):
            return
        if not data:
            self._clear_table()
            return
        table = dict(data)
        incoming_key = self._key(table)
        previous_key = self._key(self._table)
        previous_hand = list(self._current_display_hand())
        previous_counter = (
            self._table_counter,
            self._table_unseen_total,
            self._table_counter_excluding_partner,
        )
        previous_status_label = self._status_label()
        if self._table and incoming_key[:2] != previous_key[:2]:
            self._table = {}
            self._table_hand = []
            self._table_rows = []
            self._table_counter = []
            self._table_unseen_total = 0
            self._table_counter_excluding_partner = False
            self._table_seat_confirmed = False
            self._table_multiplier_evidence = {}
            self._clear({"reason": "已切换到新一局，等待新的推荐。"})
            if self._observation and self._key(self._observation)[:2] != incoming_key[:2]:
                self._clear_observation()
        self._table = deepcopy(table)
        level = int(table.get("level", 0) or 0)
        self._table_hand = [display_card(value, level) for value in hand_display_order(list(table.get("hand", [])), level)]
        raw_seat = table.get("my_seat", -1)
        try:
            my_seat = int(raw_seat)
        except (TypeError, ValueError):
            my_seat = -1
        self._table_seat_confirmed = bool(table.get("seat_confirmed", my_seat in range(4))) and my_seat in range(4)
        evidence = table.get("multiplier_evidence", {})
        self._table_multiplier_evidence = deepcopy(evidence) if isinstance(evidence, Mapping) else {}
        self._table_rows = self._build_table_rows(table, level, my_seat)
        self._hand_history_items = build_hand_history(table, level=level, my_seat=my_seat)
        self._lead_action_summary = build_lead_action_summary(table, level=level, my_seat=my_seat)
        new_counter, new_total, new_excluding = self._build_display_counter(table)
        self._table_counter = new_counter
        self._table_unseen_total = new_total
        self._table_counter_excluding_partner = new_excluding
        self.tableChanged.emit()
        if self._current_display_hand() != previous_hand:
            self.handChanged.emit()
        if (new_counter, new_total, new_excluding) != previous_counter:
            self.counterChanged.emit()
        if self._status_label() != previous_status_label:
            self.statusChanged.emit()
        # Advice visibility also depends on the table turn/seat confirmation.
        self.adviceChanged.emit()

    def _build_table_rows(self, data: Mapping[str, Any], level: int, my_seat: int) -> list[dict[str, Any]]:
        return build_table_rows(data, level=level, my_seat=my_seat, fallback_phase=self._phase)

    def _build_counter(self, data: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int]:
        return build_card_counter(data)

    def _build_display_counter(
        self, data: Mapping[str, Any]
    ) -> tuple[list[dict[str, Any]], int, bool]:
        if (
            self._counter_exclude_partner
            and not self._demo
            and bool(self._partner_hand_meta.get("visible", False))
            and bool(self._partner_hand_meta.get("synced", False))
        ):
            rows, total = project_card_counter_excluding_partner(
                data, partner_cards=self._partner_raw_codes
            )
            return rows, total, True
        rows, total = self._build_counter(data)
        return rows, total, False

    def _recompute_card_counter(self) -> None:
        if not self._table:
            if self._table_counter_excluding_partner:
                self._table_counter_excluding_partner = False
                self.counterChanged.emit()
            return
        prev = (
            self._table_counter,
            self._table_unseen_total,
            self._table_counter_excluding_partner,
        )
        new_counter, new_total, new_excluding = self._build_display_counter(self._table)
        if (new_counter, new_total, new_excluding) != prev:
            self._table_counter = new_counter
            self._table_unseen_total = new_total
            self._table_counter_excluding_partner = new_excluding
            self.counterChanged.emit()

    def _seat_confirmed(self) -> bool:
        if self._table:
            return self._table_seat_confirmed
        try:
            return int(self._observation.get("my_seat", -1)) in range(4)
        except (TypeError, ValueError):
            return False

    def _is_live_phase(self) -> bool:
        return self._phase not in {"idle", "error", "game_paused", "stopped", "stopping", "ended", "settled"}

    def _refresh_table_activity(self) -> None:
        if not self._table_rows:
            return
        current = self.tableCurrentSeat
        live = self._is_live_phase()
        self._table_rows = [{**row, "active": bool(live and row.get("seat") == current)}
                            for row in self._table_rows]

    def _advice_is_visible(self) -> bool:
        if not self._is_live_phase() or self._advice_state != "ready" or not self._candidates:
            return False
        if self._table:
            return self._table_seat_confirmed and self._is_my_turn()
        return bool(self._observation) and self._is_my_turn()

    def _status_label(self) -> str:
        if self._phase in {"ended", "settled"}:
            return "本局结束"
        if self._phase == "game_paused":
            return "同步异常"
        if self._phase == "error":
            return "需要处理"
        if self._table and not self._table_seat_confirmed:
            return "待确认"
        if self._table or self._observation:
            return "对局中"
        return "等待牌局"

    def _multiplier_summary(self) -> str:
        evidence = self._table_multiplier_evidence
        values = evidence.get("reported_values") if isinstance(evidence, Mapping) else None
        if not isinstance(values, (list, tuple)) or not values:
            return "倍数待确认"
        clean: list[str] = []
        for value in values:
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if number == number and abs(number) != float("inf"):
                clean.append(f"{number:g}")
        return "倍数证据：" + " / ".join(clean) if clean else "倍数待确认"

    def _is_my_turn(self) -> bool:
        if not self._is_live_phase():
            return False
        if self._table:
            if not self._table_seat_confirmed or self.tableMySeat < 0:
                return False
            if self.tableCurrentSeat >= 0:
                return self.tableMySeat == self.tableCurrentSeat
            # Legacy observations may carry the current seat while an older
            # table snapshot has not populated it yet.
            return bool(self._observation) and self.mySeat == self.currentSeat
        return bool(self._observation) and self.mySeat == self.currentSeat

    def _turn_label(self) -> str:
        if not self._is_live_phase():
            return "—"
        if self._table:
            if not self._table_seat_confirmed:
                if self.tableCurrentSeat >= 0:
                    return f"座位 {self.tableCurrentSeat}"
                return "座位待确认"
            if self.tableCurrentSeat >= 0:
                return seat_name(self.tableCurrentSeat, self.tableMySeat)
            return seat_name(self.currentSeat, self.mySeat)
        return seat_name(self.currentSeat, self.mySeat)

    def _seat_order_label(self) -> str:
        if self._seat_confirmed():
            return "逆时针：自己 → 右家 → 对家 → 左家"
        if self._table:
            return "绝对座位：座位 0 → 座位 1 → 座位 2 → 座位 3（待确认）"
        return ""

    @staticmethod
    def _project_model_metadata(value: Any, status: str) -> dict[str, Any]:
        """Expose only bounded, provider-neutral metadata to QML."""
        return project_model_metadata(value, status)

    _DEVICE_REASON_LABELS = DEVICE_REASON_LABELS

    @staticmethod
    def _device_summary(metadata: Mapping[str, Any]) -> str:
        return device_summary(metadata)

    def _status(self, data: dict[str, Any]) -> None:
        self._demo = bool(data.get("demo", self._demo))
        raw_phase = str(data.get("phase", data.get("status", self._phase))).strip().lower()
        phase = {
            "game_over": "ended",
            "finished": "ended",
            "complete": "ended",
            "settlement": "settled",
            "complete_settlement": "settled",
        }.get(raw_phase, raw_phase)
        if phase in _PHASES and phase != self._phase:
            self._phase = phase
            self._status_title, self._status_detail, self._status_tone = _PHASES[phase]
        self._status_title = safe_text(data.get("title", self._status_title), 100)
        self._status_detail = safe_text(data.get("detail", data.get("message", self._status_detail)), 300)
        self._status_tone = str(data.get("tone", self._status_tone))

        # Runtime status records may carry the certificate as a nested, Qt-free
        # mapping. Flatten it here so QML never reaches into infrastructure.
        certificate = data.get("certificate")
        if isinstance(certificate, Mapping):
            if "certificate_state" not in data and "state" in certificate:
                data = {**data, "certificate_state": certificate.get("state")}
            if "certificate_fingerprint" not in data and "fingerprint" in certificate:
                data = {**data, "certificate_fingerprint": certificate.get("fingerprint")}
            if "certificate_summary" not in data:
                summary = certificate.get("summary", certificate.get("message", ""))
                if summary:
                    data = {**data, "certificate_summary": summary}

        aliases = {
            "networkMode": "network_mode",
            "certificateState": "certificate_state",
            "certificateSummary": "certificate_summary",
            "certificateFingerprint": "certificate_fingerprint",
            "modelState": "model_state",
            "modelSummary": "model_summary",
        }
        for camel, snake in aliases.items():
            if snake not in data and camel in data:
                data = {**data, snake: data[camel]}
        for field in ("network_mode", "model_state", "model_summary"):
            if field in data:
                setattr(self, f"_{field}", safe_text(data[field]))
        if "model_metadata" in data:
            metadata_status = safe_text(data.get("model_state", self._model_state), 32)
            self._model_metadata = self._project_model_metadata(
                data.get("model_metadata"), metadata_status
            )
        elif "model_state" in data:
            self._model_metadata = {
                **self._model_metadata, "status": safe_text(data["model_state"], 32)
            }
        if "certificate_state" in data:
            self._certificate_state = safe_text(data["certificate_state"]).strip().lower()
        if "certificate_fingerprint" in data:
            self._certificate_fingerprint = safe_text(data["certificate_fingerprint"], 128)
        if "certificate_summary" in data:
            self._certificate_summary = self._localize_certificate_summary(
                self._certificate_state, data["certificate_summary"]
            )

        self._running = bool(data.get("running", self._running))
        if "stop_after_game" in data:
            self._stop_after_game = bool(data["stop_after_game"])
        if not self._running or self._phase in {"idle", "stopped", "stopping", "error"}:
            self._stop_after_game = False
        self._connected = bool(data.get("connected", self._connected))
        # A started collector is not a connected game. The first game frame
        # is the only evidence that should flip this flag before observation.
        if phase == "waiting" and not self._observation:
            self._connected = False
        self._busy = bool(data.get("busy", self._phase in {"preparing", "starting", "stopping"}))
        if self._phase in {"error", "game_paused", "stopped", "stopping", "ended", "settled", "idle"}:
            if self._phase in {"error", "game_paused", "stopped", "stopping", "idle"}:
                self._clear_table()
            if self._phase in {"ended", "settled"}:
                if self._observation:
                    self._terminal_game_key = self._key(self._observation)
            self._clear_observation()
            self._clear({"reason": self._status_detail})
        if self._phase == "thinking":
            self._clear({"reason": "正在计算当前局面的推荐…", "state": "thinking"})

        if phase in {"error", "game_paused"}:
            raw_error = data.get("error_message") or data.get("detail") or data.get("message")
            self._last_error = self._localize_error(raw_error, data.get("error_code", ""))
            self._error_context = self._capture_error_context(data)
            self._status_detail = self._last_error
        elif "error_message" in data:
            # An explicit empty error_message is the controller's clear signal.
            self._last_error = self._localize_error(data.get("error_message", ""), "")
            if not self._last_error:
                self._error_context = {}
        else:
            # Success, idle, waiting, and stop updates must not retain a prior
            # operation's failure in the diagnostics page or first screen.
            self._last_error = ""
            self._error_context = {}
        if "diagnostics" in data:
            diagnostics = data["diagnostics"]
            if isinstance(diagnostics, dict):
                diagnostics = [{"label": k, "value": v} for k, v in diagnostics.items()]
            self._diagnostics = [{"label": safe_text(x.get("label", "")),
                                  "value": safe_text(x.get("value", ""))}
                                 for x in diagnostics[:40]]
        self._refresh_table_activity()
        self.statusChanged.emit()
        self.tableChanged.emit()
        self.adviceChanged.emit()
        self.diagnosticsChanged.emit()

    def _capture_error_context(self, data: Mapping[str, Any]) -> dict[str, str]:
        """Keep only bounded, named diagnostic fields for safe error copying."""
        context: dict[str, str] = {}
        for key, limit in (("error_code", 120), ("game_id", 200), ("state_version", 80)):
            value = data.get(key)
            if value is None or value == "":
                value = self._observation.get(key)
            if value is not None and value != "":
                text = safe_text(value, limit).strip()
                if text:
                    context[key] = text
        return context

    @staticmethod
    def _localize_certificate_summary(state: str, value: Any) -> str:
        return localize_certificate_summary(state, value)

    @staticmethod
    def _localize_error(value: Any, error_code: Any = "") -> str:
        return localize_error(value, error_code)

    def _build_recent_plays(self, data: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Build a bounded public-information board for QML.

        Only confirmed public actions from the current/latest trick are exposed.
        No opponent hand or settlement information is included.
        """
        if not data or self.mySeat not in range(4):
            return []
        raw_history = data.get("history", ())
        history = [item for item in raw_history if isinstance(item, Mapping)]
        selected: dict[int, Mapping[str, Any]] = {}
        if history:
            latest_trick = max(int(item.get("trick", 0)) for item in history)
            for item in history:
                if int(item.get("trick", 0)) == latest_trick:
                    try:
                        seat = int(item.get("player", -1))
                    except (TypeError, ValueError):
                        seat = -1
                    if seat in range(4):
                        selected[seat] = item

        remaining = data.get("remaining", ())
        result: list[dict[str, Any]] = []
        live = self._is_live_phase()
        # Daguandan seats are read counter-clockwise from the player's view:
        # self, right, partner, left.
        for offset in (0, 3, 2, 1):
            seat = (self.mySeat + offset) % 4
            action = selected.get(seat)
            if action is None:
                kind = "none"
                kind_label = "未出牌"
                cards: list[dict[str, Any]] = []
                card_text = "未出牌"
            elif str(action.get("kind", "play")) == "pass":
                kind = "pass"
                kind_label = "过牌"
                cards = []
                card_text = "过牌"
            else:
                kind = "play"
                kind_label = "出牌"
                cards = [
                    display_card(card, self.level) for card in
                    public_play_display_order(action.get("cards", ()), self.level, action.get("combo_type"))
                ]
                card_text = " ".join(str(card.get("label", "?")) for card in cards) or "出牌"
            try:
                count = int(remaining[seat])
            except (IndexError, KeyError, TypeError, ValueError):
                count = 0
            result.append({
                "name": seat_name(seat, self.mySeat),
                "seat": seat,
                "count": count,
                "finishRank": -1,
                "finishRankLabel": "",
                "active": live and seat == self.currentSeat,
                "kind": kind,
                "kindLabel": kind_label,
                "cards": cards,
                "cardText": card_text,
            })
        return result

    def _clear_table(self) -> None:
        had_table = bool(self._table or self._table_hand or self._table_rows or self._table_counter)
        had_counter = bool(
            self._table_counter
            or self._table_unseen_total
            or self._table_counter_excluding_partner
        )
        previous_hand = list(self._current_display_hand())
        self._table = {}
        self._table_hand = []
        self._table_rows = []
        self._table_counter = []
        self._table_unseen_total = 0
        self._table_counter_excluding_partner = False
        self._table_seat_confirmed = False
        self._table_multiplier_evidence = {}
        self._hand_history_items = []
        self._lead_action_summary = ""
        self._clear_partner_hand()
        if had_table:
            self.tableChanged.emit()
        if self._current_display_hand() != previous_hand:
            self.handChanged.emit()
        if had_counter:
            self.counterChanged.emit()

    def _clear_observation(self) -> None:
        """Remove all current-game presentation data at a terminal boundary."""
        had_observation = bool(self._observation or self._hand or self._remaining or self._recent_plays)
        previous_hand = list(self._current_display_hand())
        self._observation = {}
        self._hand = []
        self._remaining = []
        self._recent_plays = []
        if not self._table:
            self._hand_history_items = []
            self._lead_action_summary = ""
        if had_observation:
            self.observationChanged.emit()
            self.tableChanged.emit()
        if self._current_display_hand() != previous_hand:
            self.handChanged.emit()

    def _observe(self, data: dict[str, Any]) -> None:
        if self._phase in {"error", "stopped", "stopping"} and data:
            return
        if not data:
            self._clear_observation()
            self._clear({"reason": "等待下一局局面。"})
            self.observationChanged.emit()
            return

        incoming_key = self._key(data)
        previous_hand = list(self._current_display_hand())
        if self._phase in {"idle", "waiting", "connected", "confirming_seat", "waiting_start"}:
            self._phase = "ready"
            self._status_title, self._status_detail, self._status_tone = _PHASES["ready"]
        if self._phase in {"ended", "settled"}:
            # A late frame from the finished game must not resurrect its UI.
            if self._terminal_game_key is not None and incoming_key[:2] == self._terminal_game_key[:2]:
                return
            self._phase = "ready"
            self._status_title, self._status_detail, self._status_tone = _PHASES["ready"]
            self._terminal_game_key = None
            phase_changed = True
        else:
            phase_changed = False

        if incoming_key != self._key(self._observation):
            self._clear({"reason": "局面已更新，等待新的推荐。"})
        # Install the new snapshot before deriving presentation rows. The
        # row builder uses mySeat/currentSeat/level properties, so building it
        # first would mark the active player from the previous frame.
        self._observation = data
        self._recent_plays = self._build_recent_plays(data)
        if not self._table:
            self._hand_history_items = build_hand_history(data, level=self.level, my_seat=self.mySeat)
            self._lead_action_summary = build_lead_action_summary(data, level=self.level, my_seat=self.mySeat)
        connected_changed = False
        if data and self._running and not self._demo and not self._connected:
            self._connected = True
            connected_changed = True
        self._hand = [display_card(x, self.level) for x in hand_display_order(list(data.get("hand", [])), self.level)]
        remaining = data.get("remaining", [])
        self._remaining = []
        if len(remaining) == 4 and self.mySeat in range(4):
            for offset in (0, 3, 2, 1):
                seat = (self.mySeat + offset) % 4
                self._remaining.append({"name": seat_name(seat, self.mySeat), "seat": seat,
                                        "count": remaining[seat], "active": seat == self.currentSeat,
                                        "partner": offset in (0, 2)})
        if not self.myTurn:
            self._clear({"reason": "等待其他玩家行动。"})
        self.observationChanged.emit()
        self.tableChanged.emit()
        if self._current_display_hand() != previous_hand:
            self.handChanged.emit()
        if connected_changed or phase_changed:
            self.statusChanged.emit()

    def _advise(self, data: dict[str, Any]) -> None:
        # Last defence against late inference; the controller remains authority.
        if not self._is_live_phase() or not self._observation or self._key(data) != self._key(self._observation) or not self.myTurn:
            return
        if self._table and not self._table_seat_confirmed:
            return
        source = data.get("_hand_review_source")
        next_source = source if isinstance(source, dict) and data.get("status") == "ready" else None
        if next_source is not self._hand_source:
            self._hand_source_cache = None
        self._hand_source = next_source
        status = str(data.get("status", "ready"))
        if status != "ready":
            if source is not None:
                self.handReviewEvent.emit({"kind": "model_error", **dict(zip(
                    ("session_id", "game_id", "state_version"), self._key(data))),
                    "request_id": data.get("request_id", ""), "reason": data.get("error_code", ""),
                    "source": source})
            self._clear({"state": status, "reason": safe_text(data.get("error_message", "推荐暂不可用。"))})
            return
        candidates = format_advice_candidates(data, level=self.level)
        self._candidates = candidates
        self._advice_state = "ready" if candidates else "empty"
        self._advice_message = "仅作建议，请在游戏内确认出牌。"
        self._elapsed_ms = float(data.get("elapsed_ms", 0))
        self.adviceChanged.emit()

    @classmethod
    def _display_claims(cls, item: Mapping[str, Any], advice: Mapping[str, Any]) -> list[str]:
        return display_claims(item, advice)

    @classmethod
    def _format_fabledan_rank_index(cls, value: Any) -> str:
        return display_rank(value)

    @staticmethod
    def _display_rank(value: Any) -> str:
        return display_rank(value)

    def _clear(self, data: dict[str, Any]) -> None:
        self._hand_source = None
        self._hand_source_cache = None
        self._candidates = []
        self._advice_state = data.get("state", "empty")
        self._advice_message = safe_text(data.get("reason", "")) or "状态更新后会重新计算推荐。"
        self._elapsed_ms = 0.0
        self.adviceChanged.emit()

    def _log(self, data: dict[str, Any]) -> None:
        self._logs = [*self._logs[-299:], {
            "time": safe_text(data.get("time", data.get("timestamp", datetime.now().strftime("%H:%M:%S"))), 40),
            "level": safe_text(data.get("level", "INFO"), 12),
            "code": safe_text(data.get("code", data.get("error_code", "")), 80),
            "message": safe_text(data.get("message", "")),
        }]
        self.logsChanged.emit()

    @Slot()
    def enable_demo(self) -> None:
        """Deterministic visual fixture. Never emits start/authorize/model requests."""
        if self._running and not self._demo:
            return
        self._demo = True
        self._clear_partner_hand()
        self._status({"demo": True, "phase": "ready", "running": False, "connected": False,
                      "title": "离线界面演示", "detail": "示例数据，不连接微信、不加载模型、不修改网络。",
                      "tone": "info"})
        key = {"session_id": "ui-demo", "game_id": "fixture", "state_version": 4}
        self._observe({**key, "level": 5, "my_seat": 2, "current_seat": 2, "first_seat": 2,
                       "trick": 4, "hand": [0x15, 0x25, 0x11, 0x21, 0x3D, 0x1B, 0x2B,
                                             0x4A, 0x38, 0x47, 0x26, 0x13],
                       "remaining": [16, 8, 12, 15],
                       "history": [{"index": 1, "player": 2, "kind": "play",
                                    "cards": [0x15, 0x25], "trick": 4},
                                   {"index": 2, "player": 1, "kind": "pass",
                                    "cards": [], "trick": 4},
                                   {"index": 3, "player": 0, "kind": "play",
                                    "cards": [0x11], "trick": 4}]})
        self._advise({**key, "status": "ready", "elapsed_ms": 0,
                      "candidates": [{"kind": "pair", "cards": [0x11, 0x21]},
                                     {"kind": "pair", "cards": [0x1B, 0x2B]},
                                     {"kind": "pass", "cards": []}]})
        self._log({"level": "INFO", "code": "UI_DEMO", "message": "离线界面演示已加载，未执行采集或授权。"})

    @Slot()
    def exit_demo(self) -> None:
        if self._demo:
            self._clear_partner_hand()
            self._observe({})
            self._status({"demo": False, "phase": "idle", "running": False, "connected": False})
