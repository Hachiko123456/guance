# 跨层集成契约

## 版本与演进原则

- `CANONICAL_PUBLIC_STATE_SCHEMA_VERSION = 1`（别名 `SCHEMA_VERSION = 1`）
- `CANONICAL_ADVICE_RESULT_SCHEMA_VERSION = 1`
- `MANIFEST_SCHEMA_VERSION = 1`（目录包支持 schema 2 扩展，见 [MODEL_BACKENDS.md](MODEL_BACKENDS.md)）
- `WORKER_PROTOCOL_VERSION = 3`

跨层传递数据统一采用 `frozen=True` 不可变 dataclass、`MappingProxyType` 或在边界深拷贝的受限字典。字段新增须向后兼容；语义变更须递增协议或 Schema 版本。`from_dict()` 类型转换不替代业务不变量校验，消费者必须核验身份键与状态版本。

## 核心状态与模型契约（`src/guance/contracts.py`）

### SourceFrame 与 SourceMeta

```text
SourceFrame:
  host: str
  payload: bytes              # 仅限 capture/protocol 内部消费，严禁进入 UI 或日志
  received_at: float
  connection_id: str
  sequence: int               # 本地单连接接收序号，非服务端动作 ID
  direction: client | server | unknown

SourceMeta (domain/events.py):
  connection_id, sequence, sub_index, received_at, command, variant
  peripheral_fields: str      # 常规命令被安全忽略的未知外围字段摘要（零原始 payload）
```

### GameObservation（V1）与 CanonicalPublicGameView（V2）

- **`GameObservation`**：携带 `(session_id, game_id, state_version)` 身份键（`key`）、`level`（`1..13`）、`my_seat / first_seat / current_seat`（`0..3`）、本人实体手牌 `hand: tuple[int, ...]`、四家剩余张数 `remaining`、确认公开动作序列 `history: tuple[PublicAction, ...]`、`lead_action`、`free_lead` 与 `trick`。
- **`CanonicalPublicGameView`（`CanonicalPublicGameView.v1`）**：模型无关的 `visibility="public_plus_self"` 白名单视图，额外显式携带 `completeness`、`ambiguities` 与阶段元数据；严禁混入对手隐藏手牌、结算手牌或凭据。
- **`DeclaredFacts` & `PublicRecommendationRequestV2`**：为 `danks_v3` 等需要精确牌型声明与逢人配解释的后端补充 `current_winning_declaration`、动作声明序列与 `history_origin` 连续性事实，提交前执行 `facts.validate_for_view(view)`。
- **`ConfirmedDecisionRecommendationRequest`（`GuandanMARVELV2.ConfirmedDecision.v1`）**：面向 `guandan_marvel_v2` 离线验证的 13 键有界纯数据契约（≤512 history steps，绑定 `decision_identity_sha256`）。

### CanonicalAdviceResult

保留 `(session_id, game_id, state_version, request_id)` 四元组身份、候选列表（`AdviceCandidate`）、耗时、状态、错误码与 `model_fingerprint`，并为结果与候选显式标注 `score_kind`（如 `danks_v3_selector_logit`、`fabledan_q`、`marvel_v2_policy_path_score`，均非胜率）。返回控制器与桥接层时通过 `validate_advice_for_view()` 二次校验本人手牌归属与压制合法性，任何身份或版本过期结果一律丢弃。

## SessionEngine（`src/guance/domain/session.py`）

```text
feed(frame: SourceFrame) -> list[EngineUpdate]
confirm_my_seat_relative(relation: SeatRelation | str, *, captured_at: float | None = None) -> list[EngineUpdate]
reset(reason: str = "") -> None
latest_observation: GameObservation | None
latest_public_state_v2: CanonicalGuandanPublicState | None
```

- `feed()` 产出 `state`（含 `table_snapshot()` 只读字典，内含 `exchange_status: "none" | "pending" | "resolved"`）、`observation`、去重外围字段诊断 `unknown_protocol_field`（每局上限 64 条）或 `error`。
- 当启用 `recover_paused_on_next_deal=True` 时，单局可恢复协议/状态异常（`protocol_rejected` / `state_invalid` / `state_out_of_order` / `capture_paused`）立即中止当前局并由控制器发布 `phase="game_paused", tone="warning"`，待收到下一局全新 `DealEvent` 时自动干净复位。

## 端口契约（`src/guance/ports/`）

- **`ports/capture.py`**：定义 `CaptureMode`（`direct` / `upstream_http` / `upstream_mixed`；运行态拒绝未解析的 `auto`）、`UpstreamProxy`（禁止包含凭据）、`CaptureConfig`、`ProxySnapshot`、`CertificateStatus`、`CaptureProcessPort`、`ProxyPort`、`CertificatePort`。
- **`ports/model.py`**：定义 `ModelErrorCode`、`ModelBackendError`、`ModelAdvisor`、`ModelClient`、`ModelServicePort`、`ModelCatalogPort` 与 `ActiveSelectionDTO`。
- **`ports/vision.py`**：零 Qt / 零 OpenCV 依赖的纯标准库视觉契约，定义 `WindowRef`、`Scene`、`ActionButtons`（含 `play_box`、`pass_box`、`no_double_box`、`double_box`、`double_enabled`、`double_guard_reason`）、`VisibleCard`、`HandReading`、`SelectionCheck` 以及 `HandReaderPort`、`PlayButtonDetectorPort`、`SettlementDetectorPort`。
- **`ports/peer_sync.py`**：零第三方依赖的双机端到端加密联机端口契约，严格锁定默认传输白名单 `TRANSPORT_MESSAGE_TYPES`、隐私与凭据黑名单 `FORBIDDEN_PAYLOAD_KEYS` / `SECRET_FORBIDDEN_PAYLOAD_KEYS`、`PeerSyncConfig`、`PeerSyncSnapshot`、`PeerBlob` 与 `PeerSyncTransport` 协议（双机结算战绩自动同步 `win_stats_sync_v1` 直接复用既有分块 `PeerBlob` 通道，不扩充外层消息类型）。
- **`ports/model_hub.py`**：云端模型源只读增量同步契约，定义 `ModelHubConfig`、`ModelHubSnapshot` 与远端清单/SHA-256 校验约束。

## GuanceViewModel 与 UI 意图总线（`src/guance/presentation/viewmodel.py`）

所有后台线程入口均先做数据深拷贝，再经内部 `_incoming = Signal(str, object)`（Qt QueuedConnection）切回 UI 主线程更新属性绑定。QML 只发出意图信号，不直接调用系统、网络、SQLite 或模型 API：

| 领域分类 | 主要信号 / 槽入口 | 消费者责任 |
|---|---|---|
| 采集与网络 | `startRequested` / `stopRequested` / `authorizeRequested(bool)` / `removeCertificateRequested(bool)` / `repairRequested` | `GuanceController` / `RuntimeService` 校验同意、启停 helper 与逆序恢复代理 |
| 座位与视图 | `confirmSeatRequested(str)` / `visualTurnSeatConfirmRequested(str, int, bool)` / `floatingChanged(bool)` / `themeSaveRequested(str)` / `splitLayoutSaveRequested(str)` | 相对座位确认（不暴露原始数字座位号）、主窗/浮窗切换与布局持久化 |
| 模型目录 | `modelImportRequested(str)` / `catalogModelRequested(str)` / `catalogRefreshRequested` / `openCatalogDirectoryRequested` | 先提升代次吊销旧模型资格，再执行事务化持久化与新 worker 加载 |
| 战绩遥测与多机合并 | `winStatsResetSessionRequested` / `winStatsClearAllRequested` / `winStatsExportRequested` / `winStatsRoomFilterRequested(str)` / `winStatsDeviceFilterRequested(str)` / `dataExportOptionsRequested` / `dataImportRequested(list)` / `deviceNameChangeRequested(str)` | `StatsTelemetryCoordinator` 与 `DataTransferService` 基于 `guance.db`（Schema v7）按场次/设备筛选刷新战绩快照、导出 CSV 或合并多机数据包 |
| 双机联机与云端模型 | `peerSyncPingRequested` / `peerSyncRoomRequested(str)` / `modelHubSyncRequested` | `PeerSyncService` 切换 `1房`–`4房`/单机模式与加密 Ping 测速（连通时触发 `PeerWinStatsSyncCoordinator` 自动补齐最近 50 局）；`ModelHubSyncService` 增量拉取并热切换最新模型 |
| 本地存储空间治理 | `storageRefreshRequested` / `storageCleanTempRequested` / `storagePruneModelsRequested`（属性 `storageSummary`） | `GuanceController` 后台调用 `StorageLifecycleService` 扫描空间、清理非活跃缓存或退役旧模型（采集中/忙碌时锁定拒绝，始终保留当前+至少 1 套最新备用模型） |
| 手牌案例与诊断 | `markHandCaseRequested` / `exportHandCaseRequested(str)` / `importHandCaseRequested(str)` / `recomputeHandCasesRequested` / `cancelHandBatchRequested` / `exportDiagnosticsRequested` / `openAutoplayIncidentsRequested` | `HandSession`、`case_batch` 与 `diagnostics_service` 执行有界归档、离线复算与脱敏导出 |
| 受控评测桥接 | `rematchChanged` / `autoplayChanged`（默认全部关闭，由独立 `RematchSession` / `AutoPlaySession` 管理运行态与 `F9` 急停） | 严格遵循 [AGENTS.md](../AGENTS.md) 授权边界，歧义或 `game_paused` 立即暂停 |

## 模型子进程 IPC（`client.py` ⇄ `worker.py`）

- 传输通道：独立 `python -I -X utf8` 子进程 `stdin/stdout` JSON Lines（单行读取上限 `2 * 1024 * 1024` 字符，`stdout` 严禁混写调试输出）。
- 协议版本：`WORKER_PROTOCOL_VERSION = 3`。请求显式携带 `request_kind`（`"public"` 或 `"confirmed_decision"`），消息类型包含 `loaded`、`load_error`、`status`、`result`、`request_error`、`protocol_error` 及控制指令 `load` / `reload` / `recommend` / `close` / `stop`。
- 队列与超时：客户端待发请求队列容量为 `1`（始终保留最新局面，挤出未发旧局面），响应队列容量 `16`，数值线程限制 `1..4`；默认单次推荐超时 `2.0s`，冷启动加载握手上限 `LOAD_TIMEOUT_SECONDS = 180.0s`（兼容 GPU/Torch 冷盘与杀软扫描，超时仍严格以 `MODEL_TIMEOUT` fail-closed）。

## 跨层安全红线

跨层 DTO、信号载荷、IPC 管道、SQLite 表与诊断归档**绝对禁止**携带 Cookie、Authorization、Token、CA 私钥、原始网络抓包字节、模型权重本体或对手隐藏手牌。
