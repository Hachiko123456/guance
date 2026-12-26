# 架构说明

版本：2026-12-26。本文描述当前源码基线的分层架构、生命周期、跨进程与双机加密边界、性能热路径设计及核心演进决策（ADR 摘要）。

## 目标与核心不变量

Guance 的主干数据流是：在用户明确授权后读取本机环境中的服务端公开二进制消息，经协议防腐层解析为标准化领域事件，由确定性状态机校验并重建公开局面，再交由隔离的本地模型子进程（`danks_v5` ONNX+S1 / `danks_v4` / `danks_v3` / `fabledan` / `marvel_v2`）生成合法候选建议；同时通过整窗视觉、SQLite（Schema v7）存储与可选的双机 E2EE 通道支撑手牌核对、受控评测、战绩合并及本地空间治理。

系统架构严格维护以下八项工程不变量：

1. **领域层零外部依赖**：`domain/` 不依赖 PySide6/Qt、Windows API、OpenCV、采集进程、SQLite、MQTT 或 NumPy/PyTorch/ONNX Runtime；
2. **应用层零基础设施直接耦合**：`application/` 仅依赖 `domain/`、`ports/`、`contracts.py` 与标准库（由 `tests/architecture/test_import_boundaries.py` 强制门禁校验），具体适配器统一由 `bootstrap.py` 组合根注入；
3. **单向控制与视图隔离**：QML 仅声明布局与绑定属性，不解析原始报文、不操作代理/证书、不加载权重、不承载业务规则；
4. **故障闭合（Fail-Closed）与零隐式降级**：未知强状态命令、座位冲突、过期版本或模型异常时立即暂停本局推荐（`game_paused` / `unavailable`），绝不猜测状态或静默回退至规则出牌；
5. **隐私最小化与传输白名单**：对手隐藏手牌仅允许在离线一致性核验中短暂使用；双机默认通道严格锁定 `TRANSPORT_MESSAGE_TYPES` 与 `FORBIDDEN_PAYLOAD_KEYS`，任何手牌、候选、本地路径或凭据键一律在加密前与解密后双重拦截；
6. **网络接管可逆自愈**：证书与系统代理操作必须具备显式用户同意（`consent=True`），持久租约（`ProxyLeaseStore`）确保正常停止与崩溃重启均遵循“先核验归属恢复代理、再停采集进程”；
7. **受控评测自动输入默认关闭**：每次启动强制默认关闭；显式开启后叠加 `F9`/占用输入/外部切窗/`WindowFromPoint` 遮挡硬急停、手牌槽位复核、四重防「超级加倍×4」防火墙与孤立白 `×` 弹窗守卫（完整条款见 [AGENTS.md](../AGENTS.md)）；
8. **模型分数非胜率**：不同模型后端的原始打分通过 `score_kind` 严格区分物理量纲，UI 绝不将其展示或混比为经过校准的胜率。

## 六边形分层（Ports & Adapters）

```text
Composition Root (bootstrap.py / __main__.py)
  ├─ 原生 Win32 单实例锁、持久代理租约恢复、local_data 与 QML 缓存环境初始化
  ├─ 装配 Controller、ModelCatalog、SqliteWinStatsStore、DataTransferService、StorageLifecycleService
  └─ 装配共享 HandReader 视觉桥接、ModelHub 云端增量同步、PeerSyncService 与启动后台温和存储维护
        │
        ▼
Presentation (presentation/)
  ├─ QML 黑曜石深/浅色战术 HUD（Main / Assistant / Stats / Settings / Diagnostics / FloatingAdviceWindow）
  ├─ GuanceViewModel（跨线程深拷贝 + Qt QueuedConnection 总线 + 同回合建议反序列化/校验缓存）
  ├─ presenters.py / formatting.py（无 Qt 依赖的纯数据投影）
  └─ hand_session.py / rematch_session.py / autoplay_session.py / live_hand.py（只读零拷贝帧消费桥接）
        │ Qt Signals / Properties / DTO
        ▼
Application (application/)
  ├─ GuanceController（会话、采集、多模型分派、热切换与存储治理编排）
  ├─ ModelService & BladeHealthMonitor（模型选择代次门面与 S1/CPU 算力熔断健康监控）
  ├─ RuntimeService + ProxyLeaseStore（证书、PAC 分流与代理安全启停）
  ├─ AutoPlayEngine / RematchEngine / single_instance.py（纯确定性控制状态机与原生单实例协调）
  ├─ PeerSyncService / PeerWinStatsSyncCoordinator / OfflineEvalSyncCoordinator（双机加密协同与战绩实时同步）
  └─ StatsTelemetryCoordinator / ModelCatalogCoordinator / diagnostics_service / DebugFrameRecorder / case_batch
        │ Contracts & Protocol Ports
        ▼
Ports & Contracts (ports/ + contracts.py + public_state_contract.py)
  ├─ ports/capture.py、model.py、model_hub.py、peer_sync.py、vision.py（纯标准库 Protocol 与安全白名单）
  └─ GameObservation、CanonicalPublicGameView、DeclaredFacts、PublicRecommendationRequestV2、CanonicalAdviceResult
        │
        ▼
Domain (domain/)
  ├─ cards.py / card_counter.py / events.py
  ├─ state.py（GameState 牌桌不变量与进还贡状态） / session.py（SessionEngine）
  └─ hand_matching.py / opening_strength.py（Formula-A & 双排加倍评估） / table_economics.py / win_stats.py
        ▲
        │ Adapters (DIP)
Infrastructure (infrastructure/)
  ├─ protocol/      wire.py、live.py（核心严格校验 + 外围字段向前兼容）、replay.py、saved_capture.py
  ├─ capture/       addon.py、supervisor.py、proxy_pac.py、live_subset.py、canonical_capture.py、diagnostics.py
  ├─ model/         client.py、worker.py、catalog.py、hub_preset.py、hub_sync.py、fabledan / danks_v3 / danks_v4 / danks_v5 / marvel_v2
  ├─ sync/          e2ee.py、preset_store.py（DPAPI & 便携密文）、emqx_mqtt.py（48 KiB 分块 E2EE 传输）
  ├─ vision/        window.py（只读零拷贝帧）、hand.py（牌桌边界复用 & 单飞 OCR）、play_buttons.py、rematch.py、incident_snapshots.py
  ├─ windows/       certificate.py、proxy.py、worker_job.py、window_layering.py、mouse_input.py、rematch_input.py
  ├─ storage/       db.py（Schema v7）、win_stats_repository.py、data_transfer.py、replays.py、device.py、lifecycle.py
  ├─ training_data/ collector.py、recorder.py、schema.py、validation.py
  └─ hand_cases.py / case_window.py / case_recovery.py / case_archive.py / danks_case_batch.py
```

## 性能热路径与存储治理机制

1. **只读零拷贝帧与跨线程 Singleflight 视觉去重**：
   - `window.py:image_rgb()` 生成连续 `uint8 (h, w, 3)` 数组后立即设为 `writeable=False`；`LiveHandPresenter.offer_frame` 与 `AutoPlaySession` 对只读连续帧零拷贝直传，对离线测试传入的可写缓冲自动保留 `.copy()` 隔离。
   - `hand.py:locate_table_bounds()` 与共享 `HandReader.read()` 使用直接持有只读 `frame` 对象引用的有界 `deque(maxlen=2)` + `not frame.flags.writeable and entry.frame is frame` + `threading.Event` 实现跨线程单飞复用，从根源杜绝裸内存地址 `id(frame)` GC 复用碰撞，确保同一帧在双后台线程并发消费时牌桌定位与手牌 OCR 均严格只执行 `1` 次。
2. **主线程建议校验复用与轻量 IPC**：
   - `GuanceViewModel` 按 `hand_source` 字典身份缓存 `(CanonicalPublicGameView, CanonicalAdviceResult, DeclaredFacts | None)`，使 `HandSession`、`LiveHandPresenter` 与 `AutoPlaySession` 共享单次反序列化与 `validate_advice_for_view` 结果；`InferenceClient.submit()` 单次序列化直发管道。
3. **SQLite Schema v7 覆盖索引**：
   - 迁移事务一次性规范化历史空格与 `top1_kind` 小写，配合 `turn_telemetry` 与 `matches` 上的 4 个复合覆盖/过滤索引，消除 `TRIM(...)` 导致的 17+ MB 宽表全表扫描，查询直接走 `SEARCH ... USING COVERING INDEX`。
4. **本地存储生命周期治理（`StorageLifecycleService`）**：
   - 硬保护集锁定 `data/`（及顶层数据库文件）、`replays/`、`training_data/`、`hand-cases/`、`config/`、`exports/`、符号链接/重解析点、活跃日志、当前会话与 15 分钟内抓包，以及「当前激活模型 + 至少 1 套最新可运行备用模型」。

## 会话与界面生命周期

```text
idle（380px 未开局候场主控舱）
  → preparing → starting → waiting → connected
  → confirming_seat / waiting_start
  → ready ⇄ thinking
  → ended / settled ──(异步推送双机脱敏战绩 / 下一局 DealEvent)──→ confirming_seat / ready
  ↘ game_paused（单局同步异常，琥珀告警并暂停自动出牌）──(下一局 DealEvent)──→ confirming_seat / ready
  ↘ error（证书/代理冲突/模型错误） / stopping → stopped
```

## 关键架构演进记录（ADR 摘要）

1. **ADR-001：多模型防腐门面与显式契约隔离**
   - 通过 `ModelService` + `ProviderRegistry` + `PublicRecommendationRequestV2` 解耦 `fabledan`、`danks_v3/v4/v5` 与离线 `guandan_marvel_v2`，任何加载或语义失败严格 fail-closed，禁止跨模型静默回退。
2. **ADR-002：本地便携 `local_data/` 收敛与 SQLite Schema v1→v7 幂等演进**
   - 运行数据统一收敛至 `<app_base_dir>/local_data/`；战绩库从早期 JSON 经 Schema v1..v6（开局加倍、场次豆子经济学、多设备来源、公开牌谱关联、相对加倍风险与焦点暂停明细）平滑升级至 **Schema v7**（清洗空格与复合覆盖索引）。
3. **ADR-003：协议核心严格校验 + 外围扩展字段向前兼容 + 单局 `game_paused` 自愈**
   - 锁死核心业务字段形状并安全忽略常规命令未知外围字段；真正失步时进入琥珀色 `game_paused` 并待下一局 `DealEvent` 自动恢复。
4. **ADR-004：默认关闭的受控评测自动输入与多层物理级防呆围栏**
   - 决策状态机（`AutoPlayEngine`）与窗口/鼠标适配分离；每次启动默认关闭；叠加 Consent-First 待命队列、`F9`/占用输入/`WindowFromPoint` 遮挡急停、四重防「超级加倍×4」防火墙及孤立白 `×` 弹窗守卫。
5. **ADR-005：DanKS 纯 ONNX Runtime、单遍 `S1` 搜索加速、云端 Model Hub 与冻结包瘦身**
   - 移除实盘包对百兆 PyTorch 的依赖，转向 `onnxruntime` + 单遍回放 O(1) 构建 `PublicRootContext` 的 `S1` 引擎；支持魔搭 Model Hub 零 Token 公开拉取与局间热切换；剥离无引用的 `PySide6/QtOpenGL.pyd` 与 `PySide6/QtNetwork.pyd`，单实例锁改用原生 Win32 Named Pipe + Kernel Mutex。
6. **ADR-006：双机 EMQX E2EE 结算战绩自动同步与本地存储生命周期治理**
   - 在不放宽 `ports/peer_sync.py` 传输白名单的前提下，复用 `win_stats_sync_v1` 分块 E2EE 通道实现结算秒级同步与重连 50 局自动对齐；新增 `StorageLifecycleService` 实现启动温和配额轮转与诊断页可视化空间清理。

## 相关入口

- [协议字段字典](PROTOCOL.md) / [模型后端架构](MODEL_BACKENDS.md) / [跨层集成契约](INTEGRATION_CONTRACT.md)
- [安全与隐私](SECURITY.md) / [诊断与日志](DIAGNOSTICS.md) / [构建指南](BUILD.md) / [全流程验收手册](FULL_VERIFICATION_WORKFLOW.md)
