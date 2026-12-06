# 架构说明

版本：2026-12-04。本文描述当前源码基线的分层架构、生命周期、跨进程边界与核心演进决策（ADR 摘要）。

## 目标与核心不变量

Guance 的主干数据流是：在用户明确授权后读取本机环境中的服务端公开二进制消息，经协议防腐层解析为标准化领域事件，由确定性状态机校验并重建公开局面，再交由隔离的本地模型子进程生成合法候选建议；同时通过可选的整窗视觉与 SQLite 存储支撑手牌核对、离线案例复算及战绩遥测。

系统架构严格维护以下八项工程不变量：

1. **领域层零外部依赖**：`domain/` 不依赖 PySide6/Qt、Windows API、OpenCV、采集进程、SQLite 或 NumPy/PyTorch；
2. **单向控制与视图隔离**：QML 仅声明布局与绑定属性，不解析原始报文、不操作代理/证书、不加载权重、不承载业务规则；
3. **协议与状态职责分离**：采集器只产出有界字节帧，协议层只做受限语法与核心形状解码，牌局合法性由 `GameState` 独立裁定；
4. **故障闭合（Fail-Closed）与零隐式降级**：未知强状态命令、座位冲突、过期版本或模型异常时立即暂停本局推荐（`game_paused` / `unavailable`），绝不猜测状态或静默回退至规则出牌；
5. **隐私最小化**：对手隐藏手牌仅允许在离线一致性核验中短暂使用，严禁穿过实时观测契约、ViewModel、模型输入、SQLite 库或诊断日志；
6. **网络接管可逆自愈**：证书与系统代理操作必须具备显式用户同意（`consent=True`），持久租约（`ProxyLeaseStore`）确保正常停止与崩溃重启均遵循“先核验归属恢复代理、再停采集进程”；
7. **受控评测自动输入默认关闭**：每次启动时自动续局与经典房受控自动出牌均强制默认关闭；仅在用户为当次运行显式开启时，经独立视觉核验、手牌槽位比对与多重防误触门禁后执行受控点击，遇 `F9`、占用输入、失窗或任何歧义弹窗即刻停止/暂停（完整边界见 [AGENTS.md](../AGENTS.md)）；
8. **模型分数非胜率**：不同模型后端的原始打分通过 `score_kind` 严格区分物理量纲，UI 绝不将其展示或混比为经过校准的胜率。

## 六边形分层（Ports & Adapters）

```text
Composition Root (bootstrap.py / __main__.py)
  ├─ 单实例锁、持久代理租约恢复、local_data 与 QML 缓存环境初始化
  └─ 集中装配 Controller、ModelCatalog、SqliteWinStatsStore 与可选视觉/输入桥接
        │
        ▼
Presentation (presentation/)
  ├─ QML 极简深/浅色战术 HUD（Main / Assistant / Stats / Settings / Diagnostics / FloatingAdviceWindow）
  ├─ GuanceViewModel（跨线程深拷贝 + Qt QueuedConnection 意图与属性总线）
  ├─ presenters.py / formatting.py（无 Qt 依赖的纯数据投影）
  └─ hand_session.py / rematch_session.py / autoplay_session.py（Qt 事件与窗口观察桥接）
        │ Qt Signals / Properties / DTO
        ▼
Application (application/)
  ├─ GuanceController（会话、采集、多模型分派与回放调度编排）
  ├─ ModelService（模型选择代次与生命周期门面）
  ├─ RuntimeService + ProxyLeaseStore（证书、PAC 分流与代理安全启停）
  ├─ AutoPlayEngine / RematchEngine（无 GUI/Win32 依赖的纯确定性控制状态机）
  └─ StatsTelemetryCoordinator / ModelCatalogCoordinator / diagnostics_service / DebugFrameRecorder / case_batch
        │ Contracts & Protocol Ports
        ▼
Ports & Contracts (ports/ + contracts.py + public_state_contract.py)
  ├─ ports/capture.py、ports/model.py、ports/vision.py（纯标准库 Protocol 与值对象）
  └─ GameObservation、CanonicalPublicGameView、DeclaredFacts、PublicRecommendationRequestV2、CanonicalAdviceResult
        │
        ▼
Domain (domain/)
  ├─ cards.py / card_counter.py / events.py
  ├─ state.py（GameState 牌桌不变量与进还贡状态） / session.py（SessionEngine）
  └─ hand_matching.py（可见牌面多重集比对） / opening_strength.py（互斥 Disjoint Formula-A 牌力评估） / win_stats.py
        ▲
        │ Adapters (DIP)
Infrastructure (infrastructure/)
  ├─ protocol/      wire.py、live.py（核心严格校验 + 外围字段向前兼容）、replay.py、saved_capture.py
  ├─ capture/       addon.py、supervisor.py、proxy_pac.py、live_subset.py、canonical_capture.py、diagnostics.py
  ├─ model/         client.py、worker.py、catalog.py、providers(fabledan / guandan / marvel_v2)、danks_v3/
  ├─ vision/        window.py、glyphs.py、hand.py、play_buttons.py、rematch.py、incident_snapshots.py
  ├─ windows/       certificate.py、proxy.py、worker_job.py、mouse_input.py、rematch_input.py
  ├─ storage/       db.py、win_stats_repository.py（SQLite Schema v2）
  ├─ training_data/ collector.py、recorder.py、schema.py、validation.py
  └─ hand_cases.py / case_window.py / case_recovery.py / case_archive.py / danks_case_batch.py
```

### 各层核心职责

- **Domain（领域层）**：完全确定性的纯内存逻辑。`GameState` 校验座位、发牌、出牌/过牌、剩余张数、进/还贡（`exchange_status`）与结算顺序；`SessionEngine` 将帧流转换为可观察状态，并在桌面模式下支持单局失步 `game_paused` 后于下一局新 `DealEvent` 自动干净恢复；`opening_strength.py` 实现无共牌重计的 `Disjoint Formula-A` 开局牌力纯函数评估（`< 0.1 ms/hand`）。
- **Ports & Contracts（端口与契约层）**：`ports/` 提供零第三方依赖的 `Protocol` 抽象，阻断应用层对具体基础设施实现的静态耦合；`contracts.py` 与 `public_state_contract.py` 定义不可变跨层契约与严格白名单校验器。
- **Application（应用层）**：编排用例生命周期与跨组件事务。`ModelService` 与 `GuanceController` 通过双重代次（selection generation + client epoch）隔离模型切换；`AutoPlayEngine` 与 `RematchEngine` 将回合去重、加倍模式状态机和暂停判据封装为可离线穷举测试的纯逻辑引擎。
- **Infrastructure（基础设施层）**：承载全部 I/O、进程、OS 与第三方库副作用：
  - **协议防腐**：`protocol/live.py` 对常规对局命令（`3004`/`3005`/`3006`/`3019`）实施核心字段严格形状校验 + 未知外围扩展字段容忍（记入 `SourceMeta.peripheral_fields` 并按局去重输出脱敏 `unknown_protocol_field` 诊断），进还贡强状态命令（`3011`–`3015`）维持全严格校验；
  - **模型隔离**：`model/client.py` 以 `python -I -X utf8` 启动独立 worker 子进程并挂载 Windows Job Object，使用容量为 1 的最新请求队列消除积压；
  - **视觉纵深门禁**：`vision/` 在整窗截图上完成自适应角标识别（含逢人配橙色徽标剥离与炸弹圆角金边去噪）、四重防「超级加倍×4」按钮围栏及结算后统一颜色无关白 `×` 促销弹窗检测；
  - **本地存储**：`storage/` 基于 SQLite（Schema v2）持久化对局战绩、模式对比、牌型分布与开局 `2×` 加倍对账列，支持从旧版 `win_stats.json` 无损自动迁移。
- **Presentation（展示层）**：`presenters.py` 将领域快照投影为 UI 友好的纯字典/列表；`GuanceViewModel` 保证一切后台回调先深拷贝再经 Qt 事件队列更新绑定；QML 严格限定在 PyInstaller 白名单模块内（`QtQuick`、`QtQuick.Controls.Basic`、`QtQuick.Layouts`、`QtQuick.Window` 与 Canvas，详见 [UI 验收标准](UI_ACCEPTANCE.md)）。

## 会话与界面生命周期

```text
idle
  → preparing → starting → waiting → connected
  → confirming_seat / waiting_start
  → ready ⇄ thinking
  → ended / settled ──(下一局 DealEvent)──→ confirming_seat / ready
  ↘ game_paused（单局同步异常，琥珀告警并暂停自动出牌）──(下一局 DealEvent)──→ confirming_seat / ready
  ↘ error（证书/代理冲突/模型错误） / stopping → stopped
```

- **启动顺序**：单实例检查 → 恢复遗留代理租约 → 核验配置与证书状态 → 获取显式用户同意 → 启动 `mitmdump` helper 并等待监听就绪 → 开启本地 PAC 分流并写入持久代理租约 → 等待牌桌连接。
- **停止顺序**：校验系统代理归属并恢复用户原代理快照 → 释放租约 → 停止 `mitmdump` helper → 作废在途推理请求并关闭模型 worker 与视觉会话。

## 进程与数据安全边界

```text
SourceFrame (bytes, 仅限 capture/protocol)
  → ProtocolEvent (含脱敏 SourceMeta)
  → GameState (内部权威牌桌状态)
  → GameObservation / CanonicalPublicGameView + DeclaredFacts (仅本人手牌 + 公开事实)
  → JSON Lines IPC (上限 2 MiB, worker 隔离进程)
  → CanonicalAdviceResult (校验 session_id + game_id + state_version + request_id 及本人手牌归属)
```

- 主进程承载 Qt 事件循环、控制器、SQLite 与轻量 OpenCV 帧检测；模型推理在独立 worker 子进程运行（DanKS 分区预计算支持冻结态 `multiprocessing.freeze_support()`）；网络采集在独立 `mitmdump` helper 进程运行，仅向管道输出目标域名的有界服务端 WebSocket 帧。
- 运行时产生的一切本地状态默认收敛于 `<app_base_dir>/local_data/`（可通过 `GUANCE_DATA_DIR` 重定向），与源码树及只读打包资产严格分离。

## 构建边界

- 主程序构建规格为 [Guance.spec](../Guance.spec)，受控构建器 `scripts/build_release.py` 支持完整采集包、`--exclude-capture-runtime` 离线评估包、`--profile danks-cpu` 实桌便携包（校验 4 个外部牌规文件哈希）以及 `--profile marvel-gpu` 本机评估包。
- 独立窗口手牌核对工具构建规格为 [HandReview.spec](../HandReview.spec)，仅打包 `hand_preview.py` 与 `hand_glyphs.json`，排除 Torch 及全部 QtQuick/QML 模块。

## 关键架构演进记录（ADR 摘要）

1. **ADR-001：多模型防腐门面与 DanKS V3 实盘接入**
   - *背景*：早期仅支持 NumPy `FableDan`，后续引入需要完整动作历史证明的 `guandan_marvel_v2` 以及面向实盘 Top-10 候选检索排序的 `danks_v3`。
   - *决策*：通过 `ModelService` + `ProviderRegistry` + `PublicRecommendationRequestV2`（携带显式 `DeclaredFacts`）解耦模型家族；每个后端独立校验自身 manifest `classification/readiness` 与输出 `score_kind`，任何加载或语义失败严格 fail-closed，禁止跨模型回退。
2. **ADR-002：本地便携 `local_data/` 收敛与 SQLite Schema v2 演进**
   - *背景*：早期散落于系统用户应用数据目录的缓存与平面 JSON 战绩文件不利于多版本隔离验收、崩溃恢复与多维统计查询。
   - *决策*：默认将配置、CA 目录、模型 catalog、日志、QML 缓存（禁用全局 RHI 缓存）统一收敛至 `<app_base_dir>/local_data/`（支持 `GUANCE_DATA_DIR` 隔离覆盖）；战绩存储由平面 `win_stats.json` 自动幂等升级至 SQLite `guance.db`（Schema v2，含对局明细、模式对比与开局加倍对账列）。
3. **ADR-003：协议核心严格校验 + 外围扩展字段向前兼容 + 单局 `game_paused` 自愈**
   - *背景*：游戏客户端小版本常在常规命令（如 `3005`/`3006`）追加非语义外围标记字段，全字段硬拒判会导致整场对局中断且旧悬浮窗静默卡死。
   - *决策*：对常规命令锁死核心业务字段形状与范围、安全忽略并脱敏记录未知外围字段；对真正失步或不支持变体（如抗贡）触发显式琥珀色 `game_paused` 告警并联动暂停自动出牌，待下一局 `DealEvent` 自动恢复。
4. **ADR-004：默认关闭的受控评测自动输入与物理级视觉防呆围栏**
   - *背景*：实盘评测需要验证模型闭环表现，但直接 GUI 自动化存在误触高倍率按钮（「超级加倍×4」）或充值弹窗的高风险。
   - *决策*：将回合决策状态机（`AutoPlayEngine`）与窗口/鼠标适配完全分离；每次启动强制默认关闭；开启后叠加 `F9`/占用输入/失焦硬急停、手牌槽位二次复核、四重防「超级加倍×4」几何与色彩防火墙，以及仅允许点击孤立右上白 `×`（严禁触碰任何 CTA）的弹窗守卫。

## 相关入口

- [协议字段字典](PROTOCOL.md)
- [模型后端架构](MODEL_BACKENDS.md)
- [跨层集成契约](INTEGRATION_CONTRACT.md)
- [安全与隐私](SECURITY.md)
- [诊断与日志](DIAGNOSTICS.md)
- [自动训练数据契约](TRAINING_DATA.md)
- [构建指南](BUILD.md) / [功能验收标准](ACCEPTANCE_STANDARD.md)
