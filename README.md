# 掼策 Guance

**面向 Windows 10/11 x64 的本地牌局状态重建、多模型 ONNX/S1 候选建议、双机加密协同与受控评测桌面工具。**

Guance 在用户明确授权的本机环境中读取服务端公开牌局消息，将二进制记录转换为可校验的领域事件与公开局面，再由本地隔离推理子进程（支持 `danks_v5` 纯 ONNX Runtime + 双排原生单图合并 `S1` 引擎、`danks_v4`、`danks_v3`、`fabledan`、`guandan_marvel_v2` 等显式模型包，以及魔搭 Model Hub 云端增量热切换）给出合法候选建议；同时配套提供整窗视觉手牌核对、离线案例复算、本地 SQLite（Schema v7）战绩与豆子经济学统计、双机 EMQX TLS + E2EE 结算战绩实时自动同步、多机数据包合并与本地存储空间治理。

默认启动状态下**一切游戏自动输入均处于关闭状态**，推荐仅作为建议展示，只有经观察确认的真实牌桌动作才会推进内部牌局状态。仅在用户于授权评测环境中为当次运行显式开启时，才在严格故障闭合（fail-closed）与硬件级急停护栏下开放两项受控评测操作（结算续局与经典房受控自动出牌，详见下方[功能与安全边界](#功能与安全边界)及 [AGENTS.md](AGENTS.md)）。

> **本地 experimental / evaluation-only 候选，不是商业发行版（`production_ready=false`、`REDISTRIBUTION_NOT_AUTHORIZED`）。**
> - **模型与运行时**：支持数据驱动的模型目录（`ModelCatalog`）、事务化显式切换与云端增量热更新（`ModelHubSyncService`）；`danks_v5`（纯 ONNX Runtime + 单图合并 `S1` 引擎 `danks.v5.dual_native_s1.v1` + `BladeHealthMonitor` 算力熔断保护）及 `danks_v4` / `danks_v3` 无需在目标机安装 PyTorch 即可原生运行；`fabledan`（NumPy）保持轻量基线兼容；`guandan_marvel_v2` 支持离线 `confirmed_decision` 及 `auto → GPU/CPU` 设备策略。任何模型分数均**不是经过校准的胜率**，且加载/推理失败绝不静默切换至其他模型或规则出牌。
> - **交付形态区分**：源码开发环境、`danks-onnx` 完整绿色包（`.\ops.ps1 pack-full`）、免权重云端瘦客户端（`.\ops.ps1 pack-thin`）、`danks-cpu` / `marvel-gpu` / `no-capture` 评估包与独立单文件 `掼策手牌核对.exe`（`HandReview.spec`）具有不同组件边界，权威状态见 [项目状态与能力矩阵](docs/PROJECT_STATUS.md)。

## 导航

- [功能与安全边界](#功能与安全边界)
- [项目状态与能力矩阵](docs/PROJECT_STATUS.md)
- [快速开始](#快速开始)
- [统一运维控制台（ops.ps1）](#统一运维控制台opsps1)
- [技术栈](#技术栈)
- [架构与数据流](#架构与数据流)
- [报文如何变成牌局](#报文如何变成牌局)
- [牌码与座位](#牌码与座位)
- [本地模型后端与云端热更新](#本地模型后端与云端热更新)
- [双机加密协同与战绩同步](#双机加密协同与战绩同步)
- [界面、视觉热路径与存储治理](#界面视觉热路径与存储治理)
- [配置与本地数据](#配置与本地数据)
- [测试与构建](#测试与构建)
- [目录与阅读路线](#目录与阅读路线)
- [已知限制](#已知限制)
- [贡献与第三方说明](#贡献与第三方说明)
- [文档分层索引](#文档分层索引)

## 功能与安全边界

| 模块 | 提供的能力 | 安全与行为边界（不代表什么） |
|---|---|---|
| 实时协议解析 | 校验二进制聚合、核心字段形状与命令变体，容忍已登记命令的未知外围扩展字段并脱敏记志 | 不是通用协议探测器；核心字段不匹配或未知强状态变体立即拒判 |
| 安全状态重建 | 校验行动者、实体牌、剩余张数、进还贡、倍数百叶窗与公开动作顺序；单局失步进入 `game_paused` 并在新局发牌自动恢复 | 不能凭空补齐丢失消息，绝不猜测或暴露对手隐藏手牌 |
| 多模型与 S1 推理 | 独立子进程加载显式模型包（`danks_v5` / `danks_v4` / `danks_v3` / `fabledan` / `marvel_v2`），支持单遍回放 `S1` 搜索、算力熔断监测与 `--self-test-model` 免开局体检 | `score`（Q 值 / 路径分 / selector logit）均非胜率承诺；绝不静默回退模型 |
| 黑曜石战术 HUD | 深/浅色四页主窗口（对局助手、战绩统计、设置、诊断）、`380px` 未开局候场舱、十字空间方位牌桌、极静记牌器与同步浮窗 | QML 不含业务规则；`--frozen-smoke` 成功不等于实盘推荐已验证 |
| 视觉零拷贝与核对 | 只读零拷贝帧契约、同帧跨线程 `HandReader` 单飞（Singleflight）去重、牌桌边界定位复用、有界案例归档与最高 8 例离线复算 | 遮挡、叠牌、缩放未稳或角标不确定时返回等待，不强猜牌面 |
| 双机加密联机同步 | 基于 EMQX TLS + E2EE 的双槽房间（`1房`–`4房`/单机模式）在线发现、RTT 探测与 `win_stats_sync_v1` 脱敏结算战绩实时自动同步（重连自动补齐最近 50 局） | 默认模式严格阻断一切手牌/候选/Cookie 键；`eval_obs` 仅限显式 `GUANCE_OFFLINE_EVAL_SYNC=1` 授权评测环境且永不落盘 |
| 受控评测输入 | **每次启动默认关闭**；仅在用户为当次运行显式开启（含未启动采集时的 Consent-First 待命队列）后执行受控操作 | `F9` / 按键占用 / 外部切窗 / 遮挡即停；绝不点「超级加倍x4」或充值/广告 CTA；歧义态一律暂停人工接管 |
| 采集、存储与治理 | 显式同意后写当前用户证书与 PAC 分流代理，持久租约逆序恢复；SQLite（Schema v7）覆盖索引战绩库、公开牌谱录制与本地存储空间治理 | 不重放请求、不篡改流量；绝不记录/导出 Cookie、Authorization、CA 私钥或隐藏手牌 |

**受控评测自动输入红线（完整条款以 [AGENTS.md](AGENTS.md) 与 [安全说明](docs/SECURITY.md) 为准）：**

1. **结算自动续局（Settlement Rematch）**：每次启动默认关闭。用户显式确认经典场次与条款并开启后，每局结算画面经模板核验最多点击 1 次「再来一局」；遇 `F9`、手动移动鼠标或目标窗口丢失立即停止。
2. **受控评测自动出牌（Controlled Evaluation Auto-Play）**：每次启动默认关闭（未启动采集时点击自动连打仅排队单次待命标记并走同一 Consent-First 授权流，取消授权或报错即刻清空）。开启后（遇 `F9`、按住鼠标/键盘、`SendInput` 前 `WindowFromPoint` 命中点被遮挡或焦点切至外部窗口立即停止；焦点落在 Guance 自身窗口时安全挂起于 `waiting_foreground` 不发输入，无人值守同进程族非置顶 `WeChatAppEx.exe` 抢焦仅在通过六重硬门禁复验后才允许归还焦点），仅在经核验的经典房本人正常回合经手牌槽位比对后通过 `SendInput` 选牌并点击已核验「出牌」或合法「不出」；开局加倍每局最多处理 1 次（默认 `selective_2x`：仅当已确认 27 张无进还贡经典房起手牌满足确定性 Formula-A 阈值、且通过 2 帧坐标稳态与四重防「超级加倍x4」视觉防火墙后才点左区橙色「加倍x2」，任何歧义、灰态、进还贡或坐标不稳一律 fail-closed 降级点「不加倍」，**绝不点击「超级加倍x4」**）；连续自动模式下每局结算最多关闭 3 次经核验广告/买豆促销窗右上角孤立白 `×`（绝不点任何购买/充值/奖励/广告 CTA），单排经典房点击「换桌」，双排组队结算（`verified_team_settlement`）按自动队长检测点击「换对手」（队长）或「再来一局」（队员/未确认时 fail-closed），每局最多允许 1 次有界重试。进还贡选牌、叠放手牌、画面遮挡、逢人配弹窗未决及退出/奖励/支付确认/豆子不足/未知弹窗一律暂停等待人工接管。

## 快速开始

### 1. 准备环境

需要 **Python 3.12 x64**。以下命令在仓库根目录执行，使用 [pyproject.toml](pyproject.toml) 安装固定依赖（含开发测试、OpenCV 视觉识别与 ONNX Runtime 推理依赖）：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,vision,onnx,packaging]"
.\.venv\Scripts\python.exe -c "import sys, struct; assert sys.version_info[:2] == (3, 12); assert struct.calcsize('P') * 8 == 64"
.\.venv\Scripts\python.exe -m guance --version
```

### 2. 启动界面与命令行入口

```powershell
.\.venv\Scripts\python.exe -m guance
```

首次启动请先阅读授权说明，未勾选同意不会安装证书或修改系统代理。查看静态演示可在未开局候场卡点击「先看看界面 ›」进入离线演示模式。独立手牌核对预览器可通过 `.\.venv\Scripts\guance-hand-review.exe`（或 `python -m guance.hand_preview`）启动。

**CLI 专项入口（`src/guance/__main__.py`）：**
- `--self-test-model [--model-id <ID>]`：免开局真机模型体检，验证当前或指定模型子进程加载、前向推理与 `S1` 引擎健康度。
- `--frozen-smoke [--smoke-state default|demo|unavailable|error] [--smoke-theme system|light|dark] [--smoke-report JSON] [--screenshot PNG]`：包验收用的有界无网络 Qt/QML 启动检查，不创建业务控制器、不改代理或证书。
- `--case-batch <ZIP...> --case-batch-report <JSON>`：对最多 8 个本地手牌诊断归档包执行离线 DanKS 复算对账。
- `--hand-review-replay <MANIFEST> --hand-review-report <JSON>` / `--rematch-audit <MANIFEST> --rematch-report <JSON>`：本地视觉与续局离线回放审计入口。

## 统一运维控制台（`ops.ps1`）

仓库根目录提供兼容 Windows PowerShell 5.1 与 PowerShell 7+ 的交互式 TUI / CLI 一体化控制台 [ops.ps1](ops.ps1)：

```powershell
.\ops.ps1                 # 启动交互式深色战术运维面板
.\ops.ps1 list            # 列出全部 12 项标准运维指令
.\ops.ps1 publish         # 校验并一键发布当前激活 ONNX 模型至魔搭 Model Hub
.\ops.ps1 pack-thin       # 构建免权重云端瘦客户端 release\Guance（内置 model_hub / emqx 预设）
.\ops.ps1 pack-full       # 构建内置当前激活 ONNX 模型的离线完整绿色包
.\ops.ps1 emqx probe --ping # 检测双机 EMQX TLS 握手与队友端到端加密 RTT
.\ops.ps1 data export     # 导出多机脱敏增量战绩与牌谱数据包
.\ops.ps1 review --latest # 只读增量分析 local_data\replays 最新实战牌谱
.\ops.ps1 test            # 运行快速编译、ModelHub、打包契约、架构边界与 diff 门禁
```

## 技术栈

基础依赖版本以 [pyproject.toml](pyproject.toml) 为准：

| 技术 | 当前固定版本或形式 | 在项目中的职责 |
|---|---|---|
| Python | `>=3.12,<3.13`，x64 | 编排、协议、领域状态、隔离 worker 子进程与存储治理 |
| PySide6 + QtQuick/QML | `6.11.1`（Controls Basic 精简子集） | 黑曜石深/浅色四页战术 HUD 主窗与同步双列浮窗（打包剔除无引用的 `QtOpenGL.pyd`/`QtNetwork.pyd`） |
| ONNX Runtime | `1.32.0`（`[onnx]` 依赖） | `danks_v3` / `danks_v4` / `danks_v5` 零 PyTorch 高性能 CPU 原生推理 |
| NumPy | `2.3.5` | FableDan 本地推理、单遍 `S1` 特征编码、只读图像矩阵与数值计算 |
| OpenCV (`[vision]`) | `opencv-python==4.13.0.92` | 牌桌边界定位复用、手牌角标单飞 OCR、四重防超级加倍按钮与结算弹窗模板检测 |
| SQLite3 | Python 标准库（WAL + Schema v7） | `guance.db` 复合覆盖索引战绩库、场次豆子经济学、开局加倍对账与遥测聚合 |
| paho-mqtt + cryptography | `>=2.1,<3.0` / `>=44.0,<47.0` | 双机 EMQX TLS 连接与端到端 AEAD 加密通信、分块传输及防重放校验 |
| go-mitmproxy / mitmdump | 外部准备的轻量采集 helper | 授权环境中的目标域名 PAC 分流与服务端 WebSocket 只读采集 |
| pywin32 | `311`，仅 Windows 安装 | 当前用户证书存储、WinINet 代理、单实例命名管道/互斥体、窗口句柄与受控 `SendInput` |
| PyInstaller + py7zr | `6.21.0` / `>=1.0` | `Guance.spec`（onedir 多 profile + 7z LZMA2 归档）与 `HandReview.spec`（单文件）打包 |
| pytest | `9.1.1`（`[dev]` 依赖） | 领域、协议、模型、视觉、双机加密、存储治理、架构边界与离屏 QML 验收回归 |

## 架构与数据流

项目采用**六边形架构（Ports & Adapters）+ 显式组合根（`bootstrap.py`）**：

```mermaid
flowchart LR
    A["授权采集 helper"] --> B["SourceFrame"]
    B --> C["协议防腐层 (protocol/live.py)"]
    C --> D["领域事件 & LiveSubset"]
    D --> E["SessionEngine / GameState"]
    E --> F["CanonicalPublicGameView + DeclaredFacts"]
    F --> G["ModelService / InferenceClient"]
    G --> H["隔离模型子进程 (danks_v5 ONNX+S1 / v4 / v3 / fabledan)"]
    H --> I["CanonicalAdviceResult (单次校验复用)"]
    E --> J["GuanceController + 协调器"]
    I --> J
    J --> K["SQLite 战绩库 (Schema v7) & 公开牌谱"]
    K <--> Q["PeerWinStatsSync (EMQX E2EE 结算同步)"]
    J --> L["GuanceViewModel / Presenters"]
    L --> M["QML 黑曜石战术 HUD 主窗 & 浮窗"]
    N["只读零拷贝窗口帧 (window.py)"] --> O["共享 HandReader 单飞去重 & 牌桌边界复用"]
    L --> O
    O -. "默认关闭；仅显式开启且核验通过时" .-> P["受控 SendInput"]
```

完整的分层职责、生命周期、进程边界与架构演进决策（ADR 摘要）见 [架构说明](docs/ARCHITECTURE.md)；跨层 DTO 与 IPC 协议见 [跨层集成契约](docs/INTEGRATION_CONTRACT.md)。

## 报文如何变成牌局

完整偏移、wire 类型、进还贡命令（`3011`–`3015`）及证据等级以 [协议字段字典](docs/PROTOCOL.md) 为准：

| command | 用途 | 关键 body 字段与边界 |
|---|---|---|
| `3001` | 发牌 | `1` 数量、`2` packed 手牌、`3` 首家提示 scalar、`4` 级牌、`6.3` 嵌套路径 |
| `3003` | 牌桌倍率快照 | 各座位实时加倍倍数证据，驱动场次风险与双排加倍评估 |
| `3004` | 首出 | `1` 首家 scalar（支持外围扩展字段容忍与脱敏记录） |
| `3005` | 出牌 | `2` 行动者、`3` 下一位、`4` 牌型、`5` 余牌、`6` 本次数量、`7` packed 出牌、`9` 倒计时 `1..120` |
| `3006` | 过牌 | `2` 行动者、`3` 下一位、`4` 重置标记、`5` 倒计时 `1..120` |
| `3008` | 结算 | `3` packed 名次、豆子增减与结算倍率（对手手牌仅限离线一致性核验，不入实时观测） |
| `3011`–`3015` | 进贡/还贡/抗贡 | 强状态流转命令，保持严格结构校验；抗贡或不支持的交换变体 fail-closed |
| `3019` | 座位辅助证据 | `2` 候选座位、`3` 嵌套牌引用；缺 `3019` 时可结合首手牌或视觉回合信号交叉确认 |

## 牌码与座位

实体牌使用 16 位整数区分两副牌中的物理单牌：`code = (copy_index << 8) | (suit_code << 4) | rank_code`（`copy_index` 为 `0/1`；花色 `1..4` 对应黑红梅方，`1..13` 对应 `A..K`；大小王 `suit_code=0, rank_code=14/15`）。绝对座位为 `0..3`，对家为 `(my_seat + 2) % 4`；座位未确认或证据冲突时暂停推荐。

## 本地模型后端与云端热更新

所有模型均通过 `ModelService` → `InferenceClient` → 独立隔离 worker 子进程运行，结果强绑定 `(session_id, game_id, state_version, request_id)`：

1. **`danks_v5`（`DanksV5Provider`）**：主力纯 ONNX Runtime 后端，支持全动作集打分与双排原生单图合并 `S1` 引擎（`danks.v5.dual_native_s1.v1`，单遍历史回放 O(1) 构建 `PublicRootContext`），内置 `BladeHealthMonitor` 监控 CPU 慢速与紧急熔断并在算力严重吃紧时建议本局结束后安全停机。
2. **`danks_v4` / `danks_v3`**：支持 ONNX Runtime 零 Torch 推理（`danks_v3` 同时兼容 legacy PyTorch `.pt` 模型包），基于 `PublicRecommendationRequestV2` 输出候选并经手牌归属与压牌合法性二次复验。
3. **`fabledan`（`FableDanProvider`）**：纯 NumPy `.npz` 推理（`allow_pickle=False`），零深度学习框架依赖。
4. **`guandan_marvel_v2`**：离线 `ConfirmedDecision.v1` 评估后端，支持 `auto` / `cpu` / `cuda` 设备策略。
5. **云端模型源增量同步（`ModelHubSyncService`）**：配置 `model_hub.json` 后支持后台校验远端最新模型清单、块级复用下载、`SHA256SUMS` 校验及局间无感热切换。

## 双机加密协同与战绩同步

- **零配置 EMQX TLS + E2EE 通道**：通过未跟踪的 `emqx_preset.json`（支持 DPAPI 与便携密文封装，绝不明文落盘）建立双槽房间（`1房`–`4房` 或 `单机模式` 一键切换），所有载荷在客户端本地完成 AEAD 加密、主题 AAD 绑定与重放窗口校验，Broker 永不可见明文。
- **结算战绩实时自动同步（`PeerWinStatsSyncCoordinator`）**：在不改动传输层严格白名单（`TRANSPORT_MESSAGE_TYPES` / `FORBIDDEN_PAYLOAD_KEYS`）的前提下，复用 `win_stats_sync_v1` E2EE 分块通道：
  - 单局结算完成后后台守护线程异步推送本机原生脱敏摘要（自动剥离本地路径，零手牌、零候选、零凭据）；
  - 首次连通或断线重连进入 `"connected"` 时按 `(room_id, peer_device_id)` 防抖自动补齐最近 `50` 局脱敏战绩；
  - 对端收到后执行 fail-closed 校验（`<= 256 KiB`、禁一切违禁键、强校验 `device_id == sender_id`）与单调幂等合入，实时刷新顶栏与战绩页「全部设备」统计。

## 界面、视觉热路径与存储治理

- **P0 客户端热路径去重与瘦身**：
  1. `window.py:image_rgb()` 产出 C-contiguous 只读帧（`writeable=False`），消除 `LiveHandPresenter.offer_frame()` 与 `AutoPlaySession` 在 Qt 主线程的每帧多处 `2.76~6.2 MB` 冗余数组拷贝（离线可变测试缓冲自动保留 `.copy()` 兜底）；
  2. `locate_table_bounds()` 与共享 `HandReader.read()` 基于直接持有只读帧引用的有界 `deque(maxlen=2)` + `entry.frame is frame` + `threading.Event` 实现跨线程 **Singleflight** 单飞去重（根绝内存地址复用脏命中，`1280×720` `myTurn` 同帧双线程视觉总耗时实测降低 `-37.9%`）；
  3. `GuanceViewModel` 按 `source` 字典身份缓存已校验推荐对象，将主线程三处重复反序列化与合法性校验合并为 `1` 次，`InferenceClient.submit()` 消除多余 `from_dict(to_dict())` 往返；
  4. 打包过滤剔除全仓零引用的 `PySide6/QtOpenGL.pyd` 与 `PySide6/QtNetwork.pyd`（减重约 `9.27 MiB`，完整保留 `Qt6OpenGL.dll`/`Qt6Network.dll`/`Qt6Multimedia.dll`），单实例锁采用原生 Win32 Named Pipe + Kernel Mutex。
- **本地存储生命周期治理（`StorageLifecycleService` + 诊断页 `storageGovernanceCard`）**：
  - 启动后后台温和轮转非活跃旧抓包（>7 天或 >`128 MiB`）、超额历史滚动日志（>`32 MiB`）、旧事故图（>14 天或 >`32 MiB`）与过期 `.hub_staging`（>24h），绝不自动删除 `model_hub_repos` 或任何模型包；
  - 诊断页可视化展示「核心战绩与回放（受保护）」「保留模型（当前+备用）」「可释放空间」，提供一键清理临时缓存与清理退役旧模型（始终保留当前激活 + 至少 1 套最新可运行备用模型）。

## 配置与本地数据

运行时生成数据默认收敛在 `<应用根目录>/local_data/`（受 [.gitignore](.gitignore) 严格排除，可通过 `GUANCE_DATA_DIR` 覆盖）：

| 路径 / 环境变量 | 含义与安全要求 |
|---|---|
| `local_data/` / `GUANCE_DATA_DIR` | 默认本地运行数据根目录，严禁提交至 Git 或随发布包分发 |
| `local_data/data/guance.db` | SQLite（**Schema v7**，WAL + 复合覆盖索引）多设备对局战绩、场次净豆、加倍风险与回合遥测库 |
| `local_data/replays/` | 脱敏公开牌谱记录，支持多机合并与 `.\ops.ps1 review` 离线战术复盘 |
| `local_data/config/preferences.json` & `device.json` | 主题、分屏、窗口布局、联机房号偏好与本机匿名设备标识 |
| `local_data/config/emqx_preset.json` & `model_hub.json` | 双机 E2EE 联机预设与云端模型源配置（含密文封装，严禁提交 Git） |
| `local_data/config/mitmproxy/` | 本机 CA 证书材料，**严禁提交或外发私钥** |
| `local_data/models/catalog/` & `active_model.json` | 本地模型包目录与事务化激活选择记录 |
| `local_data/hand-cases/` & `diagnostics/autoplay_incidents/` | 有界手牌核对案例归档与自动出牌暂停现场脱敏快照 |
| `local_data/logs/` & `local_data/exports/` | 有界轮转日志 `guance.jsonl`、脱敏诊断包、多机数据包与战绩 CSV |

## 测试与构建

```powershell
# 语法与字节码编译检查
python -B -m compileall -q src tests scripts tools

# 核心分层回归测试
python -B -m pytest -q tests/protocol tests/domain
python -B -m pytest -q tests/infrastructure tests/architecture/test_import_boundaries.py
python -B -m pytest -q tests/model tests/vision
$env:QT_QPA_PLATFORM = 'offscreen'
python -B -m pytest -q tests/presentation tests/ui_acceptance
python -B -m guance --frozen-smoke --smoke-theme dark --smoke-state demo
git diff --check
```

打包构建推荐直接通过 `.\ops.ps1 pack-thin`（云端瘦包）或 `.\ops.ps1 pack-full`（内置当前激活 ONNX 模型的完整包）执行，底层受控包装器为 `scripts/build_release.py`（详见 [构建指南](docs/BUILD.md) 与 [全流程验收手册](docs/FULL_VERIFICATION_WORKFLOW.md)）。

## 目录与阅读路线

```text
src/guance/
  __main__.py                  CLI 入口分派（GUI、worker、--self-test-model、离线复算与回放审计）
  bootstrap.py                 显式组合根（原生单实例锁、代理自愈、共享 HandReader、联机/模型源/存储维护装配）
  config.py                    local_data 路径与用户偏好原子读写
  contracts.py                 跨层版本化不可变契约与请求/结果校验
  public_state_contract.py     V2 公开+本人规范化牌局契约
  domain/                      牌码、事件、状态机、会话引擎、手牌匹配、Formula-A 开局牌力、牌桌经济学、战绩模型
  ports/                       capture / model / model_hub / peer_sync / vision 纯标准库端口协议与安全护栏
  application/                 控制器、ModelService、RuntimeService、AutoPlayEngine、双机同步/战绩同步/统计/算力监控协调器
  infrastructure/
    protocol/                  wire 原语、实时聚合解析（含外围字段向前兼容）、历史/离线抓包读取
    capture/                   采集 addon、进程监管、PAC 分流、LiveSubset 适配、规范化转换
    model/                     InferenceClient、worker、ModelCatalog、ModelHubSync、fabledan / danks_v3 / v4 / v5 / marvel_v2
    sync/                      AEAD 端到端加密编解码、预设密封存储（DPAPI/便携密文）与 EMQX TLS 分块传输
    vision/                    只读零拷贝取帧、牌桌边界复用、单飞手牌 OCR、四重防超级加倍按钮、结算与弹窗白 × 检测
    windows/                   证书、系统代理、Job Object、窗体贴靠置顶与受控 SendInput 点击适配
    storage/                   SQLite Schema v7（db.py）、战绩遥测仓储、多机数据包导入导出、公开牌谱与存储空间治理（lifecycle.py）
    training_data/             后台训练样本录制与 Schema 校验
  presentation/                GuanceViewModel（含建议校验缓存）、纯函数 presenters、会话桥接与黑曜石 QML 视图
tools/match_review/            只读实战牌谱增量分析与分片复盘报告工具
scripts/                       构建发版、ONNX 导出与打包、UI 导演台预览截图及多阶段验收脚本
ops.ps1                        统一交互式 TUI / CLI PowerShell 运维控制台
```

## 已知限制

- 历史回放解析（`replay.py`）因旧版 metadata 级牌字段尚未核实，不自动产出 `DealEvent`。
- 模型权重、应用图标、`emqx_preset.json` / `model_hub.json` 与采集运行时不是源码克隆后自动具备的资产。
- 抗贡、歧义逢人配声明、跨连接上局结果与未建模玩法变体保持 fail-closed（单局暂停或返回 `unavailable`），不靠猜测兼容。
- 离屏 Qt 测试与录像回放不能替代目标机真实窗口、DPI 缩放、多显示器、杀毒软件及系统代理环境的现场联调。
- 仓库根未附开源许可证，第三方组件与模型权重的再分发权利未确认（`REDISTRIBUTION_NOT_AUTHORIZED`）。

## 贡献与第三方说明

修改前请阅读 [AGENTS.md](AGENTS.md) 与 [架构说明](docs/ARCHITECTURE.md)，保持层间依赖方向，不为通过测试而削弱断言或放宽安全红线，并按 [验收标准](docs/ACCEPTANCE_STANDARD.md) 记录通过、失败、跳过与未验证项。严禁提交模型权重、真实抓包、CA 私钥、联机预设密文、账户凭据或个人运行数据。

上游 FableDan 保留 [许可证](src/guance/infrastructure/model/fabledan_vendor/FABLEDAN_LICENSE) 与 [revision](src/guance/infrastructure/model/fabledan_vendor/FABLEDAN_REVISION)；DanKS vendored 组件保留 `danks_v3` / `danks_v4` / `danks_v5` 下的 `vendor_manifest.json` 哈希清单。完整清单见 [第三方依赖与再分发](docs/THIRD_PARTY_AND_REDISTRIBUTION.md)。

## 文档分层索引

### 1. 现行核心权威文档（以此为准）

| 文档 | 定位（Diátaxis） | 内容范围 |
|---|---|---|
| [AGENTS.md](AGENTS.md) | 治理与红线 | 项目所有权、受控自动输入授权边界、双机评测例外红线与单主代理工作流 |
| [项目状态与能力矩阵](docs/PROJECT_STATUS.md) | 状态总览 | 各阶段里程碑、能力验证矩阵、交付包分类与产品边界 |
| [架构说明](docs/ARCHITECTURE.md) | 架构阐释 | 六边形分层、生命周期、进程/IPC、双机 E2EE、视觉零拷贝单飞、Schema v7 与 ADR 摘要 |
| [模型后端架构](docs/MODEL_BACKENDS.md) | 架构与参考 | `ModelService`、`ModelCatalog`、`danks_v3/v4/v5` / `fabledan` / `marvel_v2` 防腐契约与选择事务 |
| [跨层集成契约](docs/INTEGRATION_CONTRACT.md) | 接口参考 | 核心不可变 DTO、ViewModel 信号总线、视觉/联机/云端端口与 Worker IPC |
| [安全与隐私](docs/SECURITY.md) | 安全基线 | 证书与分流代理恢复、双机 E2EE 白名单、存储保护集、受控自动输入护栏与提交前审查 |
| [用户使用说明](docs/USER_GUIDE.md) | 用户指南 | 未开局候场舱、四页黑曜石 HUD、双机联机与多设备战绩、云端模型同步、存储空间清理与排障 |
| [诊断与日志](docs/DIAGNOSTICS.md) | 运维参考 | `local_data` 资产、SQLite Schema v7、存储空间治理、多机数据包、实战复盘工具与错误码速查 |
| [构建指南](docs/BUILD.md) / [发布说明](docs/RELEASE.md) | 操作指南 | `ops.ps1` 一键瘦包/完整包构建、多 profile 打包、`HandReview.spec` 与回滚 |

### 2. 专项子系统参考与验收手册

| 文档 | 内容范围 |
|---|---|
| [协议字段字典](docs/PROTOCOL.md) | 外层聚合、wire 原语、实时命令与进还贡字段、外围扩展容忍与证据等级 |
| [全流程验收手册](docs/FULL_VERIFICATION_WORKFLOW.md) | `L0`–`L7`（`quick` / `standard` / `release`）全链路回归、无 Torch 隔离与冻结包验收标准 |
| [GPU 推理与设备策略](docs/GPU_INFERENCE.md) | `auto`/`cpu`/`cuda` 探测门禁、隔离环境与设备元数据 |
| [离线交付与运行手册](docs/OFFLINE_DELIVERY.md) | 源码/冻结包离线检查、解压运行与回滚操作 |
| [手牌核对说明](docs/HAND_REVIEW.md) | 独立 `掼策手牌核对.exe` 与主程序内嵌实时标牌、案例导出及批量复算 |
| [自动训练数据契约](docs/TRAINING_DATA.md) | 后台样本录制、JSON Schema（[TRAINING_DATA_SCHEMA.json](docs/TRAINING_DATA_SCHEMA.json)）与旧局转换 |
| [第三方依赖与再分发](docs/THIRD_PARTY_AND_REDISTRIBUTION.md) | 运行时依赖、vendored 代码署名与再分发限制 |
| [验收入口](docs/ACCEPTANCE.md) / [功能验收标准](docs/ACCEPTANCE_STANDARD.md) / [UI 验收标准](docs/UI_ACCEPTANCE.md) | 功能、安全与 76+ `objectName` 界面自动化契约门槛 |
