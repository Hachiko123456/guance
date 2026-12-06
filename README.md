# 掼策 Guance

**面向 Windows 10/11 x64 的本地牌局状态重建、多模型候选建议与受控评测桌面工具。**

Guance 在用户明确授权的本机环境中读取服务端公开牌局消息，将二进制记录转换为可校验的领域事件与公开局面，再由本地推理子进程（支持 `danks_v3`、`fabledan`、`guandan_marvel_v2` 等显式模型包）给出合法候选建议，并配套提供整窗视觉手牌核对、离线案例复算与本地 SQLite 战绩遥测。

默认启动状态下**一切游戏自动输入均处于关闭状态**，推荐仅作为建议展示，只有经观察确认的真实牌桌动作才会推进内部牌局状态。仅在用户于授权评测环境中为当次运行显式开启时，才在严格故障闭合（fail-closed）与硬件级急停护栏下开放两项受控评测操作（结算「再来一局」与经典房受控自动出牌，详见下方[功能与安全边界](#功能与安全边界)及 [AGENTS.md](AGENTS.md)）。

> **本地 experimental / evaluation-only 候选，不是商业发行版（`production_ready=false`、`REDISTRIBUTION_NOT_AUTHORIZED`）。**
> - **模型与设备**：支持数据驱动的模型目录（`ModelCatalog`）与事务化显式切换；`danks_v3`（PyTorch Top-10 选择器）已接入实盘普通开局及已确认进/还贡连续局；`fabledan`（NumPy）保持零 Torch 依赖兼容；`guandan_marvel_v2` 支持离线 `confirmed_decision` 及 `auto → GPU/CPU` 设备策略（强制 `cuda` 失败不回退）。任何模型分数均**不是经过校准的胜率**，且加载/推理失败绝不静默切换至其他模型或规则出牌。
> - **交付形态区分**：源码开发环境、`no-capture` 离线评估包、`marvel-gpu` 本机评估包、`danks-cpu` 实桌便携包与独立单文件 `掼策手牌核对.exe`（`HandReview.spec`）具有不同组件边界，权威状态见 [项目状态与能力矩阵](docs/PROJECT_STATUS.md)，离线运行见 [离线交付与运行手册](docs/OFFLINE_DELIVERY.md)。

## 导航

- [功能与安全边界](#功能与安全边界)
- [项目状态与能力矩阵](docs/PROJECT_STATUS.md)
- [快速开始](#快速开始)
- [技术栈](#技术栈)
- [架构与数据流](#架构与数据流)
- [报文如何变成牌局](#报文如何变成牌局)
- [牌码与座位](#牌码与座位)
- [本地模型后端](#本地模型后端)
- [界面、视觉与线程](#界面视觉与线程)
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
| 安全状态重建 | 校验行动者、实体牌、剩余张数、进还贡与公开动作顺序；单局失步进入 `game_paused` 并在新局发牌自动恢复 | 不能凭空补齐丢失消息，绝不猜测或暴露对手隐藏手牌 |
| 多模型建议 | 独立子进程加载显式模型包（`danks_v3` / `fabledan` / `marvel_v2`），校验候选归属与压制合法性 | `score`（Q 值 / 路径分 / selector logit）均非胜率承诺；绝不静默回退模型 |
| 战术 HUD 界面 | 极简深/浅色四页主窗口（对局助手、战绩统计、设置、诊断）、同步双列浮窗与离线演示入口 | QML 不含业务规则；`--frozen-smoke` 成功不等于实盘推荐已验证 |
| 视觉核对与案例 | OpenCV 整窗手牌角标识别、选中槽位核对、有界本地案例归档（`hand-cases/`）与最高 8 例离线复算 | 遮挡、叠牌、缩放未稳或角标不确定时返回等待，不强猜牌面 |
| 受控评测输入 | **每次启动默认关闭**；仅在用户为当次运行显式开启后，按授权边界执行结算续局或经典房受控自动出牌 | `F9` / 按键占用 / 失窗即停；绝不点「超级加倍x4」或充值/广告 CTA；歧义态一律暂停人工接管 |
| 授权采集与诊断 | 显式同意后写当前用户证书与分流代理，持久租约逆序恢复；有界日志、SQLite 战绩与脱敏导出 | 不重放请求、不篡改流量；绝不记录/导出 Cookie、Authorization、CA 私钥或隐藏手牌 |

**受控评测自动输入红线（完整条款以 [AGENTS.md](AGENTS.md) 与 [安全说明](docs/SECURITY.md) 为准）：**

1. **结算自动续局（Settlement Rematch）**：每次启动默认关闭。用户显式确认经典场次与条款并开启后，每局结算画面经模板核验最多点击 1 次「再来一局」；遇 `F9`、手动移动鼠标或目标窗口丢失立即停止。
2. **受控评测自动出牌（Controlled Evaluation Auto-Play）**：每次启动默认关闭。用户为当次运行显式开启后（遇 `F9`、按住鼠标/键盘或窗口失焦立即停止；悬停期轻微漂移最多重对准已核验目标 1 次），仅在经核验的经典房本人正常回合经手牌槽位比对后通过 `SendInput` 选牌并点击已核验「出牌」或合法「不出」；开局加倍每局最多处理 1 次（`always_no_double` 与 `selective_2x_dry_run` 默认点「不加倍」；显式选择 `selective_2x` 时仅当已确认 27 张无进还贡经典房起手牌满足确定性互斥 `Disjoint Formula-A` 阈值 `≥7.30`、且通过 2 帧坐标稳态与四重防「超级加倍x4」视觉防火墙后才点击左区橙色「加倍x2」，任何歧义、灰态、进还贡或坐标不稳一律 fail-closed 降级点「不加倍」，**绝不点击「超级加倍x4」**）；开启连续自动模式时，每局结算最多关闭 1 次经核验的结算后广告/买豆促销弹窗右上角孤立白 `×`（绝不点任何广告、奖励、购买或充值按钮）并点击经核验的「换桌」（若首次点击触发促销窗且已被干净关闭，允许最多补点 1 次）。进还贡选牌、叠放手牌、画面遮挡、逢人配对话框未决及退出/奖励/支付确认/破产/未知弹窗一律暂停等待人工接管。

## 快速开始

### 1. 准备环境

需要 **Python 3.12 x64**。以下命令在仓库根目录执行，使用 [pyproject.toml](pyproject.toml) 安装固定依赖（含开发测试与整窗视觉识别依赖）：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,vision]"
.\.venv\Scripts\python.exe -c "import sys, struct; assert sys.version_info[:2] == (3, 12); assert struct.calcsize('P') * 8 == 64"
.\.venv\Scripts\python.exe -m guance --version
```

若仅需无视觉的核心协议/FableDan 环境，可只安装 `.[dev]`；若需在源码环境运行 `danks_v3` 或 `guandan_marvel_v2`，需按 [模型后端架构](docs/MODEL_BACKENDS.md) 与 [GPU 推理](docs/GPU_INFERENCE.md) 准备对应 PyTorch 环境。

### 2. 启动界面与命令行入口

```powershell
.\.venv\Scripts\python.exe -m guance
```

首次启动请先阅读授权说明，未勾选同意不会安装证书或修改系统代理。查看静态演示可在界面内进入离线演示模式。独立手牌核对预览器可通过 `.\.venv\Scripts\guance-hand-review.exe`（或 `python -m guance.hand_preview`）启动。

**CLI 专项入口（`src/guance/__main__.py`）：**
- `--frozen-smoke [--smoke-state default|demo|unavailable|error] [--smoke-theme system|light|dark] [--smoke-report JSON] [--screenshot PNG]`：包验收用的有界无网络 Qt/QML 启动检查，不创建业务控制器、不改代理或证书。
- `--case-batch <ZIP...> --case-batch-report <JSON>`：对最多 8 个本地手牌诊断归档包执行离线 DanKS 复算对账。
- `--hand-review-replay <MANIFEST> --hand-review-report <JSON>` / `--rematch-audit <MANIFEST> --rematch-report <JSON>`：本地视觉与续局离线回放审计入口。
- 注意：`--demo` 在常规 GUI 启动中用于跳过实时自动输入桥接装配，不能单独替代界面内的离线演示状态切换；`--exit-after <秒>` 仅安排定时退出。

### 3. 准备与选择模型

模型权重与外部部署材料不随源码仓库提交。可通过「设置」页的模型目录（`local_data/models/catalog/`）显式选择已校验的模型包、通过文件对话框导入，或在当前会话通过环境变量临时覆盖：

```powershell
# 覆盖为模型包目录 / manifest.json（推荐）或 legacy best.npz
$env:GUANCE_MODEL_BUNDLE = 'D:\models\danks-v3-top10-v1'
# 或 legacy FableDan 权重覆盖：
$env:GUANCE_MODEL_PATH = 'D:\models\best.npz'
.\.venv\Scripts\python.exe -m guance
```

运行时模型选择与 PyInstaller 打包输入路径相互独立，详见 [模型后端架构](docs/MODEL_BACKENDS.md) 与 [构建指南](docs/BUILD.md)。

## 技术栈

基础依赖版本以 [pyproject.toml](pyproject.toml) 为准：

| 技术 | 当前固定版本或形式 | 在项目中的职责 |
|---|---|---|
| Python | `>=3.12,<3.13`，x64 | 编排、协议、领域状态、子进程与存储管理 |
| PySide6 + QtQuick/QML | `6.11.1`（Controls Basic） | 极简深/浅色战术 HUD 主窗、四页视图与同步浮窗 |
| NumPy | `2.3.5` | FableDan 本地推理、图像像素矩阵与数值计算 |
| OpenCV (`[vision]` 可选依赖) | `opencv-python==4.13.0.92` | 窗口定位、手牌角标、操作按钮与结算弹窗模板检测 |
| PyTorch | 外部或特定 profile 冻结随包 | `danks_v3`（CPU）与 `guandan_marvel_v2`（GPU/CPU）推理运行时 |
| SQLite3 | Python 标准库（WAL/事务迁移） | `guance.db`（Schema v2）对局战绩、开局加倍台账与遥测聚合 |
| mitmproxy / mitmdump | 外部准备的 frozen runtime | 授权环境中的目标域名分流（PAC）与服务端 WebSocket 采集 |
| pywin32 | `311`，仅 Windows 安装 | 当前用户证书存储、WinINet 代理、窗口句柄与受控 `SendInput` |
| PyInstaller | `6.21.0` | `Guance.spec`（onedir 多 profile）与 `HandReview.spec`（单文件）打包 |
| pytest | `9.1.1`（`[dev]` 依赖） | 领域、协议、模型、视觉、架构边界与离屏 QML 验收回归 |

## 架构与数据流

项目采用**六边形架构（Ports & Adapters）+ 显式组合根（`bootstrap.py`）**：

```mermaid
flowchart LR
    A["授权采集 helper (mitmdump)"] --> B["SourceFrame"]
    B --> C["协议防腐层 (protocol/live.py)"]
    C --> D["领域事件 & LiveSubset"]
    D --> E["SessionEngine / GameState"]
    E --> F["CanonicalPublicGameView + DeclaredFacts"]
    F --> G["ModelService / InferenceClient"]
    G --> H["隔离模型子进程 (danks_v3 / fabledan / marvel_v2)"]
    H --> I["CanonicalAdviceResult (身份与版本围栏)"]
    E --> J["GuanceController + 协调器"]
    I --> J
    J --> K["SQLite 战绩库 (guance.db)"]
    J --> L["GuanceViewModel / Presenters"]
    L --> M["QML 战术 HUD 主窗 & 浮窗"]
    N["OpenCV 窗口视觉 (vision/*)"] --> O["Hand / Rematch / AutoPlay 桥接"]
    L --> O
    O -. "默认关闭；仅显式开启且核验通过时" .-> P["受控 SendInput"]
```

1. **领域层（`domain/`）**：维护实体牌编码、状态机不变量、会话聚合与纯函数开局牌力评估（`opening_strength.py`），零 Qt、零网络、零 Win32、零深度学习框架依赖。
2. **端口与契约层（`ports/`、`contracts.py`、`public_state_contract.py`）**：定义采集、模型、视觉的纯标准库 `Protocol` 接口与版本化不可变值对象。
3. **基础设施层（`infrastructure/`）**：实现二进制协议解码、PAC 分流与代理/证书适配、多模型 Provider 防腐层、OpenCV 视觉检测、SQLite 存储、训练数据录制与手牌诊断归档。
4. **应用层（`application/`）**：`GuanceController` 协同 `ModelService`、`RuntimeService`（含代理持久租约 `ProxyLeaseStore`）、`AutoPlayEngine`、`RematchEngine`、`StatsTelemetryCoordinator`、`ModelCatalogCoordinator` 与 `diagnostics_service` 管理生命周期与跨组件事务。
5. **展示层（`presentation/`）**：`presenters.py` 负责纯数据视图投影，`GuanceViewModel` 通过深拷贝与 Qt queued signal 跨线程安全驱动 QML，不在 QML 中编写业务或协议规则。

完整的分层职责、状态生命周期、进程边界与架构演进决策（ADR 摘要）见 [架构说明](docs/ARCHITECTURE.md)；跨层 DTO 与 IPC 协议见 [集成契约](docs/INTEGRATION_CONTRACT.md)。

## 报文如何变成牌局

### 二进制分层

```text
WebSocket binary message
  -> 外层总长度 + 结构标记 (偏移 8..9 为 FF FD)
  -> 动态有界起点搜索的聚合头
  -> 子记录列表 (仅类型 15815, version=2 进入 Protobuf 解码)
  -> Protobuf envelope: field 1(command), field 3(wrapper)
  -> wrapper 中唯一的 variant
  -> command body (核心字段严格形状校验 + 已登记命令的外围未知字段容忍)
  -> 标准化领域事件
```

### 常用命令速查

完整偏移、wire 类型、进还贡命令（`3011`–`3015`）及证据等级以 [协议字段字典](docs/PROTOCOL.md) 为准：

| command | 用途 | 关键 body 字段与边界 |
|---|---|---|
| `3001` | 发牌 | `1` 数量、`2` packed 手牌、`3` 首家提示 scalar、`4` 级牌、`6.3` 嵌套路径 |
| `3004` | 首出 | `1` 首家 scalar（支持外围扩展字段容忍与脱敏记录） |
| `3005` | 出牌 | `2` 行动者、`3` 下一位、`4` 牌型、`5` 余牌、`6` 本次数量、`7` packed 出牌、`9` 倒计时 `1..120` |
| `3006` | 过牌 | `2` 行动者、`3` 下一位、`4` 重置标记、`5` 倒计时 `1..120` |
| `3008` | 结算 | `3` packed 名次、`13` repeated 结算手牌对象（对手手牌仅限离线一致性核验，不入实时观测） |
| `3011`–`3015` | 进贡/还贡/抗贡 | 强状态流转命令，保持严格结构校验；抗贡或不支持的交换变体 fail-closed |
| `3019` | 座位辅助证据 | `2` 候选座位、`3` 嵌套牌引用；缺 `3019` 时可结合首手牌或视觉回合信号交叉确认 |

## 牌码与座位

实体牌使用整数区分两副牌中的物理单牌：

```text
code = (copy_index << 8) | (suit_code << 4) | rank_code
```

- `copy_index`：`0/1`，区分第一副与第二副同面牌（如 `0x12` 与 `0x112` 为两张不同的黑桃 2）。
- 普通牌 `suit_code`：`1` 黑桃、`2` 红桃、`3` 梅花、`4` 方块；`rank_code`：`1` 为 A，`2..10` 为数字，`11/12/13` 为 J/Q/K。
- 大小王：`suit_code=0`，`rank_code=14`（小王）/ `15`（大王）。
- 绝对座位为 `0..3`，对家为 `(my_seat + 2) % 4`。本人座位未确认或证据冲突时暂停推荐。

## 本地模型后端

所有模型均通过 `ModelService` → `InferenceClient`（容量为 1 的最新请求队列）→ 独立隔离 worker 子进程运行，结果强绑定 `(session_id, game_id, state_version, request_id)`，过期结果一律丢弃。当前 `ProviderRegistry` 注册的后端包括：

1. **`danks_v3`（`DanksV3Provider`）**：基于 `PublicRecommendationRequestV2`（`CanonicalPublicGameView` + `DeclaredFacts`）运行检索分区与 PyTorch Top-10 选择器，支持经典房普通开局与已确认进/还贡连续对局，输出 `score_kind="danks_v3_selector_logit"`（选择器 logit，非胜率），返回前经本人手牌归属与压牌合法性二次核验。
2. **`fabledan`（`FableDanProvider`）**：包裹纯 NumPy `FableDanAdvisor`，通过 `np.load(..., allow_pickle=False)` 加载 `.npz` 权重，不导入 PyTorch，输出 `score_kind="fabledan_q"`。
3. **`guandan_marvel_v2`（`GuandanMarvelV2Provider`）**：experimental / evaluation-only 自回归策略后端，仅接受显式 deployment bundle 与完整 `GuandanMARVELV2.ConfirmedDecision.v1` 输入，支持 `auto` / `cpu` / `cuda` 设备策略，输出 `score_kind="marvel_v2_policy_path_score"`（对数路径概率和，非胜率）。
4. **`guandan` / `builtin.guandan`**：0.1 接口脚手架，缺失外部运行时明确报告 `unavailable`。

完整模型包清单（schema 1/2）、`SHA256SUMS`、事务化 `active_model.json` 选择闩锁与防篡改加载边界见 [模型后端架构](docs/MODEL_BACKENDS.md) 与 [GPU 推理](docs/GPU_INFERENCE.md)。

## 界面、视觉与线程

- **四页极简战术 HUD**：主窗口包含「对局助手」「战绩统计」「设置」「诊断」四页，默认深色主题并支持浅色/跟随系统与左右/上下分屏记忆；独立小窗 `FloatingAdviceWindow.qml` 与主窗口共享同一 `GuanceViewModel` 状态。
- **异常显式可见**：单局协议或状态失步时进入琥珀色 `game_paused`（「本局同步异常」）横幅告警并清空旧牌桌，联动暂停自动出牌，下一局收到新发牌后自动恢复。
- **线程隔离**：后台采集、模型客户端、案例归档与窗口取帧均不直接触碰 QML 控件，统一经深拷贝与 Qt queued signal 切回主线程。QML 设计令牌定义于 [Theme.qml](src/guance/presentation/qml/Theme.qml)，控件验收矩阵见 [UI 验收标准](docs/UI_ACCEPTANCE.md)。

## 配置与本地数据

运行时生成数据默认收敛在应用根目录下的 `local_data/`（源码运行位于 `<repo>/local_data/`，打包运行位于 `<Guance.exe 所在目录>/local_data/`；详见 [config.py](src/guance/config.py)），可通过 `GUANCE_DATA_DIR` 覆盖以用于隔离测试：

| 路径 / 环境变量 | 含义与安全要求 |
|---|---|
| `local_data/`（默认 `data_dir`） | 默认本地运行数据根目录，不提交至 Git、不随发布包分发 |
| `GUANCE_DATA_DIR` | 覆盖 `data_dir`，用于无污染验收与隔离测试 |
| `GUANCE_MODEL_BUNDLE` / `GUANCE_MODEL_PATH` | 当前进程临时模型源覆盖（不改写持久化 `active_model.json`） |
| `GUANCE_MODEL_DEVICE` | 模型设备策略覆盖（`auto` / `cpu` / `cuda`） |
| `local_data/config/preferences.json` | 主题、分屏、窗口布局、推理线程与超时偏好 |
| `local_data/config/mitmproxy/` | 本机 mitmproxy CA 证书材料（`cert_dir`），严禁提交或外发私钥 |
| `local_data/models/catalog/` & `active_model.json` | 本地模型包目录与带 `.commit.json` 校验的显式选择记录 |
| `local_data/data/guance.db` | SQLite（Schema v2）对局战绩、开局加倍统计与遥测库（自动迁移旧 `win_stats.json`） |
| `local_data/hand-cases/` | 有界本地回合手牌核对证据与签名案例归档（上限 8 例 / 32 MiB） |
| `local_data/diagnostics/autoplay_incidents/` | 自动出牌异常暂停现场脱敏留证快照（如 `pause_ack_timeout-*.jpg`） |
| `local_data/logs/` & `local_data/exports/` | 有界轮转日志 `guance.jsonl`、主动导出的脱敏诊断 ZIP 与战绩 CSV |
| `local_data/qt_cache/qmlcache/` | 重定向的 QML 磁盘缓存（已通过 `QSG_RHI_DISABLE_DISK_CACHE=1` 禁用系统盘着色器缓存） |

## 测试与构建

```powershell
# 语法与字节码编译检查
.\.venv\Scripts\python.exe -B -m compileall -q src tests scripts

# 分层回归测试（默认排除需本地私有抓包的 local_capture 标记）
.\.venv\Scripts\python.exe -B -m pytest tests/protocol tests/domain -q
.\.venv\Scripts\python.exe -B -m pytest tests/model/test_catalog.py tests/model/test_model_service.py tests/infrastructure -q
.\.venv\Scripts\python.exe -B -m pytest tests/vision -q
.\.venv\Scripts\python.exe -B -m pytest tests/presentation tests/ui_acceptance -q
.\.venv\Scripts\python.exe -B -m pytest tests/runtime tests/integration tests/acceptance -q
.\.venv\Scripts\python.exe -B -m pytest -q
git diff --check
```

构建入口为 [Guance.spec](Guance.spec)（受控安全包装脚本为 `scripts/build_release.py`，支持默认完整采集包、`--exclude-capture-runtime` 评估包、`--profile danks-cpu` 实桌便携包及 `--profile marvel-gpu` 本机 GPU 评估包）以及独立窗口手牌核对工具 [HandReview.spec](HandReview.spec)：

```powershell
# 示例 1：构建 DanKS V3 CPU 实桌便携包（需先准备 runtime/mitmproxy 与已校验牌规目录）
py -3.12 -B scripts\build_release.py --profile danks-cpu `
  --danks-rules-source <verified-rules-root> `
  --dist-dir build\acceptance\<task>\dist --work-dir build\acceptance\<task>\work

# 示例 2：构建不含采集器的离线评估包
py -3.12 -B scripts\build_release.py --exclude-capture-runtime `
  --dist-dir build\acceptance\<task>\package\dist --work-dir build\acceptance\<task>\package\work

# 示例 3：构建独立单文件手牌核对工具
py -3.12 -m PyInstaller --noconfirm --distpath release --workpath build/pyinstaller HandReview.spec
```

详细资产准备、哈希核验与包级验收命令见 [构建指南](docs/BUILD.md)、[离线交付手册](docs/OFFLINE_DELIVERY.md) 与 [发布说明](docs/RELEASE.md)。

## 目录与阅读路线

```text
src/guance/
  __main__.py                  CLI 入口分派（GUI、worker、离线复算与回放审计）
  bootstrap.py                 显式组合根（单实例、代理解锁自愈、DI 装配与桥接安装）
  config.py                    local_data 路径与用户偏好原子读写
  contracts.py                 跨层版本化不可变契约与请求/结果校验
  public_state_contract.py     V2 公开+本人规范化牌局契约
  domain/                      牌码、事件、状态机、会话引擎、手牌匹配、Formula-A 开局牌力、战绩模型
  ports/                       capture / model / vision 纯标准库端口协议与 DTO
  application/                 控制器、ModelService、RuntimeService/租约、自动出牌与续局引擎、统计/目录/诊断协调器、批量复算
  infrastructure/
    protocol/                  wire 原语、实时聚合解析（含外围字段向前兼容）、历史/离线抓包读取
    capture/                   mitmproxy addon、进程监管、PAC 分流、LiveSubset 适配、规范化转换
    model/                     InferenceClient、worker、ModelCatalog、fabledan / danks_v3 / marvel_v2 后端
    vision/                    窗口取帧、角标识别、按钮与四重防超级加倍门禁、结算与统一白 × 弹窗检测、事故快照
    windows/                   证书、系统代理、Job Object、受控 SendInput 与续局点击适配
    storage/                   SQLite 连接迁移（db.py）与战绩遥测仓储（win_stats_repository.py）
    training_data/             后台训练样本录制、Schema 校验与旧格式派生
    hand_cases.py              有界回合证据日志、HMAC 快照与 ZIP 案例归档
  presentation/                GuanceViewModel、纯函数 presenters/formatting、手牌/续局/自动出牌会话桥接、QML 视图
tests/                         按 domain / protocol / model / vision / infrastructure / presentation / integration / architecture / acceptance 分层
scripts/                       构建、模型打包、离线交付验收与真机回放就绪门禁脚本
docs/                          架构、协议、安全、构建、用户手册及历史阶段验收记录
Guance.spec / HandReview.spec  主程序 onedir 与独立手牌核对工具 PyInstaller 构建规格
```

建议阅读路线：`contracts.py` → `ports/` → `domain/cards.py` → `infrastructure/protocol/live.py` → `domain/state.py` → `domain/session.py` → `application/controller.py` & `model_service.py` → `infrastructure/model/` → `presentation/presenters.py` & `viewmodel.py` → `presentation/qml/`。

## 已知限制

- 历史回放解析（`replay.py`）已修复 `ActionEvent`/`SettlementEvent` 构造签名，但因 metadata 级牌字段尚未核实，不自动产出 `DealEvent`，端到端历史恢复仍需独立证据；详见 [协议字段字典](docs/PROTOCOL.md)。
- 模型权重、应用图标、外部牌规源码与 `runtime/mitmproxy` 不是源码克隆后自动具备的资产。
- 抗贡、歧义逢人配声明、跨连接上局结果与未建模玩法变体保持 fail-closed（单局暂停或返回 `unavailable`），不靠猜测兼容。
- 仓库内并存的冻结 `GD-RULES-0.1` 与部分实盘边缘牌型（如「三带一对王」）存在规则源口径差异，详见开发状态记录。
- 离屏 Qt 测试与录像影子回放不能替代目标机真实窗口、DPI 缩放、多显示器、杀毒软件及系统代理环境的现场联调。
- 仓库根未附开源许可证，第三方组件与模型权重的再分发权利未确认（`REDISTRIBUTION_NOT_AUTHORIZED`）。

## 贡献与第三方说明

修改前请阅读 [AGENTS.md](AGENTS.md) 与 [架构说明](docs/ARCHITECTURE.md)，保持层间依赖方向，不为通过测试而削弱断言或放宽安全红线，并按 [验收标准](docs/ACCEPTANCE_STANDARD.md) 记录通过、失败、跳过与未验证项。严禁提交模型权重、真实抓包、CA 私钥、账户凭据或个人运行数据。

上游 FableDan 保留 [许可证](src/guance/infrastructure/model/fabledan_vendor/FABLEDAN_LICENSE) 与 [revision](src/guance/infrastructure/model/fabledan_vendor/FABLEDAN_REVISION)；DanKS vendored 组件保留 [vendor_manifest.json](src/guance/infrastructure/model/danks_v3/vendor/vendor_manifest.json)。完整清单见 [第三方依赖与再分发](docs/THIRD_PARTY_AND_REDISTRIBUTION.md)。

## 文档分层索引

### 1. 现行核心权威文档（以此为准）

| 文档 | 定位（Diátaxis） | 内容范围 |
|---|---|---|
| [AGENTS.md](AGENTS.md) | 治理与红线 | 项目所有权、受控自动输入授权边界、隐私红线与单主代理工作流 |
| [项目状态与能力矩阵](docs/PROJECT_STATUS.md) | 状态总览 | 各阶段里程碑、能力验证矩阵、交付包分类与产品边界 |
| [架构说明](docs/ARCHITECTURE.md) | 架构阐释 | 六边形分层、生命周期、进程/IPC、视觉与存储边界、关键架构演进（ADR 摘要） |
| [模型后端架构](docs/MODEL_BACKENDS.md) | 架构与参考 | `ModelService`、`ModelCatalog`、`danks_v3` / `fabledan` / `marvel_v2` 防腐契约与选择事务 |
| [跨层集成契约](docs/INTEGRATION_CONTRACT.md) | 接口参考 | 核心不可变 DTO、V1/V2/Confirmed 请求载荷、ViewModel 信号、视觉端口与 Worker IPC |
| [安全与隐私](docs/SECURITY.md) | 安全基线 | 证书与分流代理恢复、数据最小化、受控自动输入护栏与发布前审查 |
| [用户使用说明](docs/USER_GUIDE.md) | 用户指南 | 首次启动、四页 HUD、浮窗、模型切换、手牌核对、受控续局/自动出牌与排障 |
| [诊断与日志](docs/DIAGNOSTICS.md) | 运维参考 | `local_data` 日志、SQLite 战绩库、手牌案例包、自动出牌事故快照与错误码速查 |
| [构建指南](docs/BUILD.md) / [发布说明](docs/RELEASE.md) | 操作指南 | 环境依赖、多 profile 打包（`danks-cpu` / `marvel-gpu` / `no-capture`）、`HandReview.spec` 与回滚 |

### 2. 专项子系统参考手册

| 文档 | 内容范围 |
|---|---|
| [协议字段字典](docs/PROTOCOL.md) | 外层聚合、wire 原语、实时命令与进还贡字段、外围扩展容忍与证据等级 |
| [GPU 推理与设备策略](docs/GPU_INFERENCE.md) | `auto`/`cpu`/`cuda` 探测门禁、隔离环境与设备元数据 |
| [离线交付与运行手册](docs/OFFLINE_DELIVERY.md) | 源码/冻结包离线检查、解压运行与回滚操作 |
| [手牌核对说明](docs/HAND_REVIEW.md) | 独立 `掼策手牌核对.exe` 与主程序内嵌实时标牌、案例导出及批量复算 |
| [自动训练数据契约](docs/TRAINING_DATA.md) | 后台样本录制、JSON Schema（[TRAINING_DATA_SCHEMA.json](docs/TRAINING_DATA_SCHEMA.json)）与旧局转换 |
| [第三方依赖与再分发](docs/THIRD_PARTY_AND_REDISTRIBUTION.md) | 运行时依赖、vendored 代码署名与再分发限制 |

### 3. 验收标准与历史阶段记录（溯源留存）

- **通用验收门槛**：[验收入口](docs/ACCEPTANCE.md)、[功能验收标准](docs/ACCEPTANCE_STANDARD.md)、[UI 验收标准](docs/UI_ACCEPTANCE.md)。
- **历史阶段方案与交付快照**（仅反映各阶段立项或当次离线交付时的历史上下文，已被独立签署报告引用而原路径保留；涉及现行产品与安全边界时一律以 [AGENTS.md](AGENTS.md) 及上方第 1 节权威文档为准）：
  - 手牌核对阶段记录：[一期发布](docs/HAND_REVIEW_PHASE1_RELEASE.md)、[二期规格](docs/HAND_REVIEW_PHASE2.md)、[二期发布](docs/HAND_REVIEW_PHASE2_RELEASE.md)、[1127 复查](docs/HAND_REVIEW_RECHECK_20261127.md)、[回放诊断方案](docs/HAND_REVIEW_REPLAY_DIAGNOSTICS_PLAN.md)
  - 续局与自动出牌早期立项记录：[续局方案](docs/AUTO_REMATCH_PLAN.md)、[续局交付](docs/AUTO_REMATCH_RELEASE.md)、[自动出牌早期方案](docs/AUTO_PLAY_PLAN.md)
  - 训练数据与模型专项记录：[训练数据验收](docs/TRAINING_DATA_ACCEPTANCE.md) 及 `docs/acceptance/` 下的历史集成评审文档。
