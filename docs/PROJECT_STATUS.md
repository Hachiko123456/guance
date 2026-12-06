# 项目状态与能力矩阵（2026-12-04）

本文件是当前项目公开状态与能力边界的统一入口。它汇总各演进阶段的实证状态与交付分类，不把离线回归或影子回放包装成商业发行承诺。内部研发流水账不作为公开再分发材料。

## 1. 阶段状态总览

| 阶段 / 轨道 | 状态 | 说明 |
|---|---|---|
| MARVEL 模型平台 Phase 1–6 & GPU Repair-1 | PASSED（历史基线，2026-10） | 固定输入、catalog/selection 事务、真实 MARVEL 离线 `confirmed_decision`、`auto`/`cpu`/`cuda` 设备策略与 20 PID 拷贝重启门禁（9 ready / 11 fail_closed）均独立核验通过。 |
| MARVEL Phase 7（MARVEl 实盘采集闭环） | **PAUSED / NOT AUTHORIZED** | `guandan_marvel_v2` 仍仅对离线显式 `ConfirmedDecision` ready；实时 `CanonicalPublicGameView` 因缺少完整四家私有前缀/历史证明保持 `unavailable` fail-closed。 |
| DanKS V3 实盘接入与 `danks-cpu` 便携包 | PASSED（2026-11） | `DanksV3Provider`（`PublicRecommendationRequestV2` + `DeclaredFacts`）已注册并支持普通开局及已确认进/还贡（`3011`–`3015`）连续对局，完成包内验收。 |
| 整窗手牌核对与两期案例复算（`HandReview` Phase 1–2） | PASSED（离线与单文件实窗验收，2026-11） | 独立 `掼策手牌核对.exe`（`HandReview.spec`）与主程序内嵌 `HandSession`、HMAC 签名案例库（`hand-cases/`）及 `--case-batch` 最高 8 例复算已落地。 |
| 受控结算续局（Auto-Rematch） | PASSED（离线八层套件验收，2026-11） | 默认关闭；显式开启经典场次后每局结算最多点 1 次经核验「再来一局」，`F9`/移鼠/失窗即停。 |
| 协议向前兼容、Style A 四页 HUD 与 SQLite 战绩库 v2 | PASSED（全层回归与离屏视觉验收，2026-12） | `3004/3005/3006/3019` 核心字段严格校验 + 外围扩展字段容忍；单局异常独立 `game_paused` 琥珀告警；`guance.db` Schema v1→v2 无损迁移与四页极简深色战术 HUD 落地。 |
| 受控评测自动出牌与轨道 A 开局 `2×` 选择性加倍 | PASSED（源码全层 + 29 张真机事故图 + OBS 影子回放；实战百局对账待用户现场运行） | 默认关闭；支持经典房选牌出牌/合法不出、结算白 `×` 促销窗关闭与「换桌」，以及确定性 `Disjoint Formula-A`（`τ=7.30`）+ 四重防「超级加倍×4」视觉防火墙（2026-12-03 落地，尚未重打 `release/Guance/Guance.exe`）。 |

## 2. 能力验证矩阵

状态仅取以下枚举：`PASSED`、`UNVERIFIED`、`UNSUPPORTED`、`NOT_IMPLEMENTED`、`NOT AUTHORIZED`。

| 能力项 | 状态 | 依据与边界 |
|---|---|---|
| 协议核心校验与外围向前兼容 | PASSED | 本地 21 连续会话（31,006 帧 / 92 发牌 / 88 结算）0 拒判；417 帧核心字段损坏变异 100% fail-closed 拒判且 0 载荷泄漏。 |
| `fabledan`（NumPy CPU，源码及冻结包） | PASSED | `allow_pickle=False` 加载 `.npz`，零 Torch 依赖完成加载、合法候选排序、过期丢弃与停止清理。 |
| `danks_v3`（源码及 `danks-cpu` 便携包） | PASSED | 基于已校验 4 牌规文件与 `PublicRecommendationRequestV2` 输出 `danks_v3_selector_logit` 候选，通过手牌归属与压制复验。 |
| `guandan_marvel_v2` 离线 GPU/CPU 策略 | PASSED（离线固定输入） | 源码隔离环境 `torch 2.13.0+cu126` 下 `auto → cuda:0`、无设备时同一权重 `→ cpu`、强制 `cuda` 失败以 `MODEL_UNAVAILABLE` 闭合。 |
| `guandan_marvel_v2` 实时 `public_plus_self` | UNSUPPORTED（fail-closed） | 实时公开观测不伪造 MARVEL 所需的完整四家环境状态，明确返回 `unavailable`。 |
| 整窗视觉识牌、防超级加倍门禁与白 `×` 弹窗检测 | PASSED（离线/OBS 回放） | 29 张真机事故图 × 8 档宽度（232 组）+ 3,321 次亚像素抖动零误判；初/中级场 OBS 全程影子回放通过；涂抹遮挡左区 `加倍x2` 时 100% 拦截 `超级加倍x4` 并安全降级 `no_double`。 |
| 受控自动出牌开局 `2×` 实盘百局对账 | UNVERIFIED（待用户现场运行） | 源码与本地真实 `guance.db` 副本 v1→v2 迁移已验证；最新改动尚未重打 `release/Guance/Guance.exe`，现场干跑与百局对账由用户按需启动。 |
| 跨机器 / 跨驱动可移植性 | UNVERIFIED | 视觉与 GPU 包目前仅在开发评估主机验证；跨显示器 DPI 组合、不同显卡驱动与杀毒环境未做普适承诺。 |
| 公开再分发与商业发布 | NOT AUTHORIZED | `production_ready=false`；第三方运行时、Qt/CRT 与模型权重的再分发许可未确认。 |

## 3. 五类交付物边界（严禁混用）

1. **当前源码工作区（`python -m guance`）**：包含截至 2026-12 的最新协议兼容、四页战术 HUD、SQLite Schema v2、视觉与受控自动出牌/开局 `2×` 选择性加倍代码；运行时数据默认写入仓库根下 `local_data/`。
2. **`danks-cpu` 实桌便携包（onedir）**：包含 CPython 3.12、Qt/QML、已核验 DanKS CPU 模型包、4 个哈希锁定的牌规文件及（准备就绪时的）采集 helper；运行数据默认写入 `<Guance.exe 同级>/local_data/`。注意：2026-12-02/03 的最新源码迭代尚未重新打包覆盖旧 `release/Guance`。
3. **旧 `no-capture` 离线评估包（onedir）**：仅含 FableDan（NumPy）与 Qt/QML，不含 `mitmdump`、PyTorch、MARVEL 或 DanKS，仅用于无网络离线评估与包级 smoke。
4. **本机 `marvel-gpu` 评估包（onedir）**：显式注入 `torch 2.13.0+cu126`、CUDA DLL、冻结 MARVEL source/native 与 iter2000 checkpoint，`capture=false`，仅限本机离线评估。
5. **独立 `掼策手牌核对.exe`（`HandReview.spec` 单文件）**：仅连接本地游戏窗口或静态截图核对横向手牌与候选槽位，不含网络采集、代理修改或模型推理子进程。

## 4. 不变的产品与安全边界

- `production_ready=false`、`strength_claim=false`、`publish=false`、`REDISTRIBUTION_NOT_AUTHORIZED`。
- **默认零自动输入**：每次启动时结算自动续局与受控自动出牌均默认关闭；推荐本身只是建议，只有经观察确认的动作才推进内部状态。
- **受控评测输入严格受限**（完整授权条款以根目录 [AGENTS.md](../AGENTS.md) 为准）：
  1. 结算续局仅在用户显式确认经典场次与条款并开启后，每局结算最多点 1 次经核验「再来一局」（`F9`、手动移鼠或失窗即停）；
  2. 受控自动出牌仅在用户为当次运行显式开启后（`F9`、按键占用或窗口失焦即停），在经核验经典房本人回合通过槽位核验与 `SendInput` 提交「出牌」或合法「不出」，按所选模式每局最多处理 1 次开局加倍（默认点「不加倍」；`selective_2x` 仅在已确认 27 张无进还贡强牌满足 `Disjoint Formula-A ≥ 7.30` 且通过四重防「超级加倍×4」门禁与 2 帧稳态时点左区「加倍x2」，任何异常均降级「不加倍」，**绝不点「超级加倍×4」**），连续模式下每局结算最多点 1 次已核验广告/促销窗右上孤立白 `×`（绝不点任何购买/充值/奖励/广告 CTA）并点「换桌」；进还贡、叠牌、遮挡、逢人配弹窗或未知弹窗一律暂停人工接管。
- **绝不静默降级模型**，**绝不重放请求或篡改流量**。
- **隐私零泄漏**：绝不记录或导出 Cookie、Authorization、CA 私钥、原始抓包 payload 或对手隐藏手牌。
- **非胜率口径**：FableDan Q 值、MARVEL 策略路径分与 DanKS selector logit 均不是经过校准的胜率。

## 5. 相关权威文档

- [架构说明](ARCHITECTURE.md)
- [模型后端架构](MODEL_BACKENDS.md) / [GPU 推理与设备策略](GPU_INFERENCE.md)
- [安全与隐私](SECURITY.md) / [诊断与日志](DIAGNOSTICS.md)
- [用户使用说明](USER_GUIDE.md) / [手牌核对说明](HAND_REVIEW.md)
- [构建指南](BUILD.md) / [发布说明](RELEASE.md) / [离线交付与运行手册](OFFLINE_DELIVERY.md)
- [第三方依赖与再分发](THIRD_PARTY_AND_REDISTRIBUTION.md)
