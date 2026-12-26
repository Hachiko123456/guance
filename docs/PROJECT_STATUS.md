# 项目状态与能力矩阵（2026-12-26）

本文件是当前项目公开状态与能力边界的统一入口。它汇总各演进阶段的实证状态与交付分类，不把离线回归或影子回放包装成商业发行承诺。内部研发流水账不作为公开再分发材料。

## 1. 阶段状态总览

| 阶段 / 轨道 | 状态 | 说明 |
|---|---|---|
| MARVEL 模型平台 Phase 1–6 & GPU Repair-1 | PASSED（历史基线，2026-10） | 固定输入、catalog/selection 事务、真实 MARVEL 离线 `confirmed_decision`、`auto`/`cpu`/`cuda` 设备策略与 20 PID 拷贝重启门禁均独立核验通过。 |
| MARVEL Phase 7（MARVEL 实盘采集闭环） | **PAUSED / NOT AUTHORIZED** | `guandan_marvel_v2` 仍仅对离线显式 `ConfirmedDecision` ready；实时 `CanonicalPublicGameView` 因缺少完整四家私有前缀/历史证明保持 `unavailable` fail-closed。 |
| DanKS V3 / V4 / V5 纯 ONNX Runtime 与单图合并 `S1` 引擎 | PASSED（2026-12） | 全面支持零 PyTorch 的 ONNX Runtime 推理（`danks-onnx`）、`danks.v5.dual_native_s1.v1` 单遍历史回放 O(1) 构建 `PublicRootContext`、免开局 `--self-test-model` 真机体检、`BladeHealthMonitor` 算力熔断告警及魔搭 Model Hub 云端增量热更新。 |
| 整窗手牌核对与两期案例复算（`HandReview` Phase 1–2） | PASSED（离线与单文件实窗验收，2026-11） | 独立 `掼策手牌核对.exe`（`HandReview.spec`）与主程序内嵌 `HandSession`、HMAC 签名案例库（`hand-cases/`）及 `--case-batch` 最高 8 例复算已落地。 |
| 受控评测自动出牌、双排组队自愈与六门禁焦点韧性 | PASSED（全层回归 + 真机事故图矩阵，2026-12） | 默认关闭；支持 Consent-First 待命启动、经典房选牌出牌/合法不出、`Disjoint Formula-A` + 双排开局 `2×` 加倍与四重防「超级加倍×4」防火墙、结算最多 3 次孤立白 `×` 促销窗关闭、单排「换桌」与双排自动队长「换对手」/队员「再来一局」，以及无人值守 `WeChatAppEx.exe` 六重硬门禁焦点归还。 |
| 双机 EMQX TLS + E2EE 协同与结算战绩实时自动同步 | PASSED（双端加密回环与重连补齐验收，2026-12-26） | 双槽房间（`1房`–`4房`/单机模式）在线发现、RTT 探测；在不触碰 `ports/peer_sync.py` 白名单红线前提下，通过 `win_stats_sync_v1` E2EE 通道实现单局结算异步推送、连通自动补齐最近 50 局与 fail-closed 单调幂等合入。 |
| SQLite Schema v7 覆盖索引、多机数据包与公开牌谱复盘 | PASSED（真实 1,544 局 / 31,738 遥测副本基准验证，2026-12-26） | `guance.db` 演进至 Schema v7（新增场次豆子经济学、多设备维度、相对加倍风险与 4 个复合覆盖/过滤索引，消除 `TRIM(...)` 主表全扫，`snapshot()` 实测提速 `2.92x~3.62x`）；配套 `DataTransferService` 多机数据包导入导出、`PublicReplayRecorder` 与 `tools/match_review` 增量复盘。 |
| 黑曜石战术 HUD、P0 热路径零拷贝单飞去重与本地存储空间治理 | PASSED（全套回归 + 26 张暗/亮离屏截图核验，2026-12-26） | 黑曜石色阶、`380px` 未开局候场舱、十字方位牌桌、极静记牌器；只读零拷贝帧 + 跨线程 `HandReader` Singleflight 去重（`1280×720` 同帧视觉耗时 `-37.9%`）+ 剔除无引用 `QtOpenGL.pyd`/`QtNetwork.pyd`（预计减重 `9.27 MiB`）；诊断页新增 `storageGovernanceCard` 可视化空间治理与启动后台温和配额维护。 |

## 2. 能力验证矩阵

状态仅取以下枚举：`PASSED`、`UNVERIFIED`、`UNSUPPORTED`、`NOT_IMPLEMENTED`、`NOT AUTHORIZED`。

| 能力项 | 状态 | 依据与边界 |
|---|---|---|
| 协议核心校验与外围向前兼容 | PASSED | 本地连续会话 0 误拒判；核心字段损坏变异 100% fail-closed 拒判且 0 载荷泄漏。 |
| `danks_v5` / `danks_v4` / `danks_v3`（ONNX Runtime + `S1` 引擎） | PASSED | 严格 `sys.meta_path` 阻断 `torch` 隔离测试通过，`vendor_manifest.json` SHA-256 锁定，单遍回放与完整重放逐字段 100% 一致。 |
| `fabledan`（NumPy CPU，源码及冻结包） | PASSED | `allow_pickle=False` 加载 `.npz`，零 Torch/ONNX 依赖完成加载、合法候选排序与过期丢弃。 |
| `guandan_marvel_v2` 离线 GPU/CPU 策略 | PASSED（离线固定输入） | `auto → cuda:0`、无设备 `→ cpu`、强制 `cuda` 失败以 `MODEL_UNAVAILABLE` 闭合；实时 `public_plus_self` 保持 `UNSUPPORTED` fail-closed。 |
| 整窗视觉零拷贝单飞去重、防超级加倍门禁与白 `×` 弹窗检测 | PASSED | 只读连续帧主线程拷贝降至 `0 B`，跨线程同帧 OCR 与牌桌定位严格只算 `1` 次且输出 100% bit-exact；遮挡左区 `加倍x2` 时 100% 拦截 `超级加倍x4`。 |
| SQLite Schema v7 覆盖索引与本地存储空间治理 | PASSED | v1..v6 平滑幂等迁移至 v7，`EXPLAIN QUERY PLAN` 100% 命中 `USING COVERING INDEX`；`tmp_path` 沙盒验证硬保护集、符号链接防逃逸及「当前 + 至少 1 套最新备用模型」保护不变量。 |
| 双机 E2EE 结算战绩实时同步与重连补齐 | PASSED（本地加密回环） | 验证单局 `ended → settled` 自动同步、重复推送幂等、断线积压重连补齐，以及伪造 `device_id`/超限包/违禁键（`hand`/`cookie`/本地路径）100% fail-closed 拒绝。 |
| 最新 P0 + 第二阶段改动的冻结包全量重构建与双物理机公网实测 | UNVERIFIED（待按需执行 `ops.ps1 pack-*`） | 当前源码、单测与 `--frozen-smoke` 已全通；物理重打 `release/Guance` 及两台主机通过公网 EMQX 实盘连打待用户按需触发。 |
| 公开再分发与商业发布 | NOT AUTHORIZED | `production_ready=false`；第三方运行时、Qt/CRT 与模型权重的再分发许可未确认。 |

## 3. 交付物与构建形态边界（严禁混用）

1. **当前源码工作区（`python -m guance`）**：包含截至 2026-12-26 的全部最新模型引擎、黑曜石四页 HUD、P0 热路径去重、SQLite Schema v7、双机 E2EE 战绩同步与本地存储空间治理代码；运行数据默认写入 `<repo>/local_data/`。
2. **`danks-onnx` 免权重云端瘦客户端（`.\ops.ps1 pack-thin`）**：内置 ONNX Runtime、轻量采集 helper（如 `go-mitmproxy`）与密封的 `model_hub.json` / `emqx_preset.json`，不含百兆本地权重，首次启动从配置的 Model Hub 增量拉取并校验激活模型。
3. **`danks-onnx` 内置模型完整绿色包（`.\ops.ps1 pack-full`）**：在瘦包基础上直接将当前激活的已校验 ONNX 模型包一并打入 `release/Guance`（支持纯离线即开即用），运行数据写入 `<Guance.exe 同级>/local_data/`。
4. **历史专项评估包（`danks-cpu` / `marvel-gpu` / `no-capture`）**：分别面向 legacy PyTorch CPU、本机 MARVEL GPU 固定矩阵评估及无采集器 smoke 验证。
5. **独立 `掼策手牌核对.exe`（`HandReview.spec` 单文件）**：仅连接本地游戏窗口或静态截图核对横向手牌与候选槽位，不含网络采集、代理修改或模型推理子进程。

## 4. 不变的产品与安全边界

- `production_ready=false`、`strength_claim=false`、`publish=false`、`REDISTRIBUTION_NOT_AUTHORIZED`。
- **默认零自动输入**：每次启动时结算续局与受控自动出牌均强制默认关闭；推荐仅作建议，只有经观察确认的动作才推进内部状态。完整受控评测输入边界以根目录 [AGENTS.md](../AGENTS.md) 为唯一权威准绳。
- **绝不静默降级模型**，**绝不重放请求或篡改流量**。
- **隐私零泄漏**：绝不记录、导出或提交 Cookie、Authorization、CA 私钥、联机预设明文密钥、原始抓包 payload 或对手隐藏手牌（含显式 `GUANCE_OFFLINE_EVAL_SYNC=1` 评测同步的内存对端手牌）。
- **非胜率口径**：FableDan Q 值、MARVEL 策略路径分与 DanKS selector/action logit 均不是经过校准的胜率。

## 5. 相关权威文档

- [架构说明](ARCHITECTURE.md) / [跨层集成契约](INTEGRATION_CONTRACT.md)
- [模型后端架构](MODEL_BACKENDS.md) / [GPU 推理与设备策略](GPU_INFERENCE.md)
- [安全与隐私](SECURITY.md) / [诊断与日志](DIAGNOSTICS.md)
- [用户使用说明](USER_GUIDE.md) / [手牌核对说明](HAND_REVIEW.md)
- [构建指南](BUILD.md) / [发布说明](RELEASE.md) / [全流程验收手册](FULL_VERIFICATION_WORKFLOW.md)
- [第三方依赖与再分发](THIRD_PARTY_AND_REDISTRIBUTION.md)
