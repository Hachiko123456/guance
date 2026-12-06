# 验收标准与阶段记录总入口

请以 [`ACCEPTANCE_STANDARD.md`](ACCEPTANCE_STANDARD.md) 作为 Guance 每次新增、修改、重构或打包交付前的权威验收流程。它按 **P0（安全、授权与核心可用性）→ P1（核心功能正确性）→ P2（体验、兼容性与交付卫生）** 排序，包含：

- 变更路径到验收 ID 的默认映射；
- 每次必跑的 Python 3.12 x64 自动化阻断检查；
- 运行时、GUI/QML、视觉门禁、打包和 Windows 实机验收要求；
- 缺陷修复回归测试要求与最终放行裁定规则。

任何 P0 项失败，或任何必须执行的真实 Windows 项处于「未验证」，均不得宣称生产级验收通过。

## 现行专项验收补充入口

- [`UI_ACCEPTANCE.md`](UI_ACCEPTANCE.md)：四页战术 HUD、悬浮小窗、异常横幅、76 项测试契约 `objectName` 与实机动作矩阵；
- [`DIAGNOSTICS.md`](DIAGNOSTICS.md)：`local_data` 诊断目录、错误码、案例归档与脱敏边界；
- [`OFFLINE_DELIVERY.md`](OFFLINE_DELIVERY.md) / [`GPU_INFERENCE.md`](GPU_INFERENCE.md)：离线包审计、`--frozen-smoke` 与设备策略矩阵；
- `scripts/verify_autoplay_readiness.py`：真机事故图多宽度/亚像素抗抖动、本地抓包回放与 OBS 影子回放六道就绪门禁。

## 历史阶段方案与交付记录归档索引

以下文档记录了各功能阶段立项评审或当次离线交付时的历史快照（保持原路径不变以维护历史验收报告的相对引用完整性；**涉及现行产品范围、默认路径与安全红线时，一律以根目录 [`AGENTS.md`](../AGENTS.md)、[`PROJECT_STATUS.md`](PROJECT_STATUS.md) 和 [`ARCHITECTURE.md`](ARCHITECTURE.md) 为准**）：

- **手牌核对与案例复算阶段记录**：
  - [一期离线发布说明](HAND_REVIEW_PHASE1_RELEASE.md)
  - [二期执行规格](HAND_REVIEW_PHASE2.md) / [二期离线发布说明](HAND_REVIEW_PHASE2_RELEASE.md)
  - [2026-11-27 包与样例复查记录](HAND_REVIEW_RECHECK_20261127.md)
  - [回放诊断规划草稿](HAND_REVIEW_REPLAY_DIAGNOSTICS_PLAN.md)
- **续局与自动出牌早期立项/交付快照**：
  - [结算自动续局方案](AUTO_REMATCH_PLAN.md) / [结算自动续局离线交付记录](AUTO_REMATCH_RELEASE.md)
  - [自动出牌早期立项与资料核查方案](AUTO_PLAY_PLAN.md)
- **训练数据与历史模型架构评审**：
  - [自动训练数据验收记录](TRAINING_DATA_ACCEPTANCE.md)
  - `docs/acceptance/` 目录下的早期模型平台与 Top-10 选择器集成评估文档。
