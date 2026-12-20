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

## 现行边界与历史记录说明

- 涉及现行产品范围、默认路径与安全红线时，一律以根目录 [`AGENTS.md`](../AGENTS.md)、[`PROJECT_STATUS.md`](PROJECT_STATUS.md) 与 [`ARCHITECTURE.md`](ARCHITECTURE.md) 为准。
- 全流程分级验收命令与离线打包复验步骤见 [`FULL_VERIFICATION_WORKFLOW.md`](FULL_VERIFICATION_WORKFLOW.md)；近期任务验收映射见 [`agent/STATE.md`](agent/STATE.md)。早期历史阶段草稿已精简清理（如需溯源可查 Git 历史）。
