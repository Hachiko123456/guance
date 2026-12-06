# 掼策手牌核对与案例复算

手牌核对能力同时提供**独立窗口预览工具**（`release/掼策手牌核对.exe`，由 [HandReview.spec](../HandReview.spec) 构建，或源码入口 `guance-hand-review`）以及**主程序内嵌实时标牌与案例复算体系**（`src/guance/presentation/hand_session.py`、`LiveHandStrip.qml` 与 `application/case_batch.py`）。预览器仅读取窗口画面或本地截图，适用于横向排开的本人手牌；点击「暂停预览」即释放窗口取帧。

## 核对一手牌

1. 在「目标」输入 `Q♠`、`方块10` 或 `大王 大王`。输入「空选」可以核对当前选中张数是否为零。
2. 也可以用「载入候选」打开本地 DanKS 建议 JSON，从下拉框选择候选。文件须包含 `view` 和 `result`，支持可选的 `declared_facts`。程序检查候选来源、局面版本、合法性和可见手牌。画面上出现红桃时也核对其级牌标志。
3. 绿色实框是玩家实际抬起的牌，蓝色虚框是目标所在的牌位。结果按点数、花色和张数核对。两张牌面完全相同时，已选中的那张优先。需要两张时会标出两个位置。

「打开图片」可以直接回看一张整窗截图。实时模式下，手牌或选中状态变化后要有两个连续取到的画面一致才显示结果。遇到遮挡或定位变化时会清掉旧框。

## 本机验收 · 2026-11-26

| 检查 | 实际结果 |
| --- | --- |
| 冻结的 20 张整窗画面 | 17 张清晰手牌的 354 个牌位逐张正确，包含 9 张有选中和 8 张空选画面。其余 3 张均等待。69 项目标牌核对通过 |
| 录像缩放 | 将同一组画面重采样到 75% 和 125%，然后平移，两档各 20/20 通过。原录像中同一手 16 张在约 959×569、1066×629、818×490 三种实际窗口尺寸下逐张一致 |
| 录像连续回放 | 以每秒 4 帧送入实时预览的选中核对逻辑。00:55–00:56 确认第 9 张 Q♦ 已选中。00:56.50 清掉旧框，00:56.73 已读到出牌后 25 张并提示手牌中缺少 Q♦ |
| 扩展回放 | 58 张清晰横排整手逐张正确，6 张遮挡和 1 张叠放均等待。与冻结用例有重叠 |
| 导入真实模型的离线候选 | 用交付的 CPU 权重对合成局面重新推理，5 个候选的排序和实体牌一致。首选落在录像手牌的第 4、5、7、9、10、12 位，画面实际选中第 18–22 位，核对结果为不一致 |
| 单文件 EXE | 在源码目录以外，以独立的空应用数据目录运行，9 项检查通过。无参数启动出现一个预览窗口，关闭后本次启动的两个进程全部退出 |
| 真实游戏窗口 | 本人实战手牌为 5♣、5♣、5♠、5♠、J♦。预先指定最左牌位，现场单击、再单击取消。连续三次结果为零张、仅第 1 张 5♣、零张。第 1 张牌角上移 30 像素后回到原位，其余四张高度一致。交付 EXE 对三张现场手牌画面复验通过。当前回合的实时 DanKS 候选绑定、另一台电脑和系统 DPI 变化仍待实测 |

证据保存在本机 `E:\guance-obs-20261122-163721\evidence\hand-reader-20261126`。逐帧评分见 `acceptance.json`，连续录像结果见 `sequence.json`，交付检查见 `package-checks.json` 和 `desktop-lifecycle.json`。可用 `preview-example.png` 查看原始程序界面。EXE 的 SHA-256 为 `04f02584ace4df4d08b0363aae311d11fa1524107311fc522a0cc8ae60fc2f6d`。

本次实战的三帧对照图为 `live-hand-20261126-205836-comparison.png`，独立复核结果为 `live-hand-20261126-205836-verified.json`。每张证据图只保留本人的手牌区域。在三步中的任一步遇到手牌变化或遮挡，记录器重新建立起点。

## 主程序内嵌联动与案例复算（Phase 1–2 已集成）

除独立预览工具外，主程序 `Guance` 已完成一期（实时当回合候选绑定）与二期（有界本地案例归档与批量离线复算）集成：

1. **实时候选槽位核对（`LiveHandPresenter` + `LiveHandStrip.qml`）**：主程序在本人有效回合接纳 DanKS 候选后，自动将 `(session_id, game_id, state_version)`、本人手牌、级牌与推荐候选绑定至可见手牌条，核对目标槽位与抬起状态；回合推进、过牌、遮挡或收到新状态时自动清除旧标记，过期结果绝不恢复旧框。
2. **有界本地案例库（`local_data/hand-cases/`）**：单写者 `HandCaseStore`（最多保留 8 例、总容量上限 32 MiB、保留期 7 天）记录当回合公开局面、`DeclaredFacts`、模型事件与清洗掉元数据块的授权牌角裁剪图，采用 HMAC 认证快照防篡改并支持强杀后日志自愈（`CaseJournal`）。
3. **导入导出与批量复算（`--case-batch`）**：在主程序「诊断」页可标记当前回合案例、导入/导出案例 ZIP，或对最多 8 个案例启动独立 `DanksCaseBatch` 离线复算（按权重指纹与 `SCORE_ABS_TOLERANCE = 1e-4` 逐项比对排名、牌型、实体牌与得分）；也可通过命令行运行：
   ```powershell
   .\.venv\Scripts\python.exe -m guance --case-batch <case1.zip> --case-batch-report <report.json>
   ```

各阶段详细验收记录见 [一期发布记录](HAND_REVIEW_PHASE1_RELEASE.md)、[二期规格](HAND_REVIEW_PHASE2.md)、[二期发布记录](HAND_REVIEW_PHASE2_RELEASE.md) 与 [1127 复查记录](HAND_REVIEW_RECHECK_20261127.md)。

## 开发验证

在项目根目录用 Python 3.12 x64 和项目的 `vision` 依赖运行以下命令。

```powershell
$data = 'E:\guance-obs-20261122-163721\evidence'
$out = Join-Path $data 'hand-reader-20261126'
python -B -m pytest -q -p no:cacheprovider tests/vision tests/domain tests/model/test_danks_v3_adapter.py tests/model/test_danks_v3_output_validation.py tests/architecture/test_import_boundaries.py
python -B scripts/verify_hand_selection.py read "$data/selection-state-inputs-20261126.zip" "$out/predictions.json"
python -B scripts/verify_hand_selection.py score "$out/predictions.json" "$data/selection-state-key-20261126.json" "$out/acceptance.json"
python -B "$out/verify-sequence.py" . 'E:\obs-video\2026-11-25 21-22-53.mp4'
python -B "$out/verify-package.py" 'release/掼策手牌核对.exe'
python -B "$out/verify-live-three.py" . live-hand-20261126-205836
```

相关回归 1,204 项通过。其中手牌核对专测 14 项通过。扩大到全部架构测试后共 1,227 项通过、1 项失败。MARVEL 阶段五的架构测试需要历史本地文件 `build/acceptance/guandan-marvel-v2-phase5-20261013/fixed-tolerances.json`，此工作区缺少该文件。分支起点的同一断言复验结果相同。
