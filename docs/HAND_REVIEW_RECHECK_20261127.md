# 掼策交付版全流程复查 · 2026-11-27

复查对象为 `release/Guance/Guance.exe`，SHA-256 `40fb6d9cdc762ae89b7e14f672a094467988b1f1b577754dc7820856bd75c084`。本次从实际交付目录重新运行，真实新局继续按照用户此前的决定延期。原先的二期签署报告保留其当时的结果。

**当前判定为有一项待修复。** 两次运行同一已冻结的时序用例，正式 EXE 均完成了流程并如实报告了取到的画面，但标记前的可核对时长分别为 13.984 秒和 13.922 秒，低于该用例 14.000 秒的下限。第二次是单独重跑。对应的标记后覆盖分别为 4.188 秒和 4.172 秒，达到该用例 4 秒下限。此次复查还复现并排除了一次容量误报。

## 分项结果

| 环节 | 新实测的结果 |
| --- | --- |
| 交付目录与样例 | 7,069 个文件的相对路径和内容哈希全部与发布清单相符，两个样例 ZIP 的指纹、CRC 均通过。[文件核查](../build/acceptance/delivery-review-20261127-075351/inventory.json) |
| 空配置启动与退出 | 将完整软件复制到源码目录外，使用空用户配置和仅系统 PATH，无参数启动于 3.610 秒出现主窗。关闭后所属进程剩余 0 个。该副本还走完 22 个二期回放步骤。[干净启动](../build/acceptance/delivery-review-20261127-075351/clean/clean-launch.json) |
| 识牌与模型 | 从录制材料和已标注整窗重新核对，17 张清晰手牌正确，3 张等待。一期 EXE 回放 64/64。1,682 帧历史经正式推荐链和交付版 CPU worker 回放，34/34 个合格回合得到结果，100/100 个候选通过独立牌规。[一期回放](../build/acceptance/delivery-review-20261127-075351/phase1/report.json) · [牌规结果](../build/acceptance/delivery-review-20261127-075351/historical/step3_oracle.json) |
| 用户可见诊断 | 普通原生窗口分别导入两个交付 ZIP，完成案例选择、中文摘要、同例连续导出两次、后台复算和取消。两次导出只产生一个 ZIP。二期样例摘要与实际显示证据一致，少选方块 J、多选第一张梅花 5。[原生二期检查](../build/acceptance/delivery-review-20261127-075351/native2-result.json) |
| 批量复算 | 按顺序得到一致、损坏、得分差异、输入缺失、不同权重、再次一致。使用正式 DanKS CPU 权重，坏例之后的好例仍得到正确排名。[混合批次](../build/acceptance/delivery-review-20261127-075351/batch/batch.json) |
| 交付样例与基础规则 | 用 release 中的 EXE 将两份原样例放在同一批，均得到“一致”。另行复跑领域规则与协议测试 1,210 项，全部通过。[两代样例结果](../build/acceptance/delivery-review-20261127-075351/delivered-samples.json) · [规则与协议回归](../build/acceptance/delivery-review-20261127-075351/protocol-rules.log) |
| 标记与响应 | 二期常规回放 22/22，通过时的前后覆盖为 14.047 秒和 4.265 秒。该次 GUI 复算收到 195 次定时器回调，25 毫秒定时器的实测 P95 间隔为 32 毫秒。独立持牌时序用例另有上文所列失败。[实际报告](../build/acceptance/delivery-review-20261127-075351/phase2/phase2-verdict.json) |
| 真实崩溃与损坏尾部 | 只对本轮隔离测试的 EXE 强制终止，截断末条恢复记录，再由普通 EXE 连续启动两次。均恢复到经校验的第 5 帧，先前已完成的案例保留，重复导出的 ZIP 哈希相同。[崩溃输入位置](../build/acceptance/delivery-review-20261127-075351/crash.log) · [两次恢复的原生报告位置](../build/acceptance/delivery-review-20261127-075351/native-recovered.log) |
| 日志与容量 | 4 MiB 单例、最多 6 图及 256 个事件行、8 例与七天轮转按同一压力用例复验。最重的导出为 3,943,006 字节。分配和替换边界的案例池峰值为 33,123,590 字节，低于 33,554,432 字节。[逐次写入核算](../build/acceptance/delivery-review-20261127-075351/quota-writer-boundaries.json) |
| 回归与环境清理 | 常规回归 665 项通过。配置原生 Windows、实战帧目录、截图输出及依赖冻结后，另外 4 项原先跳过的测试也全部通过。本轮测试结束后交付程序进程与采集端口监听数均为 0，真实用户配置目录的文件清单、大小和修改时间一致，5 项 Windows 代理配置一致。[常规回归](../build/acceptance/delivery-review-20261127-075351/regressions.log) · [补验 4 项](../build/acceptance/delivery-review-20261127-075351/four-opt-in.log) · [进程与配置](../build/acceptance/delivery-review-20261127-075351/state-after.json) · [代理核对](../build/acceptance/delivery-review-20261127-075351/network-after.json) |

## 两个异常的复现与解释

**持牌画面的小幅时间偏差。** 当前预览在手牌和选中状态均稳定时，会在距离上次留证至少 1 秒后，收到下一张真实新帧时才补一份时间证据。稳定输入的间隔轻微抖动时，两个证据帧可相隔约 1.2 秒。更早的一张可能刚好落在 15 秒窗外。用真实手牌和受控时钟逐一测试标记偏移，复现了同一边界。两次复验中的候选和选中牌位均正确，时间线如实标记了覆盖不足。本次复验沿用了原来的下限。[第一次时序断言](../build/acceptance/delivery-review-20261127-075351/stale.log) · [单独重跑](../build/acceptance/delivery-review-20261127-075351/timing-serial.log) · [受控时钟复现](../build/acceptance/delivery-review-20261127-075351/cadence-sweep.json)

**目录采样误报。** 首次异步扫描得到 33,911,325 字节。随后使用相同交付模块、输入和限额，在完整临时文件落盘且尚未替换时、替换后及恢复日志追加完成时直接统计。按原目录顺序跨越真实替换边界读取，重现了 33,911,285 字节的混合计数。临时名与正式名对应同一卷号、文件 ID 和字节数。该时刻替换前实际为 33,123,590 字节，替换后为 30,756,476 字节。此次共捕获三次同类误报，保留了最初失败输出和写入边界的实测证据。[原始失败](../build/acceptance/delivery-review-20261127-075351/frozen-limits.log) · [同一文件身份及真实峰值](../build/acceptance/delivery-review-20261127-075351/quota-writer-boundaries.json)

## 复现入口

在项目根目录执行，输出使用新的测试目录。普通启动、崩溃恢复与原生 UI 使用独立配置，采集和微信均保持关闭。

```powershell
python -B scripts/run_hand_phase1_acceptance.py --out <一期输出目录> --exe release/Guance/Guance.exe
python -B scripts/run_hand_phase2_acceptance.py --out <二期输出目录> --exe release/Guance/Guance.exe
python -B build/acceptance/hand-phase2/independent/replay.py --exe release/Guance/Guance.exe --sha 40fb6d9cdc762ae89b7e14f672a094467988b1f1b577754dc7820856bd75c084
```
