# 发布说明（当前为本机评估与受控交付，不是商业发行）

## 交付内容与包身份区分

主程序交付单元始终是完整的 `Guance/` onedir 目录，不是单独的 `Guance.exe`。当前必须严格分开描述以下五类交付形态：

| 交付形态 | 核心组件边界 | 当前状态 |
|---|---|---|
| 当前源码工作区（`python -m guance`） | 包含截至 2026-12-26 的 `danks_v5` ONNX+S1 引擎、黑曜石四页战术 HUD、P0 热路径零拷贝单飞去重、SQLite `guance.db` Schema v7、双机 E2EE 战绩实时同步与本地存储空间治理代码 | 源码全层回归、离屏截图审视与 `--frozen-smoke` 通过 |
| `danks-onnx` 完整包 / 云端瘦包（`.\ops.ps1 pack-full` / `pack-thin`） | 包含 CPython 3.12、精简 Qt/QML（剔除无引用 `QtOpenGL.pyd`/`QtNetwork.pyd`）、ONNX Runtime、`S1` vendored 引擎、轻量采集 helper 与可选内置 ONNX 模型或 `model_hub.json`/`emqx_preset.json` 密封预设（零 PyTorch 依赖） | 主力实桌受控评测交付形态；支持 `--self-test-model` 免开局真机体检 |
| `danks-cpu` 历史便携包（`--profile danks-cpu`） | 包含 CPython 3.12、Qt/QML、legacy DanKS V3 PyTorch CPU 模型包、4 个哈希锁定牌规文件与采集 helper | 历史包内回归与离线案例复算基线 |
| 本机自包含 MARVEL GPU 包（`--profile marvel-gpu`） | 包含 `torch 2.13.0+cu126`、CUDA DLL、冻结 MARVEL source/native、iter2000 checkpoint 与 descriptor；`capture=false` | 仅限本机离线评估；跨机/不同驱动未验证 |
| `no-capture` 离线评估包（`--exclude-capture-runtime`） | 仅含 FableDan（NumPy）与 Qt/QML，不含 Torch、MARVEL、DanKS 或采集 helper | 无网络离线评估与包级 smoke 基线 |
| 独立 `掼策手牌核对.exe`（`HandReview.spec`） | 单文件窗口/图片手牌核对工具，不含网络采集、代理修改或模型推理子进程 | 离线与单文件实窗验收已通过 |

目录结构（本轮 GPU 包）：

```text
Guance/
├─ Guance.exe
├─ START_HERE.md
├─ NOTICE.md
├─ README.md
├─ capability-manifest.json
├─ SHA256SUMS
└─ _internal/
   ├─ PySide6/                  # 使用到的 Qt/QML 子集
   ├─ guance/presentation/qml/ # 应用 QML
   ├─ data/.../best.npz        # 仅本地评估授权的 FableDan 权重
   └─ marvel_runtime/
      ├─ site-packages/torch/  # torch 2.13.0+cu126 + CUDA DLL
      ├─ source/               # Phase 2 冻结 MARVEL source/native
      ├─ checkpoint/           # 真实 iter2000 checkpoint
      └─ bundles/              # 只读 descriptor
```

旧 no-capture 评估包**没有** `_internal/runtime/`、`mitmdump.exe`、`python314.dll`、
Torch、MARVEL runtime/source 或 checkpoint。本轮 GPU 包包含 `marvel_runtime`，但仍
**没有** capture helper、`python314.dll`、抓包、证书、日志或用户配置。缺少 `_internal`
会导致 Qt、QML 或模型加载失败。

## 发布前（本轮为本地验收，不创建 Release）

```powershell
.\.venv\Scripts\python.exe -m compileall -q src scripts
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -B scripts\build_release.py --exclude-capture-runtime `
  --dist-dir build\acceptance\<task>\package\dist `
  --work-dir build\acceptance\<task>\package\work
& .\build\acceptance\<task>\package\dist\Guance\Guance.exe --version
```

记录：源码 HEAD、branch、dirty 状态、tracked diff hash、untracked allowlist、
逐文件 SHA-256、onedir ZIP 的 SHA-256/bytes/时间、Python/PyInstaller/Qt/NumPy
精确版本、构建日志、smoke 报告、能力清单、局限和回滚步骤。
目录没有单个天然文件哈希，不能只写“目录 SHA-256”而不给计算方式。

**本轮不创建 GitHub Release、不上传源码/ZIP/二进制、不发布或销售。**
`REDISTRIBUTION_NOT_AUTHORIZED`；第三方与权重权利见
[第三方依赖与再分发](THIRD_PARTY_AND_REDISTRIBUTION.md)。

## 目标机限制

- Windows 10/11 x64；CPython 3.12 闭包；不需要单独安装 Python 或 NumPy。
- 评估包不提供真实采集；capture 状态为 unavailable，不会发现或启动系统 mitmproxy。
- MARVEL 需要外部 runtime/checkpoint 与 Torch；评估包内明确 unavailable/fail-closed。
- `local_data/`（位于 `Guance.exe` 同级目录或源码根目录，可通过 `GUANCE_DATA_DIR` 覆盖）中的用户偏好、`guance.db` 战绩库、日志、导出、证书和代理租约不随发布目录分发；每台机器、每个用户都需要重新确认证书和代理授权，且每次启动时自动续局与受控自动出牌均强制默认关闭。
- 自动化 smoke 不能替代 DPI、多屏、杀毒软件、防火墙、direct/upstream 和真实连接
  实机验证；本轮也未证明跨机可移植性。

## 发布安全

包与源码快照不得包含开发机证书、个人配置、抓包、日志、凭据、代理租约、
隐藏对手手牌、模型训练数据或未授权权重。任何代理或 helper 残留都阻止交付。

## 回滚

保留上一个已验证的完整 onedir 目录和对应源码快照。回滚时替换整个目录，不只替换
exe；用户目录中的配置和证书状态由应用自身的恢复流程处理。回到原 CPU 环境：
取消 `GUANCE_MODEL_DEVICE`，使用原 `py -3.12 -m guance`，不要删除用户数据或旧证据。
