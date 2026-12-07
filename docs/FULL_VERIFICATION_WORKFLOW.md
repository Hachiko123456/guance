# Guance 全流程测试与发布验收手册（AI / 人工通用 SOP）

> 适用仓库：`d:\project\guance`（Windows 10/11，PowerShell 5.1，Python 3.12 x64）
> 标准解释器：`C:\Users\yhx\AppData\Local\Programs\Python\Python312\python.exe`（下称 `$PY`）
> 用途：每次大改、新模型接入、UI 调整或打包发版前，直接把本文档交给大模型，即可按统一门禁逐层跑完完整回归与冻结实测，杜绝漏测、假绿与口头总结。

---

## 0. 如何向大模型下达测试指令

以后任何大改完成后，直接对大模型说：

- **日常大改（推荐默认）**：`请按 docs/FULL_VERIFICATION_WORKFLOW.md 执行 standard 级全流程测试`
- **局部快检**：`请按 docs/FULL_VERIFICATION_WORKFLOW.md 执行 quick 级测试`
- **打包发版前终验**：`请按 docs/FULL_VERIFICATION_WORKFLOW.md 执行 release 级全流程验收（含冻结 Guance.exe 与 Phase 8 审计）`

### 执行铁律（大模型必须遵守）
1. **逐条实跑、严禁口头过关**：每一层都必须亲自运行真实命令并记录精确通过数/失败数/耗时/退出码；历史日志或之前轮次的总结不能替代当前候选代码树实测。
2. **PowerShell 5.1 语法**：严禁使用 `&&` 或 `||`，使用 `;` 串联并显式检查 `$LASTEXITCODE`。
3. **禁止削弱或绕过门禁**：不得修改或删除断言来“凑绿”；不得篡改无关未提交修改；不得向仓库提交临时文件、截图或 `local_data/` 内容（临时脚本与离屏截图统一放在临时目录或会话 `scratch/` 目录）。
4. **安全与隐私红线**：全流程测试期间严禁日志/CSV/报告泄露 Cookie、`Authorization`、CA 私钥、对手残牌（`3008.field13`）或玩家身份信息（`3008.field22`）；严禁修改 `src/guance/infrastructure/model/danks_v3/vendor/**`。

---

## 1. 测试分级矩阵（`quick` / `standard` / `release`）

| 验收层 | 验证目标 | 预计耗时 | `quick` | `standard` | `release` |
|---|---|---:|:---:|:---:|:---:|
| **L0 静态、红线与仓况门禁** | 字节码编译、空白检查、`vendor_manifest` `25/25`、不动清单与 `local_data` 追踪隔离 | ~5s | 必跑 | 必跑 | 必跑 |
| **L1 架构、协议、领域与存储** | 分层导入边界、实时协议解析、状态机/局势引擎、SQLite Schema v3 战绩与回填、录局采集 | ~30s | 必跑 | 必跑 | 必跑 |
| **L2 模型、ONNX 推理与无 Torch 隔离** | DanKS V3 ONNX/Torch 推理、4 层安全与对拍门禁、模型目录选型、严格 `sys.meta_path` 阻断 `torch` 隔离运行 | ~4m | 仅核心 | 必跑 | 必跑 |
| **L3 视觉、抓包与控制器集成** | 识牌/按钮/弹窗视觉（含 `case_batch`）、本地抓包、控制器/桥接集成（Qt 进程隔离） | ~90s | 改相关必跑 | 必跑 | 必跑 |
| **L4 QML 展示、UI 验收与离屏审图** | `test_qml`、UI 验收契约、`--frozen-smoke`；**凡改动 QML/Theme/ViewModel 时强制深/浅/窄屏 PNG 逐张肉眼审图** | ~30s | 改 UI 必跑 | 必跑 | 必跑 |
| **L5 打包契约与 `danks-onnx` 构包** | 打包/Spec/Hook/Phase 8 单测；`release` 级实打 `release/Guance` 并校验体积、ZIP、3 枚 ORT 哈希、零 Torch、零重复 CRT | ~2.5m | — | 仅单测 | 必跑（含构包） |
| **L6 冻结 `Guance.exe` 纯净隔离全链路** | 剥离 `PYTHONPATH`/系统 Python `PATH` 与独立 `GUANCE_DATA_DIR` 下实测 `--version`、`--frozen-smoke`（`module_guards` 全 `False`）、`--exit-after 1.5`、`mitmdump`、`--model-worker`（`GUANCE_DANKS_NATIVE=1` 领出/跟牌对拍 PyTorch）与无 Torch 导入新 `.onnx` 包闭环 | ~35s | — | — | 必跑 |
| **L7 Phase 8 闭环审计与台账落盘** | `run_phase8_package_acceptance.py --profile danks-onnx`（`pe`/`qt`/`crt` 零重复/`privacy`/`license`）+ 汇总验收表写入 `docs/agent/STATE.md` | ~45s | — | — | 必跑 |

---

## 2. 已知环境前置排除项（透明白名单，严禁扩大）

以下 **3 项** 为仓库已知与本地未构建旧阶段夹具/历史哈希绑定的既有项，仅在对应目录批量运行时允许显式 `--ignore`（其余任何失败均视为真实阻断，必须修复）：

1. `tests/domain/test_declaration_fixture_identity.py`：仓库既有 `guandan_declaration_rules_v1.json` 哈希差异（与新功能无关；如本次改动涉及宣言规则夹具则不得忽略）。
2. `tests/integration/test_phase5_offline_acceptance.py`：依赖本地未生成的可选产物 `build/acceptance/guance-model-platform-20261016/phase2/runtime/.../runtime.json`。
3. `tests/architecture/test_marvel_v2_phase5_boundaries.py`：依赖本地未生成的可选产物 `build/acceptance/guandan-marvel-v2-phase5-20261013/fixed-tolerances.json`。

> **进程隔离注意**：`tests/integration/test_autoplay_bridge.py` 必须与非 Qt 批次**分进程独立运行**，避免同进程内 Qt Application 状态干扰触发 Windows access violation。

---

## 3. 分层详细执行步骤与命令

统一在仓库根目录 `D:\project\guance` 执行，先设解释器变量：

```powershell
$PY = 'C:\Users\yhx\AppData\Local\Programs\Python\Python312\python.exe'
```

### L0：静态、红线与仓况门禁（P0 阻断）

```powershell
& $PY -B -m compileall -q src tests scripts; Write-Output "compileall=$LASTEXITCODE"
git diff --check; Write-Output "diff_check=$LASTEXITCODE"
& $PY -B -c "import sys; sys.path.insert(0, 'src'); from guance.infrastructure.model.danks_v3.source_identity import verify_vendor_manifest; res = verify_vendor_manifest(); print(res); assert res == {'files': 25, 'manifest_entries': 25}"
git ls-files "local_data/*"; git ls-files "*.pt"; git ls-files "*.onnx"
git status -sb
```

**通过标准**：
- `compileall=0`、`diff_check=0`
- `verify_vendor_manifest() == {'files': 25, 'manifest_entries': 25}`
- `git ls-files "local_data/*"` / `"*.pt"` / `"*.onnx"` 均为空（严禁大权重或用户数据入库）
- 不动清单（`src/guance/infrastructure/model/danks_v3/vendor/**`、既有 `.pt` 权重）无未经授权修改

---

### L1：架构、协议、领域、SQLite 存储与录局采集（P0 阻断）

```powershell
& $PY -B -m pytest `
  tests/architecture/test_import_boundaries.py `
  tests/architecture/test_canonical_capture_boundaries.py `
  tests/protocol `
  tests/domain --ignore=tests/domain/test_declaration_fixture_identity.py `
  tests/infrastructure/test_sqlite_win_stats.py `
  tests/training_data `
  -q
```

**通过标准**：退出码 `0`、`0 failed`（若本地 `local_data/data/guance.db` 曾被改动，额外执行 `PRAGMA integrity_check` 确认为 `ok`）。

---

### L2：模型、ONNX 推理、混合目录与无 PyTorch 隔离（P0 阻断）

#### L2-A：标准模型全量套件
- **`quick` 级**：
  ```powershell
  & $PY -B -m pytest tests/model/test_danks_v3_onnx_runtime.py tests/model/test_danks_v3_core.py tests/model/test_danks_v3_loader.py tests/model/test_danks_v3_provider.py tests/model/test_catalog.py -q
  ```
- **`standard` / `release` 级**：
  ```powershell
  & $PY -B -m pytest tests/model tests/integration/test_catalog_selection.py -q
  ```

#### L2-B：严格 `sys.meta_path` 无 PyTorch 隔离测试（`standard` / `release` 必跑）
验证在彻底阻断 `torch` 导入的隔离环境中，ONNX 运行时、核心引擎、混合目录选型与 `build_bundle()` 全链路通过且 `"torch" not in sys.modules`：

```powershell
& $PY -B -c "import importlib.abc, sys, pytest
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ModuleNotFoundError('torch blocked')
        return None
sys.meta_path.insert(0, BlockTorch())
rc = pytest.main(['tests/model/test_danks_v3_onnx_runtime.py', 'tests/model/test_danks_v3_core.py', '-q'])
assert 'torch' not in sys.modules, 'torch leaked!'
raise SystemExit(rc)"
```

#### L2-C：若改动了模型推理/导出脚本或新增了权重（条件必跑）
1. 运行 `scripts/export_danks_onnx.py` 导出 `.onnx` 至 `local_data/models/catalog/`（严禁写入 `data/models/catalog/`），核实 `0 NonZero`、`0 EXTERNAL`、`14` 项 `metadata_props`、`atol=1e-5, rtol=1e-6` 与 `100%` Top-1 门禁；
2. 固定 `GUANCE_DANKS_NATIVE=1`，独立子进程复测 `intra_op_num_threads=2` 下冷启动 `< 1.0 s`、P50 `forward_ms <= 3.0 ms`、1,000 回合 RSS 无泄漏。

**通过标准**：L2-A 与 L2-B 均退出码 `0`、`0 failed`，`local_data/models/catalog/` `scan_catalog` `problems == ()`。

---

### L3：视觉识别、抓包与集成测试（P0 阻断）

```powershell
# 批次 3A：视觉、本地抓包与运行时
& $PY -B -m pytest tests/vision tests/local_capture tests/runtime -q; Write-Output "l3a=$LASTEXITCODE"

# 批次 3B：自动出牌桥接（独立进程防 Qt 干扰）
& $PY -B -m pytest tests/integration/test_autoplay_bridge.py -q; Write-Output "l3b=$LASTEXITCODE"

# 批次 3C：其余集成测试
& $PY -B -m pytest tests/integration --ignore=tests/integration/test_autoplay_bridge.py --ignore=tests/integration/test_phase5_offline_acceptance.py -q; Write-Output "l3c=$LASTEXITCODE"
```

**通过标准**：`l3a=0`、`l3b=0`、`l3c=0`，`0 failed`。

---

### L4：QML 展示、UI 验收与离屏视觉审图（P0 阻断）

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
& $PY -B -m pytest tests/presentation tests/ui_acceptance -q; Write-Output "l4_pytest=$LASTEXITCODE"
& $PY -B -m guance --frozen-smoke --smoke-theme dark --smoke-state demo; Write-Output "l4_smoke=$LASTEXITCODE"
```

**条件强制门禁（凡修改了 `src/guance/presentation/qml/**`、`Theme.qml` 或 `viewmodel.py` 必跑，详见 `.agents/skills/guance-qml-ui/SKILL.md`）**：
1. 离屏加载 Windows 字体（`QT_QPA_FONTDIR=C:\Windows\Fonts` + `QFontDatabase.addApplicationFont(msyh.ttc)`）渲染受影响页面在 **深色 560×860**、**浅色 560×860** 与 **窄屏 420×680** 的 PNG 到临时目录；
2. 大模型必须调用 `read_file` **逐张肉眼审图**，确认无文字截断、无元素重叠、无非法 QML 模块、无暗/浅对比度缺陷；
3. 校验 `FakeViewModel` 兼容性与全部受测 `objectName` 契约零破坏。

**通过标准**：`l4_pytest=0`、`l4_smoke=0`；改动 UI 时离屏审图 0 视觉缺陷。

---

### L5：打包契约回归与 `danks-onnx` 构包（`standard` 跑单测，`release` 跑全构包）

#### L5-A：打包与验收单测（`standard` & `release` 必跑）
```powershell
& $PY -B -m pytest `
  tests/acceptance/test_hand_review_packaging.py `
  tests/acceptance/test_phase8_packaging.py `
  tests/acceptance/test_final_gpu_package_profile.py `
  tests/acceptance/test_offline_delivery_tools.py `
  tests/acceptance/test_ui_boundary_acceptance.py `
  tests/acceptance/test_rematch_replay.py `
  -q
```

#### L5-B：重建 `release/Guance`（`release` 必跑，默认使用最新已验 `.onnx` 模型包）
```powershell
& $PY -B scripts/build_release.py `
  --profile danks-onnx `
  --capture-backend go `
  --catalog-bundle local_data/models/catalog/danks-v3-newretv3-hco-u000020-onnx `
  --exclude-legacy-model `
  --danks-rules-source build/acceptance/windows-live-exe-20261122/rules-source `
  --danks-native-dir runtime/local/danks_native `
  --dist-archive 7z
```
*(如需预装 `danks-v3-newretv3-hco-u000050-onnx` 或后续新导出 `.onnx` 包，替换 `--catalog-bundle` 路径即可；如需应急回退旧 mitmproxy，可传 `--capture-backend mitmproxy`。)*

**构建后强核验指标**：
- `release/Guance` 体积在预期基线内（当前基线 **`~276 MB`** / LZMA2 固实 `.7z` **`~78 MB`**；显著膨胀 `> +15 MB` 须追查原因）
- `release/Guance` 内 `0` 个 `torch` 命名文件、`0` 个 `*cuda*`/`*directml*`/`*tensorrt*` 文件、`0` 个 `.pt` 文件、`0` 个 `python314.dll`、`0` 个 `QtWidgets.pyd`/`Qt6Widgets.dll`、`0` 处重复受控 CRT DLL（含抓包组件全包在内）
- `_internal/danks_runtime/site-packages/onnxruntime/capi/` 下 3 枚原生二进制（`onnxruntime.dll`、`onnxruntime_pybind11_state.pyd`、`onnxruntime_providers_shared.dll`）SHA-256 与源 wheel 字节级一致
- `validate_hand_review_package(REPO, INTERNAL, enabled=True)` 通过

---

### L6：冻结 `release/Guance/Guance.exe` 纯净隔离全链路实测（`release` P0 阻断）

在**完全隔离的子进程环境**中运行（清空 `PYTHONPATH`、`PATH=C:\Windows\System32;C:\Windows`、全新临时 `GUANCE_DATA_DIR`、`QT_QPA_PLATFORM=offscreen`）：

1. **`Guance.exe --version`**：退出码 `0`，输出 `0.1.0`。
2. **`Guance.exe --frozen-smoke --smoke-theme dark --smoke-state demo --smoke-report <tmp.json>`**：退出码 `0`，`status == "passed"`，`main_window_created == True`，`qml_errors` 为空，且 **`module_guards` 全部为 `False`**（含 `torch_loaded`、`onnxruntime_loaded`、`external_guandan_loaded`、`native_guandan_loaded`、`marvel_runtime_loaded`）。
3. **`Guance.exe --exit-after 1.5`**：退出码 `0`，`stderr` 无 `TypeError` / `QObject::disconnect`，临时 `GUANCE_DATA_DIR/models/catalog/` 仅自动 seed 出打包的 `.onnx` 目录。
4. **`_internal/runtime/capture/guance-capture.exe --version`**：退出码 `0`，输出 `guance-capture 0.1.0 (go-mitmproxy v1.9.5)`（并能在隔离 `confdir` 正常生成 `mitmproxy-ca-cert.cer`）。
5. **`Guance.exe --model-worker --model-bundle <packaged-onnx> --threads 2`（强制 `GUANCE_DANKS_NATIVE=1`）**：
   - `loaded` 事件含 `runtime == "onnx"`、`device_evidence == "danks.v3.cpu.native"`、冷启动 `< 1.0 s`、`stderr == ""`；
   - 发送真实 Lead（`danks-p1-open-00`）与 Follow（`danks-p1-follow-00`，携带 `DeclaredFacts`）推理请求，结果全部通过 `validate_advice_for_view`，并与宿主机 PyTorch 同权重模型对拍：**Top-1 100% 一致**，分数差 `< 1e-4`。
6. **无 Torch 建包与导入闭环**：在 `BlockTorch` 子进程（`"torch" not in sys.modules`）中用 `build_bundle()` 将第二个 `.onnx` 权重（如 `u000050-onnx`）建包，再交由隔离冻结 `Guance.exe --model-worker` 完成加载与 Lead/Follow 推理。

---

### L7：Phase 8 闭环审计与终态台账（`release` P0 阻断）

1. 将 `release/Guance` 复制到临时目录并移除临时副本中的 `_internal/runtime/capture`（或 `_internal/runtime/mitmproxy`）（构造无抓包评估副本，不改动原 `release/Guance`），执行：
   ```powershell
   & $PY -B scripts/run_phase8_package_acceptance.py `
     --profile danks-onnx `
     --package-root <temp_nocap_copy> `
     --evidence-root <temp_evidence_dir>
   ```
   **通过标准**：退出码 `0`，`summary.status == "passed"`，`pe == "passed"`（`0` unresolved、`0` duplicate_conflicts、`all_amd64 == True`）、`qt == "passed"`（`hand_review.status == "passed"`）、`crt == "passed"`（**`duplicates == {}`**）、`privacy == "passed"`（`declared_model_weights >= 1`、`checkpoint_present == False`、`forbidden_paths == []`、`sensitive_hits == []`）、`license == "passed_for_local_evaluation_only"`（包内 `onnxruntime` 元数据版本/许可证准确读出）。
2. 清理所有临时目录与临时 ZIP（确保 `git status -sb` 零污染）。
3. 将全部实测结果、版本号、体积、耗时与剩余风险如实更新至 `docs/agent/STATE.md`。

---

## 4. 不可替代的人工真机冒烟清点（每次发版前 3 分钟）

自动化通过后，以下 4 项涉及真实微信桌面渲染与系统代理网络，建议您在真机双击 `release/Guance/Guance.exe` 快速点检：
1. **启动与选模**：确认「设置 → 模型中心」可正常刷新/切换 `[ONNX]` 模型，点「开始使用」后无弹窗报错；
2. **实窗截屏与代理抓包**：开 1–2 局真实大掼蛋（如有使用梯子/Clash，顺手测一次上游代理模式），确认发牌、手牌识别、记牌器、推荐 Top-5 正常刷新；
3. **自动操作边界**：确认 `F9` 急停生效、开局加倍/出牌动作与目标按钮对齐；
4. **战绩与落库**：对局结束后切到「战绩」页，确认该局场次（初级/中级）、净豆盈亏、模型 ID 与时长准确入库。

---

## 5. 大模型汇报输出模板（强制格式）

测试完成后，大模型必须按以下结构汇报，严禁模糊概括：

```markdown
### 全流程测试结论（级别：quick / standard / release）
- 总体结论：PASS / FAIL（附阻断项列表）
- 测试树状态：`git status -sb` 摘要、`verify_vendor_manifest()`、`compileall`、`git diff --check`

| 层级 | 执行命令摘要 | 实测结果（passed / skipped / failed / 耗时） | 结论 |
|---|---|---|---|
| L0 静态与红线 | ... | ... | PASS/FAIL |
| L1 架构/协议/领域/存储 | ... | ... | PASS/FAIL |
| L2 模型/ONNX/无Torch隔离 | ... | ... | PASS/FAIL |
| L3 视觉/抓包/集成 | ... | ... | PASS/FAIL |
| L4 QML/UI/离屏审图 | ... | ... | PASS/FAIL |
| L5 打包单测/体积/哈希 | ... | ... | PASS/FAIL/N/A |
| L6 冻结EXE纯净隔离 | ... | ... | PASS/FAIL/N/A |
| L7 Phase 8 闭环审计 | ... | ... | PASS/FAIL/N/A |

- 发现与修复项 / 剩余风险（含人工真机点检提醒）
```
