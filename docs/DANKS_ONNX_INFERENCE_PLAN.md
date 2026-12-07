# DanKS V3 去 PyTorch ONNX Runtime 推理与轻量化打包实施方案（v2 核验定稿）

> 分支：`opt/danks-numpy-slim`（基于 `main` 提交 `7bc9558`）  
> 状态：v2 核验修订稿（结合仓库源码与本机 `torch 2.13.0+cpu` 实测完成纠偏，与 `docs/DANKS_NUMPY_INFERENCE_PLAN.md` 纯 NumPy 方案平行供选型，待审批启动实施）  
> 约束：不修改 `src/guance/infrastructure/model/danks_v3/vendor/` 下任何上游源码文件（`verify_vendor_manifest()` 保持 `25/25`）；严禁静默切换模型、静默回退或削弱任何既有安全边界与验收测试；`danks_case_batch.py` 与 `__main__.py --case-batch` 的固定 `danks-v3-top10-v1` 契约原样保留。

---

## 1. 背景与优化目标

当前完整实桌版 `release/Guance` 目录体积为 **`655.18 MB`**（ZIP **`228.69 MB`**），其中 CPU PyTorch 运行时（`_internal/danks_runtime/site-packages/`）占 **`~357 MB`（54.5%）**。

本方案通过 **离线将 DanKS V3 Actor（`policy_forward`）导出为自包含 `.onnx` 模型 + 运行期通过 `_internal/danks_runtime/site-packages/` 独立挂载精简 `onnxruntime` CPU 执行推理**，完全消除生产打包中的 PyTorch 依赖，免去手写神经网络算子，并在未来升级网络结构时保持推理代码免修改：

| 指标 | 当前状态（含 PyTorch CPU） | ONNX Runtime 方案目标 | 对比纯 NumPy 方案（参考） |
|---|---:|---:|---:|
| `release/Guance` 目录总大小 | `655.18 MB` | **`~325–340 MB`** | `~298 MB` |
| ZIP（Deflate-6）分发体积 | `228.69 MB` | **`~125–135 MB`** | `~115 MB` |
| 单模型权重体积 | `17.31 MB`（`.pt`，含未用 Critic） | **`~8.9 MB`**（仅 Actor `.onnx`） | `17.31 MB`（原始 `.pt`） |
| `--model-worker` 冷启动加载（B1 Native） | `~3.9 s` | **`~0.4–0.9 s`** | `< 0.5 s` |
| 单手前向延迟（`forward_ms`） | `~6.7 ms` | **`~1–3 ms`**（全图 C++ SIMD 融合） | `~2–6 ms` |
| 新增第三方依赖 | — | `onnxruntime` CPU（`~35–45 MB` 展开） | `0 MB` |
| 新权重接入方式 | 直接导入 `.pt` | 开发机先运行导出脚本 `.pt → .onnx` | 直接导入 `.pt` |
| 未来大改网络架构维护成本 | — | **极低**（重新导出 `.onnx` 即可） | 需同步重写 NumPy 前向 |

---

## 2. 可行性实证与架构优势

1. **极窄的推理边界**：DanKS V3 的检索、`NewRet-v3` 势函数、B1 Native `.pyd` 加速、特征工程、合法性校验与协议适配均不依赖 PyTorch；只需替换 `policy_forward(state, candidates, mask, history) -> logits`。
2. **Actor 天然支持无分支静态图（已在本机 `torch 2.13.0+cpu` 实测验证）**：
   - `vendor/danks/training/model.py`（L118–186）中的 `CardTokenEncoder` 在 `static_batch=True` 路径下，全空行（`PASS` / 填充槽）通过 `padding_mask[..., 0] &= ~all_empty` 防止 Attention `NaN`，再于末尾乘以 `nonempty` 归零，与 `static_batch=False` 的稀疏压缩路径对**任意输入（包括全 `PASS` 必过局面）数学 100% 等价**；
   - `sort_keys = where(weights > 0, pos, pos + 54)` 中全部 54 个键值严格互异，ONNX `TopK(largest=0, sorted=1)` 不存在平票排序歧义；
   - 本机对真实 `danks-v3-newretv3-hco-u000020` 实测 `torch.export.export`（仅设 `actor_phase_encoder.card_encoder.static_batch = True`，零 monkeypatch）：成功产出 `563` 节点静态图、`has_nonzero=False`，底层算子干净落至 `aten.gru.input` 与 `aten.scaled_dot_product_attention.default`。
3. **格式驱动的显式零回退边界**：
   - `.onnx` 模型包在 `manifest.json` 中显式声明 `backend="onnx"`、`runtime="onnx"`、`artifact_format="onnx"`，与 `.pt` 模型包（`torch`/`torch`/`pt`）彻底隔离；
   - `.onnx` 包**只走 ONNX Runtime**（缺 `onnxruntime` 时 fail-closed 报 `MODEL_UNAVAILABLE`），`.pt` 包**只走 PyTorch**（缺 `torch` 时 fail-closed 报 `MODEL_UNAVAILABLE`），严格遵守“严禁静默回退”红线。

---

## 3. 核心架构与实现规范

### 3.1 离线导出与建包脚本（`scripts/export_danks_onnx.py`）

该脚本**仅在装有 PyTorch + `onnx` + `onnxscript` + `onnxruntime` 的开发机运行**，不进入冻结运行时：

1. **导出前严格校验源 `.pt`（不跳过 Critic 校验）**：
   - 调用既有 `load_selector(pt_path, expected_sha256=...)` 加载源 `.pt`，完整执行 SHA-256、全部 185 个张量（含 Critic）strict key、`isfinite` 与全部 11 项 schema 契约校验，确保绝不把损坏权重导出成合法 `.onnx`。
2. **不改 `vendor/model.py` 实现 100% 静态无分支导出（实测路线定型）**：
   - **主路径（优先）**：对 `copy.deepcopy(loaded.model).eval()` 仅设置 `model.actor_phase_encoder.card_encoder.static_batch = True`，包一层只调用 `policy_forward` 的 `ActorExportWrapper(nn.Module)`，使用 PyTorch 2.9+ 默认主线 **`torch.onnx.export(..., input_names=("state", "candidates", "mask", "history"), output_names=("logits",), opset_version=18, dynamo=True, external_data=False)`** 导出单文件自包含 `.onnx`（约 `~8.9 MB`）。
   - **为何不默认采用 `dynamo=False`**：本机 `torch 2.13.0+cpu` 实测证实，直接对 `actor_phase_encoder.card_encoder` 覆写静态前向并跑 `torch.onnx.export(..., opset_version=17, dynamo=False)` 会因 `nn.TransformerEncoder` 的 MHA fastpath 当场抛 **`UnsupportedOperatorError: Exporting the operator 'aten::_native_multi_head_attention' to ONNX opset version 17 is not supported`**；且 `dynamo=False` 已被 PyTorch 2.9+ 标为 `DeprecationWarning: The feature will be removed` 并触发 27 条 `TracerWarning`。仅当阶段 1 实测 `dynamo=True` 在 ORT 图融合遇到不可解问题时，才回退备选路径，且备选路径**必须同时**：
     1. 显式调用 `torch.backends.mha.set_fastpath_enabled(False)`；
     2. 仅精准覆写 `model.actor_phase_encoder.card_encoder.forward`（注意模型同时存在 `critic_phase_encoder.card_encoder`，不得误改或漏改）。
   - **导出图强断言**：导出后立即用 `onnx` 解析计算图，断言**零 `NonZero` 节点**、**零外部数据引用（`TensorProto.EXTERNAL`）**、输入输出精确为固定 4 进 1 出 `FLOAT`（`float32`）。
3. **全量语义契约写入 ONNX `metadata_props` + Schema v2 合法建包**：
   - 陷阱说明：`src/guance/infrastructure/model/manifest.py`（L103–107）对 `manifest.json` 实施**严格封闭键集校验**（`if data.keys() - allowed: raise ModelBackendError("MANIFEST_INVALID")`），**绝不能往 `manifest.json` 塞自定义字段**。
   - **ONNX 内嵌 11 项完整语义契约 + 溯源元数据**（对齐 `loader.py` L144–167）：
     - 在导出脚本落盘前向 `onnx_model.metadata_props` 写入以下全部字符串键值对，确保 `.onnx` 脱离 `manifest.json` 独立存在时仍具备完整自描述语义契约（防范未来同维度不同特征语义的静默错配）：
       - 维度与容量：`state_dim="444"`、`candidate_dim="121"`、`history_length="15"`、`history_event_dim="61"`、`candidate_capacity="10"`；
       - 6 项语义契约：`feature_version`、`model_type`、`history_protocol`、`history_event_semantics`、`action_support`、`team_belief_protocol`；
       - 溯源审计：`source_pt_sha256`、`export_opset`、`exporter_version`。
   - `manifest.json` 严格遵守 Schema v2 键集：`backend="onnx"`、`runtime="onnx"`、`artifact_format="onnx"`、`runtime_contract="danks.declared-facts.v1"`（同时 provider 兼容 `danks.v3.onnx.cpu.v1`）。
   - **防 `DUPLICATE_MODEL_ID` 冲突**：`catalog.py` 不允许同目录存在相同 `model_id`。导出建包默认使用独立 `model_id`（如 `danks-v3-newretv3-hco-u000020-onnx`），同时写出标准 `SHA256SUMS`。
4. **导出即自动化对拍门禁（经 `float32` ULP 与真实分差校准）**：
   - **为何必须使用带小 `rtol` 的混合容差，且严禁放宽到 `rtol=2e-5`**：
     - 本机实测全部 7 个存量 `.pt` 权重在开局基准上的真实 logit 分布：主力及较新的 5 个权重（含 `hco-u000020`、`retv2-armb-u000040`、`u000331`、`u000600`、`u000664`）在 **`[-49.9, -31.5]`**（1 ULP ≈ `3.8e-6`）；但历史权重 `danks-v3-top10-v1` 低至 **`-293.5 ~ -627.6`**（1 ULP = `3.05e-5 ~ 6.10e-5`），`danks-v3-phase2-s1-u000150` 低至 **`-214.9`**（且其真实 Top-1 `-194.529` 与 Top-2 `-194.543` 的分差仅 **`0.014`**）。
     - 若死卡绝对误差 `< 1e-5`，在 `ORT_ENABLE_ALL` 全图融合下，历史大负值权重因 1–3 ULP 的 FMA 归约差异必然自锁中止；
     - 反之若把 `rtol` 放到 `2e-5`（`float32` 约 168 ULP），在 `-627` 处允许误差达 `0.0126`（比 `case_batch.py` L22 的 `SCORE_ABS_TOLERANCE = 1e-4` 宽松 126 倍，逼近 `u000150` 的真实 Top-1/Top-2 分差 `0.014`），会掩盖真实算错。
   - **校准后的导出与回归门禁**：
     - 对随机合法输入 + 全 `PASS` 必过输入 + 黄金基准 `baseline_opening_newret_v3.json` 逐一比对 PyTorch vs ONNX Runtime：
       - **有效槽 logit 误差**：满足 `np.allclose(onnx_logits, torch_logits, atol=1e-5, rtol=1e-6)`（即在 `-49` 处 `≤ 5.9e-5`、`-293` 处 `≤ 3.0e-4`、`-627` 处 `≤ 6.4e-4`，严格压在 `≤ 10` 个 `float32` ULP 内；常规小幅值样本实测记录 P50/P99/Max）；
       - **无效槽（`mask <= 0`）**：精确等于 `np.finfo(np.float32).min`（`-3.4028235e+38`）；
       - **排序一致性**：Top-1 `argmax` **100% 一致**，`0 NaN / 0 Inf`。
     - 未达门禁直接中止，**不落盘**最终模型包。

### 3.2 运行期 ONNX 加载与推理模块（`onnx_runtime.py`）

新增 `src/guance/infrastructure/model/danks_v3/onnx_runtime.py`（约 140–170 行，**严禁在顶层 `registry.py` / `provider.py` / `loader.py` / `core.py` 提前导入 `onnxruntime`**，严格遵守 `test_fabledan_only_import_requires_no_torch_or_onnx` 架构边界）：

1. **安全加载与防外部文件穿越（TOCTOU + ExternalData 双防线）**：
   - 校验目标文件存在、非符号链接/重解析点、文件字节数在安全上界内（`0 < size <= 64 MB`）；
   - 一次性 `raw = path.read_bytes()` 到内存，直接对 `raw` 计算 SHA-256 并与 `expected_sha256` 严格比对（杜绝校验后被替换的 TOCTOU 竞态）；
   - **直接以内存字节流创建会话**：`ort.InferenceSession(raw, sess_options=opts, providers=["CPUExecutionProvider"])`：
     - 从 `bytes` 内存流加载没有磁盘基准路径，任何恶意构造的 `TensorProto.EXTERNAL` 外部权重相对路径（如 `../../secret`）都会直接 fail-closed 报错；
     - 显式限定 `providers=["CPUExecutionProvider"]`（禁止静默使用 DirectML / CUDA / TensorRT）；
     - 显式配置 `SessionOptions`：`execution_mode = ORT_SEQUENTIAL`、`graph_optimization_level = ORT_ENABLE_ALL`、`inter_op_num_threads = 1`、`intra_op_num_threads = threads`（来自 `--threads` / `OMP_NUM_THREADS`，并实测 `1/2/4` 选最优）、`log_severity_level = 3`（抑制 C++ stdout 污染 `worker.py` JSONL 管道）；
   - **完整捕获 ORT C++ 异常**：`onnxruntime` 解析损坏 protobuf 时抛出 C++ 绑定异常（继承自 `Exception` 而非 `ValueError`），统一捕获并转为 `DanksV3LoaderError("MODEL_CHECKPOINT_INVALID", ...)`；缺 `onnxruntime`（`ImportError` / `OSError` 加载 DLL 失败）统一转为 `DanksV3LoaderError("MODEL_UNAVAILABLE", ...)`。
2. **输入输出 + 11 项语义契约强校验 + 探针前向**：
   - **零额外依赖读取语义元数据**：直接通过 `meta = session.get_modelmeta().custom_metadata_map`（无需在运行期引入 `onnx` 包！）强校验 11 项契约字段全部存在且与 `vendor.danks.training.schema` 完全相等（缺任一键或值不匹配均抛 `DanksV3LoaderError("MODEL_VERSION_UNSUPPORTED", ...)`）；
   - 严格校验 `session.get_inputs()` 精确为 4 个且名称/类型/形状完全匹配：
     - `state`: `tensor(float)`, `[1, 444]`
     - `candidates`: `tensor(float)`, `[1, 10, 121]`
     - `mask`: `tensor(float)`, `[1, 10]`
     - `history`: `tensor(float)`, `[1, 15, 61]`
   - 严格校验 `session.get_outputs()` 精确为 1 个：`logits`: `tensor(float)`, `[1, 10]`；
   - 执行零张量探针前向（`mask = ones((1, 10))`）验证输出形状 `(1, 10)` 且 `np.isfinite(logits).all()`。
3. **推理入口显式校验（修复全零 `mask` 漏洞）**：
   - `OnnxSelectorModel.policy_forward(state, candidates, mask, history=None)` 对齐既有签名（支持 `history=None` 默认补零，入口统一 `np.ascontiguousarray(arr, dtype=np.float32)`）；
   - 在调用 `session.run()` 之前显式校验 4 路输入 `np.isfinite` 以及 `np.any(mask > 0, axis=-1).all()`（显式拦截非法全零 `mask`，避免末尾 `Where(mask <= 0, finfo.min)` 掩盖 `NaN`）；
   - 输出检查 `logits.shape == (1, 10)` 且 `np.isfinite(logits).all()`。

### 3.3 跨模块契约、错误码、独立挂载打包与混合目录体验

1. **Provider 契约与错误码白名单映射（`provider.py`）**：
   - `validate()` 与 `validate_discovery()` 放行严格配对的三元组，严禁混搭（同时保住 `test_danks_v3_provider.py` L84 对 `{"runtime": "onnx"}` 配 `.pt` 报错的既有断言）：
     - `("torch", "torch", "pt")`（对应 `runtime_contract` 为 `danks.v3.torch.cpu.v1` 或 `danks.declared-facts.v1`）
     - `("onnx", "onnx", "onnx")`（对应 `runtime_contract` 为 `danks.v3.onnx.cpu.v1` 或 `danks.declared-facts.v1`）
   - `DanksV3Advisor.load()` 按 `manifest.runtime` 显式路由至 `load_onnx_selector()` 或 `load_torch_selector()`；
   - **显式错误码白名单映射（同时覆盖 `DanksV3Advisor.load()` 与 `build_bundle()`）**：将 `DanksV3LoaderError.code` 显式映射到 `ports/model.py` 已注册的 `MODEL_MESSAGES`（`MODEL_UNAVAILABLE` → `MODEL_UNAVAILABLE`、`MODEL_SOURCE_IDENTITY_MISMATCH` → `ARTIFACT_HASH_MISMATCH`、`MODEL_SOURCE_INVALID` → `MODEL_SOURCE_INVALID`、`MODEL_VERSION_UNSUPPORTED` → `MODEL_VERSION_UNSUPPORTED`、`MODEL_CHECKPOINT_INVALID` / `MODEL_WEIGHTS_INVALID` → `MODEL_LOAD_FAILED`），杜绝 `ModelBackendError.__init__` 将未知码静默篡改为 `MODEL_INFERENCE_FAILED`。
   - `build_bundle()`（或配套 `build_onnx_bundle()`）支持按文件扩展名/参数校验并建包 `.onnx` 模型，在无 PyTorch 环境下同样可运行。

2. **打包架构：`onnxruntime` 走 `_internal/danks_runtime/site-packages/` 独立白名单挂载（不走 PyInstaller hook）**：
   - **设计收益**：完全规避 3 个潜在隐患——(a) `Guance.spec` L553 `upx=True` 在装有 UPX 的机器上压缩 ORT DLL 破坏哈希校验；(b) `Guance.spec` L504 `a.datas` 未过 `_is_controlled_crt` 导致重复 CRT DLL 漏网打挂 Phase 8；(c) PyInstaller hook 传递拉入不必要的大依赖。同时天然落入 `run_phase8_package_acceptance.py` L298 的 `declared_payload_roots` 白名单，且保证 `_internal/danks_runtime` 恒非空。
   - **涉及 5 处联动改动**：
     1. **`Guance.spec`**：
        - L35 改为 `HAND_REVIEW = os.environ.get(BUILD_PROFILE_ENV, PROFILE_DEFAULT) in HAND_REVIEW_PROFILES`（含 `PROFILE_DANKS_CPU`、`PROFILE_DANKS_ONNX`），保证 `danks-onnx` 完整保留 `cv2`、`QtMultimedia`/FFmpeg、字模/按钮模板、`win32*` 与 `autoplay`；
        - `excludes` **永久保留** `"onnxruntime"`、`"onnx"`（不让 PyInstaller 收集 ORT）；
        - **`_BUNDLE_PROVIDER_RUNTIMES` 按 profile 双向隔离**：`danks-onnx` 下 `danks_v3` 仅接受 `("onnx", 2)`，`danks-cpu` 下保持仅接受 `("torch", 2)`（防止不传 `--catalog-bundle` 扫目录时 `.pt` 与 `.onnx` 互相串包）。
     2. **`scripts/qt_runtime_hook.py`**（L57–68）：
        - 在已有的 `_danks_site = base / "danks_runtime" / "site-packages"` 分支中，除 `_torch_lib` 外同步检测 `_ort_capi = _danks_site / "onnxruntime" / "capi"`，存在时调用 `os.add_dll_directory(str(_ort_capi))` 并加入 `PATH`；受控 PySide6 CRT 预加载（L72–86）保持在后置/最高优先级不变。
     3. **`scripts/build_release.py`**：
        - 新增 `PROFILE_DANKS_ONNX = "danks-onnx"` 与 `HAND_REVIEW_PROFILES = {PROFILE_DANKS_CPU, PROFILE_DANKS_ONNX}`；
        - 放开 L920–924 的 CLI 门禁：`--danks-rules-source` 与 `--danks-native-dir` 允许 `args.profile in HAND_REVIEW_PROFILES`；
        - 新增独立的 `_danks_onnx_inputs()`（**绝不要求构建机安装 `torch`**，校验构建机存在 CPU `onnxruntime` wheel 且无 `*cuda*`/`*directml*`/`*tensorrt*` provider DLL，同时处理 `rules_source` 与 `native_dir`）；
        - 新增 `_install_danks_onnx_runtime()`：显式创建 `_internal/danks_runtime/`，按白名单拷入 `onnxruntime` 及其**在纯净冻结子进程中实测确认的最小纯 Python 运行期依赖闭包**（因为 `Guance.spec` L408–417 已排除 `protobuf`/`sympy`/`mpmath`，必须在阶段 0 实测 `import onnxruntime; InferenceSession(...)` 真正导入的包清单，按需拷入 `packaging`/`flatbuffers` 等实际所需模块，绝不盲拷也不漏拷），**显式剥离** `onnxruntime/capi/` 下可能自带的受控 CRT DLL（`concrt140.dll`、`msvcp140*.dll`、`vcruntime140*.dll`）、`.lib`、`__pycache__`、`tests`；同时复制 `rules/`（含抓包时）与 `native/`（有 B1 `.pyd` 时）；
        - **同步更新 `_validate_package()`（L807 与 L866–871）**：
          - L807 `validate_hand_review_package(root, internal, enabled=(danks_inputs is not None or danks_onnx_inputs is not None))`；
          - L866–871 分派 `_validate_danks_onnx_package()`：强校验包内**所有 `danks_v3` 模型包的 `runtime == "onnx"`**（且无 `--catalog-bundle` 时禁止退回校验 `.pt` 版 `DANKS_BUNDLE_DIR_NAME`，要求显式指定或命中 `.onnx` bundle）；强断言零 `torch*.dll`、零 `site-packages/torch`、零 `*cuda*.dll` / `*directml*.dll`、零重复 CRT DLL；校验 `onnxruntime_pybind11_state*.pyd` 与 `onnxruntime_providers_shared.dll` 存在且 SHA-256 与源 wheel 一致。
     4. **`src/guance/infrastructure/model/package_assets.py`**（L95）与 **`src/guance/infrastructure/hand_cases.py`**（L220）：
        - `package_assets.py` L95 改为 `expected = {"danks_v3": frozenset({"torch", "onnx"})}`（判断 `runtime in expected.get(provider, ())`）；
        - `hand_cases.py` L220 `_META_VALUES` 放行 `"backend": {"torch", "onnx"}`、`"runtime": {"torch", "onnx"}`。
     5. **`scripts/run_phase8_package_acceptance.py`**：
        - `--profile` 选项增加 `danks-onnx`，`_hand_review_report()` 将 `danks-onnx` 识别为需手牌视觉校验的 profile；
        - 隐私扫描 `FORBIDDEN_SUFFIXES` 增加 `.onnx`（对经 `SHA256SUMS` 声明的合法 `.onnx` 模型包放行，未声明的裸 `.onnx` 仍拦截），`declared_weight_count` 同步统计合法 `.onnx`，`distributions` 在 `danks-onnx` 下增记 `onnxruntime` 许可证元数据。

3. **混合 `.pt` / `.onnx` 目录的升级与 UI 体验保护（零静默回退 + 零主进程重导入）**：
   - **明确隔离前提**：全新构建的冻结包 `release/Guance/Guance.exe` 默认读取 EXE 同级的 `release/Guance/local_data/`（`config.py` L18–27），不会去读源码仓根目录的 `local_data/`；且即便拷贝了旧 `local_data/` 导致 `active_model.json` 指向 `.pt`，`client.py` L321 + `controller.py` L2295–2318 会将 `MODEL_UNAVAILABLE` 置为 `unavailable` 状态而不崩溃，用户仍可在设置页自由切换。
   - **针对覆盖升级旧 `local_data/`、设置 `GUANCE_DATA_DIR` 或无 Torch 源码运行 3 类混合目录场景的精准改进**：
     1. 显式 `active_model.json` 指向 `.pt` 而缺 `torch` 时：**严格维持 fail-closed 不静默换模型**；确保错误提示清晰告知当前运行环境不支持该格式，引导在设置中选择 `[ONNX]` 模型；
     2. 无 `active_model.json` 的初始自动默认选型（`bootstrap.py` L306–312）：使用**纯元数据探测 `importlib.util.find_spec("torch") is not None` / `importlib.util.find_spec("onnxruntime") is not None`**（绝不在主 GUI 进程 `import` 重型库，严格满足 `bootstrap.py` L224 `module_guards` 与冷启动约束），仅在当前环境具备对应运行时的合法条目中挑选最新；
     3. 目录展示与「默认最新」快捷按钮（`model_catalog_coordinator.py` L67–96）：
        - 下拉框文案补充 `[ONNX]` / `[PT]` 运行时标识（保留 `"最新"` 与非同名目录名子串，100% 兼容 `test_catalog_selection.py` L848–854 既有断言）；
        - **`latest_model_id`（直接驱动 `SettingsPage.qml` L280–290 的「默认最新」按钮）同样优先从当前环境可运行条目中取最新**（仅当没有任何可运行条目时退回全局最新展示），避免用户在混放目录点击「默认最新」踩中不可运行的 `.pt`。

4. **明确不改的兼容边界**：
   - 不改 `src/guance/__main__.py` 的 `--case-batch` 与 `src/guance/infrastructure/danks_case_batch.py`（硬锁 `danks-v3-top10-v1` `.pt` 基准）；
   - 保留 `Guance.spec` 中 `TARGET_HIDDEN_IMPORTS` 给 `marvel-gpu` 用的 stdlib 项（满足 `test_final_gpu_package_profile.py` L393 AST 断言）；
   - `device_evidence` 仍保持 `"danks.v3.cpu.native"` / `"danks.v3.cpu.python"`（兼容 `test_danks_v3_newret_v2_parity.py` L304）。

---

## 4. 精确文件变更清单

### 不动清单（严禁触碰）
- `src/guance/infrastructure/model/danks_v3/vendor/**`（全部 25 文件 + `vendor_manifest.json`）
- `src/guance/infrastructure/danks_case_batch.py`、`src/guance/__main__.py`
- `src/guance/application/autoplay.py`、`src/guance/domain/opening_strength.py`、所有 QML 与视觉识别代码
- 本地 `data/` 与 `local_data/` 下全部既有 `.pt` 权重文件

### 计划新增 / 修改文件

| 文件路径 | 变更类型 | 核心改动说明 |
|---|---|---|
| `scripts/export_danks_onnx.py` | **新增** | 开发机离线 `.pt → .onnx`（仅 Actor、`static_batch=True` 主线 `dynamo=True, opset=18`、单文件内嵌权重）导出 + 写入全部 11 项语义契约到 `metadata_props` + `atol=1e-5, rtol=1e-6` + `100%` Top-1 对拍门禁 + Schema v2 `manifest.json`/`SHA256SUMS` 建包工具 |
| `src/guance/infrastructure/model/danks_v3/onnx_runtime.py` | **新增** | 延迟导入 `onnxruntime`；内存字节流 SHA-256 校验与加载（防 TOCTOU 与 ExternalData 穿越）；`CPUExecutionProvider` 强绑定；`log_severity_level=3`；通过 `get_modelmeta().custom_metadata_map` 强校验全部 11 项语义契约；捕获 ORT C++ 异常；I/O 形状/dtype 校验、入口 `isfinite` + 非全零 `mask` 校验与探针前向 |
| `src/guance/infrastructure/model/danks_v3/loader.py` | 修改 | 移除顶层硬 `import torch`；拆分为显式 `load_torch_selector()`（按需导入 `torch`）与 `load_onnx_selector()`（调用 `onnx_runtime.py`）；无静默回退 |
| `src/guance/infrastructure/model/danks_v3/core.py` | 修改 | 移除顶层硬 `import torch`；入口显式校验全零 `mask` 与 `isfinite`；按 `loaded.runtime` 分派 ONNX 或 `torch.inference_mode()` 前向 |
| `src/guance/infrastructure/model/danks_v3/provider.py` | 修改 | `validate()` / `validate_discovery()` 放行配对的 `onnx` 契约；`load()` 与 `build_bundle()` 显式路由并映射 `DanksV3LoaderError` 至已注册 `MODEL_MESSAGES` 白名单 |
| `src/guance/infrastructure/model/package_assets.py` | 修改 | L95 `expected["danks_v3"]` 放行 `{"torch", "onnx"}` |
| `src/guance/infrastructure/hand_cases.py` | 修改 | L220 `_META_VALUES` 白名单放行 `"onnx"` |
| `src/guance/bootstrap.py` | 修改 | 无 `active_model.json` 时的初始默认模型挑选通过 `importlib.util.find_spec` 仅筛选当前环境可用运行时条目（不导入重型库、不破坏 `module_guards`） |
| `src/guance/application/model_catalog_coordinator.py` | 修改 | 下拉框文案补充 `[ONNX]`/`[PT]` 运行时标识；`latest_model_id`（「默认最新」按钮）优先选择当前环境可用运行时条目（兼容 `test_catalog_selection.py` 断言） |
| `pyproject.toml` | 修改 | 增加可选依赖组 `[onnx]`（固定 `onnxruntime` 版本）与导出开发依赖说明 |
| `Guance.spec` | 修改 | `HAND_REVIEW` 改用 `HAND_REVIEW_PROFILES`；永久 `excludes` 包含 `"onnxruntime"`、`"onnx"`；`_BUNDLE_PROVIDER_RUNTIMES` 按 profile 双向隔离（`danks-onnx` 仅 `onnx`、`danks-cpu` 仅 `torch`） |
| `scripts/qt_runtime_hook.py` | 修改 | 在 `_danks_site` 分支同步检测并注册 `danks_runtime/site-packages/onnxruntime/capi` DLL 目录与 `PATH` |
| `scripts/build_release.py` | 修改 | 新增 `PROFILE_DANKS_ONNX = "danks-onnx"` 与 `HAND_REVIEW_PROFILES`；放开 `--danks-rules-source`/`--danks-native-dir` 参数门禁；新增 `_danks_onnx_inputs()`、`_install_danks_onnx_runtime()`（白名单拷入 `danks_runtime/site-packages/` 并剥离重复 CRT）及 `_validate_danks_onnx_package()`（同步更新 `_validate_package()` L807 与 L866–871） |
| `scripts/run_phase8_package_acceptance.py` | 修改 | 支持 `--profile danks-onnx`、声明式 `.onnx` 隐私白名单与 `onnxruntime` 许可证报告 |
| `tests/model/test_danks_v3_onnx_runtime.py` | **新增** | ONNX 导出静态图校验、多权重导出对拍、大规模实盘与高危边界对拍、安全负例（ExternalData 注入/损坏 protobuf/11 项语义契约篡改或缺失/错形状/全零 mask/缺 `onnxruntime`）、混合目录选型与无 `torch` 隔离拦截测试 |
| `tests/model/test_danks_v3_core.py` | 修改（微调） | 移除顶层裸 `import torch`；仅在 `torch` 可用时执行 `_pinned_threads` 的 `torch.set_num_threads`；在禁 `torch` 环境下（即使本机存在 `E:\Downloads\top10_selector_v3_online.pt`）通过 `.onnx` fixture 跑通所有非 `@_real_checkpoint` 核心契约测试，同时保留 `@_real_checkpoint` 原有 PyTorch 基线断言 |
| `tests/acceptance/test_hand_review_packaging.py` | 修改 | 覆盖 `danks-onnx` profile 在 `Guance.spec`、`qt_runtime_hook.py`、`build_release.py`（含双向隔离、CRT 剥离、无 Torch 构包）和 `run_phase8_package_acceptance.py` 的完整校验 |

---

## 5. 分阶段实施计划（单主代理顺序执行）

1. **阶段 0 — 依赖准备、最小导入闭包实测与基线锁定**：
   - 清理根目录未跟踪的 0 字节杂散文件 `=`，确认 `opt/danks-numpy-slim` 工作区干净；
   - 在本地 Python 3.12 环境安装固定版本的 `onnxruntime`（CPU）、`onnx`、`onnxscript`，在纯净子进程（屏蔽 `protobuf`/`sympy`/`mpmath`）实测 `import onnxruntime; InferenceSession(...)` 的真实最小运行期依赖清单与 `onnxruntime/capi/` 的 VC++ CRT 依赖；
   - 登记全部 P0/P1 验收项（`PENDING`）。
2. **阶段 1 — 实现 `export_danks_onnx.py` 并验证静态图导出与对拍**：
   - 对主力 `danks-v3-newretv3-hco-u000020`（及 `danks-v3-newretv3-hco-u000050`、`danks-v3-top10-v1`、`danks-v3-phase2-s1-u000150`）执行导出，核实零 `NonZero` / 零 `EXTERNAL`、全部 11 项 `metadata_props` 齐全、体积 `~8.9 MB`；
   - 验证全部样本通过 `atol=1e-5, rtol=1e-6` 与 `100%` Top-1 `argmax` 门禁（含全 `PASS` 必过、单张 `w_sum=0.5`、4 条战术分支）。
3. **阶段 2 — 实现 `onnx_runtime.py` 与核心接线 + 混合目录体验**：
   - 完成 `loader.py`/`core.py`/`provider.py`/`package_assets.py`/`hand_cases.py`/`bootstrap.py`/`model_catalog_coordinator.py` 改动；
   - 跑通大规模实盘回放对拍、安全负例、混合目录测试与独立子进程线程压测（固定 `GUANCE_DANKS_NATIVE=1` 防止静默退化到纯 Python）。
4. **阶段 3 — 改造 `Guance.spec` / `qt_runtime_hook.py` / `build_release.py` / `run_phase8_package_acceptance.py` 并构建 `release/Guance`**：
   - 使用 `--profile danks-onnx --catalog-bundle local_data/models/catalog/danks-v3-newretv3-hco-u000020-onnx --exclude-legacy-model --danks-rules-source build/acceptance/windows-live-exe-20261122/rules-source --danks-native-dir runtime/local/danks_native` 构建 `release/Guance`；
   - 核查目录体积（目标 `~325–340 MB` / ZIP `~125–135 MB`）、CRT 零重复、零 `torch*.dll`、`_internal/danks_runtime/site-packages/onnxruntime` 哈希与源 wheel 一致、完整保留视觉/抓包/B1 Native。
5. **阶段 4 — 无 PyTorch 隔离验证 + 冻结 EXE 全链路验收 + 全量回归**：
   - 跑通纯净隔离冻结 `Guance.exe` 全链路（含 `mitmdump`、手牌视觉、强制 `GUANCE_DANKS_NATIVE=1` `--model-worker` Lead/Follow 与 PyTorch 对拍、无 Torch 导入新 `.onnx` 模型包闭环）、全套 `pytest`（含 `test_catalog_selection.py`、`test_qml.py`、`test_case_batch.py`、`test_hand_review_packaging.py`、`test_final_gpu_package_profile.py`、`test_import_boundaries.py`）、`compileall`、`verify_vendor_manifest()`（`25/25`）及 `git diff --check`。

---

## 6. 完整 6 层验证矩阵

| 层级 | 验证内容 | 数据源 / 构造方式 | 量化通过门禁（P0） |
|---|---|---|---|
| **第 1 层：ONNX 静态图与边界算子校验** | 检查导出图节点（零 `NonZero`、零 `TensorProto.EXTERNAL`、固定 4 进 1 出 `float32`、全部 11 项 `metadata_props`）；测试正/负/极值输入、全 `PASS` 必过局面、单张 `w_sum=0.5`、无效槽精确返回 `-3.4028235e+38` | `export_danks_onnx.py` + 边界合成输入对比 PyTorch | `np.allclose(..., atol=1e-5, rtol=1e-6)`，图结构 100% 静态自包含，`0 NaN / 0 Inf` |
| **第 2 层：多权重导出与黄金基准覆盖** | 导出并验证主力权重（`hco-u000020`、`hco-u000050`、`retv2-armb-u000040`）及大负值历史权重（`top10-v1`、`phase2-s1-u000150`），核对 `baseline_opening_newret_v3.json` 与 `samples_32.json` | 本地 `.pt` 导出包 + `tests/fixtures/danks_v3/` | 全部导出包 `scan_catalog` `problems == ()`；有效槽通过 `atol=1e-5, rtol=1e-6`；黄金基准与全部模型 Top-1 **100% 一致** |
| **第 3 层：大规模实盘回放 + 4 类高危场景对拍** | ① `debug/captures/` 与 `local_data/` 抽样回放 **≥500–1,000 真实 Lead/Follow 回合**；<br>② **必过全 `PASS` 局面**；<br>③ **槽位数 `1..10` 全遍历**及 `PASS` 位于首/中/末槽；<br>④ **`_team_tactical_interactions` 4 条战术分支**（`special_yield` + `bomb_interrupt`）+ **历史长度 0 / 1~14 / 满 15 步** | 真实抓包回放 + 极端合成手牌集 | 有效槽全部满足 `atol=1e-5, rtol=1e-6`（同步记录 P50/P99/Max）；Top-1 `argmax` 一致率 **`100%`**；Top-5 排序一致率 `≥ 99.9%`；100% 通过 `validate_advice_for_view` |
| **第 4 层：安全、语义契约与 Fail-Closed 负向** | ① **构造带 `TensorProto.EXTERNAL` 外部路径的恶意 `.onnx`**（验证内存字节流加载直接拒载）；<br>② 损坏 protobuf / 截断文件 / 超大文件（`>64 MB`）/ 1 字节哈希篡改（验证 ORT C++ 异常映射为 `MODEL_LOAD_FAILED` / `ARTIFACT_HASH_MISMATCH`）；<br>③ **缺失或篡改 11 项 `metadata_props` 任一字段**（验证报 `MODEL_VERSION_UNSUPPORTED`）及错输入输出名/形状/dtype；<br>④ `manifest.json` 混搭（如 `backend="onnx"` + `artifact_format="pt"`）、附加非法字段；<br>⑤ **全零 `mask` 输入**、请求 `cuda`、无 `onnxruntime` 加载 `.onnx` 或无 `torch` 加载 `.pt`（验证 `worker.py` 与 `build_bundle()` 精确返回白名单 `error_code`，绝不被篡改为 `MODEL_INFERENCE_FAILED`） | 单元测试 + 隔离进程 + `worker.py` JSONL 测试 | **100% fail-closed** 返回精确注册错误码，零外部文件读取、零静默回退 |
| **第 5 层：独立子进程线程压测与通宵稳定** | 固定 **`GUANCE_DANKS_NATIVE=1`**（防止环境缺失 `.pyd` 时静默退化为纯 Python 进程池预热干扰计时），独立子进程分别测 `intra_op_num_threads = 1 / 2 / 4`，对比 PyTorch vs ONNX Runtime 的冷启动耗时、Lead/Follow `forward_ms`（P50/P95/P99/Max）与连续 1,000 回合 RSS 内存曲线 | 真实 `.onnx` 权重 + 实盘回合压测 | 冷启动 `< 1.0 s`；单手 `forward_ms` **显著优于或持平 PyTorch（目标 `≤ 3 ms`）**；1,000 回合无内存泄漏 |
| **第 6 层：无 PyTorch 隔离 + 冻结 EXE 全链路 + CRT 闭合审计** | ① `sys.meta_path` 硬拦截 `torch` 跑通 `test_danks_v3_onnx_runtime.py` 与 `test_danks_v3_core.py`（含本机存在真实 `.pt` 路径场景）及混合目录 `bootstrap.py`/`model_catalog_coordinator.py` 测试；<br>② 冻结 `--profile danks-onnx` `release/Guance`（验证零 `torch*.dll`、体积 `~325–340 MB`、**VC++ CRT 零重复**、`_internal/danks_runtime/site-packages/onnxruntime` 哈希一致、`qt_runtime_hook.py` DLL 路径生效、无抓包模式通过 `run_phase8_package_acceptance.py`）；<br>③ 纯净隔离环境实测 `Guance.exe --version`、`--frozen-smoke`（`module_guards` 全 `False`）、`--exit-after 1.5`（自动 seed `.onnx`）、`--model-worker`（`GUANCE_DANKS_NATIVE=1` 领出/跟牌并与 PyTorch 对拍）；<br>④ 无 Torch 冻结环境导入新 `.onnx` 模型包全闭环 + 回归全套 `pytest` | 真实独立子进程 + 冻结 EXE + 全套 pytest | 全部退出码 `0`、`0 failed`、`crt-closure == passed`、`verify_vendor_manifest() == 25/25`、`git diff --check` 退出码 `0` |

---

## 7. 剩余客观边界与回滚方案

### 剩余客观边界
1. **每次训出新 `.pt` 多一步离线导出**：无 PyTorch 的冻结 `Guance.exe` 只能直接导入 `.onnx` 模型包，不能直接加载原始 `.pt`；每次在训练机产出新 `.pt` 后需运行一次 `scripts/export_danks_onnx.py` 生成 `.onnx` 包。
2. **新增第三方原生二进制依赖**：运行期引入 `onnxruntime` C++ 运行时，后续升级 Python / PySide6 时需一并关注 `onnxruntime` wheel 与受控 VC++ CRT 兼容性。
3. **旧版固定基准脚本说明**：`scripts/run_danks_package_acceptance.py`（L92/L254）与 `danks_case_batch.py` 面向固定 `danks-v3-top10-v1` `.pt` 基准，保持独立不冲突。
4. **真机实盘联调**：离线 6 层自动化验收完成后，发版前仍需在真机桌面双击冻结 `release/Guance/Guance.exe` 实测 3–5 局真实微信大掼蛋对局。

### 一键回滚方案
- **运行期回退**（源码或含 Torch 环境）：在「设置 → 模型目录」切回原有 `[PT]` 模型包即可立即走原 PyTorch 路径。
- **分支与打包回退**：`main` 分支（提交 `7bc9558`）完整保留当前已验收的 `655.18 MB` PyTorch CPU 打包版本，随时可 `git checkout main` 或使用 `--profile danks-cpu` 重打。
