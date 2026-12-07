# DanKS V3 去 PyTorch 纯 NumPy 推理与极简打包实施方案

> 分支：`opt/danks-numpy-slim`（基于 `main` 提交 `7bc9558`）  
> 状态：设计评估定稿（v2 — 已纳入全部 12 项 P0/P1/P2 深度审查修正，待审批启动实施）  
> 约束：不修改 `src/guance/infrastructure/model/danks_v3/vendor/` 下任何上游源码文件（`verify_vendor_manifest()` 保持 `25/25`）；不改变 `.pt` 权重文件格式与既有 `manifest.json` / `SHA256SUMS` 哈希契约；严禁静默切换模型、静默回退或削弱任何既有安全边界与验收测试。

---

## 1. 背景与优化目标

在完成 `Guance.spec` 去重与单模型瘦身后，当前完整实桌版 `release/Guance` 目录体积已从 `1,241.78 MB` 降至 **`655.18 MB`**（ZIP 压缩包 **`228.69 MB`**），其中 `_internal/danks_runtime/site-packages/` 里的 CPU PyTorch 运行时独占 **`~357 MB`（占比 54.5%）**（单 `torch_cpu.dll` 即 `290.95 MB`）。

本方案目标是通过 **纯 NumPy 直接解析 `.pt` 并执行 `EfficientTeamBeliefTop10Selector` Actor 前向推理**，彻底移除运行期与打包期的 PyTorch 依赖：

| 指标 | 当前状态（含 PyTorch CPU） | 改造目标（纯 NumPy 推理） | 预期收益 |
|---|---:|---:|---|
| `release/Guance` 目录总大小 | `655.18 MB` | **`~298 MB`** | **-357 MB（-54.5%）** |
| ZIP（Deflate-6）分发体积 | `228.69 MB` | **`~115 MB`** | **-114 MB（-50%）** |
| `--model-worker` 冷启动加载耗时 | `~3.9 s` | **`< 0.5 s`** | 启动提速 `~8×` |
| 推理子进程常驻内存（RSS） | `~260–330 MB` | **`~90–140 MB`** | 减少 `~150–200 MB` |
| 单手前向延迟（`forward_ms`） | `~6.7 ms` | **`~2–6 ms`（不劣化）** | 满足 `3.8s/1.2s` 预算 |
| 新增第三方依赖 | — | **`0 MB`（仅用内置 NumPy + stdlib）** | 零新二进制维护面 |
| `.pt` 权重兼容性 | 原生 `.pt` | **100% 兼容现有及未来同架构 `.pt`** | 零权重转换成本 |

---

## 2. 可行性实证依据

经对仓库代码与本地全部 7 个 DanKS V3 权重（`danks-v3-top10-v1` 至最新 `danks-v3-newretv3-hco-u000020`）的只读核查，确认以下事实：

1. **极窄的 `torch` 调用边界**：
   - DanKS V3 链路中，检索、`NewRet-v3` 势函数、B1 Native C++ `.pyd`、特征工程（`featurize_topk` / `history_features`）、合法性校验和协议适配器**全部已是纯 Python / NumPy / C++**。
   - 运行期真正依赖 `torch` 的仅有两处：`src/guance/infrastructure/model/danks_v3/loader.py`（权重加载与探针前向）和 `src/guance/infrastructure/model/danks_v3/core.py`（`policy_forward` 推理调用）。
2. **紧凑的网络规模与简单算子集**：
   - 全部 7 个权重均采用同一架构 `EfficientTeamBeliefTop10Selector`（`model_type = top10_selector_v12_calibrated_tactics1`，`hidden_dim=256`，`candidate_hidden_dim=192`），共 `185` 个 `float32` 张量（`4,525,468` 参数 / `17.31 MB`）。
   - 其中 **86 个 Critic/Value 张量（`2,213,767` 参数 / `8.44 MB`）在推理期不执行**；实际参与 `policy_forward` 的 Actor 仅有 **99 个张量（`2,311,701` 参数 / `8.82 MB`）**。
   - 全部 Actor 前向仅使用 6 类基础运算：`Linear`、逐元素激活（`ReLU`/`SiLU`/`GELU`/`Sigmoid`/`Tanh`）、`LayerNorm`、单层单向 `GRU(61→128, L=15)`、4 头 `MultiheadAttention`（候选集注意力 `d=256, L=10` 与 `CardTokenEncoder` 内 1 层 Pre-Norm Transformer `d=64, FFN=128, L≤27`）、切片/拼接/排序压实。
3. **原始 `.pt` 无需转格式即可零 PyTorch 安全读取**：
   - 实测本地全部 7 个 `.pt` 均为标准 ZIP 归档（含 `<prefix>/.format_version = "1"`、`<prefix>/version = "3\n"`、`<prefix>/byteorder = "little"`、`unique_storages=185`、`storage_offset=0`，全 `float32` 连续存储），且 `data.pkl` **仅引用 3 个 pickle 全局对象**：
     - `collections.OrderedDict`
     - `torch.FloatStorage`
     - `torch._utils._rebuild_tensor_v2`
   - 使用约 80 行严格 3-global 白名单 `pickle.Unpickler` + 流式限额 `zipfile` + `np.frombuffer` 即可在零 PyTorch 环境下直接安全加载原始 `.pt`。

---

## 3. 路线选型对比：纯 NumPy 直读 `.pt` vs ONNX Runtime

| 维度 | 方案 A：纯 NumPy 直读 `.pt`（**选定**） | 方案 B：ONNX + `onnxruntime` |
|---|---|---|
| 新增打包体积 | **`0 MB`**（整包 `~298 MB`） | `+25~35 MB`（整包 `~330 MB`） |
| 权重流程 | 直接复用训练产出的原始 `.pt`，不改 `manifest.json` / `SHA256SUMS` | 每次训出新权重都需额外执行 `.pt → .onnx` 导出与校验转换 |
| 导出复杂度 | 无需导出；直接对照 `model.py` 实现 Actor 99 张量前向（~350 行） | `CardTokenEncoder` 含 `nonzero`/空张量动态分支，ONNX 静态图导出易踩坑，且本机未装 `onnx`/`onnxruntime` |
| 未来换新网络结构 | 若新增不同 `model_type` 需补对应 NumPy 前向（当前 `loader.py` 本身也强锁 `FEATURE_VERSION`） | 仅需导出新 `.onnx` |
| 反序列化安全性 | 3-global 严格白名单 + 流式解压上限，不低于 `weights_only=True` | 依赖第三方 C++ 解析器 |

**结论**：采用 **方案 A（纯 NumPy 直读 `.pt`）**。

---

## 4. 核心架构与实现规范

### 4.1 引擎选择、防静默回退与错误码映射规范

- 新增显式环境变量 `GUANCE_DANKS_ENGINE`（合法值：`numpy`、`torch`，默认 **`numpy`**；`load_selector(..., engine=...)` 也支持显式传参覆盖，便于单测精准指定引擎）。
- **核心设计原则**：
  1. **源码运行与冻结 EXE 默认统一走 `numpy` 引擎**，彻底避免“开发机跑 PyTorch、用户冻结 EXE 跑 NumPy”的环境分裂。
  2. **绝不静默降级**：当显式设置 `GUANCE_DANKS_ENGINE=torch`（或 `engine="torch"`）但当前环境未安装 PyTorch 时，必须立即 fail-closed 报错，不得暗中切回 `numpy`；输入未知引擎名时同样立即 fail-closed 报错。
  3. **开发机双路对拍**：开发机安装了 CPU PyTorch，随时可通过 `engine="torch"` 与 `engine="numpy"` 做双路逐手对照与回归验证。
- **跨进程错误码白名单严格映射（防 `ModelBackendError` 静默改写）**：
  - `src/guance/ports/model.py` 中 `ModelBackendError.__init__` 会将所有不在 `MODEL_MESSAGES` 白名单中的错误码无声篡改为 `"MODEL_INFERENCE_FAILED"`，导致加载期错误在 `worker.py` 跨进程后被误报为推理失败。
  - 因此 `loader.py` 内部可保留细粒度的 `DanksV3LoaderError`（供直调单测精确断言），但在 **`provider.py` 边界必须显式映射至已注册的 `ModelErrorCode` / `MODEL_MESSAGES` 白名单**：
    - 非法引擎配置 / 缺失 PyTorch 运行时（`INFERENCE_ENGINE_INVALID`、`MODEL_UNAVAILABLE`）→ `ModelBackendError("MODEL_UNAVAILABLE")`；
    - 源文件缺失 / 非法归档 / 恶意 pickle / ZIP 炸弹（`MODEL_SOURCE_INVALID`）→ `ModelBackendError("MODEL_SOURCE_INVALID")`；
    - 哈希不匹配（`MODEL_SOURCE_IDENTITY_MISMATCH`）→ `ModelBackendError("ARTIFACT_HASH_MISMATCH")`；
    - Schema / 版本不匹配（`MODEL_VERSION_UNSUPPORTED`）→ `ModelBackendError("MODEL_VERSION_UNSUPPORTED")`；
    - 权重键缺失/多余/形状错误/`NaN`/`Inf`（`MODEL_CHECKPOINT_INVALID`、`MODEL_WEIGHTS_INVALID`）→ `ModelBackendError("MODEL_LOAD_FAILED")`；
    - 其他未预期 `DanksV3LoaderError` 统一兜底映射到 `ModelBackendError("MODEL_LOAD_FAILED")`，绝不落入 `MODEL_INFERENCE_FAILED`。

### 4.2 安全受限 `.pt` 解析器设计（`numpy_runtime.py`）

1. **格式、路径安全与真 ZIP 炸弹流式防护**：
   - 验证输入为合法 ZIP（`zipfile.is_zipfile`），拒绝旧版非 ZIP legacy pickle（抛 `DanksV3LoaderError("MODEL_SOURCE_INVALID")`）；
   - 限制 ZIP 成员数上限（`≤ 512`），校验所有成员路径不含绝对路径、驱动器号、空段或 `..`，且归档内仅存在**唯一顶层 `<prefix>`** 和唯一 `<prefix>/data.pkl`（兼容旧权重前缀 `v0.1.1_20261103.pt` 与新权重前缀 `model`）；
   - **区分 `.format_version` 与 `version`**：若存在 `<prefix>/.format_version`，校验其去空白值受支持（如 `"1"`）；切勿错读 `<prefix>/version`（其值为 `"3\n"`）；若存在 `<prefix>/byteorder`，严格校验其为 `"little"`；
   - **真 ZIP 炸弹流式防护（绝不轻信 `ZipInfo.file_size`）**：恶意 ZIP 可在 header 谎报 `file_size=100` 却实际解压数 GB。所有读取必须通过 `zf.open(member)` 分块流式读入（`read(limit + 1)`），实时统计单文件与全局累计实际解压字节数：`data.pkl ≤ 4 MB`、累计总解压 `≤ 128 MB`，一旦超限立即中断并抛 `DanksV3LoaderError("MODEL_SOURCE_INVALID")`。
2. **严格 3-Global 白名单反序列化与精确 7 参数 `_rebuild_tensor_v2`**：
   - 自定义 `pickle.Unpickler` 子类，覆盖 `find_class(module, name)` 仅允许：
     - `("collections", "OrderedDict")`
     - `("torch", "FloatStorage")`
     - `("torch._utils", "_rebuild_tensor_v2")`
   - 其余任意模块/类/函数一律抛出 `DanksV3LoaderError("MODEL_SOURCE_INVALID")`；
   - `Unpickler.load()` 外层统一捕获 `(pickle.UnpicklingError, EOFError, RecursionError, MemoryError, struct.error, KeyError, ValueError, TypeError)` 并全部转为 `DanksV3LoaderError("MODEL_SOURCE_INVALID")`；
   - 覆盖 `persistent_load(pid)`：
     - 严格校验 `pid` 为长度 5 的 tuple `("storage", storage_type, key, location, numel)`，校验 `storage_type` 为允许的 `float32` storage 标记、`type(key) is str`（仅允许合法安全存储文件名）、`type(numel) is int and 0 <= numel <= 32_000_000`；
     - **不写死 `location == "cpu"`**（兼容未来训练端未 `.cpu()` 直接在 `cuda:0` 保存的权重，统一映射到 CPU）；
     - 流式读取 `<prefix>/data/{key}`，校验实际字节数精确等于 `numel * 4`，按 `<f4` 解析；
   - 实现 `_rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None)`（**严格匹配 PyTorch 2.x 真实 7 参数签名**）：
     - 若 `metadata is not None`，抛 `DanksV3LoaderError("MODEL_SOURCE_INVALID")`；
     - 校验 `type(storage_offset) is int and storage_offset >= 0`，`size` / `stride` 均为等长非负真整数元组（`type(d) is int and d >= 0`，杜绝 `bool` 混入）；
     - **精确边界校验（正确处理 `size[d] == 0` 与 `size[d] == 1`）**：
       - 若任意维 `size[d] == 0`：元素数为 0，仅校验 `storage_offset <= len(storage)`，直接返回空 `np.empty(size, dtype=np.float32)`；
       - 若全维 `size[d] > 0`：仅对 **`size[d] > 1`** 的维度累加 `(size[d] - 1) * stride[d]` 计算最大访问下标 `max_idx = storage_offset + sum((sz - 1) * st for sz, st in zip(size, stride) if sz > 1)`，校验 `max_idx < len(storage)`；
       - 使用 `np.lib.stride_tricks.as_strided` 时，**步长必须由元素数换算为字节数（`tuple(st * 4 for st in stride)`）**；
       - 立即执行 `.astype(np.float32, copy=True)` 落为独立、内存对齐且 C-contiguous 的 `float32` 数组（避免 `bytes` 起始地址未对齐与原始缓冲区长期滞留内存）。
3. **严格标量/配置类型检查 + 全量 185 张量校验后释放 Critic**：
   - 校验 `payload` 顶层键集合与 `_SCHEMA_BY_KIND`（`top10_online` / `top10_ppo_phase2`）完全一致；
   - 校验全部契约常量（`state_dim=444`、`candidate_dim=121`、`history_length=15`、`history_event_dim=61` 等），所有整数配置检查**严格使用 `type(x) is int`**（绝不用 `isinstance(x, int)`，防止 `True`/`False` 混过）并限制合理范围（如 `16 <= hidden_dim <= 4096`、`16 <= candidate_hidden_dim <= 4096`）；
   - 按 `model.py` 精确派生公式动态计算隐藏层维度，绝不写死常量：
     - `token_dim = max(16, min(64, (hidden_dim // 4 // 4) * 4))`
     - `recurrent_dim = max(16, min(128, hidden_dim // 2))`
     - `heads = 4 if hidden_dim % 4 == 0 else 1`
   - 推导 **`EfficientTeamBeliefTop10Selector` 全部 185 个预期张量名及精确形状**（含 99 个 Actor + 86 个 Critic/Value），严格核对缺失键、多余键、形状与 `dtype == np.float32`，**并对全部 185 个张量执行 `np.isfinite(arr).all()` 校验**（任一失败均抛 `MODEL_WEIGHTS_INVALID`）；
   - 全部 185 张量校验通过后，**仅保留 99 个 Actor 权重（释放 86 个 Critic 数组节省 8.44 MB RAM）**，并对线性层预缓存连续 `W.T` 加速 OpenBLAS 矩阵乘；
   - 执行合成零张量探针前向 `_probe_forward()` 验证输出有限性。

### 4.3 `EfficientTeamBeliefTop10Selector` 纯 NumPy Actor 前向规范

`NumpyEfficientTeamBeliefSelector.policy_forward(state, candidates, mask, history=None)` 对齐 `model.py` 签名（支持 `history=None` 默认补零，入口统一 `np.asarray(..., dtype=np.float32)` 兜底），**严格遵守以下 10 项精确算子与边界细则**：

1. **入口有效性与全零 `mask` 显式 Fail-Closed**：
   - 入口显式检查 `state`、`candidates`、`mask`、`history` 全有限（`np.isfinite`），以及每个样本至少存在 1 个有效候选槽位 `np.any(mask > 0, axis=-1).all()`（在 `core.recommend()` 与 `policy_forward` 入口明确拦截非法全零 `mask`——因为最后一步 `masked_fill(mask <= 0, finfo.min)` 会把全零 `mask` 产生的 `NaN` 全部覆盖成有限值，不能指望 Attention softmax 产生 `NaN` 穿透到输出触发 fail-closed）。
2. **无效候选槽位填充值**：
   - 最终 `logits` 中 `mask <= 0` 的槽位必须填充 **`np.finfo(np.float32).min`**（`-3.4028235e+38`，有限浮点），**严禁填 `-np.inf` 或 `-1e9`**，保证 `core.py` 的 `isfinite` 检查通过且与黄金基准 `logits` 一致。
3. **PyTorch GRU 精确公式**：
   - 门切分顺序为 `(r, z, n)`，且隐状态偏置 $b_{hn}$ **必须在 $r_t$ 乘法括号内部**：
     $$r_t = \sigma(W_{ir}x_t + b_{ir} + W_{hr}h_{t-1} + b_{hr})$$
     $$z_t = \sigma(W_{iz}x_t + b_{iz} + W_{hz}h_{t-1} + b_{hz})$$
     $$n_t = \tanh\big(W_{in}x_t + b_{in} + r_t \odot (W_{hn}h_{t-1} + b_{hn})\big)$$
     $$h_t = (1 - z_t) \odot n_t + z_t \odot h_{t-1}$$
4. **`CardTokenEncoder` 全 `PASS` 必过局面零行早退**：
   - 计算 `active = np.abs(flat_counts).sum(axis=-1) > 0`；
   - 当 `not np.any(active)`（对手出王炸导致唯一合法动作仅为 `PASS`）时，**立即返回全零 `float32` 数组 `(*original_shape, output_dim)`**，不进入 Transformer，杜绝空数组归约崩溃。
5. **`CardTokenEncoder` 硬定 `max_tokens`、稳定压实与 `.clamp_min(1.0)` 分母**：
   - **`EfficientPhaseEnhancer.forward`（`model.py` L829–835）不读取 `DANKS_PHASE14_COMPACT_TOKENS`**（那是父类 `Phase14Enhancer` 的逻辑），而是无条件固定传手牌 `max_tokens = MAX_HAND_CARDS (27)`、出牌 `max_tokens = MAX_ACTION_CARDS (10)`；NumPy 必须严格照搬子类行为。
   - 按 `sort_keys = np.where(weights > 0, positions, positions + CARD_DIM)` 升序稳定排序取前 `max_tokens` 个物理牌索引；
   - 构造 `padding_mask = weights <= 0`、`all_empty = padding_mask.all(axis=-1)`，强制 `padding_mask[..., 0] &= ~all_empty`；
   - **池化分母必须严格匹配 `model.py` L176 的 `.clamp_min(1.0)`**：`denom = np.maximum(weights.sum(axis=-1, keepdims=True), np.float32(1.0))`（**绝不能写成普通加权平均 `max(w_sum, 1e-8)`**，因为 `featurizer.py` 将牌计数除以了 `normalize_by=2.0`，所有单张动作的 `weights.sum()` 仅为 `0.5`！）；最后乘以 `nonempty = (weights.sum(axis=-1, keepdims=True) > 0).astype(np.float32)`。
6. **`MultiheadAttention` 精确语义与无告警 Softmax**：
   - `in_proj_weight` `[3D, D]` 与 `in_proj_bias` `[3D]` 均分 3 段为 `(Q, K, V)` 投影；两个 MHA（`candidate_set_attention` 与 `card_encoder.encoder`）**均包含 `out_proj.bias`**；
   - 缩放因子 `1.0 / sqrt(head_dim)`；`key_padding_mask` 形状 `(B, L)` 必须广播为 **`(B, 1, 1, L)`** 加在 Key 维上（`True` 置 `-np.inf`）；
   - Softmax 减行最大值用 `with np.errstate(invalid="ignore"):` 包裹消除 `-inf - (-inf)` 的 `RuntimeWarning`；
   - `candidate_set_attention` 结束后立即乘 `valid[:, :, None]` 清零无效候选槽。
7. **高速高精度纯向量化 `GELU`**：
   - 采用 **Abramowitz & Stegun 7.1.26** 纯向量化 `erf` 近似（`float64` 多项式后回转 `float32`）：实测 `(11, 27, 128)` 单次耗时仅 **`0.43 ms`**（比 `frompyfunc(math.erf)` 快 10 倍），与 PyTorch `F.gelu(approximate="none")` 最大绝对误差 **`2.38e-7`**。
8. **`LayerNorm`、`Sigmoid` 与 `SiLU` 数值稳定实现**：
   - `LayerNorm`（`eps=1e-5`）使用两遍中心化 `dx = x - mean; var = mean(dx * dx)` 并在 `float64` 下做均值/方差归约后回转 `float32`；
   - `sigmoid` / `SiLU` 采用分段稳定式（`x >= 0` 用 `1/(1+exp(-x))`，`x < 0` 用 `exp(x)/(1+exp(x))`），彻底消除 `float32` 下 `x < -88.7` 的溢出 `RuntimeWarning`。
9. **`_public_other_seats` 与 `_team_tactical_interactions` 精确下标及单边截断**：
   - `_public_other_seats`（`model.py` L900–921）：`played` 和 `stats` 切片偏移乘的是 **`relative_seat`（`1, 2, 3`）**，而 `seat_id` one-hot 索引是枚举序号 **`seat_index`（`0, 1, 2`）**；
   - `_team_tactical_interactions`（`model.py` L973、L986）：`is_bomb` 与 `holder_is_opponent` 使用的是单上界 `.clamp(max=1.0)`，对应 **`np.minimum(x, np.float32(1.0))`**，**不得加下界 `0.0`**。
10. **动态读取注册缓冲区**：
    - `team_belief_log_pos_weight` 读取自权重 `state_dict["team_belief_log_pos_weight"]`，不得硬编码 `schema.TEAM_BELIEF_POS_WEIGHTS`。

### 4.4 既有契约、打包链路与子系统兼容性保护清单

1. **打包 profile 全链路对齐（修复 P0-1）**：
   - `scripts/build_release.py` 定义 `PROFILE_DANKS_NUMPY = "danks-numpy"` 与 `HAND_REVIEW_PROFILES = {PROFILE_DANKS_CPU, PROFILE_DANKS_NUMPY}`；
   - **`Guance.spec`** 第 34 行同步改为 `HAND_REVIEW = os.environ.get(BUILD_PROFILE_ENV, PROFILE_DEFAULT) in HAND_REVIEW_PROFILES`，确保 `danks-numpy` 完整保留 `cv2`、`QtMultimedia`/FFmpeg、字模/按钮模板、`win32*` 与 `autoplay` 模块；
   - **`scripts/run_phase8_package_acceptance.py`** 同步支持 `--profile danks-numpy` 并在 `_hand_review_report()` 中将 `danks-numpy` 识别为需要手牌视觉校验的 profile；
   - `_install_danks_runtime()` 无论是否包含 `site-packages/`、`rules/` 或 `native/`，均显式执行 `runtime_root.mkdir(parents=True, exist_ok=True)`，确保无抓包/无 native 的评测包里 `_internal/danks_runtime` 目录恒存在（同时保障 `run_phase8_package_acceptance.py` 与 `bootstrap.py` 正常）。
2. **`__main__.py --case-batch` 与 `danks_case_batch.py` 原样不动（修复 P0-3）**：
   - `danks_case_batch.py`（L48–60）与 `scripts/run_danks_package_acceptance.py`（L92/L254）硬锁 `danks-v3-top10-v1` 的 `model_id`、`model_version`、`CHECKPOINT_SHA256`、`CHECKPOINT_BYTES (18151074)`；
   - **不修改 `__main__.py` 的 `--case-batch` 逻辑**，严禁自动回退到其它权重（避免 `MODEL_VERSION_UNSUPPORTED` 必败并严守“禁静默切换模型”红线）。
3. **`hand_cases.py` 白名单兼容**：
   - `src/guance/infrastructure/hand_cases.py#L220` 锁定 `"backend": {"torch"}, "runtime": {"torch"}`；保持 `manifest.json` 与 `ModelMetadata` 的 `backend`/`runtime` 契约字段不变。
4. **`test_danks_v3_newret_v2_parity.py` 兼容**：
   - `L304` 硬断言 `device_evidence` 为 `"danks.v3.cpu.native"` / `"danks.v3.cpu.python"`，保持该字段稳定格式不变。
5. **既有 PyTorch 单测精准适配（修复 P0-5）**：
   - `tests/model/test_danks_v3_loader.py`（L95–106、L194）中直接检查 `loaded.model.parameters()` / `selector_model_type(loaded.model)` 的测试显式传 `engine="torch"`；
   - `tests/model/test_danks_v3_frame_equivalence.py`（L148）的 `logits_ref` 显式传 `engine="torch"`，保持其“引擎输出 vs PyTorch 原模型参考输出”的真实对照语义；
   - 4 个顶层裸 `import torch` 的测试文件（`test_danks_v3_core.py`、`test_danks_v3_loader.py`、`test_danks_v3_frame_equivalence.py`、`test_danks_v3_newret_v2_parity.py`）：对 `test_danks_v3_core.py` 移除非必要的顶层硬 `import torch`（仅在 Torch 对照测试中按需导入或 `pytest.importorskip("torch")`），确保无 Torch 拦截测试可以完整收集并跑通核心测试。
6. **`test_final_gpu_package_profile.py` 兼容**：
   - 保留 `Guance.spec` `TARGET_HIDDEN_IMPORTS` 中给 `marvel-gpu` vendored Torch 使用的 stdlib 模块（`<0.2 MB`），不破坏 AST 断言。

---

## 5. 精确文件变更清单

### 不动清单（严禁触碰）
- `src/guance/infrastructure/model/danks_v3/vendor/**`（全部 25 文件 + `vendor_manifest.json` 原样不动）
- `src/guance/infrastructure/hand_cases.py`、`src/guance/infrastructure/danks_case_batch.py`、`src/guance/__main__.py`
- `src/guance/application/autoplay.py`、`src/guance/domain/opening_strength.py`、所有 QML 与视觉识别代码
- 本地 `data/` 与 `local_data/` 下全部既有模型文件

### 计划新增 / 修改文件

| 文件路径 | 变更类型 | 核心改动说明 |
|---|---|---|
| `src/guance/infrastructure/model/danks_v3/numpy_runtime.py` | **新增** | 流式防炸弹 ZIP + 3-global 白名单 + 7 参数 `_rebuild_tensor_v2` 解析器；全量 185 张量严格校验后释放 Critic；`NumpyEfficientTeamBeliefSelector`（Actor 99 张量纯 NumPy 前向 + 10 项高精度细则 + 探针验证） |
| `src/guance/infrastructure/model/danks_v3/loader.py` | 修改 | 移除顶层硬 `import torch`；引入 `GUANCE_DANKS_ENGINE`（默认 `numpy`，`engine` 可显式覆盖，严禁静默降级）；`LoadedSelector` 记录 `engine` 标识 |
| `src/guance/infrastructure/model/danks_v3/core.py` | 修改 | 移除顶层硬 `import torch`；入口显式校验全零 `mask` 与 `isfinite`；按 `loaded.engine` 分派 NumPy 或 `torch.inference_mode()` 前向 |
| `src/guance/infrastructure/model/danks_v3/provider.py` | 修改 | 将 `DanksV3LoaderError` 显式映射至已注册的 `MODEL_MESSAGES` 错误码白名单（杜绝被篡改为 `MODEL_INFERENCE_FAILED`）；验证 `build_bundle()` 在无 PyTorch 环境下可正常建包校验 |
| `scripts/build_release.py` | 修改 | 新增 `PROFILE_DANKS_NUMPY = "danks-numpy"` 与 `HAND_REVIEW_PROFILES`；跳过 `site-packages/{torch,torchgen,sympy,mpmath}`，无条件创建 `_internal/danks_runtime/`，构建后强断言零 `torch*.dll`/`site-packages`；保留原有 `danks-cpu` 与 `marvel-gpu` 逻辑 |
| `Guance.spec` | 修改 | 第 34 行 `HAND_REVIEW` 改用 `in HAND_REVIEW_PROFILES`，确保 `danks-numpy` 完整打包视觉/手牌/自动出牌依赖 |
| `scripts/run_phase8_package_acceptance.py` | 修改 | `--profile` 选项与 `_hand_review_report()` 支持 `danks-numpy` |
| `tests/model/test_danks_v3_numpy_runtime.py` | **新增** | 6 层完整测试（9 子模块逐层对齐、7 个真实 `.pt` 全覆盖、大规模实盘+高危边界对拍、安全负例与恶意 pickle/真 ZIP 炸弹/Critic 篡改测试、无 `torch` 隔离拦截测试、`model.py` SHA-256 防漂移守卫） |
| `tests/model/test_danks_v3_loader.py` | 修改（微调） | 原 PyTorch 专属对象断言显式标 `engine="torch"`，不删弱任何旧断言 |
| `tests/model/test_danks_v3_core.py` | 修改（微调） | 移除非必要顶层裸 `import torch`（Torch 专属 fixture/测试按需导入），使核心单测可在无 Torch 环境收集运行 |
| `tests/model/test_danks_v3_frame_equivalence.py` | 修改（微调） | 第 148 行参考路径显式传 `engine="torch"`，保持真 PyTorch 对照 |
| `tests/acceptance/test_hand_review_packaging.py` | 修改 | 覆盖 `danks-numpy` profile 在 `Guance.spec`、`build_release.py` 和 `run_phase8_package_acceptance.py` 的完整校验（含无抓包/无 native 空 `danks_runtime/` 场景） |

---

## 6. 分阶段实施计划（单主代理顺序执行）

1. **阶段 0 — 环境清洁与验收映射锁定**：
   - 清理根目录未跟踪的 0 字节杂散文件 `=`，确认分支 `opt/danks-numpy-slim` 工作区完全干净；
   - 登记任务全部 P0/P1 验收项（`PENDING`）。
2. **阶段 1 — 实现 `numpy_runtime.py` 与逐层数学对齐**：
   - 实现安全 `.pt` 解析器与 `NumpyEfficientTeamBeliefSelector`；
   - 先跑通 **第 1 层（9 子模块逐层误差 `< 1e-5`，含全 `PASS` 必过、单张 `w_sum=0.5`、`clamp(max=1.0)` 负数输入、全零 `mask` 显式报错）** 和 **第 2 层（全部 7 个真实 `.pt` + 黄金基准）**。
3. **阶段 2 — 接入 `loader.py` / `core.py` / `provider.py` 与测试解耦**：
   - 完成去顶层 `torch` 解耦、错误码白名单显式映射、3 个存量测试微调；
   - 跑通 **第 3 层（大规模真实抓包 + 4 类高危场景对拍）**、**第 4 层（安全与 fail-closed 负例）** 和 **第 5 层（独立子进程 OpenBLAS 线程与内存压测）**。
4. **阶段 3 — 打包链路三处联动改造与无 Torch 构包**：
   - 同步更新 `scripts/build_release.py`、`Guance.spec`、`scripts/run_phase8_package_acceptance.py` 与 `test_hand_review_packaging.py`；
   - 使用 `--profile danks-numpy --catalog-bundle local_data/models/catalog/danks-v3-newretv3-hco-u000020 --exclude-legacy-model --danks-rules-source build/acceptance/windows-live-exe-20261122/rules-source --danks-native-dir runtime/local/danks_native` 构建 `release/Guance`；
   - 核验目录体积降至 `~298 MB`（ZIP `~115 MB`），包内零 `torch*.dll` 且完整保留 `cv2`、`QtMultimedia`/FFmpeg、视觉模板、`mitmproxy`、`rules/`、`native/`。
5. **阶段 4 — 执行第 6 层（无 PyTorch 隔离 + 冻结 EXE 全链路验收）与全量回归**：
   - 跑通纯净隔离冻结 EXE 全链路、无 Torch 环境导入新 `.pt` 模型包闭环、全量 `pytest`（含 `test_case_batch.py`）、`compileall`、`verify_vendor_manifest()`（`25/25`）及 `git diff --check`。

---

## 7. 完整 6 层 + 4 类高危实盘场景验证矩阵

| 层级 | 验证内容 | 数据源 / 构造方式 | 量化通过门禁（P0） |
|---|---|---|---|
| **第 1 层：子模块逐层对齐** | 拆开验证 9 个子模块：`state_encoder`、`candidate_encoder`、`ResidualBlock`、`history_encoder (GRU)`、`CardTokenEncoder`（含单张 `w_sum=0.5` 与全 `PASS` 空行早退）、`candidate_set_attention`、`EfficientPhaseEnhancer`、`team_belief + tactical`（含负数输入测单上界 `clamp(max=1.0)`）、`policy_head`（验证无效槽精确为 `np.finfo(np.float32).min`） | 真实权重 + 含正/负/极值随机张量逐层比对 PyTorch vs NumPy | 每一子模块输出 `max \|diff\| < 1e-5`（`0 RuntimeWarning`），彻底杜绝“前错后抵” |
| **第 2 层：全量 7 权重与黄金基准** | 遍历本地全部 7 个真实 `.pt`（含 `v0.1.1_20261103.pt` 前缀、`top10_online` / `top10_ppo_phase2` 与最新 `danks-v3-newretv3-hco-u000020`），核对 `baseline_opening_newret_v3.json`、`samples_32.json` | `local_data/models/catalog/*` 全部 7 个 `.pt` + `tests/fixtures/danks_v3/` | 7/7 加载成功，黄金基准首推 **100% 一致**，`max \|logit diff\| < 1e-5` |
| **第 3 层：大规模实盘回放 + 4 类高危场景对拍** | ① 从 `debug/captures/`（20 份）与 `local_data/` 抽样回放 **≥500–1,000 真实 Lead/Follow 回合**；<br>② **必过全 `PASS` 局面**（唯一合法动作为 `PASS`，`active_indices` 为空）；<br>③ **槽位数 `1..10` 全遍历**及 `PASS` 位于首/中/末槽；<br>④ **`_team_tactical_interactions` 4 条战术分支**（显式覆盖队友牌权出顺子/连对/钢板 `special_yield`、对手牌权仅炸可压 `bomb_interrupt`）+ **历史长度 0 / 1~14 / 满 15 步** | 真实抓包回放 + 覆盖全部边界的极端合成手牌集 | `max \|logit diff\| < 1e-5`（记录 P50/P99/Max）；Top-1 首推 `argmax` 一致率 **`100%`**（任何分歧逐条核查 margin）；Top-5 排序一致率 `≥ 99.9%`；100% 通过 `validate_advice_for_view`，`0 NaN / 0 Inf / 0 RuntimeWarning` |
| **第 4 层：安全、解析边界与 Fail-Closed 负向** | ① 恶意 pickle（`os.system`/`eval`/非白名单全局）；<br>② **伪造 `ZipInfo.file_size` 的真 ZIP 炸弹**、非 ZIP legacy `.pt`、`..` 路径穿越、多顶层目录、错误 `byteorder`；<br>③ `_rebuild_tensor_v2` 非空 `metadata`、越界 `offset`/`stride`、`size=0/1` 边界、`bool` 伪装 `int`、超大 `hidden_dim`；<br>④ 1 字节哈希篡改、**Critic 键缺失/多余/注入 `NaN`**、Actor 键缺失/形状错/注入 `Inf`；<br>⑤ **全零 `mask` 输入**、请求 `cuda`、非法 `GUANCE_DANKS_ENGINE` 及显式 `torch` 但无 Torch 环境（同时验证跨 `worker.py` 线协议返回的 `error_code` 未被篡改为 `MODEL_INFERENCE_FAILED`） | 单元测试 + 无 Torch 隔离进程 + `worker.py` JSONL 协议测试 | **100% fail-closed** 返回精确注册错误码，零代码执行、零静默回退、零错误码篡改 |
| **第 5 层：独立子进程 OpenBLAS 性能与通宵稳定** | **起独立子进程**分别测试 `OPENBLAS_NUM_THREADS=1 / 2 / 4`（避免同进程缓存失真），对比 PyTorch vs NumPy 的 `load_ms`、Lead/Follow `forward_ms`（P50/P95/P99/Max）与连续 1,000 回合 RSS 内存曲线 | 真实权重 + 实盘回合独立子进程压测 | 冷启动 `< 0.5 s`；单手 `forward_ms` 不劣于 PyTorch（目标 `≤ 7 ms`）且定位最优默认线程数；1,000 回合无内存泄漏 |
| **第 6 层：断绝 PyTorch 隔离 + 冻结 EXE 全链路 + 防漂移锁** | ① `sys.meta_path` 硬拦截 `torch` 跑通 `test_danks_v3_numpy_runtime.py` 与 `test_danks_v3_core.py`（核心路径）；<br>② 冻结 `--profile danks-numpy` `release/Guance`（验证零 `torch*.dll`、目录 `~298 MB` / ZIP `~115 MB`、`_internal/danks_runtime` 存在、无抓包模式同样通过 `run_phase8_package_acceptance.py`）；<br>③ 纯净隔离环境实测 `Guance.exe --version`、`--frozen-smoke`、`--exit-after 1.5`、`--model-worker`（强制 `GUANCE_DANKS_NATIVE=1` 领出/跟牌并与 PyTorch 基准对拍）；<br>④ **无 Torch 冻结环境导入新 `.pt` 模型包**（`build_bundle` → catalog 扫描 → 切换 → 推理闭环）；<br>⑤ 全套回归 `test_danks_v3_*.py`（含 `test_danks_v3_frame_equivalence.py`）、`test_case_batch.py`、`test_hand_review_packaging.py`、`test_final_gpu_package_profile.py`、`test_import_boundaries.py`；<br>⑥ 单测锁定 `vendor/danks/training/model.py` SHA-256 防上游漂移 | 真实独立子进程 + 冻结 EXE + 全套 pytest | 全部退出码 `0`、`0 failed`、`verify_vendor_manifest() == 25/25`、`git diff --check` 退出码 `0` |

---

## 8. 剩余客观边界与回滚方案

### 剩余客观边界
1. **未来训练端若变更序列化格式或精度**：若后续上游 `.pt` 改用 `fp16`/`bf16` 或新增 PyTorch pickle 重建函数，白名单解析器会立即 fail-closed 报错 `MODEL_SOURCE_INVALID`（绝不静默算错），按报错在白名单中扩展对应 storage 类型即可。
2. **固定单模型包与旧验收脚本差异**：`scripts/run_danks_package_acceptance.py`（L92/L254）和 `danks_case_batch.py` 面向固定基准权重 `danks-v3-top10-v1`；若需针对 `danks-v3-top10-v1` 执行旧版全量包验收，构建时勿传 `--catalog-bundle <其它模型>` 覆盖即可。
3. **真机实盘联调**：离线 6 层自动化验收完成后，发版前仍需在真机桌面双击冻结 `release/Guance/Guance.exe` 实测 3–5 局真实微信大掼蛋对局（确认 DPI、窗口捕获、系统代理抓包、B1 Native 与自动出牌手感）。

### 一键回滚方案
- **运行期即时回退**（源码或含 Torch 包）：设置环境变量 `GUANCE_DANKS_ENGINE=torch` 即可切回原 PyTorch 引擎。
- **分支与打包回退**：`main` 分支（提交 `7bc9558`）完整保留当前已验收的 `655.18 MB` PyTorch CPU 打包版本；若需回退，直接 `git checkout main` 或使用 `--profile danks-cpu` 重打即可。
