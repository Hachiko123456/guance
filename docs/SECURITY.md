# 安全与隐私

## 1. 明确用户授权（Consent-First）

实时网络采集仅用于用户明确授权的本机环境。未勾选同意时（`consent=False`）：

- 不生成、安装或删除任何根证书（范围严格限制于当前 Windows 用户 `CurrentUser\Root`，绝不写 `LocalMachine`）；
- 不修改系统代理或写入分流脚本；
- 不启动 `mitmdump` 采集进程；
- 取消和关闭授权弹窗均为严格无副作用（no-op）。

## 2. 分流代理与持久租约自愈

- **最小分流范围**：采集启动时优先采用本地回环 PAC 脚本（`LoopbackPacServer`），仅将白名单牌桌域名导向本地采集端口，普通网页继续沿用原有直连或上游代理。
- **严格启停顺序**：启动前先快照记录用户原代理状态并写入持久租约（`ProxyLeaseStore`），仅当 `mitmdump` 监听就绪后才切换系统代理；正常停止与 `aboutToQuit` 退出时，**先校验当前代理归属并恢复原代理快照，再关闭采集 helper**。
- **冲突退让与崩溃自愈**：运行期间若检测到第三方软件修改了系统代理，立即停止接管并提示冲突（`PROXY_RECOVERY_CONFLICT`），绝不强行覆盖外部配置；若上次进程异常终止，下次启动通过 `recover_stale_runtime_proxy()` 自动恢复遗留租约。

## 3. 数据最小化与隐私红线

在默认运行模式下，实时 `GameObservation` / `CanonicalPublicGameView` 仅包含本人手牌与已确认公开动作；结算报文中的对手手牌仅允许在离线一致性核验中短暂读取，绝不进入实时模型、ViewModel、SQLite 战绩库（`guance.db`）、手牌案例包或诊断日志。

**授权评测同步例外（Opt-In Evaluation Sync Exception）：** 仅当开发者在授权评测环境中显式开启环境变量 `GUANCE_OFFLINE_EVAL_SYNC=1`，且目标主机通过 `is_offline_eval_host` 合法主机名/IP 校验时（不按特定厂商域名硬编码黑名单），`PeerSyncService` 与 `OfflineEvalSyncCoordinator` 允许在已配对的评测实例间通过端到端加密（E2EE）交换 `eval_obs` 座位观测状态，用于多智能体协同配合度对照实验。默认未开启该开关时，原有白名单/黑名单校验（`TRANSPORT_MESSAGE_TYPES` / `FORBIDDEN_PAYLOAD_KEYS`）、敏感凭证禁令（`SECRET_FORBIDDEN_PAYLOAD_KEYS`）及单元测试保持严格不变；同步的对端观测状态仅保留在隔离内存字段中，绝不写入 `guance.db`、公开回放或脱敏诊断导出包。

**严禁记录、导出或提交至 Git：**

- Cookie、`Authorization` 请求头、登录 Token 或个人账号标识；
- `local_data/config/mitmproxy/` 中的 CA 私钥与私密材料；
- 原始二进制 payload、完整 `.mitm` 或 `debug/captures/` 原始调试帧；
- 模型权重文件（`.npz` / `.pt` / `.ckpt`）；
- 隐藏对手手牌（含评测同步的对端手牌）或未脱敏的个人窗口原图。

手牌诊断案例归档（`local_data/hand-cases/`）对裁剪图像执行严格 PNG chunk 白名单清洗（剥离 EXIF/文本/扩展块，仅重绘授权牌角区域）并使用本机 HMAC 校验防篡改。

## 4. 网络只读与受控评测自动输入边界

- **严禁流量篡改**：项目严禁添加任何网络请求重放（replay）、请求伪造或流量内容修改能力。
- **受控评测自动输入默认关闭**（完整授权条款以根目录 [AGENTS.md](../AGENTS.md) 为准）：每次启动程序时，一切自动游戏输入均强制处于关闭状态。仅在用户在自己的授权评测环境中为当次运行显式开启时，允许以下两项受严格护栏约束的操作：
  1. **结算续局**：显式确认经典场次与条款并开启后，每局结算最多点击 1 次经视觉模板核验的「再来一局」；遇 `F9`、手动移动鼠标或窗口丢失立即停止。
  2. **经典房受控自动出牌**：显式开启后（遇 `F9`、鼠标/键盘按键占用或窗口失焦立即停止），仅在经核验的经典房本人正常回合完成手牌槽位二次比对后，通过 `SendInput` 选牌并点击经核验「出牌」或合法「不出」；开局加倍每局最多处理 1 次（`always_no_double` 与 `selective_2x_dry_run` 默认点「不加倍」；显式选择 `selective_2x` 时仅在已确认 27 张无进还贡经典房起手牌满足确定性 `Disjoint Formula-A` 阈值、且通过 2 帧坐标稳态与四重防「超级加倍×4」视觉防火墙后才点击左区橙色「加倍x2」，任何歧义、灰态、进还贡或坐标抖动一律 fail-closed 降级点「不加倍」，**绝不点击「超级加倍x4」**）；连续模式下每局结算最多关闭 1 次经核验的广告/买豆促销弹窗右上角孤立白 `×`（**绝不点击任何广告、奖励、购买或充值按钮**）并点击经核验的「换桌」（若首次点击触发促销窗且已被干净关闭，允许最多补点 1 次）。遇到进还贡、叠牌、遮挡、逢人配弹窗未决，或退出/奖励/支付确认/豆子不足/未知弹窗时，必须立即暂停交由人工接管。

## 5. 模型与子进程隔离

- 模型仅从本机受信任目录加载，校验 manifest、文件字节数、`SHA256SUMS` 并拒绝任何符号链接/Junction/ADS 越界路径；生产/实盘模式加载或推理失败时明确报错，**绝不静默切换至其他模型或规则出牌**。
- 推理 worker 使用 `python -I -X utf8` 隔离启动，清除继承的 `PYTHONPATH` / `PYTHONHOME`；外部原生扩展在只读共享句柄锁内完成哈希校验与加载，阻断 TOCTOU 替换与 `sitecustomize` 注入。

## 6. 提交与发布前安全检查

```powershell
git status --short
git diff --cached --name-only
git diff --cached --binary | Select-String -Pattern "Cookie|Authorization|PRIVATE KEY|\.mitm|best\.npz|\.pt"
```

本地开发调试录制（`debug_capture_enabled`）仅限明确授权的本地排障，生成的原始录制目录受 `.gitignore` 排除，严禁混入脱敏诊断包、源码快照或交付目录。发布前完整门禁见 [ACCEPTANCE_STANDARD.md](ACCEPTANCE_STANDARD.md)。