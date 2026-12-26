# 安全与隐私

## 1. 明确用户授权（Consent-First）

实时网络采集仅用于用户明确授权的本机环境。未勾选同意时（`consent=False`）：

- 不生成、安装或删除任何根证书（范围严格限制于当前 Windows 用户 `CurrentUser\Root`，绝不写 `LocalMachine`）；
- 不修改系统代理或写入分流脚本；
- 不启动采集 helper 进程；
- 在未启动采集时点击自动出牌开关，仅排队单次待命标记并必须先通过完全相同的 Consent-First 授权流程，取消或关闭弹窗立即清空待命标记，严格无副作用（no-op）。

## 2. 分流代理与持久租约自愈

- **最小分流范围**：采集启动时优先采用本地回环 PAC 脚本（`LoopbackPacServer`），仅将白名单牌桌域名导向本地采集端口，普通网页继续沿用原有直连或上游代理。
- **严格启停顺序**：启动前先快照记录用户原代理状态并写入持久租约（`ProxyLeaseStore`），仅当采集 helper 监听就绪后才切换系统代理；正常停止与 `aboutToQuit` 退出时，**先校验当前代理归属并恢复原代理快照，再关闭采集 helper**。
- **冲突退让与崩溃自愈**：运行期间若检测到第三方软件修改了系统代理，立即停止接管并提示冲突（`PROXY_RECOVERY_CONFLICT`），绝不强行覆盖外部配置；若上次进程异常终止，下次启动通过 `recover_stale_runtime_proxy()` 自动恢复遗留租约。

## 3. 数据最小化、双机加密白名单与隐私红线

在默认运行模式下，实时 `GameObservation` / `CanonicalPublicGameView` 仅包含本人手牌与已确认公开动作；结算报文中的对手手牌仅允许在离线一致性核验中短暂读取，绝不进入实时模型、ViewModel、SQLite 战绩库（`guance.db`）、公开牌谱（`replays/`）、手牌案例包或诊断日志。

- **双机联机 E2EE 与结算战绩同步护栏**：
  - 双机传输强制使用 TLS + 客户端本地 AEAD 端到端加密（主题 AAD 绑定 + 单调序号 + ±60s 重放窗口），MQTT Broker 仅转发密文。
  - 默认启动严格锁定 `ports/peer_sync.py` 中的 `TRANSPORT_MESSAGE_TYPES`（仅传输层控制与 `chunk_meta`/`chunk_data`/`chunk_ack`）与 `FORBIDDEN_PAYLOAD_KEYS` / `SECRET_FORBIDDEN_PAYLOAD_KEYS`。
  - 双机结算战绩实时同步（`win_stats_sync_v1`）仅传输本机原生脱敏统计摘要，强制剥离本地路径（`capture_rel_path` / `replay_rel_path`），并在合入前执行 fail-closed 校验：拒绝 `> 256 KiB` 超限包、非法 schema、任意手牌/候选/Cookie/密钥违禁键及 `device_id != sender_device_id` 的伪造条目，且永不覆盖本机原生记录。
- **授权评测同步例外（Opt-In Evaluation Sync Exception）**：
  - 仅当开发者在授权评测环境中显式设置 `GUANCE_OFFLINE_EVAL_SYNC=1`，且目标主机通过 `is_offline_eval_host` 合法主机名/IP 校验时，`PeerSyncService` 与 `OfflineEvalSyncCoordinator` 才允许交换 E2EE `eval_obs` 座位观测状态用于多智能体协同基准实验。即便在此模式下，`SECRET_FORBIDDEN_PAYLOAD_KEYS` 凭据禁令仍 100% 生效，且同步观测仅驻留隔离内存，绝不写入持久日志、`guance.db`、诊断导出包或 Git。

**严禁记录、导出或提交至 Git：**

- Cookie、`Authorization` 请求头、登录 Token、魔搭写权限令牌或个人账号标识；
- `local_data/config/mitmproxy/` 中的 CA 私钥，以及 `emqx_preset.json` / `model_hub.json` / `.hand-case-key` / `device.json`；
- 原始二进制 payload、完整 `.mitm` 或 `debug/captures/` 原始调试帧；
- 模型权重文件（`.npz` / `.pt` / `.pth` / `.ckpt` / `.onnx` / `.safetensors`）；
- 隐藏对手手牌（含评测同步的对端手牌）或未脱敏的个人窗口原图（多机数据包导出异常现场图时强制执行头像与昵称矩形重绘遮罩）。

## 4. 本地存储治理与防重解析点逃逸

`StorageLifecycleService`（`src/guance/infrastructure/storage/lifecycle.py`）对本地清理实施严格边界防护：

- **永久受保护集**：`data/`（及顶层 `*.db*` / `*.sqlite*`）、`replays/`、`training_data/`、`hand-cases/`、`config/`、`exports/`、当前活跃日志 `guance.jsonl`、当前会话与最近 15 分钟内抓包，以及「当前激活模型 + 至少 1 套最新可运行备用模型」。
- **防符号链接逃逸**：所有扫描与删除前递归检查 `is_symlink()` 与 Windows `is_reparse_point()` 并校验 `resolve()` 父路径边界，遇任何符号链接或 Junction 一律跳过不删。

## 5. 网络只读与受控评测自动输入边界

- **严禁流量篡改**：项目严禁添加任何网络请求重放（replay）、请求伪造或流量内容修改能力。
- **受控评测自动输入默认关闭**：完整授权条款以根目录 [AGENTS.md](../AGENTS.md) 为准。每次启动时自动续局与受控自动出牌均默认关闭；开启后遇 `F9`、按键占用、`SendInput` 前 `WindowFromPoint` 遮挡或外部切窗立即停止，开局加倍经四重防「超级加倍×4」防火墙保护（歧义一律 fail-closed 降级点「不加倍」，**绝不点「超级加倍×4」**），结算弹窗仅允许点击孤立右上白 `×`（绝不点任何充值/购买/广告/领奖 CTA），任何歧义局面立即暂停人工接管。

## 6. 模型、云端分发与子进程隔离

- 本地与云端（Model Hub）下载的模型包均必须通过 manifest schema、文件字节数与 `SHA256SUMS` 逐文件哈希核验，拒绝任何重解析点越界路径；魔搭发布端写令牌仅以当前用户 Windows DPAPI 加密存储于 `%LOCALAPPDATA%\Guance\publisher\`，客户端拉取端采用零 Token 公开只读配置。
- 推理 worker 使用 `python -I -X utf8` 隔离启动并挂载 Windows Job Object，实盘模式加载或推理失败绝不静默切换至其他模型或规则出牌。

## 7. 提交与发布前安全检查

```powershell
git status --short
git ls-files -i -c --exclude-standard
git diff --cached --name-only
git diff --cached --binary | Select-String -Pattern "Cookie:|Authorization: Bearer|BEGIN (RSA )?PRIVATE KEY|\.mitm|best\.npz|\.onnx|\.pt"
git diff --check
```

发布前完整门禁见 [ACCEPTANCE_STANDARD.md](ACCEPTANCE_STANDARD.md) 与 [FULL_VERIFICATION_WORKFLOW.md](FULL_VERIFICATION_WORKFLOW.md)。
