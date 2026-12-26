# 诊断与日志

## 本地诊断资产与目录

运行时诊断与存储资产默认收敛在应用根目录下的 `local_data/`（源码环境为 `<repo>/local_data/`，打包环境为 `<Guance.exe 同级>/local_data/`；可通过 `GUANCE_DATA_DIR` 重定向，详见 `src/guance/config.py`）：

| 子路径 | 内容与容量边界 | 隐私与保护级别 |
|---|---|---|
| `local_data/data/guance.db` | SQLite（**Schema v7**，WAL + 复合覆盖索引）会话、对局名次、场次净豆、相对加倍风险、多设备来源（`imported_from`）与回合遥测 | **永久受保护**；零手牌明文、零账号信息 |
| `local_data/replays/` | 脱敏公开牌谱 JSON（不含隐藏暗牌与凭据），供多机合并与 `.\ops.ps1 review` 离线复盘 | **永久受保护** |
| `local_data/training_data/` | 本地授权录制的规范化训练轨迹样本 | **永久受保护** |
| `local_data/hand-cases/` | 单回合手牌核对证据与 HMAC 认证快照（上限 8 例 / 32 MiB） | **永久受保护**；仅含剥离元数据的授权牌角裁剪图 |
| `local_data/config/` | `preferences.json`、`device.json`、`mitmproxy/` CA 证书及可选 `emqx_preset.json` / `model_hub.json` | **永久受保护**；私钥与联机预设严禁外发或提交 Git |
| `local_data/exports/` | 用户主动导出的脱敏诊断 ZIP、多机战绩数据包 ZIP 与战绩 CSV | **永久受保护**；不自动上传 |
| `local_data/models/` | `active_model.json` 激活选择记录、`catalog/` 本地模型包与 `.hub_staging/` 临时下载暂存 | **当前激活模型 + 至少 1 套最新可运行备用模型受保护** |
| `local_data/logs/` | 有界轮转 JSON Lines 日志（活跃 `guance.jsonl` + 历史滚动备份 `guance.jsonl.1..4`） | 活跃 `guance.jsonl` 永久受保护；历史滚动备份超 `32 MiB` 可自动轮转裁剪 |
| `local_data/diagnostics/autoplay_incidents/` | 受控自动出牌暂停现场留证图（多机数据包导出时自动重绘遮盖四家头像与昵称区域） | 保留近 14 天且 `<= 32 MiB`；超龄/超额旧图可治理释放 |
| `local_data/debug/captures/` | 开发者显式开启「调试报文保存」后的本地离线白名单帧录制（单次上限 256 MiB） | 当前活跃会话与最近 15 分钟内抓包受保护；非活跃历史抓包可清理 |

`DiagnosticLog` 自动截断过长字典/列表（最多 100 项）与字符串（1,600 字符），`bytes` 仅记录字节长度，`Path` 仅保留文件名；时间字段采用 UTC ISO-8601。

## 本地存储空间治理（`storageGovernanceCard`）

1. **启动后台静默温和维护（`run_startup_maintenance`）**：
   - 界面渲染完成后由后台守护线程静默执行一次温和配额裁剪：仅回收超过 7 天或超出 `128 MiB` 配额的非活跃 `debug/captures`、超出 `32 MiB` 的非活跃历史滚动日志、超过 14 天或超出 `32 MiB` 的旧事故快照，以及超过 24 小时的 `.hub_staging` 残余。
   - **启动自动维护绝不删除 `model_hub_repos` 或任何模型包**，也绝不触碰任何硬保护目录或符号链接/Windows 重解析点。
2. **诊断页可视化扫描与手动清理**：
   - 切换至「诊断」页时后台自动扫描并展示本地总占用、「核心战绩与回放（受保护）」「保留模型（当前+备用）」「可释放空间」三项指标。
   - **清理调试与临时缓存**：一键释放非活跃 `debug/captures`、遗留 `model_hub_repos`、超 24h `.hub_staging`、非活跃历史滚动日志及超额旧事故图。
   - **清理退役旧模型**：在确保本地保留「当前激活模型 + 至少 1 套最新可运行备用模型」（本地可运行模型 `<= 2` 套时自动置灰、0 删除）的前提下清理退役旧模型，并自动刷新模型目录列表。采集中或系统忙碌时破坏性清理按钮自动锁定禁用。

## 主动诊断包、多机数据包与离线牌谱复盘

- **脱敏诊断包**（「诊断」页 →「导出诊断包」）：在 `local_data/exports/` 生成含 `manifest.json` 与 `recent.jsonl` 的轻量脱敏 ZIP，绝不打包原始抓包、私钥或权重。
- **多机战绩数据包**（「设置」页数据同步区或 `.\ops.ps1 data export`）：导出带 SHA-256 清单校验的增量/全量战绩与牌谱 ZIP（可选附带二次头像/昵称遮罩脱敏后的现场图），支持跨电脑幂等无损合并。
- **实战牌谱离线复盘**（`.\ops.ps1 review --latest`）：调用 `tools/match_review` 只读分析 `local_data/replays/` 新增牌谱，输出 L1 关键指标体检报告与分片复盘摘要。

## 常用状态与错误码速查

| 错误码 / 事件名 | 所属层级 | 含义 | 优先排障动作 |
|---|---|---|---|
| `CERTIFICATE_OPERATION` | Windows 证书 | 证书查询、安装或移除抛出异常 | 核对当前用户权限与证书状态，绝不跳过授权 |
| `HELPER_NOT_FOUND` / `HELPER_START_FAILED` | 采集进程 | 缺少采集 helper（如 `no-capture` 包）或端口监听超时 | 确认包身份、检查端口占用或杀软拦截 |
| `PROXY_RECOVERY_CONFLICT` / `PROXY_RESTORE_FAILED` | 代理租约 | 运行期间外部软件改动了系统代理或恢复受阻 | 使用「诊断」页「修复网络」，核查外部代理客户端冲突 |
| `unknown_protocol_field`（INFO） | 协议解析 | 常规命令出现未知外围扩展字段并已被安全忽略 | 无需人工干预；按局去重留作协议演进参考 |
| `protocol_rejected` / `state_invalid` | 协议/状态 | 核心字段不合法、未建模强状态变体或漏包失步 | 单局自动进入琥珀色 `game_paused`，下一局发牌自动恢复 |
| `ACTIVE_SELECTION_INVALID` / `MODEL_UNAVAILABLE` | 模型服务 | 模型选择记录损坏、运行时缺失或推理超时 | 在「设置」页刷新模型目录并重新显式选择，或运行 `--self-test-model` |
| `peer_sync_clock_skew_suspected` | 双机联机 | 对端系统时钟偏差超出 E2EE 防重放时间窗（±60s） | 在两台电脑开启 Windows 自动同步互联网时间 |
| `peer_sync_session_taken_over` | 双机联机 | 同一设备 ID 或客户端会话触发 Broker 互踢（142） | 检查是否复制了同一 `local_data/config/device.json` 到多台电脑 |
| `peer_win_stats_merged` / `peer_win_stats_rejected` | 双机战绩同步 | 成功幂等合入对端脱敏结算战绩，或拦截异常/违禁同步包 | 正常自动刷新战绩页「全部设备」；被拒包保持本地库零写入 |
| `storage_startup_maintenance` / `storage_temp_cleaned` | 存储治理 | 启动配额轮转或手动清理成功释放冗余字节 | 可在「诊断」页「本地存储空间治理」卡片查看最新占用明细 |
| `sync_error` / `ack_timeout` / `window_not_foreground` | 受控自动出牌 | 协议失步暂停、落牌确认超时或前台焦点离开游戏窗口 | 自动安全暂停或挂起等待焦点归还；`ack_timeout` 可查看事故快照 |
