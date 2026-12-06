# 诊断与日志

## 本地诊断资产与目录

运行时诊断资产默认收敛在应用根目录下的 `local_data/`（源码环境为 `<repo>/local_data/`，打包环境为 `<Guance.exe 同级>/local_data/`；可通过 `GUANCE_DATA_DIR` 重定向，详见 `src/guance/config.py`）：

| 子路径 | 内容与容量边界 | 隐私约束 |
|---|---|---|
| `local_data/logs/` | 有界轮转 JSON Lines 日志（`guance.jsonl`，单文件上限 8 MiB、保留 4 份轮转、内存近期队列 300 条） | 禁止写入 Cookie、Authorization、私钥、原始 payload、权重与隐藏手牌 |
| `local_data/exports/` | 用户主动导出的脱敏诊断 ZIP 与战绩 CSV | 不自动上传；仅打包受限清单与近期脱敏记录 |
| `local_data/data/guance.db` | SQLite（Schema v2）对局名次、时长、模式、开局加倍对账与高频暂停计数 | 零手牌明文、零账号信息 |
| `local_data/hand-cases/` | 单回合观察证据与 HMAC 认证快照（最多保留 8 例、单库上限 32 MiB、保留期 7 天） | 仅保留清洗掉元数据块的授权牌角区域裁剪图与公开/本人局面 |
| `local_data/diagnostics/autoplay_incidents/` | 受控自动出牌暂停现场留证图（如 `pause_ack_timeout-*.jpg` 等有界快照） | 仅本地排障留存，不随通用诊断 ZIP 外发 |

`DiagnosticLog` 自动截断过长字典/列表（最多 100 项）与字符串（1,600 字符），`bytes` 仅记录字节长度，`Path` 仅保留文件名；时间字段采用 UTC ISO-8601。正则脱敏（`redact()`）属于纵深防御，调用方仍须在源头避免传入敏感材料。

## 主动诊断导出包

用户在「诊断」页点击导出后，在 `local_data/exports/` 生成 ZIP，包含：

- `manifest.json`：应用版本、Python/平台摘要、当前阶段、组件预检状态与隐私声明；
- `recent.jsonl`：近期有界脱敏结构化日志。

导出功能绝不扫描或压缩用户个人目录、原始 `.mitm`、`debug/captures/`、证书私钥或模型权重。对外分享前仍建议用户自行复核。

## 常用状态与错误码速查

| 错误码 / 事件名 | 所属层级 | 含义 | 优先排障动作 |
|---|---|---|---|
| `CERTIFICATE_OPERATION` | Windows 证书 | 证书查询、安装或移除抛出异常 | 核对当前用户权限与证书状态，绝不跳过授权 |
| `HELPER_NOT_FOUND` / `ADDON_NOT_FOUND` | 采集进程 | 缺少 `mitmdump.exe` 或 `addon.py`（如 `no-capture` 评估包） | 确认当前包身份是否包含采集组件 |
| `HELPER_START_FAILED` | 采集进程 | 采集 helper 未在超时内监听就绪 | 检查本地端口占用、杀软拦截与 runtime 完整性 |
| `PROXY_RECOVERY_CONFLICT` / `PROXY_RESTORE_FAILED` | 代理租约 | 运行期间外部软件改动了系统代理或恢复受阻 | 使用「诊断」页「修复网络」，核查外部代理客户端冲突 |
| `PROXY_LEASE_INVALID` | 代理租约 | 遗留代理租约文件损坏或不匹配 | 执行安全清理，不盲目覆盖未知系统代理 |
| `frame_dropped` | 采集管道 | 单帧超过字节上限（1 MiB）或格式非法 | 查看脱敏长度摘要，不外发原始帧 |
| `unknown_protocol_field`（INFO 事件） | 协议解析 | 常规命令（`3004/3005/3006/3019`）出现未知外围扩展字段并已被安全忽略 | 无需人工干预；按局去重留作后续协议演进参考 |
| `protocol_rejected` | 协议解析 | 核心字段形状、范围不合法或遇到未建模强状态变体 | 单局自动进入琥珀色 `game_paused`，等待下一局发牌恢复 |
| `state_invalid` / `state_out_of_order` | 领域状态 | 牌局动作顺序、实体牌或余牌无法一致重建 | 停止使用本局建议；桌面会话将在下一局发牌自动复位 |
| `LIVE_DECLARATION_AMBIGUOUS` / `LIVE_EXCHANGE_VARIANT_UNSUPPORTED` | LiveSubset | 逢人配声明存在多重解释或遇到抗贡等不支持变体 | 本局推荐 fail-closed 暂停，等待新局 |
| `MODEL_NOT_SELECTED` / `ACTIVE_SELECTION_INVALID` | 模型目录 | 尚未选择模型包，或 `active_model.json` / 校验和失效 | 在「设置」页刷新模型目录并显式重新选择模型 |
| `MODEL_UNAVAILABLE` / `MODEL_LOAD_FAILED` / `MODEL_TIMEOUT` | 模型推理 | 运行时（如强制 CUDA）不可用、模型校验失败或推理超时 | 核对设备策略（`auto`/`cpu`/`cuda`）与模型包完整性 |
| `MODEL_OUTPUT_NOT_BEATING` / `MODEL_OUTPUT_INVALID` | 模型输出校验 | 推荐候选未压过当前桌面声明或包含非本人手牌 | 已被安全拦截拒绝展示，可标记手牌案例做离线复算 |
| `stale_advice_dropped` | 控制器围栏 | 返回结果对应的 `(session_id, game_id, state_version)` 已过期 | 正常防串局丢弃，等待最新回合结果 |
| `sync_error` / `ack_timeout` | 受控自动出牌 | 因单局协议失步联动暂停，或提交后未在时限内观察到落牌事件 | 自动暂停交还人工；`ack_timeout` 可在事故目录查看现场快照 |

## 推荐排障顺序

1. 查看主界面或悬浮窗顶部横幅颜色（琥珀色「本局同步异常」无需重启，等待下一局发牌即可自动恢复；红色「需要处理」需按提示修复组件或网络）；
2. 打开「诊断」页查看最新错误码、`protocol_detail` 与近期日志；
3. 若涉及特定回合推荐疑问，可在「诊断」页标记或导入手牌案例并运行离线复算对账；
4. 网络分流异常时使用应用内「修复网络」，无需手改系统注册表；
5. 退出应用前确认状态已停止、系统代理已恢复。
