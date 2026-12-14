"""CLI helper to create, inspect (redacted), or live-probe a local EMQX preset file.

Presets are written outside Git (default: ``local_data/config/emqx_preset.json``)
and are excluded from dataset export/import bundles.
"""
from __future__ import annotations

import argparse
import getpass
import json
from pathlib import Path
import secrets
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from guance.config import app_base_dir, app_paths
from guance.infrastructure.storage.device import load_or_create_device_identity
from guance.infrastructure.sync.e2ee import derive_room_id
from guance.infrastructure.sync.emqx_mqtt import EmqxMqttTransport
from guance.infrastructure.sync.preset_store import (
    DEFAULT_PRESET_FILENAME,
    load_peer_sync_preset,
    load_preset_file,
    redact_peer_sync_config,
    save_peer_sync_preset,
)
from guance.ports.peer_sync import DEFAULT_MQTT_TLS_PORT, PeerSyncConfig


def _default_output_path() -> Path:
    return app_paths()["config_dir"] / DEFAULT_PRESET_FILENAME


def _cmd_init(args: argparse.Namespace) -> int:
    password = args.password or getpass.getpass("EMQX 密码: ")
    secret = args.secret or secrets.token_urlsafe(32)
    cfg = PeerSyncConfig(
        broker_host=args.host.strip(),
        broker_port=int(args.port),
        username=args.username.strip(),
        password=password,
        e2ee_secret=secret,
        room_tag=args.room_tag.strip() or "default",
        enabled=not bool(args.disabled),
        ca_cert_path=(args.ca_cert or "").strip(),
    )
    out = Path(args.output) if args.output else _default_output_path()
    saved = save_peer_sync_preset(out, cfg, protection=args.protection)
    room_id = derive_room_id(cfg.e2ee_secret, cfg.room_tag)
    print(f"已写入预设文件：{saved}（protection={args.protection}）")
    print(f"房间 Room ID：{room_id}")
    print(f"建议 EMQX 授权主题：guance/v1/{room_id}/#")
    if not args.secret:
        print("已自动生成高强度 E2EE 配对口令（如需手动建另一台机，请直接复用本预设文件，勿提交到 Git）。")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    if args.preset:
        cfg = load_preset_file(Path(args.preset), source="cli")
    else:
        cfg = load_peer_sync_preset(app_paths(), app_base_dir=app_base_dir())
    print(json.dumps(redact_peer_sync_config(cfg), ensure_ascii=False, indent=2))
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    paths = app_paths()
    cfg = (
        load_preset_file(Path(args.preset), source="cli")
        if args.preset
        else load_peer_sync_preset(paths, app_base_dir=app_base_dir())
    )
    if cfg is None:
        print("未找到 EMQX 预设文件。", file=sys.stderr)
        return 2
    ident = load_or_create_device_identity(paths["config_dir"])
    transport = EmqxMqttTransport(
        cfg,
        device_id=ident.device_id,
        device_name=ident.device_name,
        app_version="probe",
    )
    if not transport.start():
        print(f"启动连接失败：{transport.snapshot().last_error}", file=sys.stderr)
        return 1
    try:
        deadline = time.monotonic() + max(2.0, float(args.wait))
        while time.monotonic() < deadline:
            snap = transport.snapshot()
            if snap.state in {"connected", "conflict"}:
                break
            time.sleep(0.2)
        snap = transport.snapshot()
        print(json.dumps(snap.to_dict(), ensure_ascii=False, indent=2))
        if snap.state == "connected" and args.ping:
            ack = transport.ping_peer(timeout_s=5.0)
            print(
                json.dumps(
                    {
                        "ping_ok": ack.ok,
                        "reason": ack.reason,
                        "rtt_ms": round(ack.rtt_ms, 1) if ack.rtt_ms is not None else None,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0 if ack.ok else 1
        return 0 if snap.state in {"waiting_peer", "connected"} else 1
    finally:
        transport.stop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="管理本机 EMQX 双机协同 0 配置预设文件")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="生成并加密保存本地或便携发行版 EMQX 预设文件")
    p_init.add_argument("--host", required=True, help="EMQX Cloud Broker 地址")
    p_init.add_argument("--port", type=int, default=DEFAULT_MQTT_TLS_PORT, help="TLS 端口（默认 8883）")
    p_init.add_argument("--username", required=True, help="EMQX 认证用户名")
    p_init.add_argument("--password", default="", help="EMQX 密码（不传则交互输入）")
    p_init.add_argument("--secret", default="", help="E2EE 配对口令（至少 16 位，不传自动随机生成）")
    p_init.add_argument("--room-tag", default="default", help="房间标识（默认 default）")
    p_init.add_argument("--ca-cert", default="", help="可选自定义 CA 证书路径")
    p_init.add_argument(
        "--protection",
        choices=("portable_v1", "dpapi", "plain"),
        default="portable_v1",
        help="保护模式：portable_v1 适合跨机绿色包 0 配置，dpapi 绑定本机 Windows 账号",
    )
    p_init.add_argument("--disabled", action="store_true", help="写入为默认关闭状态")
    p_init.add_argument("--output", default="", help="输出路径（默认 local_data/config/emqx_preset.json）")
    p_init.set_defaults(func=_cmd_init)

    p_status = sub.add_parser("status", help="查看当前预设脱敏摘要（绝不输出密码或密钥）")
    p_status.add_argument("--preset", default="", help="指定预设文件路径")
    p_status.set_defaults(func=_cmd_status)

    p_probe = sub.add_parser("probe", help="执行一次真实 EMQX TLS 连通与队友发现探测")
    p_probe.add_argument("--preset", default="", help="指定预设文件路径")
    p_probe.add_argument("--wait", type=float, default=6.0, help="等待连接与发现超时秒数")
    p_probe.add_argument("--ping", action="store_true", help="若发现队友在线则执行 E2EE Ping 测延迟")
    p_probe.set_defaults(func=_cmd_probe)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
