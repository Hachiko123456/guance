"""一键打包绿色版 Guance.exe（默认通过 ``scripts/pack_release.bat`` 构建免模型瘦客户端，也支持按当前/已有 ONNX 或 .pt 自动转 ONNX 打包）。

支持四种一键使用方式：
1. **免模型瘦客户端一键打包（默认，直接双击 ``scripts/pack_release.bat``，不把模型权重打进压缩包）**：
   ``python -B scripts/pack_pt_release.py --no-bundled-models``
2. **直接按当前已激活模型打包离线完整版**（无需 .pt、无需 PyTorch）：
   ``python -B scripts/pack_pt_release.py --use-active``
3. **指定已有 ONNX 模型目录打包**（无需 .pt、无需 PyTorch；也支持直接拖拽模型目录或 ``manifest.json``）：
   ``python -B scripts/pack_pt_release.py --onnx-bundle local_data\\models\\catalog\\danks-v4-...``
4. **选择 .pt 权重自动导出 ONNX 并打包**（双击 ``scripts/pack_pt_release.bat`` 弹窗选文件，或直接将 .pt 拖拽到批处理上）：
   ``python -B scripts/pack_pt_release.py --pt D:\\project\\DanKS\\runs\\...\\best_deploy.pt``

支持的权重家族（均严格 fail-closed 校验）：
- DanKS v4 (``danks_v4_deploy_v1`` / ``danks_v4_schema_v2`` / ``arch_version=v45``)
- DanKS v3 (``top10_online`` / ``top10_ppo_phase2`` / ``top10_selector_v12_calibrated_tactics1``)
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from guance.infrastructure.model.catalog import ModelCatalog
from guance.ports.model import ActiveSelectionDTO
from guance.infrastructure.model.danks_v3.loader import (
    PAYLOAD_KEYS as DANKS_V3_PAYLOAD_KEYS,
    PHASE2_PAYLOAD_KEYS as DANKS_V3_PHASE2_KEYS,
)
from guance.infrastructure.model.danks_v3.vendor.danks.training import schema as v3_schema
from guance.infrastructure.model.danks_v4.provider import (
    DANKS_V4_ENCODING_VERSION,
    DANKS_V4_PROVIDER,
)
from guance.infrastructure.model.danks_v4.vendor import schema as v4_schema
from guance.infrastructure.model.danks_v5.provider import (
    DANKS_V5_DUAL_NATIVE_S1_CONTRACT,
    DANKS_V5_DUAL_SHARED_BLADE_CONTRACT,
    DANKS_V5_ENCODING_VERSION,
    DANKS_V5_PROVIDER,
    DanksV5Provider,
)
from guance.infrastructure.model.errors import ModelBackendError
from guance.infrastructure.model.manifest import load_bundle
from guance.infrastructure.model.marvel_v2.rules_oracle import verified_rules_files
from guance.infrastructure.model.selection import is_reparse_point

EXIT_CANCELLED = 130
DEFAULT_CATALOG_ROOT = ROOT / "local_data" / "models" / "catalog"
DEFAULT_ACTIVE_MODEL_FILE = ROOT / "local_data" / "models" / "active_model.json"
DEFAULT_MODELS_ROOT = ROOT / "local_data" / "models"
DEFAULT_EMQX_PRESET_FILE = ROOT / "local_data" / "config" / "emqx_preset.json"
DEFAULT_MODEL_HUB_PRESET_FILE = ROOT / "local_data" / "config" / "model_hub.json"
FORBIDDEN_CATALOG_ROOT = (ROOT / "data" / "models" / "catalog").resolve()
DEFAULT_DANKS_RUNS_DIRS = (
    Path(r"D:\project\DanKS\runs"),
    ROOT.parent / "DanKS" / "runs",
    DEFAULT_CATALOG_ROOT,
    ROOT,
)
DEFAULT_DANKS_V4_ROOT_CANDIDATES = (
    Path(r"D:\project\DanKS\versions\v4"),
    ROOT.parent / "DanKS" / "versions" / "v4",
)
_MANIFEST_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
_GENERIC_STEMS = frozenset({
    "best",
    "best_deploy",
    "checkpoint",
    "ckpt",
    "deploy",
    "final",
    "latest",
    "model",
    "weights",
})
_GENERIC_PARENTS = frozenset({
    "",
    "catalog",
    "checkpoints",
    "downloads",
    "models",
    "runs",
    "weights",
})
_DANKS_V4_EXPECTED_CONFIG: tuple[tuple[str, Any], ...] = (
    ("arch_version", "v45"),
    ("state_dim", v4_schema.STATE_DIM),
    ("action_dim", v4_schema.ACTION_DIM),
    ("history_len", v4_schema.HISTORY_LEN),
    ("history_dim", v4_schema.HISTORY_DIM),
    ("use_belief_in_actor", True),
    ("use_card_conv", True),
    ("history_encoder_type", "transformer"),
)


class PackError(RuntimeError):
    """可预期的前置校验、导出或打包失败，带可读诊断信息。"""


@dataclass(frozen=True)
class PtCheckpointInfo:
    path: Path
    sha256: str
    size_bytes: int
    provider: str  # "danks_v4" | "danks_v3"
    family_label: str
    schema_version: str
    arch_version: str
    update_step: int | None = None
    games_collected: int | None = None
    eval_wr: float | None = None
    composite_score: float | None = None


@dataclass(frozen=True)
class BundleIdentity:
    model_id: str
    output_dir: Path
    artifact_name: str
    model_version: str
    training_version: str
    classification: str


@dataclass(frozen=True)
class ExportStepResult:
    bundle_dir: Path
    model_id: str
    artifact_rel: str
    artifact_sha256: str
    artifact_bytes: int
    reused: bool
    report: dict[str, Any] | None = None


@dataclass(frozen=True)
class SmokeStepResult:
    version: str
    frozen_smoke_status: str
    worker_loaded_model_id: str
    worker_provider: str
    worker_runtime: str
    capture_helper_version: str = ""


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _format_mb(size_bytes: int) -> str:
    return f"{size_bytes / 1048576.0:.2f} MB"


def _project_version(root: Path = ROOT) -> str:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return "0.1.0"
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        version = str(data.get("project", {}).get("version") or "").strip()
        return version or "0.1.0"
    except (OSError, ValueError):
        return "0.1.0"


def _default_pt_initial_dir() -> Path:
    for candidate in DEFAULT_DANKS_RUNS_DIRS:
        if candidate.is_dir():
            return candidate
    return ROOT


def _open_file_dialog_pt(initial_dir: Path) -> Path | None:
    """弹出 Windows 原生文件选择框；用户取消返回 None，无法打开 GUI 时抛出异常。"""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except tk.TclError:
            pass
        root.update()
        selected = filedialog.askopenfilename(
            parent=root,
            title="选择要导出并打包的 DanKS 模型权重 (.pt)",
            initialdir=str(initial_dir),
            filetypes=[
                ("PyTorch 模型权重 (*.pt)", "*.pt"),
                ("所有文件 (*.*)", "*.*"),
            ],
        )
    finally:
        try:
            root.destroy()
        except Exception:
            pass
    if not selected:
        return None
    return Path(selected)


def _prompt_pt_path_cli(input_fn: Callable[[str], str] = input) -> Path | None:
    raw = input_fn("请输入 .pt 权重完整路径（可直接将文件拖入终端后回车，直接回车取消）: ")
    cleaned = raw.strip().strip('"').strip("'").strip()
    if not cleaned:
        return None
    return Path(cleaned)


def choose_pt_path(
    *,
    pt_arg: Path | None,
    pt_positional: Path | None,
    no_gui: bool = False,
    gui_picker: Callable[[Path], Path | None] = _open_file_dialog_pt,
    cli_prompter: Callable[[], Path | None] = _prompt_pt_path_cli,
) -> Path | None:
    """确定待打包的 .pt 路径：CLI 参数优先，否则弹窗选择，失败回退终端输入。"""
    if pt_arg is not None and pt_positional is not None:
        if pt_arg.resolve() != pt_positional.resolve():
            raise PackError(
                f"位置参数 ({pt_positional}) 与 --pt ({pt_arg}) 指向了不同的文件，请只保留一个。"
            )
        return pt_arg.resolve()
    chosen = pt_arg if pt_arg is not None else pt_positional
    if chosen is not None:
        return chosen.resolve()

    if not no_gui:
        initial_dir = _default_pt_initial_dir()
        print("正在打开文件选择框，请选择要打包的 .pt 权重文件...")
        try:
            picked = gui_picker(initial_dir)
            return picked.resolve() if picked is not None else None
        except Exception as exc:
            print(f"[提示] 无法打开图形文件选择框（{exc}），已切换为终端路径输入。", file=sys.stderr)

    picked = cli_prompter()
    return picked.resolve() if picked is not None else None


def inspect_pt_checkpoint(pt_path: Path) -> PtCheckpointInfo:
    """严格只读校验 .pt 权重文件，计算 SHA-256 并自动识别 DanKS v4 / v3 家族。"""
    path = Path(pt_path)
    if not path.exists():
        raise PackError(f"找不到指定的权重文件：{path}")
    if path.is_symlink() or is_reparse_point(path):
        raise PackError(f"出于安全限制，拒绝符号链接/重解析点权重路径：{path}")
    if not path.is_file():
        raise PackError(f"所选路径不是普通文件：{path}")
    if path.suffix.lower() != ".pt":
        raise PackError(f"当前脚本仅支持 .pt 权重文件，收到：{path.name}")

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise PackError(f"读取权重文件失败：{path}（{exc}）") from exc
    if not raw_bytes:
        raise PackError(f"权重文件为空（0 字节）：{path}")

    digest = hashlib.sha256(raw_bytes).hexdigest()
    size_bytes = len(raw_bytes)

    try:
        import torch
    except ImportError as exc:
        raise PackError(
            "当前 Python 环境缺少 PyTorch（torch），无法解析和导出 .pt 权重。"
        ) from exc

    payload: Any = None
    try:
        payload = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise PackError(
            f"权重文件无法通过安全模式 (weights_only=True) 加载：{path.name}（{exc}）"
        ) from exc

    try:
        if not isinstance(payload, dict):
            raise PackError(
                f"不支持的权重格式：期望顶层为 dict，实际为 {type(payload).__name__}"
            )

        # 1. DanKS v4 deploy checkpoint detection
        if payload.get("checkpoint_format") == "danks_v4_deploy_v1":
            if payload.get("deploy_only") is not True:
                raise PackError(
                    "该 DanKS v4 权重未标记 deploy_only=True，请先使用部署导出脚本生成 *_deploy.pt。"
                )
            schema_version = str(payload.get("schema_version") or "")
            if schema_version != v4_schema.SCHEMA_VERSION:
                raise PackError(
                    f"不支持的 DanKS v4 schema_version={schema_version!r}。"
                    f"当前 Guance 仅支持 DanKS v45 ({v4_schema.SCHEMA_VERSION!r}) 部署权重或 DanKS v3 权重。"
                )
            cfg = payload.get("config")
            if not isinstance(cfg, dict):
                raise PackError("DanKS v4 部署权重缺少有效的 config 字段。")
            for key, expected in _DANKS_V4_EXPECTED_CONFIG:
                if cfg.get(key) != expected:
                    raise PackError(
                        f"DanKS v4 权重架构不兼容：config.{key}={cfg.get(key)!r}（要求 {expected!r}）。"
                    )
            sd = payload.get("state_dict")
            if not isinstance(sd, dict) or not sd:
                raise PackError("DanKS v4 部署权重缺少有效的 state_dict。")
            forbidden = [k for k in sd if str(k).startswith("oracle_critic.")]
            if forbidden:
                raise PackError(
                    f"DanKS v4 部署权重包含禁止的 oracle_critic 键：{forbidden[:3]}"
                )
            meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            update_step = meta.get("update_step")
            games_collected = meta.get("games_collected")
            eval_wr = meta.get("eval_wr")
            composite = meta.get("composite_score")
            return PtCheckpointInfo(
                path=path.resolve(),
                sha256=digest,
                size_bytes=size_bytes,
                provider=DANKS_V4_PROVIDER,
                family_label="DanKS v4 (v45 / danks_v4_schema_v2)",
                schema_version=schema_version,
                arch_version=str(cfg.get("arch_version") or "v45"),
                update_step=int(update_step) if isinstance(update_step, int) and not isinstance(update_step, bool) else None,
                games_collected=int(games_collected) if isinstance(games_collected, int) and not isinstance(games_collected, bool) else None,
                eval_wr=float(eval_wr) if isinstance(eval_wr, (int, float)) and not isinstance(eval_wr, bool) else None,
                composite_score=float(composite) if isinstance(composite, (int, float)) and not isinstance(composite, bool) else None,
            )

        # 2. DanKS v3 checkpoint detection
        kind = payload.get("kind")
        if kind in {"top10_online", "top10_ppo_phase2"} and "model_state_dict" in payload:
            expected_keys = DANKS_V3_PAYLOAD_KEYS if kind == "top10_online" else DANKS_V3_PHASE2_KEYS
            if set(payload) != expected_keys:
                raise PackError(
                    f"DanKS v3 权重字段集合与冻结契约不一致（kind={kind!r}）。"
                )
            if (
                payload.get("feature_version") != v3_schema.FEATURE_VERSION
                or payload.get("state_dim") != v3_schema.STATE_DIM
                or payload.get("candidate_dim") != v3_schema.CANDIDATE_DIM
                or payload.get("history_length") != v3_schema.HISTORY_LENGTH
                or payload.get("history_event_dim") != v3_schema.HISTORY_EVENT_DIM
            ):
                raise PackError(
                    f"DanKS v3 权重特征维度或版本不兼容：feature_version={payload.get('feature_version')!r}。"
                )
            meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            update = meta.get("update")
            return PtCheckpointInfo(
                path=path.resolve(),
                sha256=digest,
                size_bytes=size_bytes,
                provider="danks_v3",
                family_label=f"DanKS v3 ({kind} / {v3_schema.FEATURE_VERSION})",
                schema_version=str(v3_schema.FEATURE_VERSION),
                arch_version=str(payload.get("model_type") or v3_schema.FEATURE_VERSION),
                update_step=int(update) if isinstance(update, int) and not isinstance(update, bool) else None,
            )

        keys_preview = ", ".join(sorted(str(k) for k in payload.keys())[:10])
        raise PackError(
            f"无法识别的 .pt 权重格式（顶层键：[{keys_preview}]）。"
            "仅支持 DanKS v4 (danks_v4_deploy_v1 / v45) 或 DanKS v3 (top10_online / top10_ppo_phase2) 权重。"
        )
    finally:
        del payload
        gc.collect()


def sanitize_identifier(
    raw: str,
    *,
    fallback: str,
    max_len: int = 96,
    keep_underscore: bool = False,
    lowercase: bool = True,
) -> str:
    """将任意文件名/标识清洗为严格满足 ModelManifest._IDENTIFIER 的安全标识符。"""
    text = str(raw or "").strip()
    if lowercase:
        text = text.lower()
    if keep_underscore:
        cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
        cleaned = re.sub(r"_+", "_", cleaned).strip("_.-")
    else:
        cleaned = re.sub(r"[^A-Za-z0-9.-]+", "-", text)
        cleaned = re.sub(r"-+", "-", cleaned).strip("-._:")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = fallback if not cleaned else f"{fallback}-{cleaned}"
    cleaned = cleaned[:max_len].rstrip("-._:")
    if not cleaned or not _MANIFEST_IDENTIFIER_RE.fullmatch(cleaned):
        return fallback[:max_len]
    return cleaned


def derive_bundle_identity(
    info: PtCheckpointInfo,
    *,
    model_id: str | None = None,
    output_dir: Path | None = None,
    artifact_name: str | None = None,
    model_version: str | None = None,
    training_version: str | None = None,
    classification: str = "experimental",
    catalog_root: Path = DEFAULT_CATALOG_ROOT,
) -> BundleIdentity:
    """根据 .pt 路径与元数据推导合法的目录包 model_id、输出目录和元数据字段。"""
    stem = info.path.stem
    parent_name = info.path.parent.name
    if stem.lower() in _GENERIC_STEMS and parent_name.lower() not in _GENERIC_PARENTS:
        raw_base = f"{parent_name}-{stem}"
    else:
        raw_base = stem

    prefix = "danks-v4-" if info.provider == DANKS_V4_PROVIDER else "danks-v3-"
    fallback_slug = f"{info.provider.replace('_', '-')}-{info.sha256[:8]}"

    if model_id is not None:
        resolved_model_id = model_id.strip()
        if not _MANIFEST_IDENTIFIER_RE.fullmatch(resolved_model_id):
            raise PackError(
                f"--model-id 格式非法：{resolved_model_id!r}（仅允许字母/数字开头及 A-Za-z0-9_.:-，最长 128 字符）。"
            )
    else:
        slug = sanitize_identifier(raw_base, fallback=fallback_slug, max_len=92)
        if not slug.startswith(prefix):
            slug = f"{prefix}{slug}"
        if not slug.endswith("-onnx"):
            slug = f"{slug}-onnx"
        resolved_model_id = sanitize_identifier(slug, fallback=f"{fallback_slug}-onnx", max_len=120)

    resolved_output = (
        Path(output_dir).resolve()
        if output_dir is not None
        else (catalog_root / resolved_model_id).resolve()
    )
    if (
        resolved_output == FORBIDDEN_CATALOG_ROOT
        or resolved_output.is_relative_to(FORBIDDEN_CATALOG_ROOT)
    ):
        raise PackError(
            f"禁止将导出的 ONNX 权重写入受追踪目录 {FORBIDDEN_CATALOG_ROOT}；请使用 local_data/models/catalog/。"
        )

    if artifact_name is not None:
        resolved_artifact = artifact_name.strip()
        if not resolved_artifact.lower().endswith(".onnx") or "/" in resolved_artifact or "\\" in resolved_artifact:
            raise PackError(f"--artifact-name 必须为纯文件名且以 .onnx 结尾，收到：{resolved_artifact!r}")
    else:
        safe_stem = sanitize_identifier(
            stem,
            fallback=f"{info.provider}_{info.sha256[:8]}",
            max_len=64,
            keep_underscore=True,
            lowercase=False,
        )
        resolved_artifact = f"{safe_stem}.onnx"

    if model_version is not None:
        resolved_model_version = model_version.strip()
    elif info.provider == DANKS_V4_PROVIDER:
        resolved_model_version = DANKS_V4_ENCODING_VERSION
    else:
        resolved_model_version = str(v3_schema.FEATURE_VERSION)

    if training_version is not None:
        resolved_training_version = training_version.strip()
    elif info.update_step is not None:
        tag = info.arch_version if info.provider == DANKS_V4_PROVIDER else "v3"
        resolved_training_version = sanitize_identifier(
            f"{tag}-u{info.update_step}",
            fallback=f"{info.provider}-u{info.update_step}",
            max_len=64,
        )
    else:
        resolved_training_version = sanitize_identifier(
            raw_base,
            fallback=f"{info.provider}-{info.sha256[:8]}",
            max_len=64,
        )

    for field_name, field_val in (
        ("model_version", resolved_model_version),
        ("training_version", resolved_training_version),
    ):
        if not _MANIFEST_IDENTIFIER_RE.fullmatch(field_val):
            raise PackError(f"--{field_name.replace('_', '-')} 格式非法：{field_val!r}")

    return BundleIdentity(
        model_id=resolved_model_id,
        output_dir=resolved_output,
        artifact_name=resolved_artifact,
        model_version=resolved_model_version,
        training_version=resolved_training_version,
        classification=classification,
    )


def verify_reusable_onnx_bundle(
    bundle_dir: Path,
    *,
    expected_provider: str,
    expected_pt_sha256: str,
) -> ExportStepResult | None:
    """严格检验现有 ONNX 模型包是否完整且源自同一份 .pt (source_pt_sha256 一致)。"""
    resolved = Path(bundle_dir).resolve()
    manifest_path = resolved / "manifest.json"
    sums_path = resolved / "SHA256SUMS"
    if not resolved.is_dir() or not manifest_path.is_file() or not sums_path.is_file():
        return None
    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            raw_manifest.get("provider") != expected_provider
            or raw_manifest.get("runtime") != "onnx"
            or raw_manifest.get("backend") != "onnx"
        ):
            return None
        bundle = load_bundle(resolved)
        if expected_provider == DANKS_V5_PROVIDER:
            from guance.infrastructure.model.danks_v5.onnx_runtime import load_onnx_v5_model

            loaded = load_onnx_v5_model(
                bundle.artifact_path,
                expected_sha256=bundle.manifest.artifact_sha256,
            )
            meta_map = dict(loaded.metadata)
        elif expected_provider == DANKS_V4_PROVIDER:
            from guance.infrastructure.model.danks_v4.onnx_runtime import load_onnx_v4_model

            loaded = load_onnx_v4_model(
                bundle.artifact_path,
                expected_sha256=bundle.manifest.artifact_sha256,
            )
            meta_map = dict(loaded.metadata)
        else:
            from guance.infrastructure.model.danks_v3.onnx_runtime import load_onnx_model

            _loaded, _sha, meta_map = load_onnx_model(
                bundle.artifact_path,
                expected_sha256=bundle.manifest.artifact_sha256,
            )
        if meta_map.get("source_pt_sha256") != expected_pt_sha256:
            return None
        return ExportStepResult(
            bundle_dir=resolved,
            model_id=str(bundle.manifest.model_id or resolved.name),
            artifact_rel=str(bundle.manifest.artifact),
            artifact_sha256=str(bundle.manifest.artifact_sha256),
            artifact_bytes=int(bundle.manifest.artifact_bytes or bundle.artifact_path.stat().st_size),
            reused=True,
            report=None,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError, ModelBackendError):
        return None


def inspect_onnx_bundle(bundle_path: Path) -> tuple[ExportStepResult, str, str]:
    """校验已有 Schema v2 ONNX 模型包目录（或 manifest.json），无需 PyTorch。"""
    raw_path = Path(bundle_path)
    if not raw_path.exists():
        raise PackError(f"找不到指定的 ONNX 模型包：{raw_path}")
    if raw_path.is_symlink() or is_reparse_point(raw_path):
        raise PackError(f"出于安全限制，拒绝符号链接/重解析点模型目录：{raw_path}")
    if raw_path.is_file() and raw_path.name.lower() == "manifest.json":
        bundle_dir = raw_path.parent.resolve()
    elif raw_path.is_dir():
        bundle_dir = raw_path.resolve()
    else:
        raise PackError(f"--onnx-bundle 必须是模型包目录或 manifest.json：{raw_path}")

    manifest_path = bundle_dir / "manifest.json"
    sums_path = bundle_dir / "SHA256SUMS"
    if not manifest_path.is_file() or not sums_path.is_file():
        raise PackError(f"模型包缺少 manifest.json 或 SHA256SUMS：{bundle_dir}")

    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PackError(f"模型包 manifest.json 解析失败：{bundle_dir}（{exc}）") from exc

    provider = str(raw_manifest.get("provider") or "").strip()
    runtime = str(raw_manifest.get("runtime") or "").strip().lower()
    backend = str(raw_manifest.get("backend") or "").strip().lower()
    if runtime != "onnx" or backend != "onnx":
        raise PackError(
            f"模型包 {bundle_dir.name} 不是 ONNX 包（runtime={runtime!r}, backend={backend!r}）。"
            "若要从 .pt 权重导出并打包，请使用 scripts/pack_pt_release.bat 或传入 --pt <路径>。"
        )
    if provider not in {DANKS_V5_PROVIDER, DANKS_V4_PROVIDER, "danks_v3"}:
        raise PackError(
            f"不支持的 ONNX 模型提供方：{provider!r}（仅支持 danks_v5 / danks_v4 / danks_v3）。"
        )

    try:
        bundle = load_bundle(bundle_dir)
    except Exception as exc:
        raise PackError(f"ONNX 模型包完整性校验失败：{bundle_dir}（{exc}）") from exc

    try:
        if provider == DANKS_V5_PROVIDER:
            if bundle.manifest.runtime_contract in {
                DANKS_V5_DUAL_SHARED_BLADE_CONTRACT,
                DANKS_V5_DUAL_NATIVE_S1_CONTRACT,
            }:
                advisor = DanksV5Provider().create(bundle, requested_device="cpu")
                try:
                    advisor.load()
                finally:
                    advisor.close()
                if bundle.manifest.runtime_contract == DANKS_V5_DUAL_NATIVE_S1_CONTRACT:
                    family_label = (
                        f"DanKS v5 Dual-Native S1 ONNX ({bundle.manifest.model_version or DANKS_V5_ENCODING_VERSION})"
                    )
                else:
                    family_label = (
                        f"DanKS v5 Dual-Shared Blade ONNX ({bundle.manifest.model_version or DANKS_V5_ENCODING_VERSION})"
                    )
            else:
                from guance.infrastructure.model.danks_v5.onnx_runtime import load_onnx_v5_model

                load_onnx_v5_model(
                    bundle.artifact_path,
                    expected_sha256=bundle.manifest.artifact_sha256,
                )
                family_label = f"DanKS v5 ONNX ({bundle.manifest.model_version or DANKS_V5_ENCODING_VERSION})"
        elif provider == DANKS_V4_PROVIDER:
            from guance.infrastructure.model.danks_v4.onnx_runtime import load_onnx_v4_model

            load_onnx_v4_model(
                bundle.artifact_path,
                expected_sha256=bundle.manifest.artifact_sha256,
            )
            family_label = f"DanKS v4 ONNX ({bundle.manifest.model_version or DANKS_V4_ENCODING_VERSION})"
        else:
            from guance.infrastructure.model.danks_v3.onnx_runtime import load_onnx_model

            load_onnx_model(
                bundle.artifact_path,
                expected_sha256=bundle.manifest.artifact_sha256,
            )
            family_label = f"DanKS v3 ONNX ({bundle.manifest.model_version or v3_schema.FEATURE_VERSION})"
    except Exception as exc:
        raise PackError(f"ONNX 权重运行时加载校验失败：{bundle.artifact_path.name}（{exc}）") from exc

    result = ExportStepResult(
        bundle_dir=bundle_dir,
        model_id=str(bundle.manifest.model_id or bundle_dir.name),
        artifact_rel=str(bundle.manifest.artifact),
        artifact_sha256=str(bundle.manifest.artifact_sha256),
        artifact_bytes=int(bundle.manifest.artifact_bytes or bundle.artifact_path.stat().st_size),
        reused=True,
        report=None,
    )
    return result, provider, family_label


def resolve_active_onnx_bundle(
    *,
    catalog_dir: Path = DEFAULT_CATALOG_ROOT,
    active_file: Path = DEFAULT_ACTIVE_MODEL_FILE,
    models_root: Path = DEFAULT_MODELS_ROOT,
) -> tuple[ExportStepResult, str, str]:
    """读取 local_data/models/active_model.json 当前激活的 ONNX 模型包并严格校验。"""
    if not active_file.is_file():
        raise PackError(
            f"未找到本地激活模型配置：{active_file}。"
            "请先在设置中激活一个 ONNX 模型，或使用 --onnx-bundle / --pt 显式指定模型。"
        )
    catalog = ModelCatalog(catalog_dir, active_file, root=models_root)
    try:
        active = catalog.load_active()
    except Exception as exc:
        raise PackError(f"读取本地激活模型失败：{active_file}（{exc}）") from exc
    if active is None:
        raise PackError(
            "当前未激活任何模型。请先在设置中激活一个 ONNX 模型，或使用 --onnx-bundle / --pt 指定模型。"
        )
    if active.kind == "catalog":
        try:
            bundle_dir = catalog.resolve_bundle(active.model_id, active.bundle)
        except Exception as exc:
            raise PackError(
                f"当前激活模型 {active.model_id!r} ({active.bundle!r}) 无法定位：{exc}"
            ) from exc
    else:
        bundle_dir = Path(active.path)
    return inspect_onnx_bundle(bundle_dir)


ARCHIVE_LEVELS = ("fast", "balanced", "ultra")


def _find_7z_cli() -> str | None:
    found = shutil.which("7z") or shutil.which("7za")
    if found:
        return found
    for candidate in (
        Path(r"C:\Program Files\7-Zip\7z.exe"),
        Path(r"C:\Program Files (x86)\7-Zip\7z.exe"),
    ):
        if candidate.is_file():
            return str(candidate)
    if os.name == "nt":
        try:
            import winreg
        except ImportError:
            return None
        for hive, subkey in (
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\7-Zip"),
            (winreg.HKEY_CURRENT_USER, r"SOFTWARE\7-Zip"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\7-Zip"),
        ):
            try:
                with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ) as key:
                    for value_name in ("Path64", "Path"):
                        try:
                            raw_dir, _ = winreg.QueryValueEx(key, value_name)
                        except OSError:
                            continue
                        if isinstance(raw_dir, str) and raw_dir.strip():
                            candidate = Path(raw_dir.strip()) / "7z.exe"
                            if candidate.is_file():
                                return str(candidate)
            except OSError:
                continue
    return None


def _find_go_cli() -> str | None:
    found = shutil.which("go")
    if found:
        return found
    default_win = Path(r"C:\Program Files\Go\bin\go.exe")
    return str(default_win) if default_win.is_file() else None


def check_build_prerequisites(
    *,
    dist_archive: str,
    capture_backend: str,
    exclude_capture_runtime: bool,
    root: Path = ROOT,
    find_spec: Callable[[str], Any] = importlib.util.find_spec,
) -> None:
    """在执行耗时打包前快速校验本机构建依赖，缺失时立即给出中文安装指引。"""
    missing: list[str] = []
    if find_spec("PyInstaller") is None:
        missing.append("PyInstaller（安装：pip install pyinstaller）")
    if find_spec("onnxruntime") is None:
        missing.append("onnxruntime（安装：pip install onnxruntime）")
    if dist_archive == "7z" and _find_7z_cli() is None and find_spec("py7zr") is None:
        missing.append("7z.exe 或 py7zr（安装：pip install py7zr，或改用 --dist-archive zip）")
    if not exclude_capture_runtime and capture_backend == "go":
        prebuilt = root / "runtime" / "capture" / "guance-capture.exe"
        if not prebuilt.is_file() and _find_go_cli() is None:
            missing.append(
                "Go 工具链或预编译 runtime/capture/guance-capture.exe（安装 Go，或改用 --capture-backend mitmproxy）"
            )
    if missing:
        raise PackError("本机缺少打包前置依赖，已中止：\n  - " + "\n  - ".join(missing))


def find_reusable_onnx_bundle(
    *,
    target_output_dir: Path,
    expected_provider: str,
    expected_pt_sha256: str,
    allow_catalog_scan: bool,
    catalog_root: Path = DEFAULT_CATALOG_ROOT,
) -> ExportStepResult | None:
    """优先检查目标目录；若未显式指定 model_id/output_dir，也检查目录中已有同源 ONNX 包。"""
    direct = verify_reusable_onnx_bundle(
        target_output_dir,
        expected_provider=expected_provider,
        expected_pt_sha256=expected_pt_sha256,
    )
    if direct is not None:
        return direct
    if not allow_catalog_scan or not catalog_root.is_dir():
        return None
    candidates = sorted(
        (path for path in catalog_root.iterdir() if path.is_dir() and path.resolve() != target_output_dir.resolve()),
        key=lambda p: p.stat().st_mtime_ns,
        reverse=True,
    )
    for candidate in candidates:
        manifest_path = candidate / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if raw.get("provider") != expected_provider or raw.get("runtime") != "onnx":
            continue
        matched = verify_reusable_onnx_bundle(
            candidate,
            expected_provider=expected_provider,
            expected_pt_sha256=expected_pt_sha256,
        )
        if matched is not None:
            return matched
    return None


def discover_danks_v4_root(explicit: Path | None = None, *, root: Path = ROOT) -> Path:
    """定位用于离线导出 DanKS v4 ONNX 的上游 DanKS_v4 源码目录。"""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_val = os.environ.get("GUANCE_DANKS_V4_ROOT", "").strip()
    if env_val:
        candidates.append(Path(env_val))
    candidates.extend(DEFAULT_DANKS_V4_ROOT_CANDIDATES)
    candidates.append(root.parent / "DanKS" / "versions" / "v4")

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / "DanKS_v4" / "model" / "network.py").is_file():
            return resolved

    if explicit is not None:
        raise PackError(
            f"指定的 --danks-v4-root 缺少 DanKS_v4/model/network.py：{Path(explicit).resolve()}"
        )
    raise PackError(
        "未找到用于离线导出 DanKS v4 权重的源码目录（DanKS_v4/model/network.py）。"
        "请通过 --danks-v4-root 或环境变量 GUANCE_DANKS_V4_ROOT 指定路径。"
    )


def _paths_overlap(a: Path, b: Path) -> bool:
    ra = a.resolve()
    rb = b.resolve()
    return ra == rb or ra.is_relative_to(rb) or rb.is_relative_to(ra)


def discover_rules_source(
    explicit: Path | None = None,
    *,
    root: Path = ROOT,
    dist_dir: Path | None = None,
    work_dir: Path | None = None,
) -> Path:
    """自动发现并通过哈希校验的 GD-RULES 目录，自动避开与 dist/work 重叠的路径。"""
    eff_dist = (dist_dir if dist_dir is not None else root / "release").resolve()
    eff_work = (work_dir if work_dir is not None else root / "build" / "pyinstaller").resolve()

    if explicit is not None:
        resolved = Path(explicit).resolve()
        try:
            verified_rules_files(resolved)
        except Exception as exc:
            raise PackError(f"指定的 --danks-rules-source 校验失败：{resolved}（{exc}）") from exc
        if _paths_overlap(resolved, eff_dist) or _paths_overlap(resolved, eff_work):
            raise PackError(
                f"指定的 --danks-rules-source ({resolved}) 与构建输出/工作目录重叠，请使用独立目录。"
            )
        return resolved

    candidates: list[Path] = []
    env_source = os.environ.get("GUANCE_MARVEL_V2_SOURCE", "").strip()
    if env_source:
        candidates.append(Path(env_source))
    candidates.append(root / "build" / "acceptance" / "windows-live-exe-20261122" / "rules-source")
    acceptance_dir = root / "build" / "acceptance"
    if acceptance_dir.is_dir():
        found_acceptance = sorted(
            (p for p in acceptance_dir.glob("*/rules-source") if p.is_dir()),
            key=lambda p: p.stat().st_mtime_ns,
            reverse=True,
        )
        candidates.extend(found_acceptance)
    candidates.append(root / "release" / "Guance" / "_internal" / "danks_runtime" / "rules")

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        if _paths_overlap(resolved, eff_dist) or _paths_overlap(resolved, eff_work):
            continue
        try:
            verified_rules_files(resolved)
        except Exception:
            continue
        return resolved

    raise PackError(
        "未自动找到通过校验的 DanKS 规则目录 (rules-source)。"
        "请通过 --danks-rules-source <目录> 或环境变量 GUANCE_MARVEL_V2_SOURCE 指定。"
    )


def build_export_command(
    *,
    info: PtCheckpointInfo,
    identity: BundleIdentity,
    overwrite: bool,
    danks_v4_root: Path | None = None,
    no_fixtures: bool = False,
    root: Path = ROOT,
    python_exe: str = sys.executable,
) -> list[str]:
    """构造对应的离线 ONNX 导出子进程命令。"""
    if info.provider == DANKS_V4_PROVIDER:
        if danks_v4_root is None:
            raise PackError("导出 DanKS v4 权重必须提供 danks_v4_root。")
        cmd = [
            python_exe,
            "-B",
            str(root / "scripts" / "export_danks_v4_onnx.py"),
            "--pt",
            str(info.path),
            "--expected-sha256",
            info.sha256,
            "--model-id",
            identity.model_id,
            "--output-dir",
            str(identity.output_dir),
            "--artifact-name",
            identity.artifact_name,
            "--model-version",
            identity.model_version,
            "--training-version",
            identity.training_version,
            "--classification",
            identity.classification,
            "--danks-v4-root",
            str(danks_v4_root),
        ]
    else:
        cmd = [
            python_exe,
            "-B",
            str(root / "scripts" / "export_danks_onnx.py"),
            "--pt",
            str(info.path),
            "--expected-sha256",
            info.sha256,
            "--model-id",
            identity.model_id,
            "--output-dir",
            str(identity.output_dir),
            "--artifact-name",
            identity.artifact_name,
            "--model-version",
            identity.model_version,
            "--training-version",
            identity.training_version,
            "--classification",
            identity.classification,
        ]
    if no_fixtures:
        cmd.append("--no-fixtures")
    if overwrite:
        cmd.append("--overwrite")
    return cmd


def _parse_trailing_json(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for idx in range(len(stripped) - 1, -1, -1):
        if stripped[idx] == "{":
            try:
                parsed, end = decoder.raw_decode(stripped[idx:])
                if isinstance(parsed, dict) and not stripped[idx + end :].strip():
                    return parsed
            except json.JSONDecodeError:
                continue
    return None


def run_export_step(
    *,
    info: PtCheckpointInfo,
    identity: BundleIdentity,
    overwrite: bool,
    danks_v4_root: Path | None,
    no_fixtures: bool,
    root: Path = ROOT,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> ExportStepResult:
    """运行离线 ONNX 导出脚本并校验导出的 Schema v2 模型包。"""
    cmd = build_export_command(
        info=info,
        identity=identity,
        overwrite=overwrite,
        danks_v4_root=danks_v4_root,
        no_fixtures=no_fixtures,
        root=root,
    )
    proc = runner(
        cmd,
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        tail = detail[-1500:] if len(detail) > 1500 else detail
        raise PackError(f"ONNX 导出失败（exit={proc.returncode}）：\n{tail}")

    report = _parse_trailing_json(proc.stdout or "")
    bundle = load_bundle(identity.output_dir)
    return ExportStepResult(
        bundle_dir=identity.output_dir.resolve(),
        model_id=str(bundle.manifest.model_id or identity.model_id),
        artifact_rel=str(bundle.manifest.artifact),
        artifact_sha256=str(bundle.manifest.artifact_sha256),
        artifact_bytes=int(bundle.manifest.artifact_bytes or bundle.artifact_path.stat().st_size),
        reused=False,
        report=report,
    )


def activate_local_bundle(
    bundle_dir: Path,
    *,
    catalog_dir: Path = DEFAULT_CATALOG_ROOT,
    active_file: Path = DEFAULT_ACTIVE_MODEL_FILE,
    models_root: Path = DEFAULT_MODELS_ROOT,
) -> bool:
    """当导出的模型包位于 local_data/models/catalog/ 下时，通过官方事务提交激活。"""
    resolved_bundle = bundle_dir.resolve()
    resolved_catalog = catalog_dir.resolve()
    if not resolved_bundle.is_relative_to(resolved_catalog):
        return False
    catalog = ModelCatalog(resolved_catalog, active_file, root=models_root)
    scan = catalog.scan()
    matched = [entry for entry in scan.entries if entry.source.resolve() == resolved_bundle]
    if not matched:
        raise PackError(f"模型目录扫描未发现已导出的模型包：{resolved_bundle}")
    entry = matched[0]
    selection = ActiveSelectionDTO(
        kind="catalog",
        model_id=entry.model_id,
        bundle=entry.directory,
        selected_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )
    snapshot = catalog.stage_active(selection)
    try:
        catalog.commit_active()
    except Exception:
        catalog.restore_active(snapshot)
        raise
    return True


def default_archive_path(
    *,
    dist_dir: Path,
    model_id: str,
    archive_fmt: str,
    root: Path = ROOT,
    build_timestamp: str | None = None,
) -> Path | None:
    if archive_fmt == "none":
        return None
    version = _project_version(root)
    safe_id = sanitize_identifier(model_id, fallback="danks-onnx", max_len=80)
    now_local = datetime.now()
    if build_timestamp is None:
        date_tag = now_local.strftime("%Y%m%d")
        time_tag = now_local.strftime("%H%M")
        stamp = time_tag if safe_id.endswith(f"-{date_tag}") else f"{date_tag}-{time_tag}"
    else:
        stamp = sanitize_identifier(build_timestamp, fallback=now_local.strftime("%Y%m%d-%H%M"), max_len=24)
    return (dist_dir / f"Guance-{version}-{safe_id}-{stamp}-win64.{archive_fmt}").resolve()


def build_release_command(
    *,
    bundle_dir: Path | None,
    model_id: str,
    extra_catalog_bundles: Sequence[Path] = (),
    no_bundled_models: bool = False,
    rules_source: Path | None = None,
    native_dir: Path | None = None,
    exclude_capture_runtime: bool = False,
    capture_backend: str = "go",
    include_legacy_model: bool = False,
    dist_archive: str = "7z",
    archive_level: str = "balanced",
    dist_output: Path | None = None,
    dist_dir: Path | None = None,
    work_dir: Path | None = None,
    clean: bool = False,
    emqx_preset: Path | None = None,
    model_hub_preset: Path | None = None,
    root: Path = ROOT,
    python_exe: str = sys.executable,
) -> tuple[list[str], Path, Path | None]:
    """构造 scripts/build_release.py 完整参数并返回 (cmd, effective_dist, archive_path)。"""
    if archive_level not in ARCHIVE_LEVELS:
        raise PackError(f"不支持的压缩级别：{archive_level!r}（可选：{', '.join(ARCHIVE_LEVELS)}）")
    eff_dist = (dist_dir if dist_dir is not None else root / "release").resolve()
    cmd = [
        python_exe,
        "-B",
        str(root / "scripts" / "build_release.py"),
        "--profile",
        "danks-onnx",
    ]
    if no_bundled_models:
        if extra_catalog_bundles:
            raise PackError("--no-bundled-models 瘦包模式不能同时指定 --extra-catalog-bundle。")
        cmd.append("--no-bundled-models")
    else:
        if bundle_dir is None:
            raise PackError("非瘦包模式必须提供已校验的 ONNX 模型目录。")
        cmd.extend(["--catalog-bundle", str(bundle_dir.resolve())])
        seen_bundles = {bundle_dir.resolve()}
        for extra in extra_catalog_bundles:
            resolved_extra = Path(extra).resolve()
            if resolved_extra in seen_bundles:
                continue
            if not resolved_extra.is_dir():
                raise PackError(f"附加模型目录不存在：{resolved_extra}")
            seen_bundles.add(resolved_extra)
            cmd.extend(["--catalog-bundle", str(resolved_extra)])

    if not include_legacy_model:
        cmd.append("--exclude-legacy-model")

    if exclude_capture_runtime:
        cmd.append("--exclude-capture-runtime")
    else:
        cmd.extend(["--capture-backend", capture_backend])
        if rules_source is None:
            raise PackError("包含抓包运行时打包 danks-onnx 时必须提供已校验的 rules-source。")
        cmd.extend(["--danks-rules-source", str(rules_source.resolve())])

    if native_dir is not None:
        cmd.extend(["--danks-native-dir", str(Path(native_dir).resolve())])
    if dist_dir is not None:
        cmd.extend(["--dist-dir", str(eff_dist)])
    if work_dir is not None:
        cmd.extend(["--work-dir", str(Path(work_dir).resolve())])
    if clean:
        cmd.append("--clean")
    if emqx_preset is not None:
        cmd.extend(["--emqx-preset", str(Path(emqx_preset).resolve())])
    if model_hub_preset is not None:
        cmd.extend(["--model-hub-preset", str(Path(model_hub_preset).resolve())])

    cmd.extend(["--dist-archive", dist_archive, "--archive-level", archive_level])
    archive_path: Path | None = None
    if dist_archive != "none":
        archive_path = (
            Path(dist_output).resolve()
            if dist_output is not None
            else default_archive_path(
                dist_dir=eff_dist,
                model_id=model_id,
                archive_fmt=dist_archive,
                root=root,
            )
        )
        if archive_path is not None:
            cmd.extend(["--dist-output", str(archive_path)])
    return cmd, eff_dist, archive_path


def run_frozen_smoke_checks(
    *,
    package_dir: Path,
    packaged_bundle_name: str,
    expected_model_id: str,
    expected_provider: str,
    no_bundled_models: bool = False,
    capture_runtime: bool = False,
    capture_backend: str = "go",
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> SmokeStepResult:
    """对新打包的 Guance.exe 执行 --version、--frozen-smoke、抓包助手与 --model-worker 冷加载探针。"""
    exe_path = package_dir / "Guance.exe"
    if not exe_path.is_file():
        raise PackError(f"打包输出缺少 Guance.exe：{exe_path}")
    packaged_bundle = package_dir / "_internal" / "data" / "models" / "catalog" / packaged_bundle_name
    if no_bundled_models:
        stray_onnx = [p for p in package_dir.rglob("*.onnx") if p.is_file()]
        if stray_onnx:
            raise PackError(f"瘦包模式意外包含 .onnx 权重文件：{[str(p) for p in stray_onnx[:3]]}")
    elif not packaged_bundle.is_dir():
        raise PackError(f"打包输出缺少模型目录：{packaged_bundle}")
    had_local_data = (package_dir / "local_data").exists()

    with tempfile.TemporaryDirectory(prefix="guance-pack-smoke-") as tmp_str:
        tmp_dir = Path(tmp_str)
        isolated_data = str(tmp_dir / "app_data")
        env = dict(os.environ)
        env["GUANCE_DATA_DIR"] = isolated_data
        env["GUANCE_APP_DIR"] = isolated_data
        env["QT_QPA_PLATFORM"] = "offscreen"
        env["PYTHONUTF8"] = "1"
        for key in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(key, None)

        # 1. --version
        ver_proc = runner(
            [str(exe_path), "--version"],
            cwd=package_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if ver_proc.returncode != 0 or not (ver_proc.stdout or "").strip():
            raise PackError(
                f"冻结 Guance.exe --version 自检失败（exit={ver_proc.returncode}）："
                f"{(ver_proc.stderr or ver_proc.stdout or '').strip()}"
            )
        version = ver_proc.stdout.strip().splitlines()[-1].strip()

        # 2. --frozen-smoke
        smoke_report = tmp_dir / "frozen_smoke.json"
        smoke_proc = runner(
            [
                str(exe_path),
                "--frozen-smoke",
                "--smoke-theme",
                "dark",
                "--smoke-state",
                "demo",
                "--smoke-report",
                str(smoke_report),
            ],
            cwd=package_dir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        if smoke_proc.returncode != 0:
            raise PackError(
                f"冻结 Guance.exe --frozen-smoke 自检失败（exit={smoke_proc.returncode}）："
                f"{(smoke_proc.stderr or smoke_proc.stdout or '').strip()[-800:]}"
            )
        smoke_status = "passed"
        if smoke_report.is_file():
            try:
                report_data = json.loads(smoke_report.read_text(encoding="utf-8"))
                smoke_status = str(report_data.get("status") or "passed")
                if smoke_status != "passed":
                    raise PackError(f"冻结 --frozen-smoke 报告状态异常：{smoke_status}")
                if not no_bundled_models:
                    catalog_seed = report_data.get("catalog_seed")
                    if isinstance(catalog_seed, dict):
                        seeded_bundles = list(catalog_seed.get("seeded") or [])
                        skipped_bundles = dict(catalog_seed.get("skipped") or {})
                        if packaged_bundle_name not in seeded_bundles:
                            raise PackError(
                                f"冻结 --frozen-smoke 未能释放内置模型包 {packaged_bundle_name} 到运行目录！"
                                f"（seeded={seeded_bundles}, skipped={skipped_bundles}）"
                            )
                        seeded_manifest = (
                            Path(isolated_data) / "models" / "catalog" / packaged_bundle_name / "manifest.json"
                        )
                        if not seeded_manifest.is_file():
                            raise PackError(
                                f"冻结 --frozen-smoke 声称已释放 {packaged_bundle_name}，但缺少文件：{seeded_manifest}"
                            )
            except json.JSONDecodeError as exc:
                raise PackError(f"冻结 --frozen-smoke 报告 JSON 损坏：{exc}") from exc

        # 3. --model-worker cold load probe on packaged ONNX bundle (skipped in thin mode)
        if no_bundled_models:
            actual_model_id = "remote-thin"
            actual_provider = "remote_hub"
            actual_runtime = "onnx"
        else:
            worker_proc = runner(
                [
                    str(exe_path),
                    "--model-worker",
                    "--model-bundle",
                    str(packaged_bundle),
                    "--threads",
                    "2",
                    "--device",
                    "cpu",
                ],
                cwd=package_dir,
                env=env,
                input="",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                check=False,
            )
            if worker_proc.returncode != 0:
                raise PackError(
                    f"冻结 Guance.exe --model-worker 加载模型失败（exit={worker_proc.returncode}）："
                    f"{(worker_proc.stdout or worker_proc.stderr or '').strip()[-800:]}"
                )
            loaded_meta: dict[str, Any] | None = None
            for line in (worker_proc.stdout or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == "loaded" and isinstance(msg.get("metadata"), dict):
                    loaded_meta = msg["metadata"]
                    break
            if loaded_meta is None:
                raise PackError(
                    f"冻结 --model-worker 未返回 loaded 事件：{(worker_proc.stdout or '').strip()[-500:]}"
                )
            actual_provider = str(loaded_meta.get("provider") or "")
            actual_runtime = str(loaded_meta.get("runtime") or "")
            actual_model_id = str(loaded_meta.get("model_id") or expected_model_id)
            if actual_provider != expected_provider or actual_runtime != "onnx":
                raise PackError(
                    f"冻结 --model-worker 加载元数据不匹配："
                    f"provider={actual_provider!r} (expected {expected_provider!r}), runtime={actual_runtime!r}"
                )

        # 4. Optional capture helper executable probe
        capture_helper_version = ""
        if capture_runtime:
            if capture_backend == "go":
                helper_exe = package_dir / "_internal" / "runtime" / "capture" / "guance-capture.exe"
            else:
                helper_exe = package_dir / "_internal" / "runtime" / "mitmproxy" / "mitmdump.exe"
            if not helper_exe.is_file():
                raise PackError(f"打包输出缺少抓包助手可执行文件：{helper_exe}")
            cap_proc = runner(
                [str(helper_exe), "--version"],
                cwd=package_dir,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )
            if cap_proc.returncode != 0:
                raise PackError(
                    f"冻结抓包助手 {helper_exe.name} --version 自检失败（exit={cap_proc.returncode}）："
                    f"{(cap_proc.stderr or cap_proc.stdout or '').strip()[-400:]}"
                )
            cap_out = (cap_proc.stdout or cap_proc.stderr or "").strip()
            capture_helper_version = cap_out.splitlines()[0].strip() if cap_out else helper_exe.name

        if not had_local_data and (package_dir / "local_data").exists():
            raise PackError(
                f"冻结冒烟自检意外污染了绿色版输出目录（出现 {package_dir / 'local_data'}），已中止。"
            )

        return SmokeStepResult(
            version=version,
            frozen_smoke_status=smoke_status,
            worker_loaded_model_id=actual_model_id,
            worker_provider=actual_provider,
            worker_runtime=actual_runtime,
            capture_helper_version=capture_helper_version,
        )


def _tree_size_and_files(directory: Path) -> tuple[int, int]:
    if not directory.is_dir():
        return 0, 0
    total_bytes = 0
    count = 0
    for path in directory.rglob("*"):
        if path.is_file():
            total_bytes += path.stat().st_size
            count += 1
    return total_bytes, count


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="一键打包独立绿色版 Guance.exe（支持按当前激活/已有 ONNX 模型直接打包，或选 .pt 自动导出 ONNX 后打包）。",
    )
    parser.add_argument(
        "pt_positional",
        nargs="?",
        type=Path,
        default=None,
        help="可选位置参数：.pt 权重路径，或已有 ONNX 模型包目录 / manifest.json（支持直接拖拽到 .bat 图标上）。",
    )
    parser.add_argument(
        "--pt",
        type=Path,
        default=None,
        help="源 .pt 权重路径；省略且未传 --use-active/--onnx-bundle 时自动弹出 Windows 原生文件选择框。",
    )
    parser.add_argument(
        "--use-active",
        action="store_true",
        help="直接按 local_data/models/active_model.json 中当前已激活的 ONNX 模型一键打包（无需 .pt 与 PyTorch）。",
    )
    parser.add_argument(
        "--onnx-bundle",
        type=Path,
        default=None,
        help="直接按已校验的 ONNX 模型包目录（或其 manifest.json）打包，跳过 .pt 导出（无需 PyTorch）。",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="省略 --pt 时不弹出图形文件选择框，改为终端交互输入路径。",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="自定义导出的目录包 model_id（默认按文件名自动生成安全标识）。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"自定义导出 ONNX 模型包目录（默认位于 {DEFAULT_CATALOG_ROOT} 下）。",
    )
    parser.add_argument(
        "--artifact-name",
        type=str,
        default=None,
        help="自定义 weights/ 下的 .onnx 文件名（默认按 .pt 文件名生成）。",
    )
    parser.add_argument("--model-version", type=str, default=None, help="自定义 manifest model_version。")
    parser.add_argument("--training-version", type=str, default=None, help="自定义 manifest training_version。")
    parser.add_argument(
        "--classification",
        choices=("experimental", "evaluation_only"),
        default="experimental",
        help="目录包分类标记（默认 experimental）。",
    )
    parser.add_argument(
        "--danks-v4-root",
        type=Path,
        default=None,
        help="DanKS v4 源码根目录（导出 v4 .pt 时使用，默认自动探测 D:\\project\\DanKS\\versions\\v4）。",
    )
    parser.add_argument(
        "--force-export",
        action="store_true",
        help="即使本地目录已存在同一源 .pt 哈希的已校验 ONNX 包，仍强制重新导出与对拍。",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="当目标导出目录已存在且对应不同 .pt 哈希时报错中止，而非原子替换。",
    )
    parser.add_argument(
        "--no-fixtures",
        action="store_true",
        help="传递给导出脚本，跳过仓库夹具对拍（仅建议调试用，默认执行完整对拍）。",
    )
    parser.add_argument(
        "--no-activate",
        action="store_true",
        help="不将导出的 ONNX 模型激活为 local_data/models/active_model.json 默认模型。",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="仅执行 .pt -> ONNX 导出与本地激活，不运行 PyInstaller 打包。",
    )
    parser.add_argument(
        "--extra-catalog-bundle",
        action="append",
        type=Path,
        default=[],
        help="可选：额外一并打入 Guance.exe 的已校验 ONNX 模型包目录（可重复指定）。",
    )
    parser.add_argument(
        "--danks-rules-source",
        type=Path,
        default=None,
        help="可选：已校验的 GD-RULES 目录（默认自动探测 build/acceptance/.../rules-source）。",
    )
    parser.add_argument(
        "--danks-native-dir",
        type=Path,
        default=None,
        help="可选：B1 原生 .pyd 目录（默认交由 build_release.py 自动探测 runtime/local/danks_native）。",
    )
    parser.add_argument(
        "--capture-backend",
        choices=("go", "mitmproxy"),
        default="go",
        help="抓包运行时后端（默认 go 单文件 guance-capture.exe）。",
    )
    parser.add_argument(
        "--exclude-capture-runtime",
        action="store_true",
        help="构建不含抓包组件的评估版包。",
    )
    parser.add_argument(
        "--include-legacy-model",
        action="store_true",
        help="保留传统 FableDan best.npz（默认排除以减小体积）。",
    )
    parser.add_argument(
        "--dist-archive",
        choices=("7z", "zip", "none"),
        default="7z",
        help="便携分发压缩包格式（默认 7z 多档并行 LZMA2）。",
    )
    parser.add_argument(
        "--archive-level",
        choices=ARCHIVE_LEVELS,
        default="balanced",
        help="7z 压缩级别（fast 极速 / balanced 均衡默认 / ultra 极限压缩）。",
    )
    parser.add_argument(
        "--dist-output",
        type=Path,
        default=None,
        help="自定义压缩包输出路径（默认 <dist>/Guance-<version>-<model_id>-win64.<ext>）。",
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=None,
        help="自定义 PyInstaller dist 目录（遵循 build_release.py 约束，自定义时需在 build/acceptance/ 下）。",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="自定义 PyInstaller work 目录（遵循 build_release.py 约束，自定义时需在 build/acceptance/ 下）。",
    )
    parser.add_argument(
        "--emqx-preset",
        type=Path,
        default=None,
        help="可选：将指定 EMQX 预设文件封装为 0 配置便携预设打入绿色版 config/emqx_preset.json（默认自动检测 local_data/config/emqx_preset.json；绝不提交 Git）。",
    )
    parser.add_argument(
        "--no-emqx-preset",
        action="store_true",
        help="禁用自动检测与内置 local_data/config/emqx_preset.json（打不含双机加密通道的纯单机包）。",
    )
    parser.add_argument(
        "--no-bundled-models",
        action="store_true",
        help="瘦包模式：不把 164MB 模型权重打进 Guance.exe，仅打包运行时，首次启动自动从云端模型源同步。",
    )
    parser.add_argument(
        "--model-hub-preset",
        type=Path,
        default=None,
        help="可选：将指定 model_hub.json 封装为便携加密配置打入绿色版 config/model_hub.json（默认自动检测 local_data/config/model_hub.json；绝不提交 Git）。",
    )
    parser.add_argument(
        "--no-model-hub-preset",
        action="store_true",
        help="禁用自动检测与内置 local_data/config/model_hub.json。",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="打包前清理选定的 dist/work 目录（注意：默认不清理以保留 release/ 历史压缩包）。",
    )
    parser.add_argument(
        "--no-smoke",
        action="store_true",
        help="跳过打包后的 Guance.exe --version / --frozen-smoke / --model-worker 自检。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅执行 .pt 校验与计划预览，不执行导出、激活或打包。",
    )
    parser.add_argument(
        "--open-output",
        action="store_true",
        help="打包完成后在 Windows 资源管理器中打开输出目录。",
    )
    return parser.parse_args(argv)


def _print_banner(mode_label: str = ".pt -> ONNX -> Guance.exe") -> None:
    print("=" * 66)
    print(f"Guance 一键打包工具 ({mode_label})")
    print("=" * 66)


def _is_onnx_bundle_target(path: Path | None) -> bool:
    if path is None:
        return False
    return path.is_dir() or (path.is_file() and path.name.lower() == "manifest.json")


def resolve_emqx_preset(
    explicit: Path | None,
    *,
    disable: bool = False,
    default_path: Path | None = None,
) -> tuple[Path | None, str]:
    """Resolve optional EMQX preset to bundle into release ``config/emqx_preset.json``.

    Returns ``(resolved_path_or_none, mode)`` where ``mode`` is one of
    ``"explicit"``, ``"auto"``, ``"disabled"``, or ``"missing"``.
    """
    if disable and explicit is not None:
        raise PackError("--emqx-preset 与 --no-emqx-preset 互斥，请勿同时指定。")
    if disable:
        return None, "disabled"
    if explicit is not None:
        candidate = Path(explicit).expanduser().resolve()
        if not candidate.is_file():
            raise PackError(f"指定的 EMQX 预设文件不存在：{candidate}")
        return candidate, "explicit"
    fallback = DEFAULT_EMQX_PRESET_FILE if default_path is None else Path(default_path)
    if fallback.is_file():
        return fallback.resolve(), "auto"
    return None, "missing"


def resolve_model_hub_preset(
    explicit: Path | None,
    *,
    disable: bool = False,
    default_path: Path | None = None,
) -> tuple[Path | None, str]:
    """Resolve optional remote model hub config to bundle into ``config/model_hub.json``."""
    if disable and explicit is not None:
        raise PackError("--model-hub-preset 与 --no-model-hub-preset 互斥，请勿同时指定。")
    if disable:
        return None, "disabled"
    if explicit is not None:
        candidate = Path(explicit).expanduser().resolve()
        if not candidate.is_file():
            raise PackError(f"指定的云端模型配置文件不存在：{candidate}")
        return candidate, "explicit"
    fallback = DEFAULT_MODEL_HUB_PRESET_FILE if default_path is None else Path(default_path)
    if fallback.is_file():
        return fallback.resolve(), "auto"
    return None, "missing"


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio_utf8()
    args = _parse_args(argv)
    started = time.perf_counter()

    try:
        direct_onnx_target: Path | None = args.onnx_bundle
        pt_positional: Path | None = args.pt_positional
        if direct_onnx_target is None and args.pt is None and not args.use_active and _is_onnx_bundle_target(pt_positional):
            direct_onnx_target = pt_positional
            pt_positional = None

        mode_flags = sum(
            1
            for active in (
                bool(args.no_bundled_models),
                bool(args.use_active),
                direct_onnx_target is not None,
                args.pt is not None or pt_positional is not None,
            )
            if active
        )
        if mode_flags > 1:
            raise PackError("--no-bundled-models、--use-active、--onnx-bundle 与 --pt/位置参数互斥，请只指定一种模式。")
        if args.export_only and (args.use_active or direct_onnx_target is not None or args.no_bundled_models):
            raise PackError("--export-only 仅适用于 .pt 权重导出模式，不能与 --use-active、--onnx-bundle 或 --no-bundled-models 同时使用。")

        use_thin_mode = bool(args.no_bundled_models)
        use_direct_onnx = bool(args.use_active or direct_onnx_target is not None)
        banner_mode = (
            "Thin Client (No Bundled Models) -> Guance.exe"
            if use_thin_mode
            else ("ONNX -> Guance.exe" if use_direct_onnx else ".pt -> ONNX -> Guance.exe")
        )
        _print_banner(banner_mode)

        info: PtCheckpointInfo | None = None
        identity: BundleIdentity | None = None
        reusable: ExportStepResult | None = None
        danks_v4_root: Path | None = None
        model_provider = ""
        model_family_label = ""
        effective_bundle_dir: Path | None = None
        effective_model_id = "thin-remote"

        if use_thin_mode:
            model_provider = "remote_hub"
            model_family_label = "Thin Client (云端增量同步，不内置模型权重)"
            print("\n[1/3] 瘦包模式：跳过内置 ONNX 模型权重，保留本地 ONNX Runtime 与规则引擎。")
        elif use_direct_onnx:
            if args.use_active:
                print(f"\n[1/4] 读取并校验当前已激活的 ONNX 模型：{DEFAULT_ACTIVE_MODEL_FILE}")
                reusable, model_provider, model_family_label = resolve_active_onnx_bundle()
            else:
                assert direct_onnx_target is not None
                print(f"\n[1/4] 校验指定的 ONNX 模型包：{direct_onnx_target}")
                reusable, model_provider, model_family_label = inspect_onnx_bundle(direct_onnx_target)
            effective_bundle_dir = reusable.bundle_dir
            effective_model_id = reusable.model_id
            print(f"      模型家族：{model_family_label}")
            print(f"      模型包  ：{effective_model_id} -> {effective_bundle_dir}")
            print(f"      ONNX 大小：{_format_mb(reusable.artifact_bytes)} | SHA-256={reusable.artifact_sha256[:16]}...")
        else:
            # Step 1: Select .pt path
            pt_path = choose_pt_path(
                pt_arg=args.pt,
                pt_positional=pt_positional,
                no_gui=bool(args.no_gui),
            )
            if pt_path is None:
                print("已取消选择，未执行任何操作。")
                return EXIT_CANCELLED

            # Step 2: Inspect & validate .pt checkpoint
            print(f"\n[1/5] 校验并识别权重文件：{pt_path}")
            info = inspect_pt_checkpoint(pt_path)
            model_provider = info.provider
            model_family_label = info.family_label
            identity = derive_bundle_identity(
                info,
                model_id=args.model_id,
                output_dir=args.output_dir,
                artifact_name=args.artifact_name,
                model_version=args.model_version,
                training_version=args.training_version,
                classification=args.classification,
            )

            print(f"      模型家族：{info.family_label}")
            print(f"      文件大小：{_format_mb(info.size_bytes)} ({info.size_bytes:,} B)")
            print(f"      SHA-256 ：{info.sha256}")
            if info.update_step is not None or info.eval_wr is not None:
                extras = []
                if info.update_step is not None:
                    extras.append(f"update={info.update_step}")
                if info.games_collected is not None:
                    extras.append(f"games={info.games_collected:,}")
                if info.eval_wr is not None:
                    extras.append(f"eval_wr={info.eval_wr:.3f}")
                if info.composite_score is not None:
                    extras.append(f"composite={info.composite_score:.4f}")
                print(f"      训练指标：{', '.join(extras)}")

            # Check reusable verified ONNX bundle
            if not args.force_export:
                reusable = find_reusable_onnx_bundle(
                    target_output_dir=identity.output_dir,
                    expected_provider=info.provider,
                    expected_pt_sha256=info.sha256,
                    allow_catalog_scan=(args.model_id is None and args.output_dir is None),
                )

            effective_bundle_dir = reusable.bundle_dir if reusable is not None else identity.output_dir
            effective_model_id = reusable.model_id if reusable is not None else identity.model_id

            if reusable is None and info.provider == DANKS_V4_PROVIDER:
                danks_v4_root = discover_danks_v4_root(args.danks_v4_root)

            if reusable is None and identity.output_dir.exists() and args.no_overwrite:
                raise PackError(
                    f"目标目录已存在且对应不同权重：{identity.output_dir}。"
                    "如需覆盖请去掉 --no-overwrite，或通过 --model-id 指定新目录。"
                )

        rules_source: Path | None = None
        build_cmd: list[str] | None = None
        eff_dist: Path | None = None
        archive_path: Path | None = None
        effective_emqx_preset: Path | None = None
        emqx_preset_mode = "disabled"
        effective_model_hub_preset: Path | None = None
        model_hub_preset_mode = "disabled"
        if not args.export_only:
            effective_emqx_preset, emqx_preset_mode = resolve_emqx_preset(
                args.emqx_preset,
                disable=bool(args.no_emqx_preset),
            )
            effective_model_hub_preset, model_hub_preset_mode = resolve_model_hub_preset(
                args.model_hub_preset,
                disable=bool(args.no_model_hub_preset),
            )
            if not args.exclude_capture_runtime:
                rules_source = discover_rules_source(
                    args.danks_rules_source,
                    dist_dir=args.dist_dir,
                    work_dir=args.work_dir,
                )
            build_cmd, eff_dist, archive_path = build_release_command(
                bundle_dir=effective_bundle_dir,
                model_id=effective_model_id,
                extra_catalog_bundles=args.extra_catalog_bundle,
                no_bundled_models=use_thin_mode,
                rules_source=rules_source,
                native_dir=args.danks_native_dir,
                exclude_capture_runtime=bool(args.exclude_capture_runtime),
                capture_backend=args.capture_backend,
                include_legacy_model=bool(args.include_legacy_model),
                dist_archive=args.dist_archive,
                archive_level=args.archive_level,
                dist_output=args.dist_output,
                dist_dir=args.dist_dir,
                work_dir=args.work_dir,
                clean=bool(args.clean),
                emqx_preset=effective_emqx_preset,
                model_hub_preset=effective_model_hub_preset,
            )

        if not use_direct_onnx and not use_thin_mode:
            print(f"      目标目录包：{effective_model_id} -> {effective_bundle_dir}")
            if reusable is not None:
                print("      ONNX 策略 ：检测到同源已校验 ONNX 包，将直接复用（加 --force-export 可强制重导）")
            else:
                assert identity is not None
                print(f"      ONNX 策略 ：全新导出并过 PyTorch vs ONNX 严格对拍门禁（weights/{identity.artifact_name}）")
        if rules_source is not None:
            print(f"      规则目录  ：{rules_source}")
        if not args.export_only:
            if effective_emqx_preset is not None:
                tag = "自动检测本机预设" if emqx_preset_mode == "auto" else "显式指定"
                print(f"      双机预设  ：{tag} -> 封装为绿色版 config/emqx_preset.json（不含 device.json）")
            elif emqx_preset_mode == "disabled":
                print("      双机预设  ：已通过 --no-emqx-preset 跳过（纯单机包）")
            else:
                print("      双机预设  ：[提示] 未检测到 local_data/config/emqx_preset.json，本次绿色包未内置双机通道")
            if effective_model_hub_preset is not None:
                hub_tag = "自动检测本机配置" if model_hub_preset_mode == "auto" else "显式指定"
                print(f"      云端模型源：{hub_tag} -> 封装为绿色版 config/model_hub.json（便携加密）")
            elif model_hub_preset_mode == "disabled":
                print("      云端模型源：已通过 --no-model-hub-preset 跳过")
            elif use_thin_mode:
                print("      云端模型源：[提示] 瘦包模式未检测到 local_data/config/model_hub.json，发布后需放置配置文件才能自动拉取模型")
        if eff_dist is not None:
            print(f"      程序输出  ：{eff_dist / 'Guance' / 'Guance.exe'}")
        if archive_path is not None:
            print(f"      压缩分发包：{archive_path}")

        if args.dry_run:
            plan = {
                "dry_run": True,
                "mode": (
                    "thin_no_bundled_models"
                    if use_thin_mode
                    else ("active_onnx" if args.use_active else ("onnx_bundle" if use_direct_onnx else "pt"))
                ),
                "no_bundled_models": use_thin_mode,
                "pt_info": (
                    {
                        **asdict(info),
                        "path": str(info.path),
                    }
                    if info is not None
                    else None
                ),
                "provider": model_provider,
                "model_id": effective_model_id,
                "bundle_dir": str(effective_bundle_dir) if effective_bundle_dir is not None else None,
                "reusable_onnx": reusable is not None,
                "emqx_preset_mode": emqx_preset_mode,
                "emqx_preset_included": effective_emqx_preset is not None,
                "model_hub_preset_mode": model_hub_preset_mode,
                "model_hub_preset_included": effective_model_hub_preset is not None,
                "export_command": (
                    None
                    if (use_thin_mode or reusable is not None or info is None or identity is None)
                    else build_export_command(
                        info=info,
                        identity=identity,
                        overwrite=not args.no_overwrite,
                        danks_v4_root=danks_v4_root,
                        no_fixtures=bool(args.no_fixtures),
                    )
                ),
                "activate_local": (not use_thin_mode) and (not args.no_activate) and (not args.use_active),
                "archive_level": args.archive_level,
                "build_command": build_cmd,
                "archive_path": str(archive_path) if archive_path is not None else None,
            }
            print("\n[Dry-Run 预览计划]")
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0

        if not args.export_only:
            check_build_prerequisites(
                dist_archive=args.dist_archive,
                capture_backend=args.capture_backend,
                exclude_capture_runtime=bool(args.exclude_capture_runtime),
            )

        # Step 3: Export or reuse verified ONNX bundle
        export_res: ExportStepResult | None = None
        activated = False
        if use_thin_mode:
            pass
        elif use_direct_onnx:
            assert reusable is not None
            export_res = reusable
            activated = False
            if args.use_active or args.no_activate:
                print("\n[2/4] 使用当前已校验 ONNX 模型包，无需重新导出或变更激活状态。")
            else:
                print(f"\n[2/4] 正在激活指定的 ONNX 模型：{export_res.model_id}")
                activated = activate_local_bundle(export_res.bundle_dir)
                if activated:
                    print(f"      已提交激活 -> {DEFAULT_ACTIVE_MODEL_FILE}")
                else:
                    print("      [提示] 模型包不在 local_data/models/catalog/ 下，跳过 active_model.json 写入。")
        else:
            assert info is not None and identity is not None
            if reusable is not None:
                print(f"\n[2/5] 复用已校验 ONNX 模型包：{reusable.bundle_dir}")
                export_res = reusable
            else:
                print("\n[2/5] 正在导出 ONNX 模型并执行严格对拍门禁（预计 15~45 秒）...")
                export_res = run_export_step(
                    info=info,
                    identity=identity,
                    overwrite=not args.no_overwrite,
                    danks_v4_root=danks_v4_root,
                    no_fixtures=bool(args.no_fixtures),
                )
                if export_res.report:
                    top1_m = export_res.report.get("top1_matches")
                    top1_t = export_res.report.get("top1_total")
                    p_cases = export_res.report.get("parity_cases")
                    print(
                        f"      对拍通过：{p_cases} 用例，Top-1 {top1_m}/{top1_t}，"
                        f"ONNX 大小 {_format_mb(export_res.artifact_bytes)}"
                    )
            print(f"      ONNX SHA-256：{export_res.artifact_sha256}")

            # Step 4: Local catalog activation
            activated = False
            if args.no_activate:
                print("\n[3/5] 已跳过本地目录激活（--no-activate）。")
            else:
                print(f"\n[3/5] 正在激活本地默认模型：{export_res.model_id}")
                activated = activate_local_bundle(export_res.bundle_dir)
                if activated:
                    print(f"      已提交激活 -> {DEFAULT_ACTIVE_MODEL_FILE}")
                else:
                    print("      [提示] 导出目录不在 local_data/models/catalog/ 下，跳过 active_model.json 写入。")

            if args.export_only:
                elapsed = time.perf_counter() - started
                print("\n" + "=" * 66)
                print(f"完成（仅导出模式），耗时 {elapsed:.1f}s")
                print(f"ONNX 模型包：{export_res.bundle_dir}")
                print("=" * 66)
                return 0

        # Step 5: Build standalone Guance.exe (+ .7z / .zip)
        assert build_cmd is not None and eff_dist is not None
        build_step_label = "[2/3]" if use_thin_mode else ("[3/4]" if use_direct_onnx else "[4/5]")
        smoke_step_label = "[3/3]" if use_thin_mode else ("[4/4]" if use_direct_onnx else "[5/5]")
        print(f"\n{build_step_label} 正在运行 scripts/build_release.py 构建独立绿色版 Guance.exe...", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        build_proc = subprocess.run(build_cmd, cwd=ROOT, check=False)
        if build_proc.returncode != 0:
            raise PackError(f"build_release.py 打包失败（exit={build_proc.returncode}）。")

        package_dir = eff_dist / "Guance"
        self_test_bat = package_dir / "自检模型与环境.bat"
        if not self_test_bat.is_file():
            from scripts.build_release import _write_self_test_launcher

            _write_self_test_launcher(package_dir)
        dir_bytes, dir_files = _tree_size_and_files(package_dir)

        # Step 6: Post-build frozen smoke & ONNX load probe
        smoke_res: SmokeStepResult | None = None
        if args.no_smoke:
            print(f"\n{smoke_step_label} 已跳过冻结包冒烟自检（--no-smoke）。")
        else:
            print(f"\n{smoke_step_label} 正在对新打包的 Guance.exe 执行冻结冒烟自检...")
            smoke_res = run_frozen_smoke_checks(
                package_dir=package_dir,
                packaged_bundle_name=(export_res.bundle_dir.name if export_res is not None else ""),
                expected_model_id=(export_res.model_id if export_res is not None else "remote-thin"),
                expected_provider=model_provider,
                no_bundled_models=use_thin_mode,
                capture_runtime=not args.exclude_capture_runtime,
                capture_backend=args.capture_backend,
            )
            cap_note = (
                f", capture={smoke_res.capture_helper_version}"
                if smoke_res.capture_helper_version
                else ""
            )
            print(
                f"      自检通过：version={smoke_res.version}, "
                f"frozen_smoke={smoke_res.frozen_smoke_status}, "
                f"worker_loaded={smoke_res.worker_loaded_model_id} "
                f"[{smoke_res.worker_provider}/{smoke_res.worker_runtime}]{cap_note}"
            )

        elapsed = time.perf_counter() - started
        print("\n" + "=" * 66)
        print(f"一键打包全部完成！总耗时：{elapsed:.1f}s")
        print("-" * 66)
        if info is not None:
            print(f"源权重 (.pt)  ：{info.path}")
        print(f"模型家族      ：{model_family_label}")
        if export_res is not None:
            print(f"ONNX 模型包   ：{export_res.bundle_dir} ({'复用/已有' if export_res.reused else '新导出'})")
            print(f"ONNX 大小     ：{_format_mb(export_res.artifact_bytes)} | SHA-256={export_res.artifact_sha256[:16]}...")
            print(f"本地默认激活  ：{'已激活' if activated else '保持不变'}")
        else:
            print("内置模型权重  ：无（瘦包模式，启动自动从云端模型源同步）")
        print(f"绿色版程序    ：{package_dir / 'Guance.exe'}")
        if self_test_bat.is_file():
            print(f"副机双击自检  ：{self_test_bat}")
        print(f"绿色版目录大小：{_format_mb(dir_bytes)} ({dir_files} 个文件)")
        if archive_path is not None and archive_path.is_file():
            arc_bytes = archive_path.stat().st_size
            sha_file = archive_path.with_name(archive_path.name + ".sha256")
            print(f"便携压缩包    ：{archive_path} ({_format_mb(arc_bytes)})")
            if sha_file.is_file():
                print(f"SHA-256 校验  ：{sha_file}")
        print("=" * 66)

        if args.open_output and os.name == "nt":
            try:
                os.startfile(str(eff_dist))  # type: ignore[attr-defined]
            except OSError:
                pass
        return 0
    except KeyboardInterrupt:
        print("\n已由用户中断（Ctrl+C）。", file=sys.stderr)
        return EXIT_CANCELLED
    except PackError as exc:
        print(f"\n[错误] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[未预期错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def _maybe_pause_standalone_console() -> None:
    """仅当通过 Windows 资源管理器双击/拖拽启动独立控制台窗口时暂停，终端调用绝不阻塞。"""
    if os.name != "nt":
        return
    if os.environ.get("GUANCE_PAUSE_IF_STANDALONE_CONSOLE") != "1":
        return
    if os.environ.get("GUANCE_NO_PAUSE") == "1":
        return
    if not (
        sys.stdin is not None
        and sys.stdout is not None
        and sys.stdin.isatty()
        and sys.stdout.isatty()
    ):
        return
    try:
        import ctypes

        buf = (ctypes.c_uint * 16)()
        count = int(ctypes.windll.kernel32.GetConsoleProcessList(buf, 16))
        if 0 < count <= 2:
            input("\n按回车键关闭窗口...")
    except Exception:
        pass


if __name__ == "__main__":
    _code = main()
    _maybe_pause_standalone_console()
    raise SystemExit(_code)
