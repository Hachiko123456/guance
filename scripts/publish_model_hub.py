"""Publish verified Guance catalog model bundles to a remote Model Hub repository.

Supports:
1. **Save local DPAPI-encrypted publisher auth once (outside Git & release tree)**:
     python -B scripts/publish_model_hub.py --save-publisher-auth --modelscope <owner/repo>
   - Stores upload token encrypted with Windows DPAPI (bound to current Windows user
     and PC) under ``%LOCALAPPDATA%\\Guance\\publisher\\modelscope.json`` (never inside
     the repo or ``release/Guance``). Prompts invisibly via ``getpass`` if ``--token``
     is omitted so the token does not enter PowerShell history.

2. **One-click ModelScope publish (zero manual git/LFS or token copy-paste)**:
     python -B scripts/publish_model_hub.py --publish-modelscope --use-active
     python -B scripts/publish_model_hub.py --publish-modelscope <owner/repo> --use-active [--token <upload_token>]
   - Automatically resolves the active local ONNX bundle (or explicit ``--bundle``),
     validates manifest/SHA256SUMS, clones/updates an untracked local LFS cache repo
     with ``GIT_LFS_SKIP_SMUDGE=1`` (never re-downloading old weights), ensures
     ``*.onnx`` Git LFS tracking, updates ``index.json``, pushes to ModelScope via
     ephemeral ``GIT_ASKPASS`` bypassing Windows GCM (token is NEVER stored in
     ``.git/config``), and writes a token-free public client
     ``local_data/config/model_hub.json`` (or sealed ``portable_v1`` if ``--private``).

3. Standalone client config generation:
     python -B scripts/publish_model_hub.py --init-config --modelscope <owner/repo> [--token <token>]
     python -B scripts/publish_model_hub.py --init-config --base-url https://host:8443/guance-models --token <token> --ca-cert model_hub.crt

4. Local staging / SCP mirror publishing:
     python -B scripts/publish_model_hub.py --bundle local_data/models/catalog/<bundle_dir> --stage-dir <repo_dir> [--scp-target user@host:/var/www/guance-models]
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from guance.infrastructure.model.catalog import ModelCatalog
from guance.infrastructure.model.hub_preset import (
    DEFAULT_MODEL_HUB_FILENAME,
    _dpapi_protect,
    _dpapi_unprotect,
    redact_model_hub_config,
    save_model_hub_preset,
)
from guance.infrastructure.model.package_assets import _validated_packaged_catalog_bundle
from guance.ports.model_hub import (
    DEFAULT_MODELSCOPE_REVISION,
    MODEL_HUB_INDEX_SCHEMA_VERSION,
    ModelHubConfig,
    ModelHubError,
    ModelHubIndex,
)

DEFAULT_CLIENT_CONFIG_PATH = ROOT / "local_data" / "config" / DEFAULT_MODEL_HUB_FILENAME
DEFAULT_CATALOG_DIR = ROOT / "local_data" / "models" / "catalog"
DEFAULT_ACTIVE_MODEL_FILE = ROOT / "local_data" / "models" / "active_model.json"
DEFAULT_MODELS_ROOT = ROOT / "local_data" / "models"
DEFAULT_MODELSCOPE_CACHE_ROOT = ROOT / "local_data" / "model_hub_repos"
_LFS_ONNX_RULE = "*.onnx filter=lfs diff=lfs merge=lfs -text"
_RAW_METADATA_ATTR_RULES: tuple[str, ...] = (
    "manifest.json -text",
    "SHA256SUMS -text",
)
_PUBLISHER_AUTH_SCHEMA_VERSION = 1
_USE_SAVED_REPO_SENTINEL = "__SAVED__"


def default_publisher_auth_path() -> Path:
    """Return a user-scoped credential file path strictly OUTSIDE the Git repo and release tree."""
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        return base / "Guance" / "publisher" / "modelscope.json"
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return base / "guance" / "publisher" / "modelscope.json"


def _validate_repo_id(repo_id: str) -> str:
    clean = str(repo_id or "").strip().strip("/")
    parts = clean.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ModelHubError("HUB_CONFIG_INVALID", f"魔搭仓库格式应为 用户名/仓库名：{repo_id!r}")
    return clean


def save_publisher_auth(
    *,
    repo_id: str,
    token: str,
    revision: str = DEFAULT_MODELSCOPE_REVISION,
    auth_path: Path | None = None,
) -> dict[str, Any]:
    """Persist ModelScope upload token in a user-profile file (DPAPI-encrypted on Windows)."""
    clean_repo = _validate_repo_id(repo_id)
    clean_token = str(token or "").strip()
    if not clean_token:
        raise ModelHubError("UPLOAD_TOKEN_REQUIRED", "上传令牌不能为空。")
    clean_rev = str(revision or DEFAULT_MODELSCOPE_REVISION).strip() or DEFAULT_MODELSCOPE_REVISION
    target = (Path(auth_path) if auth_path is not None else default_publisher_auth_path()).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    secret_bytes = json.dumps({"token": clean_token}, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if sys.platform == "win32":
        protection = "dpapi"
        ciphertext = base64.b64encode(_dpapi_protect(secret_bytes)).decode("ascii")
        envelope: dict[str, Any] = {
            "schema_version": _PUBLISHER_AUTH_SCHEMA_VERSION,
            "provider": "modelscope",
            "repo_id": clean_repo,
            "revision": clean_rev,
            "protection": protection,
            "ciphertext": ciphertext,
        }
    else:
        protection = "plain_0600"
        envelope = {
            "schema_version": _PUBLISHER_AUTH_SCHEMA_VERSION,
            "provider": "modelscope",
            "repo_id": clean_repo,
            "revision": clean_rev,
            "protection": protection,
            "token": clean_token,
        }

    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(json.dumps(envelope, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if os.name != "nt":
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    os.replace(tmp, target)
    if os.name != "nt":
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass

    return {
        "saved_path": str(target),
        "provider": "modelscope",
        "repo_id": clean_repo,
        "revision": clean_rev,
        "protection": protection,
        "has_token": True,
    }


def load_publisher_auth(auth_path: Path | None = None) -> dict[str, Any] | None:
    """Load saved publisher auth metadata + decrypted token, or None if not configured."""
    target = (Path(auth_path) if auth_path is not None else default_publisher_auth_path()).expanduser().resolve()
    if not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelHubError("PUBLISHER_AUTH_INVALID", f"无法读取本地发布凭据文件 {target}：{exc}") from exc
    if not isinstance(raw, dict):
        raise ModelHubError("PUBLISHER_AUTH_INVALID", f"本地发布凭据文件格式错误：{target}")
    clean_repo = _validate_repo_id(str(raw.get("repo_id") or ""))
    clean_rev = str(raw.get("revision") or DEFAULT_MODELSCOPE_REVISION).strip() or DEFAULT_MODELSCOPE_REVISION
    protection = str(raw.get("protection") or "").strip().lower()
    if protection == "dpapi":
        blob_b64 = str(raw.get("ciphertext") or "").strip()
        if not blob_b64:
            raise ModelHubError("PUBLISHER_AUTH_INVALID", f"凭据文件缺少 ciphertext：{target}")
        try:
            plain_bytes = _dpapi_unprotect(base64.b64decode(blob_b64))
            secret_doc = json.loads(plain_bytes.decode("utf-8"))
        except Exception as exc:
            raise ModelHubError("PUBLISHER_AUTH_DECRYPT_FAILED", f"Windows DPAPI 解密本地发布凭据失败：{exc}") from exc
        token = str(secret_doc.get("token") or "").strip()
    elif protection == "plain_0600" and sys.platform != "win32":
        token = str(raw.get("token") or "").strip()
    else:
        raise ModelHubError("PUBLISHER_AUTH_INVALID", f"不支持的凭据保护格式 {protection!r}（Windows 仅允许 dpapi）")
    if not token:
        raise ModelHubError("PUBLISHER_AUTH_INVALID", f"本地发布凭据中令牌为空：{target}")
    return {
        "path": str(target),
        "provider": "modelscope",
        "repo_id": clean_repo,
        "revision": clean_rev,
        "protection": protection,
        "token": token,
    }


def redact_publisher_auth(record: dict[str, Any] | None, *, auth_path: Path | None = None) -> dict[str, Any]:
    target = (Path(auth_path) if auth_path is not None else default_publisher_auth_path()).expanduser().resolve()
    if record is None:
        return {"configured": False, "path": str(target)}
    return {
        "configured": True,
        "path": str(record.get("path") or target),
        "provider": str(record.get("provider") or "modelscope"),
        "repo_id": str(record.get("repo_id") or ""),
        "revision": str(record.get("revision") or DEFAULT_MODELSCOPE_REVISION),
        "protection": str(record.get("protection") or ""),
        "has_token": bool(record.get("token")),
    }


def delete_publisher_auth(auth_path: Path | None = None) -> dict[str, Any]:
    target = (Path(auth_path) if auth_path is not None else default_publisher_auth_path()).expanduser().resolve()
    existed = target.is_file()
    if existed:
        target.unlink()
    return {"deleted": existed, "path": str(target)}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_bundle_index_entry(
    bundle_dir: Path,
    *,
    notes: str = "",
    published_at: str | None = None,
) -> tuple[dict[str, Any], list[Path]]:
    """Strictly validate one catalog bundle and return its ``index.json`` entry and file list."""
    root = Path(bundle_dir).resolve()
    if not root.is_dir():
        raise ModelHubError("BUNDLE_MISSING", f"模型包目录不存在：{root}")
    validated_files = _validated_packaged_catalog_bundle(root)
    if not validated_files:
        raise ModelHubError("BUNDLE_INVALID", f"模型包未通过严格完整性校验（manifest/SHA256SUMS/无冗余文件）：{root}")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    model_id = str(manifest.get("model_id") or "").strip()
    provider = str(manifest.get("provider") or "").strip()
    runtime_contract = str(manifest.get("runtime_contract") or "").strip()
    if not model_id or not provider or not runtime_contract:
        raise ModelHubError("BUNDLE_INVALID", "manifest.json 缺少 model_id / provider / runtime_contract（需 Schema v2 目录包）")

    files_payload: list[dict[str, Any]] = []
    for path in validated_files:
        rel = path.relative_to(root).as_posix()
        files_payload.append({
            "path": rel,
            "bytes": int(path.stat().st_size),
            "sha256": _sha256_file(path),
        })

    ts = published_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    entry = {
        "model_id": model_id,
        "bundle_dir": root.name,
        "provider": provider,
        "runtime_contract": runtime_contract,
        "published_at": ts,
        "notes": str(notes or "").strip()[:240],
        "files": files_payload,
    }
    return entry, validated_files


def _normalize_staged_metadata_eol(bundle_dir: Path) -> None:
    """Normalize text metadata files to canonical LF so Git/ModelScope never alters byte sizes.

    ``SHA256SUMS`` is always normalized to LF. ``manifest.json`` is normalized to LF
    unless ``SHA256SUMS`` explicitly pins a checksum for ``manifest.json``.
    """
    sums_path = bundle_dir / "SHA256SUMS"
    sums_pinned_manifest = False
    if sums_path.is_file():
        raw_sums = sums_path.read_bytes()
        norm_sums = raw_sums.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        if norm_sums != raw_sums:
            sums_path.write_bytes(norm_sums)
        for line in norm_sums.decode("utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].lstrip("*").strip().lower() == "manifest.json":
                sums_pinned_manifest = True
                break
    manifest_path = bundle_dir / "manifest.json"
    if manifest_path.is_file() and not sums_pinned_manifest:
        raw_man = manifest_path.read_bytes()
        norm_man = raw_man.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        if norm_man != raw_man:
            manifest_path.write_bytes(norm_man)


def stage_bundle_to_directory(
    bundle_dir: Path,
    stage_dir: Path,
    *,
    notes: str = "",
    published_at: str | None = None,
) -> dict[str, Any]:
    """Copy a verified bundle into ``stage_dir/<bundle_dir>`` and atomically update ``stage_dir/index.json``."""
    src_entry, files = build_bundle_index_entry(bundle_dir, notes=notes, published_at=published_at)
    bundle_root = Path(bundle_dir).resolve()
    stage_root = Path(stage_dir).resolve()
    stage_root.mkdir(parents=True, exist_ok=True)

    dest_bundle = stage_root / src_entry["bundle_dir"]
    tmp_bundle = stage_root / f".{src_entry['bundle_dir']}.stage.{os.getpid()}"
    shutil.rmtree(tmp_bundle, ignore_errors=True)
    try:
        tmp_bundle.mkdir(parents=True)
        for src in files:
            rel = src.relative_to(bundle_root)
            dst = tmp_bundle / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        _normalize_staged_metadata_eol(tmp_bundle)
        # Re-validate and compute index.json sizes/SHA-256 strictly from the staged LF bytes.
        entry, _staged_files = build_bundle_index_entry(
            tmp_bundle, notes=notes, published_at=src_entry["published_at"]
        )
        entry["bundle_dir"] = src_entry["bundle_dir"]
        if dest_bundle.exists():
            shutil.rmtree(dest_bundle)
        tmp_bundle.rename(dest_bundle)
    finally:
        shutil.rmtree(tmp_bundle, ignore_errors=True)

    index_path = stage_root / "index.json"
    existing_models: list[dict[str, Any]] = []
    if index_path.is_file():
        raw_prev = json.loads(index_path.read_text(encoding="utf-8"))
        ModelHubIndex.from_dict(raw_prev)
        for item in raw_prev.get("models", []):
            if isinstance(item, dict) and item.get("model_id") != entry["model_id"]:
                existing_models.append(item)

    updated_models = [entry, *existing_models]
    index_doc = {
        "schema_version": MODEL_HUB_INDEX_SCHEMA_VERSION,
        "latest_model_id": entry["model_id"],
        "models": updated_models,
    }
    # Fail-closed validation of the generated index before writing.
    ModelHubIndex.from_dict(index_doc)

    tmp_index = stage_root / f".index.json.{os.getpid()}.tmp"
    try:
        tmp_index.write_bytes((json.dumps(index_doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        tmp_index.replace(index_path)
    finally:
        if tmp_index.exists():
            tmp_index.unlink(missing_ok=True)
    return index_doc


def resolve_active_catalog_bundle(
    *,
    catalog_dir: Path = DEFAULT_CATALOG_DIR,
    active_file: Path = DEFAULT_ACTIVE_MODEL_FILE,
    models_root: Path = DEFAULT_MODELS_ROOT,
) -> Path:
    """Resolve the currently active local catalog model bundle directory."""
    catalog = ModelCatalog(catalog_dir, active_file, root=models_root)
    active = catalog.load_active()
    if active is None:
        raise ModelHubError("ACTIVE_MODEL_MISSING", f"未找到当前激活模型记录：{active_file}，请改用 --bundle 指定目录。")
    if active.kind != "catalog":
        raise ModelHubError("ACTIVE_MODEL_UNSUPPORTED", "当前激活的不是标准目录模型包，请改用 --bundle 指定目录。")
    return catalog.resolve_bundle(active.model_id, active.bundle)


def _ensure_lfs_gitattributes(repo_dir: Path) -> None:
    attr_path = repo_dir / ".gitattributes"
    lines: list[str] = []
    if attr_path.is_file():
        lines = attr_path.read_text(encoding="utf-8", errors="replace").splitlines()
    changed = False
    if not any(line.strip().startswith("*.onnx ") and "filter=lfs" in line for line in lines):
        lines.append(_LFS_ONNX_RULE)
        changed = True
    stripped_set = {line.strip() for line in lines}
    for rule in _RAW_METADATA_ATTR_RULES:
        if rule not in stripped_set:
            lines.append(rule)
            stripped_set.add(rule)
            changed = True
    if changed:
        attr_path.write_bytes(("\n".join(lines).rstrip() + "\n").encode("utf-8"))


def _make_git_askpass_script(tmp_dir: Path) -> Path:
    """Create an ephemeral GIT_ASKPASS script reading token from env (never written to disk)."""
    if os.name == "nt":
        script = tmp_dir / "guance_git_askpass.cmd"
        py_exe = str(Path(sys.executable).resolve())
        script.write_text(
            "@echo off\r\n"
            f'"{py_exe}" -c "import os,sys; p=\' \'.join(sys.argv[1:]).lower(); '
            "print('oauth2' if 'username' in p else os.environ.get('GUANCE_GIT_ASKPASS_TOKEN',''))\" %*\r\n",
            encoding="ascii",
        )
    else:
        script = tmp_dir / "guance_git_askpass.sh"
        script.write_text(
            "#!/bin/sh\n"
            "case \"$1\" in\n"
            "  *Username*|*username*) printf '%s\\n' 'oauth2' ;;\n"
            "  *) printf '%s\\n' \"$GUANCE_GIT_ASKPASS_TOKEN\" ;;\n"
            "esac\n",
            encoding="ascii",
        )
        os.chmod(script, 0o700)
    return script


def publish_to_modelscope(
    *,
    repo_id: str,
    bundle_dir: Path,
    token: str,
    revision: str = DEFAULT_MODELSCOPE_REVISION,
    notes: str = "",
    cache_root: Path = DEFAULT_MODELSCOPE_CACHE_ROOT,
    private_repo: bool = False,
    config_out: Path | None = DEFAULT_CLIENT_CONFIG_PATH,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> dict[str, Any]:
    """One-click validated publish to a ModelScope Git LFS repo without manual git commands."""
    run_fn = runner or subprocess.run
    clean_repo = _validate_repo_id(repo_id)
    clean_token = str(token or "").strip()
    if not clean_token:
        raise ModelHubError(
            "UPLOAD_TOKEN_REQUIRED",
            "上传至魔搭需要提供个人访问令牌（先运行 --save-publisher-auth --modelscope <用户名/仓库名> "
            "安全保存至本地 DPAPI 文件，或通过 --token / MODELSCOPE_API_TOKEN 传入）。"
            "（注：公开仓库的客户端下载无需 Token，Token 仅用于本机上传且不会写入公开客户端配置。）",
        )
    # Fail-closed validation BEFORE touching git or network.
    entry, _files = build_bundle_index_entry(bundle_dir, notes=notes)

    remote_url = f"https://www.modelscope.cn/{clean_repo}.git"
    safe_dir_name = clean_repo.replace("/", "__")
    repo_dir = Path(cache_root).resolve() / safe_dir_name
    repo_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="guance-ms-askpass-") as tmp_str:
        askpass = _make_git_askpass_script(Path(tmp_str))
        git_env = os.environ.copy()
        git_env["GIT_TERMINAL_PROMPT"] = "0"
        git_env["GCM_INTERACTIVE"] = "never"
        git_env["GIT_LFS_SKIP_SMUDGE"] = "1"
        git_env["GIT_ASKPASS"] = str(askpass)
        git_env["GUANCE_GIT_ASKPASS_TOKEN"] = clean_token

        def _run_git(args_list: list[str], *, cwd: Path, bypass_credential_helper: bool = False) -> None:
            cmd = ["git", *(["-c", "credential.helper="] if bypass_credential_helper else []), *args_list]
            proc = run_fn(
                cmd,
                cwd=cwd,
                env=git_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip().replace(clean_token, "<redacted>")
                raise ModelHubError(
                    "GIT_PUBLISH_FAILED",
                    f"git {' '.join(args_list[:3])} 失败（exit={proc.returncode}）：{detail[-400:]}",
                )

        if not (repo_dir / ".git").is_dir():
            if repo_dir.exists():
                shutil.rmtree(repo_dir)
            _run_git(
                ["clone", "--branch", revision, "--depth", "1", remote_url, str(repo_dir)],
                cwd=repo_dir.parent,
                bypass_credential_helper=True,
            )
            _run_git(["config", "--local", "credential.helper", ""], cwd=repo_dir)
            _run_git(["config", "--local", "core.autocrlf", "false"], cwd=repo_dir)
        else:
            _run_git(["config", "--local", "credential.helper", ""], cwd=repo_dir)
            _run_git(["config", "--local", "core.autocrlf", "false"], cwd=repo_dir)
            _run_git(["remote", "set-url", "origin", remote_url], cwd=repo_dir)
            _run_git(["fetch", "--depth", "1", "origin", revision], cwd=repo_dir, bypass_credential_helper=True)
            _run_git(["checkout", "-B", revision, f"origin/{revision}"], cwd=repo_dir)

        _run_git(["lfs", "install", "--local"], cwd=repo_dir)
        _ensure_lfs_gitattributes(repo_dir)

        index_doc = stage_bundle_to_directory(bundle_dir, repo_dir, notes=notes)

        _run_git(["add", ".gitattributes", "index.json", entry["bundle_dir"]], cwd=repo_dir)
        status_proc = run_fn(
            ["git", "status", "--porcelain"],
            cwd=repo_dir,
            env=git_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        pushed = False
        if (status_proc.stdout or "").strip():
            _run_git(
                [
                    "-c", "user.name=guance-publisher",
                    "-c", "user.email=guance-publisher@local",
                    "commit", "-m", f"publish model {entry['model_id']}",
                ],
                cwd=repo_dir,
            )
            _run_git(["push", "origin", f"HEAD:{revision}"], cwd=repo_dir, bypass_credential_helper=True)
            pushed = True

    client_config_path: str | None = None
    if config_out is not None:
        client_cfg = ModelHubConfig(
            provider="modelscope",
            repo_id=clean_repo,
            revision=revision,
            bearer_token=(clean_token if private_repo else ""),
            auto_apply_latest=True,
            source="publish_modelscope",
        )
        saved = save_model_hub_preset(
            config_out,
            client_cfg,
            protection=("portable_v1" if private_repo else "plain"),
        )
        client_config_path = str(saved)

    return {
        "repo_id": clean_repo,
        "revision": revision,
        "private": bool(private_repo),
        "latest_model_id": index_doc["latest_model_id"],
        "models_count": len(index_doc["models"]),
        "pushed": pushed,
        "cache_repo_dir": str(repo_dir),
        "client_config": client_config_path,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="publish_model_hub.py",
        description="一键校验并发布 Guance 模型包至魔搭 ModelScope（公开/私有）或自建 Nginx 模型分发目录。",
    )
    parser.add_argument(
        "--save-publisher-auth",
        action="store_true",
        help="将魔搭上传令牌安全保存到本机用户目录（Windows 下使用 DPAPI 加密，位于仓库与发布包之外）。",
    )
    parser.add_argument(
        "--show-publisher-auth",
        action="store_true",
        help="查看本机已保存的发布凭据状态（脱敏，绝不打印令牌明文）。",
    )
    parser.add_argument(
        "--delete-publisher-auth",
        action="store_true",
        help="删除本机已保存的发布凭据文件。",
    )
    parser.add_argument(
        "--auth-file",
        type=Path,
        default=None,
        help="可选：自定义本机发布凭据文件路径（默认 %LOCALAPPDATA%\\Guance\\publisher\\modelscope.json）。",
    )
    parser.add_argument(
        "--publish-modelscope",
        nargs="?",
        const=_USE_SAVED_REPO_SENTINEL,
        default=None,
        metavar="OWNER/REPO",
        help="一键上传至魔搭仓库（可省略仓库名以直接使用 --save-publisher-auth 保存的默认仓库与令牌）。",
    )
    parser.add_argument("--use-active", action="store_true", help="自动选择当前已激活的本地模型包（local_data/models/active_model.json）。")
    parser.add_argument("--private", action="store_true", help="声明魔搭仓库为私有库（默认按公开库生成零 Token 客户端配置）。")
    parser.add_argument("--no-init-config", action="store_true", help="一键上传时不自动覆盖 local_data/config/model_hub.json。")
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_MODELSCOPE_CACHE_ROOT, help="魔搭本地 Git LFS 缓存目录（默认 local_data/model_hub_repos）。")
    parser.add_argument("--init-config", action="store_true", help="仅生成客户端 local_data/config/model_hub.json 配置。")
    parser.add_argument("--config-out", type=Path, default=DEFAULT_CLIENT_CONFIG_PATH, help="客户端配置文件输出路径。")
    parser.add_argument("--modelscope", default="", help="魔搭 ModelScope 模型仓库（格式：owner/repo）。")
    parser.add_argument("--revision", default="", help="魔搭仓库分支/版本（默认使用已保存配置或 master）。")
    parser.add_argument("--base-url", default="", help="自定义静态模型源地址（如 https://1.117.198.58:8443/guance-models）。")
    parser.add_argument("--token", default="", help="鉴权/上传 Token（也可通过环境变量 MODELSCOPE_API_TOKEN 或 GUANCE_MODEL_HUB_TOKEN 传入）。")
    parser.add_argument("--ca-cert", default="", help="可选：自签 HTTPS 服务器的公钥证书 PEM 路径。")
    parser.add_argument("--protection", choices=("portable_v1", "dpapi", "plain"), default="portable_v1", help="客户端配置文件加密模式（默认 portable_v1）。")
    parser.add_argument("--no-auto-apply", action="store_true", help="下载完成后不自动热切换，仅加入目录供手动选择。")

    parser.add_argument("--bundle", type=Path, default=None, help="要发布的本地模型包目录（如 local_data/models/catalog/danks-v5-...）。")
    parser.add_argument("--stage-dir", type=Path, default=None, help="本地发布暂存/仓库目录（生成 <bundle_dir>/ 与 index.json）。")
    parser.add_argument("--notes", default="", help="版本说明（写入 index.json）。")
    parser.add_argument("--git-push", action="store_true", help="在 --stage-dir（如已克隆的魔搭 Git LFS 仓库）内自动 git add/commit/push。")
    parser.add_argument("--scp-target", default="", help="可选：通过 scp 上传至远端 Nginx 目录（如 root@1.117.198.58:/var/www/guance-models）。")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.delete_publisher_auth:
            res = delete_publisher_auth(args.auth_file)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0

        if args.show_publisher_auth:
            record = load_publisher_auth(args.auth_file)
            print(json.dumps(redact_publisher_auth(record, auth_path=args.auth_file), ensure_ascii=False, indent=2))
            return 0

        if args.save_publisher_auth:
            existing = None
            try:
                existing = load_publisher_auth(args.auth_file)
            except ModelHubError:
                existing = None
            repo_id = str(args.modelscope or (existing["repo_id"] if existing else "")).strip()
            if not repo_id:
                print("错误：--save-publisher-auth 需要指定 --modelscope <用户名/仓库名>", file=sys.stderr)
                return 2
            token = str(
                args.token
                or os.environ.get("MODELSCOPE_API_TOKEN")
                or os.environ.get("GUANCE_MODEL_HUB_TOKEN")
                or ""
            ).strip()
            if not token:
                token = getpass.getpass("请输入魔搭写权限令牌（输入不回显，直接粘贴后按回车）: ").strip()
            revision = str(args.revision or (existing["revision"] if existing else DEFAULT_MODELSCOPE_REVISION)).strip()
            saved = save_publisher_auth(
                repo_id=repo_id,
                token=token,
                revision=revision or DEFAULT_MODELSCOPE_REVISION,
                auth_path=args.auth_file,
            )
            print(json.dumps(saved, ensure_ascii=False, indent=2))
            return 0

        if args.publish_modelscope is not None:
            saved_auth = load_publisher_auth(args.auth_file)
            repo_id = (
                (saved_auth["repo_id"] if saved_auth else "")
                if args.publish_modelscope == _USE_SAVED_REPO_SENTINEL
                else str(args.publish_modelscope).strip()
            )
            if not repo_id:
                print(
                    "错误：未指定魔搭仓库且本机尚未保存发布凭据，请先运行 "
                    "--save-publisher-auth --modelscope <用户名/仓库名>",
                    file=sys.stderr,
                )
                return 2
            token = str(
                args.token
                or os.environ.get("MODELSCOPE_API_TOKEN")
                or os.environ.get("GUANCE_MODEL_HUB_TOKEN")
                or (saved_auth["token"] if saved_auth else "")
                or ""
            ).strip()
            revision = str(
                args.revision
                or (saved_auth["revision"] if saved_auth else "")
                or DEFAULT_MODELSCOPE_REVISION
            ).strip()
            bundle = args.bundle if args.bundle is not None else resolve_active_catalog_bundle()
            result = publish_to_modelscope(
                repo_id=repo_id,
                bundle_dir=bundle,
                token=token,
                revision=revision,
                notes=args.notes,
                cache_root=args.cache_root,
                private_repo=bool(args.private),
                config_out=(None if args.no_init_config else args.config_out),
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        if args.init_config:
            token = str(
                args.token
                or os.environ.get("GUANCE_MODEL_HUB_TOKEN")
                or os.environ.get("MODELSCOPE_API_TOKEN")
                or ""
            ).strip()
            if args.modelscope:
                cfg = ModelHubConfig(
                    provider="modelscope",
                    repo_id=args.modelscope.strip(),
                    revision=args.revision.strip() or DEFAULT_MODELSCOPE_REVISION,
                    bearer_token=token,
                    ca_cert_path=str(args.ca_cert or "").strip(),
                    auto_apply_latest=not bool(args.no_auto_apply),
                    source="init_config",
                )
            elif args.base_url:
                cfg = ModelHubConfig(
                    provider="generic_http",
                    base_url=args.base_url.strip(),
                    bearer_token=token,
                    ca_cert_path=str(args.ca_cert or "").strip(),
                    auto_apply_latest=not bool(args.no_auto_apply),
                    source="init_config",
                )
            else:
                print("错误：--init-config 需要指定 --modelscope <owner/repo> 或 --base-url <https://...>", file=sys.stderr)
                return 2
            eff_protection = "plain" if (not token and args.protection == "portable_v1") else args.protection
            saved = save_model_hub_preset(args.config_out, cfg, protection=eff_protection)
            print(json.dumps({"saved": str(saved), "protection": eff_protection, "config": redact_model_hub_config(cfg)}, ensure_ascii=False, indent=2))
            return 0

        target_bundle = args.bundle
        if target_bundle is None and args.use_active:
            target_bundle = resolve_active_catalog_bundle()
        if target_bundle is None or args.stage_dir is None:
            print("错误：请使用 --publish-modelscope <用户名/仓库名> 一键上传，或指定 --bundle 与 --stage-dir。", file=sys.stderr)
            return 2

        index_doc = stage_bundle_to_directory(target_bundle, args.stage_dir, notes=args.notes)
        latest_id = index_doc["latest_model_id"]
        print(f"已校验并暂存模型包：{latest_id} -> {args.stage_dir.resolve()}")
        print(f"index.json 已更新（共收录 {len(index_doc['models'])} 个版本，latest={latest_id}）")

        if args.git_push:
            stage_root = args.stage_dir.resolve()
            for cmd in (
                ["git", "add", "."],
                ["git", "commit", "-m", f"publish model {latest_id}"],
                ["git", "push"],
            ):
                proc = subprocess.run(cmd, cwd=stage_root, check=False)
                if proc.returncode != 0:
                    print(f"命令失败（exit={proc.returncode}）：{' '.join(cmd)}", file=sys.stderr)
                    return proc.returncode
            print("已完成 git push 发布。")

        if args.scp_target:
            stage_root = args.stage_dir.resolve()
            bundle_name = index_doc["models"][0]["bundle_dir"]
            target = args.scp_target.rstrip("/")
            p1 = subprocess.run(["scp", "-r", str(stage_root / bundle_name), f"{target}/"], check=False)
            if p1.returncode != 0:
                return p1.returncode
            p2 = subprocess.run(["scp", str(stage_root / "index.json"), f"{target}/index.json.new"], check=False)
            if p2.returncode != 0:
                return p2.returncode
            host_part, _, remote_dir = target.partition(":")
            if host_part and remote_dir:
                p3 = subprocess.run(["ssh", host_part, f"mv -f '{remote_dir}/index.json.new' '{remote_dir}/index.json'"], check=False)
                if p3.returncode != 0:
                    return p3.returncode
            print(f"已完成 SCP 发布并原子替换 {target}/index.json。")

        return 0
    except ModelHubError as exc:
        print(f"错误 [{exc.code}]：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
