"""Domain-neutral port and value types for remote model bundle synchronization.

Zero inner-layer imports: this module defines only data contracts, strict
identifier/URL validation, and the service protocol consumed by application and
composition layers.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath, PureWindowsPath
import re
from typing import Any, Mapping, Protocol
from urllib.parse import urlsplit

DEFAULT_MODEL_HUB_FILENAME = "model_hub.json"
MODEL_HUB_ENV_VAR = "GUANCE_MODEL_HUB_CONFIG"
MODEL_HUB_INDEX_SCHEMA_VERSION = 1
DEFAULT_MODELSCOPE_ORIGIN = "https://modelscope.cn"
DEFAULT_MODELSCOPE_REVISION = "master"

SUPPORTED_HUB_PROVIDERS = frozenset({"modelscope", "generic_http"})
SUPPORTED_REMOTE_RUNTIME_CONTRACTS = frozenset({
    "danks.v5.dual_native_s1.v1",
    "danks.v5.dual_shared_blade.v1",
    "danks.v5.onnx.cpu.v1",
    "danks.declared-facts.v1",
    "danks.v4.onnx.cpu.v1",
    "danks.v3.onnx.cpu.v1",
    "fabledan.numpy.v1",
})

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_REVISION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./-]{0,127}\Z")
_MAX_INDEX_FILES_PER_BUNDLE = 16
_MAX_INDEX_BUNDLES = 64
_MAX_REMOTE_FILE_BYTES = 512 * 1024 * 1024


class ModelHubError(RuntimeError):
    """Fail-closed error raised by remote model hub configuration or sync."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = str(code or "MODEL_HUB_ERROR")
        super().__init__(message or self.code)


def _is_loopback_host(host: str) -> bool:
    clean = host.strip().lower().strip("[]")
    return clean in {"127.0.0.1", "localhost", "::1"} or clean.startswith("127.")


def validate_relative_hub_path(value: str) -> str:
    """Validate a safe POSIX relative path (no traversal, drive, or reserved segments)."""
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 256
        or "\\" in value
        or ":" in value
        or any(ord(ch) < 32 for ch in value)
        or any(ch in value for ch in '<>"|?*')
    ):
        raise ModelHubError("HUB_PATH_INVALID", f"invalid relative path: {value!r}")
    parsed = PurePosixPath(value)
    if (
        parsed.is_absolute()
        or PureWindowsPath(value).drive
        or any(
            part in ("", ".", "..")
            or part.endswith((" ", "."))
            or PureWindowsPath(part).is_reserved()
            for part in value.split("/")
        )
    ):
        raise ModelHubError("HUB_PATH_INVALID", f"unsafe relative path: {value!r}")
    return parsed.as_posix()


def sanitize_hub_endpoint(url: str) -> str:
    """Return a log-safe ``scheme://host[:port]/path`` display without credentials or query."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlsplit(raw)
        host = (parsed.hostname or "").strip().lower()
        scheme = (parsed.scheme or "").strip().lower()
        try:
            port = parsed.port
        except ValueError:
            port = None
    except ValueError:
        return ""
    if not host or not scheme:
        return ""
    host_part = f"[{host}]" if ":" in host else host
    netloc = f"{host_part}:{port}" if port is not None else host_part
    path = (parsed.path or "").rstrip("/")
    return f"{scheme}://{netloc}{path}"


@dataclass(frozen=True, slots=True)
class ModelHubConfig:
    """Validated remote model distribution configuration (never logged with secrets)."""

    provider: str = "modelscope"
    base_url: str = ""
    repo_id: str = ""
    revision: str = DEFAULT_MODELSCOPE_REVISION
    index_path: str = "index.json"
    bearer_token: str = ""
    ca_cert_path: str = ""
    enabled: bool = True
    auto_check_on_startup: bool = True
    auto_apply_latest: bool = True
    allow_insecure_http: bool = False
    timeout_s: float = 20.0
    source: str = ""

    def resolved_base_url(self) -> str:
        raw = str(self.base_url or "").strip().rstrip("/")
        if raw:
            return raw
        if self.provider == "modelscope" and self.repo_id:
            rev = str(self.revision or DEFAULT_MODELSCOPE_REVISION).strip("/")
            return f"{DEFAULT_MODELSCOPE_ORIGIN}/models/{self.repo_id}/resolve/{rev}"
        return ""

    def validate(self) -> None:
        if self.provider not in SUPPORTED_HUB_PROVIDERS:
            raise ModelHubError("HUB_CONFIG_INVALID", f"unsupported provider: {self.provider!r}")
        if self.provider == "modelscope" and not self.base_url:
            if not _REPO_ID_RE.fullmatch(str(self.repo_id or "").strip()):
                raise ModelHubError("HUB_CONFIG_INVALID", "modelscope repo_id must be owner/repo")
            rev = str(self.revision or "").strip()
            if not _REVISION_RE.fullmatch(rev) or ".." in rev.split("/"):
                raise ModelHubError("HUB_CONFIG_INVALID", "invalid modelscope revision")
        url = self.resolved_base_url()
        if not url:
            raise ModelHubError("HUB_CONFIG_INVALID", "base_url or modelscope repo_id is required")
        parsed = urlsplit(url)
        scheme = (parsed.scheme or "").lower()
        host = (parsed.hostname or "").strip().lower()
        if not host or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ModelHubError("HUB_CONFIG_INVALID", "base_url must not contain credentials or query")
        if scheme == "https":
            pass
        elif scheme == "http":
            if not (self.allow_insecure_http or _is_loopback_host(host)):
                raise ModelHubError("HUB_INSECURE_URL", "non-loopback HTTP requires allow_insecure_http=true")
        else:
            raise ModelHubError("HUB_CONFIG_INVALID", f"unsupported URL scheme: {scheme!r}")
        validate_relative_hub_path(str(self.index_path or "index.json").strip())
        if not isinstance(self.timeout_s, (int, float)) or not 1.0 <= float(self.timeout_s) <= 300.0:
            raise ModelHubError("HUB_CONFIG_INVALID", "timeout_s must be between 1 and 300 seconds")


@dataclass(frozen=True, slots=True)
class ModelHubFileEntry:
    path: str
    bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class ModelHubBundleEntry:
    model_id: str
    bundle_dir: str
    provider: str
    runtime_contract: str
    files: tuple[ModelHubFileEntry, ...]
    published_at: str = ""
    notes: str = ""

    @property
    def total_bytes(self) -> int:
        return sum(item.bytes for item in self.files)


@dataclass(frozen=True, slots=True)
class ModelHubIndex:
    schema_version: int
    latest_model_id: str
    models: tuple[ModelHubBundleEntry, ...]

    def find(self, model_id: str) -> ModelHubBundleEntry | None:
        for entry in self.models:
            if entry.model_id == model_id:
                return entry
        return None

    @classmethod
    def from_dict(cls, data: Any) -> ModelHubIndex:
        if not isinstance(data, Mapping):
            raise ModelHubError("HUB_INDEX_INVALID", "index must be a JSON object")
        version = data.get("schema_version")
        if type(version) is not int or version != MODEL_HUB_INDEX_SCHEMA_VERSION:
            raise ModelHubError("HUB_INDEX_INVALID", f"unsupported index schema_version: {version!r}")
        latest = str(data.get("latest_model_id") or "").strip()
        if not _IDENTIFIER_RE.fullmatch(latest):
            raise ModelHubError("HUB_INDEX_INVALID", "invalid latest_model_id")
        raw_models = data.get("models")
        if not isinstance(raw_models, list) or not 1 <= len(raw_models) <= _MAX_INDEX_BUNDLES:
            raise ModelHubError("HUB_INDEX_INVALID", "index models must be a non-empty bounded list")
        entries: list[ModelHubBundleEntry] = []
        seen_ids: set[str] = set()
        for item in raw_models:
            if not isinstance(item, Mapping):
                raise ModelHubError("HUB_INDEX_INVALID", "model entry must be an object")
            model_id = str(item.get("model_id") or "").strip()
            bundle_dir = str(item.get("bundle_dir") or model_id).strip()
            provider = str(item.get("provider") or "").strip()
            runtime_contract = str(item.get("runtime_contract") or "").strip()
            if not _IDENTIFIER_RE.fullmatch(model_id):
                raise ModelHubError("HUB_INDEX_INVALID", f"invalid model_id: {model_id!r}")
            if model_id in seen_ids:
                raise ModelHubError("HUB_INDEX_INVALID", f"duplicate model_id: {model_id!r}")
            seen_ids.add(model_id)
            clean_dir = validate_relative_hub_path(bundle_dir)
            if "/" in clean_dir:
                raise ModelHubError("HUB_INDEX_INVALID", f"bundle_dir must be a single directory name: {bundle_dir!r}")
            if not _IDENTIFIER_RE.fullmatch(provider) or not _IDENTIFIER_RE.fullmatch(runtime_contract):
                raise ModelHubError("HUB_INDEX_INVALID", "invalid provider or runtime_contract")
            raw_files = item.get("files")
            if not isinstance(raw_files, list) or not 1 <= len(raw_files) <= _MAX_INDEX_FILES_PER_BUNDLE:
                raise ModelHubError("HUB_INDEX_INVALID", "files must be a non-empty bounded list")
            files: list[ModelHubFileEntry] = []
            seen_paths: set[str] = set()
            for f_item in raw_files:
                if not isinstance(f_item, Mapping):
                    raise ModelHubError("HUB_INDEX_INVALID", "file entry must be an object")
                rel_path = validate_relative_hub_path(str(f_item.get("path") or "").strip())
                if rel_path in seen_paths:
                    raise ModelHubError("HUB_INDEX_INVALID", f"duplicate file path: {rel_path!r}")
                seen_paths.add(rel_path)
                size = f_item.get("bytes")
                if type(size) is not int or not 0 < size <= _MAX_REMOTE_FILE_BYTES:
                    raise ModelHubError("HUB_INDEX_INVALID", f"invalid file size for {rel_path}")
                digest = str(f_item.get("sha256") or "").strip().lower()
                if not _SHA256_RE.fullmatch(digest):
                    raise ModelHubError("HUB_INDEX_INVALID", f"invalid sha256 for {rel_path}")
                files.append(ModelHubFileEntry(path=rel_path, bytes=size, sha256=digest))
            if "manifest.json" not in seen_paths:
                raise ModelHubError("HUB_INDEX_INVALID", f"bundle {model_id} missing manifest.json entry")
            entries.append(
                ModelHubBundleEntry(
                    model_id=model_id,
                    bundle_dir=clean_dir,
                    provider=provider,
                    runtime_contract=runtime_contract,
                    files=tuple(files),
                    published_at=str(item.get("published_at") or "").strip()[:64],
                    notes=str(item.get("notes") or "").strip()[:240],
                )
            )
        if latest not in seen_ids:
            raise ModelHubError("HUB_INDEX_INVALID", f"latest_model_id {latest!r} not in models list")
        return cls(schema_version=version, latest_model_id=latest, models=tuple(entries))


@dataclass(frozen=True, slots=True)
class ModelHubSnapshot:
    configured: bool = False
    enabled: bool = False
    state: str = "unconfigured"
    provider: str = ""
    endpoint_display: str = ""
    latest_model_id: str = ""
    pending_switch_model_id: str = ""
    status_text: str = "未配置云端模型源"
    tone: str = "neutral"
    progress: float = 0.0
    downloaded_bytes: int = 0
    total_bytes: int = 0
    reused_bytes: int = 0
    last_error: str = ""
    last_checked_at: str = ""
    auto_apply: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured": bool(self.configured),
            "enabled": bool(self.enabled),
            "state": str(self.state),
            "provider": str(self.provider),
            "endpoint_display": str(self.endpoint_display),
            "latest_model_id": str(self.latest_model_id),
            "pending_switch_model_id": str(self.pending_switch_model_id),
            "status_text": str(self.status_text),
            "tone": str(self.tone),
            "progress": max(0.0, min(1.0, float(self.progress))),
            "downloaded_bytes": max(0, int(self.downloaded_bytes)),
            "total_bytes": max(0, int(self.total_bytes)),
            "reused_bytes": max(0, int(self.reused_bytes)),
            "last_error": str(self.last_error),
            "last_checked_at": str(self.last_checked_at),
            "auto_apply": bool(self.auto_apply),
        }


class ModelHubServicePort(Protocol):
    def snapshot(self) -> ModelHubSnapshot:
        ...

    def check_and_sync(self, *, force: bool = False) -> bool:
        ...

    def close(self) -> None:
        ...


__all__ = [
    "DEFAULT_MODEL_HUB_FILENAME",
    "DEFAULT_MODELSCOPE_ORIGIN",
    "DEFAULT_MODELSCOPE_REVISION",
    "MODEL_HUB_ENV_VAR",
    "MODEL_HUB_INDEX_SCHEMA_VERSION",
    "ModelHubBundleEntry",
    "ModelHubConfig",
    "ModelHubError",
    "ModelHubFileEntry",
    "ModelHubIndex",
    "ModelHubServicePort",
    "ModelHubSnapshot",
    "SUPPORTED_HUB_PROVIDERS",
    "SUPPORTED_REMOTE_RUNTIME_CONTRACTS",
    "sanitize_hub_endpoint",
    "validate_relative_hub_path",
]
