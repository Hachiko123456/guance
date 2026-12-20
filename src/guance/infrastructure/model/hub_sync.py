"""Generic remote model bundle synchronization with SHA-256 incremental reuse.

Supports ModelScope private/public model repositories as well as any static
HTTPS/Nginx/OSS/COS/R2 mirror serving ``index.json`` + standard Guance catalog
bundle files.

Security and fail-closed guarantees:
- Pure Python stdlib HTTP/TLS transport with explicit ``ProxyHandler({})`` so
  model downloads NEVER collide with Guance's own capture PAC proxy.
- Strips ``Authorization`` headers across cross-host HTTP redirects (required
  for ModelScope -> OSS CDN redirects and prevents token leakage).
- Validates remote ``runtime_contract`` compatibility BEFORE downloading any
  large weight files.
- Reuses matching local files in ``catalog_dir`` by exact ``(bytes, sha256)``
  so unchanged companion/belief weights are never re-downloaded.
- Streams downloads to a hidden ``.staging`` directory with HTTP ``Range``
  resume, verifies every file's size and SHA-256, runs the same strict
  ``_validated_packaged_catalog_bundle`` check as frozen packaging, and only
  then atomically promotes the bundle into ``catalog_dir/<bundle_dir>``.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import ssl
import threading
from typing import Any
from urllib import error as url_error
from urllib import request as url_request
from urllib.parse import quote, urlsplit

from guance.ports.model_hub import (
    ModelHubBundleEntry,
    ModelHubConfig,
    ModelHubError,
    ModelHubFileEntry,
    ModelHubIndex,
    ModelHubSnapshot,
    SUPPORTED_REMOTE_RUNTIME_CONTRACTS,
    sanitize_hub_endpoint,
    validate_relative_hub_path,
)
from .package_assets import _validated_packaged_catalog_bundle
from .selection import is_reparse_point

_CHUNK_BYTES = 256 * 1024
_MAX_INDEX_BYTES = 512 * 1024
_STAGING_DIR_NAME = ".hub_staging"
_USER_AGENT = "Guance-ModelHub/1.0"


class _SafeCrossHostRedirectHandler(url_request.HTTPRedirectHandler):
    """Strip Authorization when redirected to a different host (e.g. ModelScope -> CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = (urlsplit(req.full_url).hostname or "").lower()
        new_host = (urlsplit(new_req.full_url).hostname or "").lower()
        if old_host != new_host:
            for key in list(new_req.headers):
                if key.lower() == "authorization":
                    del new_req.headers[key]
            for key in list(new_req.unredirected_hdrs):
                if key.lower() == "authorization":
                    del new_req.unredirected_hdrs[key]
        return new_req


def _build_ssl_context(ca_cert_path: str) -> ssl.SSLContext:
    ca_file = str(ca_cert_path or "").strip() or None
    ctx = ssl.create_default_context(cafile=ca_file)
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _format_mb(num_bytes: int) -> str:
    return f"{max(0, num_bytes) / 1048576.0:.1f} MB"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _encode_rel_url(base_url: str, *segments: str) -> str:
    parts: list[str] = []
    for seg in segments:
        clean = validate_relative_hub_path(seg)
        parts.extend(quote(p, safe="-_.~") for p in clean.split("/"))
    return base_url.rstrip("/") + "/" + "/".join(parts)


def _index_local_files_by_size(catalog_dir: Path) -> dict[int, list[Path]]:
    """Index existing non-symlink files inside ``catalog_dir`` grouped by byte size."""
    by_size: dict[int, list[Path]] = {}
    if not catalog_dir.is_dir():
        return by_size
    for child in sorted(catalog_dir.iterdir()):
        if child.name.startswith(".") or not child.is_dir() or is_reparse_point(child):
            continue
        try:
            for item in child.rglob("*"):
                if not item.is_file() or is_reparse_point(item):
                    continue
                size = item.stat().st_size
                if size > 0:
                    by_size.setdefault(size, []).append(item)
        except OSError:
            continue
    return by_size


def _find_reusable_local_file(
    size_index: dict[int, list[Path]],
    hash_cache: dict[Path, str],
    entry: ModelHubFileEntry,
) -> Path | None:
    """Return an existing local catalog file with matching byte size and SHA-256."""
    candidates = size_index.get(entry.bytes)
    if not candidates:
        return None
    for candidate in candidates:
        digest = hash_cache.get(candidate)
        if digest is None:
            try:
                digest = _sha256_file(candidate)
            except OSError:
                continue
            hash_cache[candidate] = digest
        if digest == entry.sha256:
            return candidate
    return None


def _bundle_matches_remote_spec(bundle_dir: Path, spec: ModelHubBundleEntry) -> bool:
    """Return True if ``bundle_dir`` already contains the exact verified remote bundle."""
    if not bundle_dir.is_dir() or is_reparse_point(bundle_dir):
        return False
    for f_entry in spec.files:
        target = bundle_dir.joinpath(*f_entry.path.split("/"))
        if not target.is_file() or is_reparse_point(target):
            return False
        try:
            if target.stat().st_size != f_entry.bytes:
                return False
            if _sha256_file(target) != f_entry.sha256:
                return False
        except OSError:
            return False
    return bool(_validated_packaged_catalog_bundle(bundle_dir))


class RemoteModelHubClient:
    """Low-level proxy-bypassing HTTP/HTTPS fetcher for remote model hub files."""

    def __init__(self, config: ModelHubConfig) -> None:
        config.validate()
        self.config = config
        self._base_url = config.resolved_base_url()
        ssl_ctx = _build_ssl_context(config.ca_cert_path)
        self._opener = url_request.build_opener(
            url_request.ProxyHandler({}),
            _SafeCrossHostRedirectHandler(),
            url_request.HTTPSHandler(context=ssl_ctx),
        )

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {"User-Agent": _USER_AGENT, "Cache-Control": "no-cache"}
        if self.config.bearer_token:
            headers["Authorization"] = f"Bearer {self.config.bearer_token}"
        if extra:
            headers.update(extra)
        return headers

    def fetch_index(self) -> ModelHubIndex:
        url = _encode_rel_url(self._base_url, self.config.index_path)
        req = url_request.Request(url, headers=self._headers({"Accept": "application/json"}))
        try:
            with self._opener.open(req, timeout=self.config.timeout_s) as resp:
                raw = resp.read(_MAX_INDEX_BYTES + 1)
        except url_error.HTTPError as exc:
            code = "HUB_AUTH_FAILED" if exc.code in (401, 403) else f"HUB_HTTP_{exc.code}"
            raise ModelHubError(code, f"远端索引请求失败（HTTP {exc.code}）") from None
        except (url_error.URLError, TimeoutError, ssl.SSLError, OSError) as exc:
            raise ModelHubError("HUB_NETWORK_ERROR", f"连接远端模型源失败：{type(exc).__name__}") from None
        if len(raw) > _MAX_INDEX_BYTES:
            raise ModelHubError("HUB_INDEX_INVALID", "远端 index.json 超出大小限制")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ModelHubError("HUB_INDEX_INVALID", "远端 index.json 不是合法 JSON") from None
        return ModelHubIndex.from_dict(payload)

    def download_file(
        self,
        bundle_dir_name: str,
        file_entry: ModelHubFileEntry,
        destination: Path,
        *,
        cancel_event: threading.Event | None = None,
        on_chunk: Callable[[int], None] | None = None,
    ) -> None:
        """Download one remote file with Range resume and strict size/SHA-256 verification."""
        url = _encode_rel_url(self._base_url, bundle_dir_name, file_entry.path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        part_path = destination.with_name(destination.name + ".part")

        existing = 0
        if part_path.is_file():
            try:
                existing = part_path.stat().st_size
                if existing >= file_entry.bytes:
                    part_path.unlink(missing_ok=True)
                    existing = 0
            except OSError:
                existing = 0

        extra_headers: dict[str, str] = {}
        if existing > 0:
            extra_headers["Range"] = f"bytes={existing}-"

        req = url_request.Request(url, headers=self._headers(extra_headers))
        try:
            with self._opener.open(req, timeout=self.config.timeout_s) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status == 206:
                    mode = "ab"
                    written = existing
                    if on_chunk is not None:
                        on_chunk(existing)
                else:
                    mode = "wb"
                    written = 0
                with part_path.open(mode) as out:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise ModelHubError("HUB_CANCELLED", "模型同步已取消")
                        chunk = resp.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > file_entry.bytes:
                            part_path.unlink(missing_ok=True)
                            raise ModelHubError(
                                "HUB_SIZE_MISMATCH",
                                f"文件 {file_entry.path} 超出声明大小",
                            )
                        out.write(chunk)
                        if on_chunk is not None:
                            on_chunk(len(chunk))
        except ModelHubError:
            raise
        except url_error.HTTPError as exc:
            if exc.code == 416 and part_path.is_file():
                part_path.unlink(missing_ok=True)
            code = "HUB_AUTH_FAILED" if exc.code in (401, 403) else f"HUB_HTTP_{exc.code}"
            raise ModelHubError(code, f"下载 {file_entry.path} 失败（HTTP {exc.code}）") from None
        except (url_error.URLError, TimeoutError, ssl.SSLError, OSError) as exc:
            raise ModelHubError("HUB_NETWORK_ERROR", f"下载 {file_entry.path} 网络异常：{type(exc).__name__}") from None

        if part_path.stat().st_size != file_entry.bytes:
            raise ModelHubError("HUB_SIZE_MISMATCH", f"文件 {file_entry.path} 下载不完整")
        actual_sha = _sha256_file(part_path)
        if actual_sha != file_entry.sha256:
            part_path.unlink(missing_ok=True)
            raise ModelHubError("HUB_HASH_MISMATCH", f"文件 {file_entry.path} SHA-256 校验失败")
        part_path.replace(destination)


class ModelHubSyncService:
    """Background remote model sync coordinator with atomic staging and hot-switch callback."""

    def __init__(
        self,
        config: ModelHubConfig | None,
        catalog_dir: Path,
        *,
        on_snapshot: Callable[[ModelHubSnapshot], None] | None = None,
        on_bundle_ready: Callable[[str, bool], str] | None = None,
        client_factory: Callable[[ModelHubConfig], Any] | None = None,
        supported_contracts: frozenset[str] = SUPPORTED_REMOTE_RUNTIME_CONTRACTS,
        active_model_id_provider: Callable[[], str] | None = None,
    ) -> None:
        self._config = config
        self._catalog_dir = Path(catalog_dir)
        self._on_snapshot = on_snapshot
        self._on_bundle_ready = on_bundle_ready
        self._client_factory = client_factory or RemoteModelHubClient
        self._supported_contracts = frozenset(supported_contracts)
        self._active_model_id_provider = active_model_id_provider

        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._closed = False
        self._worker: threading.Thread | None = None

        if config is None:
            self._snapshot = ModelHubSnapshot(
                configured=False,
                enabled=False,
                state="unconfigured",
                status_text="未配置云端模型源（使用本地模型目录）",
                tone="neutral",
            )
        elif not config.enabled:
            self._snapshot = ModelHubSnapshot(
                configured=True,
                enabled=False,
                state="disabled",
                provider=config.provider,
                endpoint_display=sanitize_hub_endpoint(config.resolved_base_url()),
                status_text="云端模型同步已禁用",
                tone="neutral",
                auto_apply=bool(config.auto_apply_latest),
            )
        else:
            self._snapshot = ModelHubSnapshot(
                configured=True,
                enabled=True,
                state="idle",
                provider=config.provider,
                endpoint_display=sanitize_hub_endpoint(config.resolved_base_url()),
                status_text="云端模型源已配置，等待检查更新",
                tone="info",
                auto_apply=bool(config.auto_apply_latest),
            )

    def snapshot(self) -> ModelHubSnapshot:
        with self._lock:
            return self._snapshot

    def _update(self, **changes: Any) -> ModelHubSnapshot:
        with self._lock:
            base = self._snapshot.to_dict()
            base.update(changes)
            snap = ModelHubSnapshot(**base)
            self._snapshot = snap
            cb = self._on_snapshot
        if cb is not None:
            try:
                cb(snap)
            except Exception:
                pass
        return snap

    def notify_pending_switch_applied(self, model_id: str) -> None:
        """Clear pending-switch UI state once the controller completes deferred hot-switch."""
        with self._lock:
            if self._snapshot.pending_switch_model_id != model_id:
                return
        self._update(
            state="up_to_date",
            pending_switch_model_id="",
            status_text=f"云端模型已是最新：{model_id}",
            tone="success",
            progress=1.0,
        )

    def start_initial_sync(self) -> bool:
        """Trigger non-blocking startup check when configured and auto_check_on_startup is True."""
        if self._config is None or not self._config.enabled or not self._config.auto_check_on_startup:
            self._update()
            return False
        return self.check_and_sync(force=False)

    def check_and_sync(self, *, force: bool = False) -> bool:
        """Start an asynchronous remote index check and incremental download."""
        _ = force
        if self._config is None or not self._config.enabled:
            self._update()
            return False
        with self._lock:
            if self._closed:
                return False
            if self._worker is not None and self._worker.is_alive():
                return True
            worker = threading.Thread(
                target=self._run_sync,
                name="guance-model-hub-sync",
                daemon=True,
            )
            self._worker = worker
        worker.start()
        return True

    def sync_once(self) -> ModelHubSnapshot:
        """Synchronous single sync pass (useful for deterministic tests and CLI tools)."""
        self._run_sync()
        return self.snapshot()

    def _run_sync(self) -> None:
        config = self._config
        if config is None or not config.enabled or self._closed or self._cancel.is_set():
            return
        self._update(
            state="checking",
            status_text="正在检查云端最新模型…",
            tone="info",
            last_error="",
            progress=0.0,
        )
        checked_at = _utc_now_iso()
        try:
            client = self._client_factory(config)
            index = client.fetch_index()
            latest = index.find(index.latest_model_id)
            if latest is None:
                raise ModelHubError("HUB_INDEX_INVALID", "远端索引缺少最新模型条目")
            if latest.runtime_contract not in self._supported_contracts:
                raise ModelHubError(
                    "HUB_INCOMPATIBLE_CONTRACT",
                    f"远端模型 {latest.model_id} 需要新版软件（契约：{latest.runtime_contract}）",
                )

            self._catalog_dir.mkdir(parents=True, exist_ok=True)
            final_dir = self._catalog_dir / latest.bundle_dir
            already_present = _bundle_matches_remote_spec(final_dir, latest)
            reused_bytes = latest.total_bytes if already_present else 0
            downloaded_bytes = 0

            if not already_present:
                downloaded_bytes, reused_bytes = self._stage_and_promote(client, latest, checked_at)

            active_id = ""
            if callable(self._active_model_id_provider):
                try:
                    active_id = str(self._active_model_id_provider() or "")
                except Exception:
                    active_id = ""

            if already_present and active_id == latest.model_id:
                self._update(
                    state="up_to_date",
                    latest_model_id=latest.model_id,
                    pending_switch_model_id="",
                    status_text=f"云端模型已是最新：{latest.model_id}",
                    tone="success",
                    progress=1.0,
                    downloaded_bytes=0,
                    total_bytes=latest.total_bytes,
                    reused_bytes=latest.total_bytes,
                    last_error="",
                    last_checked_at=checked_at,
                )
                return

            apply_outcome = "ready"
            if callable(self._on_bundle_ready) and not self._closed:
                try:
                    apply_outcome = str(
                        self._on_bundle_ready(latest.model_id, bool(config.auto_apply_latest)) or "ready"
                    )
                except Exception:
                    apply_outcome = "ready"

            reuse_note = f"（本地复用 {_format_mb(reused_bytes)}）" if reused_bytes > 0 and not already_present else ""
            if apply_outcome == "deferred_after_game":
                self._update(
                    state="pending_switch",
                    latest_model_id=latest.model_id,
                    pending_switch_model_id=latest.model_id,
                    status_text=f"新模型 {latest.model_id} 已同步{reuse_note}，本局结束后自动切换",
                    tone="warning",
                    progress=1.0,
                    downloaded_bytes=downloaded_bytes,
                    total_bytes=latest.total_bytes,
                    reused_bytes=reused_bytes,
                    last_error="",
                    last_checked_at=checked_at,
                )
            elif apply_outcome in {"switched", "already_active"}:
                self._update(
                    state="up_to_date",
                    latest_model_id=latest.model_id,
                    pending_switch_model_id="",
                    status_text=f"已热更新至最新模型：{latest.model_id}{reuse_note}",
                    tone="success",
                    progress=1.0,
                    downloaded_bytes=downloaded_bytes,
                    total_bytes=latest.total_bytes,
                    reused_bytes=reused_bytes,
                    last_error="",
                    last_checked_at=checked_at,
                )
            else:
                self._update(
                    state="ready",
                    latest_model_id=latest.model_id,
                    pending_switch_model_id="",
                    status_text=f"已同步新模型 {latest.model_id}{reuse_note}，可在下拉框手动切换",
                    tone="info",
                    progress=1.0,
                    downloaded_bytes=downloaded_bytes,
                    total_bytes=latest.total_bytes,
                    reused_bytes=reused_bytes,
                    last_error="",
                    last_checked_at=checked_at,
                )
        except ModelHubError as exc:
            if exc.code == "HUB_CANCELLED" or self._closed:
                return
            self._update(
                state="error",
                status_text=str(exc),
                tone="warning",
                last_error=exc.code,
                last_checked_at=checked_at,
            )
        except Exception as exc:
            if self._closed:
                return
            self._update(
                state="error",
                status_text=f"云端模型同步异常：{type(exc).__name__}",
                tone="warning",
                last_error=type(exc).__name__,
                last_checked_at=checked_at,
            )

    def _stage_and_promote(
        self,
        client: Any,
        spec: ModelHubBundleEntry,
        checked_at: str,
    ) -> tuple[int, int]:
        staging_root = self._catalog_dir.parent / _STAGING_DIR_NAME
        staging_dir = staging_root / spec.bundle_dir
        staging_root.mkdir(parents=True, exist_ok=True)
        staging_dir.mkdir(parents=True, exist_ok=True)

        size_index = _index_local_files_by_size(self._catalog_dir)
        hash_cache: dict[Path, str] = {}
        total_bytes = max(1, spec.total_bytes)
        reused_bytes = 0
        downloaded_bytes = 0
        completed_bytes = 0
        last_reported_pct = -1

        def _publish_progress(force: bool = False) -> None:
            nonlocal last_reported_pct
            pct = min(99, int((completed_bytes * 100) / total_bytes))
            if not force and pct == last_reported_pct:
                return
            last_reported_pct = pct
            reuse_hint = f" · 复用 {_format_mb(reused_bytes)}" if reused_bytes > 0 else ""
            self._update(
                state="downloading",
                latest_model_id=spec.model_id,
                status_text=(
                    f"正在同步 {spec.model_id}：{pct}% "
                    f"({_format_mb(completed_bytes)} / {_format_mb(total_bytes)}{reuse_hint})"
                ),
                tone="info",
                progress=completed_bytes / float(total_bytes),
                downloaded_bytes=downloaded_bytes,
                total_bytes=spec.total_bytes,
                reused_bytes=reused_bytes,
                last_checked_at=checked_at,
            )

        # Clean up any unexpected files from a previous incompatible staging attempt.
        expected_rels = {entry.path for entry in spec.files}
        for existing in list(staging_dir.rglob("*")):
            if existing.is_file():
                rel = existing.relative_to(staging_dir).as_posix()
                if rel not in expected_rels and not (rel.endswith(".part") and rel[:-5] in expected_rels):
                    try:
                        existing.unlink()
                    except OSError:
                        pass

        # Step 1: reuse locally matching verified files first (instant, zero bandwidth).
        to_download: list[ModelHubFileEntry] = []
        for entry in spec.files:
            if self._cancel.is_set():
                raise ModelHubError("HUB_CANCELLED", "模型同步已取消")
            dest = staging_dir.joinpath(*entry.path.split("/"))
            if dest.is_file() and dest.stat().st_size == entry.bytes and _sha256_file(dest) == entry.sha256:
                reused_bytes += entry.bytes
                completed_bytes += entry.bytes
                continue
            local_match = _find_reusable_local_file(size_index, hash_cache, entry)
            if local_match is not None:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(local_match, dest)
                if dest.stat().st_size != entry.bytes or _sha256_file(dest) != entry.sha256:
                    dest.unlink(missing_ok=True)
                    to_download.append(entry)
                else:
                    reused_bytes += entry.bytes
                    completed_bytes += entry.bytes
            else:
                to_download.append(entry)

        _publish_progress(force=True)

        # Step 2: download only changed / missing files with Range resume.
        for entry in to_download:
            if self._cancel.is_set():
                raise ModelHubError("HUB_CANCELLED", "模型同步已取消")
            dest = staging_dir.joinpath(*entry.path.split("/"))

            def _on_chunk(delta: int) -> None:
                nonlocal downloaded_bytes, completed_bytes
                downloaded_bytes += delta
                completed_bytes = min(total_bytes, completed_bytes + delta)
                _publish_progress(force=False)

            client.download_file(
                spec.bundle_dir,
                entry,
                dest,
                cancel_event=self._cancel,
                on_chunk=_on_chunk,
            )

        # Step 3: fail-closed bundle integrity verification before atomic promotion.
        self._update(
            state="verifying",
            latest_model_id=spec.model_id,
            status_text=f"正在校验 {spec.model_id} 完整性…",
            tone="info",
            progress=0.99,
            downloaded_bytes=downloaded_bytes,
            total_bytes=spec.total_bytes,
            reused_bytes=reused_bytes,
            last_checked_at=checked_at,
        )
        validated = _validated_packaged_catalog_bundle(staging_dir)
        if not validated:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise ModelHubError("HUB_BUNDLE_INVALID", f"下载的模型包 {spec.model_id} 未通过完整性校验")

        final_dir = self._catalog_dir / spec.bundle_dir
        if final_dir.exists():
            if _bundle_matches_remote_spec(final_dir, spec):
                shutil.rmtree(staging_dir, ignore_errors=True)
                return downloaded_bytes, reused_bytes
            backup_dir = staging_root / f"{spec.bundle_dir}.old.{os.getpid()}"
            shutil.rmtree(backup_dir, ignore_errors=True)
            final_dir.rename(backup_dir)
            try:
                staging_dir.rename(final_dir)
            except OSError:
                if not final_dir.exists() and backup_dir.exists():
                    backup_dir.rename(final_dir)
                raise
            finally:
                shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            staging_dir.rename(final_dir)
        try:
            if staging_root.is_dir() and not any(staging_root.iterdir()):
                staging_root.rmdir()
        except OSError:
            pass
        return downloaded_bytes, reused_bytes

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cancel.set()
            worker = self._worker
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=1.5)


__all__ = [
    "ModelHubSyncService",
    "RemoteModelHubClient",
]
