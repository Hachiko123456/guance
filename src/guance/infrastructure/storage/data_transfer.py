"""Idempotent multi-machine dataset export and import service for Guance.

Packages privacy-safe, training-relevant assets into a verified standard ZIP
archive using only the Python standard library (zero extra dependencies for
frozen ``Guance.exe``):
  - Structured SQLite records (``sessions``, ``matches``, ``turn_telemetry``)
    serialized as canonical UTF-8 JSONL (WAL-safe, schema-version-independent).
  - Raw allowlisted WebSocket debug captures (``debug/captures/``) excluding
    any currently active live recording session.
  - Non-empty training trajectories (``training_data/episodes/``) and closed
    manifests (``training_data/manifests/``).

Guarantees:
  - Strict privacy firewall on BOTH export and import (never touches CA keys,
    certificates, cookies, authorization headers, logs, or preferences).
  - Zip-Slip, symlink, Zip-Bomb, and per-file SHA-256 verification BEFORE any
    local file or SQLite mutation.
  - Content-fingerprint incremental export watermarks (immune to clock skew and
    automatically re-exporting rows enriched by post-settlement/backfill).
  - Multi-dimensional idempotency: repeated imports, overlapping exports,
    self-imports, diamond A->B->C + A->C imports, monotonic match enrichment
    UPSERT, and capture path rewriting with conflict protection.
  - Atomic writes (``.tmp`` + ``os.replace``), rolling pre-import SQLite online
    backups, and single-transaction DB merge with rollback on failure.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
import threading
import time
from typing import Any
from uuid import uuid4
import zipfile

from guance.domain.table_economics import compute_table_economics
from .device import DeviceIdentity, load_or_create_device_identity, save_device_name
from .replays import (
    MAX_REPLAY_FILE_BYTES,
    replay_richness_score,
    validate_public_replay_document,
)
from .win_stats_repository import SqliteWinStatsStore

BUNDLE_SCHEMA = "guance-dataset-bundle-v1"
BUNDLE_SCHEMA_VERSION = 1

MAX_ARCHIVE_FILES = 100_000
MAX_SINGLE_FILE_BYTES = 512 * 1024 * 1024  # 512 MiB
MAX_TOTAL_UNCOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB
MAX_INCIDENT_IMAGE_BYTES = 16 * 1024 * 1024  # 16 MiB
MAX_HAND_CASE_ZIP_BYTES = 32 * 1024 * 1024  # 32 MiB
MAX_HAND_CASE_NESTED_BYTES = 64 * 1024 * 1024  # 64 MiB
MAX_HAND_CASE_NESTED_FILES = 256
MAX_ROLLING_BACKUPS = 3
_STREAM_CHUNK = 1 << 20  # 1 MiB

_ALLOWED_TOP_DIRS = frozenset({
    "db", "captures", "training_data", "replays", "incidents", "hand_cases",
})
_FORBIDDEN_SUFFIXES = frozenset({
    ".pem", ".key", ".cer", ".crt", ".der", ".p12", ".pfx", ".secret",
    ".exe", ".dll", ".pyd", ".bat", ".cmd", ".ps1", ".vbs", ".msi",
    ".case", ".onnx", ".pt", ".pth", ".ckpt", ".safetensors", ".npz",
})
_FORBIDDEN_PATH_TOKENS = frozenset({
    "mitmproxy", "preferences.json", "proxy-lease.json",
    "proxy-lease.journal.jsonl", ".hand-case-key", "device.json",
    "emqx_preset.json", "peer_sync.json", "peer_sync_preset.json",
})
_SECRET_LINE_MARKERS = (
    b"-----begin private key-----",
    b"-----begin rsa private key-----",
    b"authorization: bearer ",
    b"cookie:",
)

_SESSION_COLUMNS: tuple[str, ...] = (
    "session_id", "started_at", "ended_at", "app_version", "screen_info",
    "note", "device_id", "device_name",
)

_MATCH_COLUMNS: tuple[str, ...] = (
    "session_id", "game_id", "started_at", "ended_at", "model_id", "model_version",
    "model_sha256", "level", "room_tag", "room_ticket", "room_base_score", "room_cap",
    "won", "grade_delta", "tier", "my_seat", "my_rank", "partner_rank",
    "first_seat", "first_seat_rel", "finish_ranks",
    "my_bean_delta", "net_bean_delta", "my_double_mult",
    "partner_double_mult", "opp_left_double_mult", "opp_right_double_mult",
    "my_effective_mult", "max_risk_beans",
    "table_double_mults", "table_bean_deltas", "table_settle_flags",
    "grade_multiplier", "table_multiplier", "double_factor", "server_duration_s",
    "play_mode", "autoplay_used", "autoplay_plays", "autoplay_passes",
    "autoplay_no_double", "autoplay_double", "double_mode", "double_decision",
    "double_reason", "opening_strength", "autoplay_pauses", "deferred_turns",
    "my_hosted_actions", "partner_hosted_actions", "opp_hosted_actions",
    "my_team_bombs", "opp_team_bombs", "total_actions", "total_tricks",
    "episode_id", "capture_rel_path", "replay_rel_path", "strategy_snapshot",
    "device_id", "device_name", "archived",
)

_TELEMETRY_COLUMNS: tuple[str, ...] = (
    "session_id", "game_id", "state_version", "recorded_at", "trick",
    "is_free_lead", "hand_size", "model_id", "advice_status", "defer_code",
    "top1_kind", "top1_cards", "top1_labels", "top1_score", "top1_top2_gap",
    "candidates_json", "elapsed_ms", "autoplay_action",
    "autoplay_pause_reason", "pause_detail", "device_id",
)

_MODEL_META_COLUMNS: tuple[str, ...] = (
    "model_id", "provider", "backend", "runtime", "model_version",
    "training_version", "encoding_version", "algorithm", "architecture",
    "artifact_sha256", "artifact_bytes", "classification", "updated_at",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_DEVICE_ID_RE = re.compile(r"^[0-9a-f]{8,64}$")
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_HAND_CASE_PNG_RE = re.compile(r"^frames/[0-9a-f]{64}\.png$")
_ACTIVE_PLAY_INCIDENT_MARKERS = (
    "turn_wait_stalled",
    "pause_selection_failed",
    "pause_ack_timeout",
)


class DataTransferError(RuntimeError):
    """Raised when a dataset archive fails validation or safe transfer."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_STREAM_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_and_scan_file(path: Path, label: str) -> str:
    """Compute SHA-256 while scanning for forbidden secret markers across chunk boundaries."""
    digest = hashlib.sha256()
    tail = b""
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_STREAM_CHUNK), b""):
            digest.update(chunk)
            _check_secret_bytes(tail + chunk, label)
            tail = chunk[-64:]
    return digest.hexdigest()


def _check_secret_bytes(raw: bytes, label: str) -> None:
    lowered = raw.lower()
    for marker in _SECRET_LINE_MARKERS:
        if marker in lowered:
            raise DataTransferError(f"隐私安全拦截：检测到禁止传输的敏感内容 ({label})")


def _validate_archive_member_path(name: str) -> PurePosixPath:
    if not name or "\x00" in name or "\\" in name:
        raise DataTransferError(f"压缩包包含非法路径：{name!r}")
    if name.startswith("/") or (len(name) >= 2 and name[1] == ":"):
        raise DataTransferError(f"压缩包包含绝对路径或盘符：{name!r}")
    rel = PurePosixPath(name)
    if rel.is_absolute() or not rel.parts:
        raise DataTransferError(f"压缩包路径无效：{name!r}")
    for part in rel.parts:
        if part in {"", ".", ".."} or ":" in part:
            raise DataTransferError(f"压缩包包含路径穿越片段：{name!r}")
    lowered_parts = {p.lower() for p in rel.parts}
    if lowered_parts & _FORBIDDEN_PATH_TOKENS:
        raise DataTransferError(f"压缩包包含禁止导入的本机敏感文件：{name!r}")
    if rel.suffix.lower() in _FORBIDDEN_SUFFIXES:
        raise DataTransferError(f"压缩包包含禁止导入的文件类型：{name!r}")
    if rel.as_posix() in {"manifest.json", "SHA256SUMS"}:
        return rel
    if rel.parts[0] not in _ALLOWED_TOP_DIRS:
        raise DataTransferError(f"压缩包包含未授权的顶层目录：{name!r}")
    return rel


def _is_zip_symlink(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0o170000
    return stat.S_ISLNK(mode)


def _rewrite_origin_rel_for_target(
    raw_rel: str,
    *,
    strip_prefix: str,
    origin_device_id: str,
    local_device_id: str,
) -> str:
    """Shared path rewriter for device-namespaced capture & replay relative paths."""
    text = str(raw_rel or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    if strip_prefix and text.startswith(strip_prefix):
        text = text[len(strip_prefix):]
    norm = text.strip("/")
    if not norm:
        return ""
    parts = PurePosixPath(norm).parts
    if not parts or any(p in {"", ".", ".."} for p in parts):
        return ""
    if parts[0] == "imported" and len(parts) >= 3:
        origin_short = parts[1].lower()
        rest = parts[2:]
    else:
        origin_short = origin_device_id[:8].lower() if origin_device_id else ""
        rest = parts
    if not rest:
        return ""
    if origin_device_id and local_device_id and origin_device_id == local_device_id:
        return PurePosixPath(*rest).as_posix()
    if origin_short and local_device_id and origin_short == local_device_id[:8].lower():
        return PurePosixPath(*rest).as_posix()
    if not origin_short:
        return PurePosixPath(*rest).as_posix()
    return PurePosixPath("imported", origin_short, *rest).as_posix()


def _rewrite_capture_rel_for_target(
    raw_rel: str,
    *,
    origin_device_id: str,
    local_device_id: str,
) -> str:
    return _rewrite_origin_rel_for_target(
        raw_rel,
        strip_prefix="debug/captures/",
        origin_device_id=origin_device_id,
        local_device_id=local_device_id,
    )


def _rewrite_replay_rel_for_target(
    raw_rel: str,
    *,
    origin_device_id: str,
    local_device_id: str,
) -> str:
    return _rewrite_origin_rel_for_target(
        raw_rel,
        strip_prefix="replays/",
        origin_device_id=origin_device_id,
        local_device_id=local_device_id,
    )


def redact_incident_jpeg_bytes(raw_bytes: bytes, *, filename: str = "") -> bytes:
    """Deterministically mask PII zones (titlebar, WeChat sidebar, player avatars/nicknames).

    Fails closed (raises ``DataTransferError``) if OpenCV/NumPy are unavailable or the
    image cannot be decoded/re-encoded — never allows unredacted incident JPEGs to export.
    """
    if not raw_bytes or len(raw_bytes) > MAX_INCIDENT_IMAGE_BYTES or raw_bytes[:2] != b"\xff\xd8":
        raise DataTransferError(f"异常现场图格式无效或超出大小上限：{filename or '<bytes>'}")
    try:
        import cv2
        import numpy as np
    except Exception as exc:
        raise DataTransferError(
            "缺少图像脱敏组件 (OpenCV/NumPy)，已安全拒绝导出未脱敏的异常现场图。"
        ) from exc

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        raise DataTransferError(f"异常现场图解码失败，已安全拒绝导出：{filename or '<bytes>'}")
    h, w = int(img.shape[0]), int(img.shape[1])
    if min(h, w) < 120:
        raise DataTransferError(f"异常现场图尺寸异常（{w}x{h}），已安全拒绝导出：{filename or '<bytes>'}")

    masked = img.copy()
    fill_bgr = (22, 26, 32)
    border_bgr = (46, 56, 68)

    # 1. Mask top WeChat window titlebar.
    expected_16_9_h = int(round(w * 9.0 / 16.0))
    if h > expected_16_9_h + 4:
        bar_h = min(max(0, h - expected_16_9_h), int(round(h * 0.14)))
    else:
        bar_h = min(max(24, int(round(h * 0.068))), 56)
    if bar_h > 0:
        masked[0:bar_h, 0:w] = fill_bgr

    # 2. Detect & mask expanded WeChat left sidebar when window is wider than 16:9.
    gh = max(1, h - bar_h)
    expected_gw = int(round(gh * 16.0 / 9.0))
    if w > expected_gw + 20:
        gx = max(0, w - expected_gw)
        masked[bar_h:h, 0:gx] = fill_bgr
        gw = w - gx
    else:
        gx = 0
        gw = w
    gy = bar_h

    def _mask_norm(x0: float, y0: float, x1: float, y1: float) -> None:
        px0 = max(gx, min(w, gx + int(round(gw * x0))))
        px1 = max(gx, min(w, gx + int(round(gw * x1))))
        py0 = max(gy, min(h, gy + int(round(gh * y0))))
        py1 = max(gy, min(h, gy + int(round(gh * y1))))
        if px1 > px0 and py1 > py0:
            masked[py0:py1, px0:px1] = fill_bgr
            cv2.rectangle(masked, (px0, py0), (px1 - 1, py1 - 1), border_bgr, 1)

    # 3. Always mask all 4 seat avatar/nickname plates + top-left lobby profile plate.
    _mask_norm(0.00, 0.00, 0.24, 0.11)  # top-left profile / room header
    _mask_norm(0.00, 0.18, 0.14, 0.48)  # left seat avatar + nickname
    _mask_norm(0.28, 0.00, 0.58, 0.14)  # top partner avatar + nickname
    _mask_norm(0.86, 0.18, 1.00, 0.48)  # right seat avatar + nickname
    _mask_norm(0.00, 0.66, 0.14, 0.90)  # bottom-left self avatar + nickname

    # 4. Mask settlement / non-active-play player-list avatar+nickname column
    #    (preserves rank column on the left, beans/mults on right, and bottom rematch/switch buttons).
    fname_lower = str(filename or "").lower()
    is_active_play_only = any(m in fname_lower for m in _ACTIVE_PLAY_INCIDENT_MARKERS)
    if not is_active_play_only:
        _mask_norm(0.44, 0.20, 0.68, 0.77)

    ok, encoded = cv2.imencode(".jpg", masked, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    if not ok or encoded is None:
        raise DataTransferError(f"异常现场图脱敏重编码失败：{filename or '<bytes>'}")
    out_bytes = bytes(encoded.tobytes())
    if len(out_bytes) > MAX_INCIDENT_IMAGE_BYTES or out_bytes[:2] != b"\xff\xd8":
        raise DataTransferError(f"脱敏后的异常现场图校验失败：{filename or '<bytes>'}")
    return out_bytes


def _validate_nested_hand_case_zip(raw_bytes: bytes, label: str) -> None:
    """Strictly verify a portable sanitized hand-case ZIP (no Zip-Slip, symlinks, or keys)."""
    if not raw_bytes or len(raw_bytes) > MAX_HAND_CASE_ZIP_BYTES:
        raise DataTransferError(f"手牌案例包大小非法或超限：{label}")
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes), mode="r")
    except zipfile.BadZipFile as exc:
        raise DataTransferError(f"手牌案例包不是有效的 ZIP：{label}") from exc

    with zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if not infos or len(infos) > MAX_HAND_CASE_NESTED_FILES:
            raise DataTransferError(f"手牌案例包文件数量异常：{label}")
        total_bytes = 0
        seen: set[str] = set()
        for info in infos:
            if _is_zip_symlink(info):
                raise DataTransferError(f"手牌案例包包含禁止的符号链接：{label}:{info.filename}")
            name = info.filename
            if not name or "\x00" in name or "\\" in name or name.startswith("/"):
                raise DataTransferError(f"手牌案例包包含非法路径：{label}:{name!r}")
            rel = PurePosixPath(name)
            if rel.is_absolute() or any(p in {"", ".", ".."} or ":" in p for p in rel.parts):
                raise DataTransferError(f"手牌案例包包含路径穿越：{label}:{name!r}")
            lowered_parts = {p.lower() for p in rel.parts}
            if lowered_parts & _FORBIDDEN_PATH_TOKENS or rel.suffix.lower() in _FORBIDDEN_SUFFIXES:
                raise DataTransferError(f"手牌案例包包含禁止文件：{label}:{name!r}")
            posix = rel.as_posix()
            if posix in seen:
                raise DataTransferError(f"手牌案例包包含重复条目：{label}:{posix}")
            seen.add(posix)
            if posix not in {"manifest.json", "source.json", "events.jsonl", "summary.json", "摘要.txt"} and not _HAND_CASE_PNG_RE.match(posix):
                raise DataTransferError(f"手牌案例包包含未授权成员：{label}:{posix}")
            member_raw = zf.read(info)
            total_bytes += len(member_raw)
            if total_bytes > MAX_HAND_CASE_NESTED_BYTES:
                raise DataTransferError(f"手牌案例包解压总大小超限：{label}")
            if not posix.endswith(".png"):
                _check_secret_bytes(member_raw, f"{label}:{posix}")

        if not {"manifest.json", "source.json", "events.jsonl"}.issubset(seen):
            raise DataTransferError(f"手牌案例包缺少核心元数据文件：{label}")
        try:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DataTransferError(f"手牌案例 manifest.json 解析失败：{label}") from exc
        if not isinstance(manifest, dict) or (manifest.get("schema"), manifest.get("schema_version")) not in {
            ("guance.hand-case.v1", 1),
            ("guance.hand-case.v2", 2),
        }:
            raise DataTransferError(f"手牌案例 schema 不受支持：{label}")


def _validate_jpeg_bytes(raw_bytes: bytes, label: str) -> None:
    if not raw_bytes or len(raw_bytes) > MAX_INCIDENT_IMAGE_BYTES:
        raise DataTransferError(f"异常现场图大小非法或超限：{label}")
    if raw_bytes[:2] != b"\xff\xd8" or b"\xff\xd9" not in raw_bytes[-64:]:
        raise DataTransferError(f"异常现场图不是有效的 JPEG 文件：{label}")


def _namespace_session_id(session_id: str, *, origin_device_id: str, local_device_id: str) -> str:
    """Preserve UUID-scoped desktop-* session IDs; namespace legacy static IDs from remote PCs."""
    sid = str(session_id or "").strip()
    if not sid:
        return ""
    if sid.startswith("desktop-"):
        return sid
    if not origin_device_id:
        return sid
    prefix = f"{origin_device_id[:8]}:"
    if origin_device_id == local_device_id:
        return sid[len(prefix):] if sid.startswith(prefix) else sid
    if sid.startswith(prefix):
        return sid
    return f"{prefix}{sid}"


def _parse_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool) or val == "":
        return None
    try:
        num = float(val)
        return num if num == num and abs(num) != float("inf") else None
    except (TypeError, ValueError):
        return None


def _read_capture_closed_flag(capture_dir: Path) -> bool:
    status_path = capture_dir / "capture_status.json"
    if not status_path.is_file():
        return False
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and str(data.get("state", "")).lower() == "closed"
    except (OSError, ValueError):
        return False


def _read_manifest_closed_flag(manifest_path: Path) -> bool:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False
        status = str(data.get("status", data.get("state", ""))).strip().lower()
        return status != "open"
    except (OSError, ValueError):
        return False


def _match_row_fingerprint(row_dict: Mapping[str, Any]) -> str:
    return _sha256_bytes(_canonical_json(row_dict).encode("utf-8"))


class DataTransferService:
    """Thread-safe one-click export and idempotent merge/import coordinator."""

    def __init__(
        self,
        *,
        data_dir: Path | str,
        config_dir: Path | str,
        exports_dir: Path | str,
        store: SqliteWinStatsStore,
        active_capture_dir_provider: Callable[[], Path | None] | None = None,
        app_version: str = "0.1.0",
    ) -> None:
        self._data_dir = Path(data_dir).resolve()
        self._config_dir = Path(config_dir).resolve()
        self._exports_dir = Path(exports_dir).resolve()
        self._store = store
        self._active_capture_dir_provider = active_capture_dir_provider
        self._app_version = str(app_version or "0.1.0")
        self._op_lock = threading.Lock()
        self._identity = load_or_create_device_identity(self._config_dir)
        self._store.bind_local_device(self._identity.device_id, self._identity.device_name)

    @property
    def identity(self) -> DeviceIdentity:
        return self._identity

    @property
    def exports_dir(self) -> Path:
        return self._exports_dir

    def rename_device(self, new_name: str) -> DeviceIdentity:
        with self._op_lock:
            self._identity = save_device_name(self._config_dir, new_name)
            self._store.bind_local_device(self._identity.device_id, self._identity.device_name)
            return self._identity

    def set_active_capture_dir_provider(
        self, provider: Callable[[], Path | None] | None
    ) -> None:
        self._active_capture_dir_provider = provider

    def _active_capture_dir(self) -> Path | None:
        if self._active_capture_dir_provider is None:
            return None
        try:
            raw = self._active_capture_dir_provider()
            return Path(raw).resolve() if raw is not None else None
        except Exception:
            return None

    def _captures_root(self) -> Path:
        return self._data_dir / "debug" / "captures"

    def _training_root(self) -> Path:
        return self._data_dir / "training_data"

    def _replays_root(self) -> Path:
        return self._data_dir / "replays"

    def _incidents_root(self) -> Path:
        return self._data_dir / "diagnostics" / "autoplay_incidents"

    def _hand_cases_root(self) -> Path:
        return self._data_dir / "hand-cases"

    def _catalog_root(self) -> Path:
        return self._data_dir / "models" / "catalog"

    def _discover_captures(
        self, *, include_imported: bool
    ) -> tuple[list[dict[str, Any]], int]:
        """Discover exportable capture session directories (skipping live active recording)."""
        root = self._captures_root()
        if not root.is_dir():
            return [], 0
        active_dir = self._active_capture_dir()
        discovered: list[dict[str, Any]] = []
        skipped_active = 0

        def _collect_one(cap_dir: Path, *, origin_device_id: str, origin_name: str, capture_id: str) -> None:
            nonlocal skipped_active
            resolved = cap_dir.resolve()
            if active_dir is not None and resolved == active_dir:
                skipped_active += 1
                return
            if not _SAFE_SEGMENT_RE.match(capture_id):
                return
            files = sorted(p for p in resolved.rglob("*") if p.is_file())
            if not files:
                return
            rel_files: list[tuple[str, Path, str, int]] = []
            frames_sha = ""
            for f in files:
                rel = f.relative_to(resolved).as_posix()
                if f.suffix.lower() in _FORBIDDEN_SUFFIXES:
                    continue
                sha = _sha256_and_scan_file(f, f"captures/{capture_id}/{rel}")
                size = f.stat().st_size
                rel_files.append((rel, f, sha, size))
                if rel == "frames.jsonl":
                    frames_sha = sha
            if not rel_files:
                return
            fp_src = "\n".join(f"{rel}:{sha}" for rel, _, sha, _ in rel_files)
            origin_short = origin_device_id[:8].lower()
            discovered.append({
                "key": f"{origin_short}/{capture_id}",
                "origin_device_id": origin_device_id,
                "origin_device_name": origin_name,
                "origin_short": origin_short,
                "capture_id": capture_id,
                "closed": _read_capture_closed_flag(resolved),
                "frames_sha256": frames_sha,
                "fingerprint": _sha256_bytes(fp_src.encode("utf-8")),
                "files": rel_files,
            })

        for entry in sorted(root.iterdir()):
            if not entry.is_dir():
                continue
            if entry.name == "imported":
                if not include_imported:
                    continue
                for origin_dir in sorted(entry.iterdir()):
                    if not origin_dir.is_dir() or not _DEVICE_ID_RE.match(origin_dir.name.lower()):
                        continue
                    for cap_dir in sorted(origin_dir.iterdir()):
                        if cap_dir.is_dir():
                            _collect_one(
                                cap_dir,
                                origin_device_id=origin_dir.name.lower(),
                                origin_name="",
                                capture_id=cap_dir.name,
                            )
            else:
                _collect_one(
                    entry,
                    origin_device_id=self._identity.device_id,
                    origin_name=self._identity.device_name,
                    capture_id=entry.name,
                )
        return discovered, skipped_active

    def _discover_training_files(self) -> list[tuple[str, Path, str, int]]:
        """Discover non-empty episodes and closed manifests under training_data/."""
        root = self._training_root()
        if not root.is_dir():
            return []
        collected: list[tuple[str, Path, str, int]] = []
        ep_dir = root / "episodes"
        if ep_dir.is_dir():
            for f in sorted(ep_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() != ".jsonl":
                    continue
                size = f.stat().st_size
                if size <= 0:
                    continue
                collected.append(
                    (f"episodes/{f.name}", f, _sha256_and_scan_file(f, f"training_data/episodes/{f.name}"), size)
                )
        man_dir = root / "manifests"
        if man_dir.is_dir():
            for f in sorted(man_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() != ".json":
                    continue
                if not _read_manifest_closed_flag(f):
                    continue
                size = f.stat().st_size
                if size <= 0:
                    continue
                collected.append(
                    (f"manifests/{f.name}", f, _sha256_and_scan_file(f, f"training_data/manifests/{f.name}"), size)
                )
        return collected

    def _discover_replays(
        self, *, include_imported: bool
    ) -> list[dict[str, Any]]:
        """Discover validated privacy-safe public replay JSON files under replays/."""
        root = self._replays_root()
        if not root.is_dir():
            return []
        collected: list[dict[str, Any]] = []

        def _collect_session_dir(sess_dir: Path, *, origin_device_id: str) -> None:
            origin_short = origin_device_id[:8].lower()
            sess_name = sess_dir.name
            if not _SAFE_SEGMENT_RE.match(sess_name):
                return
            for f in sorted(sess_dir.iterdir()):
                if f.is_symlink() or not f.is_file() or f.suffix.lower() != ".json":
                    continue
                if not _SAFE_SEGMENT_RE.match(f.name):
                    continue
                size = f.stat().st_size
                if size <= 0 or size > MAX_REPLAY_FILE_BYTES:
                    continue
                raw = f.read_bytes()
                label = f"replays/{origin_short}/{sess_name}/{f.name}"
                _check_secret_bytes(raw, label)
                try:
                    doc = json.loads(raw.decode("utf-8"))
                    validate_public_replay_document(doc)
                except (UnicodeDecodeError, ValueError) as exc:
                    raise DataTransferError(f"牌谱文件校验失败，已拒绝导出 ({label}): {exc}") from exc
                sha = _sha256_bytes(raw)
                collected.append({
                    "key": f"{origin_short}/{sess_name}/{f.name}",
                    "origin_device_id": origin_device_id,
                    "origin_short": origin_short,
                    "rel_inner": f"{sess_name}/{f.name}",
                    "path": f,
                    "sha256": sha,
                    "bytes": len(raw),
                })

        for entry in sorted(root.iterdir()):
            if entry.is_symlink() or not entry.is_dir():
                continue
            if entry.name == "imported":
                if not include_imported:
                    continue
                for origin_dir in sorted(entry.iterdir()):
                    if origin_dir.is_symlink() or not origin_dir.is_dir():
                        continue
                    if not _DEVICE_ID_RE.match(origin_dir.name.lower()):
                        continue
                    for sess_dir in sorted(origin_dir.iterdir()):
                        if not sess_dir.is_symlink() and sess_dir.is_dir():
                            _collect_session_dir(sess_dir, origin_device_id=origin_dir.name.lower())
            else:
                _collect_session_dir(entry, origin_device_id=self._identity.device_id)
        return collected

    def _discover_incidents(
        self, *, include_imported: bool
    ) -> list[dict[str, Any]]:
        """Discover autoplay incident JPEGs and deterministically redact PII before export."""
        root = self._incidents_root()
        if not root.is_dir():
            return []
        collected: list[dict[str, Any]] = []

        def _collect_jpg(path: Path, *, origin_device_id: str, already_imported: bool) -> None:
            if path.is_symlink() or not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg"}:
                return
            if not _SAFE_SEGMENT_RE.match(path.name):
                return
            raw = path.read_bytes()
            if len(raw) <= 0 or len(raw) > MAX_INCIDENT_IMAGE_BYTES:
                return
            origin_short = origin_device_id[:8].lower()
            # Local raw incident JPEGs MUST always pass deterministic PII redaction;
            # imported ones are also re-verified as valid JPEGs (and already redacted on origin).
            payload = raw if already_imported else redact_incident_jpeg_bytes(raw, filename=path.name)
            _validate_jpeg_bytes(payload, f"incidents/{origin_short}/{path.name}")
            src_sha = _sha256_bytes(raw)
            out_sha = _sha256_bytes(payload)
            collected.append({
                "key": f"{origin_short}/{path.name}",
                "origin_short": origin_short,
                "filename": path.name,
                "source_sha256": src_sha,
                "payload": payload,
                "sha256": out_sha,
                "bytes": len(payload),
            })

        for entry in sorted(root.iterdir()):
            if entry.is_symlink():
                continue
            if entry.is_dir() and entry.name == "imported":
                if not include_imported:
                    continue
                for origin_dir in sorted(entry.iterdir()):
                    if origin_dir.is_symlink() or not origin_dir.is_dir():
                        continue
                    if not _DEVICE_ID_RE.match(origin_dir.name.lower()):
                        continue
                    for img in sorted(origin_dir.iterdir()):
                        _collect_jpg(img, origin_device_id=origin_dir.name.lower(), already_imported=True)
            elif entry.is_file():
                _collect_jpg(entry, origin_device_id=self._identity.device_id, already_imported=False)
        return collected

    def _discover_hand_cases(
        self, *, include_imported: bool
    ) -> list[dict[str, Any]]:
        """Export local .case files via HandCaseStore portable sanitized ZIPs (never .hand-case-key)."""
        root = self._hand_cases_root()
        if not root.is_dir():
            return []
        collected: list[dict[str, Any]] = []
        origin_short = self._identity.short_id.lower()

        local_case_files = [
            p for p in sorted(root.glob("hc-*.case"))
            if p.is_file() and not p.is_symlink()
        ]
        if local_case_files:
            from guance.infrastructure.hand_cases import HandCaseStore

            store = HandCaseStore(root)
            try:
                for entry in store.list_cases():
                    cid = str(entry.get("id") or "").strip()
                    if not cid or not _SAFE_SEGMENT_RE.match(cid):
                        continue
                    try:
                        portable_bytes = store.portable_async(cid).result()
                    except Exception:
                        continue
                    label = f"hand_cases/{origin_short}/{cid}.zip"
                    _validate_nested_hand_case_zip(portable_bytes, label)
                    sha = _sha256_bytes(portable_bytes)
                    collected.append({
                        "key": f"{origin_short}/{cid}.zip",
                        "origin_short": origin_short,
                        "filename": f"{cid}.zip",
                        "payload": portable_bytes,
                        "sha256": sha,
                        "bytes": len(portable_bytes),
                    })
            finally:
                store.close()

        imported_dir = root / "imported"
        if include_imported and imported_dir.is_dir() and not imported_dir.is_symlink():
            for origin_dir in sorted(imported_dir.iterdir()):
                if origin_dir.is_symlink() or not origin_dir.is_dir():
                    continue
                if not _DEVICE_ID_RE.match(origin_dir.name.lower()):
                    continue
                imp_short = origin_dir.name.lower()[:8]
                for zpath in sorted(origin_dir.glob("*.zip")):
                    if zpath.is_symlink() or not zpath.is_file() or not _SAFE_SEGMENT_RE.match(zpath.name):
                        continue
                    raw = zpath.read_bytes()
                    label = f"hand_cases/{imp_short}/{zpath.name}"
                    _validate_nested_hand_case_zip(raw, label)
                    sha = _sha256_bytes(raw)
                    collected.append({
                        "key": f"{imp_short}/{zpath.name}",
                        "origin_short": imp_short,
                        "filename": zpath.name,
                        "payload": raw,
                        "sha256": sha,
                        "bytes": len(raw),
                    })
        return collected

    def _collect_model_metadata_rows(
        self,
        *,
        db_rows: list[dict[str, Any]],
        referenced_model_ids: set[str],
    ) -> list[dict[str, Any]]:
        """Build lightweight model metadata snapshot from DB + catalog manifests (ZERO weights)."""
        by_id: dict[str, dict[str, Any]] = {}
        for row in db_rows:
            mid = str(row.get("model_id") or "").strip()
            if not mid:
                continue
            by_id[mid] = {col: row.get(col) for col in _MODEL_META_COLUMNS}

        catalog_root = self._catalog_root()
        if catalog_root.is_dir():
            for bundle_dir in sorted(p for p in catalog_root.iterdir() if p.is_dir() and not p.is_symlink()):
                man_path = bundle_dir / "manifest.json"
                if not man_path.is_file() or man_path.is_symlink():
                    continue
                try:
                    man = json.loads(man_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(man, dict):
                    continue
                mid = str(man.get("model_id") or bundle_dir.name).strip()[:128]
                if not mid:
                    continue
                if referenced_model_ids and mid not in referenced_model_ids and mid not in by_id:
                    continue
                raw_artifact = man.get("artifact")
                artifact = raw_artifact if isinstance(raw_artifact, dict) else {}
                artifact_bytes = _parse_int_or_none(
                    man.get("artifact_bytes")
                    or artifact.get("bytes")
                    or artifact.get("size_bytes")
                )
                if artifact_bytes is None:
                    rel_w = (
                        raw_artifact.strip()
                        if isinstance(raw_artifact, str)
                        else str(artifact.get("path") or "").strip()
                    )
                    if rel_w:
                        wpath = (bundle_dir / rel_w).resolve()
                        try:
                            if wpath.is_file() and wpath.is_relative_to(bundle_dir.resolve()):
                                artifact_bytes = int(wpath.stat().st_size)
                        except OSError:
                            artifact_bytes = None
                entry = {
                    "model_id": mid,
                    "provider": str(man.get("provider") or "").strip()[:64],
                    "backend": str(man.get("backend") or "").strip()[:64],
                    "runtime": str(man.get("runtime") or "").strip()[:64],
                    "model_version": str(man.get("model_version") or "").strip()[:128],
                    "training_version": str(man.get("training_version") or "").strip()[:128],
                    "encoding_version": str(man.get("encoding_version") or "").strip()[:128],
                    "algorithm": str(man.get("algorithm") or "").strip()[:128],
                    "architecture": str(man.get("architecture") or "").strip()[:128],
                    "artifact_sha256": str(
                        man.get("artifact_sha256")
                        or artifact.get("sha256")
                        or man.get("model_sha256")
                        or ""
                    ).strip().lower()[:64],
                    "artifact_bytes": artifact_bytes,
                    "classification": str(man.get("classification") or "").strip()[:64],
                    "updated_at": str(man.get("created_at") or "").strip() or _utc_now(),
                }
                existing = by_id.get(mid)
                if existing is None:
                    by_id[mid] = entry
                else:
                    merged = dict(existing)
                    for col in _MODEL_META_COLUMNS:
                        if col == "artifact_bytes":
                            if merged.get(col) is None and entry.get(col) is not None:
                                merged[col] = entry[col]
                        elif not str(merged.get(col) or "").strip() and str(entry.get(col) or "").strip():
                            merged[col] = entry[col]
                    by_id[mid] = merged

        if referenced_model_ids:
            out = [by_id[mid] for mid in sorted(by_id) if mid in referenced_model_ids or mid in {r.get("model_id") for r in db_rows}]
        else:
            out = [by_id[mid] for mid in sorted(by_id)]
        return out

    def status_summary(self) -> dict[str, Any]:
        """Return compact, privacy-safe summary of local data and transfer history."""
        db = self._store.database
        local_matches = 0
        imported_matches = 0
        remote_devices = 0
        last_export: dict[str, Any] | None = None
        last_import: dict[str, Any] | None = None
        if not db.closed:
            with db.lock:
                row = db.conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(CASE WHEN TRIM(imported_from) = '' THEN 1 ELSE 0 END), 0) AS local_cnt,
                        COALESCE(SUM(CASE WHEN TRIM(imported_from) != '' THEN 1 ELSE 0 END), 0) AS imp_cnt,
                        COUNT(DISTINCT CASE WHEN TRIM(imported_from) != '' AND TRIM(device_id) != '' THEN device_id END) AS remote_devs
                    FROM matches
                    WHERE archived = 0
                    """
                ).fetchone()
                if row is not None:
                    local_matches = int(row["local_cnt"] or 0)
                    imported_matches = int(row["imp_cnt"] or 0)
                    remote_devices = int(row["remote_devs"] or 0)
                for direction in ("export", "import"):
                    hrow = db.conn.execute(
                        """
                        SELECT bundle_id, mode, source_name, archive_name, recorded_at, summary_json
                        FROM data_sync_history
                        WHERE direction = ?
                        ORDER BY id DESC
                        LIMIT 1
                        """,
                        (direction,),
                    ).fetchone()
                    if hrow is not None:
                        try:
                            s_obj = json.loads(str(hrow["summary_json"] or "{}"))
                        except ValueError:
                            s_obj = {}
                        rec = {
                            "bundle_id": str(hrow["bundle_id"] or ""),
                            "mode": str(hrow["mode"] or ""),
                            "source_name": str(hrow["source_name"] or ""),
                            "archive_name": str(hrow["archive_name"] or ""),
                            "recorded_at": str(hrow["recorded_at"] or ""),
                            "summary": s_obj if isinstance(s_obj, dict) else {},
                        }
                        if direction == "export":
                            last_export = rec
                        else:
                            last_import = rec

        captures_root = self._captures_root()
        local_captures = 0
        imported_captures = 0
        if captures_root.is_dir():
            for entry in captures_root.iterdir():
                if not entry.is_dir():
                    continue
                if entry.name == "imported":
                    for sub in entry.iterdir():
                        if sub.is_dir():
                            imported_captures += sum(1 for c in sub.iterdir() if c.is_dir())
                else:
                    local_captures += 1

        ep_dir = self._training_root() / "episodes"
        nonempty_episodes = (
            sum(1 for f in ep_dir.iterdir() if f.is_file() and f.suffix.lower() == ".jsonl" and f.stat().st_size > 0)
            if ep_dir.is_dir()
            else 0
        )

        replays_root = self._replays_root()
        local_replays = 0
        imported_replays = 0
        if replays_root.is_dir():
            for entry in replays_root.iterdir():
                if entry.is_symlink() or not entry.is_dir():
                    continue
                if entry.name == "imported":
                    for origin_dir in entry.iterdir():
                        if origin_dir.is_dir() and not origin_dir.is_symlink():
                            for sess_dir in origin_dir.iterdir():
                                if sess_dir.is_dir() and not sess_dir.is_symlink():
                                    imported_replays += sum(
                                        1 for f in sess_dir.iterdir()
                                        if f.is_file() and f.suffix.lower() == ".json"
                                    )
                else:
                    local_replays += sum(
                        1 for f in entry.iterdir()
                        if f.is_file() and f.suffix.lower() == ".json"
                    )

        inc_root = self._incidents_root()
        local_incidents = 0
        imported_incidents = 0
        if inc_root.is_dir():
            for entry in inc_root.iterdir():
                if entry.is_symlink():
                    continue
                if entry.is_dir() and entry.name == "imported":
                    for origin_dir in entry.iterdir():
                        if origin_dir.is_dir() and not origin_dir.is_symlink():
                            imported_incidents += sum(
                                1 for f in origin_dir.iterdir()
                                if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg"}
                            )
                elif entry.is_file() and entry.suffix.lower() in {".jpg", ".jpeg"}:
                    local_incidents += 1

        hc_root = self._hand_cases_root()
        local_hand_cases = 0
        imported_hand_cases = 0
        if hc_root.is_dir():
            local_hand_cases = sum(
                1 for p in hc_root.glob("hc-*.case") if p.is_file() and not p.is_symlink()
            )
            hc_imp = hc_root / "imported"
            if hc_imp.is_dir() and not hc_imp.is_symlink():
                for origin_dir in hc_imp.iterdir():
                    if origin_dir.is_dir() and not origin_dir.is_symlink():
                        imported_hand_cases += sum(
                            1 for p in origin_dir.glob("*.zip") if p.is_file() and not p.is_symlink()
                        )

        return {
            "device_id": self._identity.device_id,
            "short_id": self._identity.short_id,
            "device_name": self._identity.device_name,
            "local_matches": local_matches,
            "imported_matches": imported_matches,
            "remote_devices": remote_devices,
            "local_captures": local_captures,
            "imported_captures": imported_captures,
            "local_replays": local_replays,
            "imported_replays": imported_replays,
            "local_incidents": local_incidents,
            "imported_incidents": imported_incidents,
            "local_hand_cases": local_hand_cases,
            "imported_hand_cases": imported_hand_cases,
            "training_episodes": nonempty_episodes,
            "exports_dir": str(self._exports_dir),
            "last_export": last_export,
            "last_import": last_import,
        }

    def export_bundle(
        self,
        *,
        destination: Path | str | None = None,
        incremental: bool = True,
        include_captures: bool = True,
        include_training: bool = True,
        include_replays: bool = True,
        include_incidents: bool = False,
        include_hand_cases: bool = False,
        include_imported: bool = False,
    ) -> dict[str, Any]:
        """Export local dataset into a verified ZIP archive with optional incremental watermarking."""
        started = time.perf_counter()
        with self._op_lock:
            db = self._store.database
            if db.closed:
                raise DataTransferError("数据库已关闭，无法导出数据。")

            bundle_id = uuid4().hex
            mode = "incremental" if incremental else "full"
            self._store.bind_local_device(self._identity.device_id, self._identity.device_name)

            # 1. Read consistent DB snapshot and existing watermarks under DB lock.
            with db.lock:
                watermarks: dict[tuple[str, str], str] = {}
                if incremental:
                    for wrow in db.conn.execute(
                        "SELECT kind, item_key, fingerprint FROM export_watermarks"
                    ).fetchall():
                        watermarks[(str(wrow["kind"]), str(wrow["item_key"]))] = str(wrow["fingerprint"])

                match_where = "" if include_imported else "WHERE TRIM(imported_from) = ''"
                raw_matches = db.conn.execute(
                    f"SELECT {', '.join(_MATCH_COLUMNS)} FROM matches {match_where} ORDER BY id ASC"
                ).fetchall()

                # Collect referenced session IDs + all local sessions
                sess_where = "" if include_imported else (
                    "WHERE TRIM(device_id) = '' OR device_id = ?"
                )
                sess_params = () if include_imported else (self._identity.device_id,)
                raw_sessions = db.conn.execute(
                    f"SELECT {', '.join(_SESSION_COLUMNS)} FROM sessions {sess_where} ORDER BY started_at ASC",
                    sess_params,
                ).fetchall()

                tel_where = "" if include_imported else (
                    "WHERE TRIM(device_id) = '' OR device_id = ?"
                )
                tel_params = () if include_imported else (self._identity.device_id,)
                raw_telemetry = db.conn.execute(
                    f"SELECT {', '.join(_TELEMETRY_COLUMNS)} FROM turn_telemetry {tel_where} ORDER BY id ASC",
                    tel_params,
                ).fetchall()

                raw_model_meta = [
                    dict(r)
                    for r in db.conn.execute(
                        f"SELECT {', '.join(_MODEL_META_COLUMNS)} FROM model_metadata ORDER BY model_id ASC"
                    ).fetchall()
                ]

            # Normalize rows and determine incremental diffs
            new_watermarks: list[tuple[str, str, str]] = []

            selected_matches: list[dict[str, Any]] = []
            for row in raw_matches:
                rec = {col: row[col] for col in _MATCH_COLUMNS}
                if not str(rec.get("device_id") or "").strip():
                    rec["device_id"] = self._identity.device_id
                    rec["device_name"] = self._identity.device_name
                key = f"{rec['session_id']}::{rec['game_id']}"
                fp = _match_row_fingerprint(rec)
                if not incremental or watermarks.get(("match", key)) != fp:
                    selected_matches.append(rec)
                    new_watermarks.append(("match", key, fp))

            selected_sessions: list[dict[str, Any]] = []
            referenced_sids = {str(m["session_id"]) for m in selected_matches}
            for row in raw_sessions:
                rec = {col: row[col] for col in _SESSION_COLUMNS}
                if not str(rec.get("device_id") or "").strip():
                    rec["device_id"] = self._identity.device_id
                    rec["device_name"] = self._identity.device_name
                key = str(rec["session_id"])
                fp = _match_row_fingerprint(rec)
                if not incremental or watermarks.get(("session", key)) != fp or key in referenced_sids:
                    selected_sessions.append(rec)
                    new_watermarks.append(("session", key, fp))

            # Group telemetry by (session_id, game_id) for compact per-game watermarks
            tel_by_game: dict[str, list[dict[str, Any]]] = {}
            for row in raw_telemetry:
                rec = {col: row[col] for col in _TELEMETRY_COLUMNS}
                if not str(rec.get("device_id") or "").strip():
                    rec["device_id"] = self._identity.device_id
                gkey = f"{rec['session_id']}::{rec['game_id']}"
                tel_by_game.setdefault(gkey, []).append(rec)

            selected_telemetry: list[dict[str, Any]] = []
            for gkey, rows_list in sorted(tel_by_game.items()):
                fp = _sha256_bytes(_canonical_json(rows_list).encode("utf-8"))
                if not incremental or watermarks.get(("telemetry", gkey)) != fp:
                    selected_telemetry.extend(rows_list)
                    new_watermarks.append(("telemetry", gkey, fp))

            # 2. Discover captures and training files
            selected_captures: list[dict[str, Any]] = []
            skipped_active_captures = 0
            if include_captures:
                all_caps, skipped_active_captures = self._discover_captures(
                    include_imported=include_imported
                )
                for cap in all_caps:
                    if not incremental or watermarks.get(("capture", cap["key"])) != cap["fingerprint"]:
                        selected_captures.append(cap)
                        new_watermarks.append(("capture", cap["key"], cap["fingerprint"]))

            selected_training: list[tuple[str, Path, str, int]] = []
            if include_training:
                for rel, path, sha, size in self._discover_training_files():
                    if not incremental or watermarks.get(("training_file", rel)) != sha:
                        selected_training.append((rel, path, sha, size))
                        new_watermarks.append(("training_file", rel, sha))

            selected_replays: list[dict[str, Any]] = []
            if include_replays:
                for rep in self._discover_replays(include_imported=include_imported):
                    if not incremental or watermarks.get(("replay", rep["key"])) != rep["sha256"]:
                        selected_replays.append(rep)
                        new_watermarks.append(("replay", rep["key"], rep["sha256"]))

            selected_incidents: list[dict[str, Any]] = []
            if include_incidents:
                for inc in self._discover_incidents(include_imported=include_imported):
                    if not incremental or watermarks.get(("incident", inc["key"])) != inc["source_sha256"]:
                        selected_incidents.append(inc)
                        new_watermarks.append(("incident", inc["key"], inc["source_sha256"]))

            selected_hand_cases: list[dict[str, Any]] = []
            if include_hand_cases:
                for hc in self._discover_hand_cases(include_imported=include_imported):
                    if not incremental or watermarks.get(("hand_case", hc["key"])) != hc["sha256"]:
                        selected_hand_cases.append(hc)
                        new_watermarks.append(("hand_case", hc["key"], hc["sha256"]))

            if (
                incremental
                and not selected_matches
                and not selected_sessions
                and not selected_telemetry
                and not selected_captures
                and not selected_training
                and not selected_replays
                and not selected_incidents
                and not selected_hand_cases
            ):
                note = (
                    f"（已跳过 {skipped_active_captures} 个正在录制中的会话）"
                    if skipped_active_captures > 0
                    else ""
                )
                return {
                    "ok": True,
                    "empty": True,
                    "mode": mode,
                    "skipped_active_captures": skipped_active_captures,
                    "message": f"暂无新增或变更数据，无需导出{note}",
                }

            referenced_model_ids = {
                str(m["model_id"] or "").strip()
                for m in (selected_matches if incremental else raw_matches)
                if str(m["model_id"] or "").strip() and str(m["model_id"] or "").strip() != "unknown"
            }
            selected_models_meta = self._collect_model_metadata_rows(
                db_rows=raw_model_meta,
                referenced_model_ids=referenced_model_ids,
            )

            # 3. Resolve output path
            if destination is not None:
                target = Path(destination).resolve()
            else:
                self._exports_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                suffix = "inc" if incremental else "full"
                target = (
                    self._exports_dir
                    / f"guance-data-{self._identity.short_id}-{stamp}-{suffix}.zip"
                ).resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_target = target.with_name(f"{target.name}.{os.getpid()}.tmp")
            if tmp_target.exists():
                tmp_target.unlink()

            # Build DB JSONL byte payloads and scan for secrets
            sessions_bytes = "".join(_canonical_json(r) + "\n" for r in selected_sessions).encode("utf-8")
            matches_bytes = "".join(_canonical_json(r) + "\n" for r in selected_matches).encode("utf-8")
            telemetry_bytes = "".join(_canonical_json(r) + "\n" for r in selected_telemetry).encode("utf-8")
            models_meta_bytes = "".join(_canonical_json(r) + "\n" for r in selected_models_meta).encode("utf-8")
            _check_secret_bytes(sessions_bytes, "db/sessions.jsonl")
            _check_secret_bytes(matches_bytes, "db/matches.jsonl")
            _check_secret_bytes(telemetry_bytes, "db/turn_telemetry.jsonl")
            _check_secret_bytes(models_meta_bytes, "db/models_meta.jsonl")

            file_manifest: dict[str, dict[str, Any]] = {}
            capture_origins: dict[str, dict[str, Any]] = {}
            capture_file_count = 0
            ep_count = 0
            man_count = 0

            try:
                with zipfile.ZipFile(
                    tmp_target, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
                ) as zf:
                    for arc, payload in (
                        ("db/sessions.jsonl", sessions_bytes),
                        ("db/matches.jsonl", matches_bytes),
                        ("db/turn_telemetry.jsonl", telemetry_bytes),
                        ("db/models_meta.jsonl", models_meta_bytes),
                    ):
                        zf.writestr(arc, payload)
                        file_manifest[arc] = {"bytes": len(payload), "sha256": _sha256_bytes(payload)}

                    for cap in selected_captures:
                        cap_prefix = f"captures/{cap['origin_short']}/{cap['capture_id']}"
                        capture_origins[cap_prefix] = {
                            "origin_device_id": cap["origin_device_id"],
                            "origin_device_name": cap["origin_device_name"],
                            "capture_id": cap["capture_id"],
                            "closed": cap["closed"],
                            "frames_sha256": cap["frames_sha256"],
                        }
                        for rel, src_path, sha, size in cap["files"]:
                            arc = f"{cap_prefix}/{rel}"
                            _validate_archive_member_path(arc)
                            zf.write(src_path, arcname=arc)
                            file_manifest[arc] = {"bytes": size, "sha256": sha}
                            capture_file_count += 1

                    for rel, src_path, sha, size in selected_training:
                        arc = f"training_data/{rel}"
                        _validate_archive_member_path(arc)
                        zf.write(src_path, arcname=arc)
                        file_manifest[arc] = {"bytes": size, "sha256": sha}
                        if rel.startswith("episodes/"):
                            ep_count += 1
                        elif rel.startswith("manifests/"):
                            man_count += 1

                    for rep in selected_replays:
                        arc = f"replays/{rep['origin_short']}/{rep['rel_inner']}"
                        _validate_archive_member_path(arc)
                        zf.write(rep["path"], arcname=arc)
                        file_manifest[arc] = {"bytes": rep["bytes"], "sha256": rep["sha256"]}

                    for inc in selected_incidents:
                        arc = f"incidents/{inc['origin_short']}/{inc['filename']}"
                        _validate_archive_member_path(arc)
                        zf.writestr(arc, inc["payload"])
                        file_manifest[arc] = {"bytes": inc["bytes"], "sha256": inc["sha256"]}

                    for hc in selected_hand_cases:
                        arc = f"hand_cases/{hc['origin_short']}/{hc['filename']}"
                        _validate_archive_member_path(arc)
                        zf.writestr(arc, hc["payload"])
                        file_manifest[arc] = {"bytes": hc["bytes"], "sha256": hc["sha256"]}

                    counts = {
                        "sessions": len(selected_sessions),
                        "matches": len(selected_matches),
                        "turn_telemetry": len(selected_telemetry),
                        "models_meta": len(selected_models_meta),
                        "replays": len(selected_replays),
                        "capture_sessions": len(selected_captures),
                        "capture_files": capture_file_count,
                        "training_episodes": ep_count,
                        "training_manifests": man_count,
                        "incidents": len(selected_incidents),
                        "hand_cases": len(selected_hand_cases),
                    }
                    manifest_obj = {
                        "schema": BUNDLE_SCHEMA,
                        "schema_version": BUNDLE_SCHEMA_VERSION,
                        "bundle_id": bundle_id,
                        "mode": mode,
                        "created_at": _utc_now(),
                        "app_version": self._app_version,
                        "db_schema_version": db.schema_version(),
                        "source_device_id": self._identity.device_id,
                        "source_device_name": self._identity.device_name,
                        "counts": counts,
                        "capture_origins": capture_origins,
                        "files": file_manifest,
                    }
                    manifest_bytes = (
                        json.dumps(manifest_obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
                    ).encode("utf-8")
                    _check_secret_bytes(manifest_bytes, "manifest.json")
                    zf.writestr("manifest.json", manifest_bytes)

                    sums_entries = [
                        (file_manifest[arc]["sha256"], arc) for arc in sorted(file_manifest)
                    ]
                    sums_entries.append((_sha256_bytes(manifest_bytes), "manifest.json"))
                    sums_entries.sort(key=lambda item: item[1])
                    sums_bytes = "".join(f"{sha}  {arc}\n" for sha, arc in sums_entries).encode("utf-8")
                    zf.writestr("SHA256SUMS", sums_bytes)

                with zipfile.ZipFile(tmp_target, mode="r") as check_zf:
                    bad = check_zf.testzip()
                    if bad is not None:
                        raise DataTransferError(f"导出包完整性校验失败：{bad}")

                tmp_target.replace(target)
            except Exception:
                if tmp_target.exists():
                    try:
                        tmp_target.unlink()
                    except OSError:
                        pass
                raise

            archive_sha = _sha256_file(target)
            archive_bytes = target.stat().st_size
            now_iso = _utc_now()
            summary = {
                **counts,
                "archive_bytes": archive_bytes,
                "skipped_active_captures": skipped_active_captures,
            }

            # Advance export watermarks + history ONLY after atomic ZIP commit succeeded.
            with db.lock:
                db.conn.execute("BEGIN IMMEDIATE")
                try:
                    for kind, item_key, fp in new_watermarks:
                        db.conn.execute(
                            """
                            INSERT INTO export_watermarks (kind, item_key, fingerprint, exported_at, bundle_id)
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(kind, item_key) DO UPDATE SET
                                fingerprint = excluded.fingerprint,
                                exported_at = excluded.exported_at,
                                bundle_id = excluded.bundle_id
                            """,
                            (kind, item_key, fp, now_iso, bundle_id),
                        )
                    db.conn.execute(
                        """
                        INSERT OR REPLACE INTO data_sync_history (
                            direction, bundle_id, mode, source_device_id, source_name,
                            archive_name, archive_sha256, recorded_at, summary_json
                        ) VALUES ('export', ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            bundle_id,
                            mode,
                            self._identity.device_id,
                            self._identity.device_name,
                            target.name,
                            archive_sha,
                            now_iso,
                            json.dumps(summary, ensure_ascii=False, sort_keys=True),
                        ),
                    )
                    db.conn.commit()
                except Exception:
                    db.conn.rollback()
                    raise

            elapsed_s = round(time.perf_counter() - started, 2)
            size_mb = archive_bytes / (1024 * 1024)
            active_note = (
                f"（已跳过 {skipped_active_captures} 个录制中会话）"
                if skipped_active_captures > 0
                else ""
            )
            mode_label = "增量" if incremental else "全量"
            extra_parts: list[str] = []
            if counts["replays"]:
                extra_parts.append(f"{counts['replays']} 份牌谱")
            if counts["incidents"]:
                extra_parts.append(f"{counts['incidents']} 张脱敏现场图")
            if counts["hand_cases"]:
                extra_parts.append(f"{counts['hand_cases']} 份手牌案例")
            extra_text = (" / " + " / ".join(extra_parts)) if extra_parts else ""
            message = (
                f"{mode_label}导出完成：{target.name}（{size_mb:.2f} MB · "
                f"{counts['matches']} 局战绩{extra_text} / {counts['capture_sessions']} 组抓包 / "
                f"{counts['training_episodes']} 条轨迹）{active_note}"
            )
            return {
                "ok": True,
                "empty": False,
                "bundle_id": bundle_id,
                "mode": mode,
                "archive_path": str(target),
                "archive_name": target.name,
                "archive_bytes": archive_bytes,
                "archive_sha256": archive_sha,
                "counts": counts,
                "skipped_active_captures": skipped_active_captures,
                "elapsed_s": elapsed_s,
                "message": message,
            }

    def _create_rolling_db_backup(self) -> Path | None:
        db = self._store.database
        if db.closed or str(db.path) == ":memory:":
            return None
        backup_dir = self._data_dir / "data" / "backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup_path = backup_dir / f"guance-pre-import-{stamp}-{uuid4().hex[:6]}.db"
        with db.lock:
            dest = sqlite3.connect(str(backup_path))
            try:
                db.conn.backup(dest)
            finally:
                dest.close()
        existing = sorted(backup_dir.glob("guance-pre-import-*.db"), key=lambda p: p.stat().st_mtime_ns)
        for stale in existing[:-MAX_ROLLING_BACKUPS]:
            try:
                stale.unlink()
            except OSError:
                pass
        return backup_path

    def _validate_archive(
        self, archive_path: Path
    ) -> tuple[
        dict[str, Any],
        dict[str, str],
        dict[str, int],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
    ]:
        """Phase 1 read-only validation: Zip-Slip, symlinks, Zip-Bomb, SHA-256, privacy, JSONL."""
        if not archive_path.is_file():
            raise DataTransferError(f"导入文件不存在：{archive_path}")
        if not zipfile.is_zipfile(archive_path):
            raise DataTransferError(f"不是有效的 ZIP 数据包：{archive_path.name}")

        actual_hashes: dict[str, str] = {}
        actual_sizes: dict[str, int] = {}
        total_uncompressed = 0

        with zipfile.ZipFile(archive_path, mode="r") as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            if len(infos) > MAX_ARCHIVE_FILES:
                raise DataTransferError(
                    f"数据包文件数超出安全上限（{len(infos)} > {MAX_ARCHIVE_FILES}）"
                )
            seen_names: set[str] = set()
            for info in infos:
                if _is_zip_symlink(info):
                    raise DataTransferError(f"数据包包含禁止的符号链接：{info.filename!r}")
                rel = _validate_archive_member_path(info.filename)
                key = rel.as_posix()
                if key in seen_names:
                    raise DataTransferError(f"数据包存在重复路径条目：{key!r}")
                seen_names.add(key)

                digest = hashlib.sha256()
                member_bytes = 0
                tail = b""
                with zf.open(info, "r") as stream:
                    while True:
                        chunk = stream.read(_STREAM_CHUNK)
                        if not chunk:
                            break
                        member_bytes += len(chunk)
                        total_uncompressed += len(chunk)
                        if member_bytes > MAX_SINGLE_FILE_BYTES:
                            raise DataTransferError(f"单文件超出安全上限：{key}")
                        if total_uncompressed > MAX_TOTAL_UNCOMPRESSED_BYTES:
                            raise DataTransferError("数据包解压总大小超出安全上限（4 GB）")
                        if key != "SHA256SUMS":
                            _check_secret_bytes(tail + chunk, key)
                            tail = chunk[-64:]
                        digest.update(chunk)
                actual_hashes[key] = digest.hexdigest()
                actual_sizes[key] = member_bytes

            if "manifest.json" not in seen_names or "SHA256SUMS" not in seen_names:
                raise DataTransferError("数据包缺少必需的 manifest.json 或 SHA256SUMS")

            try:
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise DataTransferError(f"manifest.json 解析失败：{exc}") from exc
            if not isinstance(manifest, dict):
                raise DataTransferError("manifest.json 顶层必须是 JSON 对象")
            if manifest.get("schema") != BUNDLE_SCHEMA or manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION:
                raise DataTransferError(
                    f"不支持的数据包协议版本：{manifest.get('schema')} v{manifest.get('schema_version')}"
                )
            bundle_id = str(manifest.get("bundle_id", "") or "").strip()
            src_dev = str(manifest.get("source_device_id", "") or "").strip().lower()
            if not bundle_id or not _DEVICE_ID_RE.match(src_dev):
                raise DataTransferError("manifest.json 缺少合法的 bundle_id 或 source_device_id")

            # Verify SHA256SUMS covers EVERY member except SHA256SUMS itself.
            sums_text = zf.read("SHA256SUMS").decode("utf-8")
            sums_map: dict[str, str] = {}
            for line in sums_text.splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 2 or not _HEX64_RE.match(parts[0]):
                    raise DataTransferError("SHA256SUMS 包含非法条目格式")
                rel = _validate_archive_member_path(parts[1].lstrip("*")).as_posix()
                if rel in sums_map:
                    raise DataTransferError(f"SHA256SUMS 存在重复条目：{rel}")
                sums_map[rel] = parts[0]

            expected_members = seen_names - {"SHA256SUMS"}
            if set(sums_map) != expected_members:
                missing = sorted(expected_members - set(sums_map))
                extra = sorted(set(sums_map) - expected_members)
                raise DataTransferError(
                    f"SHA256SUMS 与包内文件清单不一致（missing={missing[:4]}, extra={extra[:4]}）"
                )
            for rel, expected_sha in sums_map.items():
                if actual_hashes.get(rel) != expected_sha:
                    raise DataTransferError(f"文件校验和不匹配（可能已损坏或被篡改）：{rel}")

            files_meta = manifest.get("files")
            if not isinstance(files_meta, dict):
                raise DataTransferError("manifest.json 缺少 files 字典")
            expected_data_members = expected_members - {"manifest.json"}
            if set(files_meta) != expected_data_members:
                raise DataTransferError("manifest.json files 清单与压缩包内容不一致")
            for rel, entry in files_meta.items():
                if (
                    not isinstance(entry, dict)
                    or entry.get("sha256") != actual_hashes.get(rel)
                    or int(entry.get("bytes", -1)) != actual_sizes.get(rel)
                ):
                    raise DataTransferError(f"manifest.json 元数据校验失败：{rel}")

            try:
                sessions_rows = self._read_jsonl_member(zf, "db/sessions.jsonl")
                matches_rows = self._read_jsonl_member(zf, "db/matches.jsonl")
                telemetry_rows = self._read_jsonl_member(zf, "db/turn_telemetry.jsonl")
                models_meta_rows = self._read_jsonl_member(zf, "db/models_meta.jsonl")
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise DataTransferError(f"数据库 JSONL 内容损坏，已中止导入：{exc}") from exc

            # Phase 1 content-type & privacy validation for replays / incidents / hand_cases.
            for member in sorted(expected_data_members):
                parts = PurePosixPath(member).parts
                top = parts[0]
                if top == "replays":
                    if len(parts) != 4 or not member.endswith(".json"):
                        raise DataTransferError(f"牌谱归档路径非法：{member}")
                    if actual_sizes[member] > MAX_REPLAY_FILE_BYTES:
                        raise DataTransferError(f"牌谱文件超出安全上限：{member}")
                    try:
                        doc = json.loads(zf.read(member).decode("utf-8"))
                        validate_public_replay_document(doc)
                    except (UnicodeDecodeError, ValueError) as exc:
                        raise DataTransferError(f"牌谱文件校验失败（{member}）：{exc}") from exc
                elif top == "incidents":
                    if len(parts) != 3 or PurePosixPath(member).suffix.lower() not in {".jpg", ".jpeg"}:
                        raise DataTransferError(f"异常现场图归档路径非法：{member}")
                    _validate_jpeg_bytes(zf.read(member), member)
                elif top == "hand_cases":
                    if len(parts) != 3 or PurePosixPath(member).suffix.lower() != ".zip":
                        raise DataTransferError(f"手牌案例归档路径非法：{member}")
                    _validate_nested_hand_case_zip(zf.read(member), member)

        return (
            manifest,
            actual_hashes,
            actual_sizes,
            sessions_rows,
            matches_rows,
            telemetry_rows,
            models_meta_rows,
        )

    def _extract_member_atomic(self, zf: zipfile.ZipFile, member: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        try:
            with zf.open(member, "r") as src, tmp.open("wb") as dst:
                while True:
                    chunk = src.read(_STREAM_CHUNK)
                    if not chunk:
                        break
                    dst.write(chunk)
            tmp.replace(target)
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise

    def import_bundle(self, archive_path: Path | str) -> dict[str, Any]:
        """Validate and idempotently merge one exported dataset archive into local storage."""
        started = time.perf_counter()
        target_archive = Path(archive_path).resolve()
        with self._op_lock:
            db = self._store.database
            if db.closed:
                raise DataTransferError("数据库已关闭，无法导入数据。")

            # Phase 1: Full read-only validation before touching local disk or DB.
            (
                manifest,
                actual_hashes,
                actual_sizes,
                sessions_rows,
                matches_rows,
                telemetry_rows,
                models_meta_rows,
            ) = self._validate_archive(target_archive)
            archive_sha = _sha256_file(target_archive)
            bundle_id = str(manifest["bundle_id"])
            source_device_id = str(manifest["source_device_id"]).strip().lower()
            source_device_name = str(manifest.get("source_device_name", "") or "").strip()[:48]
            self_import = source_device_id == self._identity.device_id
            capture_origins = manifest.get("capture_origins")
            if not isinstance(capture_origins, dict):
                capture_origins = {}

            # Phase 2: Rolling online backup of local SQLite DB.
            backup_path = self._create_rolling_db_backup()

            # Phase 3: Idempotent file extraction (captures + training_data + replays + incidents + hand_cases)
            captures_added = 0
            captures_updated = 0
            captures_skipped = 0
            captures_conflicts = 0
            training_added = 0
            training_updated = 0
            training_skipped = 0
            replays_added = 0
            replays_updated = 0
            replays_skipped = 0
            incidents_added = 0
            incidents_skipped = 0
            hand_cases_added = 0
            hand_cases_skipped = 0
            conflicts: list[str] = []

            with zipfile.ZipFile(target_archive, mode="r") as zf:
                # Group capture members by "captures/<origin8>/<capture_id>"
                cap_groups: dict[str, list[tuple[str, str]]] = {}
                training_members: list[str] = []
                replay_members: list[str] = []
                incident_members: list[str] = []
                hand_case_members: list[str] = []
                for member in sorted(actual_hashes):
                    if member.startswith("captures/"):
                        parts = PurePosixPath(member).parts
                        if len(parts) < 4:
                            continue
                        prefix = f"{parts[0]}/{parts[1]}/{parts[2]}"
                        inner = PurePosixPath(*parts[3:]).as_posix()
                        cap_groups.setdefault(prefix, []).append((member, inner))
                    elif member.startswith("training_data/"):
                        training_members.append(member)
                    elif member.startswith("replays/"):
                        replay_members.append(member)
                    elif member.startswith("incidents/"):
                        incident_members.append(member)
                    elif member.startswith("hand_cases/"):
                        hand_case_members.append(member)

                for prefix, entries in sorted(cap_groups.items()):
                    parts = PurePosixPath(prefix).parts
                    origin_short = parts[1].lower()
                    cap_id = parts[2]
                    origin_meta = capture_origins.get(prefix) if isinstance(capture_origins.get(prefix), dict) else {}
                    origin_dev_id = str(origin_meta.get("origin_device_id") or origin_short).lower()
                    incoming_closed = bool(origin_meta.get("closed", False))

                    is_local_origin = (
                        origin_dev_id == self._identity.device_id
                        or origin_short == self._identity.short_id.lower()
                    )
                    if is_local_origin:
                        dest_dir = self._captures_root() / cap_id
                    else:
                        dest_dir = self._captures_root() / "imported" / origin_short / cap_id

                    if not dest_dir.exists():
                        for member, inner in entries:
                            self._extract_member_atomic(zf, member, dest_dir / Path(*PurePosixPath(inner).parts))
                        captures_added += 1
                    else:
                        # Compare frames.jsonl SHA-256 or full member set for idempotency / safe upgrade
                        frames_member = next((m for m, i in entries if i == "frames.jsonl"), None)
                        existing_frames = dest_dir / "frames.jsonl"
                        if frames_member is not None and existing_frames.is_file():
                            existing_sha = _sha256_file(existing_frames)
                            incoming_sha = actual_hashes[frames_member]
                            if existing_sha == incoming_sha:
                                # Still backfill any missing sidecar/game files safely without overwriting
                                extra_written = False
                                for member, inner in entries:
                                    dst_file = dest_dir / Path(*PurePosixPath(inner).parts)
                                    if not dst_file.exists():
                                        self._extract_member_atomic(zf, member, dst_file)
                                        extra_written = True
                                if extra_written:
                                    captures_updated += 1
                                else:
                                    captures_skipped += 1
                            else:
                                # Monotonic upgrade only if incoming closed frames.jsonl is strictly larger
                                incoming_size = actual_sizes[frames_member]
                                existing_size = existing_frames.stat().st_size
                                if incoming_closed and incoming_size > existing_size:
                                    for member, inner in entries:
                                        self._extract_member_atomic(
                                            zf, member, dest_dir / Path(*PurePosixPath(inner).parts)
                                        )
                                    captures_updated += 1
                                else:
                                    captures_conflicts += 1
                                    conflicts.append(
                                        f"capture_conflict:{origin_short}/{cap_id} (保留本地较新/完整版本)"
                                    )
                        else:
                            all_identical = True
                            for member, inner in entries:
                                dst_file = dest_dir / Path(*PurePosixPath(inner).parts)
                                if not dst_file.is_file() or _sha256_file(dst_file) != actual_hashes[member]:
                                    all_identical = False
                                    self._extract_member_atomic(zf, member, dst_file)
                            if all_identical:
                                captures_skipped += 1
                            else:
                                captures_updated += 1

                # Training files (episodes/*.jsonl + manifests/*.json)
                for member in training_members:
                    rel_under_training = PurePosixPath(member).relative_to("training_data")
                    dst = self._training_root() / Path(*rel_under_training.parts)
                    inc_size = actual_sizes[member]
                    inc_sha = actual_hashes[member]
                    if not dst.is_file():
                        if inc_size > 0:
                            self._extract_member_atomic(zf, member, dst)
                            training_added += 1
                        else:
                            training_skipped += 1
                    else:
                        ext_size = dst.stat().st_size
                        if ext_size == 0 and inc_size > 0:
                            self._extract_member_atomic(zf, member, dst)
                            training_updated += 1
                        elif ext_size > 0 and _sha256_file(dst) == inc_sha:
                            training_skipped += 1
                        elif inc_size == 0:
                            training_skipped += 1
                        else:
                            # Different non-empty content under same name: never silently clobber
                            conflicts.append(f"training_conflict:{rel_under_training.as_posix()}")
                            training_skipped += 1

                # Standard public replays (replays/<origin8>/<session>/<game>.json)
                for member in replay_members:
                    parts = PurePosixPath(member).parts
                    origin_short = parts[1].lower()
                    sess_seg, game_file = parts[2], parts[3]
                    is_local_origin = origin_short == self._identity.short_id.lower()
                    if is_local_origin:
                        dst = self._replays_root() / sess_seg / game_file
                    else:
                        dst = self._replays_root() / "imported" / origin_short / sess_seg / game_file
                    inc_sha = actual_hashes[member]
                    if not dst.is_file():
                        self._extract_member_atomic(zf, member, dst)
                        replays_added += 1
                    elif _sha256_file(dst) == inc_sha:
                        replays_skipped += 1
                    else:
                        try:
                            existing_doc = json.loads(dst.read_text(encoding="utf-8"))
                            incoming_doc = json.loads(zf.read(member).decode("utf-8"))
                            if replay_richness_score(incoming_doc) > replay_richness_score(existing_doc):
                                self._extract_member_atomic(zf, member, dst)
                                replays_updated += 1
                            else:
                                replays_skipped += 1
                        except (OSError, ValueError):
                            self._extract_member_atomic(zf, member, dst)
                            replays_updated += 1

                # Redacted incident snapshots (incidents/<origin8>/<filename>.jpg)
                for member in incident_members:
                    parts = PurePosixPath(member).parts
                    origin_short = parts[1].lower()
                    fname = parts[2]
                    is_local_origin = origin_short == self._identity.short_id.lower()
                    if is_local_origin:
                        dst = self._incidents_root() / fname
                    else:
                        dst = self._incidents_root() / "imported" / origin_short / fname
                    if dst.is_file():
                        incidents_skipped += 1
                    else:
                        self._extract_member_atomic(zf, member, dst)
                        incidents_added += 1

                # Sanitized portable hand-case ZIPs (hand_cases/<origin8>/<case_id>.zip)
                for member in hand_case_members:
                    parts = PurePosixPath(member).parts
                    origin_short = parts[1].lower()
                    fname = parts[2]
                    dst = self._hand_cases_root() / "imported" / origin_short / fname
                    inc_sha = actual_hashes[member]
                    if dst.is_file() and _sha256_file(dst) == inc_sha:
                        hand_cases_skipped += 1
                    elif dst.is_file():
                        hand_cases_skipped += 1
                    else:
                        self._extract_member_atomic(zf, member, dst)
                        hand_cases_added += 1

            # Phase 4: Single-transaction SQLite idempotent merge
            sessions_added = 0
            matches_added = 0
            matches_updated = 0
            matches_skipped = 0
            telemetry_added = 0
            telemetry_skipped = 0
            models_meta_upserted = 0

            with db.lock:
                db.conn.execute("BEGIN IMMEDIATE")
                try:
                    for raw in sessions_rows:
                        row_dev = str(raw.get("device_id") or source_device_id).strip().lower()[:64]
                        row_dev_name = str(raw.get("device_name") or source_device_name).strip()[:48]
                        sid = _namespace_session_id(
                            str(raw.get("session_id") or ""),
                            origin_device_id=row_dev,
                            local_device_id=self._identity.device_id,
                        )
                        if not sid:
                            continue
                        started_at = str(raw.get("started_at") or "").strip() or _utc_now()
                        ended_at = str(raw.get("ended_at") or "").strip() or None
                        cur = db.conn.execute(
                            """
                            INSERT OR IGNORE INTO sessions (
                                session_id, started_at, ended_at, app_version,
                                screen_info, note, device_id, device_name
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                sid,
                                started_at,
                                ended_at,
                                str(raw.get("app_version") or ""),
                                str(raw.get("screen_info") or ""),
                                str(raw.get("note") or ""),
                                row_dev,
                                row_dev_name,
                            ),
                        )
                        if cur.rowcount > 0:
                            sessions_added += 1

                    for raw in matches_rows:
                        row_dev = str(raw.get("device_id") or source_device_id).strip().lower()[:64]
                        row_dev_name = str(raw.get("device_name") or source_device_name).strip()[:48]
                        sid = _namespace_session_id(
                            str(raw.get("session_id") or ""),
                            origin_device_id=row_dev,
                            local_device_id=self._identity.device_id,
                        )
                        gid = str(raw.get("game_id") or "").strip()
                        if not sid or not gid:
                            continue
                        won = 1 if int(raw.get("won", 0) or 0) != 0 else 0
                        grade_delta = int(raw.get("grade_delta", 1 if won else -1))
                        if grade_delta not in (-3, -2, -1, 1, 2, 3):
                            continue
                        tier = str(raw.get("tier") or "").strip() or (
                            "double_win" if grade_delta == 3 else "single_win" if won else "single_loss"
                        )
                        ended_at = str(raw.get("ended_at") or "").strip() or _utc_now()
                        started_at = str(raw.get("started_at") or "").strip() or None
                        rewritten_cap = _rewrite_capture_rel_for_target(
                            str(raw.get("capture_rel_path") or ""),
                            origin_device_id=row_dev,
                            local_device_id=self._identity.device_id,
                        )
                        rewritten_replay = _rewrite_replay_rel_for_target(
                            str(raw.get("replay_rel_path") or ""),
                            origin_device_id=row_dev,
                            local_device_id=self._identity.device_id,
                        )
                        is_local_row = row_dev == self._identity.device_id
                        imported_from = "" if is_local_row else source_device_id

                        existing = db.conn.execute(
                            f"SELECT {', '.join(_MATCH_COLUMNS)}, imported_from FROM matches WHERE session_id = ? AND game_id = ?",
                            (sid, gid),
                        ).fetchone()

                        my_seat_val = int(raw.get("my_seat", -1) if raw.get("my_seat") is not None else -1)
                        r_ticket = _parse_int_or_none(raw.get("room_ticket"))
                        r_base = _parse_int_or_none(raw.get("room_base_score"))
                        r_cap = _parse_int_or_none(raw.get("room_cap"))
                        r_tag = str(raw.get("room_tag") or "").strip()[:40]
                        tbl_mults_csv = str(raw.get("table_double_mults") or "")[:32]
                        econ = compute_table_economics(
                            my_seat=my_seat_val,
                            seat_double_multipliers=tbl_mults_csv,
                            room_ticket=r_ticket,
                            room_base_score=r_base,
                            room_cap=r_cap,
                            room_tag=r_tag,
                            seat_bean_deltas=raw.get("table_bean_deltas"),
                            seat_settlement_flags=raw.get("table_settle_flags"),
                        )
                        raw_my_mult = max(1, int(raw.get("my_double_mult", 1) or 1))
                        raw_partner_mult = max(1, int(raw.get("partner_double_mult", 1) or 1))
                        raw_opp_l_mult = max(1, int(raw.get("opp_left_double_mult", 1) or 1))
                        raw_opp_r_mult = max(1, int(raw.get("opp_right_double_mult", 1) or 1))
                        raw_eff_mult = _parse_float_or_none(raw.get("my_effective_mult"))
                        raw_max_risk = _parse_int_or_none(raw.get("max_risk_beans"))

                        incoming_vals = {
                            "started_at": started_at,
                            "ended_at": ended_at,
                            "model_id": str(raw.get("model_id") or "").strip() or "unknown",
                            "model_version": str(raw.get("model_version") or ""),
                            "model_sha256": str(raw.get("model_sha256") or ""),
                            "level": max(0, int(raw.get("level", 0) or 0)),
                            "room_tag": r_tag or econ.room_tag,
                            "room_ticket": r_ticket,
                            "room_base_score": r_base,
                            "room_cap": r_cap,
                            "won": won,
                            "grade_delta": grade_delta,
                            "tier": tier,
                            "my_seat": my_seat_val,
                            "my_rank": int(raw.get("my_rank", -1) if raw.get("my_rank") is not None else -1),
                            "partner_rank": int(raw.get("partner_rank", -1) if raw.get("partner_rank") is not None else -1),
                            "first_seat": int(raw.get("first_seat", -1) if raw.get("first_seat") is not None else -1),
                            "first_seat_rel": str(raw.get("first_seat_rel") or "")[:16],
                            "finish_ranks": str(raw.get("finish_ranks") or "")[:32],
                            "my_bean_delta": _parse_int_or_none(raw.get("my_bean_delta")),
                            "net_bean_delta": _parse_int_or_none(raw.get("net_bean_delta")),
                            "my_double_mult": max(raw_my_mult, econ.my_double_mult),
                            "partner_double_mult": max(raw_partner_mult, econ.partner_double_mult),
                            "opp_left_double_mult": max(raw_opp_l_mult, econ.opp_left_double_mult),
                            "opp_right_double_mult": max(raw_opp_r_mult, econ.opp_right_double_mult),
                            "my_effective_mult": raw_eff_mult if raw_eff_mult is not None else econ.my_effective_mult,
                            "max_risk_beans": raw_max_risk if raw_max_risk is not None else econ.max_risk_beans,
                            "table_double_mults": tbl_mults_csv,
                            "table_bean_deltas": str(raw.get("table_bean_deltas") or "")[:96],
                            "table_settle_flags": str(raw.get("table_settle_flags") or "")[:32],
                            "grade_multiplier": _parse_int_or_none(raw.get("grade_multiplier")),
                            "table_multiplier": _parse_float_or_none(raw.get("table_multiplier")),
                            "double_factor": _parse_float_or_none(raw.get("double_factor")),
                            "server_duration_s": _parse_int_or_none(raw.get("server_duration_s")),
                            "play_mode": str(raw.get("play_mode") or "assisted"),
                            "autoplay_used": 1 if int(raw.get("autoplay_used", 0) or 0) != 0 else 0,
                            "autoplay_plays": max(0, int(raw.get("autoplay_plays", 0) or 0)),
                            "autoplay_passes": max(0, int(raw.get("autoplay_passes", 0) or 0)),
                            "autoplay_no_double": max(0, int(raw.get("autoplay_no_double", 0) or 0)),
                            "autoplay_double": max(0, int(raw.get("autoplay_double", 0) or 0)),
                            "double_mode": str(raw.get("double_mode") or "")[:40],
                            "double_decision": str(raw.get("double_decision") or "")[:40],
                            "double_reason": str(raw.get("double_reason") or "")[:80],
                            "opening_strength": _parse_float_or_none(raw.get("opening_strength")),
                            "autoplay_pauses": max(0, int(raw.get("autoplay_pauses", 0) or 0)),
                            "deferred_turns": max(0, int(raw.get("deferred_turns", 0) or 0)),
                            "my_hosted_actions": max(0, int(raw.get("my_hosted_actions", 0) or 0)),
                            "partner_hosted_actions": max(0, int(raw.get("partner_hosted_actions", 0) or 0)),
                            "opp_hosted_actions": max(0, int(raw.get("opp_hosted_actions", 0) or 0)),
                            "my_team_bombs": max(0, int(raw.get("my_team_bombs", 0) or 0)),
                            "opp_team_bombs": max(0, int(raw.get("opp_team_bombs", 0) or 0)),
                            "total_actions": max(0, int(raw.get("total_actions", 0) or 0)),
                            "total_tricks": max(0, int(raw.get("total_tricks", 0) or 0)),
                            "episode_id": str(raw.get("episode_id") or "")[:128],
                            "capture_rel_path": rewritten_cap[:240],
                            "replay_rel_path": rewritten_replay[:240],
                            "strategy_snapshot": str(raw.get("strategy_snapshot") or "")[:512],
                            "device_id": row_dev,
                            "device_name": row_dev_name,
                            "archived": 1 if int(raw.get("archived", 0) or 0) != 0 else 0,
                        }

                        if existing is None:
                            cols = [*_MATCH_COLUMNS, "imported_from"]
                            placeholders = ", ".join("?" for _ in cols)
                            values = [
                                sid if c == "session_id" else (
                                    gid if c == "game_id" else (
                                        imported_from if c == "imported_from" else incoming_vals[c]
                                    )
                                )
                                for c in cols
                            ]
                            db.conn.execute(
                                f"INSERT INTO matches ({', '.join(cols)}) VALUES ({placeholders})",
                                values,
                            )
                            matches_added += 1
                        else:
                            updates = self._compute_monotonic_match_updates(existing, incoming_vals)
                            if updates:
                                set_sql = ", ".join(f"{col} = ?" for col in updates)
                                db.conn.execute(
                                    f"UPDATE matches SET {set_sql} WHERE session_id = ? AND game_id = ?",
                                    (*updates.values(), sid, gid),
                                )
                                matches_updated += 1
                            else:
                                matches_skipped += 1

                    for raw in telemetry_rows:
                        row_dev = str(raw.get("device_id") or source_device_id).strip().lower()[:64]
                        sid = _namespace_session_id(
                            str(raw.get("session_id") or ""),
                            origin_device_id=row_dev,
                            local_device_id=self._identity.device_id,
                        )
                        gid = str(raw.get("game_id") or "").strip()
                        sv = _parse_int_or_none(raw.get("state_version"))
                        if not sid or not gid or sv is None:
                            continue
                        t1_cards = str(raw.get("top1_cards") or "").strip()[:200]
                        t1_labels = str(raw.get("top1_labels") or "").strip()[:240]
                        t1_gap = _parse_float_or_none(raw.get("top1_top2_gap"))
                        cand_json = str(raw.get("candidates_json") or "").strip()[:4096]
                        pause_detail = str(raw.get("pause_detail") or "").strip()[:240]
                        cur = db.conn.execute(
                            """
                            INSERT OR IGNORE INTO turn_telemetry (
                                session_id, game_id, state_version, recorded_at, trick,
                                is_free_lead, hand_size, model_id, advice_status,
                                defer_code, top1_kind, top1_cards, top1_labels,
                                top1_score, top1_top2_gap, candidates_json, elapsed_ms,
                                autoplay_action, autoplay_pause_reason, pause_detail, device_id
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                sid,
                                gid,
                                sv,
                                str(raw.get("recorded_at") or "").strip() or _utc_now(),
                                int(raw.get("trick", 0) or 0),
                                1 if int(raw.get("is_free_lead", 0) or 0) != 0 else 0,
                                max(0, int(raw.get("hand_size", 0) or 0)),
                                str(raw.get("model_id") or "").strip(),
                                str(raw.get("advice_status") or "ready").strip() or "ready",
                                str(raw.get("defer_code") or "").strip(),
                                str(raw.get("top1_kind") or "").strip().lower(),
                                t1_cards,
                                t1_labels,
                                _parse_float_or_none(raw.get("top1_score")),
                                t1_gap,
                                cand_json,
                                _parse_float_or_none(raw.get("elapsed_ms")),
                                str(raw.get("autoplay_action") or "").strip(),
                                str(raw.get("autoplay_pause_reason") or "").strip(),
                                pause_detail,
                                row_dev,
                            ),
                        )
                        if cur.rowcount > 0:
                            telemetry_added += 1
                        else:
                            if t1_cards or t1_labels or t1_gap is not None or cand_json or pause_detail:
                                db.conn.execute(
                                    """
                                    UPDATE turn_telemetry
                                    SET top1_cards = CASE WHEN top1_cards = '' AND ? != '' THEN ? ELSE top1_cards END,
                                        top1_labels = CASE WHEN top1_labels = '' AND ? != '' THEN ? ELSE top1_labels END,
                                        top1_top2_gap = COALESCE(top1_top2_gap, ?),
                                        candidates_json = CASE WHEN candidates_json = '' AND ? != '' THEN ? ELSE candidates_json END,
                                        pause_detail = CASE WHEN pause_detail = '' AND ? != '' THEN ? ELSE pause_detail END
                                    WHERE session_id = ? AND game_id = ? AND state_version = ?
                                    """,
                                    (
                                        t1_cards, t1_cards,
                                        t1_labels, t1_labels,
                                        t1_gap,
                                        cand_json, cand_json,
                                        pause_detail, pause_detail,
                                        sid, gid, sv,
                                    ),
                                )
                            telemetry_skipped += 1

                    for raw in models_meta_rows:
                        mid = str(raw.get("model_id") or "").strip()[:128]
                        if not mid:
                            continue
                        db.conn.execute(
                            """
                            INSERT INTO model_metadata (
                                model_id, provider, backend, runtime, model_version,
                                training_version, encoding_version, algorithm, architecture,
                                artifact_sha256, artifact_bytes, classification, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(model_id) DO UPDATE SET
                                provider = CASE WHEN model_metadata.provider = '' AND excluded.provider != '' THEN excluded.provider ELSE model_metadata.provider END,
                                backend = CASE WHEN model_metadata.backend = '' AND excluded.backend != '' THEN excluded.backend ELSE model_metadata.backend END,
                                runtime = CASE WHEN model_metadata.runtime = '' AND excluded.runtime != '' THEN excluded.runtime ELSE model_metadata.runtime END,
                                model_version = CASE WHEN model_metadata.model_version = '' AND excluded.model_version != '' THEN excluded.model_version ELSE model_metadata.model_version END,
                                training_version = CASE WHEN model_metadata.training_version = '' AND excluded.training_version != '' THEN excluded.training_version ELSE model_metadata.training_version END,
                                encoding_version = CASE WHEN model_metadata.encoding_version = '' AND excluded.encoding_version != '' THEN excluded.encoding_version ELSE model_metadata.encoding_version END,
                                algorithm = CASE WHEN model_metadata.algorithm = '' AND excluded.algorithm != '' THEN excluded.algorithm ELSE model_metadata.algorithm END,
                                architecture = CASE WHEN model_metadata.architecture = '' AND excluded.architecture != '' THEN excluded.architecture ELSE model_metadata.architecture END,
                                artifact_sha256 = CASE WHEN model_metadata.artifact_sha256 = '' AND excluded.artifact_sha256 != '' THEN excluded.artifact_sha256 ELSE model_metadata.artifact_sha256 END,
                                artifact_bytes = COALESCE(model_metadata.artifact_bytes, excluded.artifact_bytes),
                                classification = CASE WHEN model_metadata.classification = '' AND excluded.classification != '' THEN excluded.classification ELSE model_metadata.classification END,
                                updated_at = CASE WHEN model_metadata.updated_at = '' AND excluded.updated_at != '' THEN excluded.updated_at ELSE model_metadata.updated_at END
                            """,
                            (
                                mid,
                                str(raw.get("provider") or "").strip()[:64],
                                str(raw.get("backend") or "").strip()[:64],
                                str(raw.get("runtime") or "").strip()[:64],
                                str(raw.get("model_version") or "").strip()[:128],
                                str(raw.get("training_version") or "").strip()[:128],
                                str(raw.get("encoding_version") or "").strip()[:128],
                                str(raw.get("algorithm") or "").strip()[:128],
                                str(raw.get("architecture") or "").strip()[:128],
                                str(raw.get("artifact_sha256") or "").strip().lower()[:64],
                                _parse_int_or_none(raw.get("artifact_bytes")),
                                str(raw.get("classification") or "").strip()[:64],
                                str(raw.get("updated_at") or "").strip() or _utc_now(),
                            ),
                        )
                        models_meta_upserted += 1

                    summary = {
                        "sessions_added": sessions_added,
                        "matches_added": matches_added,
                        "matches_updated": matches_updated,
                        "matches_skipped": matches_skipped,
                        "telemetry_added": telemetry_added,
                        "telemetry_skipped": telemetry_skipped,
                        "models_meta_upserted": models_meta_upserted,
                        "replays_added": replays_added,
                        "replays_updated": replays_updated,
                        "replays_skipped": replays_skipped,
                        "captures_added": captures_added,
                        "captures_updated": captures_updated,
                        "captures_skipped": captures_skipped,
                        "captures_conflicts": captures_conflicts,
                        "training_added": training_added,
                        "training_updated": training_updated,
                        "training_skipped": training_skipped,
                        "incidents_added": incidents_added,
                        "incidents_skipped": incidents_skipped,
                        "hand_cases_added": hand_cases_added,
                        "hand_cases_skipped": hand_cases_skipped,
                        "self_import": self_import,
                    }
                    db.conn.execute(
                        """
                        INSERT OR REPLACE INTO data_sync_history (
                            direction, bundle_id, mode, source_device_id, source_name,
                            archive_name, archive_sha256, recorded_at, summary_json
                        ) VALUES ('import', ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            bundle_id,
                            str(manifest.get("mode") or ""),
                            source_device_id,
                            source_device_name,
                            target_archive.name,
                            archive_sha,
                            _utc_now(),
                            json.dumps(summary, ensure_ascii=False, sort_keys=True),
                        ),
                    )
                    db.conn.commit()
                except Exception:
                    db.conn.rollback()
                    raise

            elapsed_s = round(time.perf_counter() - started, 2)
            conflict_note = f" · 冲突保留本地 {captures_conflicts} 处" if captures_conflicts else ""
            replay_note = (
                f"；牌谱 +{replays_added}"
                + (f" (更新 {replays_updated})" if replays_updated else "")
                if (replays_added or replays_updated)
                else ""
            )
            extras_note = ""
            if incidents_added:
                extras_note += f"；现场图 +{incidents_added}"
            if hand_cases_added:
                extras_note += f"；手牌案例 +{hand_cases_added}"
            message = (
                f"导入完成（{source_device_name or source_device_id[:8]}）："
                f"新增 {matches_added} 局"
                + (f" / 补全 {matches_updated} 局" if matches_updated else "")
                + f" / 跳过重复 {matches_skipped} 局"
                + replay_note
                + f"；抓包 +{captures_added}"
                + (f" (更新 {captures_updated})" if captures_updated else "")
                + f" / 跳过 {captures_skipped}"
                + f"；轨迹 +{training_added}{extras_note}{conflict_note}"
            )
            return {
                "ok": True,
                "bundle_id": bundle_id,
                "source_device_id": source_device_id,
                "source_device_name": source_device_name,
                "self_import": self_import,
                "archive_name": target_archive.name,
                "archive_sha256": archive_sha,
                "backup_path": str(backup_path) if backup_path is not None else "",
                "summary": summary,
                "conflicts": conflicts,
                "elapsed_s": elapsed_s,
                "message": message,
            }

    def import_bundles(self, paths: Sequence[Path | str]) -> dict[str, Any]:
        """Batch-import multiple dataset ZIP archives sequentially with aggregated counts."""
        items: list[dict[str, Any]] = []
        totals = {
            "bundles_ok": 0,
            "bundles_failed": 0,
            "matches_added": 0,
            "matches_updated": 0,
            "matches_skipped": 0,
            "replays_added": 0,
            "replays_updated": 0,
            "replays_skipped": 0,
            "captures_added": 0,
            "captures_updated": 0,
            "captures_skipped": 0,
            "training_added": 0,
            "incidents_added": 0,
            "hand_cases_added": 0,
        }
        errors: list[str] = []
        for raw in paths:
            p = Path(raw)
            try:
                res = self.import_bundle(p)
                items.append(res)
                totals["bundles_ok"] += 1
                s = res["summary"]
                for k in (
                    "matches_added", "matches_updated", "matches_skipped",
                    "replays_added", "replays_updated", "replays_skipped",
                    "captures_added", "captures_updated", "captures_skipped",
                    "training_added", "incidents_added", "hand_cases_added",
                ):
                    totals[k] += int(s.get(k, 0) or 0)
            except Exception as exc:
                totals["bundles_failed"] += 1
                errors.append(f"{p.name}: {exc}")
                items.append({"ok": False, "archive_name": p.name, "error": str(exc)})
        ok = totals["bundles_failed"] == 0 and totals["bundles_ok"] > 0
        if len(paths) == 1 and items:
            first = items[0]
            msg = str(first.get("message") or first.get("error") or "")
        else:
            msg = (
                f"批量导入完成（成功 {totals['bundles_ok']} / 失败 {totals['bundles_failed']}）："
                f"新增 {totals['matches_added']} 局"
                + (f" / 补全 {totals['matches_updated']} 局" if totals["matches_updated"] else "")
                + f" / 跳过重复 {totals['matches_skipped']} 局"
                + f"；抓包 +{totals['captures_added']}；轨迹 +{totals['training_added']}"
            )
            if errors:
                msg += f"（失败：{errors[0]}）"
        return {
            "ok": ok,
            "totals": totals,
            "items": items,
            "errors": errors,
            "message": msg,
        }

    @staticmethod
    def _read_jsonl_member(zf: zipfile.ZipFile, member: str) -> list[dict[str, Any]]:
        if member not in zf.namelist():
            return []
        text = zf.read(member).decode("utf-8")
        rows: list[dict[str, Any]] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                rows.append(obj)
        return rows

    @staticmethod
    def _compute_monotonic_match_updates(
        existing: sqlite3.Row, incoming: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Return only strictly richer fields (never overwrite populated data with empty/null)."""
        updates: dict[str, Any] = {}
        nullable_fill = (
            "started_at", "room_ticket", "room_base_score", "room_cap",
            "my_bean_delta", "net_bean_delta", "my_effective_mult", "max_risk_beans",
            "grade_multiplier", "table_multiplier", "double_factor",
            "server_duration_s", "opening_strength",
        )
        for col in nullable_fill:
            if existing[col] is None and incoming[col] is not None:
                updates[col] = incoming[col]

        string_fill = (
            "model_version", "model_sha256", "room_tag", "first_seat_rel",
            "finish_ranks", "table_double_mults", "table_bean_deltas",
            "table_settle_flags", "double_mode", "double_decision",
            "double_reason", "episode_id", "capture_rel_path", "replay_rel_path",
            "strategy_snapshot", "device_id", "device_name",
        )
        for col in string_fill:
            if not str(existing[col] or "").strip() and str(incoming[col] or "").strip():
                updates[col] = incoming[col]

        for col in ("my_seat", "my_rank", "partner_rank", "first_seat"):
            if int(existing[col] if existing[col] is not None else -1) < 0 and int(incoming[col]) >= 0:
                updates[col] = incoming[col]

        if int(existing["autoplay_used"] or 0) == 0 and int(incoming["autoplay_used"] or 0) != 0:
            updates["autoplay_used"] = 1
            if str(existing["play_mode"] or "assisted") == "assisted" and str(incoming["play_mode"] or ""):
                updates["play_mode"] = str(incoming["play_mode"])

        for col in (
            "my_double_mult",
            "partner_double_mult",
            "opp_left_double_mult",
            "opp_right_double_mult",
        ):
            if int(existing[col] or 1) <= 1 and int(incoming[col] or 1) > 1:
                updates[col] = incoming[col]

        monotonic_max = (
            "autoplay_plays", "autoplay_passes", "autoplay_no_double",
            "autoplay_double", "autoplay_pauses", "deferred_turns",
            "my_hosted_actions", "partner_hosted_actions", "opp_hosted_actions",
            "my_team_bombs", "opp_team_bombs", "total_actions", "total_tricks",
        )
        for col in monotonic_max:
            cur_v = int(existing[col] or 0)
            inc_v = int(incoming[col] or 0)
            if inc_v > cur_v:
                updates[col] = inc_v

        return updates


__all__ = [
    "BUNDLE_SCHEMA",
    "BUNDLE_SCHEMA_VERSION",
    "DataTransferError",
    "DataTransferService",
    "redact_incident_jpeg_bytes",
]
