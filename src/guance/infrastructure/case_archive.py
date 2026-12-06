"""Read a portable support case using bounded, validated public diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path, PureWindowsPath
import re
import zipfile
import zlib

MAX_ARCHIVE = 4 * 1024 * 1024
_CORE = {"manifest.json", "source.json", "events.jsonl"}
_SUMMARY = "摘要.txt"
_IMAGE = re.compile(r"frames/([0-9a-f]{64})\.png\Z")
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_IDS = {k: re.compile(prefix + r"[0-9a-f]{" + str(n) + r"}\Z")
        for k, prefix, n in (("id", "hc-", 32), ("session_id", "s-", 24),
                             ("game_id", "g-", 24), ("request_id", "r-", 24))}
_VERS = re.compile(r"[0-9]+(?:\.[0-9]+){0,4}\Z")


class CaseArchiveError(ValueError):
    """A short safe diagnostic suitable for the history list."""


def _require(ok, message):
    if not ok:
        raise CaseArchiveError(message)


def _integer(value, upper=2**63 - 1):
    return type(value) is int and 0 <= value <= upper


def _object(data):
    def unique(pairs):
        obj = dict(pairs)
        _require(len(obj) == len(pairs), "案例包含重复字段")
        return obj

    def reject_constant(_value):
        raise CaseArchiveError("案例数值无效")

    obj = json.loads(data, object_pairs_hook=unique, parse_constant=reject_constant)
    _require(type(obj) is dict, "案例记录格式无效")
    return obj


def _build_info(value):
    result = {}
    if isinstance(value, dict):
        for k in ("build_sha256", "glyph_sha256", "executable_sha256"):
            v = value.get(k)
            if isinstance(v, str) and _HASH.fullmatch(v):
                result[k] = v
        for k in ("app_version", "python_version"):
            v = value.get(k)
            if isinstance(v, str) and len(v) <= 32 and _VERS.fullmatch(v):
                result[k] = v
        if value.get("build_kind") in ("frozen_executable", "source", "source_tree"):
            result["build_kind"] = value["build_kind"]
        if type(value.get("frozen")) is bool:
            result["frozen"] = value["frozen"]
        if _integer(value.get("template_format"), 255):
            result["template_format"] = value["template_format"]
    result["omissions"] = {} if "build_sha256" in result else {"build": "not_recorded"}
    return result


class _Members(dict):
    def read(self, name):
        return self[name]


@dataclass
class CaseArchive:
    manifest: dict
    source: dict
    events: list[dict]
    images: dict[str, bytes]
    _case: object

    def as_case(self):
        """The caller owns this freshly reconstructed detached case."""
        return self._case


def _members(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        info = z.infolist()
        names = set(z.namelist())
        _require(3 <= len(info) <= 10 and len(info) == len(names) and _CORE <= names,
                 "案例 ZIP 的文件数量或名称无效")
        sizes = {"manifest.json": 512 * 1024, "source.json": 2 * 1024 * 1024 + 1024,
                 "events.jsonl": 4 * 1024 * 1024, _SUMMARY: 32 * 1024}
        _require(sum(i.file_size for i in info) <= 12 * 1024 * 1024, "案例展开后超过上限")
        content = _Members()
        for entry in info:
            limit = sizes.get(entry.filename, 1024 * 1024 if _IMAGE.fullmatch(entry.filename) else 0)
            _require(limit and entry.file_size <= limit and not (entry.flag_bits & 1)
                     and entry.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
                     "案例 ZIP 包含不支持的成员")
            with z.open(entry) as stream:
                payload = stream.read(limit + 1)
            _require(len(payload) == entry.file_size, "案例文件长度不符")
            content[entry.filename] = payload
    return content


def _parse(content):
    # This is the same card/slot/geometry validation used for local evidence.
    from .hand_cases import _Case, _KINDS, _PARTS, _code, _sha

    m = _object(content["manifest.json"])
    version = m.get("schema_version")
    _require(type(version) is int and version in (1, 2) and m.get("schema") == f"guance.hand-case.v{version}",
             "不支持的案例版本")
    for key, pattern in _IDS.items():
        value = m.get(key)
        _require(isinstance(value, str) and (pattern.fullmatch(value) or key == "request_id" and not value),
                 "案例回合标识无效")
    for key in ("state_version", "created_seq", "created_utc_ms", "updated_utc_ms"):
        _require(_integer(m.get(key)), "案例时间或版本无效")
    _require(m["updated_utc_ms"] < 253402300800000 and m["created_utc_ms"] < 253402300800000,
             "案例时间超过可显示范围")
    for key in ("marked", "turn_ended"):
        _require(type(m.get(key)) is bool, "案例状态无效")
    raw_source = content["source.json"]
    source = _object(raw_source)
    _require(m.get("source_bytes") == len(raw_source) and m.get("source_sha256") == _sha(raw_source)
             and set(source) <= set(_PARTS), "模型输入内容或指纹不符")
    frames = m.get("frames")
    _require(type(frames) is list and len(frames) <= 6, "案例图片索引无效")
    members = set(_CORE)
    if version == 2:
        members.add(_SUMMARY)
    for frame in frames:
        member = frame["member"]
        match = _IMAGE.fullmatch(member)
        _require(match and member not in members and member in content and match[1] == frame.get("sha256")
                 and frame.get("bytes") == len(content[member]) and _sha(content[member]) == match[1],
                 "案例图片索引或指纹不符")
        members.add(member)
    _require(members == set(content), "案例索引与 ZIP 成员不一致")
    lines = content["events.jsonl"].splitlines()
    _require(len(lines) <= 256 and all(0 < len(l) <= 128 * 1024 for l in lines), "事件时间线超过上限")
    prev = -1
    for row_bytes in lines:
        row = _object(row_bytes)
        _require(row.get("kind") in _KINDS | {"mark"} and all(row.get(k) == m[k] for k in
                 ("session_id", "game_id", "state_version")), "事件与案例回合不符")
        req = row.get("request_id", "")
        _require(type(req) is str and (not req or _IDS["request_id"].fullmatch(req)), "事件请求号无效")
        for k in ("seq", "last_seq", "monotonic_ns", "last_monotonic_ns", "utc_ms", "last_utc_ms", "count"):
            _require(_integer(row.get(k)), "事件时间线格式无效")
        _require(prev < row["seq"] <= row["last_seq"] and row["count"] > 0, "事件序号无效")
        prev = row["last_seq"]
        for k in ("frame_seq", "last_frame_seq", "related_seq"):
            if k in row:
                _require(_integer(row[k]), "帧或事件引用无效")
    safe = {k: m[k] for k in (*_IDS, "state_version", "created_seq", "created_utc_ms",
                                "updated_utc_ms", "marked", "turn_ended", "frames")}
    safe["build"] = _build_info(m.get("build"))
    safe["inputs"] = {k: {"error": _code(v["error"])} for k,v in m.get("inputs", {}).items()
                      if k in _PARTS and type(v) is dict and type(v.get("error")) is str}
    # Accept only measured counters, never copy arbitrary labels from an imported ZIP.
    count_names = {"observations", "vision_events", "waiting_vision_events", "queue_dropped",
                   "timeline_dropped", "write_failures", "superseded_requests"}
    safe["counts"] = {k:v for k,v in m.get("counts", {}).items() if k in count_names and _integer(v)}
    safe["image_omissions"] = {}
    case = _Case.revalidate(content, safe)
    from .case_window import validate_window_manifest
    case.capture_window = validate_window_manifest(
        m.get("capture_window") if version == 2 else None, turn_id=case.id,
        images=case.images, events=case.rows)
    recovery = m.get("recovery")
    if version == 2 and isinstance(recovery, dict):
        if (recovery.get("status") in {"verified_prefix", "checkpoint_fallback"}
                and type(recovery.get("tail_discarded")) is bool and _integer(recovery.get("last_seq"))
                and recovery["last_seq"] <= max(prev, 0)):
            case.recovery = {k: recovery[k] for k in ("status", "tail_discarded", "last_seq")}
    from .hand_cases import _json
    normalized = case.manifest(_json(case.source))
    return CaseArchive(normalized, case.source, case.rows, case.images, case)


def read_case_bytes(data: bytes) -> CaseArchive:
    try:
        _require(isinstance(data, bytes) and 0 < len(data) <= MAX_ARCHIVE, "案例 ZIP 超过 4 MiB 或为空")
        return _parse(_members(data))
    except CaseArchiveError:
        raise
    except (OSError, KeyError, TypeError, ValueError, OverflowError, AttributeError, RecursionError,
            zipfile.BadZipFile, zlib.error, NotImplementedError, RuntimeError) as error:
        raise CaseArchiveError("案例 ZIP 损坏或格式无效") from error


def read_case_archive(path: Path) -> CaseArchive:
    """Read a bounded local ZIP in memory. No archive paths are extracted."""
    _require(not PureWindowsPath(path).drive.startswith("\\\\"), "请选择本地案例 ZIP")
    with Path(path).open("rb") as file:
        data = file.read(MAX_ARCHIVE + 1)
    return read_case_bytes(data)
