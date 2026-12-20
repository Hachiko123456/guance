"""Bounded local evidence for one observer turn. No capture or UI dependencies.

The producer submits detached, size-limited records. One writer owns all case
state. A command seals its preceding batch, including any overflow counts.
Only authenticated snapshots produced by this writer are eligible for export.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import math
import os
import re
import secrets
import struct
import sys
import tempfile
import threading
import time
import zipfile
from collections import Counter, deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cache
from importlib.resources import files
from pathlib import Path
from urllib.parse import unquote, urlsplit

from guance import __version__
from guance.domain.hand_matching import check_selection, printed_face
from guance.ports.vision import HandReading, VisibleCard
from guance.contracts import (
    ADVICE_CONTRACT_ALIASES, PUBLIC_GAME_CONTRACT_ALIASES, CanonicalPublicGameView, DeclaredFacts,
    decode_canonical_advice, validate_advice_for_view,
)
from guance.domain.cards import RANK_NAMES
from guance.infrastructure.case_recovery import EMPTY_BASE, CaseJournal
from guance.infrastructure.case_window import IncidentWindow, WindowEvent
from guance.ports.model import DANKS_PROVIDERS, MODEL_MESSAGES

_MIB = 1024 * 1024
_CASE_BYTES = 4 * _MIB
_STORE_BYTES = 32 * _MIB
_CASES = 8
_AGE = 7 * 24 * 3600
_CROPS = 6
_EVENT_ROWS = 256
_QUEUE_ROWS = 96
_QUEUE_BYTES = 4 * _MIB
_COMMAND_LIMIT = 8
_SOURCE_BYTES = 2 * _MIB
_PNG_BYTES = _MIB
_CHECKPOINT_SECONDS = 1.0
_JOURNAL_SECONDS = 0.18
_SUMMARY_MEMBER = "摘要.txt"
_CASE_ID = re.compile(r"hc-[0-9a-f]{32}\Z")
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_FACE = re.compile(r"(?:[BR]J|(?:10|[2-9AJQK])(?:[CSD]|H\*?))\Z")
_KINDS = frozenset("turn submitted deferred model_ready model_error vision display cleared runtime".split())
_VISUAL = {"vision", "display"}
_CODES = frozenset("""
    waiting ready pass error unavailable timeout deferred pending skipped cleared published applied
    started stopped stopping closed paused restored failed active inactive submitted model_ready
    model_error turn waiting_turn waiting_advice waiting_candidate waiting_context waiting_model
    no_candidate no_candidates invalid_advice turn_changed state_changed session_changed game_changed
    model_pending model_timeout model_loading model_unavailable model_not_ready context_cleared
    waiting_window ambiguous_window unavailable_window capture_error waiting_frame frame_stale
    resizing waiting_table waiting_hand hand_obscured unstable_layout uncertain_corner
    inconsistent_hand confirming_hand hand_changed target_unavailable vision_error match mismatch
    insufficient_public_evidence insufficient_evidence stale_result stale_request stale_frame
    worker_exited capture_stopped capture_started network_restored disconnected reconnected
    live_declaration_unverified public_history_origin_unverified self_private_history_unverified
    transport_completeness_unverified declaration_unverified history_incomplete known unknown
    absent unsupported live_capture synthetic_normal_entry before after display protocol_hand
    invalid_context other_turn LIVE_DECLARATION_AMBIGUOUS LIVE_EXCHANGE_VARIANT_UNSUPPORTED
    LIVE_PLAY_DOES_NOT_BEAT LIVE_PROTOCOL_VARIANT_UNSUPPORTED LIVE_RULES_PROVIDER_UNAVAILABLE
    LIVE_STATE_UNAVAILABLE
""".split()) | MODEL_MESSAGES.keys()
_LABELS = frozenset("""
    单张 对子 三张 三带二 顺子 三连对 钢板 炸弹 同花顺 四王炸 不出 过牌 出牌
    Single Pair Triple TriplePlus Straight StraightPair StraightTriple Bomb StraightFlush FourKings
    PASS pass single pair triple full straight serial_pair serial_triple bomb sflush rocket play
""".split())
_COMBOS = _LABELS | set("0 1 2 3 4 5 6 7 8 9 10 triple+1 triple+2 four+2".split())
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_BUILD_LOCK = threading.Lock()


def _json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@cache
def _measure_build():
    """Called under _BUILD_LOCK by the writer on the first new case in this process."""
    frozen = bool(getattr(sys, "frozen", False))
    info = {"app_version": __version__, "frozen": frozen, "python_version": sys.version.split()[0],
            "build_kind": "frozen_executable" if frozen else "hand_review_sources", "omissions": {}}
    try:
        if frozen:
            with Path(sys.executable).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            info["executable_sha256"] = digest
        else:
            aggregate = hashlib.sha256()
            root = files("guance")
            for name in ("contracts.py", "application/hand_review.py", "infrastructure/hand_cases.py",
                         "application/case_summary.py", "infrastructure/case_recovery.py",
                         "infrastructure/case_window.py", "infrastructure/case_archive.py",
                         "infrastructure/vision/hand.py", "infrastructure/vision/glyphs.py",
                         "infrastructure/vision/recognition.py", "presentation/live_hand.py",
                         "presentation/hand_session.py"):
                data = root.joinpath(*name.split("/")).read_bytes()
                aggregate.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
            digest = aggregate.hexdigest()
        info["build_sha256"] = digest
    except (OSError, ImportError):
        info["omissions"]["build_sha256"] = "build_unreadable"
    try:
        glyphs = files("guance.infrastructure.vision").joinpath("hand_glyphs.json").read_bytes()
        info["glyph_sha256"] = _sha(glyphs)
        fmt = json.loads(glyphs).get("format")
        if _int(fmt, 1, 65535):
            info["template_format"] = fmt
    except (OSError, ImportError, ValueError, AttributeError):
        info["omissions"]["glyphs"] = "template_unavailable"
    return info


def _int(value, low=0, high=2**63 - 1) -> bool:
    return type(value) is int and low <= value <= high


def _code(value) -> str:
    if type(value) is str and len(value) <= 80 and value in _CODES:
        return value
    return "" if value is None or type(value) is str and not value else "other"


def _sequence(value, maximum, valid) -> bool:
    return type(value) in (list, tuple) and len(value) <= maximum and all(valid(v) for v in value)


def _rect(value) -> bool:
    return (_sequence(value, 4, lambda n: _int(n, 0, 16384)) and len(value) == 4
            and value[0] < value[2] and value[1] < value[3])


def _event_fields(event: dict) -> dict:
    body = {"kind": event["kind"]}
    for key in ("reason", "status", "comparison", "edge"):
        if key in event:
            body[key] = _code(event[key])
    for key, low, high in (
        ("width", 0, 16384), ("height", 0, 16384), ("display_width", 0, 16384),
        ("display_height", 0, 16384), ("candidate_index", -1, 4),
        ("candidate_rank", 0, 5), ("candidate_count", 0, 5), ("epoch", 0, 2**53),
        ("my_seat", 0, 3), ("current_seat", 0, 3), ("public_action_index", 0, 10000),
    ):
        if _int(event.get(key), low, high):
            body[key] = event[key]
    for key in ("published", "visible"):
        if type(event.get(key)) is bool:
            body[key] = event[key]
    elapsed = event.get("elapsed_ms")
    if type(elapsed) in (float, int) and 0 <= elapsed <= 86400000:
        body["elapsed_ms"] = elapsed
    if event["kind"] not in _VISUAL:
        return body
    for key in ("faces", "target_faces", "missing", "extra"):
        value = event.get(key)
        if _sequence(value, 27, lambda s: type(s) is str and len(s) <= 4 and _FACE.fullmatch(s)):
            body[key] = list(value)
    for key in ("selected_slots", "target_slots"):
        value = event.get(key)
        if _sequence(value, 27, lambda i: _int(i, 1, 27)) and len(set(value)) == len(value):
            body[key] = sorted(value)
    if _rect(event.get("crop_box")):
        body["crop_box"] = list(event["crop_box"])
    if _sequence(event.get("corners"), 27, _rect):
        body["corners"] = [list(r) for r in event["corners"]]
    for key in ("candidate_index", "candidate_rank", "candidate_count", "selected_slots", "target_slots",
                "faces", "target_faces", "missing", "extra", "corners", "width", "height",
                "display_width", "display_height"):
        if key in event and key not in body:
            body["evidence_error"] = "invalid_" + key
            break
    crop = event.get("crop_box")
    if crop is not None and "crop_box" not in body and not (type(crop) in (list, tuple) and not len(crop)):
        body["evidence_error"] = "unsafe_geometry"
    return body


# Explicit wire shapes bound copying even when an otherwise valid DTO carries
# an enormous or private extension. Actual contract/semantic validation runs
# on the writer. None is a scalar leaf; a (shape, limit) pair is an array.
def _fields(names):
    return dict.fromkeys(names.split())


_ACTION = {**_fields("index player kind combo_type next_player trick"), "cards": (None, 27)}
_VIEW = {**_fields("schema_version ruleset_id session_id game_id state_version my_seat "
                   "current_seat first_seat partner_seat level phase trick free_lead "
                   "visibility completeness"), "hand": (None, 27), "remaining": (None, 4),
         "ambiguities": (None, 0), "lead_action": _ACTION, "public_history": (_ACTION, 10000)}
_META = object()
_MODEL_VERSIONS = {
    "top10_selector_v12_calibrated_tactics1", "v3",
    "danks_v4_schema_v2", "danks_v4_schema_v2-v45-phase3-100k", "v45",
    "danks_v4_schema_v2-v46-r2-iter02", "danks_v4_schema_v2-v46-r2-iter03",
    "danks_v5_schema_v3", "danks_v5_schema_v3-v50-r4-iter03-a100",
    "danks_v5_schema_v3-v51-dual-u0080", "danks_v5_schema_v3-p3-2-dual-shared-blade", "v50",
}
_SCORE_KINDS = {"danks_v3_selector_logit", "danks_v4_policy_logit", "danks_v5_policy_logit", "policy"}
_META_VALUES = {
    "provider": set(DANKS_PROVIDERS), "model_version": _MODEL_VERSIONS, "score_kind": _SCORE_KINDS,
    "action_version": {"danks.action.v1", "danks_v4.action.v1", "danks_v5.action.v1"},
    "strategy": {"structured-topk-selector", "danks-v4-full-action-set", "danks-v5-full-action-set"},
    "backend": {"torch", "onnx"}, "runtime": {"torch", "onnx"}, "input_contract": PUBLIC_GAME_CONTRACT_ALIASES,
    "output_contract": ADVICE_CONTRACT_ALIASES, "wire_input_contract": PUBLIC_GAME_CONTRACT_ALIASES,
    "wire_output_contract": ADVICE_CONTRACT_ALIASES,
}
_CANDIDATE = {**_fields("kind label score score_kind rank claim_kind"), "cards": (None, 27),
              "claim": (None, 27), "metadata": _META}
_RESULT = {**_fields("schema_version session_id game_id state_version request_id elapsed_ms "
                     "status error_code model_fingerprint score_kind provider model_version"),
           "candidates": (_CANDIDATE, 5), "metadata": _META}
_DECL = {**_fields("declaration_schema rank_encoding declaration_ruleset rules_semantic_sha256 "
                   "family comparison_rank suit length protocol_length"), "declared_ranks": (None, 8),
         "canonical_cards": (None, 28), "canonical_action_cards": (None, 28),
         "wild_assignments": (_fields("physical_card assigned_rank assigned_suit substituted"), 4)}
_FACT = {**_fields("status reason"), "declaration": _DECL}
_FACTS = {**_fields("schema history_origin transport_contiguous public_history_complete "
                    "history_complete_value transport_value"), "current_winning_declaration": _FACT,
          "history_declarations": ({**_FACT, "index": None}, 10000)}
_PARTS = {"view": (_VIEW, "public_history"), "declared_facts": (_FACTS, "history_declarations"),
          "result": (_RESULT, "candidates")}


def _project(value, shape, budget):
    # A node budget also bounds transient allocation before JSON encoding.
    budget[0] -= 1
    if budget[0] < 0:
        raise ValueError("source_limit")
    if shape is _META:
        if type(value) is not dict:
            return {}
        clean = {k: value[k] for k, allowed in _META_VALUES.items()
                 if type(value.get(k)) is str and len(value[k]) <= 80 and value[k] in allowed}
        clean.update({k: value[k] for k in ("test_only", "legacy") if type(value.get(k)) is bool})
        return clean
    if value is None:
        return None
    if type(shape) is dict and type(value) is dict:
        return {k: _project(value[k], s, budget) for k, s in shape.items() if k in value}
    if type(shape) is tuple and type(value) in (tuple, list):
        if len(value) > shape[1]:
            raise ValueError("source_limit")
        return [_project(v, shape[0], budget) for v in value]
    if shape is None:
        if type(value) is str and len(value) <= 128:
            return value
        if type(value) is bool or _int(value, -(2**63)) or type(value) is float and math.isfinite(value):
            return value
    raise ValueError("invalid_source")


def _snapshot_source(source, raw_identity, identity):
    parts, notes = {}, {}
    if type(source) is not dict:
        return parts, notes
    left = _SOURCE_BYTES
    for name, (shape, items) in _PARTS.items():
        raw = source.get(name)
        if raw is None:
            continue
        values = raw.get(items) if type(raw) is dict else None
        note = {"input_count": len(values) if type(values) in (list, tuple) else 0}
        notes[name] = note
        try:
            if name in ("view", "result"):
                keys = ("session_id", "game_id", "state_version")
                if name == "result":
                    keys += ("request_id",)
                if type(raw) is not dict or any(raw.get(k) != raw_identity[k] for k in keys):
                    raise ValueError("identity_mismatch")
            item = _project(raw, shape, [125000])
            if name in ("view", "result"):
                item.update({k: identity[k] for k in keys})
            if name == "result":
                # A free-form worker message/label can contain paths or private text.
                item["error_message"] = ""
                item["error_code"] = _code(item.get("error_code"))
                candidates = item.get("candidates", [])
                for obj in (item, *candidates):
                    for k, allowed in (("model_version", _MODEL_VERSIONS), ("score_kind", _SCORE_KINDS),
                                       ("claim_kind", {"", "declared", "declaration"})):
                        if k in obj and obj[k] not in allowed:
                            obj[k] = "unrecorded"
                            note["description_redacted"] = True
                for rank, c in enumerate(candidates, 1):
                    if c.get("kind") not in _COMBOS:
                        raise ValueError("invalid_source")
                    if "rank" in c and (type(c["rank"]) is not int or c["rank"] != rank):
                        raise ValueError("invalid_source")
                    if c.get("label") not in _LABELS:
                        c["label"] = c["kind"]
            if name == "declared_facts":
                for k in ("history_origin", "public_history_complete", "transport_contiguous"):
                    if k in item:
                        item[k] = _code(item[k])
                for fact in [item["current_winning_declaration"], *item.get("history_declarations", [])]:
                    if "reason" in fact:
                        fact["reason"] = _code(fact["reason"])
            data = _json(item)
            if len(data) > left:
                raise ValueError("source_limit")
            parts[name] = data
            left -= len(data)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            note["error"] = str(exc) if str(exc) in ("identity_mismatch", "source_limit") else "invalid_source"
    return parts, notes


@dataclass
class _Observation:
    case_id: str
    body: dict
    frame: int | None
    source: dict
    notes: dict
    png: bytes | None
    size: int
    seq: int = 0
    mono: int = 0
    utc: int = 0
    last_seq: int = 0
    last_mono: int = 0
    last_utc: int = 0
    last_frame: int | None = None
    count: int = 1

    @property
    def priority(self):
        if self.notes or self.body["kind"] == "turn":
            return 2
        return 0 if self.body["kind"] == "vision" else 1


class _Batch:
    def __init__(self):
        self.items: list[_Observation] = []
        self.losses: dict[str, Counter] = {}
        self.size = 0

    def _lose(self, item):
        if item.case_id not in self.losses and len(self.losses) >= _QUEUE_ROWS:
            del self.losses[next(iter(self.losses))]
        counts = self.losses.setdefault(item.case_id, Counter())
        counts["queue_dropped"] += item.count
        if item.body["kind"] == "vision":
            counts["queue_dropped_vision"] += item.count

    def add(self, item):
        if self.items and not item.notes:
            prev = self.items[-1]
            if (not prev.notes and prev.body == item.body and prev.png == item.png
                    and (prev.frame is None) == (item.frame is None)):
                prev.last_seq, prev.last_mono, prev.last_utc = item.seq, item.mono, item.utc
                prev.last_frame = item.frame
                prev.count += 1
                return
        while self.items and (len(self.items) >= _QUEUE_ROWS or self.size + item.size > _QUEUE_BYTES):
            index = min(range(len(self.items)), key=lambda i: self.items[i].priority)
            if self.items[index].priority > item.priority:
                self._lose(item)
                return
            victim = self.items.pop(index)
            self.size -= victim.size
            self._lose(victim)
        self.items.append(item)
        self.size += item.size


def _native_rows(event: dict) -> list[int] | None:
    """Invert the supported full-width classic table with an optional top window decoration.

    A cropped PNG cannot locate a table in a sidebar, arbitrary padding or a
    different window. Require independent agreement of the native dimensions,
    the centered horizontal grid, corner sizes, both card rows and tight crop.
    """
    try:
        from .vision.hand import CARD_WIDTH, HEIGHT, HOME_TOP, LIFT, WIDTH
    except ImportError:
        return None
    width, height = event.get("width", 0), event.get("height", 0)
    box, corners = event.get("crop_box"), event.get("corners")
    faces = event.get("faces", ())
    if width < 400 or height < 210 or not box or not corners or len(corners) != len(faces):
        return None
    scale = width / WIDTH
    inset = height - HEIGHT * scale
    if not -1 <= inset <= 0.12 * HEIGHT * scale:
        return None
    left, top, right, bottom = box
    if right > width or bottom > height or (right - left) * (bottom - top) > 1_500_000:
        return None
    xs, ys, rs, bs = zip(*corners)
    margins = (min(xs) - left, min(ys) - top, right - max(rs), bottom - max(bs))
    if not all(0 <= margin <= 4 for margin in margins):
        return None
    if abs((xs[0] + xs[-1]) / scale + CARD_WIDTH - 1 - WIDTH) > 17:
        return None
    if len(xs) > 1:
        pitch = (xs[-1] - xs[0]) / (len(xs) - 1)
        if not 26.5 * scale - 1 <= pitch <= 53 * scale + 1:
            return None
        if any(abs(x - (xs[0] + index * pitch)) > 1 + scale for index, x in enumerate(xs)):
            return None
    raised = []
    for slot, (face, (x, y, r, b)) in enumerate(zip(faces, corners), 1):
        corner_height = 67 if face in ("RJ", "BJ") else 55
        if abs(r - x - 28 * scale) > 1.5 or abs(b - y - corner_height * scale) > 1.5:
            return None
        native_y = (y - inset) / scale
        tolerance = 6 + 1 / scale
        if abs(native_y - HOME_TOP) <= tolerance:
            continue
        if abs(native_y - (HOME_TOP - LIFT)) > tolerance:
            return None
        raised.append(slot)
    return raised


def _safe_png(data: bytes, event: dict) -> bytes:
    """Repaint only the authorized card corners in the already validated native frame."""
    left, top, right, bottom = event["crop_box"]
    w, h = right - left, bottom - top
    # Pass only native RGB/gray pixel chunks to the decoder. Profiles, PNG
    # text/APNG chunks and trailing payloads never enter the output image.
    if (data[:16] != _PNG_SIGNATURE + b"\0\0\0\rIHDR" or len(data) < 45
            or struct.unpack_from(">II", data, 16) != (w, h) or data[24] != 8
            or data[25] not in (0, 2, 4, 6) or data[26:29] != bytes(3)):
        raise ValueError("invalid_png")
    pos, end, chunks = 33, False, [data[:33]]
    while pos + 12 <= len(data):
        n = int.from_bytes(data[pos:pos + 4], "big")
        tag = data[pos + 4:pos + 8]
        stop = pos + n + 12
        if stop > len(data):
            break
        if tag == b"IDAT":
            chunks.append(data[pos:stop])
        elif tag == b"IEND" and not n:
            chunks.append(data[pos:stop])
            end = True
            break
        elif tag[0] & 32 == 0:
            break
        pos = stop
    if not end:
        raise ValueError("invalid_png")
    import cv2
    import numpy as np

    try:
        pixels = cv2.imdecode(np.frombuffer(b"".join(chunks), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if pixels is None or pixels.shape[:2] != (h, w):
            raise ValueError("invalid_png")
        if pixels.ndim == 2:
            pixels = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
        elif pixels.shape[2] == 4:
            visible = pixels[:, :, 3] == 255
            pixels = pixels[:, :, :3].copy()
            pixels[~visible] = 0
        safe = np.zeros_like(pixels)
        for x, y, r, b in event["corners"]:
            roi = (slice(y - top, b - top), slice(x - left, r - left))
            safe[roi] = pixels[roi]
        ok, encoded = cv2.imencode(".png", safe, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok or encoded.nbytes > _PNG_BYTES:
            raise ValueError("image_limit")
        return encoded.tobytes()
    except cv2.error:
        raise ValueError("invalid_png") from None


class _Case:
    def __init__(self, case_id, identity, utc, created_seq, build=None):
        self.id = case_id
        self.identity = {k: identity[k] for k in ("session_id", "game_id", "state_version")}
        self.created = self.updated = utc
        self.created_seq = created_seq
        self.retained_us = created_seq  # local retention clock, never serialized in a portable ZIP
        if build is None:
            with _BUILD_LOCK:
                build = _measure_build()
        self.build = build
        self.request = ""
        self.marked = self.ended = self.published = False
        self.reason = self.status = ""
        self.rows: list[dict] = []
        self.source: dict = {}
        self.inputs: dict = {}
        self.counts = Counter()
        self.omissions = Counter()
        self.frames: dict[str, dict] = {}
        self.latest: dict[str, dict] = {}
        self.images: dict[str, bytes] = {}
        self.view: CanonicalPublicGameView | None = None
        self.hand = Counter()
        self.last_body: dict | None = None
        self.last_image = None
        self.capture_window: dict = {}
        self.recovery: dict = {}
        self._window: IncidentWindow | None = IncidentWindow(case_id)
        self._geometry: dict[str, dict] = {}
        self._image_rows: dict[int, str] = {}
        self._byte_drops: set[str] = set()

    def _set_view(self):
        wire = self.source.get("view")
        self.view = CanonicalPublicGameView.from_dict(wire) if wire else None
        self.hand = Counter(map(printed_face, self.view.hand)) if self.view else Counter()

    def _source(self, item):
        request = item.body["request_id"]
        if request and item.body["kind"] in ("turn", "submitted", "model_ready", "model_error"):
            if self.request and self.request != request:
                self.counts["superseded_requests"] += 1
                self.source.pop("result", None)
                self.inputs.pop("result", None)
            self.request = request
        for name, note in item.notes.items():
            info = dict(note)
            try:
                if "error" in info:
                    raise ValueError()
                wire = json.loads(item.source[name])
                if name == "view":
                    wire = CanonicalPublicGameView.from_dict(wire).to_dict()
                elif name == "declared_facts":
                    facts = DeclaredFacts.from_dict(wire)
                    if self.view is None:
                        info["error"] = "view_missing"
                        raise ValueError()
                    facts.validate_for_view(self.view)
                    wire = facts.to_dict()
                else:
                    result = decode_canonical_advice(wire)
                    if result.provider not in DANKS_PROVIDERS or (self.request and request != self.request):
                        raise ValueError()
                    if self.view:
                        facts = self.source.get("declared_facts")
                        validate_advice_for_view(self.view, result,
                                                 declared_facts=DeclaredFacts.from_dict(facts) if facts else None)
                    wire = result.to_dict()
                data = _json(wire)
                if name == "view" and self.view and wire != self.source["view"]:
                    info["error"] = "view_conflict"
                    raise ValueError()
                info.update(bytes=len(data), sha256=_sha(data),
                            saved_count=len(wire.get(_PARTS[name][1], [])))
                self.source[name] = wire
            except (TypeError, ValueError, KeyError, AttributeError, OverflowError):
                info.setdefault("error", "invalid_source")
                info["saved_count"] = 0
                if name in self.source:
                    self.counts["rejected_source_updates"] += 1
                    continue
            self.inputs[name] = info
            if name == "view":
                self._set_view()

    def _forget_image(self, sha, reason):
        del self.images[sha]
        del self.frames[sha]
        for row in self.rows:
            if row.get("image_sha256") == sha:
                del row["image_sha256"]
                row["image_status"] = reason
        self.last_body = self.last_image = None
        self.omissions[reason] += 1
        if reason == "case_bytes" and self._window is not None:
            self._byte_drops.add(sha)
        if self._window is None and self.capture_window:
            for trigger in self.capture_window["triggers"]:
                refs = [r for r in trigger["frames"] if r["sha256"] != sha]
                if len(refs) != len(trigger["frames"]):
                    trigger.update(frames=refs, retained_start_ns=refs[0]["monotonic_ns"] if refs else None,
                                   retained_end_ns=refs[-1]["monotonic_ns"] if refs else None)
                    trigger["partial_reasons"] = sorted({*trigger["partial_reasons"], "archive_budget"})
            self.capture_window["representatives"] = [
                r for r in self.capture_window["representatives"] if r["sha256"] != sha]

    def _relink_image(self, sha):
        # One SHA eviction counts once even if several timeline rows used it.
        # Restoring its validated bytes also restores those rows and the count.
        reasons = set()
        for row in self.rows:
            if self._image_rows.get(row["seq"]) == sha and row.get("image_status") in ("frame_limit", "case_bytes"):
                reasons.add(row["image_status"])
                row.update(image_sha256=sha, image_status="retained")
        for reason in reasons:
            self.omissions[reason] -= 1
            if not self.omissions[reason]:
                del self.omissions[reason]

    def _observe_window(self, item, row):
        window = self._window
        if window is None:
            return
        # A timeline row may coalesce several producer batches. Send only the
        # new, measured endpoints. No raw producer PNG reaches this boundary.
        sample = {**row, "seq": item.seq, "monotonic_ns": item.mono, "utc_ms": item.utc,
                  "count": item.count}
        if item.frame is not None:
            sample["frame_seq"] = item.frame
        sha = row.get("image_sha256")
        data = self.images.get(sha)
        for last in (False, True) if item.count > 1 else (False,):
            event = WindowEvent.from_row(self.id, sample, last=last)
            if event is not None:
                window.observe(event, sha256=sha, masked_png=data)
        if data is not None:
            self._geometry[sha] = self.frames[sha]
            self._image_rows[row["seq"]] = sha
        resident = window.retained_sha256
        self._byte_drops.intersection_update(resident)
        for key in self._geometry.keys() - resident:
            del self._geometry[key]
        # The ordinary case and the window share the same immutable bytes.
        # Count any case-only frames left from an earlier request against the
        # same 16 MiB even after the window has released them.
        exclusive = [key for key in self.images if key not in resident]
        total = window.retained_bytes + sum(len(self.images[key]) for key in exclusive)
        for key in exclusive:
            if total <= 16 * _MIB:
                break
            total -= len(self.images[key])
            self._forget_image(key, "frame_limit")

    def _select_window(self, now_ns=None):
        if self._window is None:
            return
        report, pins = self._window.snapshot(now_ns=now_ns)
        # The window ranks trigger / nearest before / nearest after first,
        # regardless of elapsed time. Spare slots keep first and recent images.
        wanted = ([sha for sha in pins if sha in self._geometry and sha not in self._byte_drops]
                  if report["triggers"] else [])
        ordinary = sorted(self.images, key=lambda sha: self.frames[sha]["seq"])
        selected = tuple(dict.fromkeys((*wanted, *ordinary[:1], *reversed(ordinary))))[:_CROPS]
        for sha in self.images.keys() - set(selected):
            self._forget_image(sha, "frame_limit")
        for sha in wanted:
            if sha in selected and sha not in self.images:
                self.images[sha], self.frames[sha] = pins[sha], self._geometry[sha]
                self._relink_image(sha)
        self.capture_window, _ = self._window.snapshot(surviving=self.images, now_ns=now_ns)

    def _finish_window(self, reason, now_ns=None):
        if self._window is not None:
            self._select_window(now_ns)
            self._window.close(reason)
            self._window = None
            self._geometry.clear()
            self._image_rows.clear()
            self._byte_drops.clear()
        # Archived clocks cannot extend coverage. The writer can only close a
        # collecting incident, preserving an already observed elapsed boundary.
        for trigger in self.capture_window.get("triggers", ()):
            if trigger.get("end") == "collecting":
                trigger["end"] = reason
                trigger["partial_reasons"] = sorted({*trigger["partial_reasons"], reason})

    def _visual_error(self, body, frame):
        if "evidence_error" in body:
            return body["evidence_error"]
        status = body.get("status")
        faces = body.get("faces", [])
        targets = body.get("target_slots", [])
        chosen = body.get("selected_slots", [])
        if status == "waiting":
            if any(body.get(k) for k in ("faces", "target_faces", "target_slots", "selected_slots",
                                          "crop_box", "corners", "missing", "extra")):
                return "unverified_hand"
            return ""
        if status not in ("ready", "pass", "match", "mismatch") or frame is None:
            return "unverified_hand"
        if body["request_id"] != self.request or not self.view:
            return "unverified_hand"
        rank = RANK_NAMES.get(self.view.level, str(self.view.level))
        own_faces = Counter(f + "*" if f == rank + "H" else f for f in self.hand.elements())
        if Counter(faces) != own_faces:
            return "unverified_hand"
        if any(slot > len(faces) for slot in targets + chosen):
            return "invalid_slots"
        if "crop_box" in body or body.get("corners"):
            native = _native_rows(body)
            if native is None:
                return "unsafe_geometry"
            if native != chosen:
                if body["kind"] == "vision":
                    return "selection_geometry_mismatch"
                body["display_selection_differs_from_frame"] = True
        candidates = self.source.get("result", {}).get("candidates", [])
        if not candidates:
            return "unverified_target" if targets or body.get("target_faces") else ""
        index = body.get("candidate_index", body.get("candidate_rank", 1) - 1)
        if (not 0 <= index < len(candidates) or body.get("candidate_rank", index + 1) != index + 1
                or body.get("candidate_count", len(candidates)) != len(candidates)):
            return "invalid_candidate"
        target = [printed_face(card) for card in candidates[index]["cards"]]
        if (status == "pass") != (not target) or Counter(body.get("target_faces", [])) != Counter(target):
            return "target_mismatch"
        reading = HandReading(tuple(VisibleCard(f, i in chosen, (0, 0, 0, 0))
                                    for i, f in enumerate(faces, 1)))
        check = check_selection(reading, target)
        if targets != [i + 1 for i in check.target_slots]:
            return "target_slots_mismatch"
        body.update(candidate_index=index, candidate_rank=index + 1, comparison=check.status,
                    missing=list(check.missing), extra=list(check.extra))
        return ""

    def _validate_visual(self, body, frame):
        error = self._visual_error(body, frame)
        if error:
            body.update(evidence_error=error, hand_verified=False, faces=[], target_faces=[],
                        selected_slots=[], target_slots=[])
            for key in ("corners", "crop_box", "comparison", "missing", "extra", "candidate_index",
                        "candidate_rank", "candidate_count", "published", "visible"):
                body.pop(key, None)
        return error

    def _image(self, item, body, error):
        if item.png is None:
            return body.get("image_status", "not_supplied")
        if error:
            return error
        if body.get("status") == "waiting" or not body.get("faces"):
            return "unverified_hand"
        if not body.get("corners") or not body.get("crop_box"):
            return "unsafe_geometry"
        cache_key = (_sha(item.png), body.get("width"), body.get("height"),
                     body.get("crop_box"), body.get("corners"))
        if self.last_image and cache_key == self.last_image[0]:
            sha = self.last_image[1]
        else:
            try:
                data = _safe_png(item.png, body)
            except (ValueError, ImportError) as exc:
                code = str(exc)
                return code if code in ("unsafe_geometry", "invalid_png", "image_limit") else "decoder_unavailable"
            sha = _sha(data)
            if sha not in self.images:
                if self._window is None and len(self.images) >= _CROPS:
                    self._forget_image(list(self.images)[1], "frame_limit")
                self.images[sha] = data
                self.frames[sha] = {
                    "member": f"frames/{sha}.png", "sha256": sha, "bytes": len(data),
                    "seq": item.seq, "frame_seq": item.frame, "utc_ms": item.utc,
                    **{k: body[k] for k in ("width", "height", "crop_box", "corners")},
                }
                self._relink_image(sha)
            self.last_image = (cache_key, sha)
        body["image_sha256"] = sha
        return "retained"

    def add(self, item):
        self._source(item)
        body = dict(item.body)
        kind = body["kind"]
        if kind == "mark":
            self._byte_drops.clear()
        if kind == "model_ready" and "result" in item.source and "result" in self.source:
            # Keep the accepted choices in the timeline if a later request
            # replaces the canonical result for this same state version.
            result = self.source["result"]
            if result["request_id"] == body["request_id"]:
                body["candidates"] = result["candidates"]
                body["model_fingerprint"] = result["model_fingerprint"]
        self.updated = item.last_utc
        self.counts["observations"] += item.count
        if kind in _VISUAL:
            error = self._validate_visual(body, item.frame)
            if kind == "vision":
                self.counts["vision_events"] += item.count
                if body.get("status") == "waiting":
                    self.counts["waiting_vision_events"] += item.count
                image_status = self._image(item, body, error)
                body["image_status"] = image_status
                if image_status != "retained":
                    self.omissions[image_status] += item.count
            self.latest[kind] = {k: body[k] for k in (
                "status", "reason", "request_id", "candidate_rank", "candidate_index",
                "faces", "target_faces", "target_slots", "selected_slots", "comparison",
                "width", "height", "display_width", "display_height", "evidence_error",
                "display_selection_differs_from_frame",
            ) if k in body}
            self.latest[kind].update(seq=item.last_seq, frame_seq=item.last_frame)
        if kind in ("display", "cleared"):
            self.published = kind == "display" and "evidence_error" not in body and body.get("published", body.get("visible",
                body.get("status") in ("ready", "pass", "applied", "published")))
        if kind == "cleared" and body.get("reason") in ("turn_changed", "closed", "game_changed", "session_changed"):
            self.ended = True
        if "status" in body:
            self.status = body["status"]
        if "reason" in body:
            self.reason = body["reason"]
        if self.rows and self.last_body == body and ("frame_seq" in self.rows[-1]) == (item.frame is not None):
            row = self.rows[-1]
            row["count"] += item.count
        else:
            row = {**body, "seq": item.seq, "utc_ms": item.utc,
                   "monotonic_ns": item.mono, "count": item.count}
            if item.frame is not None:
                row["frame_seq"] = item.frame
            if len(self.rows) >= _EVENT_ROWS:
                anchors = {r.get("related_seq") for r in self.rows if r["kind"] == "mark"}
                for trigger in self.capture_window.get("triggers", ()):
                    anchors.add(trigger["seq"])
                    anchors.update(ref["seq"] for ref in trigger["frames"])
                anchors.update(frame["seq"] for frame in self.frames.values())
                # Preserve the marked moment, including a matching same-frame
                # acknowledgement, together with the turn and model decisions.
                marked_frames = {(r["request_id"], r.get("frame_seq")) for r in self.rows
                                 if r["kind"] == "mark" and "frame_seq" in r}
                unpinned = [i for i, r in enumerate(self.rows[1:], 1)
                            if r["seq"] not in anchors and r["last_seq"] not in anchors
                            and (r["request_id"], r.get("frame_seq")) not in marked_frames]
                index = next((i for i in unpinned if self.rows[i]["kind"] in _VISUAL | {"runtime"}),
                             unpinned[0] if unpinned else 1)
                dropped = self.rows.pop(index)
                self._image_rows.pop(dropped["seq"], None)
                self.counts["timeline_dropped"] += dropped["count"]
            self.rows.append(row)
            self.last_body = body
        row.update(last_seq=item.last_seq, last_utc_ms=item.last_utc, last_monotonic_ns=item.last_mono)
        if item.last_frame is not None:
            row["last_frame_seq"] = item.last_frame
        self._observe_window(item, row)
        if len(self.images) > _CROPS:
            # The in-flight crop must reach the window before choosing which
            # six images to retain. The writer cannot publish mid-observation.
            self._select_window()

    def manifest(self, source_bytes):
        facts = self.source.get("declared_facts", {})
        result = self.source.get("result", {})
        missing = [name for name in _PARTS if name not in self.source]
        provenance = (facts.get("schema") == "Guandan.DeclaredFacts.v2"
                      and facts.get("history_origin") in ("live_capture", "synthetic_normal_entry")
                      and all(facts.get(k) == "known" for k in ("public_history_complete", "transport_contiguous"))
                      and facts.get("history_complete_value") is True and facts.get("transport_value") is True)
        remaining = [27] * 4
        history_reconciled = self.view is not None
        if self.view:
            for index, action in enumerate(self.view.public_history, 1):
                if index != action.index:
                    history_reconciled = False
                remaining[action.player] -= len(action.cards)
            history_reconciled &= tuple(remaining) == self.view.remaining
        omissions = {name: self.inputs.get(name, {}).get("error", "not_supplied") for name in missing}
        if not result.get("candidates"):
            omissions["candidates"] = result.get("error_code") or "no_accepted_candidates"
        for stage in ("vision", "display"):
            if stage not in self.latest:
                omissions[stage] = "no_vision_event" if stage == "vision" else "no_display_acknowledgment"
        if not self.images:
            omissions["crops"] = sorted(self.omissions) or ["no_vision_event"]
        if not provenance:
            omissions["provenance"] = "continuity_unverified"
        if self.view and not history_reconciled:
            omissions["history"] = "public_history_gap"
        if self.recovery:
            omissions["recovery"] = "interrupted_write" if self.recovery["tail_discarded"] else "process_interrupted"
        if self.counts["queue_dropped"] or self.counts["timeline_dropped"]:
            omissions["timeline"] = "events_dropped"
        elif not self.ended:
            omissions["timeline"] = "turn_end_unobserved"
        return {
            "schema": "guance.hand-case.v2", "schema_version": 2, "validation_version": 2, "id": self.id,
            **({"capture_window": self.capture_window} if self.capture_window else {}),
            **({"recovery": self.recovery} if self.recovery else {}),
            **self.identity, "request_id": self.request, "created_utc_ms": self.created,
            "created_seq": self.created_seq, "updated_utc_ms": self.updated,
            "marked": self.marked, "turn_ended": self.ended,
            "published": self.published, "status": self.status, "reason": self.reason,
            "counts": dict(self.counts), "image_omissions": dict(self.omissions),
            "frames": sorted(self.frames.values(), key=lambda frame: frame["seq"]), "inputs": self.inputs,
            "build": self.build, "latest": self.latest, "omissions": omissions,
            "source_bytes": len(source_bytes), "source_sha256": _sha(source_bytes),
            "limits": {"cases": _CASES, "store_bytes": _STORE_BYTES, "case_bytes": _CASE_BYTES,
                       "days": _AGE // 86400, "crops": _CROPS, "event_rows": _EVENT_ROWS},
            "reconstruction": {
                "missing_source": missing, "model_input_complete": bool(provenance and history_reconciled),
                "public_history_reconciled": history_reconciled,
                "original_candidates_available": bool(result.get("candidates")),
                "model_fingerprint_available": bool(result.get("model_fingerprint")),
                "hand_crops_available": bool(self.images), "full_window_available": False,
                "timeline_complete": bool(self.ended and not self.recovery and self.rows and self.rows[0]["kind"] == "turn"
                                          and not self.counts["queue_dropped"] and not self.counts["timeline_dropped"]),
            },
        }

    def _payload(self, source, base_manifest=None):
        from guance.application.case_summary import summarize_case, summary_text

        manifest = self.manifest(source)
        base = base_manifest or {}
        prior_images = {f["sha256"] for f in base.get("frames", ())}
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            # Fixed ZIP timestamps make equivalent portable evidence byte-stable.
            def write(name, data, method=zipfile.ZIP_DEFLATED):
                archive.writestr(zipfile.ZipInfo(name), data, compress_type=method, compresslevel=1)

            write("manifest.json", _json(manifest))
            if manifest["source_sha256"] != base.get("source_sha256"):
                write("source.json", source)
            write("events.jsonl", b"".join(_json(r) + b"\n" for r in self.rows))
            if base_manifest is None:
                summary = summarize_case(manifest, self.source, self.rows)
                write(_SUMMARY_MEMBER, summary_text(summary).encode("utf-8"))
            for frame in manifest["frames"]:
                sha = frame["sha256"]
                if sha not in prior_images:
                    write(frame["member"], self.images[sha], zipfile.ZIP_STORED)
        return buf.getvalue()

    def pack(self, *, now_ns=None):
        source = _json(self.source)
        self._select_window(now_ns)
        while True:
            payload = self._payload(source)
            if len(payload) + 32 <= _CASE_BYTES:
                return payload
            if not self.images:
                raise OSError("hand case exceeds storage budget")
            pins = {}
            if self.capture_window.get("triggers"):
                if self._window is not None:
                    _, pins = self._window.snapshot(surviving=self.images)
                else:
                    # A closed or imported window has only the chronological
                    # references. Recover its core ordering for byte pruning.
                    incidents = sorted(self.capture_window["triggers"], key=lambda t: (
                        t["cause"] != "mark", -t["seq"] if t["cause"] == "mark" else t["seq"]))
                    for incident in incidents:
                        refs = incident["frames"]
                        for role, ordered in (("trigger", refs), ("before", reversed(refs)), ("after", refs)):
                            sha = next((r["sha256"] for r in ordered if r["role"] == role), None)
                            if sha in self.images:
                                pins[sha] = None
                    for incident in incidents:
                        for ref in incident["frames"]:
                            if ref["sha256"] in self.images:
                                pins[ref["sha256"]] = None
            victim = next((s for s in self.images if s not in pins), None)
            self._forget_image(victim if victim is not None else next(reversed(pins)), "case_bytes")
            if self._window is not None:
                self.capture_window, _ = self._window.snapshot(surviving=self.images, now_ns=now_ns)

    @classmethod
    def restore(cls, archive, manifest, base=None):
        def read(name):
            if base is not None and name not in archive.NameToInfo:
                return base.read(name)
            return archive.read(name)

        case = cls(manifest["id"], manifest, manifest["created_utc_ms"], manifest["created_seq"],
                   manifest.get("build", {"omissions": {"build": "not_recorded"}}))
        case.updated = manifest["updated_utc_ms"]
        case.request = manifest["request_id"]
        case.marked, case.ended = manifest["marked"], manifest["turn_ended"]
        case.published, case.reason, case.status = manifest["published"], manifest["reason"], manifest["status"]
        case.counts.update(manifest["counts"])
        case.omissions.update(manifest["image_omissions"])
        case.rows = [json.loads(line) for line in read("events.jsonl").splitlines()]
        case.source = json.loads(read("source.json"))
        case.inputs = manifest["inputs"]
        case.latest = manifest.get("latest", {})
        case.capture_window = manifest.get("capture_window", {})
        case.recovery = manifest.get("recovery", {})
        case._window = None
        case._set_view()
        for frame in manifest["frames"]:
            sha = frame["sha256"]
            case.images[sha] = read(f"frames/{sha}.png")
            case.frames[sha] = frame
        return case

    @classmethod
    def revalidate(cls, archive, manifest):
        """Rebuild a pre-validation-v2 snapshot at today's ingress boundary."""
        case = cls(manifest["id"], manifest, manifest["created_utc_ms"], manifest["created_seq"],
                   manifest.get("build", {"omissions": {"build": "not_recorded"}}))
        # Archive reconstruction has no live rolling window. The portable
        # reader can attach its separately validated capture_window/recovery.
        case._window = None
        source = json.loads(archive.read("source.json"))
        identity = {**case.identity, "request_id": manifest["request_id"]}
        parts, notes = _snapshot_source(source, identity, identity)
        # Keep the original request inputs even when some initial events have rotated.
        case._source(_Observation(case.id, {**identity, "kind": "turn"}, None,
                                  {k: v for k, v in parts.items() if k != "result"},
                                  {k: v for k, v in notes.items() if k != "result"}, None, 0))
        images = {f["sha256"]: archive.read(f["member"]) for f in manifest["frames"]}
        for line in archive.read("events.jsonl").splitlines():
            row = json.loads(line)
            kind, request = row["kind"], row["request_id"]
            body = {**_event_fields(row), **case.identity, "request_id": request}
            if kind == "mark" and _int(row.get("related_seq")):
                body["related_seq"] = row["related_seq"]
            use_result = (request == identity["request_id"] and "result" in notes and
                          (kind in ("model_ready", "model_error") or
                           kind in _VISUAL and "result" not in case.source))
            png = images.get(row.get("image_sha256"))
            if not png and row.get("image_status") == "retained":
                body["image_status"] = "legacy_image_unavailable"
            observation = _Observation(
                case.id, body, row.get("frame_seq"), {"result": parts["result"]} if use_result and "result" in parts else {},
                {"result": notes["result"]} if use_result else {}, png, 0,
                row["seq"], row["monotonic_ns"], row["utc_ms"], row["last_seq"],
                row["last_monotonic_ns"], row["last_utc_ms"], row.get("last_frame_seq"), row["count"],
            )
            case.add(observation)
        case._source(_Observation(case.id, {**identity, "kind": "submitted"}, None, parts, notes, None, 0))
        for name, note in manifest.get("inputs", {}).items():
            if name in _PARTS and name not in case.inputs and note.get("error"):
                case.inputs[name] = note
        case.counts |= Counter(manifest["counts"])
        case.omissions |= Counter(manifest["image_omissions"])
        if len(images) > len(case.images):
            case.omissions["legacy_images_withheld"] = len(images) - len(case.images)
        case.marked, case.ended = manifest["marked"], manifest["turn_ended"]
        case.updated = manifest["updated_utc_ms"]
        return case


def _atomic_write(path, data, *, created_us=None, new_key=False):
    # Both persistence and user export keep the previous complete file on failure.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".hc-write-", suffix=".tmp",
                                         delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if created_us is not None:
            os.utime(temp, ns=(created_us * 1000, created_us * 1000))
        if new_key:
            # Publish a whole key exactly once, including racing initializers.
            if os.name == "nt":
                os.rename(temp, path)
            else:
                os.link(temp, path)
        else:
            os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


@dataclass
class _Command:
    name: str
    args: tuple
    seq: int
    mono: int
    utc: int
    future: Future = field(default_factory=Future)


class _CaseConflict(ValueError):
    """A local case already owns this ID with different validated evidence."""


class HandCaseStore:
    """Single-process case writer. observe() never waits for queue capacity or disk."""

    def __init__(self, directory: Path):
        self._directory = Path(directory)
        self._directory.mkdir(parents=True, exist_ok=True)
        key_path = self._directory / ".hand-case-key"
        if not key_path.exists():
            try:
                _atomic_write(key_path, secrets.token_bytes(32), new_key=True)
            except FileExistsError:
                pass
        with key_path.open("rb") as stream:
            self._key = stream.read(33)
        if len(self._key) != 32:
            raise OSError("invalid local case key")
        # Only this application owns this directory. Recover interrupted replaces.
        for temp in self._directory.glob(".hc-write-*.tmp"):
            if temp.is_file() and not temp.is_symlink():
                temp.unlink(missing_ok=True)
        self._condition = threading.Condition()
        self._pending = _Batch()
        self._sealed = deque()
        self._sealed_bytes = 0
        self._outstanding = 0
        self._closing: Future | None = None
        self._seq = time.time_ns() // 1000
        self._closed = False
        self._active: _Case | None = None
        self._dirty = False
        self._journal = CaseJournal(self._directory, self._key)
        self._needs_recovery = True
        self._fallback = False
        self._base_tag, self._base_manifest = EMPTY_BASE, {}
        self._journal_dirty = False
        self._next_journal = 0.0
        self._next_save = 0.0
        self._worker = threading.Thread(target=self._run, name="hand-case-writer", daemon=True)
        self._worker.start()

    def _identity(self, raw):
        turn = _json([raw["session_id"], raw["game_id"], raw["state_version"]])
        salt = hmac.digest(self._key, b"turn\0" + turn, "sha256")
        case_id = "hc-" + salt[:16].hex()
        ids = {"state_version": raw["state_version"]}
        for name, prefix in (("session_id", "s-"), ("game_id", "g-"), ("request_id", "r-")):
            value = raw[name]
            ids[name] = (prefix + hmac.digest(salt, name.encode() + b"\0" + value.encode(),
                                              "sha256")[:12].hex()) if value else ""
        return case_id, ids

    def observe(self, event: dict, *, source: dict | None = None, image_png: bytes | None = None):
        if type(event) is not dict or type(event.get("kind")) is not str or event["kind"] not in _KINDS:
            return
        raw = {k: event.get(k, "") for k in ("session_id", "game_id", "request_id", "state_version")}
        if (not _int(raw["state_version"])
                or any(type(raw[k]) is not str or len(raw[k]) > 128 for k in ("session_id", "game_id", "request_id"))
                or not raw["session_id"] or not raw["game_id"]):
            return
        view = source.get("view") if type(source) is dict else None
        for record in (event, view):
            if type(record) is dict and (record.get("owner_turn") is False or
                    ("current_seat" in record and "my_seat" in record
                     and record["current_seat"] != record["my_seat"])):
                return
        try:
            case_id, identity = self._identity(raw)
        except UnicodeError:
            return
        if self._closed:
            return
        body = {**_event_fields(event), **identity}
        parts, notes = _snapshot_source(source, raw, identity)
        png = image_png if type(image_png) is bytes and 0 < len(image_png) <= _PNG_BYTES else None
        if image_png is not None and png is None:
            body["image_status"] = "image_limit"
        frame = event.get("frame_seq")
        item = _Observation(case_id, body, frame if _int(frame) else None, parts, notes, png,
                            sum(map(len, parts.values())) + (len(png) if png else 0) + 2048)
        with self._condition:
            if self._closed:
                return
            self._seq = max(self._seq + 1, time.time_ns() // 1000)
            item.seq = item.last_seq = self._seq
            item.mono = item.last_mono = time.monotonic_ns()
            item.utc = item.last_utc = time.time_ns() // 1_000_000
            item.last_frame = item.frame
            if png and self._sealed_bytes + self._pending.size + item.size > _QUEUE_BYTES:
                item.size -= len(png)
                item.png = None
                item.body["image_status"] = "queue_image_budget"
            self._pending.add(item)
            self._condition.notify()

    def _enqueue(self, name, *args):
        with self._condition:
            if self._closed and name == "close":
                return self._closing
            self._seq = max(self._seq + 1, time.time_ns() // 1000)
            cmd = _Command(name, args, self._seq, time.monotonic_ns(), time.time_ns() // 1_000_000)
            if self._closed:
                cmd.future.set_exception(ValueError("hand case store closed"))
            elif name != "close" and self._outstanding >= _COMMAND_LIMIT:
                cmd.future.set_exception(OSError("hand case command queue full"))
            else:
                if name == "close":
                    self._closing, self._closed = cmd.future, True
                self._outstanding += 1
                self._sealed_bytes += self._pending.size
                self._sealed.append((self._pending, cmd))
                self._pending = _Batch()
                self._condition.notify()
            return cmd.future

    def mark_async(self) -> Future[str | None]:
        return self._enqueue("mark")

    def list_cases_async(self) -> Future[list[dict]]:
        return self._enqueue("list")

    def _case_command(self, operation, case_id, *args):
        if type(case_id) is not str or not _CASE_ID.fullmatch(case_id):
            result = Future()
            result.set_exception(ValueError("invalid hand case ID"))
            return result
        return self._enqueue(operation, case_id, *args)

    def export_async(self, case_id: str, destination: Path) -> Future[Path]:
        return self._case_command("export", case_id, Path(destination))

    def portable_async(self, case_id: str) -> Future[bytes]:
        return self._case_command("portable", case_id)

    def detail_async(self, case_id: str) -> Future[dict]:
        return self._case_command("detail", case_id)

    def import_async(self, path: Path) -> Future[str]:
        return self._enqueue("import", path)

    def mark(self) -> str | None:
        return self.mark_async().result()

    def list_cases(self) -> list[dict]:
        return self.list_cases_async().result()

    def export(self, case_id: str, destination: Path) -> Path:
        return self.export_async(case_id, destination).result()

    def close(self):
        future = self._enqueue("close")
        if threading.current_thread() is not self._worker:
            try:
                future.result(timeout=2.0)
            except TimeoutError:
                pass
            self._worker.join(timeout=2.0)

    def _files(self, *, reserve=0, protect=None):
        # Case mtimes record local admission. Account for both the existing
        # signed file and the complete replacement temp before opening it.
        files = []
        cutoff = time.time() - _AGE
        for path in self._directory.glob("hc-*.case"):
            if not _CASE_ID.fullmatch(path.stem) or path.is_symlink() or not path.is_file():
                continue
            stat = path.stat()
            files.append((stat.st_mtime_ns, path, stat.st_size))
        retained = []
        log_size = self._journal.disk_bytes
        total = len(self._key) + log_size + reserve
        protected = {protect} if protect else set()
        if self._active and log_size and self._active.retained_us >= cutoff * 1e6:
            # Importing several external archives must not evict the exact
            # signed base that the active journal needs for recovery.
            protected.add(self._active.id)
        places = _CASES - len(protected)
        for _, path, size in files:
            if path.stem in protected:
                total += size
        if total > _STORE_BYTES:
            raise OSError("hand case storage budget exhausted")
        for stamp, path, size in sorted(files, reverse=True):
            if path.stem in protected:
                retained.append(path)
                continue
            if (stamp < cutoff * 1e9 or places <= 0 or size > _CASE_BYTES
                    or total + size > _STORE_BYTES):
                path.unlink(missing_ok=True)
            else:
                retained.append(path)
                total += size
                places -= 1
        return retained

    def _open(self, path):
        if path.is_symlink():
            raise ValueError("invalid hand case")
        with path.open("rb") as f:
            raw = f.read(_CASE_BYTES + 1)
        tag, payload = raw[:32], raw[32:]
        expected = hmac.digest(self._key, path.stem.encode() + payload, "sha256")
        if len(raw) > _CASE_BYTES or not hmac.compare_digest(tag, expected):
            raise ValueError("invalid hand case")
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            allowed = {"manifest.json", "source.json", "events.jsonl"}
            if (manifest.get("schema"), manifest.get("schema_version")) == ("guance.hand-case.v2", 2):
                allowed.add(_SUMMARY_MEMBER)
            elif (manifest.get("schema"), manifest.get("schema_version")) != ("guance.hand-case.v1", 1):
                raise ValueError("invalid hand case")
            for frame in manifest["frames"]:
                sha = frame["sha256"]
                if not _HEX.fullmatch(sha) or frame["member"] != f"frames/{sha}.png":
                    raise ValueError("invalid hand case")
                allowed.add(frame["member"])
            if (manifest["id"] != path.stem or len(manifest["frames"]) > _CROPS
                    or sorted(archive.namelist()) != sorted(allowed)):
                raise ValueError("invalid hand case")
            if _SUMMARY_MEMBER not in allowed or manifest.get("validation_version") != 2:
                case = (_Case.revalidate(archive, manifest) if manifest.get("validation_version") != 2
                        else _Case.restore(archive, manifest))
                payload = case.pack()
                manifest = case.manifest(_json(case.source))
        return payload, manifest, tag

    def _restore(self, case_id):
        path = self._directory / f"{case_id}.case"
        retained_us = path.stat().st_mtime_ns // 1000
        if retained_us < (time.time() - _AGE) * 1e6:
            raise ValueError("hand case expired")
        payload, manifest, self._base_tag = self._open(path)
        self._base_manifest = manifest
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            case = _Case.restore(archive, manifest)
        case.retained_us = retained_us
        return case

    def _write_case(self, case, *, now_ns=None):
        payload = case.pack(now_ns=now_ns)
        tag = hmac.digest(self._key, case.id.encode() + payload, "sha256")
        self._files(reserve=len(tag) + len(payload), protect=case.id)
        _atomic_write(self._directory / f"{case.id}.case", tag + payload, created_us=case.retained_us)
        return tag

    def _save(self, *, finished=False, now_ns=None):
        if not self._dirty and self._active is not None and self._active._window is not None and now_ns is not None:
            previous = self._active.capture_window
            self._active._select_window(now_ns)
            self._dirty = self._active.capture_window != previous
        if not self._dirty or self._active is None:
            return
        case = self._active
        try:
            self._base_tag = self._write_case(case, now_ns=now_ns)
            self._base_manifest = case.manifest(_json(case.source))
            if not finished and not case.ended and case._window is not None:
                self._journal.checkpoint(case.id, self._base_tag,
                                         lambda n: self._files(reserve=n, protect=case.id), _atomic_write)
            else:
                self._journal.clear()
        except OSError:
            case.counts["write_failures"] += 1
            raise
        self._dirty = self._journal_dirty = False
        self._next_save = time.monotonic() + _CHECKPOINT_SECONDS

    def _flush_journal(self):
        case = self._active
        case._select_window()
        payload = case._payload(_json(case.source), self._base_manifest)
        if not self._journal.append(case.id, self._base_tag, payload,
                                    lambda added: self._files(reserve=added, protect=case.id)):
            self._save()
        self._journal_dirty = False
        self._next_journal = time.monotonic() + _JOURNAL_SECONDS

    def _recover(self):
        try:
            prefix = self._journal.read()
        except ValueError:
            # An unauthenticated header cannot identify a turn or authorize a
            # mutation. Show the store-level fallback in the refreshed list.
            self._fallback = True
            self._journal.clear()
            return
        if prefix is None:
            return
        path = self._directory / f"{prefix.case_id}.case"
        base_payload = None
        case = None
        if path.exists():
            try:
                base_payload, base_manifest, tag = self._open(path)
            except ValueError:
                self._fallback = True
                self._journal.clear()
                return
            if tag != prefix.base_tag or path.stat().st_mtime < time.time() - _AGE:
                # A completed replace supersedes its leftover journal. Never
                # replay against a different checkpoint, even for the same ID.
                self._journal.clear()
                return
            with zipfile.ZipFile(io.BytesIO(base_payload)) as base:
                case = _Case.restore(base, base_manifest)
        elif prefix.base_tag != EMPTY_BASE:
            self._fallback = True
            self._journal.clear()
            return
        if prefix.payload is not None:
            with zipfile.ZipFile(io.BytesIO(prefix.payload)) as delta:
                manifest = json.loads(delta.read("manifest.json"))
                if manifest["id"] != prefix.case_id:
                    raise ValueError("invalid hand case journal")
                if base_payload is None:
                    case = _Case.restore(delta, manifest)
                else:
                    with zipfile.ZipFile(io.BytesIO(base_payload)) as base:
                        case = _Case.restore(delta, manifest, base)
        if case is not None:
            if path.exists():
                case.retained_us = path.stat().st_mtime_ns // 1000
            if case.retained_us >= (time.time() - _AGE) * 1e6:
                case.recovery = {
                    "status": "verified_prefix" if prefix.payload is not None else "checkpoint_fallback",
                    "tail_discarded": prefix.damaged_tail,
                    "last_seq": case.rows[-1]["last_seq"] if case.rows else 0,
                }
                case._finish_window("interrupted")
                self._write_case(case)
        else:
            self._fallback = True
        self._journal.clear()

    def _receive(self, item, losses):
        if self._active and self._active.retained_us < (item.utc - _AGE * 1000) * 1000:
            self._journal.clear()
            self._active, self._dirty = None, False
        if self._active is None or self._active.id != item.case_id:
            if item.body["kind"] in _VISUAL | {"cleared", "runtime"} and not item.notes:
                return  # Late/out-of-scope presentation callbacks cannot select a different turn.
            if self._active is not None and self._active._window is not None:
                self._active._finish_window("turn_changed", item.mono)
                self._dirty = True
            self._save(finished=True)
            self._base_tag, self._base_manifest = EMPTY_BASE, {}
            try:
                self._active = self._restore(item.case_id)
            except (FileNotFoundError, ValueError):
                self._active = _Case(item.case_id, item.body, item.utc, item.seq)
        if (self._active.recovery or self._active.ended and self._active._window is None
                or any(item.body[k] != v for k, v in self._active.identity.items())):
            return
        self._active.counts.update(losses.pop(item.case_id, {}))
        self._dirty = self._journal_dirty = True
        self._active.add(item)

    def _list(self, files):
        entries = []
        for path in files:
            try:
                _, m, _ = self._open(path)
            except (FileNotFoundError, ValueError):
                continue
            try:
                when = datetime.fromtimestamp(m["created_utc_ms"] / 1000, timezone.utc).astimezone()
                stamp = f"{when:%Y-%m-%d %H:%M:%S}"
            except (OSError, OverflowError, ValueError):
                stamp = "记录时间超出本机显示范围"
            label = f"{stamp} · 回合 {m['state_version']}"
            if m["marked"]:
                label += " · 已标记"
            if m.get("recovery"):
                label += " · 中断恢复"
            elif self._fallback:
                label += " · 已回退至签名检查点"
            entries.append({"id": m["id"], "label": label, "marked": m["marked"],
                            "created_utc_ms": m["created_utc_ms"], "state_version": m["state_version"]})
        return entries

    def _command(self, command):
        name = command.name
        if self._active and self._active.retained_us < (time.time() - _AGE) * 1e6:
            self._journal.clear()
            self._active, self._dirty = None, False
        files = self._files()
        if name == "mark":
            if self._active is None:
                entries = self._list(files)
                if not entries:
                    return None
                self._active = self._restore(entries[0]["id"])
            case = self._active
            if case._window is None and case.marked:
                return case.id
            if not case.rows or case.rows[-1]["kind"] != "mark":
                body = {"kind": "mark", **case.identity, "request_id": case.request}
                previous = case.rows[-1] if case.rows else {}
                if previous:
                    body["related_seq"] = previous["last_seq"]
                seq = max(command.seq, previous.get("last_seq", 0) + 1)
                if not _int(seq):
                    raise ValueError("hand case sequence exhausted")
                frame = previous.get("last_frame_seq") if previous.get("kind") in _VISUAL else None
                item = _Observation(case.id, body, frame, {}, {}, None, 0,
                                    seq, command.mono, command.utc, seq, command.mono, command.utc, frame)
                case.add(item)
                case.marked = self._dirty = self._journal_dirty = True
            self._save()
            return case.id
        if name in ("detail", "portable", "export"):
            case_id = command.args[0]
            if self._active and self._active.id == case_id:
                self._save(now_ns=command.mono)
            elif self._dirty:
                self._flush_due()
            try:
                payload, manifest, _ = self._open(self._directory / f"{case_id}.case")
            except FileNotFoundError:
                raise KeyError("hand case unavailable") from None
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                case = _Case.restore(archive, manifest)
            if name == "detail":
                from guance.application.case_summary import summarize_case

                return summarize_case(case.manifest(_json(case.source)), case.source, case.rows)
            payload = case.pack()
            if name == "portable":
                return payload
            destination = command.args[1]
            if destination.is_dir() or not destination.suffix:
                destination = destination / f"{case_id}.zip"
            if destination.suffix.lower() != ".zip":
                raise ValueError("hand case export requires a ZIP destination")
            if destination.resolve().is_relative_to(self._directory.resolve()):
                raise ValueError("hand case export requires a separate destination")
            destination.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write(destination, payload)
            return destination
        if name == "close" and self._active is not None and self._active._window is not None:
            self._active._finish_window("closed", command.mono)
            self._dirty = True
        self._save(finished=name == "close")
        if name == "list":
            return self._list(self._files())
        if name == "import":
            return self._import_case(command.args[0])
        return None

    def _import_case(self, value):
        from guance.infrastructure.case_archive import read_case_archive, read_case_bytes

        name = os.fspath(value)
        if type(name) is not str:
            raise ValueError("invalid hand case path")
        if name.lower().startswith("file:"):
            uri = urlsplit(name)
            if uri.netloc.lower() not in ("", "localhost") or uri.fragment or uri.query:
                raise ValueError("invalid hand case path")
            name = unquote(uri.path, errors="strict")
            if os.name == "nt" and re.match(r"^/[a-zA-Z]:/", name):
                name = name[1:]
        if name.replace("\\", "/").startswith("//"):
            raise ValueError("invalid hand case path")
        incoming = read_case_archive(Path(name))
        case = incoming.as_case()
        path = self._directory / f"{case.id}.case"
        if path.exists():
            payload, _, _ = self._open(path)
            existing = read_case_bytes(payload)

            def matches(archive):
                return (existing.manifest == archive.manifest and existing.events == archive.events
                        and existing.source == archive.source and existing.images == archive.images)

            # Repainting an imported PNG can enlarge it. In that case compare
            # the same bounded canonical representation that first admission
            # actually stored, including any recorded byte-limit omissions.
            if not matches(incoming) and not matches(read_case_bytes(case.pack())):
                raise _CaseConflict("conflicting hand case")
            return case.id
        case.retained_us = time.time_ns() // 1000
        self._write_case(case)
        return case.id

    def _flush_due(self):
        now = time.monotonic()
        if self._dirty and now >= self._next_save:
            self._save()
        elif self._journal_dirty and now >= self._next_journal:
            self._flush_journal()

    def _run(self):
        startup = True
        while True:
            with self._condition:
                deadline = min(self._next_journal, self._next_save) if self._journal_dirty else self._next_save
                timeout = max(0, deadline - time.monotonic()) if self._dirty else None
                if not startup:
                    self._condition.wait_for(lambda: self._sealed or self._pending.items, timeout)
                startup = False
                if self._sealed:
                    batch, command = self._sealed.popleft()
                    self._sealed_bytes -= batch.size
                else:
                    batch, self._pending = self._pending, _Batch()
                    command = None
            value = error = None
            running = command and command.future.set_running_or_notify_cancel()
            try:
                if self._needs_recovery:
                    self._recover()
                    self._needs_recovery = False
                for item in batch.items:
                    self._receive(item, batch.losses)
                if self._active and self._active.id in batch.losses:
                    self._active.counts.update(batch.losses[self._active.id])
                    self._dirty = self._journal_dirty = True
                if running:
                    value = self._command(command)
                else:
                    self._flush_due()
            except Exception as exc:
                # No input data, filesystem paths or backend exceptions enter logs/ZIPs.
                if command:
                    if isinstance(exc, KeyError):
                        error = KeyError("hand case unavailable")
                    elif isinstance(exc, _CaseConflict):
                        error = ValueError("conflicting hand case")
                    elif isinstance(exc, ValueError):
                        error = ValueError("invalid hand case")
                    else:
                        error = OSError("hand case I/O failed")
                self._next_save = self._next_journal = time.monotonic() + _CHECKPOINT_SECONDS
            finally:
                if command:
                    with self._condition:
                        self._outstanding -= 1
                    if running:
                        if error:
                            command.future.set_exception(error)
                        else:
                            command.future.set_result(value)
            if command and command.name == "close":
                return
