"""Temporal evidence for one pseudonymized owner turn, owned by the case writer.

All times come from the producer's ordered observations. Only the store can
verify the hand, native geometry and pixel mask. Supply the result of that
verification to observe(), never a capture or an archive member directly.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter, deque
from collections.abc import Collection
from dataclasses import KW_ONLY, dataclass, field
from threading import Lock

_MS = 1_000_000
_PRE = 15_000 * _MS
_POST = 5_000 * _MS
_MIB = 1024 * 1024
_BYTE_LIMIT = 16 * _MIB
_FRAME_LIMIT = 6
_SAMPLE_LIMIT = 512
_INCIDENT_LIMIT = 16
_REQUEST_LIMIT = 256
_TURN = re.compile(r"hc-[0-9a-f]{32}\Z")
_REQUEST = re.compile(r"r-[0-9a-f]{24}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_PNG = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
_IEND = b"\0\0\0\0IEND\xaeB`\x82"
_KINDS = frozenset("turn submitted deferred model_ready model_error vision display cleared runtime mark".split())
_READY = {"ready", "match", "mismatch", "pass"}
_STATUS = _READY | {"waiting", "timeout"}
_TURN_END = {"turn_changed", "state_changed", "session_changed", "game_changed", "closed", "paused",
             "stopped", "capture_stopped", "other_turn"}
_WINDOW_CHANGE = {"resizing", "waiting_window", "ambiguous_window", "unavailable_window"}
_WAIT = _WINDOW_CHANGE | {"waiting_hand", "hand_obscured", "frame_stale", "waiting_frame",
                           "waiting_table", "uncertain_corner", "unstable_layout", "hand_changed",
                           "confirming_hand", "inconsistent_hand"}
_FAULT = {"capture_error", "vision_error", "worker_exited"}
_TIMEOUT = {"MODEL_TIMEOUT", "timeout", "model_timeout"}
_REASONS = _TURN_END | _WAIT | _FAULT | _TIMEOUT
_END_REASONS = _TURN_END | {"request_changed", "window_changed", "context_cleared", "interrupted",
                            "archive_end", "scope_limit"}


def _uint(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _matches(pattern: re.Pattern, value: object) -> bool:
    return type(value) is str and len(value) <= 64 and pattern.fullmatch(value) is not None


def _code(value: object, allowed: set | frozenset) -> str:
    return value if type(value) is str and len(value) <= 64 and value in allowed else ""


def _pixel_png(data: object) -> bool:
    """The store's re-encoder produces only IHDR, IDAT and IEND chunks."""
    if (type(data) is not bytes or not 45 <= len(data) <= _MIB or
            not data.startswith(_PNG) or not data.endswith(_IEND)):
        return False
    pos, end = 33, len(data) - len(_IEND)
    if pos == end:
        return False
    while pos < end:
        if data[pos + 4:pos + 8] != b"IDAT":
            return False
        pos += int.from_bytes(data[pos:pos + 4], "big") + 12
    return pos == end


def _manifest(turn_id: str, status: str, *reasons: str) -> dict:
    return {"version": 1, "turn_id": turn_id, "status": status, "pre_ms": _PRE // _MS,
            "post_ms": _POST // _MS, "ring_limit_bytes": _BYTE_LIMIT, "frame_limit": _FRAME_LIMIT,
            "counts": {}, "partial_reasons": list(reasons), "triggers": [], "representatives": []}


@dataclass(frozen=True, slots=True)
class WindowEvent:
    turn_id: str
    request_id: str
    seq: int
    monotonic_ns: int
    utc_ms: int
    kind: str
    _: KW_ONLY
    frame_seq: int | None = None
    epoch: int | None = None
    status: str = ""
    reason: str = ""
    wrong_selection: bool = False
    display_mismatch: bool = False
    visual_valid: bool = True

    def __post_init__(self):
        if not _matches(_TURN, self.turn_id) or not (
            type(self.request_id) is str and (not self.request_id or _matches(_REQUEST, self.request_id))
        ):
            raise ValueError("invalid incident scope")
        if (not all(_uint(v) for v in (self.seq, self.monotonic_ns, self.utc_ms))
                or self.utc_ms >= 253402300800000
                or not all(v is None or _uint(v) for v in (self.frame_seq, self.epoch))
                or not _code(self.kind, _KINDS)
                or not all(type(v) is bool for v in (self.wrong_selection, self.display_mismatch, self.visual_valid))):
            raise ValueError("invalid incident event")
        if (type(self.status) is not str or self.status != _code(self.status, _STATUS)
                or type(self.reason) is not str or self.reason != _code(self.reason, _REASONS)):
            raise ValueError("invalid incident code")

    @classmethod
    def from_row(cls, turn_id: str, row: dict, *, last: bool = False) -> WindowEvent | None:
        """Detach a sanitized live/legacy timeline endpoint. Never infer a missing clock or frame."""
        if type(row) is not dict or row.get("turn_id", turn_id) != turn_id or row.get("case_id", turn_id) != turn_id:
            return None
        prefix = "last_" if last else ""
        seq, ns, utc = (row.get(prefix + k) for k in ("seq", "monotonic_ns", "utc_ms"))
        frame = row.get(prefix + "frame_seq")
        if last:
            first = [row.get(k) for k in ("seq", "monotonic_ns", "utc_ms")]
            if (not all(_uint(v) for v in (*first, seq, ns, utc)) or first[2] >= 253402300800000
                    or seq <= first[0] or ns < first[1]
                    or ("count" in row and (not _uint(row["count"]) or row["count"] < 2))):
                return None
            if (("frame_seq" in row) != ("last_frame_seq" in row) or
                    "frame_seq" in row and not (_uint(row["frame_seq"]) and _uint(frame) and frame >= row["frame_seq"])):
                return None
        chosen, extra = row.get("selected_slots"), row.get("extra")
        wrong = (row.get("comparison") == "mismatch" and type(chosen) in (tuple, list)
                 and 0 < len(chosen) <= 27 and type(extra) in (tuple, list) and 0 < len(extra) <= 27)
        try:
            return cls(turn_id, row.get("request_id"), seq, ns, utc, row.get("kind"),
                       frame_seq=frame, epoch=row.get("epoch"),
                       status=_code(row.get("status"), _STATUS),
                       reason=_code(row.get("reason"), _REASONS), wrong_selection=wrong,
                       display_mismatch=row.get("display_selection_differs_from_frame") is True,
                       visual_valid="evidence_error" not in row and row.get("hand_verified", True) is True)
        except ValueError:
            return None


@dataclass(frozen=True, slots=True)
class _Frame:
    sha: str
    seq: int
    ns: int
    utc: int
    number: int
    request: str
    epoch: int | None

    def reference(self, role: str) -> dict:
        return {"sha256": self.sha, "role": role, "seq": self.seq, "monotonic_ns": self.ns,
                "utc_ms": self.utc, "frame_seq": self.number, "request_id": self.request, "epoch": self.epoch}


def _representatives(ordered: list[_Frame], *, newest_first: bool) -> list[_Frame]:
    """Both actual endpoints, then distinct images farthest in time from existing picks."""
    if len(ordered) < 2:
        return ordered.copy()
    first, last = ordered[0], ordered[-1]
    picks = [last, first] if newest_first else [first, last]
    used = {first.sha, last.sha}
    remaining = [p for p in ordered if p.sha not in used]
    while remaining and len(picks) < _FRAME_LIMIT:
        point = max(remaining, key=lambda p: (min(abs(p.ns - q.ns) for q in picks), -p.seq))
        picks.append(point)
        used.add(point.sha)
        remaining = [p for p in remaining if p.sha != point.sha]
    return picks


@dataclass(slots=True)
class _Incident:
    event: WindowEvent
    cause: str
    epoch: int | None
    generation: int
    before: list[_Frame]
    at: _Frame | None
    sample_count: int
    first_ns: int | None
    last_ns: int | None
    omissions: set[str]
    after: list[_Frame] = field(default_factory=list)
    ended: str = ""

    def add_after(self, frame: _Frame) -> None:
        self.sample_count += 1
        if self.first_ns is None:
            self.first_ns = frame.ns
        self.last_ns = frame.ns
        points = sorted((*self.after, frame), key=lambda p: p.seq)
        self.after = _representatives(points, newest_first=False)
        if {p.sha for p in points} - {p.sha for p in self.after}:
            self.omissions.add("frame_limit")

    def core(self) -> list[_Frame]:
        # A manual mark can name a real earlier frame. Its timestamp stays intact.
        return ([self.at] if self.at else []) + self.before[:1] + self.after[:1]

    def references(self) -> list[tuple[str, _Frame]]:
        return ([("trigger", self.at)] if self.at else []) + [
            *(("before", p) for p in self.before), *(("after", p) for p in self.after)]

    def manifest(self, pins: tuple[str, ...], surviving: dict[str, bytes], now_ns: int) -> dict:
        reasons = self.omissions.copy()
        references = []
        for role, p in self.references():
            if p.sha in surviving:
                references.append(p.reference(role))
            else:
                reasons.add("archive_budget" if p.sha in pins else "frame_limit")
        references.sort(key=lambda r: r["seq"])
        ns = self.event.monotonic_ns
        pre = ns - self.first_ns if self.before or self.at and self.at.seq < self.event.seq else None
        post = self.last_ns - ns if self.after else None
        if pre is None:
            reasons.add("no_pre_frame")
        elif pre < _PRE:
            reasons.add("pre_short")
        if post is None:
            reasons.add("no_post_frame")
        elif post < _POST:
            reasons.add("post_short")
        if self.sample_count == 0:
            reasons.add("no_frames")
        end = self.ended or ("elapsed" if now_ns >= ns + _POST else "collecting")
        if end not in {"elapsed", "collecting"}:
            reasons.add(end)
        return {
            "cause": self.cause, "request_id": self.event.request_id, "seq": self.event.seq,
            "monotonic_ns": ns, "utc_ms": self.event.utc_ms, "end": end,
            "epoch": self.epoch if self.event.epoch is None else self.event.epoch, "evidence_epoch": self.epoch,
            "frame_seq": self.event.frame_seq, "reason": self.event.reason,
            "observed_frames": self.sample_count, "observed_start_ns": self.first_ns,
            "observed_end_ns": self.last_ns,
            "observed_pre_ms": None if pre is None else pre // _MS,
            "observed_post_ms": None if post is None else post // _MS,
            "retained_start_ns": references[0]["monotonic_ns"] if references else None,
            "retained_end_ns": references[-1]["monotonic_ns"] if references else None,
            "partial_reasons": sorted(reasons), "frames": references,
        }


class IncidentWindow:
    """One case, one byte pool shared by the rolling history and the frozen evidence."""

    def __init__(self, turn_id: str):
        if not _matches(_TURN, turn_id):
            raise ValueError("invalid incident turn")
        self._turn = turn_id
        self._lock = Lock()
        self._seq = self._ns = self._last_frame = self._frame_watermark = -1
        self._request: str | None = None
        self._retired: set[str] = set()
        self._epoch: int | None = None
        self._generation = 0
        self._window_reason = self._turn_end = ""
        self._closed = False
        self._ring: deque[_Frame] = deque()
        self._refs: Counter[str] = Counter()
        self._images: dict[str, bytes] = {}
        self._bytes = 0
        self._pins: tuple[str, ...] = ()
        self._fallback: list[_Frame] = []
        self._incidents: list[_Incident] = []
        self._counts: Counter[str] = Counter()
        self._evicted_at: dict[str, int] = {}
        self._faults: dict[str, str] = {}
        self._wait: tuple[str, int, int] | None = None

    @property
    def retained_sha256(self) -> frozenset[str]:
        """Keys for a store-owned, equivalently bounded geometry cache."""
        with self._lock:
            return frozenset(self._images)

    @property
    def retained_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def _release(self, sha: str) -> None:
        if sha not in self._pins and sha not in self._refs:
            self._bytes -= len(self._images.pop(sha))

    def _pop(self, reason: str = "") -> None:
        frame = self._ring.popleft()
        if reason:
            self._evicted_at[reason] = frame.ns
            self._counts[reason] += 1
        self._refs[frame.sha] -= 1
        if not self._refs[frame.sha]:
            del self._refs[frame.sha]
            self._release(frame.sha)

    def _priority(self) -> list[_Incident]:
        marks = [i for i in reversed(self._incidents) if i.cause == "mark"]
        faults = [i for i in self._incidents if i.cause != "mark"]
        return marks[:1] + faults[:1] + marks[1:] + list(reversed(faults[1:]))

    def _select(self) -> None:
        priority = self._priority()
        ordered = [p for i in priority for p in i.core()]
        for i in priority:
            ordered.extend(i.before[1:2] + i.after[1:2] + i.before[2:] + i.after[2:])
        if not priority:
            ordered = self._fallback
        pins = tuple(dict.fromkeys(p.sha for p in ordered if p.sha in self._images))[:_FRAME_LIMIT]
        previous, self._pins = self._pins, pins
        for sha in previous:
            if sha not in pins:
                self._release(sha)

    def _finish(self, reason: str) -> None:
        for incident in self._incidents:
            if not incident.ended:
                incident.ended = "elapsed" if self._ns >= incident.event.monotonic_ns + _POST else reason

    def _boundary(self, reason: str) -> None:
        self._generation += 1
        self._finish(reason)
        while self._ring:
            self._pop()
        self._fallback.clear()
        self._select()
        self._evicted_at.clear()
        self._faults.clear()
        self._wait = self._epoch = None
        self._last_frame = self._frame_watermark = -1
        self._window_reason = ""

    def _accept(self, e: WindowEvent) -> bool:
        if (self._closed or e.turn_id != self._turn or e.seq <= self._seq or e.monotonic_ns < self._ns
                or self._turn_end and e.kind != "mark"):
            return False
        scoped_end = e.kind in {"cleared", "runtime"} and e.reason in _TURN_END and not e.request_id
        turn_fault = e.kind == "model_error" and not e.request_id and self._request
        if self._request != e.request_id and not (scoped_end or turn_fault):
            if e.request_id in self._retired:
                return False
            if self._request is not None:
                binds = e.kind in {"turn", "submitted", "model_ready"} or e.kind == "model_error" and bool(e.request_id)
                if self._turn_end or not binds:
                    return False
            if self._request:
                if len(self._retired) >= _REQUEST_LIMIT:
                    self._finish("scope_limit")
                    self._counts["scope_limit"] += 1
                    self._closed = True
                    return False
                self._retired.add(self._request)
            self._ns = e.monotonic_ns
            self._boundary("request_changed")
            self._request = e.request_id
        if e.kind in {"vision", "display", "mark"}:
            if e.epoch is not None and self._epoch is not None and (
                e.epoch < self._epoch or e.kind == "mark" and e.epoch != self._epoch
            ):
                return False
            if (e.kind in {"vision", "display"} and e.epoch in (None, self._epoch)
                    and e.frame_seq is not None and e.frame_seq < self._frame_watermark):
                return False
        return True

    def _add_frame(self, e: WindowEvent, sha: str | None, png: bytes | None) -> _Frame | None:
        if sha is None and png is None:
            return None
        if (e.kind != "vision" or not e.visual_valid or e.status not in _READY or not e.request_id
                or e.frame_seq is None or not _matches(_SHA, sha) or png is None
                or (self._images.get(sha) is not png and
                    (not _pixel_png(png) or hashlib.sha256(png).hexdigest() != sha))):
            self._counts["rejected_images"] += 1
            return None
        if e.frame_seq <= self._last_frame:
            return None  # redisplay/candidate changes do not create a new camera observation
        self._last_frame = e.frame_seq
        while len(self._ring) >= _SAMPLE_LIMIT:
            self._pop("sample_limit")
        if sha in self._images:
            self._counts["duplicate_images"] += 1
        else:
            while self._bytes + len(png) > _BYTE_LIMIT:
                self._pop("ring_bytes")
            self._images[sha] = png
            self._bytes += len(png)
        frame = _Frame(sha, e.seq, e.monotonic_ns, e.utc_ms, e.frame_seq, e.request_id, self._epoch)
        self._ring.append(frame)
        self._refs[sha] += 1
        return frame

    def _cause(self, e: WindowEvent) -> str:
        if e.kind == "mark":
            return "mark"
        channel, cause = e.kind, ""
        if e.kind == "model_error":
            channel = "model" if e.request_id else "turn_model"
            cause = "model_timeout" if e.reason in _TIMEOUT or e.status == "timeout" else "model_error"
        elif e.kind in {"model_ready", "submitted"}:
            self._faults.pop("turn_model", None)
            channel = "model"
        elif e.kind == "vision":
            if e.reason in _FAULT:
                cause = e.reason
            elif e.visual_valid and e.status in _READY and e.wrong_selection:
                cause = "selection_mismatch"
            if e.visual_valid and e.status == "waiting" and e.reason in _WAIT:
                now = e.monotonic_ns
                start = now
                if self._wait and self._wait[0] == e.reason and now - self._wait[2] <= 2_000 * _MS:
                    start = self._wait[1]
                self._wait = (e.reason, start, now)
                if now - start >= 5_000 * _MS:
                    cause = "long_wait"
            else:
                self._wait = None
        elif e.kind == "display" and e.visual_valid and e.status in _READY and e.display_mismatch:
            cause = "display_mismatch"
        elif e.kind == "runtime" and e.reason in _FAULT:
            cause = e.reason
        previous = self._faults.get(channel)
        self._faults[channel] = cause
        return cause if cause != previous else ""

    def _trigger(self, e: WindowEvent, cause: str, frame: _Frame | None) -> None:
        # Controller errors can name only the turn. Keep that fault without
        # attributing the active request's pre/post pictures to it.
        bound = e.request_id == self._request
        history = list(self._ring) if bound else []
        at = frame
        if at is None and e.frame_seq is not None and (e.kind == "mark" or e.status in _READY):
            at = next((p for p in reversed(history) if p.number == e.frame_seq), None)
        reasons = {r for r, ns in self._evicted_at.items() if bound and ns >= e.monotonic_ns - _PRE}
        before = [p for p in history if p is not at]
        chosen = _representatives(before, newest_first=True)
        if {p.sha for p in before} - {p.sha for p in chosen}:
            reasons.add("frame_limit")
        self._incidents.append(_Incident(
            e, cause, self._epoch if bound else None, self._generation, chosen, at, len(history),
            history[0].ns if history else None, history[-1].ns if history else None, reasons,
            ended=self._turn_end if bound else "request_unverified",
        ))
        if len(self._incidents) > _INCIDENT_LIMIT:
            self._incidents.remove(self._priority()[-1])
            self._counts["trigger_limit"] += 1
        self._fallback.clear()

    def observe(self, event: WindowEvent, *, sha256: str | None = None,
                masked_png: bytes | None = None) -> bool:
        """Admit one ordered event. False means a stale, foreign, closed or invalid scope."""
        with self._lock:
            if type(event) is not WindowEvent or not self._accept(event):
                return False
            e = event
            self._seq, self._ns = e.seq, e.monotonic_ns
            for i in self._incidents:
                if not i.ended and self._ns > i.event.monotonic_ns + _POST:
                    i.ended = "elapsed"
            while self._ring and self._ring[0].ns < self._ns - _PRE:
                self._pop()
            if e.kind == "cleared" or e.kind == "runtime" and e.reason in _TURN_END:
                if e.reason in _TURN_END:
                    self._turn_end = e.reason
                    self._finish(e.reason)
                else:
                    self._boundary("context_cleared")
                    if self._request:
                        if len(self._retired) >= _REQUEST_LIMIT:
                            self._closed = True
                            self._counts["scope_limit"] += 1
                        else:
                            self._retired.add(self._request)
                    self._request = ""
                return True
            if e.kind in {"vision", "display"}:
                changed_epoch = e.epoch is not None and self._epoch is not None and e.epoch != self._epoch
                window_reason = e.reason if e.reason in _WINDOW_CHANGE else ""
                # The presenter increments its epoch when capture fails. Freeze the
                # losing scope before clearing it, and never attach a new viewport.
                ending_fault = changed_epoch and e.kind == "vision" and e.status == "waiting" and e.reason in _FAULT
                if ending_fault and (cause := self._cause(e)):
                    self._trigger(e, cause, None)
                    self._select()
                if changed_epoch or e.kind == "vision" and window_reason and window_reason != self._window_reason:
                    self._boundary("window_changed")
                if e.epoch is not None:
                    self._epoch = e.epoch
                if e.kind == "vision":
                    self._window_reason = window_reason
                if e.frame_seq is not None:
                    self._frame_watermark = max(self._frame_watermark, e.frame_seq)
                if ending_fault:
                    self._faults["vision"] = e.reason
                    return True
            frame = self._add_frame(e, sha256, masked_png)
            if frame:
                for i in self._incidents:
                    if not i.ended:
                        i.add_after(frame)
                if not self._incidents:
                    points = sorted((*self._fallback, frame), key=lambda p: p.seq)
                    self._fallback = _representatives(points, newest_first=True)
            cause = self._cause(e)
            if cause:
                self._trigger(e, cause, frame)
            if frame or cause:
                self._select()
            return True

    def close(self, reason: str = "closed") -> None:
        with self._lock:
            self._closed = True
            self._finish(_code(reason, _END_REASONS) or "closed")
            while self._ring:
                self._pop()

    def snapshot(self, *, surviving: Collection[str] | None = None,
                 now_ns: int | None = None) -> tuple[dict, dict[str, bytes]]:
        """Detached manifest and up to six images, highest priority first.

        An optional same-clock watermark describes an idle live export. Reading
        a snapshot cannot move the acquisition clock or exclude a queued event.
        Supply the actual surviving SHA keys when the ZIP byte budget cuts images.
        """
        with self._lock:
            now = max(self._ns, now_ns) if _uint(now_ns) else self._ns
            images = {s: self._images[s] for s in self._pins if surviving is None or s in surviving}
            result = _manifest(self._turn, "recorded")
            result.update(counts=dict(self._counts), triggers=[i.manifest(self._pins, images, now) for i in self._incidents],
                          representatives=[p.reference("representative") for p in self._fallback if p.sha in images])
            return result, images


def _same_fields(raw: dict, expected: dict) -> bool:
    # In JSON, true is a boolean. In Python it would otherwise equal sequence 1.
    return all(k in raw and type(raw[k]) is type(v) and raw[k] == v for k, v in expected.items())


def _verified_references(raw: object, allowed: dict[int, dict], reasons: set[str]) -> list[dict]:
    # Two actual endpoints per side can share one of the six unique images.
    if type(raw) is not list or len(raw) > 2 * (_FRAME_LIMIT + 1) + 1:
        reasons.add("unverified_reference")
        return []
    result = {}
    for ref in raw:
        seq = ref.get("seq") if type(ref) is dict else None
        expected = allowed.get(seq) if _uint(seq) else None
        # Early v2 writers put the scope on the trigger alone. The normalized
        # vision row still proves the scope. A supplied conflicting scope fails.
        fields = ({k: v for k, v in expected.items() if k not in {"epoch", "request_id"} or k in ref}
                  if expected is not None else None)
        if fields is None or seq in result or not _same_fields(ref, fields):
            reasons.add("unverified_reference")
        else:
            result[seq] = expected
    return [result[seq] for seq in sorted(result)]


@dataclass(slots=True)
class _Run:
    """One independently revalidated, identical-body camera run in events.jsonl."""
    first: _Frame
    last: _Frame
    generation: int
    count: int
    body: dict

    @property
    def interior_limit(self) -> int:
        return min(self.count - 2, self.last.number - self.first.number - 1)

    def sample(self, ref: dict) -> _Frame | None:
        a, b = self.first, self.last
        seq, ns, utc, number = (ref.get(k) for k in ("seq", "monotonic_ns", "utc_ms", "frame_seq"))
        if not all(_uint(n) for n in (seq, ns, utc, number)):
            return None
        if not (a.seq < seq < b.seq and a.ns <= ns <= b.ns and a.number < number < b.number
                and min(a.utc, b.utc) <= utc <= max(a.utc, b.utc)):
            return None
        if (ref.get("sha256") != a.sha or ref.get("request_id", a.request) != a.request
                or not _same_fields({"epoch": ref.get("epoch", a.epoch)}, {"epoch": a.epoch})):
            return None
        for key in ("kind", "status", "width", "height", "faces", "corners", "crop_box", "selected_slots"):
            if key in ref and not _same_fields(ref, {key: self.body.get(key)}):
                return None
        if b.seq - a.seq == b.number - a.number == self.count - 1 and seq - a.seq != number - a.number:
            return None
        return _Frame(a.sha, seq, ns, utc, number, a.request, a.epoch)


def _native_mask(row: dict, data: bytes) -> bool:
    # Archive import already re-masked this member. Check the stored native pose
    # and the actual image dimensions before using a run for interior samples.
    from .hand_cases import _native_rows

    box, corners, selected = (row.get(k) for k in ("crop_box", "corners", "selected_slots"))
    if (row.get("image_status") != "retained" or type(box) is not list or len(box) != 4
            or not all(_uint(v) for v in box) or type(corners) is not list or not 0 < len(corners) <= 27
            or type(selected) is not list or len(selected) > len(corners)
            or not all(_uint(n) and 1 <= n <= len(corners) for n in selected)
            or not all(type(r) is list and len(r) == 4 and all(_uint(v) for v in r) for r in corners)):
        return False
    w, h = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if (w, h) != (box[2] - box[0], box[3] - box[1]):
        return False
    try:
        raised = _native_rows(row)
        return raised is not None and raised == row.get("selected_slots")
    except (TypeError, IndexError, KeyError, ValueError, OverflowError):
        return False


def _recorded_samples(refs: list[dict], runs: list[_Run]) -> dict[int, _Frame]:
    """Only preserve clocks actually written by the recorder. No interpolation."""
    samples = {}
    for run in runs:
        group: dict[int, _Frame] = {}
        conflicts = set()
        for ref in refs:
            point = run.sample(ref)
            if point is None:
                continue
            if group.setdefault(point.seq, point) != point:
                conflicts.add(point.seq)
        for seq in conflicts:
            del group[seq]
        if len(group) > run.interior_limit:
            continue
        ordered = [run.first, *sorted(group.values(), key=lambda f: f.seq), run.last]
        if all(a.number < b.number and a.ns <= b.ns and
               (a.utc <= b.utc if run.first.utc <= run.last.utc else a.utc >= b.utc)
               for a, b in zip(ordered, ordered[1:])):
            samples.update(group)
    return samples


def _archive_observations(turn_id: str, events: list | tuple, images: dict):
    window = IncidentWindow(turn_id)
    frames: dict[int, _Frame] = {}
    generations: dict[int, int] = {}
    runs = []
    previous_seq = previous_ns = -1
    for row in events:
        first = WindowEvent.from_row(turn_id, row)
        if first is None:
            return None
        count = row.get("count", 1)
        if not _uint(count) or count == 0:
            return None
        endpoints = [first]
        if count > 1:
            last = WindowEvent.from_row(turn_id, row, last=True)
            if last is None:
                return None
            endpoints.append(last)
        else:
            for key in ("seq", "monotonic_ns", "utc_ms", "frame_seq"):
                if "last_" + key in row and not _same_fields(row, {"last_" + key: row.get(key)}):
                    return None
        sha = row.get("image_sha256")
        data = images.get(sha) if _matches(_SHA, sha) and row.get("image_status", "retained") == "retained" else None
        for e in endpoints:
            if e.seq <= previous_seq or e.monotonic_ns < previous_ns:
                return None
            previous_seq, previous_ns = e.seq, e.monotonic_ns
            if window.observe(e, sha256=sha if data is not None else None, masked_png=data):
                generations[e.seq] = window._generation
                if window._ring and window._ring[-1].seq == e.seq:
                    frames[e.seq] = window._ring[-1]
        if len(endpoints) == 2:
            a, b = (frames.get(e.seq) for e in endpoints)
            if (a and b and b.seq - a.seq >= count - 1 and a.sha == b.sha
                    and generations[a.seq] == generations[b.seq] and _native_mask(row, data)):
                runs.append(_Run(a, b, generations[a.seq], count, row))
    window.close("archive_end")
    return window, frames, generations, runs


def _eligible_references(incident: _Incident, frames: dict[int, _Frame], generations: dict[int, int]) -> dict:
    e = incident.event
    eligible = {}
    for seq, f in frames.items():
        if f.request != e.request_id or f.epoch != incident.epoch or generations[seq] != incident.generation:
            continue
        if not e.monotonic_ns - _PRE <= f.ns <= e.monotonic_ns + _POST:
            continue
        linked = (e.kind == "mark" or e.status in _READY) and e.frame_seq == f.number and seq <= e.seq
        if f == incident.at or incident.at is None and linked:
            role = "trigger"
        elif seq < e.seq:
            role = "before"
        elif seq > e.seq:
            role = "after"
        else:
            continue
        eligible[seq] = f.reference(role)
    return eligible


def _run_coverage(clean: dict, incident: _Incident, raw: dict, samples: dict[int, _Frame], runs: list[_Run]) -> None:
    """Bound the producer's observation count using the archived runs and named samples."""
    ns = incident.event.monotonic_ns
    actual = [samples[r["seq"]] for r in clean["frames"] if r["seq"] in samples]
    if actual:
        bounds = [f.ns for f in actual]
        bounds.extend(v for v in (clean["observed_start_ns"], clean["observed_end_ns"]) if v is not None)
        clean["observed_start_ns"], clean["observed_end_ns"] = min(bounds), max(bounds)
        if any(f.seq < incident.event.seq for f in actual):
            clean["observed_pre_ms"] = (ns - min(bounds)) // _MS
        if any(f.seq > incident.event.seq for f in actual):
            clean["observed_post_ms"] = (max(bounds) - ns) // _MS
    low = incident.sample_count + len(actual)
    high = incident.sample_count
    if low:
        high += sum(r.interior_limit for r in runs if r.generation == incident.generation
                    and r.first.request == incident.event.request_id and r.first.epoch == incident.epoch
                    and r.last.ns >= clean["observed_start_ns"] and r.first.ns <= clean["observed_end_ns"])
    claimed = raw.get("observed_frames")
    clean["observed_frames"] = claimed if _uint(claimed) and low <= claimed <= high else low
    for side, target in (("pre", _PRE), ("post", _POST)):
        span = clean[f"observed_{side}_ms"]
        if span is not None:
            reasons = set(clean["partial_reasons"])
            reasons.discard(f"no_{side}_frame")
            if span >= target // _MS:
                reasons.discard(f"{side}_short")
            else:
                reasons.add(f"{side}_short")
            clean["partial_reasons"] = sorted(reasons)
    if clean["observed_frames"]:
        clean["partial_reasons"] = [r for r in clean["partial_reasons"] if r != "no_frames"]


_IMPORT_OMISSIONS = {"unverified_trigger", "unverified_reference", "unverified_coverage",
                     "unverified_events", "invalid_window"}
_STORAGE_OMISSIONS = {"ring_bytes", "sample_limit", "frame_limit", "archive_budget"}


def _omissions(value: object, allowed: set[str]) -> set[str]:
    if type(value) is not list or len(value) > 32:
        return set()
    return {v for v in value if _code(v, allowed)}


def validate_window_manifest(value: object, *, turn_id: str, images: dict[str, bytes],
                             events: list[dict] | tuple[dict, ...]) -> dict:
    """Normalize an exported capture_window against the store's *revalidated* evidence.

    The outer archive reader verifies the case identity and masks the images before
    calling this function. Archived text, guessed compacted timestamps and unrelated
    images cannot create evidence. A v1 archive supplies None, including on re-export.
    """
    if not _matches(_TURN, turn_id):
        return _manifest("", "partial", "invalid_window")
    absent = _manifest(turn_id, "not_recorded", "legacy_window_not_recorded")
    if value is None:
        return absent
    if (type(value) is not dict or not _same_fields(value, {"version": 1})
            or "turn_id" in value and not _same_fields(value, {"turn_id": turn_id})):
        return _manifest(turn_id, "partial", "invalid_window")
    if value.get("status") == "not_recorded" and value.get("triggers") == [] and value.get("representatives") == []:
        return absent
    triggers = value.get("triggers")
    if (not _code(value.get("status", "recorded"), {"recorded", "partial"}) or type(triggers) is not list
            or len(triggers) > _INCIDENT_LIMIT):
        return _manifest(turn_id, "partial", "invalid_window")
    if type(images) is not dict or len(images) > _FRAME_LIMIT or type(events) not in (list, tuple) or len(events) > 256:
        return _manifest(turn_id, "partial", "unverified_events")
    observations = _archive_observations(turn_id, events, images)
    if observations is None:
        return _manifest(turn_id, "partial", "unverified_events")
    replay, frames, generations, runs = observations
    result = _manifest(turn_id, "recorded")
    issues = _omissions(value.get("partial_reasons"), _IMPORT_OMISSIONS)
    incidents = {i.event.seq: i for i in replay._incidents}
    refs = []
    for group in [value.get("representatives"), *(t.get("frames") for t in triggers if type(t) is dict)]:
        if type(group) is list and len(group) <= 2 * (_FRAME_LIMIT + 1) + 1:
            refs.extend(r for r in group if type(r) is dict)
    samples = _recorded_samples(refs, runs)
    capacity = len(frames) - len({p.sha for p in frames.values()}) + sum(r.interior_limit for r in runs)
    counts = value.get("counts")
    if type(counts) is dict and "duplicate_images" in counts:
        duplicates = counts["duplicate_images"]
        if _uint(duplicates) and duplicates <= capacity:
            result["counts"]["duplicate_images"] = duplicates
        else:
            issues.add("unverified_coverage")
    for run in runs:
        for seq in samples:
            if run.first.seq < seq < run.last.seq:
                generations[seq] = run.generation
    frames.update(samples)
    for raw in triggers:
        seq = raw.get("seq") if type(raw) is dict else None
        incident = incidents.get(seq) if _uint(seq) else None
        if incident is None:
            issues.add("unverified_trigger")
            continue
        clean = incident.manifest(tuple(images), images, replay._ns)
        if clean["end"] == "archive_end" and raw.get("end") == "collecting":
            # This describes a historical snapshot taken while its post window
            # was open. Imported cases have no running acquisition.
            clean["end"] = "collecting"
            clean["partial_reasons"].remove("archive_end")
        identity = {k: clean[k] for k in ("seq", "monotonic_ns", "utc_ms", "request_id", "cause")}
        # These redundant fields are additive. Older v2 records have an exact
        # event binding even when one of the scope annotations was not written.
        identity.update({k: clean[k] for k in ("epoch", "evidence_epoch", "frame_seq", "reason") if k in raw})
        if not _same_fields(raw, identity):
            issues.add("unverified_trigger")
            continue
        del incidents[seq]
        reasons = _omissions(raw.get("partial_reasons"), _STORAGE_OMISSIONS | _IMPORT_OMISSIONS)
        allowed = _eligible_references(incident, frames, generations)
        verified = _verified_references(raw.get("frames"), allowed, reasons)
        clean.update(frames=verified, retained_start_ns=verified[0]["monotonic_ns"] if verified else None,
                     retained_end_ns=verified[-1]["monotonic_ns"] if verified else None)
        _run_coverage(clean, incident, raw, samples, runs)
        if "evidence_epoch" not in raw and clean["epoch"] == clean["evidence_epoch"]:
            del clean["evidence_epoch"]
        coverage = {k: clean[k] for k in ("observed_frames", "observed_start_ns", "observed_end_ns",
                                          "observed_pre_ms", "observed_post_ms", "retained_start_ns", "retained_end_ns")}
        if not _same_fields(raw, coverage):
            reasons.add("unverified_coverage")
        issues.update(reasons & _IMPORT_OMISSIONS)
        clean["partial_reasons"] = sorted(reasons.union(clean["partial_reasons"]))
        result["triggers"].append(clean)
    result["triggers"].sort(key=lambda i: i["seq"])
    if incidents:
        issues.add("unverified_trigger")
    representatives = {seq: f.reference("representative") for seq, f in frames.items()
                       if not triggers and not replay._incidents and generations[seq] == replay._generation}
    result["representatives"] = _verified_references(value.get("representatives"), representatives, issues)
    result["status"] = "partial" if issues else "recorded"
    result["partial_reasons"] = sorted(issues)
    return result
