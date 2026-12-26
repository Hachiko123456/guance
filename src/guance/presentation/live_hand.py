"""Qt-thread bridge between accepted DanKS advice, window frames and the main page."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from itertools import count
from math import ceil
from time import monotonic
from weakref import ref

import numpy as np
from PySide6.QtCore import QObject, Property, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QImage
from PySide6.QtQuick import QQuickImageProvider

from guance.application.hand_review import StableHand, check_candidate, printed_face
from guance.contracts import (
    CanonicalAdviceResult,
    CanonicalPublicGameView,
    DeclaredFacts,
    decode_canonical_advice,
    validate_advice_for_view,
)
from guance.infrastructure.vision.recognition import FrameJob, FrameResult, LatestHandWorker
from guance.ports.model import DANKS_PROVIDERS
from guance.ports.vision import HandReaderPort


_MAX_FRAME_AGE = 1.5  # six missed 250 ms sampling intervals
_PRESENTERS = count(1)
_WAIT_TEXT = {
    "waiting_context": "等待本回合的 DanKS 建议",
    "waiting_advice": "等待本回合的 DanKS 建议",
    "waiting_turn": "等待本人回合",
    "invalid_context": "本回合建议未通过核对",
    "invalid_advice": "本回合建议未通过核对",
    "no_candidates": "本回合暂无候选",
    "context_cleared": "等待新的本人回合",
    "other_turn": "等待本人回合",
    "turn_changed": "回合已切换",
    "state_changed": "局面已更新",
    "session_changed": "采集会话已切换",
    "game_changed": "牌局已切换",
    "model_pending": "等待当前模型结果",
    "model_timeout": "模型计算超时",
    "paused": "窗口预览已暂停",
    "closed": "窗口预览已关闭",
    "waiting_window": "等待大掼蛋窗口",
    "ambiguous_window": "检测到多个大掼蛋窗口",
    "unavailable_window": "等待游戏窗口恢复显示",
    "capture_error": "窗口取帧失败",
    "waiting_frame": "等待游戏窗口画面",
    "frame_stale": "画面已超时，等待新帧",
    "resizing": "窗口尺寸变化，正在重新定位",
    "waiting_table": "等待清晰的牌桌",
    "waiting_hand": "等待完整的本人手牌",
    "hand_obscured": "手牌被遮挡",
    "unstable_layout": "等待牌位稳定",
    "uncertain_corner": "部分牌角不清晰",
    "inconsistent_hand": "可见牌面数量异常",
    "confirming_hand": "正在复核新牌位",
    "hand_changed": "窗口手牌与当前局面不符",
    "target_unavailable": "手牌中缺少候选牌",
    "vision_error": "本帧识别失败",
}


def _native_source(parent):
    from guance.infrastructure.vision.window import GameWindowSource

    return GameWindowSource(parent)


class HandImageProvider(QQuickImageProvider):
    """Synchronous QML image lookup. Only this presenter's current verified crop is addressable."""

    def __init__(self, viewmodel):
        super().__init__(QQuickImageProvider.ImageType.Image)
        self._viewmodel = ref(viewmodel)

    def requestImage(self, identifier, size, requested_size):
        presenter = getattr(self._viewmodel(), "liveHand", None)
        image = presenter.image_for(identifier) if isinstance(presenter, LiveHandPresenter) else QImage()
        size.setWidth(image.width())
        size.setHeight(image.height())
        return image


class LiveHandPresenter(QObject):
    """Use on the owning Qt thread. A source factory takes this QObject as its parent.

    snapshot.status is waiting, ready (a play), or pass (a suggested pass).
    reason is a waiting code. comparison is match or mismatch for a verified hand.
    faces are in window order. selected_slots and target_slots are one-based.
    target_faces, missing and extra preserve duplicate printed faces. candidate_index is
    zero-based, or -1 without context. frame_seq advances even on unconfirmed readings.
    epoch changes on context/window invalidation. Rectangles use exclusive right/bottom
    in native window coordinates. previewUrl addresses only the verified, masked corners.

    evidence adds edge (before/after) on changes, the available request identity and,
    for a stable verified hand only, the tight PNG. A visible QML hand acknowledges its
    applied slots with kind/edge=display and its window dimensions, without an image.
    Repeated equivalent observations update snapshot without generating case events.
    None as source_factory enables
    replay through exactly the same offer_frame and worker as the window source.
    """

    changed = Signal()
    evidence = Signal(object)
    _recognized = Signal()

    def __init__(
        self,
        parent=None,
        *,
        source_factory=_native_source,
        hand_reader: HandReaderPort | None = None,
    ):
        super().__init__(parent)
        self._source_factory = source_factory
        self._hand_reader = hand_reader
        self._source = None
        self._source_reason = ""
        self._worker: LatestHandWorker | None = None
        self._recognized.connect(self._apply_frame, Qt.ConnectionType.QueuedConnection)
        self._expiry = QTimer(self)
        self._expiry.setSingleShot(True)
        self._expiry.setTimerType(Qt.TimerType.PreciseTimer)
        self._expiry.timeout.connect(self._expire)
        self._deadline = 0.0
        self._running = self._closed = False
        self._view: CanonicalPublicGameView | None = None
        self._result: CanonicalAdviceResult | None = None
        self._retired = deque(maxlen=64)
        self._candidate_index = -1
        self._epoch = self._seq = 0
        self._applied_seq = 0
        self._size = (0, 0)
        self._stability = StableHand()
        self._verified: FrameResult | None = None
        self._image_namespace = next(_PRESENTERS)
        self._image_id = ""
        self._image = QImage()
        self._last_evidence_seq = -1
        self._last_evidence_time = 0.0
        self._snapshot = self._waiting_state("paused", 0)
        self._origin: dict = {}
        self._display_key = None

    @Property("QVariantMap", notify=changed)
    def snapshot(self):
        return deepcopy(self._snapshot)

    @Property(str, notify=changed)
    def previewUrl(self):
        return "image://livehand/" + self._image_id if self._image_id else ""

    def image_for(self, identifier: str) -> QImage:
        return QImage(self._image) if self._image_id and self._image_id == identifier else QImage()

    def needs_frames(self) -> bool:
        return bool(self._running and not self._closed and self._result is not None)

    @Slot(bool)
    def set_running(self, running: bool) -> None:
        if self._closed or self._running == running:
            return
        self._running = running
        self._source_reason = ""
        if not running:
            self.clear_context("paused")
            if self._source is not None:
                self._source.stop()
            return
        self._reset_frames("waiting_frame" if self._result else "waiting_context")
        if self._source_factory is not None:
            try:
                if self._source is None:
                    self._source = self._source_factory(self)
                    self._source.frame.connect(self.offer_frame)
                    self._source.waiting.connect(self._source_wait)
                    if hasattr(self._source, "add_demand_predicate"):
                        self._source.add_demand_predicate(self.needs_frames)
                self._source.start()
            except (ImportError, OSError, RuntimeError):
                self._source_wait("capture_error")

    def set_context(self, view, result, declared_facts=None, *, _validated: bool = False) -> None:
        if self._closed:
            return
        try:
            prevalidated = (
                _validated
                and isinstance(view, CanonicalPublicGameView)
                and isinstance(result, CanonicalAdviceResult)
                and (declared_facts is None or isinstance(declared_facts, DeclaredFacts))
            )
            if not prevalidated:
                if isinstance(view, dict):
                    view = CanonicalPublicGameView.from_dict(view)
                if isinstance(result, dict):
                    result = decode_canonical_advice(result)
                if isinstance(declared_facts, dict):
                    declared_facts = DeclaredFacts.from_dict(declared_facts)
            if (not isinstance(view, CanonicalPublicGameView)
                    or not isinstance(result, CanonicalAdviceResult)
                    or result.provider not in DANKS_PROVIDERS or result.key != view.key):
                self.clear_context("invalid_context")
                return
            identity = (*view.key, result.request_id)
            if identity in self._retired:
                return
            if (self._view is not None and view.key[:2] == self._view.key[:2]
                    and view.state_version < self._view.state_version):
                return
            if result.status != "ready" or not result.candidates:
                self.clear_context("no_candidates")
                return
            if not prevalidated:
                validate_advice_for_view(view, result, declared_facts=declared_facts)
        except (ValueError, TypeError, KeyError, AttributeError):
            self.clear_context("invalid_context")
            return
        if self._result is not None and identity == (*self._result.key, self._result.request_id):
            # The same accepted delivery can be repeated. Conflicting contents for
            # one request cannot replace the selection under an existing frame.
            if self._view != view or self._result != result:
                self.clear_context("invalid_context")
            return
        self._retire_request()
        self._view, self._result = view, result
        self._candidate_index = 0
        self._reset_frames((self._source_reason or "waiting_frame") if self._running else "paused")

    def _retire_request(self) -> None:
        if self._result is not None:
            self._retired.append((*self._result.key, self._result.request_id))

    @Slot(str)
    def clear_context(self, reason: str) -> None:
        reason = reason if reason in _WAIT_TEXT else "context_cleared"
        if self._result is None and self._snapshot["reason"] == reason:
            return
        self._retire_request()
        self._view = self._result = None
        self._candidate_index = -1
        self._reset_frames(reason)

    @Slot(str)
    def _source_wait(self, reason: str) -> None:
        if not self._running or self._closed:
            return
        self._source_reason = reason if reason in _WAIT_TEXT else "capture_error"
        if self._result is not None and (self._deadline or self._snapshot["reason"] != self._source_reason):
            self._reset_frames(self._source_reason)

    def _reset_frames(self, reason: str) -> None:
        self._epoch += 1
        self._deadline = 0.0
        self._expiry.stop()
        self._stability.reset()
        self._size = (0, 0)
        if self._worker is not None:
            self._worker.invalidate(self._epoch)
        if self._source is not None and hasattr(self._source, "discard_pending"):
            self._source.discard_pending()
        self._publish(self._waiting_state(reason, self._seq))

    def _arm_expiry(self, received: float) -> None:
        self._deadline = received + _MAX_FRAME_AGE
        self._expiry.start(max(1, ceil((self._deadline - monotonic()) * 1000)))

    @Slot()
    def _expire(self) -> None:
        if not self._deadline:
            return
        remaining = self._deadline - monotonic()
        if remaining <= 0:
            self._reset_frames("frame_stale")
        elif not self._expiry.isActive():
            # Qt's Windows timer and Python's monotonic clock may differ at the
            # millisecond boundary. An early single shot still needs a successor.
            self._expiry.start(max(1, ceil(remaining * 1000)))

    @Slot(object)
    def offer_frame(self, rgb: np.ndarray) -> None:
        if not self._running or self._closed or self._result is None:
            return
        self._expire()
        self._seq += 1
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
                or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0):
            self._reset_frames("waiting_frame")
            return
        height, width = rgb.shape[:2]
        if self._size != (0, 0) and self._size != (width, height):
            self._reset_frames("resizing")
        self._size = (width, height)
        self._source_reason = ""
        received = monotonic()
        if not self._deadline:
            self._arm_expiry(received)
        if self._worker is None:
            self._worker = LatestHandWorker(
                self._recognized.emit,
                hand_reader=self._hand_reader,
            )
        if rgb.flags.c_contiguous and not rgb.flags.writeable:
            frame_rgb = rgb
        else:
            # Offline callers may reuse/mutate their array as soon as this call returns.
            frame_rgb = rgb.copy(order="C")
            frame_rgb.setflags(write=False)
        self._worker.offer(FrameJob(self._epoch, self._seq, received, frame_rgb,
                                    self._view, self._result.candidates[0]))

    @Slot()
    def _apply_frame(self) -> None:
        frame = self._worker.take_completed() if self._worker is not None else None
        if self._closed or frame is None or frame.epoch != self._epoch or self._result is None:
            return
        self._expire()
        if frame.epoch != self._epoch or frame.seq <= self._applied_seq:
            return
        if monotonic() - frame.received >= _MAX_FRAME_AGE:
            self._reset_frames("frame_stale")
            return
        # Input may arrive faster than recognition. A newer pending frame does not
        # invalidate the newest completed frame in this epoch.
        self._applied_seq = frame.seq
        self._arm_expiry(frame.received)
        stable = self._stability.observe(frame.reading)
        if stable.readable:
            self._show_verified(frame)
        else:
            self._publish(self._waiting_state(stable.wait_reason, frame.seq))

    @Slot(int)
    def choose_candidate(self, index: int) -> None:
        if (self._closed or self._result is None or not 0 <= index < len(self._result.candidates)
                or index == self._candidate_index):
            return
        self._expire()
        self._candidate_index = index
        if self._verified is not None:
            self._show_verified(self._verified)
        else:
            self._publish(self._waiting_state(self._snapshot["reason"], self._snapshot["frame_seq"]))

    def _waiting_state(self, reason: str, seq: int) -> dict:
        return {
            "status": "waiting", "reason": reason, "message": _WAIT_TEXT.get(reason, "等待手牌"),
            "epoch": self._epoch, "frame_seq": seq, "faces": [], "selected_slots": [],
            "target_slots": [], "target_faces": [], "comparison": "", "missing": [], "extra": [],
            "candidate_index": self._candidate_index,
            "candidate_count": len(self._result.candidates) if self._result else 0,
            "width": self._size[0], "height": self._size[1], "crop_box": [], "corners": [],
        }

    def _show_verified(self, frame: FrameResult) -> None:
        candidate = self._result.candidates[self._candidate_index]
        check = check_candidate(frame.reading, candidate, self._view)
        if check.status not in ("match", "mismatch"):
            self._publish(self._waiting_state(check.status, frame.seq))
            return
        cards = frame.reading.cards
        state = self._waiting_state("", frame.seq)
        state.update(
            status="ready" if candidate.cards else "pass", comparison=check.status,
            message="选牌一致" if check.status == "match" else "选牌待核对",
            faces=[card.face for card in cards],
            selected_slots=[i for i, card in enumerate(cards, 1) if card.raised],
            target_slots=[i + 1 for i in check.target_slots],
            target_faces=[printed_face(code) for code in candidate.cards],
            missing=list(check.missing), extra=list(check.extra),
            corners=[list(card.corner) for card in cards], crop_box=list(frame.crop_box),
        )
        self._publish(state, frame)

    def _publish(self, state: dict, frame: FrameResult | None = None) -> None:
        previous, previous_frame = self._snapshot, self._verified
        changed = any(state[k] != previous[k] for k in state if k != "frame_seq")
        if state == previous:
            return
        origin = (dict(session_id=self._result.session_id, game_id=self._result.game_id,
                       state_version=self._result.state_version, request_id=self._result.request_id)
                  if self._result is not None else {})
        before = None
        if changed and previous_frame is not None and previous_frame.seq != self._last_evidence_seq:
            before = dict(deepcopy(previous), **self._origin, edge="before", png=previous_frame.png)
        self._snapshot, self._verified, self._origin = state, frame, origin
        if frame is None:
            self._image_id = ""
            self._image = QImage()
        elif previous_frame is None or previous_frame.reading != frame.reading:
            self._image = QImage.fromData(frame.png, "PNG")
            self._image_id = f"{self._image_namespace}-{frame.epoch}-{frame.seq}"
        self.changed.emit()
        now = monotonic()
        # A held hand may look identical on both sides of a mark. Timestamp
        # a real fresh reading occasionally so the incident window can prove it.
        sample_due = (self._result is not None and state["frame_seq"] != previous["frame_seq"]
                      and now - self._last_evidence_time >= 1.0)
        if (changed or sample_due) and state is self._snapshot:
            if before is not None:
                self.evidence.emit(before)
            event = dict(deepcopy(state), **origin, edge="after")
            if frame is not None:
                event["png"] = frame.png
            self._last_evidence_seq = state["frame_seq"]
            self._last_evidence_time = now
            self.evidence.emit(event)

    @Slot("QVariantMap")
    def acknowledge_display(self, applied: dict) -> None:
        """Record the visible delegates' actual markers once per display change."""
        state = self._snapshot
        if self._closed or any(applied.get(k) != state[k] for k in (
            "epoch", "frame_seq", "candidate_index"
        )):
            return
        status = applied.get("status")
        if status not in {"waiting", state["status"]}:
            return
        targets, selected = applied.get("target_slots"), applied.get("selected_slots")
        if not all(isinstance(slots, list) and len(slots) <= len(state["faces"])
                   and all(type(i) is int and 1 <= i <= len(state["faces"]) for i in slots)
                   for slots in (targets, selected)):
            return
        width, height = applied.get("display_width"), applied.get("display_height")
        if not all(type(v) is int and v > 0 for v in (width, height)):
            return
        reason = state["reason"] if status == state["status"] else "protocol_hand"
        key = (state["epoch"], status, reason, state["candidate_index"],
               tuple(targets), tuple(selected), width, height)
        if key == self._display_key:
            return
        self._display_key = key
        event = dict(deepcopy(state), **self._origin, kind="display", edge="display",
                     status=status, reason=reason, target_slots=list(targets),
                     selected_slots=list(selected), display_width=width, display_height=height)
        if status == "waiting":
            event.update(faces=[], target_faces=[], comparison="", missing=[], extra=[],
                         crop_box=[], corners=[])
        self.evidence.emit(event)

    @Slot()
    def close(self) -> None:
        if self._closed:
            return
        self.set_running(False)
        self._closed = True
        self._expiry.stop()
        if self._source is not None and hasattr(self._source, "remove_demand_predicate"):
            self._source.remove_demand_predicate(self.needs_frames)
        if self._worker is not None:
            self._worker.close()
            self._worker = None
