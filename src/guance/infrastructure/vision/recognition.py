"""One recognition worker and one replaceable pending window frame."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import Condition, Thread
from typing import TYPE_CHECKING

import numpy as np

from guance.domain.hand_matching import check_candidate
from guance.ports.vision import HandReaderPort, HandReading
from guance.contracts import AdviceCandidate, CanonicalPublicGameView

if TYPE_CHECKING:
    from .hand import HandReader

Box = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class FrameJob:
    epoch: int
    seq: int
    received: float
    rgb: np.ndarray
    view: CanonicalPublicGameView
    candidate: AdviceCandidate


@dataclass(frozen=True, slots=True)
class FrameResult:
    epoch: int
    seq: int
    received: float
    reading: HandReading
    crop_box: Box | None = None
    png: bytes = b""


def _read_verified(reader: HandReader, job: FrameJob) -> FrameResult:
    import cv2

    reading = reader.read(job.rgb)
    stamp = (job.epoch, job.seq, job.received)
    if not reading.readable:
        return FrameResult(*stamp, HandReading(wait_reason=reading.wait_reason))
    comparison = check_candidate(reading, job.candidate, job.view)
    if comparison.status not in ("match", "mismatch"):
        return FrameResult(*stamp, HandReading(wait_reason=comparison.status))

    height, width = job.rgb.shape[:2]
    boxes = [card.corner for card in reading.cards]
    if not all(0 <= x < r <= width and 0 <= y < b <= height for x, y, r, b in boxes):
        return FrameResult(*stamp, HandReading(wait_reason="unstable_layout"))

    left = max(0, min(x for x, _, _, _ in boxes) - 4)
    top = max(0, min(y for _, y, _, _ in boxes) - 4)
    right = min(width, max(r for _, _, r, _ in boxes) + 4)
    bottom = min(height, max(b for _, _, _, b in boxes) + 4)
    # Never copy the table, the gaps between cards or the area above a lowered card.
    crop = np.zeros((bottom - top, right - left, 4), dtype=np.uint8)
    for x, y, r, b in boxes:
        crop[y - top:b - top, x - left:r - left] = cv2.cvtColor(
            job.rgb[y:b, x:r], cv2.COLOR_RGB2BGRA
        )
    ok, png = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        return FrameResult(*stamp, HandReading(wait_reason="vision_error"))
    return FrameResult(*stamp, reading, (left, top, right, bottom), png.tobytes())


class LatestHandWorker:
    def __init__(
        self,
        notify: Callable[[], None],
        *,
        hand_reader: HandReaderPort | None = None,
    ) -> None:
        self._notify = notify
        self._hand_reader = hand_reader
        self._condition = Condition()
        self._next: FrameJob | None = None
        self._completed: FrameResult | None = None
        self._notification_pending = False
        self._epoch = 0
        self._stopped = False
        self._thread = Thread(target=self._run, name="Guance hand recognition", daemon=True)
        self._thread.start()

    def offer(self, job: FrameJob) -> None:
        with self._condition:
            if not self._stopped:
                self._epoch = job.epoch
                self._next = job
                self._condition.notify()

    def invalidate(self, epoch: int) -> None:
        with self._condition:
            self._epoch = epoch
            self._next = None
            self._completed = None
            self._condition.notify()

    def take_completed(self) -> FrameResult | None:
        with self._condition:
            result, self._completed = self._completed, None
            self._notification_pending = False
            self._condition.notify()
            return result

    def close(self) -> None:
        with self._condition:
            self._stopped = True
            self._next = None
            self._completed = None
            self._condition.notify()
        # A native image decoder may still be finishing. It cannot publish after stop
        # and its daemon thread does not hold up application exit.
        self._thread.join(timeout=0.15)

    def _run(self) -> None:
        reader = self._hand_reader
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stopped or (self._next is not None and self._completed is None)
                )
                if self._stopped:
                    return
                job, self._next = self._next, None
            try:
                if reader is None:
                    from .hand import HandReader

                    reader = HandReader()
                result = _read_verified(reader, job)
            except Exception:
                # Capture content and native exception strings are never diagnostic fields.
                result = FrameResult(job.epoch, job.seq, job.received,
                                     HandReading(wait_reason="vision_error"))
            del job
            with self._condition:
                if not self._stopped and result.epoch == self._epoch:
                    self._completed = result
                    # Keep this completion until the UI takes it. A newer input
                    # must not erase an observed loss/occlusion before it clears the UI.
                    if not self._notification_pending:
                        self._notification_pending = True
                        self._notify()
            del result
