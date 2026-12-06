"""Bounded, asynchronous local incident screenshot ring buffer for auto-play diagnostics.

Design guarantees:
- Strict disk ceiling: enforces BOTH ``max_files`` (default 60) and ``max_total_bytes``
  (default 10 MiB) before every write, pruning oldest snapshots first so disk usage can
  never grow unbounded even across 24/7 continuous runs.
- Non-blocking: caller-side ``submit()`` never performs JPEG encoding or filesystem I/O;
  work runs on a single daemon thread with a 2-slot bounded queue (drops excess frames
  rather than accumulating RAM or stalling gameplay).
- Rate-limited: enforces a global cooldown (default 3.0s) between accepted captures.
- Privacy & resilience: writes compact local JPEGs only at explicit failure/stall nodes
  (never during normal turns, never auto-exported), using atomic temp-file replacement,
  and silently tolerates disk/permission errors so logging can never disrupt gameplay.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime
import os
from pathlib import Path
import threading
from time import monotonic
import uuid
from typing import Callable

import cv2
import numpy as np


def _safe_token(value: str, fallback: str, max_len: int = 32) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value or ""))
    cleaned = cleaned.strip("_-")[:max_len]
    return cleaned or fallback


class IncidentSnapshotStore:
    """Thread-safe, hard-capped JPEG ring buffer for critical auto-play incidents."""

    def __init__(
        self,
        directory: Path | str,
        *,
        max_files: int = 60,
        max_total_bytes: int = 10 * 1024 * 1024,
        min_interval_seconds: float = 3.0,
        max_width: int = 1440,
        jpeg_quality: int = 90,
        max_queue: int = 2,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.directory = Path(directory)
        self._max_files = max(1, int(max_files))
        self._max_total_bytes = max(64 * 1024, int(max_total_bytes))
        self._min_interval = max(0.0, float(min_interval_seconds))
        self._max_width = max(160, int(max_width))
        self._jpeg_quality = max(30, min(95, int(jpeg_quality)))
        self._max_queue = max(1, int(max_queue))
        self._clock = clock

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pending: deque[tuple[str, np.ndarray]] = deque()
        self._closed = False
        self._last_accepted_at = -1e9
        self._seq = 0
        self._written_count = 0
        self._dropped_count = 0
        self._error_count = 0

        self._worker = threading.Thread(
            target=self._run, name="Guance incident snapshot writer", daemon=True
        )
        self._worker.start()

    def submit(
        self,
        rgb: np.ndarray,
        *,
        trigger: str,
        game_id: str = "",
        state_version: int = 0,
    ) -> str | None:
        """Schedule one compact JPEG snapshot if cooldown & queue permit.

        Returns the allocated basename when accepted, or ``None`` if throttled,
        closed, invalid, or writer-busy. Never raises or blocks on disk I/O.
        """
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or min(rgb.shape[:2]) == 0
        ):
            return None
        now = self._clock()
        with self._lock:
            if self._closed:
                return None
            if now - self._last_accepted_at < self._min_interval:
                return None
            if len(self._pending) >= self._max_queue:
                self._dropped_count += 1
                return None
            self._last_accepted_at = now
            self._seq += 1
            seq = self._seq
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            trig = _safe_token(trigger, "incident", 28)
            gid = _safe_token(game_id, "nogame", 24)
            sv = int(state_version) if isinstance(state_version, int) else 0
            filename = f"{stamp}-{trig}-{gid}-v{sv}-{seq:03d}.jpg"
            self._pending.append((filename, rgb.copy()))
            self._cond.notify()
            return filename

    def stats(self) -> dict[str, int | bool]:
        with self._lock:
            return {
                "written": self._written_count,
                "dropped": self._dropped_count,
                "errors": self._error_count,
                "pending": len(self._pending),
                "closed": self._closed,
            }

    def close(self, timeout: float = 1.5) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        if threading.current_thread() is not self._worker:
            self._worker.join(timeout=max(0.0, float(timeout)))

    def _run(self) -> None:
        while True:
            with self._lock:
                while not self._pending and not self._closed:
                    self._cond.wait()
                if self._pending:
                    filename, rgb = self._pending.popleft()
                else:
                    return
            try:
                self._write_one(filename, rgb)
                with self._lock:
                    self._written_count += 1
            except Exception:
                with self._lock:
                    self._error_count += 1
            finally:
                del rgb

    def _encode_jpeg(self, rgb: np.ndarray) -> bytes:
        h, w = rgb.shape[:2]
        if w > self._max_width:
            new_h = max(1, int(round(h * (self._max_width / float(w)))))
            resized = cv2.resize(rgb, (self._max_width, new_h), interpolation=cv2.INTER_AREA)
        else:
            resized = rgb
        bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(
            ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
        )
        if not ok:
            raise ValueError("jpeg_encode_failed")
        return encoded.tobytes()

    def _prune_for_new_bytes(self, incoming_bytes: int) -> None:
        if not self.directory.is_dir():
            return
        entries: list[tuple[int, str, Path, int]] = []
        total_bytes = 0
        for path in self.directory.glob("*.jpg"):
            try:
                st = path.stat()
            except OSError:
                continue
            size = int(st.st_size)
            entries.append((int(st.st_mtime_ns), path.name, path, size))
            total_bytes += size
        entries.sort(key=lambda item: (item[0], item[1]))
        count = len(entries)
        idx = 0
        while idx < len(entries) and (
            count >= self._max_files
            or total_bytes + incoming_bytes > self._max_total_bytes
        ):
            _, _, victim, size = entries[idx]
            idx += 1
            try:
                victim.unlink(missing_ok=True)
            except OSError:
                pass
            count -= 1
            total_bytes = max(0, total_bytes - size)

    def _write_one(self, filename: str, rgb: np.ndarray) -> None:
        payload = self._encode_jpeg(rgb)
        if len(payload) > self._max_total_bytes:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        self._prune_for_new_bytes(len(payload))
        target = self.directory / filename
        tmp = self.directory / f".{filename}.{uuid.uuid4().hex}.tmp"
        try:
            tmp.write_bytes(payload)
            os.replace(tmp, target)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
