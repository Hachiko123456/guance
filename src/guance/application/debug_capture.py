"""Bounded local debug WebSocket frame recorder (allow-listed frames only)."""
from __future__ import annotations

import base64
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

from guance.contracts import SourceFrame


class DebugCaptureError(RuntimeError):
    """Raised when an enabled local debug capture cannot be written."""


class DebugFrameRecorder:
    """Persist validated source frames before the protocol parser sees them.

    This deliberately records only the already allow-listed WebSocket frames
    delivered by the capture supervisor. It never sees headers, cookies, or
    proxy credentials. The file is local-only and ignored by Git.
    """

    MAX_BYTES = 256 * 1024 * 1024
    SIDECAR_SCHEMA = "guance-capture-closed-sidecar-v1"
    CAPTURE_SCHEMA = "guance-debug-frame-jsonl-v1"
    PRODUCER = "guance.DebugFrameRecorder"
    PRODUCER_VERSION = "1"
    PROTOCOL_IDENTITY = "TencentDaguandanObservedProtocol.v20261014"

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.session_dir: Path | None = None
        self.path: Path | None = None
        self.games_dir: Path | None = None
        self.status_path: Path | None = None
        self._stream = None
        self._bytes_written = 0
        self._frame_count = 0
        self._direction_counts: dict[str, int] = {}
        self._host_counts: dict[str, int] = {}
        self._games: dict[str, dict[str, Any]] = {}
        self._game_byte_spans: dict[str, list[int]] = {}
        self._materialized_games: set[str] = set()
        self._last_frame_start = 0
        self._last_frame_end = 0
        self._current_game_id = ""
        self._connection_epochs: list[dict[str, Any]] = []
        self._current_connection_id = ""
        self._final_sequence: int | None = None

    @property
    def enabled(self) -> bool:
        return self._stream is not None

    def start(self) -> Path:
        if self._stream is not None:
            return self.path or self.root
        session = datetime.now().strftime("%Y%m%d-%H%M%S")
        session_dir = self.root / session
        suffix = 1
        while session_dir.exists():
            suffix += 1
            session_dir = self.root / f"{session}-{suffix:02d}"
        session_dir.mkdir(parents=True, exist_ok=False)
        path = session_dir / "frames.jsonl"
        try:
            self._stream = path.open("a", encoding="utf-8", newline="\n")
        except OSError as exc:
            raise DebugCaptureError(f"无法创建调试报文文件：{exc}") from exc
        self.session_dir = session_dir
        self.path = path
        self.games_dir = session_dir / "games"
        self.status_path = session_dir / "capture_status.json"
        self._bytes_written = 0
        self._frame_count = 0
        self._direction_counts = {}
        self._host_counts = {}
        self._games = {}
        self._game_byte_spans = {}
        self._materialized_games = set()
        self._last_frame_start = 0
        self._last_frame_end = 0
        self._current_game_id = ""
        self._connection_epochs = []
        self._current_connection_id = ""
        self._final_sequence = None
        self._write_status("waiting_for_frames")
        return path

    def _write_status(self, state: str, *, close_reason: str = "") -> None:
        """Atomically persist bounded capture status without source contents."""
        if self.session_dir is None or self.status_path is None:
            return
        source_sha256 = ""
        source_bytes = self._bytes_written
        closed_at = ""
        if state == "closed":
            if self.path is None or not self.path.is_file():
                return
            try:
                digest = hashlib.sha256()
                source_bytes = 0
                with self.path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        source_bytes += len(chunk)
                        digest.update(chunk)
                source_sha256 = digest.hexdigest()
            except OSError:
                return
            closed_at = datetime.now().astimezone().isoformat(timespec="seconds")
        value = {
            "schema": self.SIDECAR_SCHEMA,
            "schema_version": 1,
            "capture_schema": self.CAPTURE_SCHEMA,
            "producer": self.PRODUCER,
            "producer_version": self.PRODUCER_VERSION,
            "protocol_identity": self.PROTOCOL_IDENTITY,
            "capture_id": self.session_dir.name,
            "source_filename": self.path.name if self.path is not None else "frames.jsonl",
            "source_sha256": source_sha256,
            "source_bytes": source_bytes,
            "state": str(state),
            "started_at": self.session_dir.name,
            "closed_at": closed_at,
            "close_reason": str(close_reason),
            "frames": self._frame_count,
            "bytes": self._bytes_written,
            "directions": dict(sorted(self._direction_counts.items())),
            "hosts": dict(sorted(self._host_counts.items())),
            "connection_epochs": [dict(item) for item in self._connection_epochs],
            "final_sequence": self._final_sequence,
            "current_game_id": self._current_game_id,
            "games": [dict(item) for item in self._games.values()],
        }
        temporary = self.status_path.with_suffix(".tmp")
        try:
            temporary.write_text(
                json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            temporary.replace(self.status_path)
        except OSError:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def append(self, frame: SourceFrame) -> None:
        stream = self._stream
        if stream is None:
            return
        record = {
            "schema_version": 1,
            "host": str(frame.host),
            "received_at": float(frame.received_at),
            "connection_id": str(frame.connection_id),
            "sequence": int(frame.sequence),
            "direction": str(frame.direction),
            "payload_bytes": len(frame.payload),
            "payload_sha256": hashlib.sha256(frame.payload).hexdigest(),
            "payload_b64": base64.b64encode(frame.payload).decode("ascii"),
        }
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        encoded_size = len(line.encode("utf-8"))
        if self._bytes_written + encoded_size > self.MAX_BYTES:
            raise DebugCaptureError("调试报文已达到 256 MB 上限，请先停止并清理旧会话。")
        frame_start = self._bytes_written
        try:
            stream.write(line)
            stream.flush()
        except OSError as exc:
            raise DebugCaptureError(f"调试报文写入失败：{exc}") from exc
        self._bytes_written += encoded_size
        self._last_frame_start = frame_start
        self._last_frame_end = self._bytes_written
        self._frame_count += 1
        direction = str(frame.direction)
        self._direction_counts[direction] = self._direction_counts.get(direction, 0) + 1
        connection_id = str(frame.connection_id)
        if not self._connection_epochs or connection_id != self._current_connection_id:
            self._current_connection_id = connection_id
            self._connection_epochs.append({
                "ordinal": len(self._connection_epochs) + 1,
                "start_sequence": int(frame.sequence),
                "end_sequence": int(frame.sequence),
                "frames": 0,
                "directions": {},
            })
        epoch = self._connection_epochs[-1]
        epoch["end_sequence"] = int(frame.sequence)
        epoch["frames"] = int(epoch["frames"]) + 1
        epoch_directions = dict(epoch["directions"])
        epoch_directions[direction] = epoch_directions.get(direction, 0) + 1
        epoch["directions"] = dict(sorted(epoch_directions.items()))
        self._final_sequence = int(frame.sequence)
        host = str(frame.host)
        self._host_counts[host] = self._host_counts.get(host, 0) + 1
        if self._current_game_id:
            game = self._games.get(self._current_game_id)
            if game is not None:
                game["end_frame_index"] = self._frame_count - 1
                game["end_sequence"] = int(frame.sequence)
            span = self._game_byte_spans.get(self._current_game_id)
            if span is not None:
                span[1] = self._bytes_written
        if self._frame_count == 1 or self._frame_count % 32 == 0:
            self._write_status("capturing")

    @staticmethod
    def _safe_game_name(game_id: str) -> str:
        value = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in str(game_id))
        return value[:120] or "game"

    def begin_game(self, game_id: str, sequence: int) -> None:
        """Start a logical game segment after a validated deal was observed."""
        game_id = str(game_id)
        if not game_id or game_id == self._current_game_id:
            return
        if self._current_game_id:
            self.finish_game(self._current_game_id, max(0, int(sequence) - 1), "superseded")
        assert self.games_dir is not None
        self.games_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "game_id": game_id,
            "status": "active",
            "start_frame_index": max(0, self._frame_count - 1),
            "end_frame_index": max(0, self._frame_count - 1),
            "start_sequence": int(sequence),
            "end_sequence": int(sequence),
        }
        self._games[game_id] = record
        if self._frame_count > 0:
            self._game_byte_spans[game_id] = [self._last_frame_start, self._last_frame_end]
        else:
            self._game_byte_spans[game_id] = [0, 0]
        self._materialized_games.discard(game_id)
        self._current_game_id = game_id
        self._write_game_metadata(record)
        self._write_status("capturing_game")

    def _write_game_metadata(self, record: dict[str, Any]) -> None:
        if self.games_dir is None:
            return
        directory = self.games_dir / self._safe_game_name(str(record.get("game_id", "game")))
        try:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "metadata.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        except OSError:
            return

    def finish_game(self, game_id: str, sequence: int, status: str = "settled") -> None:
        key = str(game_id)
        game = self._games.get(key)
        if game is None:
            return
        game["status"] = str(status)
        game["end_frame_index"] = max(int(game.get("start_frame_index", 0)), self._frame_count - 1)
        game["end_sequence"] = int(sequence)
        span = self._game_byte_spans.get(key)
        if span is not None:
            span[1] = max(span[0], self._bytes_written)
        self._materialized_games.discard(key)
        self._write_game_metadata(game)
        if status == "settled":
            try:
                self._materialize_game(key)
            except OSError:
                pass
            self._write_status("settled")
        else:
            self._write_status("capturing_game")
        if self._current_game_id == key:
            self._current_game_id = ""

    def _materialize_game(self, game_id: str) -> None:
        if self.path is None or self.games_dir is None:
            return
        record = self._games.get(game_id)
        if record is None:
            return
        directory = self.games_dir / self._safe_game_name(game_id)
        directory.mkdir(parents=True, exist_ok=True)
        span = self._game_byte_spans.get(game_id)
        if span is not None and span[1] > span[0]:
            start_byte, end_byte = span[0], span[1]
            remaining = end_byte - start_byte
            with self.path.open("rb") as src, (directory / "frames.jsonl").open("wb") as dst:
                src.seek(start_byte)
                while remaining > 0:
                    chunk = src.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    dst.write(chunk)
                    remaining -= len(chunk)
        else:
            start = max(0, int(record.get("start_frame_index", 0)))
            end = int(record.get("end_frame_index", -1))
            if end >= start:
                with self.path.open("r", encoding="utf-8") as src, (directory / "frames.jsonl").open(
                    "w", encoding="utf-8", newline="\n"
                ) as dst:
                    for idx, line in enumerate(src):
                        if idx > end:
                            break
                        if idx >= start:
                            dst.write(line)
        (directory / "metadata.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        self._materialized_games.add(game_id)

    def _materialize_games(self, *, only_unmaterialized: bool = False) -> None:
        if self.path is None or self.games_dir is None or not self._games:
            return
        for game_id in list(self._games):
            if only_unmaterialized and game_id in self._materialized_games:
                continue
            try:
                self._materialize_game(game_id)
            except OSError:
                continue

    @property
    def stats(self) -> dict[str, Any]:
        """Return bounded, metadata-only capture statistics."""
        return {
            "session_directory": str(self.session_dir) if self.session_dir else "",
            "file": str(self.path) if self.path else "",
            "frames": self._frame_count,
            "bytes": self._bytes_written,
            "directions": dict(sorted(self._direction_counts.items())),
            "hosts": dict(sorted(self._host_counts.items())),
            "status_file": str(self.status_path) if self.status_path else "",
            "games": [dict(item) for item in self._games.values()],
        }

    def close(self) -> None:
        if self._stream is None:
            return
        stream, self._stream = self._stream, None
        source_closed = True
        if stream is not None:
            try:
                stream.flush()
            except OSError:
                source_closed = False
            try:
                stream.close()
            except OSError:
                source_closed = False
        if not source_closed:
            self._write_status("close_failed", close_reason="source_close_failed")
            return
        close_reason = "recorder_closed"
        if self._current_game_id:
            game = self._games.get(self._current_game_id)
            if game is not None:
                game["status"] = "incomplete"
                self._materialized_games.discard(self._current_game_id)
                self._write_game_metadata(game)
                close_reason = "recorder_closed_with_incomplete_game"
            self._current_game_id = ""
        if self._bytes_written:
            try:
                self._materialize_games(only_unmaterialized=True)
            except OSError:
                pass
            self._write_status("closed", close_reason=close_reason)
            return
        if self.path is not None:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass
        if self.session_dir is not None:
            try:
                self.session_dir.rmdir()
            except OSError:
                pass


__all__ = ["DebugCaptureError", "DebugFrameRecorder"]
