"""Thread-safe local JSON persistence for GuanDan win-rate statistics."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from threading import RLock
from typing import Any

from guance.domain.win_stats import (
    MatchRecord,
    build_win_stats_snapshot,
    evaluate_game_outcome,
)

WIN_STATS_SCHEMA_VERSION = 1
MAX_STORED_RECORDS = 5000


class WinStatsStore:
    """Persist privacy-safe completed-game outcomes with per-game deduplication."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._lock = RLock()
        self._all: list[MatchRecord] = []
        self._session: list[MatchRecord] = []
        self._seen: set[tuple[str, str]] = set()
        if self._path is not None:
            self._load()

    @property
    def path(self) -> Path | None:
        return self._path

    def _load(self) -> None:
        assert self._path is not None
        if not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        items = raw.get("records", [])
        if not isinstance(items, list):
            return
        loaded: list[MatchRecord] = []
        seen: set[tuple[str, str]] = set()
        for entry in items[-MAX_STORED_RECORDS:]:
            rec = MatchRecord.from_dict(entry)
            if rec is None or rec.game_key in seen:
                continue
            seen.add(rec.game_key)
            loaded.append(rec)
        self._all = loaded
        self._seen = seen

    def _save_locked(self) -> None:
        if self._path is None:
            return
        payload = {
            "schema_version": WIN_STATS_SCHEMA_VERSION,
            "updated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "records": [item.to_dict() for item in self._all[-MAX_STORED_RECORDS:]],
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        owned: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self._path.parent,
                prefix=".win_stats-",
                suffix=".tmp",
                delete=False,
            ) as stream:
                owned = Path(stream.name)
                stream.write(text)
                stream.flush()
            owned.replace(self._path)
            owned = None
        except OSError:
            pass
        finally:
            if owned is not None:
                try:
                    owned.unlink(missing_ok=True)
                except OSError:
                    pass

    def record(self, item: MatchRecord) -> bool:
        """Append one completed game if its (session_id, game_id) has not been recorded."""
        with self._lock:
            if item.game_key in self._seen:
                return False
            self._seen.add(item.game_key)
            self._all.append(item)
            if len(self._all) > MAX_STORED_RECORDS:
                dropped = self._all[:-MAX_STORED_RECORDS]
                self._all = self._all[-MAX_STORED_RECORDS:]
                for old in dropped:
                    self._seen.discard(old.game_key)
            self._session.append(item)
            self._save_locked()
            return True

    def record_from_table(
        self,
        table: dict[str, Any],
        *,
        model_id: str = "",
        model_version: str = "",
        autoplay_used: bool = False,
        **_extra: Any,
    ) -> MatchRecord | None:
        """Evaluate a terminal table snapshot and persist it at most once."""
        phase = str(table.get("phase", "") or "")
        if phase not in {"ended", "settled"}:
            return None
        session_id = str(table.get("session_id", "") or "").strip()
        game_id = str(table.get("game_id", "") or "").strip()
        if not session_id or not game_id:
            return None
        try:
            my_seat = int(table.get("my_seat", -1))
            level = int(table.get("level", 0) or 0)
        except (TypeError, ValueError):
            return None
        raw_ranks = table.get("finish_ranks_by_seat", ())
        if not isinstance(raw_ranks, (list, tuple)) or len(raw_ranks) != 4:
            return None
        try:
            ranks = [int(v) for v in raw_ranks]
        except (TypeError, ValueError):
            return None
        outcome = evaluate_game_outcome(my_seat, ranks)
        if outcome is None:
            return None
        item = MatchRecord(
            session_id=session_id,
            game_id=game_id,
            recorded_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            model_id=(model_id or "").strip() or "unknown",
            model_version=(model_version or "").strip(),
            level=level,
            won=outcome.won,
            grade_delta=outcome.grade_delta,
            tier=outcome.tier,
            my_rank=outcome.my_rank,
            partner_rank=outcome.partner_rank,
            autoplay_used=bool(autoplay_used),
        )
        return item if self.record(item) else None

    def reset_session(self) -> None:
        """Clear only the current-run counters while keeping historical records."""
        with self._lock:
            self._session.clear()

    def clear_all(self) -> None:
        """Clear all session and persisted historical win-rate records."""
        with self._lock:
            self._all.clear()
            self._session.clear()
            self._seen.clear()
            self._save_locked()

    def snapshot(self, *, current_model_id: str = "") -> dict[str, Any]:
        with self._lock:
            return build_win_stats_snapshot(
                self._all, self._session, current_model_id=current_model_id
            )
