"""Observe accepted game updates and authorize one synchronous settlement input.

Feed the connection-scoped session ID and the state version *within* each game.
A room needs two live observations. A deal immediately following that room can
bind the initial hand for arming. Every hand needs its own subsequent playing
frame showing the confirmed name and base score before a claim can be written.
Settlement frames must be captured after the authoritative settlement.
Dispatch must check guard() immediately before its one synchronous
send and finish all input before returning. A saved guard expires on return.
"""
from __future__ import annotations

import hashlib
import math
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .rematch_types import Box, DispatchResult, FrameObservation, Scene, Venue, WindowRef

_FRAME_AGE = 1.5  # the live window sampler normally runs every 250 ms
_TRANSITION_SECONDS = 8.0
_WAIT_SECONDS = 30.0
_MAX_INTEGER = 2**63 - 1
_Dispatch = Callable[[FrameObservation, Callable[[], bool]], DispatchResult]
_PUBLIC_VENUE_NAMES = frozenset(
    f"经典{separator}{tier}场"
    for separator in ("", "·", "・", " ")
    for tier in ("初级", "中级", "高级")
)

_EXIT_PAGES = {
    "lobby": "已返回大厅", "room_select": "已返回选场页面", "room_changed": "场次已变更",
    "blocking_dialog": "出现阻断对局的弹窗", "venue_terms_unverified": "当前候场费用未通过核验",
    "change_table": "已进入换桌页面", "table_change": "已进入换桌页面",
    "reward": "已进入领奖页面", "replay": "已进入回放页面",
    "payment": "已出现付费确认", "recharge": "已出现充值页面",
}

# A reason from an external callback is never copied into a snapshot verbatim.
_NATIVE_REASONS = {
    "window_obscured": "窗口被遮挡", "button_obscured": "按钮被遮挡",
    "game_not_foreground": "游戏窗口未在前台", "foreground_unknown": "无法核对前台窗口",
    "input_held": "用户正在操作", "user_input": "检测到用户输入",
    "mouse_or_menu_busy": "鼠标或菜单正在使用", "game_disabled": "游戏窗口不可操作",
    "wrong_hit": "按钮命中其他窗口", "unknown_receiver": "无法确认输入接收窗口",
    "untrusted_host": "窗口宿主未通过核验", "window_changed": "窗口身份或几何已变更",
    "target_changed": "输入目标已变更", "window_cloaked": "窗口当前不可见",
    "screen_changed": "屏幕画面已变更", "settlement_changed": "结算按钮或画面已变更",
    "screen_unavailable": "无法读取实时画面", "capture_bounds_unknown": "无法核对采集范围",
    "unverified_button": "无法核验结算按钮", "stale_frame": "采集帧已过期",
    "frame_already_used": "该帧已被使用", "invalid_window": "窗口信息无效",
    "invalid_frame": "采集帧无效", "z_order_changed": "窗口层次已变更",
    "dpi_mismatch": "屏幕坐标核验失败", "dpi_unknown": "无法确认屏幕缩放",
    "monitor_bounds_unknown": "无法确认显示器边界", "outside_client": "按钮位于窗口外",
    "guard_closed": "续局许可已撤销", "revoked": "续局许可已撤销",
    "guard_or_frame_expired": "续局许可或采集帧已失效", "dispatch_busy": "输入端繁忙",
    "windows_required": "当前系统不支持此输入", "down_unconfirmed": "按下结果未确认",
    "up_unconfirmed": "释放结果未确认", "interrupted_after_down": "按下后许可已撤销",
    "button_changed": "按钮外观已变更", "press_cleanup_unconfirmed": "按下后清理结果未确认",
    "previous_delivery_uncertain": "上次输入送达情况未确认",
    "native_exception": "原生输入出现异常", "unverified_result": "输入端未返回明确结果",
}


def _finite(value: object) -> bool:
    return type(value) in (int, float) and -1e308 <= value <= 1e308


def _box(value: object) -> bool:
    return (isinstance(value, tuple) and len(value) == 4
            and all(type(v) is int for v in value)
            and value[0] < value[2] and value[1] < value[3])


def _venue(value: object) -> bool:
    return (isinstance(value, Venue) and isinstance(value.name, str)
            and value.name in _PUBLIC_VENUE_NAMES
            and type(value.ticket) is int and 0 <= value.ticket <= _MAX_INTEGER
            and all(type(v) is int and 0 < v <= _MAX_INTEGER
                    for v in (value.cap, value.base_score)))


def _geometry(frame: FrameObservation) -> bool:
    window = frame.window
    return (isinstance(window, WindowRef) and _box(window.rect)
            and all(type(i) is int and i > 0 for i in (window.hwnd, window.pid, window.dpi))
            and type(window.generation) is int and window.generation >= 0
            and isinstance(frame.size, tuple) and len(frame.size) == 2
            and all(type(i) is int and i > 0 for i in frame.size)
            and frame.size == (window.rect[2] - window.rect[0], window.rect[3] - window.rect[1]))


def _button(frame: FrameObservation) -> bool:
    box = frame.scene.button
    return (_box(box) and 0 <= box[0] and 0 <= box[1]
            and box[2] <= frame.size[0] and box[3] <= frame.size[1])


def _stable_button(first: Box, second: Box) -> bool:
    tolerance = min(2, (first[2] - first[0]) // 10, (first[3] - first[1]) // 10)
    return all(abs(a - b) <= tolerance for a, b in zip(first, second, strict=True))


def _game_key(session: str, game: str) -> bytes:
    # Length-prefix the session so caller IDs cannot collide at the separator.
    stream = session.encode("utf-8", errors="surrogatepass")
    return hashlib.sha256(len(stream).to_bytes(4) + stream
                          + game.encode("utf-8", errors="surrogatepass")).digest()


class _Journal:
    """Unique edges out of old games, committed to disk before calling dispatch."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path.absolute(), timeout=0.5, check_same_thread=False)
        try:
            self.db.execute("PRAGMA synchronous=FULL")
            # An exact per-process history without growing Python sets or
            # evicting old IDs that could later be replayed into a long run.
            self.db.execute("PRAGMA temp_store=FILE")
            self.db.execute("CREATE TEMP TABLE observed (key BLOB PRIMARY KEY) WITHOUT ROWID")
            self.db.execute("PRAGMA temp.cache_size=-256")
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                self.db.execute(
                    "CREATE TABLE IF NOT EXISTS plans (id INTEGER PRIMARY KEY, "
                    "quota INTEGER, deadline REAL, venue_name TEXT, ticket INTEGER, "
                    "cap INTEGER, base_score INTEGER)"
                )
                columns = {row[1] for row in self.db.execute("PRAGMA table_info(plans)")}
                for name, sql_type in (("venue_name", "TEXT"), ("ticket", "INTEGER"),
                                       ("cap", "INTEGER"), ("base_score", "INTEGER")):
                    if name not in columns:
                        self.db.execute(f"ALTER TABLE plans ADD COLUMN {name} {sql_type}")
                self.db.execute(
                    "CREATE TABLE IF NOT EXISTS steps (old_game BLOB PRIMARY KEY NOT NULL, "
                    "plan INTEGER NOT NULL, outcome TEXT NOT NULL, new_game BLOB UNIQUE)"
                )
                self.db.execute("CREATE INDEX IF NOT EXISTS steps_plan ON steps(plan)")
        except sqlite3.Error:
            self.db.close()
            raise

    def latest(self):
        return self.db.execute(
            "SELECT id, quota, deadline, venue_name, ticket, cap, base_score "
            "FROM plans ORDER BY id DESC LIMIT 1"
        ).fetchone()

    def counts(self, plan: int) -> tuple[int, bytes | None, int]:
        confirmed = self.db.execute(
            "SELECT count(*) FROM steps WHERE plan=? AND new_game IS NOT NULL", (plan,)
        ).fetchone()[0]
        pending = "FROM steps WHERE new_game IS NULL AND outcome != 'not_sent'"
        own = self.db.execute("SELECT old_game " + pending + " AND plan=?", (plan,)).fetchone()
        other = self.db.execute("SELECT count(*) " + pending + " AND plan!=?", (plan,)).fetchone()
        return confirmed, own[0] if own else None, other[0]

    def start(self, limit: int | None, deadline: float | None, venue: Venue) -> int:
        with self.db:
            return self.db.execute(
                "INSERT INTO plans(quota,deadline,venue_name,ticket,cap,base_score) "
                "VALUES(?,?,?,?,?,?)", (limit, deadline, venue.name, venue.ticket, venue.cap,
                                        venue.base_score)
            ).lastrowid

    def claimed(self, key: bytes) -> bool:
        return self.db.execute("SELECT 1 FROM steps WHERE old_game=?", (key,)).fetchone() is not None

    def seen(self, key: bytes) -> bool:
        return self.db.execute("SELECT 1 FROM temp.observed WHERE key=?", (key,)).fetchone() is not None

    def remember(self, key: bytes) -> bool:
        with self.db:
            return self.db.execute(
                "INSERT INTO temp.observed VALUES(?) ON CONFLICT(key) DO NOTHING", (key,)
            ).rowcount == 1

    def reserve(self, key: bytes, plan: int) -> bool:
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO steps(old_game,plan,outcome) VALUES(?,?,'reserved') "
                "ON CONFLICT(old_game) DO NOTHING", (key, plan)
            )
            return cursor.rowcount == 1

    def outcome(self, key: bytes, plan: int, result: str) -> None:
        with self.db:
            changed = self.db.execute("UPDATE steps SET outcome=? WHERE old_game=? AND plan=?",
                                      (result, key, plan)).rowcount
            if changed != 1:
                raise sqlite3.DatabaseError("missing reservation")

    def confirm(self, old: bytes, new: bytes, plan: int) -> bool:
        # For a manual continuation this creates the same unique edge without
        # requesting input. A duplicate old or new game can never count twice.
        try:
            with self.db:
                cursor = self.db.execute(
                    "INSERT INTO steps(old_game,plan,outcome,new_game) VALUES(?,?,'manual',?) "
                    "ON CONFLICT(old_game) DO UPDATE SET new_game=excluded.new_game "
                    "WHERE steps.plan=excluded.plan AND steps.new_game IS NULL",
                    (old, plan, new)
                )
                return cursor.rowcount == 1
        except sqlite3.IntegrityError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                return False  # a prior process already confirmed this new game
            raise


@dataclass(slots=True)
class _Game:
    key: bytes
    version: int
    started: float
    terms: Venue | None  # full terms observed on this window before the game
    is_deal: bool
    bound: bool = False
    has_table_proof: bool = False
    terminal: bool = False
    settled: float | None = None
    previous: bytes | None = None  # eligible transition, awaiting same-room proof
    saw_page: bool = False
    left_page: bool = False


@dataclass(frozen=True, slots=True)
class _Attempt:
    key: bytes
    plan: int
    frame: FrameObservation
    first_at: float


class RematchEngine:
    def __init__(self, journal_path: str | Path, *, clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._wall = wall_clock
        self._lock = threading.RLock()
        # Do not hold the state lock during external code. Stop can revoke a
        # guard during the native preflight, then join this synchronous send.
        self._send_lock = threading.RLock()
        self._permit = threading.Event()
        self._authorized_at = -math.inf
        self._closed = False
        self._running = False
        self._available = True
        self._enabled = False
        self._events: deque[dict] = deque(maxlen=12)
        self._serial = 0
        self._phase = "idle"
        self._message = "连续对局已关闭"
        self._terms: Venue | None = None
        self._confirmed_terms: Venue | None = None
        self._last_venue: Venue | None = None  # diagnostic history, never a source of authority
        self._window: tuple[WindowRef, tuple[int, int]] | None = None
        self._room_revision = 0
        self._room_pair: FrameObservation | None = None
        self._room_visible = False
        self._proof_at = -math.inf
        self._unknown_since: float | None = None
        self._frame_floor = -math.inf
        self._last_at = -math.inf
        self._last_frame: FrameObservation | None = None
        self._settlement_frame: FrameObservation | None = None
        self._session = ""
        self._game: _Game | None = None
        self._plan = 0
        self._limit: int | None = None
        self._deadline: float | None = None
        self._confirmed = 0
        self._pending: bytes | None = None
        self._pending_at = -math.inf
        self._prior_reserved = 0
        self._attempt: _Attempt | None = None
        self._journal: _Journal | None = None
        try:
            self._journal = _Journal(Path(journal_path))
            latest = self._journal.latest()
            if latest:
                self._plan, self._limit, self._deadline, *fields = latest
                historical = Venue(*fields)
                if _venue(historical):
                    self._last_venue = historical
                self._confirmed, self._pending, self._prior_reserved = self._journal.counts(self._plan)
                if self._pending or self._prior_reserved:
                    self._status("paused", "上次有未决续局请求，等待人工核对", "recovered")
        except (OSError, sqlite3.Error):
            self._journal_failed()

    def _record(self, kind: str, key: bytes | None = None, reason: str = "") -> None:
        self._serial += 1
        self._events.append({"seq": self._serial, "kind": kind, "phase": self._phase,
                             "game": key.hex()[:12] if key else "", "reason": reason,
                             "confirmed": self._confirmed, "reserved": int(self._pending is not None)})

    def _status(self, phase: str, message: str, event: str, reason: str = "") -> None:
        if (self._phase, self._message) != (phase, message):
            self._phase, self._message = phase, message
            self._record(event, self._game.key if self._game else self._pending, reason)

    def _disable(self, phase: str, message: str, event: str, reason: str = "") -> None:
        self._permit.clear()
        self._enabled = False
        self._settlement_frame = None
        self._status(phase, message, event, reason)

    def _journal_failed(self) -> None:
        self._available = False
        self._disable("unavailable", "续局记录读写失败，已关闭自动续局", "journal_error")

    def _forget(self, message: str, event: str) -> None:
        if self._enabled or self._pending:
            self._disable("paused", message, event)
        elif self._available and self._phase not in {"closed", "paused", "complete"}:
            self._status("idle", message, event)
        if self._terms is not None:
            self._room_revision += 1
        self._terms = None
        self._confirmed_terms = None
        self._window = None
        self._room_pair = self._last_frame = self._settlement_frame = None
        self._room_visible = False
        self._proof_at = -math.inf
        self._unknown_since = None
        self._game = None

    def _room_ready(self) -> bool:
        if self._terms is None or self._last_frame is None or self._unknown_since is not None:
            return False
        now = self._clock()
        return (0 <= now - self._proof_at <= _FRAME_AGE
                and (self._room_visible or bool(self._game and self._game.bound)))

    def _retire_session(self) -> None:
        if self._session and self._available:
            try:
                self._journal.remember(_game_key(self._session, ""))
            except sqlite3.Error:
                self._journal_failed()
        self._session = ""

    def set_running(self, running: bool) -> None:
        if running is not True:
            self._permit.clear()
        with self._lock:
            if self._closed:
                return
            self._running = running is True
            if self._running:
                return
            self._retire_session()
            self._frame_floor = self._clock()
            self._forget("采集已停止，连续对局已关闭", "capture_stopped")
        with self._send_lock:
            pass

    def arm(self, venue: Venue, limit: int | None, deadline: float | None = None,
            *, room_revision: int | None = None) -> bool:
        with self._lock:
            self._tick()
            if (self._closed or not self._running or not self._available or self._enabled
                    or self._attempt is not None or not self._room_ready()
                    or not _venue(venue) or self._terms != venue):
                return False
            if room_revision is not None and (type(room_revision) is not int
                                              or room_revision != self._room_revision):
                return False
            if limit is not None and (type(limit) is not int or not 1 <= limit <= _MAX_INTEGER):
                return False
            if deadline is not None and (not _finite(deadline) or deadline <= self._wall()):
                return False
            game = self._game
            if game and (not game.bound or game.left_page):
                return False
            if game and game.settled is not None and self._clock() - game.settled >= _WAIT_SECONDS:
                return False
            if self._pending and (not game or not game.is_deal or game.key == self._pending):
                return False
            try:
                if game and self._journal.claimed(game.key):
                    return False
                plan = self._journal.start(limit, deadline, venue)
            except sqlite3.Error:
                self._journal_failed()
                return False
            self._prior_reserved += int(self._pending is not None)
            self._plan, self._limit, self._deadline = plan, limit, deadline
            self._confirmed, self._pending = 0, None
            self._confirmed_terms = venue
            self._last_venue = venue
            self._settlement_frame = None
            self._enabled = True
            self._authorized_at = self._clock()
            self._permit = threading.Event()
            self._permit.set()
            if game:
                game.previous = None
                self._status("playing", "已开启，本局作为起点", "armed")
            else:
                self._status("armed", "已开启，等待首局发牌", "armed")
            return True

    def stop(self, reason: str) -> None:
        self._permit.clear()
        with self._lock:
            if not self._closed and self._available:
                self._room_revision += 1
                message = ("已预留一次续局，等待游戏确认，后续自动续局已关闭"
                           if self._pending else "本局后停止，自动续局已关闭")
                self._disable("stopped", message, "stopped")
        with self._send_lock:
            pass

    def lost(self, reason: str) -> None:
        self._permit.clear()
        with self._lock:
            if not self._closed:
                self._frame_floor = self._clock()
                disconnect = reason in ("disconnect", "disconnected", "connection_changed")
                if disconnect:
                    self._retire_session()
                self._forget("连接已中断，请重新核对场次" if disconnect else
                             "已失去可信窗口画面，请重新核对场次",
                             "disconnect" if disconnect else "window_lost")
        with self._send_lock:
            pass

    def game(self, kind: str, session_id: str, game_id: str, version: int) -> None:
        with self._lock:
            if self._closed or not self._running or not self._available:
                return
            if kind not in ("deal", "playing", "ended", "settlement", "disconnect"):
                return
            try:
                if (isinstance(session_id, str) and session_id and session_id != self._session
                        and len(session_id) <= 1024 and self._journal.seen(_game_key(session_id, ""))):
                    return  # delayed update from a retired connection
                if kind == "disconnect":
                    self._retire_session()
                    self._frame_floor = self._clock()
                    self._forget("连接已中断，请重新核对场次", "disconnect")
                else:
                    if (not isinstance(session_id, str) or not session_id or len(session_id) > 1024
                            or not isinstance(game_id, str) or not game_id or len(game_id) > 1024
                            or type(version) is not int or not 0 <= version <= _MAX_INTEGER):
                        self._forget("局面来源无效，请重新核对场次", "invalid_game")
                        return
                    if self._session and self._session != session_id:
                        self._journal.remember(_game_key(self._session, ""))
                        self._frame_floor = self._clock()
                        self._forget("连接已变更，请重新核对场次", "connection_changed")
                    self._session = session_id
                    self._tick()
                    self._observe_game(kind, _game_key(session_id, game_id), version)
                    return
            except sqlite3.Error:
                self._journal_failed()
                return
        with self._send_lock:
            pass

    def _observe_game(self, kind: str, key: bytes, version: int) -> None:
        game = self._game
        if game is None or game.key != key:
            if kind not in ("deal", "playing"):
                return
            if game is not None and kind != "deal":
                if not self._journal.seen(key):
                    self._forget("未观察到新局发牌，请重新核对场次", "missing_deal")
                return
            if not self._journal.remember(key):
                return
            if game is not None and self._journal.claimed(key):
                return  # old game replayed after this observer/process restarted
            now = self._clock()
            previous = None
            if game is not None:
                if not game.terminal or not game.bound or game.previous is not None:
                    self._forget("局间场次关联中断，请重新核对", "game_gap")
                elif self._enabled or self._pending == game.key:
                    previous = game.key
            from_room = bool(self._room_visible and self._room_ready() and kind == "deal")
            if self._terms is not None:
                self._room_revision += 1
            game = self._game = _Game(key, version, now, self._terms, kind == "deal",
                                      previous=previous)
            self._room_visible = False
            self._room_pair = self._settlement_frame = None
            self._record(kind, key)
            if from_room:
                game.bound = True
            if self._enabled:
                self._status("verify_room", "已观察到对局，等待核对本局场名和底分", "await_room")
            return
        if version <= game.version or kind == "deal" or (game.terminal and kind == "playing"):
            return
        # Repeated deals do not reopen the game. A late playing update cannot
        # turn a terminal game back into an active game.
        game.version = version
        if kind not in ("ended", "settlement"):
            return
        if not game.terminal:
            game.terminal = True
            self._room_visible = False
            self._room_pair = None
        if kind == "settlement" and game.settled is None:
            game.settled = self._clock()
            self._settlement_frame = None
            self._record("settlement", key)
            if self._enabled and game.has_table_proof:
                self._status("verify_settlement", "本局已结算，等待核验按钮", "await_button")
            elif self._enabled:
                self._status("waiting_deal", "本局未核对桌牌场名和底分，等待手动进入下一局",
                             "missing_table_proof")

    def _bind_game(self) -> None:
        game = self._game
        game.bound = True
        game.has_table_proof = True
        self._record("table_verified", game.key)
        if game.previous is not None:
            old = game.previous
            if not self._available or self._confirmed_terms != game.terms:
                return
            try:
                recorded = self._journal.confirm(old, game.key, self._plan)
            except sqlite3.Error:
                self._journal_failed()
                return
            if not recorded:
                self._disable("paused", "旧局已有续局记录，已暂停", "duplicate_game")
                return
            requested = self._pending == old
            if requested:
                self._pending = None
            game.previous = None
            self._confirmed += 1
            self._record("deal_unattributed" if requested else "deal_manual", game.key)
            if self._limit is not None and self._confirmed >= self._limit:
                self._disable("complete", "已确认全部续局，自动续局已结束", "limit")
                return
            if not self._enabled:
                self._status("stopped", "已确认新局，后续自动续局已关闭", "confirmed_stopped")
        if self._enabled:
            self._status("playing", "本局进行中，等待权威结算", "game_bound")

    def frame(self, observation: FrameObservation, dispatch: _Dispatch) -> DispatchResult | None:
        with self._lock:
            if self._closed or not self._running:
                return None
            self._tick()
            if not isinstance(observation, FrameObservation):
                self._forget("窗口帧无效，请重新核对场次", "invalid_frame")
                return None
            now = self._clock()
            at = observation.captured_at
            if (not _finite(at) or not 0 <= now - at <= _FRAME_AGE or at <= self._last_at
                    or at < self._frame_floor):
                return None
            if (not _geometry(observation) or type(observation.seq) is not int
                    or observation.seq < 0 or not isinstance(observation.scene, Scene)):
                self._forget("窗口帧无效，请重新核对场次", "invalid_frame")
                return None
            window = (observation.window, observation.size)
            if self._window == window and self._last_frame and observation.seq <= self._last_frame.seq:
                return None
            if self._window is not None and self._window != window:
                self._forget("窗口身份、位置或尺寸已变更，请重新核对场次", "window_changed")
            self._window = window
            self._last_at = at
            self._last_frame = observation
            attempt = self._scene(observation)
        if attempt is not None:
            return self._dispatch(attempt, dispatch)
        return None

    def _scene(self, frame: FrameObservation) -> _Attempt | None:
        scene = frame.scene
        game = self._game
        if game and frame.captured_at < game.started:
            self._settlement_frame = None
            return None
        if game and game.saw_page and (scene.kind != "settlement" or not _button(frame)):
            # The user may already have continued manually. A later copy of
            # the old page must not reopen the opportunity to send.
            game.left_page = True
        if scene.kind == "room":
            self._unknown_since = None
            self._settlement_frame = None
            self._observe_room(frame)
            return None
        self._room_visible = False
        self._room_pair = None
        if scene.kind not in ("playing", "settlement"):
            self._settlement_frame = None
            reason = scene.reason if isinstance(scene.reason, str) else ""
            if reason in _EXIT_PAGES:
                self._forget(_EXIT_PAGES[reason] + "，请人工确认", reason)
            elif self._unknown_since is None and (self._terms or self._enabled):
                self._unknown_since = frame.captured_at
                self._proof_at = -math.inf
                self._room_revision += 1
                if self._enabled:
                    self._status("waiting_scene", "画面过渡中，等待核对场次", "scene_wait")
            return None
        recovering = self._unknown_since is not None
        self._unknown_since = None
        if recovering and self._enabled and game and game.terminal:
            if self._pending:
                self._status("waiting_deal", "已请求续局，等待同场新发牌", "await_deal")
            elif game.left_page:
                self._status("waiting_deal", "旧结算页已离开，等待同场新发牌", "page_left")
            elif game.settled is not None and game.has_table_proof:
                self._status("verify_settlement", "本局已结算，等待核验按钮", "await_button")
        venue = self._terms
        if venue and ((scene.room_name and scene.room_name != venue.name)
                      or (scene.base_score is not None and
                          (type(scene.base_score) is not int or scene.base_score != venue.base_score))
                      or (scene.venue is not None and scene.venue != venue)):
            self._forget("场名、底分或费用已变更，请重新确认", "terms_changed")
            return None
        if scene.kind == "playing":
            self._settlement_frame = None
            if (game and not game.terminal and venue and game.terms == venue
                    and frame.captured_at > game.started and scene.room_name == venue.name
                    and scene.base_score == venue.base_score and scene.reason in ("", "venue_visible")):
                self._refresh_proof(frame.captured_at)
                if not game.has_table_proof:
                    self._bind_game()
                elif self._enabled:
                    self._status("playing", "本局进行中，等待权威结算", "game_bound")
            return None
        if not game or not _button(frame):
            self._settlement_frame = None
            return None
        if game.bound:
            # Even an early visual can tell us that the player later left the
            # page. It can never serve as a positive witness before authority.
            game.saw_page = True
        if game.settled is None or frame.captured_at < game.settled:
            self._settlement_frame = None
            return None
        if (not self._enabled or not self._permit.is_set() or not self._available
                or not game.has_table_proof or game.left_page or game.previous is not None
                or frame.captured_at < self._authorized_at or venue != self._confirmed_terms
                or self._pending or self._attempt):
            self._settlement_frame = None
            return None
        previous = self._settlement_frame
        self._settlement_frame = frame
        if (previous is None or self._clock() - previous.captured_at > _FRAME_AGE
                or not _stable_button(previous.scene.button, scene.button)):
            return None
        if self._limit is not None and self._confirmed >= self._limit:
            return None
        try:
            reserved = self._journal.reserve(game.key, self._plan)
        except sqlite3.Error:
            self._journal_failed()
            return None
        if not reserved:
            self._disable("paused", "本局已有续局记录，已暂停", "duplicate_claim")
            return None
        self._pending, self._pending_at = game.key, self._clock()
        self._attempt = _Attempt(game.key, self._plan, frame, previous.captured_at)
        self._status("dispatching", "已登记本局续局请求，正在复核", "reserved")
        return self._attempt

    def _observe_room(self, frame: FrameObservation) -> None:
        scene = frame.scene
        venue = scene.venue
        if (not _venue(venue) or (scene.room_name and scene.room_name != venue.name)
                or (scene.base_score is not None and
                    (type(scene.base_score) is not int or scene.base_score != venue.base_score))):
            self._forget("候场条款不完整，请重新读取场次", "invalid_terms")
            return
        changed = self._terms is not None and self._terms != venue
        if changed or self._game is not None:
            if changed:
                self._forget("场次或费用已变更，请重新确认", "terms_changed")
            else:
                self._forget("已返回候场页面，请重新确认是否继续", "returned_to_room")
            self._window = (frame.window, frame.size)
            self._last_frame = frame
        previous = self._room_pair
        self._room_pair = frame
        self._room_visible = bool(previous and previous.scene.venue == venue
                                  and self._clock() - previous.captured_at <= _FRAME_AGE)
        if self._room_visible:
            if self._terms is None:
                self._room_revision += 1
                self._record("room_verified")
            self._terms = venue
            self._refresh_proof(frame.captured_at)

    def _refresh_proof(self, at: float) -> None:
        if self._proof_at != -math.inf and at - self._proof_at > _FRAME_AGE:
            self._room_revision += 1
        self._proof_at = at

    def _guard(self, attempt: _Attempt) -> bool:
        with self._lock:
            self._tick()
            game, last = self._game, self._last_frame
            return bool(self._attempt is attempt and self._enabled and self._permit.is_set()
                        and self._running and self._available and self._pending == attempt.key
                        and self._plan == attempt.plan and game and game.key == attempt.key
                        and game.has_table_proof and not game.left_page and game.settled is not None and last
                        and self._confirmed_terms == self._terms
                        and self._window == (attempt.frame.window, attempt.frame.size)
                        and last.scene.kind == "settlement" and _button(last)
                        and _stable_button(attempt.frame.scene.button, last.scene.button)
                        and 0 <= self._clock() - attempt.first_at <= _FRAME_AGE)

    def _dispatch(self, attempt: _Attempt, dispatch: _Dispatch) -> DispatchResult:
        def guard() -> bool:
            return self._guard(attempt)

        with self._send_lock:
            result = DispatchResult("not_sent", "revoked")
            if guard():
                try:
                    observed = dispatch(attempt.frame, guard)
                except Exception:
                    observed = None  # a send may already have taken place
                result = (observed if type(observed) is DispatchResult and
                          observed.status in ("sent", "not_sent", "uncertain")
                          else DispatchResult("uncertain", "unverified_result"))
            with self._lock:
                self._attempt = None
                if self._journal is None:
                    return result  # reentrant close; durable reservation survives
                try:
                    self._journal.outcome(attempt.key, attempt.plan, result.status)
                except sqlite3.Error:
                    self._journal_failed()
                    return result
                reason = (result.reason if type(result.reason) is str
                          and result.reason in _NATIVE_REASONS else "")
                detail = _NATIVE_REASONS.get(reason, "")
                result = DispatchResult(result.status, reason)
                self._record(result.status, attempt.key, reason)
                if self._closed:
                    if result.status == "not_sent" and self._pending == attempt.key:
                        self._pending = None
                elif result.status == "uncertain":
                    self._disable("paused", (detail or "提交结果不明") + "，已暂停，等待新发牌核对",
                                  "uncertain", reason)
                elif result.status == "not_sent" and self._pending == attempt.key:
                    self._pending = None
                    self._disable("paused", (detail or "最终核验未通过") + "，未发送，需人工确认",
                                  "not_sent", reason)
                elif self._enabled and self._pending == attempt.key:
                    self._status("waiting_deal", "已请求续局，等待同场新发牌", "await_deal")
            return result

    def _tick(self) -> None:
        now = self._clock()
        if self._unknown_since is not None and now - self._unknown_since >= _TRANSITION_SECONDS:
            self._forget("持续无法识别当前页面，请人工核对场次", "scene_timeout")
            return
        if not self._enabled:
            return
        if self._deadline is not None and self._wall() >= self._deadline:
            self._disable("stopped", "已到截止时间，后续自动续局已关闭", "deadline")
            return
        if self._pending and now - self._pending_at >= _WAIT_SECONDS:
            self._disable("paused", "已预留一次续局，确认超时，已暂停", "deal_timeout")
        elif self._game and not self._game.bound and now - self._game.started >= _WAIT_SECONDS:
            self._disable("paused", "等待新局场名和底分超时，已暂停", "room_timeout")
        elif (self._game and self._game.settled is not None and not self._pending
              and now - self._game.settled >= _WAIT_SECONDS):
            self._disable("paused", "结算画面核验超时，请人工确认", "settlement_timeout")

    def tick(self) -> None:
        with self._lock:
            self._tick()

    def snapshot(self) -> dict:
        with self._lock:
            self._tick()
            venue = self._terms
            last = self._last_venue
            return {
                "enabled": self._enabled, "available": self._available and not self._closed,
                "phase": self._phase, "message": self._message, "running": self._running,
                "room": venue.name if venue else "", "ticket": venue.ticket if venue else None,
                "cap": venue.cap if venue else None, "base_score": venue.base_score if venue else None,
                "room_ready": self._room_ready(), "room_revision": self._room_revision,
                "last_venue": ({"name": last.name, "ticket": last.ticket,
                                "base_score": last.base_score, "cap": last.cap} if last else {}),
                "confirmed": self._confirmed, "reserved": int(self._pending is not None),
                "prior_reserved": self._prior_reserved, "limit": self._limit,
                "mode": "continuous" if self._limit is None else "count", "deadline": self._deadline,
                "events": [dict(event) for event in self._events],
            }

    def close(self) -> None:
        self._permit.clear()
        with self._lock:
            if not self._closed:
                self._running = False
                self._closed = True
                self._forget("续局观察已关闭", "closed")
                self._disable("closed", "续局观察已关闭", "closed")
        with self._send_lock, self._lock:
            if self._journal is not None:
                self._journal.db.close()
                self._journal = None
