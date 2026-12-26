"""Interactive full-flow UI previewer, real-capture player, and QML hot-reloader for Guance.

Usage (PowerShell):
  # 1. Interactive 12-step full-lifecycle storyboard + QML live hot-reload + Director Console
  $env:PYTHONPATH="src"; python -B scripts/preview_ui.py

  # 2. Replay a real captured game (frames.jsonl or capture folder) on the timeline
  $env:PYTHONPATH="src"; python -B scripts/preview_ui.py --capture local_data/debug/captures/20261203-225042

  # 3. Replay real capture with live DanKS V3 NewRet-v2 model inference
  $env:PYTHONPATH="src"; python -B scripts/preview_ui.py --capture local_data/debug/captures/20261203-225042 --with-model

  # 4. Headless batch screenshot export (dark & light across key lifecycle states & sizes)
  $env:PYTHONPATH="src"; python -B scripts/preview_ui.py --dump-screenshots build/ui_preview_shots
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtCore import (  # noqa: E402
    Property,
    QFileSystemWatcher,
    QObject,
    Qt,
    QTimer,
    Signal,
    Slot,
    qInstallMessageHandler,
)
from PySide6.QtGui import QFont, QFontDatabase, QIcon  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from guance.config import configure_qt_cache_env  # noqa: E402
from guance.domain.card_counter import count_visible_cards  # noqa: E402
from guance.domain.win_stats import MatchRecord  # noqa: E402
from guance.infrastructure.storage import SqliteWinStatsStore  # noqa: E402
from guance.presentation.app import create_ui  # noqa: E402
from guance.presentation.viewmodel import GuanceViewModel  # noqa: E402

QML_DIR = SRC / "guance" / "presentation" / "qml"


# ---------------------------------------------------------------------------
# Lightweight interactive QML proxies (zero Win32 / SendInput / vision hooks)
# ---------------------------------------------------------------------------


class PreviewAutoPlayProxy(QObject):
    """Interactive QML-compatible AutoPlay session proxy for safe UI styling."""

    changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._snapshot: dict[str, Any] = {
            "enabled": False,
            "running": False,
            "phase": "off",
            "message": "自动出牌未开启（按 F9 随时急停）",
            "plays": 0,
            "passes": 0,
            "no_doubles": 0,
            "doubles": 0,
            "dry_run_would_doubles": 0,
            "last_double_decision": "",
            "last_opening_strength": None,
            "rematches": 0,
            "pauses": 0,
            "last_pause_reason": "",
            "games_completed": 0,
            "auto_no_double": True,
            "double_mode": "selective_2x",
            "double_threshold": 7.30,
            "continue_mode": "continuous",
            "game_limit": 0,
            "team_settlement_role": "auto",
        }
        self._enforce_unified_autoplay_preset()

    def _enforce_unified_autoplay_preset(self) -> None:
        self.apply(
            {
                "continue_mode": "continuous",
                "game_limit": 0,
                "auto_no_double": True,
                "double_mode": "selective_2x",
                "team_settlement_role": "auto",
            }
        )

    def _get_snapshot(self) -> dict[str, Any]:
        return dict(self._snapshot)

    snapshot = Property("QVariantMap", _get_snapshot, notify=changed)

    def apply(self, patch: dict[str, Any]) -> None:
        updated = dict(self._snapshot)
        updated.update(patch)
        if updated != self._snapshot:
            self._snapshot = updated
            self.changed.emit()

    @Slot()
    def toggle(self) -> None:
        self.set_enabled(not bool(self._snapshot.get("enabled", False)))

    @Slot(result=bool)
    def arm_after_capture(self) -> bool:
        self._enforce_unified_autoplay_preset()
        self.set_enabled(True)
        return True

    @Slot(bool)
    def set_enabled(self, enabled: bool) -> None:
        flag = bool(enabled)
        if flag:
            self._enforce_unified_autoplay_preset()
        self.apply(
            {
                "enabled": flag,
                "phase": "armed" if flag else "off",
                "message": (
                    "自动出牌已开启（持续连打）· 等待本人回合（F9 急停）"
                    if flag
                    else "已手动关闭自动出牌"
                ),
            }
        )

    @Slot()
    def emergency_stop(self) -> None:
        self.apply(
            {
                "enabled": False,
                "phase": "paused",
                "pauses": int(self._snapshot.get("pauses", 0)) + 1,
                "last_pause_reason": "hotkey_stop",
                "message": "已按 F9 急停自动出牌",
            }
        )

    @Slot(str)
    def set_double_mode(self, mode: str) -> None:
        if mode in {"always_no_double", "selective_2x_dry_run", "selective_2x", "manual"}:
            self.apply({"double_mode": mode, "auto_no_double": mode != "manual"})

    @Slot(bool)
    def set_auto_no_double(self, enabled: bool) -> None:
        flag = bool(enabled)
        self.apply(
            {
                "auto_no_double": flag,
                "double_mode": "always_no_double" if flag else "manual",
            }
        )

    @Slot(str, int)
    def set_continue_mode(self, mode: str, game_limit: int = 0) -> None:
        if mode in {"single", "count", "continuous"}:
            self.apply({"continue_mode": mode, "game_limit": max(0, int(game_limit))})

    @Slot(str)
    def set_team_settlement_role(self, role: str) -> None:
        if role in {"auto", "captain", "teammate"}:
            self.apply({"team_settlement_role": role})


class PreviewRematchProxy(QObject):
    """Interactive QML-compatible Rematch session proxy for Settings/Assistant headers."""

    changed = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._snapshot: dict[str, Any] = {
            "enabled": False,
            "mode": "count",
            "limit": 5,
            "reserved": 0,
            "confirmed": 0,
            "room": "经典玩法 · 初级场",
            "room_confirmed": True,
            "message": "连续对局未开启",
        }

    def _get_snapshot(self) -> dict[str, Any]:
        return dict(self._snapshot)

    snapshot = Property("QVariantMap", _get_snapshot, notify=changed)

    def apply(self, patch: dict[str, Any]) -> None:
        updated = dict(self._snapshot)
        updated.update(patch)
        if updated != self._snapshot:
            self._snapshot = updated
            self.changed.emit()

    @Slot(str, int, bool)
    def arm(self, mode: str = "count", limit: int = 5, confirmed: bool = True) -> None:
        if confirmed:
            self.apply(
                {
                    "enabled": True,
                    "mode": mode,
                    "limit": max(1, int(limit)),
                    "message": "经典场已确认 · 结算后自动再来一局",
                }
            )

    @Slot()
    def stop(self) -> None:
        self.apply({"enabled": False, "reserved": 0, "message": "已停止自动续局"})

    @Slot()
    def refresh_room(self) -> None:
        self.apply({"room": "经典玩法 · 初级场（预览模拟）", "room_confirmed": True})


# ---------------------------------------------------------------------------
# Card code helpers & full-lifecycle 12-step storyboard builder
# ---------------------------------------------------------------------------


def _c(suit: int, rank: int, copy: int = 0) -> int:
    """Build Guance 16-bit entity card code: suit 1=S,2=H,3=C,4=D; rank 1=A..13=K."""
    return (0x100 if copy else 0) | (suit << 4) | rank


BJ1, BJ2 = 0x0E, 0x10E
RJ1, RJ2 = 0x0F, 0x10F


@dataclass(frozen=True)
class PreviewStep:
    title: str
    subtitle: str
    status: dict[str, Any]
    table: dict[str, Any] | None
    observation: dict[str, Any] | None
    advice: dict[str, Any] | None
    autoplay: dict[str, Any]
    rematch: dict[str, Any] | None = None
    log_entry: dict[str, Any] | None = None
    record_settled_match: bool = False


def _make_table_and_obs(
    *,
    session_id: str = "preview-session",
    game_id: str = "game-0009",
    state_version: int,
    phase: str = "active",
    level: int = 2,
    my_seat: int = 0,
    current_seat: int = 0,
    first_seat: int = 0,
    hand: list[int],
    remaining: list[int],
    history: list[dict[str, Any]],
    free_lead: bool,
    trick: int,
    lead_action: dict[str, Any] | None = None,
    exchange_status: str = "none",
    finish_ranks: list[int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    played_public: list[int] = []
    for item in history:
        if item.get("kind") == "play":
            played_public.extend(int(x) for x in item.get("cards", ()))
    counter = count_visible_cards(hand, played_public, level=level)
    unseen = sum(int(row["remaining"]) for row in counter)
    ranks = finish_ranks if finish_ranks is not None else [-1, -1, -1, -1]
    table = {
        "session_id": session_id,
        "game_id": game_id,
        "state_version": state_version,
        "captured_at": time.time(),
        "phase": phase,
        "exchange_status": exchange_status,
        "level": level,
        "my_seat": my_seat,
        "first_seat": first_seat,
        "current_seat": current_seat,
        "hand": sorted(hand),
        "remaining": list(remaining),
        "history": deepcopy(history),
        "lead_action": deepcopy(lead_action),
        "finish_ranks_by_seat": list(ranks),
        "free_lead": free_lead,
        "trick": trick,
        "seat_confirmed": True,
        "seat_confirmation_source": "deal_payload",
        "recommendation_eligible": phase == "active" and current_seat == my_seat,
        "card_counter": counter,
        "counter_unseen_total": unseen,
        "counter_public_remaining_total": unseen,
        "multiplier_evidence": {
            "reported_seat_snapshot": [2, 1, 2, 1],
            "reported_values": [2],
            "reported_flag": 1,
        },
    }
    obs = {
        "session_id": session_id,
        "game_id": game_id,
        "state_version": state_version,
        "level": level,
        "my_seat": my_seat,
        "current_seat": current_seat,
        "first_seat": first_seat,
        "trick": trick,
        "free_lead": free_lead,
        "lead_action": deepcopy(lead_action),
        "hand": sorted(hand),
        "remaining": list(remaining),
        "history": deepcopy(history),
    }
    return table, obs


def _base_ready_metadata() -> dict[str, Any]:
    return {
        "status": "loaded",
        "provider": "danks_v3",
        "backend": "torch",
        "runtime": "torch",
        "model_version": "top10_selector_v12_calibrated_tactics1-phase2-v3-s1-u000331",
        "score_kind": "danks_v3_selector_logit",
        "classification": "experimental",
        "requested_device": "cpu",
        "actual_device": "cpu",
        "device_reason": "FORCED_CPU",
        "device_evidence": "danks.v3.cpu.native",
        "fingerprint": "50c1a57c309c29ad7d511b59a17783edd64973b31abe8b6118eb6c9c5880e806",
        "experimental": True,
        "production_ready": False,
        "strength_claim": False,
        "public_self_supported": True,
        "capabilities": {"recommend": True, "top_n": True, "public_plus_self": True},
    }


def build_storyboard_steps() -> list[PreviewStep]:
    """Construct a cohesive 12-step full-game & edge-state UI storyboard."""
    meta = _base_ready_metadata()

    # 27-card powerhouse opening at Level 2 (wilds = H2: 0x22, 0x122):
    # - 2 wildcards: H2 (0x22), H2_copy (0x122)
    # - 1-wild StraightFlush core: S4(0x14), S5(0x15), S6(0x16), S8(0x18) + H2(0x22)
    # - Natural 5-Bomb of 7s: S7(0x17), S7(0x117), H7(0x27), C7(0x37), D7(0x47)
    # - Natural Full House 999+33: S9(0x19), H9(0x29), C9(0x39), C3(0x33), D3(0x43)
    # - Straight 10..A: CT(0x3A), DJ(0x4B), CQ(0x3C), DK(0x4D), CA(0x31)
    # - High control cards: C2(0x32), D2(0x42), HA(0x21), SA(0x11), BJ1(0x0E), RJ1(0x0F)
    full_27 = [
        0x33, 0x43,                         # 33 (2)
        0x14, 0x15, 0x16, 0x18,             # S4 S5 S6 S8 (4)
        0x17, 0x117, 0x27, 0x37, 0x47,      # 77777 5-bomb (5)
        0x19, 0x29, 0x39,                   # 999 (3)
        0x3A, 0x4B, 0x3C, 0x4D, 0x31,       # T J Q K A (5)
        0x21, 0x11,                         # HA SA (2)
        0x32, 0x42,                         # C2 D2 (2)
        0x22, 0x122,                        # H2 x2 wildcards (2)
        BJ1, RJ1,                           # BJ RJ (2) -> total = 27!
    ]
    assert len(full_27) == 27

    # Step 3: Deal & 2x double
    t_deal, o_deal = _make_table_and_obs(
        state_version=1,
        level=2,
        my_seat=0,
        current_seat=1,
        first_seat=1,
        hand=full_27,
        remaining=[27, 27, 27, 27],
        history=[],
        free_lead=True,
        trick=0,
    )

    # Step 4: Free Lead (my turn with 27 cards)
    t_lead, o_lead = _make_table_and_obs(
        state_version=2,
        level=2,
        my_seat=0,
        current_seat=0,
        first_seat=0,
        hand=full_27,
        remaining=[27, 27, 27, 27],
        history=[],
        free_lead=True,
        trick=1,
    )
    adv_lead = {
        "session_id": "preview-session",
        "game_id": "game-0009",
        "state_version": 2,
        "status": "ready",
        "provider": "danks_v3",
        "score_kind": "danks_v3_selector_logit",
        "elapsed_ms": 24.6,
        "candidates": [
            {"kind": "full", "cards": [0x19, 0x29, 0x39, 0x33, 0x43], "score": 4.62},
            {"kind": "straight", "cards": [0x3A, 0x4B, 0x3C, 0x4D, 0x31], "score": 3.85},
            {"kind": "pair", "cards": [0x33, 0x43], "score": 2.41},
            {"kind": "sflush", "cards": [0x14, 0x15, 0x16, 0x22, 0x18], "claim": ["7"], "score": 1.18},
            {"kind": "bomb", "cards": [0x17, 0x117, 0x27, 0x37, 0x47], "score": 0.35},
        ],
    }

    # Step 6: Others playing after our Full House 999+33 (my hand = 22 cards)
    hand_22 = [c for c in full_27 if c not in {0x19, 0x29, 0x39, 0x33, 0x43}]
    hist_rot = [
        {"index": 1, "player": 0, "kind": "play", "cards": [0x19, 0x29, 0x39, 0x33, 0x43], "combo_type": "full", "next_player": 3, "trick": 1},
        {"index": 2, "player": 3, "kind": "pass", "cards": [], "next_player": 2, "trick": 1},
        {"index": 3, "player": 2, "kind": "play", "cards": [0x1D, 0x2D, 0x3D, 0x36, 0x46], "combo_type": "full", "next_player": 1, "trick": 1},
        {"index": 4, "player": 1, "kind": "play", "cards": [0x28, 0x38, 0x48, 0x118], "combo_type": "bomb", "next_player": 0, "trick": 1},
    ]
    t_rot, o_rot = _make_table_and_obs(
        state_version=5,
        level=2,
        my_seat=0,
        current_seat=3,
        first_seat=0,
        hand=hand_22,
        remaining=[22, 18, 16, 20],
        history=hist_rot[:-1],
        free_lead=False,
        trick=1,
        lead_action=hist_rot[2],
    )

    # Step 7: Follow vs Opponent 4-Bomb 8888 (opponent seat 3 at 2 cards = low-card alarm!)
    # Trim our hand to 15 cards (already played T..A straight + AA pair)
    hand_15 = [c for c in hand_22 if c not in {0x3A, 0x4B, 0x3C, 0x4D, 0x31, 0x21, 0x11}]
    hist_follow = [
        *hist_rot,
        {"index": 5, "player": 0, "kind": "pass", "cards": [], "next_player": 3, "trick": 1},
        {"index": 6, "player": 1, "kind": "play", "cards": [0x24, 0x34, 0x44, 0x114], "combo_type": "bomb", "next_player": 0, "trick": 3},
    ]
    lead_bomb = hist_follow[-1]
    t_follow, o_follow = _make_table_and_obs(
        state_version=12,
        level=2,
        my_seat=0,
        current_seat=0,
        first_seat=1,
        hand=hand_15,
        remaining=[15, 2, 6, 11],  # Seat 1 (left opponent) has 2 cards -> danger badge!
        history=hist_follow,
        free_lead=False,
        trick=3,
        lead_action=lead_bomb,
    )
    adv_follow = {
        "session_id": "preview-session",
        "game_id": "game-0009",
        "state_version": 12,
        "status": "ready",
        "provider": "danks_v3",
        "score_kind": "danks_v3_selector_logit",
        "elapsed_ms": 19.2,
        "candidates": [
            {"kind": "sflush", "cards": [0x14, 0x15, 0x16, 0x22, 0x18], "claim": ["7"], "score": 5.48},
            {"kind": "bomb", "cards": [0x17, 0x117, 0x27, 0x37, 0x47], "score": 4.12},
            {"kind": "bomb", "cards": [0x32, 0x42, 0x22, 0x122], "claim": ["2", "2"], "score": 1.95},
            {"kind": "pass", "cards": [], "score": -2.80},
        ],
    }

    # Step 8: Endgame 1-step finish (5 cards left = 77777, partner already finished 1st!)
    hand_5 = [0x17, 0x117, 0x27, 0x37, 0x47]
    hist_end = [
        *hist_follow,
        {"index": 7, "player": 0, "kind": "play", "cards": [0x14, 0x15, 0x16, 0x22, 0x18], "combo_type": "sflush", "next_player": 3, "trick": 3},
        {"index": 8, "player": 3, "kind": "pass", "cards": [], "next_player": 2, "trick": 3},
        {"index": 9, "player": 2, "kind": "pass", "cards": [], "next_player": 1, "trick": 3},
        {"index": 10, "player": 1, "kind": "pass", "cards": [], "next_player": 0, "trick": 3},
    ]
    t_end, o_end = _make_table_and_obs(
        state_version=22,
        level=2,
        my_seat=0,
        current_seat=0,
        first_seat=0,
        hand=hand_5,
        remaining=[5, 1, 0, 7],  # Partner (seat 2) = 0 cards (1st place!), opponent = 1 card!
        history=hist_end,
        free_lead=True,
        trick=6,
        finish_ranks=[-1, -1, 1, -1],
    )
    adv_end = {
        "session_id": "preview-session",
        "game_id": "game-0009",
        "state_version": 22,
        "status": "ready",
        "provider": "danks_v3",
        "score_kind": "danks_v3_selector_logit",
        "elapsed_ms": 11.4,
        "candidates": [
            {"kind": "bomb", "cards": [0x17, 0x117, 0x27, 0x37, 0x47], "score": 9.84},
            {"kind": "triple", "cards": [0x17, 0x117, 0x27], "score": -1.45},
            {"kind": "pair", "cards": [0x17, 0x117], "score": -2.10},
        ],
    }

    # Step 9: Tribute / Exchange pause state
    t_trib, o_trib = _make_table_and_obs(
        game_id="game-0010",
        state_version=1,
        level=5,
        my_seat=0,
        current_seat=0,
        first_seat=3,
        hand=full_27,
        remaining=[27, 27, 27, 27],
        history=[],
        free_lead=True,
        trick=0,
        exchange_status="pending",
    )

    # Step 11: Settled double-up victory (Partner 1st + Self 2nd -> +3 levels!)
    t_settle, o_settle = _make_table_and_obs(
        state_version=24,
        phase="settled",
        level=2,
        my_seat=0,
        current_seat=-1,
        first_seat=0,
        hand=[],
        remaining=[0, 1, 0, 4],
        history=[
            *hist_end,
            {"index": 11, "player": 0, "kind": "play", "cards": [0x17, 0x117, 0x27, 0x37, 0x47], "combo_type": "bomb", "next_player": 3, "trick": 6},
        ],
        free_lead=False,
        trick=6,
        finish_ranks=[2, 3, 1, 4],  # Partner 1st (Gold), Self 2nd (Silver), Left 3rd (Bronze), Right 4th!
    )

    return [
        PreviewStep(
            title="01 · 待机预检 (Idle)",
            subtitle="尚未启动采集；模型包、证书信任与历史战绩已就绪",
            status={
                "demo": False, "phase": "idle", "running": False, "connected": False,
                "certificate_state": "trusted", "certificate_summary": "本机证书已受信任，可以直接开始使用。",
                "model_state": "ready", "model_summary": "danks-v3-phase2-v3-s1-u000331 · CPU Native 就绪",
                "model_metadata": meta, "network_mode": "自动检测",
            },
            table={},
            observation={},
            advice=None,
            autoplay={"enabled": False, "running": False, "phase": "off", "message": "自动出牌未开启（按 F9 随时急停）"},
            log_entry={"level": "INFO", "code": "PREVIEW_IDLE", "message": "已载入待机预检场景。"},
        ),
        PreviewStep(
            title="02 · 模型与环境启动中 (Loading)",
            subtitle="点击开始后正在初始化本地代理与 DanKS V3 Native 引擎",
            status={
                "demo": False, "phase": "starting", "running": True, "connected": False,
                "certificate_state": "trusted", "model_state": "loading",
                "model_summary": "正在加载 danks-v3-phase2-v3-s1-u000331 并校验 B1 原生核…",
                "model_metadata": {**meta, "status": "loading"},
                "network_mode": "本地代理启动中",
            },
            table={},
            observation={},
            advice=None,
            autoplay={"enabled": False, "running": True, "phase": "off", "message": "等待模型与牌桌就绪"},
            log_entry={"level": "INFO", "code": "MODEL_LOADING", "message": "正在校验 danks_cover / danks_actor_core SHA-256…"},
        ),
        PreviewStep(
            title="03 · 已连接牌桌等待发牌 (Waiting)",
            subtitle="助手与自动出牌已挂载（强牌 2× 模式），等待新一局发牌",
            status={
                "demo": False, "phase": "waiting", "running": True, "connected": True,
                "certificate_state": "trusted", "model_state": "ready",
                "model_summary": "danks_v3 · NewRet-v2 (danks.v3.cpu.native)",
                "model_metadata": meta, "network_mode": "本机采集已连接",
            },
            table={},
            observation={},
            advice=None,
            autoplay={
                "enabled": True, "running": True, "phase": "armed",
                "double_mode": "selective_2x", "continue_mode": "continuous",
                "games_completed": 8,
                "message": "自动出牌已开启（持续连打 · 已完 8 局）· 等待发牌（F9 急停）",
            },
        ),
        PreviewStep(
            title="04 · 27张发牌 + 开局强牌2×加倍 (Deal & 2×)",
            subtitle="级牌打 2（双红桃 2 逢人配 + 1-wild 同花顺 + 天然五张炸），触发 2× 加倍",
            status={
                "demo": False, "phase": "ready", "running": True, "connected": True,
                "model_state": "ready", "model_metadata": meta, "network_mode": "对局进行中",
            },
            table=t_deal,
            observation=o_deal,
            advice=None,
            autoplay={
                "enabled": True, "running": True, "phase": "armed",
                "double_mode": "selective_2x", "doubles": 3, "no_doubles": 5,
                "last_double_decision": "double_2x", "last_opening_strength": 8.15,
                "games_completed": 8,
                "message": "开局强牌已点「加倍×2」（牌力 8.15 ≥ 7.30）· 等待其他玩家行动",
            },
            log_entry={"level": "INFO", "code": "AUTOPLAY_DOUBLE_2X", "message": "开局牌力 8.15 ≥ 7.30，四重防超级加倍核验通过，已点击加倍x2。"},
        ),
        PreviewStep(
            title="05 · 我方首出 · Top-5 推荐与选牌联动 (Free Lead)",
            subtitle="点击候选 1~5 可直接测试手牌区抬起高亮；逢人配同花顺与天然五张炸均被完整保护",
            status={
                "demo": False, "phase": "ready", "running": True, "connected": True,
                "model_state": "ready", "model_metadata": meta,
            },
            table=t_lead,
            observation=o_lead,
            advice=adv_lead,
            autoplay={
                "enabled": True, "running": True, "phase": "waiting_frame",
                "doubles": 3, "no_doubles": 5, "plays": 24, "passes": 11,
                "games_completed": 8,
                "message": "准备执行：三带二 99933（核对 27 张手牌槽位…）",
            },
        ),
        PreviewStep(
            title="06 · 自动出牌选牌提交中 (Submitting)",
            subtitle="模拟鼠标完成选牌并点击「出牌」后等待落牌协议确认态",
            status={
                "demo": False, "phase": "ready", "running": True, "connected": True,
                "model_state": "ready", "model_metadata": meta,
            },
            table=t_lead,
            observation=o_lead,
            advice=adv_lead,
            autoplay={
                "enabled": True, "running": True, "phase": "awaiting_ack",
                "doubles": 3, "no_doubles": 5, "plays": 25, "passes": 11,
                "games_completed": 8,
                "message": "本回合已提交「三带二 99933」，等待牌桌落牌确认…",
            },
        ),
        PreviewStep(
            title="07 · 四家轮流出牌与记牌器扣减 (Table Rotation)",
            subtitle="我方出三带二 → 下家过牌 → 对家接 KKK66 → 等待上家行动",
            status={
                "demo": False, "phase": "ready", "running": True, "connected": True,
                "model_state": "ready", "model_metadata": meta,
            },
            table=t_rot,
            observation=o_rot,
            advice=None,
            autoplay={
                "enabled": True, "running": True, "phase": "armed",
                "doubles": 3, "no_doubles": 5, "plays": 25, "passes": 11,
                "games_completed": 8,
                "message": "自动出牌已开启（持续连打 · 已完 8 局）· 等待本人回合（F9 急停）",
            },
        ),
        PreviewStep(
            title="08 · 跟牌反炸 · 逢人配同花顺压四炸 + 低牌红警 (Wild-SF)",
            subtitle="上家余 2 张红警且出四张炸 4444！NewRet-v2 首推「♠456♥28 同花顺（配牌作♠7）」精准拦截",
            status={
                "demo": False, "phase": "ready", "running": True, "connected": True,
                "model_state": "ready", "model_metadata": meta,
            },
            table=t_follow,
            observation=o_follow,
            advice=adv_follow,
            autoplay={
                "enabled": True, "running": True, "phase": "waiting_frame",
                "doubles": 3, "no_doubles": 5, "plays": 28, "passes": 13,
                "games_completed": 8,
                "message": "准备执行：同花顺 4 5 6 红桃2 8（拦截对手 2 张警报！）",
            },
        ),
        PreviewStep(
            title="09 · 残局一步收尾 + 对家头游金牌 (Endgame Finish)",
            subtitle="对家已走完获「头游」金牌，我方剩最后 5 张天然炸弹 77777 一步清手双上",
            status={
                "demo": False, "phase": "ready", "running": True, "connected": True,
                "model_state": "ready", "model_metadata": meta,
            },
            table=t_end,
            observation=o_end,
            advice=adv_end,
            autoplay={
                "enabled": True, "running": True, "phase": "waiting_frame",
                "doubles": 3, "no_doubles": 5, "plays": 31, "passes": 14,
                "games_completed": 8,
                "message": "准备执行：五张炸 77777（一步走完 · 双上！）",
            },
        ),
        PreviewStep(
            title="10 · 特殊态：进贡/还贡人工接管 (Tribute Pause)",
            subtitle="检验琥珀色暂停提示条、进还贡标签与人工接管恢复样式",
            status={
                "demo": False, "phase": "ready", "running": True, "connected": True,
                "model_state": "ready", "model_metadata": meta,
            },
            table=t_trib,
            observation=o_trib,
            advice=None,
            autoplay={
                "enabled": False, "running": True, "phase": "paused",
                "pauses": 1, "last_pause_reason": "exchange_pending",
                "games_completed": 8,
                "message": "检测到进贡/还贡阶段，已暂停自动出牌，请人工完成进还贡",
            },
            log_entry={"level": "WARN", "code": "AUTOPLAY_PAUSE_TRIBUTE", "message": "进还贡阶段自动暂停，等待人工接管。"},
        ),
        PreviewStep(
            title="11 · 特殊态：异常/报错告警横幅 (Error & Alert)",
            subtitle="检验红色错误卡片、模型输入歧义提示与选牌复核失败告警对比度",
            status={
                "demo": False, "phase": "error", "running": False, "connected": False,
                "error_code": "MODEL_INPUT_AMBIGUOUS",
                "error_message": "当前牌面含多义逢人配出牌声明且未经确认，已安全拒绝推测推荐。",
                "model_state": "ready", "model_metadata": meta,
            },
            table=t_follow,
            observation=o_follow,
            advice=None,
            autoplay={
                "enabled": False, "running": False, "phase": "paused",
                "pauses": 2, "last_pause_reason": "selection_failed",
                "games_completed": 8,
                "message": "选牌复核未通过（疑似遮挡或弹窗），已安全暂停请人工出牌",
            },
            log_entry={"level": "ERROR", "code": "MODEL_INPUT_AMBIGUOUS", "message": "安全护栏触发：拒绝未确认的多义牌型声明。"},
        ),
        PreviewStep(
            title="12 · 本局结算 · 双上头游二游 + 自动换桌 (Settled)",
            subtitle="四家头游/二游/三游/末游徽章同屏展示，战绩页实时入账 2× 双上记录并等待「换桌」",
            status={
                "demo": False, "phase": "settled", "running": True, "connected": True,
                "title": "本局已结算 · 我方双上（+3 级）",
                "detail": "对家头游、本人二游（2× 加倍生效），正在等待下一局。",
                "tone": "ok",
                "model_state": "ready", "model_metadata": meta,
            },
            table=t_settle,
            observation={},
            advice=None,
            autoplay={
                "enabled": True, "running": True, "phase": "waiting_settlement",
                "doubles": 3, "no_doubles": 5, "plays": 32, "passes": 14, "rematches": 8,
                "games_completed": 9,
                "message": "本局已结束（持续连打 · 已完 9 局）· 等待「换桌」按钮",
            },
            rematch={
                "enabled": False, "confirmed": 8, "reserved": 0,
                "room": "经典玩法 · 初级场", "message": "由自动出牌持续连打接管换桌",
            },
            log_entry={"level": "INFO", "code": "GAME_SETTLED", "message": "game-0009 结算完成：双上（2× 加倍），战绩已更新。"},
            record_settled_match=True,
        ),
    ]


# ---------------------------------------------------------------------------
# Rich mock WinStats, Catalog, and HandCases seeding (isolated temp SQLite)
# ---------------------------------------------------------------------------


def seed_preview_win_stats(store: SqliteWinStatsStore) -> str:
    model_id = "danks-v3-phase2-v3-s1-u000331"
    model_ver = "phase2-v3-s1-u000331"
    store.register_session("hist-session")
    store.register_session("preview-session")

    sample_rows = [
        # (sess, gid, lvl, won, delta, tier, my_r, part_r, auto, dbl, dbl_mode, dbl_dec, strength)
        ("hist-session", "game-0001", 2, True, 3, "double_win", 1, 2, True, 2, "selective_2x", "double_2x", 8.40),
        ("hist-session", "game-0002", 5, True, 2, "single_win", 1, 3, True, 0, "selective_2x", "no_double", 5.80),
        ("hist-session", "game-0003", 7, False, -1, "narrow_loss", 2, 4, False, 0, "manual", "", None),
        ("hist-session", "game-0004", 7, True, 3, "double_win", 2, 1, True, 2, "selective_2x", "double_2x", 7.65),
        ("hist-session", "game-0005", 10, True, 1, "narrow_win", 1, 4, False, 0, "always_no_double", "no_double", 6.10),
        ("hist-session", "game-0006", 11, False, -3, "double_loss", 3, 4, True, 0, "selective_2x", "no_double", 4.90),
        ("preview-session", "game-0007", 2, True, 3, "double_win", 1, 2, True, 2, "selective_2x", "double_2x", 7.95),
        ("preview-session", "game-0008", 5, True, 2, "single_win", 2, 1, True, 0, "selective_2x_dry_run", "dry_run_would_double", 7.55),
    ]
    for idx, (sess, gid, lvl, won, delta, tier, mr, pr, auto, dbl, dmode, ddec, strength) in enumerate(sample_rows, 1):
        ts = f"2026-12-04T16:{10 + idx * 4:02d}:00+08:00"
        store.record(
            MatchRecord(
                session_id=sess,
                game_id=gid,
                recorded_at=ts,
                model_id=model_id,
                model_version=model_ver,
                level=lvl,
                won=won,
                grade_delta=delta,
                tier=tier,  # type: ignore[arg-type]
                my_rank=mr,
                partner_rank=pr,
                autoplay_used=auto,
            ),
            started_at=ts,
            my_seat=0,
            room_tag="primary",
            autoplay_plays=28 if auto else 0,
            autoplay_passes=12 if auto else 0,
            autoplay_no_double=1 if (auto and dbl == 0) else 0,
            autoplay_double=1 if dbl > 0 else 0,
            double_mode=dmode,
            double_decision=ddec,
            double_reason="strength_ge_threshold" if ddec in {"double_2x", "dry_run_would_double"} else "below_threshold",
            opening_strength=strength,
            autoplay_pauses=1 if idx == 6 else 0,
        )

    combos = [
        ("single", 34, 18.5), ("pair", 26, 21.0), ("full", 18, 26.4),
        ("sflush", 9, 23.1), ("bomb", 12, 20.8), ("straight", 11, 29.2),
    ]
    turn_id = 1
    for kind, cnt, ms in combos:
        for j in range(cnt):
            store.record_turn_telemetry(
                session_id="preview-session",
                game_id="game-0008",
                state_version=turn_id,
                trick=(turn_id % 8) + 1,
                is_free_lead=(j % 4 == 0),
                hand_size=max(2, 27 - (j % 22)),
                model_id=model_id,
                advice_status="ready",
                top1_kind=kind,
                top1_score=3.2,
                elapsed_ms=ms + (j % 5) * 4.2,
                autoplay_action="play",
                autoplay_pause_reason="exchange_pending" if (kind == "single" and j == 0) else (
                    "selection_failed" if (kind == "pair" and j == 0) else ""
                ),
            )
            turn_id += 1
    return model_id


def populate_static_vm_collections(vm: GuanceViewModel, model_id: str) -> None:
    vm.set_catalog(
        entries=[
            {
                "model_id": model_id,
                "directory": "danks-v3-phase2-v3-s1-u000331",
                "provider": "danks_v3",
                "backend": "torch",
                "runtime_contract": "danks.declared-facts.v1",
                "classification": "experimental",
                "experimental": True,
                "production_ready": False,
                "strength_claim": False,
                "artifact_sha256": "50c1a57c309c29ad7d511b59a17783edd64973b31abe8b6118eb6c9c5880e806",
            },
            {
                "model_id": "danks-v3-top10-selector",
                "directory": "danks-v3-top10-v1",
                "provider": "danks_v3",
                "backend": "torch",
                "runtime_contract": "danks.declared-facts.v1",
                "classification": "experimental",
                "experimental": True,
                "production_ready": False,
                "strength_claim": False,
                "artifact_sha256": "91356edfd46ccfd54d03d5ce8bf181d3b31326d5650897a5a3d0c29e1bcedb08",
            },
        ],
        problems=[],
        active_model_id=model_id,
        active_model_summary=f"{model_id} · NewRet-v2 (B1 Native)",
        catalog_directory=str((ROOT / "data/models/catalog").resolve()),
        latest_model_id=model_id,
    )
    case_id = "case-20261204-wild-sf"
    if hasattr(vm, "apply_storage_summary"):
        vm.apply_storage_summary({
            "available": True,
            "busy": False,
            "total_bytes": 684_720_128,
            "total_text": "653.0 MB",
            "protected_bytes": 46_137_344,
            "protected_text": "44.0 MB",
            "kept_models_bytes": 171_966_464,
            "kept_models_text": "164.0 MB",
            "kept_models": [model_id, "danks-v5-p3-2-dual-shared-blade"],
            "kept_models_label": "保留 2 套（当前 + 备用）",
            "reclaimable_temp_bytes": 218_103_808,
            "reclaimable_temp_text": "208.0 MB",
            "reclaimable_models_bytes": 248_512_512,
            "reclaimable_models_text": "237.0 MB",
            "reclaimable_total_bytes": 466_616_320,
            "reclaimable_total_text": "445.0 MB",
            "retired_models_count": 3,
            "feedback": "",
            "feedback_tone": "neutral",
        })
    vm.set_hand_cases(
        [
            {"id": case_id, "label": "2026-12-04 · 逢人配同花顺反炸案例 (game-0009)"},
            {"id": "case-20261204-open27", "label": "2026-12-04 · 27张双配开局 2× 案例 (game-0007)"},
        ],
        feedback="预览模式：已载入 2 个离线复盘案例样例",
        preferred=case_id,
    )
    vm.set_hand_summary(
        case_id,
        {
            "case_id": case_id,
            "game_id": "game-0009",
            "level": 2,
            "my_seat": 0,
            "hand_count": 15,
            "status": "verified",
            "note": "NewRet-v2 完整保留 ♠456♥28 同花顺并在上家 2 张警报时精准反压。",
        },
    )
    vm.set_autoplay_incident_directory(str((ROOT / "local_data/diagnostics/autoplay_incidents").resolve()))


# ---------------------------------------------------------------------------
# Real capture (frames.jsonl) loader -> PreviewStep timeline
# ---------------------------------------------------------------------------


def load_capture_steps(capture_target: Path, *, with_model: bool = False) -> list[PreviewStep]:
    from guance.application.trusted_replay import project_trusted_replay_facts
    from guance.bootstrap import _discover_dev_rules_source
    from guance.domain.session import SessionEngine
    from guance.infrastructure.capture.live_subset import NormalExchangeLiveSubsetProvider
    from guance.infrastructure.capture.offline_replay import iter_debug_frames
    from guance.infrastructure.protocol import live

    frames_path = capture_target / "frames.jsonl" if capture_target.is_dir() else capture_target
    if not frames_path.is_file():
        raise FileNotFoundError(f"Capture frames.jsonl not found: {frames_path}")

    rules_source = _discover_dev_rules_source(ROOT)
    prov = NormalExchangeLiveSubsetProvider(
        rules_source, allow_danks_opening=True, strongest_wild_declaration=True
    )
    sess_id = f"replay-{frames_path.parent.name}"
    prov.bind_runtime_session(sess_id)
    eng = SessionEngine(
        sess_id,
        aggregate_parser=live.parse_aggregate,
        accepted_host=live.GAME_HOST,
        event_adapter=prov.adapt_event,
        event_observer=prov.observe_applied,
        reset_observer=prov.reset_session,
        recover_paused_on_next_deal=True,
    )

    advisor = None
    if with_model:
        from guance.infrastructure.model.danks_v3.provider import DanksV3Advisor
        from guance.infrastructure.model.manifest import load_bundle

        bundle_dir = ROOT / "data/models/catalog/danks-v3-phase2-v3-s1-u000331"
        if bundle_dir.is_dir():
            advisor = DanksV3Advisor(load_bundle(bundle_dir), requested_device="cpu")
            advisor.load()

    meta = _base_ready_metadata()
    steps: list[PreviewStep] = []
    seen_versions: set[tuple[str, int]] = set()
    max_steps = 160

    try:
        for rep in iter_debug_frames(frames_path):
            if len(steps) >= max_steps:
                break
            latest_obs = None
            for upd in eng.feed(rep.frame):
                if getattr(upd, "observation", None) is not None:
                    latest_obs = upd.observation
            st = eng.state
            if st is None:
                prov.drain_decisions()
                continue
            ver_key = (st.game_id, st.state_version)
            if ver_key in seen_versions:
                prov.drain_decisions()
                continue
            seen_versions.add(ver_key)

            table = st.table_snapshot(sess_id, time.time())
            obs_dict: dict[str, Any] = {}
            advice_dict: dict[str, Any] | None = None
            is_my_turn = st.phase == "active" and st.my_seat in range(4) and st.current_seat == st.my_seat

            if st.phase == "active" and st.my_seat in range(4):
                obs_dict = {
                    "session_id": sess_id,
                    "game_id": st.game_id,
                    "state_version": st.state_version,
                    "level": st.level,
                    "my_seat": st.my_seat,
                    "current_seat": st.current_seat if st.current_seat is not None else -1,
                    "first_seat": st.first_seat if st.first_seat is not None else -1,
                    "trick": st.trick,
                    "free_lead": st.free_lead,
                    "lead_action": st.lead_action.to_dict() if st.lead_action is not None else None,
                    "hand": sorted(st.hand),
                    "remaining": list(st.remaining),
                    "history": [a.to_dict() for a in st.history],
                }

            if is_my_turn and st.hand:
                if advisor is not None and latest_obs is not None:
                    projected = project_trusted_replay_facts(latest_obs, prov)
                    if projected is not None:
                        view, facts = projected
                        try:
                            res = advisor.recommend(view, f"prev-{len(steps)}", declared_facts=facts)
                            advice_dict = {
                                "session_id": sess_id,
                                "game_id": st.game_id,
                                "state_version": st.state_version,
                                "status": "ready",
                                "provider": "danks_v3",
                                "score_kind": res.score_kind,
                                "elapsed_ms": res.elapsed_ms,
                                "candidates": [
                                    {"kind": c.kind, "cards": list(c.cards), "score": c.score}
                                    for c in res.candidates
                                ],
                            }
                        except Exception:
                            advice_dict = None
                if advice_dict is None:
                    # Instant lightweight visual fallback when running without PyTorch
                    sorted_h = sorted(st.hand)
                    cands: list[dict[str, Any]] = [
                        {"kind": "single", "cards": [sorted_h[0]], "score": 2.40},
                    ]
                    if len(sorted_h) >= 2 and (sorted_h[0] & 0x0F) == (sorted_h[1] & 0x0F):
                        cands.insert(0, {"kind": "pair", "cards": sorted_h[:2], "score": 3.65})
                    if not st.free_lead:
                        cands.append({"kind": "pass", "cards": [], "score": 0.15})
                    advice_dict = {
                        "session_id": sess_id,
                        "game_id": st.game_id,
                        "state_version": st.state_version,
                        "status": "ready",
                        "provider": "danks_v3",
                        "score_kind": "danks_v3_selector_logit",
                        "elapsed_ms": 0.0,
                        "candidates": cands,
                    }

            prov.drain_decisions()
            ui_phase = "settled" if st.phase in {"ended", "settled"} else "ready"
            tag = "我方回合" if is_my_turn else ("本局结算" if ui_phase == "settled" else f"座位{st.current_seat}行动")
            steps.append(
                PreviewStep(
                    title=f"{len(steps)+1:03d} · {st.game_id} v{st.state_version} ({tag})",
                    subtitle=f"真实抓包 {frames_path.parent.name} · 手牌 {len(st.hand)} 张 · 余牌 {list(st.remaining)}",
                    status={
                        "demo": False, "phase": ui_phase, "running": True, "connected": True,
                        "model_state": "ready", "model_metadata": meta,
                    },
                    table=table,
                    observation=obs_dict if ui_phase == "ready" else {},
                    advice=advice_dict,
                    autoplay={
                        "enabled": True, "running": True,
                        "phase": "waiting_frame" if is_my_turn else ("waiting_settlement" if ui_phase == "settled" else "armed"),
                        "message": "真实抓包回放 · 我方回合" if is_my_turn else "真实抓包回放 · 观察牌桌流转",
                    },
                )
            )
    finally:
        if advisor is not None:
            advisor.close()

    return steps


# ---------------------------------------------------------------------------
# Controller + Hot-Reloader + Director Console UI
# ---------------------------------------------------------------------------


class PreviewHarness(QObject):
    """Owns GuanceViewModel, QQmlApplicationEngine, QML hot-reload, and timeline state."""

    statusTextChanged = Signal(str)

    def __init__(
        self,
        app: QApplication,
        *,
        with_model: bool = False,
        initial_capture: Path | None = None,
    ) -> None:
        super().__init__()
        self.app = app
        self.with_model = with_model
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="guance_ui_preview_")
        self.win_store = SqliteWinStatsStore(Path(self._tmp_dir.name) / "preview_stats.db")
        try:
            self.model_id = seed_preview_win_stats(self.win_store)
        except Exception:
            self.win_store.close()
            self._tmp_dir.cleanup()
            raise
        self._settled_recorded = False

        self.vm = GuanceViewModel()
        self.autoplay_proxy = PreviewAutoPlayProxy(self.vm)
        self.rematch_proxy = PreviewRematchProxy(self.vm)
        self.vm.attach_autoplay(self.autoplay_proxy)
        populate_static_vm_collections(self.vm, self.model_id)
        self.vm.apply_win_stats(self.win_store.snapshot(current_model_id=self.model_id))
        self.vm.set_theme("dark")

        # Wire interactive Start/Stop/Demo signals inside QML so buttons feel alive!
        self.vm.startRequested.connect(lambda: self.jump_to(2))
        self.vm.stopRequested.connect(lambda: self.jump_to(0))
        self.vm.demoRequested.connect(self.vm.enable_demo)

        self.storyboard_steps = build_storyboard_steps()
        self.steps: list[PreviewStep] = list(self.storyboard_steps)
        self.current_index = 0

        self.engine = None
        self.root_window = None
        self._qml_warnings: list[str] = []
        self._load_qml_engine()

        # QML Hot-Reload file watcher
        self.watcher = QFileSystemWatcher(self)
        self._reload_debounce = QTimer(self)
        self._reload_debounce.setSingleShot(True)
        self._reload_debounce.setInterval(180)
        self._reload_debounce.timeout.connect(self.reload_qml)
        self.hot_reload_enabled = True
        self._arm_qml_watcher()
        self.watcher.fileChanged.connect(self._on_qml_file_changed)
        self.watcher.directoryChanged.connect(self._on_qml_dir_changed)

        # Playback timer
        self.play_timer = QTimer(self)
        self.play_timer.setInterval(1800)
        self.play_timer.timeout.connect(self.next_step)

        if initial_capture is not None:
            self.load_capture(initial_capture)
        else:
            self.jump_to(4)  # Default to full 27-card opening Free Lead hero view!

    def _arm_qml_watcher(self) -> None:
        if QML_DIR.is_dir():
            self.watcher.addPath(str(QML_DIR))
            for qml_file in QML_DIR.glob("*.qml"):
                self.watcher.addPath(str(qml_file))

    def _on_qml_file_changed(self, path: str) -> None:
        if Path(path).is_file():
            self.watcher.addPath(path)
        if self.hot_reload_enabled:
            self._reload_debounce.start()

    def _on_qml_dir_changed(self, _path: str) -> None:
        self._arm_qml_watcher()
        if self.hot_reload_enabled:
            self._reload_debounce.start()

    def _load_qml_engine(self) -> None:
        geom = None
        size_mode = "manual"
        was_floating = bool(self.vm.floatingVisible)
        if self.root_window is not None:
            geom = (
                int(self.root_window.x()),
                int(self.root_window.y()),
                int(self.root_window.width()),
                int(self.root_window.height()),
            )
            size_mode = str(self.root_window.property("mainSizeMode") or "manual")
            try:
                self.root_window.close()
                self.root_window.deleteLater()
            except Exception:
                pass
            self.root_window = None
        if self.engine is not None:
            try:
                self.engine.clearComponentCache()
                self.engine.deleteLater()
            except Exception:
                pass
            self.engine = None
        self.app.processEvents()

        self.engine = create_ui(self.app, self.vm, qml_root=QML_DIR)
        self.root_window = self.engine.rootObjects()[0]
        if geom is not None:
            self.root_window.setProperty("mainSizeMode", size_mode)
            self.root_window.setGeometry(*geom)
        else:
            self.root_window.setProperty("mainSizeMode", "manual")
            self.root_window.resize(560, 840)
        if was_floating:
            self.vm.set_floating(False)
            self.app.processEvents()
            self.vm.set_floating(True)
        else:
            self.root_window.show()
        self.app.processEvents()

    def reload_qml(self) -> None:
        t0 = time.perf_counter()
        try:
            self._load_qml_engine()
            dt = (time.perf_counter() - t0) * 1000.0
            self.statusTextChanged.emit(
                f"✅ QML 热重载成功 ({dt:.0f} ms · {time.strftime('%H:%M:%S')})"
            )
        except Exception as exc:
            self.statusTextChanged.emit(f"❌ QML 重载失败: {type(exc).__name__}: {exc}")

    def apply_size_preset(self, width: int, height: int, layout: str = "side") -> None:
        self.vm.set_floating(False)
        self.vm.set_split_layout(layout)
        if self.root_window is not None:
            self.root_window.setProperty("mainSizeMode", "manual")
            self.root_window.resize(width, height)
            self.root_window.show()
            self.root_window.raise_()
        self.app.processEvents()

    def toggle_floating(self) -> None:
        target = not bool(self.vm.floatingVisible)
        self.vm.set_floating(target)
        if not target and self.root_window is not None:
            self.root_window.show()
            self.root_window.raise_()
        self.app.processEvents()

    def use_storyboard(self) -> None:
        self.play_timer.stop()
        self.steps = list(self.storyboard_steps)
        self.jump_to(4)
        self.statusTextChanged.emit("已切换至：内置 12 步全流程高保真剧本")

    def load_capture(self, capture_path: Path) -> None:
        self.play_timer.stop()
        loaded = load_capture_steps(capture_path, with_model=self.with_model)
        if not loaded:
            self.statusTextChanged.emit(f"⚠️ 抓包未解析出有效对局帧: {capture_path.name}")
            return
        self.steps = loaded
        self.jump_to(0)
        self.statusTextChanged.emit(
            f"✅ 已载入真实抓包 {capture_path.name}（共 {len(loaded)} 步）"
        )

    def jump_to(self, index: int) -> None:
        if not self.steps:
            return
        index = max(0, min(len(self.steps) - 1, int(index)))
        self.current_index = index
        step = self.steps[index]

        # Clear terminal lock cleanly when jumping backward/forward across steps
        self.vm._terminal_game_key = None
        self.vm.apply_status(step.status)
        if step.table is not None:
            self.vm.apply_table_state(step.table)
        if step.observation is not None:
            self.vm.apply_observation(step.observation)
        if step.advice is not None:
            self.vm.apply_advice(step.advice)
        else:
            self.vm.clear_advice("当前步骤无出牌建议")
        self.autoplay_proxy.apply(step.autoplay)
        if step.rematch is not None:
            self.rematch_proxy.apply(step.rematch)
        if step.log_entry is not None:
            self.vm.append_log(step.log_entry)

        if step.record_settled_match and not self._settled_recorded:
            self._settled_recorded = True
            self.win_store.record(
                MatchRecord(
                    session_id="preview-session",
                    game_id="game-0009",
                    recorded_at="2026-12-04T17:20:00+08:00",
                    model_id=self.model_id,
                    model_version="phase2-v3-s1-u000331",
                    level=2,
                    won=True,
                    grade_delta=3,
                    tier="double_win",
                    my_rank=2,
                    partner_rank=1,
                    autoplay_used=True,
                ),
                started_at="2026-12-04T17:12:00+08:00",
                my_seat=0,
                room_tag="primary",
                autoplay_plays=32,
                autoplay_passes=14,
                autoplay_double=1,
                double_mode="selective_2x",
                double_decision="double_2x",
                double_reason="strength_ge_threshold",
                opening_strength=8.15,
            )
            self.vm.apply_win_stats(self.win_store.snapshot(current_model_id=self.model_id))

        self.app.processEvents()

    def next_step(self) -> None:
        if not self.steps:
            return
        nxt = (self.current_index + 1) % len(self.steps)
        self.jump_to(nxt)

    def prev_step(self) -> None:
        if not self.steps:
            return
        prv = (self.current_index - 1) % len(self.steps)
        self.jump_to(prv)

    def dump_screenshots(self, out_dir: Path) -> list[Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        plan = [
            ("01_idle_fit", 0, "assistant", (540, 380), "side"),
            ("02_capture_running", 1, "assistant", (540, 480), "side"),
            ("01_idle", 0, "assistant", (560, 840), "side"),
            ("04_deal_27_double2x", 3, "assistant", (560, 840), "side"),
            ("05_lead_27_top5", 4, "assistant", (560, 840), "side"),
            ("05_lead_27_narrow", 4, "assistant", (420, 640), "side"),
            ("05_lead_27_stacked", 4, "assistant", (960, 430), "stacked"),
            ("08_follow_wild_sf", 7, "assistant", (560, 840), "side"),
            ("10_tribute_pause", 9, "assistant", (560, 840), "side"),
            ("12_settled_medals", 11, "assistant", (560, 840), "side"),
            ("stats_page", 11, "stats", (560, 840), "side"),
            ("settings_page", 4, "settings", (560, 840), "side"),
            ("diagnostics_page", 4, "diagnostics", (560, 840), "side"),
        ]
        self.use_storyboard()
        for theme in ("dark", "light"):
            self.vm.set_theme(theme)
            for tag, step_idx, page_name, (w, h), layout in plan:
                self.apply_size_preset(w, h, layout)
                self.vm.navigate(page_name)
                self.jump_to(step_idx)
                if tag == "02_capture_running":
                    self.vm.apply_status({
                        "demo": False,
                        "phase": "waiting",
                        "running": True,
                        "connected": False,
                        "certificate_state": "trusted",
                        "model_state": "ready",
                    })
                    self.autoplay_proxy.apply({
                        "enabled": False,
                        "running": True,
                        "phase": "off",
                        "message": "仅开启记牌与推荐（自动出牌未开启）",
                    })
                for _ in range(10):
                    self.app.processEvents()
                    time.sleep(0.02)
                assert self.root_window is not None
                img = self.root_window.grabWindow()
                target = out_dir / f"{theme}_{tag}_{w}x{h}.png"
                if img.save(str(target)):
                    saved.append(target)
        self.vm.set_theme("dark")
        self.vm.navigate("assistant")
        self.apply_size_preset(560, 840, "side")
        self.jump_to(4)
        return saved

    def cleanup(self) -> None:
        self.play_timer.stop()
        try:
            self.win_store.close()
            self._tmp_dir.cleanup()
        except Exception:
            pass


class DirectorConsole(QWidget):
    """Detached lightweight controller window so Guance's main window stays 100% authentic."""

    def __init__(self, harness: PreviewHarness) -> None:
        super().__init__()
        self.harness = harness
        self.setWindowTitle("🎬 掼策 UI 全流程导演台 & QML 热重载")
        self.resize(430, 680)
        self.setStyleSheet(
            """
            QWidget { background: #111820; color: #E6EEF5; font-family: 'Microsoft YaHei UI'; font-size: 12px; }
            QFrame#card { background: #18222C; border: 1px solid #263544; border-radius: 8px; }
            QPushButton { background: #21303E; border: 1px solid #2F4356; border-radius: 6px; padding: 5px 10px; color: #E6EEF5; }
            QPushButton:hover { background: #2B3F52; }
            QPushButton#primary { background: #124E42; border-color: #2EE6B8; color: #2EE6B8; font-weight: 600; }
            QListWidget { background: #141D25; border: 1px solid #253441; border-radius: 6px; padding: 4px; }
            QListWidget::item { padding: 6px 8px; border-radius: 4px; }
            QListWidget::item:selected { background: #163B35; color: #2EE6B8; font-weight: 600; }
            QComboBox { background: #1C2731; border: 1px solid #2F4356; border-radius: 6px; padding: 4px 8px; }
            """
        )

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(12, 12, 12, 12)
        root_layout.setSpacing(10)

        # 1. Source switcher
        src_card = QFrame(objectName="card")
        src_lay = QVBoxLayout(src_card)
        src_row = QHBoxLayout()
        btn_story = QPushButton("📜 12步全流程剧本")
        btn_story.clicked.connect(self._switch_to_storyboard)
        btn_cap = QPushButton("📂 选择真实抓包回放…")
        btn_cap.clicked.connect(self._pick_capture)
        src_row.addWidget(btn_story)
        src_row.addWidget(btn_cap)
        src_lay.addLayout(src_row)
        self.step_subtitle = QLabel("")
        self.step_subtitle.setWordWrap(True)
        self.step_subtitle.setStyleSheet("color: #90A4B4; font-size: 11px;")
        src_lay.addWidget(self.step_subtitle)
        root_layout.addWidget(src_card)

        # 2. Playback & timeline controls
        play_card = QFrame(objectName="card")
        play_lay = QVBoxLayout(play_card)
        ctrl_row = QHBoxLayout()
        btn_prev = QPushButton("⏮ 上一步")
        btn_prev.clicked.connect(self._prev)
        self.btn_play = QPushButton("▶ 自动连播", objectName="primary")
        self.btn_play.clicked.connect(self._toggle_play)
        btn_next = QPushButton("下一步 ⏭")
        btn_next.clicked.connect(self._next)
        self.speed_box = QComboBox()
        for label, ms in (("0.5× 慢放", 3200), ("1.0× 标准", 1800), ("2.0× 快放", 900), ("3.0× 极速", 550)):
            self.speed_box.addItem(label, ms)
        self.speed_box.setCurrentIndex(1)
        self.speed_box.currentIndexChanged.connect(self._update_speed)
        ctrl_row.addWidget(btn_prev)
        ctrl_row.addWidget(self.btn_play)
        ctrl_row.addWidget(btn_next)
        ctrl_row.addWidget(self.speed_box)
        play_lay.addLayout(ctrl_row)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._on_slider)
        play_lay.addWidget(self.slider)
        root_layout.addWidget(play_card)

        # 3. Direct step jump list
        self.list_widget = QListWidget()
        self.list_widget.currentRowChanged.connect(self._on_row_selected)
        root_layout.addWidget(self.list_widget, stretch=1)

        # 4. Page, Theme, Window Size & Floating HUD controls
        style_card = QFrame(objectName="card")
        style_lay = QVBoxLayout(style_card)

        page_row = QHBoxLayout()
        for title, key in (("助手页", "assistant"), ("战绩页", "stats"), ("设置页", "settings"), ("诊断页", "diagnostics")):
            b = QPushButton(title)
            b.clicked.connect(lambda _=False, k=key: self.harness.vm.navigate(k))
            page_row.addWidget(b)
        style_lay.addLayout(page_row)

        theme_row = QHBoxLayout()
        for title, tkey in (("🌙 深色HUD", "dark"), ("☀️ 浅色桌面", "light"), ("🖥 系统", "system")):
            b = QPushButton(title)
            b.clicked.connect(lambda _=False, tk=tkey: self.harness.vm.set_theme(tk))
            theme_row.addWidget(b)
        btn_float = QPushButton("🪟 切换悬浮窗")
        btn_float.clicked.connect(self.harness.toggle_floating)
        theme_row.addWidget(btn_float)
        style_lay.addLayout(theme_row)

        size_row = QHBoxLayout()
        for title, w, h, lay in (
            ("侧边 560×840", 560, 840, "side"),
            ("窄窗 420×640", 420, 640, "side"),
            ("宽屏 760×780", 760, 780, "side"),
            ("底栏 960×430", 960, 430, "stacked"),
        ):
            b = QPushButton(title)
            b.clicked.connect(lambda _=False, bw=w, bh=h, bl=lay: self.harness.apply_size_preset(bw, bh, bl))
            size_row.addWidget(b)
        style_lay.addLayout(size_row)

        hot_row = QHBoxLayout()
        self.chk_hot = QCheckBox("保存 .qml 自动热重载")
        self.chk_hot.setChecked(True)
        self.chk_hot.toggled.connect(self._toggle_hot_reload)
        btn_reload = QPushButton("🔄 立即重载 QML")
        btn_reload.clicked.connect(self.harness.reload_qml)
        btn_shot = QPushButton("📸 导出全套截图")
        btn_shot.clicked.connect(self._export_shots)
        hot_row.addWidget(self.chk_hot)
        hot_row.addWidget(btn_reload)
        hot_row.addWidget(btn_shot)
        style_lay.addLayout(hot_row)

        self.status_label = QLabel("💡 修改 src/guance/presentation/qml/*.qml 保存即自动刷新界面")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #2EE6B8; font-size: 11px;")
        style_lay.addWidget(self.status_label)
        root_layout.addWidget(style_card)

        self.harness.statusTextChanged.connect(self.status_label.setText)
        self.harness.play_timer.timeout.connect(self._sync_selection_from_harness)
        self._rebuild_step_list()

    def _rebuild_step_list(self) -> None:
        self.list_widget.blockSignals(True)
        self.slider.blockSignals(True)
        self.list_widget.clear()
        for step in self.harness.steps:
            self.list_widget.addItem(step.title)
        self.slider.setRange(0, max(0, len(self.harness.steps) - 1))
        self.list_widget.setCurrentRow(self.harness.current_index)
        self.slider.setValue(self.harness.current_index)
        self.slider.blockSignals(False)
        self.list_widget.blockSignals(False)
        self._update_subtitle()

    def _update_subtitle(self) -> None:
        if self.harness.steps:
            st = self.harness.steps[self.harness.current_index]
            self.step_subtitle.setText(f"[{self.harness.current_index + 1}/{len(self.harness.steps)}] {st.subtitle}")

    def _sync_selection_from_harness(self) -> None:
        idx = self.harness.current_index
        self.list_widget.blockSignals(True)
        self.slider.blockSignals(True)
        self.list_widget.setCurrentRow(idx)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self.list_widget.blockSignals(False)
        self._update_subtitle()

    def _on_row_selected(self, row: int) -> None:
        if row >= 0:
            self.harness.jump_to(row)
            self._sync_selection_from_harness()

    def _on_slider(self, value: int) -> None:
        self.harness.jump_to(value)
        self._sync_selection_from_harness()

    def _prev(self) -> None:
        self.harness.prev_step()
        self._sync_selection_from_harness()

    def _next(self) -> None:
        self.harness.next_step()
        self._sync_selection_from_harness()

    def _toggle_play(self) -> None:
        if self.harness.play_timer.isActive():
            self.harness.play_timer.stop()
            self.btn_play.setText("▶ 自动连播")
        else:
            self.harness.play_timer.start()
            self.btn_play.setText("⏸ 暂停连播")

    def _update_speed(self) -> None:
        ms = int(self.speed_box.currentData() or 1800)
        self.harness.play_timer.setInterval(ms)

    def _toggle_hot_reload(self, checked: bool) -> None:
        self.harness.hot_reload_enabled = bool(checked)

    def _switch_to_storyboard(self) -> None:
        self.btn_play.setText("▶ 自动连播")
        self.harness.use_storyboard()
        self._rebuild_step_list()

    def _pick_capture(self) -> None:
        start_dir = ROOT / "local_data/debug/captures"
        if not start_dir.is_dir():
            start_dir = ROOT / "debug/captures"
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择真实抓包 frames.jsonl",
            str(start_dir if start_dir.is_dir() else ROOT),
            "Capture JSONL (frames.jsonl *.jsonl)",
        )
        if chosen:
            self.btn_play.setText("▶ 自动连播")
            self.harness.load_capture(Path(chosen))
            self._rebuild_step_list()

    def _export_shots(self) -> None:
        target = ROOT / "build" / "ui_preview_shots"
        saved = self.harness.dump_screenshots(target)
        self._rebuild_step_list()
        self.status_label.setText(f"📸 已导出 {len(saved)} 张暗/浅截图至 {target}")

    def closeEvent(self, event) -> None:  # noqa: N802
        self.harness.cleanup()
        QApplication.quit()
        super().closeEvent(event)


def main() -> int:
    parser = argparse.ArgumentParser(description="Guance full-flow UI previewer & QML hot-reloader")
    parser.add_argument("--capture", default="", help="Optional path to frames.jsonl or capture folder")
    parser.add_argument("--with-model", action="store_true", help="Run real DanKS V3 model during capture replay")
    parser.add_argument("--theme", choices=("dark", "light", "system"), default="dark")
    parser.add_argument("--step", type=int, default=4, help="Initial storyboard step index (0..11, default 4 = 27-card opening)")
    parser.add_argument("--dump-screenshots", default="", help="Headless export directory for dark/light PNG matrix")
    parser.add_argument("--exit-after", type=float, default=0.0, help="Auto-exit after N seconds (for smoke tests)")
    args = parser.parse_args()

    if args.dump_screenshots:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    configure_qt_cache_env()
    qInstallMessageHandler(lambda _k, _c, _m: None)
    app = QApplication.instance() or QApplication(sys.argv)
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        for font_name in ("msyh.ttc", "msyhbd.ttc", "seguisym.ttf", "seguiemj.ttf", "CascadiaMono.ttf", "consola.ttf"):
            fp = win_fonts / font_name
            if fp.is_file():
                QFontDatabase.addApplicationFont(str(fp))
    app.setApplicationName("掼策 UI 预览")
    app.setFont(QFont("Microsoft YaHei UI", 9))
    icon = ROOT / "app.ico"
    if icon.is_file():
        app.setWindowIcon(QIcon(str(icon)))

    cap_path = Path(args.capture).resolve() if args.capture else None
    harness = PreviewHarness(app, with_model=args.with_model, initial_capture=cap_path)
    harness.vm.set_theme(args.theme)

    if args.dump_screenshots:
        out_dir = Path(args.dump_screenshots).resolve()
        saved = harness.dump_screenshots(out_dir)
        print(f"DUMPED {len(saved)} screenshots -> {out_dir}")
        harness.cleanup()
        return 0 if saved else 1

    if cap_path is None:
        harness.jump_to(args.step)

    console = DirectorConsole(harness)
    # Position Director Console neatly to the right of Guance's main window
    if harness.root_window is not None:
        gx = max(80, int(harness.root_window.x()))
        gy = max(60, int(harness.root_window.y()))
        harness.root_window.setPosition(gx, gy)
        console.move(gx + int(harness.root_window.width()) + 16, gy)
    console.show()

    if args.exit_after > 0:
        QTimer.singleShot(int(args.exit_after * 1000), console.close)

    rc = int(app.exec())
    harness.cleanup()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
