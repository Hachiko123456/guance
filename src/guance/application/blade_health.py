"""Live session Blade & CPU compute health monitor with severe-fuse protection.

Tracks real-time inference latency and Blade fuse telemetry directly from
``decision_meta`` and ``ModelMetadata`` so the user can immediately spot CPU
contention or Blade fuse storms in the Guance UI and automatically stop
unattended autoplay after the current game finishes (never mid-game).
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
import re
import threading
from typing import Any

_URGENT_BLADES = frozenset({"opp_urgent_le5"})
_RAM_TOKEN_RE = re.compile(r"(?:^|\.)ram_([0-9]+(?:\.[0-9]+)?)gb(?:\.|$)")
_B8_TOKEN_RE = re.compile(r"(?:^|\.)b8_([0-9]+(?:\.[0-9]+)?)ms(?:\.|$)")

# Warning & critical thresholds (calibrated against slow-CPU live batches).
WARNING_BASE_P50_MS = 35.0
WARNING_MIN_BASE_SAMPLES = 5
WARNING_TOTAL_FUSES = 2
CRITICAL_RECENT_WINDOW = 10
CRITICAL_RECENT_MIN_TRIGGERS = 5
CRITICAL_RECENT_FUSES = 5
CRITICAL_RECENT_GAMES = 3
CRITICAL_RECENT_GAME_URGENT_FUSES = 3


def _median(values: deque[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


class BladeHealthMonitor:
    """Thread-safe rolling monitor for DanKS v5 dual-shared Blade runtime health."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active = False
        self._slow_cpu_adapted = False
        self._slow_cpu_low_ram = False
        self._slow_cpu_slow_bench = False
        self._device_evidence = ""
        self._device_reason = ""
        self._total_ram_gb: float | None = None
        self._startup_cpu_ms: float | None = None

        self._turn_count = 0
        self._blade_triggers = 0
        self._blade_fuses = 0
        self._blade_overrides = 0
        self._urgent_triggers = 0
        self._urgent_fuses = 0

        self._recent_base_ms: deque[float] = deque(maxlen=15)
        self._recent_blade_fuses: deque[bool] = deque(maxlen=CRITICAL_RECENT_WINDOW)
        self._recent_game_order: deque[str] = deque(maxlen=CRITICAL_RECENT_GAMES)
        self._recent_game_urgent_fuses: dict[str, int] = {}

        self._last_turn_blade = False
        self._last_turn_blade_name = ""
        self._last_turn_fused = False
        self._last_turn_overridden = False
        self._last_turn_ms: float | None = None

        self._last_fuse_blade_name = ""
        self._last_fuse_ms: float | None = None
        self._last_fuse_game_id = ""
        self._last_fuse_trick: int | None = None

        self._alert_seq = 0
        self._auto_stop_applied = False
        self._prev_severity = "ok"

    def update_model_metadata(self, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
        with self._lock:
            meta = metadata if isinstance(metadata, Mapping) else {}
            contract = str(meta.get("runtime_contract") or "")
            evidence = str(meta.get("device_evidence") or "")
            reason = str(meta.get("device_reason") or "")
            caps = meta.get("capabilities")
            caps_map = caps if isinstance(caps, Mapping) else {}

            is_dual_blade = (
                "dual_shared_blade" in contract
                or "dual_shared_blade" in evidence
                or bool(caps_map.get("slow_cpu_adapted", False))
            )
            if is_dual_blade or not meta:
                self._active = is_dual_blade
            self._slow_cpu_adapted = bool(
                caps_map.get("slow_cpu_adapted", False) or evidence.endswith(".slow_cpu")
            )
            self._slow_cpu_low_ram = bool(
                caps_map.get("slow_cpu_low_ram", False) or "low_ram" in reason
            )
            self._slow_cpu_slow_bench = bool(
                caps_map.get("slow_cpu_slow_bench", False) or "slow_bench" in reason
            )
            self._device_evidence = evidence
            self._device_reason = reason

            m_ram = _RAM_TOKEN_RE.search(reason)
            self._total_ram_gb = float(m_ram.group(1)) if m_ram else None
            m_b8 = _B8_TOKEN_RE.search(reason)
            self._startup_cpu_ms = float(m_b8.group(1)) if m_b8 else None
            return self._snapshot_locked()

    def reset_session(self) -> dict[str, Any]:
        """Reset turn/fuse counters for a fresh capture session while keeping hardware info."""
        with self._lock:
            self._turn_count = 0
            self._blade_triggers = 0
            self._blade_fuses = 0
            self._blade_overrides = 0
            self._urgent_triggers = 0
            self._urgent_fuses = 0
            self._recent_base_ms.clear()
            self._recent_blade_fuses.clear()
            self._recent_game_order.clear()
            self._recent_game_urgent_fuses.clear()
            self._last_turn_blade = False
            self._last_turn_blade_name = ""
            self._last_turn_fused = False
            self._last_turn_overridden = False
            self._last_turn_ms = None
            self._last_fuse_blade_name = ""
            self._last_fuse_ms = None
            self._last_fuse_game_id = ""
            self._last_fuse_trick = None
            self._auto_stop_applied = False
            self._prev_severity = "ok"
            return self._snapshot_locked()

    def mark_auto_stop_applied(self, applied: bool = True) -> dict[str, Any]:
        with self._lock:
            self._auto_stop_applied = bool(applied)
            return self._snapshot_locked()

    def observe_turn(
        self,
        *,
        game_id: str,
        trick: int | None,
        elapsed_ms: float | None,
        decision_meta: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        with self._lock:
            dm = decision_meta if isinstance(decision_meta, Mapping) else {}
            route = str(dm.get("route") or "")
            if "shared_v1" in route or "blade_triggered" in dm:
                self._active = True
            if bool(dm.get("slow_cpu_adapted", False)):
                self._slow_cpu_adapted = True

            self._turn_count += 1
            ms_val: float | None = None
            if elapsed_ms is not None:
                try:
                    fv = float(elapsed_ms)
                    if fv >= 0.0:
                        ms_val = fv
                except (TypeError, ValueError):
                    ms_val = None

            blade_trig = bool(dm.get("blade_triggered", False))
            blade_name = str(dm.get("blade_name") or "")
            fuse_tripped = bool(dm.get("fuse_tripped", False))
            blade_overridden = bool(dm.get("blade_overridden", False))

            self._last_turn_blade = blade_trig
            self._last_turn_blade_name = blade_name if blade_trig else ""
            self._last_turn_fused = blade_trig and fuse_tripped
            self._last_turn_overridden = blade_trig and blade_overridden
            self._last_turn_ms = ms_val

            gid_clean = str(game_id or "").strip() or "_unknown"
            if gid_clean not in self._recent_game_urgent_fuses:
                if len(self._recent_game_order) == self._recent_game_order.maxlen:
                    evicted = self._recent_game_order.popleft()
                    self._recent_game_urgent_fuses.pop(evicted, None)
                self._recent_game_order.append(gid_clean)
                self._recent_game_urgent_fuses[gid_clean] = 0

            escalated = False
            if blade_trig:
                self._blade_triggers += 1
                self._recent_blade_fuses.append(fuse_tripped)
                is_urgent = blade_name in _URGENT_BLADES
                if is_urgent:
                    self._urgent_triggers += 1
                if blade_overridden:
                    self._blade_overrides += 1
                if fuse_tripped:
                    self._blade_fuses += 1
                    if is_urgent:
                        self._urgent_fuses += 1
                        self._recent_game_urgent_fuses[gid_clean] = (
                            self._recent_game_urgent_fuses.get(gid_clean, 0) + 1
                        )
                    self._last_fuse_blade_name = blade_name or "blade"
                    self._last_fuse_ms = ms_val
                    self._last_fuse_game_id = gid_clean
                    self._last_fuse_trick = int(trick) if trick is not None else None
                    escalated = True
            elif ms_val is not None:
                self._recent_base_ms.append(ms_val)

            sev = self._compute_severity_locked()
            if escalated or (sev != self._prev_severity and sev in ("warning", "critical")):
                self._alert_seq += 1
            self._prev_severity = sev
            return self._snapshot_locked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def _compute_severity_locked(self) -> str:
        recent10_total = len(self._recent_blade_fuses)
        recent10_fuses = sum(1 for f in self._recent_blade_fuses if f)
        recent3g_urgent_fuses = sum(self._recent_game_urgent_fuses.values())
        base_p50 = _median(self._recent_base_ms)

        if (
            recent3g_urgent_fuses >= CRITICAL_RECENT_GAME_URGENT_FUSES
            or (
                recent10_total >= CRITICAL_RECENT_MIN_TRIGGERS
                and recent10_fuses >= CRITICAL_RECENT_FUSES
            )
        ):
            return "critical"
        if (
            self._urgent_fuses >= 1
            or self._blade_fuses >= WARNING_TOTAL_FUSES
            or (
                len(self._recent_base_ms) >= WARNING_MIN_BASE_SAMPLES
                and base_p50 is not None
                and base_p50 >= WARNING_BASE_P50_MS
            )
        ):
            return "warning"
        return "ok"

    def _snapshot_locked(self) -> dict[str, Any]:
        sev = self._compute_severity_locked()
        base_p50 = _median(self._recent_base_ms)
        recent10_total = len(self._recent_blade_fuses)
        recent10_fuses = sum(1 for f in self._recent_blade_fuses if f)
        recent3g_urgent_fuses = sum(self._recent_game_urgent_fuses.values())

        hw_short = "慢机5s" if self._slow_cpu_adapted else "标准"
        hw_parts = ["慢机适配(5s/5.5s熔断·精简刀)" if self._slow_cpu_adapted else "标准模式(2.8s/3.2s熔断)"]
        if self._slow_cpu_low_ram:
            hw_parts.append("触发:内存<=10GB")
        elif self._slow_cpu_slow_bench:
            hw_parts.append("触发:启动测速偏慢")
        if self._total_ram_gb is not None:
            hw_parts.append(f"RAM {self._total_ram_gb:.1f}GB")
        if self._startup_cpu_ms is not None:
            hw_parts.append(f"启动B8 {self._startup_cpu_ms:.1f}ms")
        hw_detail = " · ".join(hw_parts)

        ms_text = f"{round(base_p50)}ms" if base_p50 is not None else "—"
        if sev == "critical":
            badge_text = f"熔断告警 {self._blade_fuses}/{self._blade_triggers} · {ms_text}"
        elif sev == "warning":
            badge_text = f"{hw_short} · 熔断{self._blade_fuses}/{self._blade_triggers} · {ms_text}"
        else:
            badge_text = f"{hw_short} · {ms_text} · 熔断{self._blade_fuses}/{self._blade_triggers}"

        last_fuse_summary = ""
        if self._last_fuse_blade_name:
            if self._last_fuse_ms is not None:
                last_fuse_summary = f"{self._last_fuse_blade_name} {round(self._last_fuse_ms)}ms"
            else:
                last_fuse_summary = self._last_fuse_blade_name

        banner_visible = self._active and sev in ("warning", "critical")
        banner_text = ""
        if sev == "critical":
            stop_hint = (
                "已自动设定打完本局后暂停挂机，防止继续亏豆。"
                if self._auto_stop_applied
                else "电脑算力严重吃紧，建议打完本局暂停挂机并清理后台程序。"
            )
            banner_text = (
                f"Blade 严重熔断（本会话熔断 {self._blade_fuses}/{self._blade_triggers}"
                f" · 近3局关键防跑熔断 {recent3g_urgent_fuses} 次"
                + (f" · 最近 {last_fuse_summary}" if last_fuse_summary else "")
                + f" · 推理 {ms_text}）— {stop_hint}"
            )
        elif sev == "warning":
            if self._blade_fuses > 0:
                banner_text = (
                    f"Blade 熔断提醒：本会话已熔断 {self._blade_fuses}/{self._blade_triggers}"
                    + (f"（最近 {last_fuse_summary}）" if last_fuse_summary else "")
                    + f"，当前基础推理 {ms_text}，请留意电脑负载"
                )
            else:
                banner_text = (
                    f"电脑推理偏慢：最近基础推理中位数 {ms_text}（>=35ms），"
                    f"当前模式：{hw_short}，若持续卡顿建议检查后台占用"
                )

        last_turn_blade_text = ""
        if self._last_turn_blade:
            ms_turn = f"{self._last_turn_ms / 1000.0:.1f}s" if self._last_turn_ms is not None else ""
            if self._last_turn_fused:
                last_turn_blade_text = f"Blade熔断({self._last_turn_blade_name or 'search'} {ms_turn} 回退基础出牌)".strip()
            elif self._last_turn_overridden:
                last_turn_blade_text = f"Blade改写({self._last_turn_blade_name or 'search'} {ms_turn})".strip()
            else:
                last_turn_blade_text = f"Blade已验({self._last_turn_blade_name or 'search'} {ms_turn})".strip()

        tooltip = (
            f"{hw_detail}\n"
            f"本会话：Blade 触发 {self._blade_triggers} 次｜熔断 {self._blade_fuses} 次｜改写 {self._blade_overrides} 次\n"
            f"关键防跑(opp_urgent_le5)：触发 {self._urgent_triggers} 次｜熔断 {self._urgent_fuses} 次（近3局 {recent3g_urgent_fuses} 次）\n"
            f"基础推理中位数：{ms_text}"
            + (f"\n最近熔断：{last_fuse_summary}（{self._last_fuse_game_id}）" if last_fuse_summary else "")
        )

        return {
            "active": self._active,
            "severity": sev,
            "slow_cpu_adapted": self._slow_cpu_adapted,
            "slow_cpu_low_ram": self._slow_cpu_low_ram,
            "slow_cpu_slow_bench": self._slow_cpu_slow_bench,
            "hardware_label": hw_short,
            "hardware_detail": hw_detail,
            "device_evidence": self._device_evidence,
            "device_reason": self._device_reason,
            "total_ram_gb": self._total_ram_gb,
            "startup_cpu_ms": self._startup_cpu_ms,
            "turn_count": self._turn_count,
            "blade_triggers": self._blade_triggers,
            "blade_fuses": self._blade_fuses,
            "blade_overrides": self._blade_overrides,
            "urgent_triggers": self._urgent_triggers,
            "urgent_fuses": self._urgent_fuses,
            "recent10_fuses": recent10_fuses,
            "recent10_total": recent10_total,
            "recent3g_urgent_fuses": recent3g_urgent_fuses,
            "base_p50_ms": round(base_p50, 1) if base_p50 is not None else None,
            "last_turn_blade": self._last_turn_blade,
            "last_turn_blade_name": self._last_turn_blade_name,
            "last_turn_fused": self._last_turn_fused,
            "last_turn_overridden": self._last_turn_overridden,
            "last_turn_ms": round(self._last_turn_ms, 1) if self._last_turn_ms is not None else None,
            "last_turn_blade_text": last_turn_blade_text,
            "last_fuse_summary": last_fuse_summary,
            "badge_text": badge_text,
            "tooltip": tooltip,
            "banner_visible": banner_visible,
            "banner_text": banner_text,
            "auto_stop_requested": sev == "critical",
            "auto_stop_applied": self._auto_stop_applied,
            "alert_seq": self._alert_seq,
        }
