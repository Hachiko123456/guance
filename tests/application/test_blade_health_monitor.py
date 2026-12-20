"""Tests for live Blade health monitor, UI alerts, and severe-fuse stop-after-game guard."""
from __future__ import annotations

from guance.application.blade_health import BladeHealthMonitor
from guance.presentation.autoplay_session import AutoPlaySession


def test_blade_health_monitor_metadata_warning_and_critical_transitions() -> None:
    mon = BladeHealthMonitor()

    # Model metadata with slow-CPU low-RAM reason
    snap0 = mon.update_model_metadata({
        "runtime_contract": "danks.v5.dual_shared_blade.v1",
        "device_evidence": "danks.v5.dual_shared_blade.cpu.m4.slow_cpu",
        "device_reason": "cpu_ort_m4_no_cuda.low_ram_le_10gb.ram_7.7gb.b8_31.4ms",
        "capabilities": {"slow_cpu_adapted": True, "slow_cpu_low_ram": True},
    })
    assert snap0["active"] is True
    assert snap0["slow_cpu_adapted"] is True
    assert snap0["severity"] == "ok"
    assert snap0["hardware_label"] == "慢机5s"
    assert snap0["total_ram_gb"] == 7.7
    assert snap0["startup_cpu_ms"] == 31.4
    assert snap0["banner_visible"] is False

    # Normal non-blade fast turns keep severity=ok
    for i in range(5):
        s = mon.observe_turn(
            game_id="game-0001", trick=i, elapsed_ms=14.0,
            decision_meta={"route": "shared_v1", "blade_triggered": False},
        )
    assert s["severity"] == "ok"
    assert s["base_p50_ms"] == 14.0

    # 1 urgent opp_urgent_le5 fuse -> warning (NOT critical yet)
    s_w = mon.observe_turn(
        game_id="game-0001", trick=5, elapsed_ms=5020.0,
        decision_meta={
            "route": "shared_v1_blade",
            "blade_triggered": True,
            "blade_name": "opp_urgent_le5",
            "fuse_tripped": True,
            "blade_overridden": False,
        },
    )
    assert s_w["severity"] == "warning"
    assert s_w["banner_visible"] is True
    assert s_w["auto_stop_requested"] is False
    assert s_w["last_turn_fused"] is True
    assert "Blade熔断" in s_w["last_turn_blade_text"]
    assert s_w["alert_seq"] == 1

    # 2nd and 3rd urgent fuse within recent 3 games -> critical + auto_stop_requested!
    mon.observe_turn(
        game_id="game-0002", trick=4, elapsed_ms=5040.0,
        decision_meta={
            "route": "shared_v1_blade",
            "blade_triggered": True,
            "blade_name": "opp_urgent_le5",
            "fuse_tripped": True,
            "blade_overridden": False,
        },
    )
    s_c = mon.observe_turn(
        game_id="game-0003", trick=6, elapsed_ms=5080.0,
        decision_meta={
            "route": "shared_v1_blade",
            "blade_triggered": True,
            "blade_name": "opp_urgent_le5",
            "fuse_tripped": True,
            "blade_overridden": False,
        },
    )
    assert s_c["severity"] == "critical"
    assert s_c["auto_stop_requested"] is True
    assert s_c["recent3g_urgent_fuses"] == 3
    assert s_c["alert_seq"] == 3
    assert "严重熔断" in s_c["banner_text"]

    # Reset clears session counters while keeping hardware mode
    s_r = mon.reset_session()
    assert s_r["severity"] == "ok"
    assert s_r["blade_fuses"] == 0
    assert s_r["slow_cpu_adapted"] is True


def test_blade_health_monitor_slow_base_latency_and_recent10_fuse_storm() -> None:
    mon = BladeHealthMonitor()
    mon.update_model_metadata({"runtime_contract": "danks.v5.dual_shared_blade.v1"})

    # 5 slow non-blade turns (>= 35ms) trigger warning even with 0 fuses
    for i in range(5):
        s = mon.observe_turn(
            game_id="game-0001", trick=i, elapsed_ms=38.0,
            decision_meta={"route": "shared_v1", "blade_triggered": False},
        )
    assert s["severity"] == "warning"
    assert s["auto_stop_requested"] is False
    assert "偏慢" in s["banner_text"]

    # 5 fuses on non-urgent blades within 10 triggers -> critical!
    for i in range(5):
        s = mon.observe_turn(
            game_id=f"game-000{i+1}", trick=2, elapsed_ms=2820.0,
            decision_meta={
                "route": "shared_v1_blade",
                "blade_triggered": True,
                "blade_name": "c1_d04_bomb",
                "fuse_tripped": True,
                "blade_overridden": False,
            },
        )
    assert s["severity"] == "critical"
    assert s["auto_stop_requested"] is True
    assert s["recent10_fuses"] == 5


def test_autoplay_session_arms_stop_after_game_on_critical_blade_fuse() -> None:
    class _StubEngine:
        def __init__(self) -> None:
            self.enabled = True
            self.stop_after_game = False

        def snapshot(self) -> dict[str, object]:
            return {"enabled": self.enabled, "stop_after_game": self.stop_after_game}

        def set_stop_after_game(self, flag: bool) -> None:
            self.stop_after_game = bool(flag)

    class _StubVM:
        demoMode = False

        def __init__(self) -> None:
            self.bladeHealth: dict[str, object] = {
                "auto_stop_requested": True,
                "alert_seq": 4,
                "blade_fuses": 5,
                "blade_triggers": 8,
                "recent3g_urgent_fuses": 3,
            }
            self.marked_applied = False

        def mark_blade_auto_stop_applied(self, applied: bool = True) -> None:
            self.marked_applied = bool(applied)

    from threading import Condition

    sess = AutoPlaySession.__new__(AutoPlaySession)
    sess._closed = False
    sess._vm = _StubVM()
    sess._engine = _StubEngine()
    sess._gate = Condition()
    sess._awaiting_initial_foreground = False
    sess._blade_auto_stop_armed_seq = -1
    events: list[tuple[str, dict[str, object]]] = []
    sess._event_callback = lambda ev, fields: events.append((ev, dict(fields)))
    sess._return_focus_to_game = lambda: False
    sess._publish = lambda: None

    sess._sync_blade_fuse_guard()

    assert sess._engine.enabled is True  # NEVER hard-stops mid-game!
    assert sess._engine.stop_after_game is True
    assert sess._vm.marked_applied is True
    assert sess._blade_auto_stop_armed_seq == 4
    assert any(ev == "autoplay_blade_fuse_stop_after_game" for ev, _ in events)

    # Calling again with same alert_seq is idempotent (user can resume without loop)
    events.clear()
    sess._engine.stop_after_game = False
    sess._sync_blade_fuse_guard()
    assert sess._engine.stop_after_game is False
    assert events == []
