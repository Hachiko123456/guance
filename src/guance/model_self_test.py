"""Headless end-to-end model & runtime self-test (`--self-test-model`).

Launches a real isolated ``--model-worker`` subprocess via :class:`ModelWorkerClient`
(:class:`InferenceClient`) without importing Qt or requiring a live WeChat game window,
and runs a ~10-second anti-degradation verification covering:

- (A) Hardware, RAM, ``b8`` startup benchmark, slow-CPU adaptation & soft/hard fuse
      thresholds, and live worker child process Peak RSS (MB);
- (B) Dual C++20 native extensions (``_danks_v5_cpp`` + ``_danks_cline_q15m_cpp``) and
      ONNX contract verification (``danks-v5-hq1-b05-s1-20261225`` /
      ``danks.v5.dual_native_s1.v1``);
- (C) 10 conserved real-game scenarios across all three S1 routes (2 early non-gate with
      27-card partner hand, 5 midgame 4P life-or-death gates with multi-step played cards
      and enemy PASS history, 3 exact 3P perfect-info endgames), all carrying fresh-timestamp
      ``PartnerEvalObservationWire`` payloads;
- (D) Optional read-only peer-sync/EMQX TLS handshake & UTC clock-skew check (``SKIP`` if
      unconfigured; offline errors never fail an offline self-test).
"""
from __future__ import annotations

from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import platform
import re
import socket
import ssl
import statistics
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.request

from guance.config import app_base_dir, app_paths
from guance.contracts import (
    ActionDeclarationFact,
    CanonicalAdviceResult,
    CanonicalPublicGameView,
    CurrentWinningDeclarationFact,
    DeclaredFacts,
    ModelLifecycleState,
    ModelStatusSnapshot,
    PartnerEvalObservationWire,
    PublicAction,
    PublicRecommendationRequestV2,
    RequestIdentity,
    validate_advice_for_view,
)
from guance.infrastructure.model.catalog import ModelCatalog, scan_catalog
from guance.infrastructure.model.client import ModelWorkerClient
from guance.infrastructure.model.danks_v5 import native_loader
from guance.infrastructure.model.danks_v5.adapter import declaration_interpretations
from guance.infrastructure.model.danks_v5.onnx_runtime import (
    DEFAULT_DEAL_TS_TOLERANCE_SEC,
    DEFAULT_S1_FOLLOW_HARD_FUSE_MS,
    DEFAULT_S1_FOLLOW_SOFT_FUSE_MS,
    DEFAULT_S1_FREE_LEAD_HARD_FUSE_MS,
    DEFAULT_S1_FREE_LEAD_SOFT_FUSE_MS,
    SLOW_CPU_S1_FOLLOW_HARD_FUSE_MS,
    SLOW_CPU_S1_FOLLOW_SOFT_FUSE_MS,
    SLOW_CPU_S1_FREE_LEAD_HARD_FUSE_MS,
    SLOW_CPU_S1_FREE_LEAD_SOFT_FUSE_MS,
)
from guance.infrastructure.model.danks_v5.provider import DANKS_V5_DUAL_NATIVE_S1_CONTRACT
from guance.infrastructure.model.danks_v5.vendor import schema as v5_schema
from guance.infrastructure.model.manifest import load_bundle

EXPECTED_S1_MODEL_ID = "danks-v5-hq1-b05-s1-20261225"
EXPECTED_S1_CONTRACT = DANKS_V5_DUAL_NATIVE_S1_CONTRACT
EXPECTED_S1_SHA256 = "96764e27f711a3960f59197740e344dc42fc5dd30f4f95f2bd81d90c81b70f71"

_B8_TOKEN_RE = re.compile(r"b8_([0-9]+(?:\.[0-9]+)?)ms")
_RAM_TOKEN_RE = re.compile(r"ram_([0-9]+(?:\.[0-9]+)?)gb")

_SUIT_TO_WIRE = {"S": 1, "H": 2, "C": 3, "D": 4}
_RANK_TO_WIRE = {
    "A": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13,
}
_LEVEL_LABEL_TO_WIRE = {
    "A": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13,
}
_NAME_TO_WIRE_COMBO = {
    "PASS": 0,
    "Single": 1,
    "Pair": 2,
    "Triple": 3,
    "Straight": 4,
    "TriplePlus": 5,
    "StraightPair": 6,
    "StraightTriple": 7,
    "Bomb": 8,
    "StraightFlush": 9,
    "FourKings": 11,
}


@dataclass(frozen=True)
class SelfTestScenarioSpec:
    """Deterministic FastTable deal + action-index trace (replays in <1 ms, zero parent ONNX)."""

    case_id: str
    group: str  # "early" | "gate_4p" | "endgame_3p"
    expected_route: str
    seed: int
    level_idx: int
    steps: tuple[int, ...]


# 10 verified real-deal traces (2 early with 27-card partner hand, 5 midgame 4P gates with
# multi-step played cards + enemy PASS events, 3 exact 3P perfect-info endgames).
SELF_TEST_SCENARIOS: tuple[SelfTestScenarioSpec, ...] = (
    SelfTestScenarioSpec(
        case_id="early_01",
        group="early",
        expected_route="b05_zero_search",
        seed=202602,
        level_idx=10,
        steps=(28, 1, 0, 0, 0),
    ),
    SelfTestScenarioSpec(
        case_id="early_02",
        group="early",
        expected_route="b05_zero_search",
        seed=202605,
        level_idx=0,
        steps=(74, 236, 0, 0, 0),
    ),
    SelfTestScenarioSpec(
        case_id="gate4p_01",
        group="gate_4p",
        expected_route="s1_4p_guard",
        seed=202601,
        level_idx=9,
        steps=(
            121, 1, 1, 0, 4, 1, 0, 0, 0, 0, 1, 3, 1, 2, 9, 2, 1, 0, 0, 1, 0, 0, 0,
            23, 19, 0, 0, 3, 1, 0, 0, 0, 0, 8, 2, 0, 0, 1, 1, 0, 0, 0,
        ),
    ),
    SelfTestScenarioSpec(
        case_id="gate4p_02",
        group="gate_4p",
        expected_route="s1_4p_guard",
        seed=202603,
        level_idx=11,
        steps=(
            1, 1, 1, 0, 4, 0, 1, 0, 2, 0, 0, 1, 1, 0, 0, 0, 22, 20, 4, 0, 0,
            55, 0, 0, 6, 0, 0, 0, 13, 85, 0, 0, 1, 4, 0, 0, 0,
        ),
    ),
    SelfTestScenarioSpec(
        case_id="gate4p_03",
        group="gate_4p",
        expected_route="s1_4p_guard",
        seed=202605,
        level_idx=0,
        steps=(
            74, 236, 0, 0, 0, 423, 0, 0, 0, 5, 5, 0, 3, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0,
            70, 0, 0, 0, 50, 0, 0, 3, 0, 0, 0, 2, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0,
            2, 1, 0, 0, 0, 17, 0, 2, 0, 1, 0, 8, 0, 0, 0, 10, 0, 0, 1, 0, 0, 0,
        ),
    ),
    SelfTestScenarioSpec(
        case_id="gate4p_04",
        group="gate_4p",
        expected_route="s1_4p_guard",
        seed=202607,
        level_idx=2,
        steps=(
            35, 0, 9, 0, 0, 0, 2, 1, 0, 0, 1, 0, 0, 0, 19, 228, 0, 0, 0, 0, 2, 10,
            0, 0, 1, 1, 0, 0, 0, 1, 2, 7, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0,
            41, 0, 0, 3, 0, 0, 98, 0, 0, 0, 17, 0, 0, 1, 0, 0, 0, 1, 1, 2, 0, 0,
            3, 1, 1, 0, 0, 0,
        ),
    ),
    SelfTestScenarioSpec(
        case_id="gate4p_05",
        group="gate_4p",
        expected_route="s1_4p_guard",
        seed=202608,
        level_idx=3,
        steps=(
            31, 2, 31, 24, 2, 0, 0, 29, 0, 0, 9, 4, 1, 0, 0, 0, 0, 2, 3, 2, 2, 2,
            1, 1, 0, 0, 1, 0, 0, 3, 0, 0, 0, 27, 1, 0, 0, 5, 1, 0, 0, 2, 0, 0, 0,
        ),
    ),
    SelfTestScenarioSpec(
        case_id="endgame3p_01",
        group="endgame_3p",
        expected_route="s1_3p_rolling_1ply",
        seed=202601,
        level_idx=9,
        steps=(
            121, 1, 1, 0, 4, 1, 0, 0, 0, 0, 1, 3, 1, 2, 9, 2, 1, 0, 0, 1, 0, 0, 0,
            23, 19, 0, 0, 3, 1, 0, 0, 0, 0, 8, 2, 0, 0, 1, 1, 0, 0, 0, 0, 3, 3, 0,
            0, 1, 0, 0, 1, 0, 0, 0, 10, 0, 0, 2, 0, 0, 0, 8, 1, 0, 0, 0, 0, 3, 2,
            0, 1, 0, 0,
        ),
    ),
    SelfTestScenarioSpec(
        case_id="endgame3p_02",
        group="endgame_3p",
        expected_route="s1_3p_rolling_1ply",
        seed=202602,
        level_idx=10,
        steps=(
            28, 1, 0, 0, 0, 0, 5, 0, 3, 1, 0, 0, 0, 1, 0, 0, 5, 2, 0, 0, 0, 4, 0,
            0, 1, 2, 0, 0, 0, 5, 3, 17, 0, 0, 1, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 9,
            0, 0, 0, 3, 0, 0, 0, 1373, 2, 0, 0,
        ),
    ),
    SelfTestScenarioSpec(
        case_id="endgame3p_03",
        group="endgame_3p",
        expected_route="s1_3p_rolling_1ply",
        seed=202605,
        level_idx=0,
        steps=(
            74, 236, 0, 0, 0, 423, 0, 0, 0, 5, 5, 0, 3, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0,
            70, 0, 0, 0, 50, 0, 0, 3, 0, 0, 0, 2, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0,
            2, 1, 0, 0, 0, 17, 0, 2, 0, 1, 0, 8, 0, 0, 0, 10, 0, 0, 1, 0, 0, 0,
            9, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0,
        ),
    ),
)


def _ensure_console_stdio() -> None:
    """Attach parent console when a Windows GUI-subsystem frozen EXE runs from cmd/.bat."""
    if sys.platform == "win32" and (sys.stdout is None or sys.stderr is None):
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            if kernel32.AttachConsole(0xFFFFFFFF):  # ATTACH_PARENT_PROCESS
                if sys.stdout is None:
                    sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1)
                if sys.stderr is None:
                    sys.stderr = open("CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _cpu_model_name() -> str:
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                0,
                winreg.KEY_READ,
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(val, str) and val.strip():
                    return " ".join(val.split())
        except OSError:
            pass
    return (platform.processor() or platform.machine() or "unknown").strip()


def _ram_gb_info() -> tuple[float | None, float | None]:
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = float(1024 ** 3)
                return round(stat.ullTotalPhys / gb, 2), round(stat.ullAvailPhys / gb, 2)
        except Exception:
            pass
    try:
        import psutil

        vm = psutil.virtual_memory()
        gb = float(1024 ** 3)
        return round(vm.total / gb, 2), round(vm.available / gb, 2)
    except Exception:
        return None, None


def _cpu_core_counts() -> tuple[int | None, int]:
    logical = os.cpu_count() or 1
    physical: int | None = None
    try:
        import psutil

        phys = psutil.cpu_count(logical=False)
        if isinstance(phys, int) and phys > 0:
            physical = phys
    except Exception:
        pass
    return physical, logical


def collect_hardware_info() -> dict[str, Any]:
    physical_cores, logical_threads = _cpu_core_counts()
    total_ram_gb, avail_ram_gb = _ram_gb_info()
    return {
        "cpu_model": _cpu_model_name(),
        "physical_cores": physical_cores,
        "logical_threads": logical_threads,
        "total_ram_gb": total_ram_gb,
        "avail_ram_gb": avail_ram_gb,
        "platform": platform.platform(),
        "frozen": bool(getattr(sys, "frozen", False)),
    }


def query_process_peak_rss_mb(pid: int | None) -> float | None:
    """Query exact OS-tracked PeakWorkingSetSize (MB) of a live child process."""
    if not pid or pid <= 0:
        return None
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if handle:
                try:
                    counters = _PROCESS_MEMORY_COUNTERS()
                    counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
                    if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                        return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 1)
                finally:
                    kernel32.CloseHandle(handle)
        except Exception:
            pass
    try:
        import psutil

        mem = psutil.Process(int(pid)).memory_info()
        val = getattr(mem, "peak_wset", None) or getattr(mem, "rss", 0)
        if val:
            return round(float(val) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return None


def parse_s1_runtime_profile(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Derive startup b8 benchmark, slow-CPU switch/reason, and active fuse thresholds."""
    caps = metadata.get("capabilities")
    caps_map = caps if isinstance(caps, Mapping) else {}
    evidence = str(metadata.get("device_evidence") or "")
    reason = str(metadata.get("device_reason") or "")

    slow_cpu_adapted = bool(
        caps_map.get("slow_cpu_adapted", False) or evidence.endswith(".slow_cpu")
    )
    slow_reason = "none"
    for token in ("low_ram_and_slow_bench", "low_ram_le_10gb", "slow_bench_b8"):
        if token in reason:
            slow_reason = token
            break
    if slow_reason == "none" and slow_cpu_adapted:
        if caps_map.get("slow_cpu_low_ram") and caps_map.get("slow_cpu_slow_bench"):
            slow_reason = "low_ram_and_slow_bench"
        elif caps_map.get("slow_cpu_low_ram"):
            slow_reason = "low_ram_le_10gb"
        elif caps_map.get("slow_cpu_slow_bench"):
            slow_reason = "slow_bench_b8"
        else:
            slow_reason = "slow_cpu_adapted"

    m_b8 = _B8_TOKEN_RE.search(reason)
    startup_b8_ms = float(m_b8.group(1)) if m_b8 else None
    m_ram = _RAM_TOKEN_RE.search(reason)
    worker_ram_gb = float(m_ram.group(1)) if m_ram else None

    if slow_cpu_adapted:
        fuses = {
            "free_lead_soft_fuse_ms": float(SLOW_CPU_S1_FREE_LEAD_SOFT_FUSE_MS),
            "free_lead_hard_fuse_ms": float(SLOW_CPU_S1_FREE_LEAD_HARD_FUSE_MS),
            "follow_soft_fuse_ms": float(SLOW_CPU_S1_FOLLOW_SOFT_FUSE_MS),
            "follow_hard_fuse_ms": float(SLOW_CPU_S1_FOLLOW_HARD_FUSE_MS),
        }
    else:
        fuses = {
            "free_lead_soft_fuse_ms": float(DEFAULT_S1_FREE_LEAD_SOFT_FUSE_MS),
            "free_lead_hard_fuse_ms": float(DEFAULT_S1_FREE_LEAD_HARD_FUSE_MS),
            "follow_soft_fuse_ms": float(DEFAULT_S1_FOLLOW_SOFT_FUSE_MS),
            "follow_hard_fuse_ms": float(DEFAULT_S1_FOLLOW_HARD_FUSE_MS),
        }

    return {
        "startup_b8_ms": startup_b8_ms,
        "worker_ram_gb": worker_ram_gb,
        "slow_cpu_adapted": slow_cpu_adapted,
        "slow_cpu_reason": slow_reason,
        "device_evidence": evidence,
        "device_reason": reason,
        **fuses,
    }


def resolve_self_test_bundle(
    *,
    explicit_bundle: str | Path | None = None,
    paths: Mapping[str, Path] | None = None,
    preferred_model_id: str = EXPECTED_S1_MODEL_ID,
) -> tuple[Path, str]:
    """Resolve the model bundle to self-test read-only (never pollutes release/local_data)."""
    if explicit_bundle:
        candidate = Path(explicit_bundle).expanduser().resolve()
        if candidate.is_file() and candidate.name.lower() == "manifest.json":
            candidate = candidate.parent
        return candidate, "explicit_arg"

    eff_paths = dict(paths) if paths is not None else app_paths()
    active_file = Path(eff_paths["active_model_file"])
    catalog_dir = Path(eff_paths["catalog_dir"])
    models_dir = Path(eff_paths["models_dir"])

    if active_file.is_file():
        catalog = ModelCatalog(catalog_dir, active_file, root=models_dir)
        active = catalog.load_active()
        if active is not None:
            if active.kind == "catalog":
                return catalog.resolve_bundle(active.model_id, active.bundle).resolve(), "active_model.json"
            return Path(active.path).resolve(), "active_model.json"

    if catalog_dir.is_dir():
        scan = scan_catalog(catalog_dir)
        for entry in scan.entries:
            if entry.model_id == preferred_model_id:
                return entry.source.resolve(), "local_catalog"
        if scan.entries:
            return scan.entries[-1].source.resolve(), "local_catalog"

    packaged_catalog = Path(eff_paths["root_dir"]) / "data" / "models" / "catalog"
    if packaged_catalog.is_dir():
        scan = scan_catalog(packaged_catalog)
        for entry in scan.entries:
            if entry.model_id == preferred_model_id:
                return entry.source.resolve(), "packaged_catalog_readonly"
        if scan.entries:
            return scan.entries[-1].source.resolve(), "packaged_catalog_readonly"

    raise FileNotFoundError(
        f"未找到可用模型包（已检查 {active_file}、{catalog_dir} 与 {packaged_catalog}）"
    )


class _CardCodeAllocator:
    def __init__(self) -> None:
        self._used: dict[str, int] = {}

    def alloc(self, label: str) -> int:
        copy_idx = self._used.get(label, 0)
        if copy_idx >= 2:
            raise ValueError(f"duplicate card overflow for {label}")
        self._used[label] = copy_idx + 1
        if label == "BJ":
            base = 0x0E
        elif label == "RJ":
            base = 0x0F
        else:
            base = (_SUIT_TO_WIRE[label[0]] << 4) | _RANK_TO_WIRE[label[1:]]
        return base | (0x100 if copy_idx == 1 else 0)


def _wire_seat(seat_cw: int) -> int:
    return (-int(seat_cw)) % 4


def _build_scenario_request(
    cpp: Any,
    spec: SelfTestScenarioSpec,
    *,
    session_id: str,
    deal_ts: float,
) -> tuple[CanonicalPublicGameView, DeclaredFacts, PartnerEvalObservationWire, dict[str, Any]]:
    """Replay one deterministic FastTable trace and build validated Guance wire payloads."""
    tbl = cpp.FastTable(512)
    tbl.reset_seeded(int(spec.seed), int(spec.level_idx), 0, 0)
    alloc = _CardCodeAllocator()
    history_records: list[tuple[int, str, int | None, tuple[int, ...], int, int | None, bool]] = []

    for action_idx in spec.steps:
        st_cw = int(tbl.current_seat)
        was_fl = bool(tbl.is_free_lead) or int(tbl.trick_kind) == 0 or int(tbl.trick_size) == 0
        meta, cf, co = tbl.legal_actions_arrays()
        kind_idx = int(meta[action_idx, 0])
        kind_name = v5_schema.ACTION_KINDS[kind_idx]
        if kind_name == "PASS":
            kind, ctype, codes = "pass", None, ()
        else:
            lo, hi = int(co[action_idx]), int(co[action_idx + 1])
            labels = [v5_schema.IDX_TO_CARD[int(cf[j])] for j in range(lo, hi)]
            codes = tuple(sorted(alloc.alloc(lbl) for lbl in labels))
            kind, ctype = "play", _NAME_TO_WIRE_COMBO[kind_name]
        rem_after = int(tbl.public_counts[st_cw]) - len(codes)
        tbl.step(int(action_idx))
        next_cw = None if tbl.done else int(tbl.current_seat)
        history_records.append((st_cw, kind, ctype, codes, rem_after, next_cw, was_fl))

    my_cw = int(tbl.current_seat)
    pt_cw = (my_cw + 2) % 4
    first_cw = int(tbl.first_player)
    lvl_label = v5_schema.NATURAL_RANKS[int(tbl.level_idx)]
    lvl_wire = _LEVEL_LABEL_TO_WIRE[lvl_label]

    hands = tbl.hands_54()
    used_codes: set[int] = set()
    for _st_cw, _kind, _ctype, codes, _rem_after, _next_cw, _was_fl in history_records:
        used_codes.update(codes)

    def _alloc_unused(label: str) -> int:
        if label == "BJ":
            base = 0x0E
        elif label == "RJ":
            base = 0x0F
        else:
            base = (_SUIT_TO_WIRE[label[0]] << 4) | _RANK_TO_WIRE[label[1:]]
        for copy_bit in (0, 0x100):
            code = base | copy_bit
            if code not in used_codes:
                used_codes.add(code)
                return code
        raise ValueError(f"no unused wire code left for {label}")

    seat_codes: list[list[int]] = [[], [], [], []]
    for s_cw in range(4):
        for cid in range(54):
            for _ in range(int(hands[s_cw, cid])):
                seat_codes[s_cw].append(_alloc_unused(v5_schema.IDX_TO_CARD[cid]))
        seat_codes[s_cw].sort()

    my_wire = _wire_seat(my_cw)
    pt_wire = _wire_seat(pt_cw)
    first_wire = _wire_seat(first_cw)
    rem_wire = [0, 0, 0, 0]
    for s_cw in range(4):
        rem_wire[_wire_seat(s_cw)] = int(tbl.public_counts[s_cw])

    pub_actions: list[PublicAction] = []
    hist_decls: list[ActionDeclarationFact] = []
    trick_num = 0
    for idx, (st_cw, kind, ctype, codes, _rem_after, next_cw, was_fl) in enumerate(history_records, 1):
        if was_fl and idx > 1:
            trick_num += 1
        pub_actions.append(
            PublicAction(
                index=idx,
                player=_wire_seat(st_cw),
                kind=kind,
                cards=codes,
                combo_type=ctype,
                trick=trick_num,
                next_player=(None if next_cw is None else _wire_seat(next_cw)),
            )
        )
        if kind == "play":
            interps = declaration_interpretations(codes, lvl_wire)
            if len(interps) == 1:
                hist_decls.append(ActionDeclarationFact(index=idx, status="known", declaration=interps[0]))
            else:
                hist_decls.append(ActionDeclarationFact(index=idx, status="unknown", reason="ambiguous_wild"))
        else:
            hist_decls.append(ActionDeclarationFact(index=idx, status="absent"))

    is_free = bool(tbl.is_free_lead) or int(tbl.trick_kind) == 0 or int(tbl.trick_size) == 0
    lead_action: PublicAction | None = None
    if not is_free:
        for pa in reversed(pub_actions):
            if pa.kind == "play":
                lead_action = pa
                break
        if lead_action is None:
            raise ValueError(f"missing lead action for follow scenario {spec.case_id}")
        interps = declaration_interpretations(lead_action.cards, lvl_wire)
        if len(interps) != 1:
            raise ValueError(f"ambiguous lead declaration for scenario {spec.case_id}")
        win_decl = CurrentWinningDeclarationFact(status="known", declaration=interps[0])
    else:
        win_decl = CurrentWinningDeclarationFact(status="absent")

    game_id = f"selftest_{spec.case_id}"
    view = CanonicalPublicGameView(
        session_id=session_id,
        game_id=game_id,
        state_version=len(pub_actions) + 1,
        level=lvl_wire,
        my_seat=my_wire,
        first_seat=first_wire,
        current_seat=my_wire,
        partner_seat=pt_wire,
        trick=trick_num + (1 if is_free and pub_actions else 0),
        hand=tuple(seat_codes[my_cw]),
        remaining=tuple(rem_wire),
        free_lead=is_free,
        lead_action=lead_action,
        public_history=tuple(pub_actions),
    )
    view.validate()
    facts = DeclaredFacts(
        schema="Guandan.DeclaredFacts.v2",
        current_winning_declaration=win_decl,
        history_declarations=tuple(hist_decls),
        history_origin="synthetic_normal_entry",
        public_history_complete="known",
        history_complete_value=True,
        transport_contiguous="known",
        transport_value=True,
    )
    facts.validate_for_view(view)
    partner_wire = PartnerEvalObservationWire(
        cards=tuple(seat_codes[pt_cw]),
        seat=pt_wire,
        phase="playing",
        match_id=game_id,
        level=lvl_wire,
        rev=view.state_version,
        first_seat=first_wire,
        deal_ts=deal_ts,
        local_deal_ts=deal_ts,
    )
    enemy_pass_count = sum(
        1 for st_cw, kind, *_ in history_records if kind == "pass" and ((st_cw - my_cw) % 4) in (1, 3)
    )
    extra_meta = {
        "free_lead": is_free,
        "history_len": len(pub_actions),
        "enemy_pass_count": enemy_pass_count,
        "partner_cards": len(seat_codes[pt_cw]),
        "remaining_counts": list(rem_wire),
    }
    return view, facts, partner_wire, extra_meta


def _probe_emqx_and_clock(
    paths: Mapping[str, Path],
    *,
    base_dir: Path,
    timeout_s: float = 3.5,
) -> dict[str, Any]:
    """Read-only optional EMQX TLS handshake & UTC clock-skew check (never fails offline)."""
    from guance.infrastructure.sync.preset_store import load_peer_sync_preset, redact_peer_sync_config

    result: dict[str, Any] = {
        "status": "skip",
        "configured": False,
        "preset_summary": None,
        "tls_handshake_ok": None,
        "tls_rtt_ms": None,
        "tls_note": "",
        "clock_skew_s": None,
        "clock_source": "",
        "clock_note": f"双机系统时间差需 < {int(DEFAULT_DEAL_TS_TOLERANCE_SEC)}s（防队友明牌被判过期）",
    }
    try:
        cfg = load_peer_sync_preset(dict(paths), app_base_dir=base_dir)
    except Exception as exc:
        result["status"] = "warn"
        result["tls_note"] = f"EMQX 预设读取失败（已忽略，不影响离线体检）：{type(exc).__name__}"
        return result

    if cfg is None or not cfg.enabled:
        result["status"] = "skip"
        result["tls_note"] = "未检测到已启用的双机 EMQX 预设（SKIP）"
        return result

    result["configured"] = True
    result["preset_summary"] = redact_peer_sync_config(cfg)

    # Read-only TLS handshake only (no MQTT credentials transmitted, no local_data written)
    t0 = time.perf_counter()
    try:
        ctx = ssl.create_default_context()
        if cfg.ca_cert_path and Path(cfg.ca_cert_path).is_file():
            ctx.load_verify_locations(cafile=cfg.ca_cert_path)
        with socket.create_connection((cfg.broker_host, int(cfg.broker_port)), timeout=timeout_s) as raw_sock:
            with ctx.wrap_socket(raw_sock, server_hostname=cfg.broker_host) as tls_sock:
                tls_sock.settimeout(timeout_s)
                _ = tls_sock.version()
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        result["tls_handshake_ok"] = True
        result["tls_rtt_ms"] = round(rtt_ms, 1)
        result["tls_note"] = f"TLS 握手可达（{rtt_ms:.1f} ms）"
        result["status"] = "ok"
    except Exception as exc:
        result["tls_handshake_ok"] = False
        result["tls_note"] = f"离线或握手不可达（{type(exc).__name__}，不影响离线体检）"
        result["status"] = "warn"

    # Best-effort read-only HTTPS HEAD Date header to measure local UTC clock skew
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for url in ("https://modelscope.cn/", "https://www.qq.com/"):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Guance-SelfTest/1.0"})
            local_before = time.time()
            with opener.open(req, timeout=min(3.0, timeout_s)) as resp:
                date_hdr = resp.headers.get("Date")
            local_after = time.time()
            if date_hdr:
                remote_ts = parsedate_to_datetime(date_hdr).timestamp()
                local_mid = 0.5 * (local_before + local_after)
                skew_s = round(local_mid - remote_ts, 2)
                result["clock_skew_s"] = skew_s
                result["clock_source"] = url
                if abs(skew_s) >= DEFAULT_DEAL_TS_TOLERANCE_SEC:
                    result["clock_note"] = (
                        f"警告：本机 UTC 偏差 {skew_s:+.1f}s（已达/超过 {int(DEFAULT_DEAL_TS_TOLERANCE_SEC)}s 阈值），"
                        "请校准 Windows 系统时间，否则队友明牌报文会被判过期！"
                    )
                    result["status"] = "warn"
                else:
                    result["clock_note"] = (
                        f"本机 UTC 偏差 {skew_s:+.1f}s（正常，要求两台电脑时间差 < {int(DEFAULT_DEAL_TS_TOLERANCE_SEC)}s）"
                    )
                break
        except Exception:
            continue

    return result


def _route_stats(cases: Sequence[Mapping[str, Any]], fuse_ms: float) -> dict[str, Any]:
    latencies = [float(c["wall_ms"]) for c in cases]
    if not latencies:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "max_ms": None, "hard_fuse_ms": fuse_ms, "margin_ms": None}
    mean_ms = round(statistics.mean(latencies), 1)
    p50_ms = round(statistics.median(latencies), 1)
    max_ms = round(max(latencies), 1)
    margin_ms = round(fuse_ms - max_ms, 1)
    return {
        "count": len(latencies),
        "mean_ms": mean_ms,
        "p50_ms": p50_ms,
        "max_ms": max_ms,
        "hard_fuse_ms": round(fuse_ms, 1),
        "margin_ms": margin_ms,
    }


def execute_model_self_test(
    *,
    bundle_override: str | Path | None = None,
    threads: int = 4,
    requested_device: str = "auto",
    expected_model_id: str = EXPECTED_S1_MODEL_ID,
    expected_contract: str = EXPECTED_S1_CONTRACT,
    paths: Mapping[str, Path] | None = None,
    base_dir: Path | None = None,
    scenarios: Sequence[SelfTestScenarioSpec] = SELF_TEST_SCENARIOS,
    client_factory: Callable[..., Any] = ModelWorkerClient,
    skip_network_probe: bool = False,
) -> dict[str, Any]:
    """Run full headless end-to-end self-test and return a structured secret-free report."""
    started = time.perf_counter()
    eff_paths = dict(paths) if paths is not None else app_paths()
    eff_base = Path(base_dir) if base_dir is not None else app_base_dir()
    hw = collect_hardware_info()
    failures: list[str] = []

    report: dict[str, Any] = {
        "schema": "guance-model-self-test-v1",
        "passed": False,
        "failures": failures,
        "hardware": hw,
        "runtime_profile": {},
        "worker_peak_rss_mb": None,
        "warmup_ms": None,
        "contract_check": {
            "bundle_path": "",
            "bundle_source": "",
            "expected_model_id": expected_model_id,
            "actual_model_id": "",
            "expected_contract": expected_contract,
            "actual_contract": "",
            "artifact_sha256": "",
            "native_dir": str(native_loader.resolve_native_dir()),
            "native_v5_status": {},
            "native_q15m_status": {},
            "worker_native_available": False,
            "native_available": False,
        },
        "stress": {
            "total": len(scenarios),
            "completed": 0,
            "use_shared_model_true": 0,
            "fast_table_ok_true": 0,
            "degraded_count": 0,
            "hard_fuse_tripped_count": 0,
            "soft_fuse_tripped_count": 0,
            "route_counts": {},
            "route_stats": {},
            "cases": [],
        },
        "peer_sync_check": {},
        "elapsed_s": 0.0,
    }

    # Resolve & validate model bundle
    try:
        bundle_dir, bundle_source = resolve_self_test_bundle(
            explicit_bundle=bundle_override,
            paths=eff_paths,
            preferred_model_id=expected_model_id,
        )
        bundle = load_bundle(bundle_dir)
        actual_model_id = str(bundle.manifest.model_id or bundle_dir.name)
        report["contract_check"]["bundle_path"] = str(bundle_dir)
        report["contract_check"]["bundle_source"] = bundle_source
        report["contract_check"]["actual_model_id"] = actual_model_id
        report["contract_check"]["artifact_sha256"] = str(bundle.manifest.artifact_sha256)
        if expected_model_id and actual_model_id != expected_model_id:
            failures.append(f"model_id 不匹配：{actual_model_id!r} != 期望 {expected_model_id!r}")
        if str(bundle.manifest.runtime_contract or "") != expected_contract:
            failures.append(
                f"manifest runtime_contract 不匹配：{bundle.manifest.runtime_contract!r} != {expected_contract!r}"
            )
    except Exception as exc:
        failures.append(f"模型包解析/校验失败：{exc}")
        report["peer_sync_check"] = (
            {"status": "skip", "tls_note": "已跳过网络检测"}
            if skip_network_probe
            else _probe_emqx_and_clock(eff_paths, base_dir=eff_base)
        )
        report["elapsed_s"] = round(time.perf_counter() - started, 2)
        return report

    # Section (B) host-side dual C++20 native extension check
    v5_st = native_loader.native_status()
    q15m_st = native_loader.q15m_native_status()
    report["contract_check"]["native_v5_status"] = v5_st
    report["contract_check"]["native_q15m_status"] = q15m_st
    cpp_mod = native_loader.load_native_extension()
    q15m_mod = native_loader.load_q15m_native_extension()
    host_native_ok = bool(v5_st.get("active") and q15m_st.get("active") and cpp_mod is not None and q15m_mod is not None)
    if not host_native_ok:
        failures.append(
            f"双 C++20 原生扩展未就绪（_danks_v5_cpp={v5_st.get('reason')}, "
            f"_danks_cline_q15m_cpp={q15m_st.get('reason')}, dir={native_loader.resolve_native_dir()}）"
        )

    # Launch real isolated --model-worker subprocess via ModelWorkerClient (InferenceClient)
    ready_ev = threading.Event()
    result_ev = threading.Event()
    state_box: dict[str, Any] = {
        "ready_status": None,
        "error_status": None,
        "result": None,
    }

    def _on_status(snap: ModelStatusSnapshot) -> None:
        if snap.state is ModelLifecycleState.READY:
            state_box["ready_status"] = snap
            ready_ev.set()
        elif snap.state in (
            ModelLifecycleState.ERROR,
            ModelLifecycleState.UNAVAILABLE,
            ModelLifecycleState.TIMEOUT,
        ):
            state_box["error_status"] = snap
            ready_ev.set()
            result_ev.set()

    def _on_result(res: CanonicalAdviceResult) -> None:
        state_box["result"] = res
        result_ev.set()

    peak_rss_mb: float | None = None

    def _sample_rss(client_obj: Any) -> None:
        nonlocal peak_rss_mb
        pid = getattr(client_obj, "worker_pid", None)
        rss = query_process_peak_rss_mb(pid)
        if rss is not None and (peak_rss_mb is None or rss > peak_rss_mb):
            peak_rss_mb = rss

    t_warm0 = time.perf_counter()
    client = client_factory(
        bundle_dir,
        on_result=_on_result,
        on_status=_on_status,
        timeout_seconds=12.0,
        threads=max(1, min(int(threads), 4)),
        requested_device=requested_device,
    )
    try:
        client.start()
        if not ready_ev.wait(timeout=60.0):
            failures.append("Worker 子进程启动预热超时（> 60s）")
        else:
            report["warmup_ms"] = round((time.perf_counter() - t_warm0) * 1000.0, 1)
            _sample_rss(client)
            err_st = state_box["error_status"]
            ready_st = state_box["ready_status"]
            if err_st is not None or ready_st is None:
                code = err_st.error_code if err_st is not None else "UNKNOWN"
                failures.append(f"Worker 子进程加载失败（error_code={code}）")
            else:
                meta_dict = ready_st.metadata.to_dict()
                actual_contract = str(meta_dict.get("runtime_contract") or "")
                report["contract_check"]["actual_contract"] = actual_contract
                if actual_contract != expected_contract:
                    failures.append(
                        f"Worker runtime_contract 不匹配：{actual_contract!r} != {expected_contract!r}"
                    )
                caps_map = meta_dict.get("capabilities") or {}
                worker_native_ok = bool(caps_map.get("native_available", False))
                report["contract_check"]["worker_native_available"] = worker_native_ok
                report["contract_check"]["native_available"] = bool(host_native_ok and worker_native_ok)
                if not worker_native_ok:
                    failures.append("Worker 子进程内 native_available=False（双 .pyd 未在子进程中成功启用）")

                rt_profile = parse_s1_runtime_profile(meta_dict)
                report["runtime_profile"] = rt_profile

                # Section (C): 10 full-route real-game scenarios via worker IPC
                if cpp_mod is None:
                    failures.append("缺少 _danks_v5_cpp，无法构造 10 局面实战压测请求")
                else:
                    session_id = f"selftest_{int(time.time())}"
                    cases_out: list[dict[str, Any]] = []
                    route_counts: dict[str, int] = {}
                    for spec in scenarios:
                        now_ts = time.time()
                        view, facts, partner_wire, extra = _build_scenario_request(
                            cpp_mod, spec, session_id=session_id, deal_ts=now_ts
                        )
                        req = PublicRecommendationRequestV2(
                            identity=RequestIdentity("", view.session_id, view.game_id, view.state_version),
                            view=view,
                            declared_facts=facts,
                            partner_eval_obs=partner_wire,
                        )
                        state_box["result"] = None
                        state_box["error_status"] = None
                        result_ev.clear()
                        t_req0 = time.perf_counter()
                        req_id = client.submit(req, timeout_seconds=12.0)
                        if not req_id:
                            failures.append(f"局面 {spec.case_id} 提交被拒绝")
                            continue
                        if not result_ev.wait(timeout=15.0):
                            failures.append(f"局面 {spec.case_id} Worker 推理超时（> 15s）")
                            continue
                        wall_ms = (time.perf_counter() - t_req0) * 1000.0
                        _sample_rss(client)

                        res: CanonicalAdviceResult | None = state_box["result"]
                        if res is None or res.status != "ready":
                            err_s = state_box["error_status"]
                            code = err_s.error_code if err_s is not None else "NO_RESULT"
                            failures.append(f"局面 {spec.case_id} 推理失败（error_code={code}）")
                            continue

                        validate_advice_for_view(view, res, declared_facts=facts)
                        dm = dict(res.metadata)
                        route = str(dm.get("route") or "")
                        use_shared = bool(dm.get("use_shared_model", False))
                        ft_ok = bool(dm.get("fast_table_ok", False))
                        hard_tripped = bool(dm.get("hard_fuse_tripped", False))
                        soft_tripped = bool(dm.get("soft_fuse_tripped", False))
                        degraded = route == "degraded_zero_search"
                        route_counts[route] = route_counts.get(route, 0) + 1

                        cases_out.append({
                            "case_id": spec.case_id,
                            "group": spec.group,
                            "expected_route": spec.expected_route,
                            "route": route,
                            "free_lead": extra["free_lead"],
                            "history_len": extra["history_len"],
                            "enemy_pass_count": extra["enemy_pass_count"],
                            "partner_cards": extra["partner_cards"],
                            "wall_ms": round(wall_ms, 1),
                            "use_shared_model": use_shared,
                            "fast_table_ok": ft_ok,
                            "search_triggered": bool(dm.get("search_triggered", False)),
                            "gate_kind": str(dm.get("gate_kind") or "none"),
                            "rollouts": int(dm.get("rollouts", 0)),
                            "ort_calls": int(dm.get("ort_calls", 0)),
                            "soft_fuse_tripped": soft_tripped,
                            "hard_fuse_tripped": hard_tripped,
                            "degraded": degraded,
                            "top1_label": res.candidates[0].label if res.candidates else "",
                        })

                    stress = report["stress"]
                    stress["cases"] = cases_out
                    stress["completed"] = len(cases_out)
                    stress["route_counts"] = route_counts
                    stress["use_shared_model_true"] = sum(1 for c in cases_out if c["use_shared_model"])
                    stress["fast_table_ok_true"] = sum(1 for c in cases_out if c["fast_table_ok"])
                    stress["degraded_count"] = sum(1 for c in cases_out if c["degraded"])
                    stress["hard_fuse_tripped_count"] = sum(1 for c in cases_out if c["hard_fuse_tripped"])
                    stress["soft_fuse_tripped_count"] = sum(1 for c in cases_out if c["soft_fuse_tripped"])

                    free_hard = float(rt_profile.get("free_lead_hard_fuse_ms", DEFAULT_S1_FREE_LEAD_HARD_FUSE_MS))
                    stress["route_stats"] = {
                        "b05_zero_search": _route_stats(
                            [c for c in cases_out if c["route"] == "b05_zero_search"], free_hard
                        ),
                        "s1_4p_guard": _route_stats(
                            [c for c in cases_out if c["route"] == "s1_4p_guard"], free_hard
                        ),
                        "s1_3p_rolling_1ply": _route_stats(
                            [c for c in cases_out if c["route"] == "s1_3p_rolling_1ply"], free_hard
                        ),
                    }

                    if len(cases_out) != len(scenarios):
                        failures.append(f"仅完成 {len(cases_out)}/{len(scenarios)} 个压测局面")
                    if stress["use_shared_model_true"] != len(scenarios):
                        failures.append(
                            f"use_shared_model 未达 100%（{stress['use_shared_model_true']}/{len(scenarios)}）"
                        )
                    if stress["fast_table_ok_true"] != len(scenarios):
                        failures.append(
                            f"fast_table_ok 未达 100%（{stress['fast_table_ok_true']}/{len(scenarios)}）"
                        )
                    if route_counts.get("s1_4p_guard", 0) < 1:
                        failures.append("未触发 s1_4p_guard 4P 生死关口路由")
                    if route_counts.get("s1_3p_rolling_1ply", 0) < 1:
                        failures.append("未触发 s1_3p_rolling_1ply 3P 残局路由")
                    if stress["degraded_count"] > 0:
                        failures.append(f"发生 {stress['degraded_count']} 次路由降级（degraded_zero_search）")
                    if stress["hard_fuse_tripped_count"] > 0:
                        failures.append(f"发生 {stress['hard_fuse_tripped_count']} 次硬保险丝超时截断（hard_fuse_tripped）")
    finally:
        _sample_rss(client)
        client.close()

    report["worker_peak_rss_mb"] = peak_rss_mb

    # Section (D): optional read-only EMQX TLS & clock skew check
    if skip_network_probe:
        report["peer_sync_check"] = {
            "status": "skip",
            "configured": False,
            "tls_note": "已跳过网络探测（skip_network_probe=True）",
            "clock_note": f"双机系统时间差需 < {int(DEFAULT_DEAL_TS_TOLERANCE_SEC)}s",
        }
    else:
        report["peer_sync_check"] = _probe_emqx_and_clock(eff_paths, base_dir=eff_base)

    report["passed"] = len(failures) == 0
    report["elapsed_s"] = round(time.perf_counter() - started, 2)
    return report


def format_self_test_report(report: Mapping[str, Any]) -> str:
    """Format a clear Chinese human-readable diagnostic report for desktop/8GB PC inspection."""
    hw = report.get("hardware") or {}
    rt = report.get("runtime_profile") or {}
    cc = report.get("contract_check") or {}
    st = report.get("stress") or {}
    ps = report.get("peer_sync_check") or {}
    failures = list(report.get("failures") or [])

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("掼策 Guance — 免开局真机防降级体检报告 (--self-test-model)")
    lines.append("=" * 72)

    # (A) Hardware & memory tier
    lines.append("\n[A] 硬件与内存档位诊断")
    phys = hw.get("physical_cores")
    logi = hw.get("logical_threads")
    cores_txt = f"{phys} 物理核 / {logi} 逻辑线程" if phys else f"{logi} 逻辑线程"
    tot_ram = hw.get("total_ram_gb")
    avail_ram = hw.get("avail_ram_gb")
    ram_txt = (
        f"总内存 {tot_ram:.2f} GB / 当前可用 {avail_ram:.2f} GB"
        if (tot_ram is not None and avail_ram is not None)
        else (f"总内存 {tot_ram:.2f} GB" if tot_ram is not None else "未知")
    )
    b8 = rt.get("startup_b8_ms")
    b8_txt = f"{b8:.1f} ms" if b8 is not None else "未测得"
    slow_on = bool(rt.get("slow_cpu_adapted", False))
    slow_reason = str(rt.get("slow_cpu_reason") or "none")
    rss_mb = report.get("worker_peak_rss_mb")
    rss_txt = f"{rss_mb:.1f} MB" if rss_mb is not None else "未知"
    warm_ms = report.get("warmup_ms")
    warm_txt = f"{warm_ms:.1f} ms" if warm_ms is not None else "未知"
    lines.append(f"  CPU 型号        ：{hw.get('cpu_model', 'unknown')}")
    lines.append(f"  核心与线程      ：{cores_txt}")
    lines.append(f"  内存状态        ：{ram_txt}")
    lines.append(f"  启动 b8 基准    ：{b8_txt}（Worker 预热总耗时 {warm_txt}）")
    lines.append(f"  慢机/8G 适配档  ：{'已开启' if slow_on else '标准档（未触发慢机）'}（reason={slow_reason}）")
    if rt:
        lines.append(
            f"  4P/3P 软硬保险丝：自由出牌 软 {rt.get('free_lead_soft_fuse_ms', 0):.0f} ms / "
            f"硬 {rt.get('free_lead_hard_fuse_ms', 0):.0f} ms；"
            f"跟牌 软 {rt.get('follow_soft_fuse_ms', 0):.0f} ms / "
            f"硬 {rt.get('follow_hard_fuse_ms', 0):.0f} ms"
        )
    lines.append(f"  Worker 峰值物理内存 (Peak RSS)：{rss_txt}")

    # (B) Dual C++20 native extensions & ONNX contract
    lines.append("\n[B] 双 C++20 原生扩展与 ONNX 契约核验")
    v5_st = cc.get("native_v5_status") or {}
    q15m_st = cc.get("native_q15m_status") or {}
    lines.append(f"  模型包来源      ：{cc.get('bundle_source', '')} -> {cc.get('bundle_path', '')}")
    lines.append(f"  model_id        ：{cc.get('actual_model_id', '')}（期望 {cc.get('expected_model_id', '')}）")
    lines.append(f"  contract_id     ：{cc.get('actual_contract', '')}（期望 {cc.get('expected_contract', '')}）")
    lines.append(f"  ONNX SHA-256    ：{str(cc.get('artifact_sha256', ''))[:24]}...")
    lines.append(f"  原生扩展目录    ：{cc.get('native_dir', '')}")
    lines.append(
        f"  _danks_v5_cpp   ：active={v5_st.get('active')} ({v5_st.get('reason')}) | "
        f"_danks_cline_q15m_cpp：active={q15m_st.get('active')} ({q15m_st.get('reason')})"
    )
    lines.append(
        f"  native_available：{cc.get('native_available')} "
        f"（Worker 子进程内实报={cc.get('worker_native_available')}）"
    )

    # (C) 10-scenario stress summary
    lines.append("\n[C] 10 局面全路由实战模拟压测（含新鲜时间戳队友明牌报文）")
    cases = list(st.get("cases") or [])
    for c in cases:
        lines.append(
            f"  - {c['case_id']:<12} | {c['route']:<18} | {c['wall_ms']:>6.1f} ms | "
            f"hist={c['history_len']:>2} pass={c['enemy_pass_count']:>2} pt={c['partner_cards']:>2}张 | "
            f"shared={c['use_shared_model']} ft={c['fast_table_ok']} "
            f"hard_fuse={c['hard_fuse_tripped']} roll={c['rollouts']:>2} ort={c['ort_calls']:>2} "
            f"-> {c['top1_label']}"
        )
    tot = int(st.get("total", 0))
    lines.append(
        f"  汇总校验        ：完成 {st.get('completed', 0)}/{tot} | "
        f"use_shared_model={st.get('use_shared_model_true', 0)}/{tot} | "
        f"fast_table_ok={st.get('fast_table_ok_true', 0)}/{tot} | "
        f"降级={st.get('degraded_count', 0)} | "
        f"硬熔断={st.get('hard_fuse_tripped_count', 0)} | "
        f"软熔断={st.get('soft_fuse_tripped_count', 0)}"
    )
    route_stats = st.get("route_stats") or {}
    for rname, label in (
        ("b05_zero_search", "早盘零搜索 (b05_zero_search)"),
        ("s1_4p_guard", "4P 生死关口 (s1_4p_guard)"),
        ("s1_3p_rolling_1ply", "3P 明牌残局 (s1_3p_rolling_1ply)"),
    ):
        rs = route_stats.get(rname) or {}
        if rs.get("count", 0) > 0:
            lines.append(
                f"  路由耗时 [{label}] (n={rs['count']})："
                f"Mean={rs['mean_ms']:.1f} ms | P50={rs['p50_ms']:.1f} ms | Max={rs['max_ms']:.1f} ms | "
                f"相对硬保险丝 ({rs['hard_fuse_ms']:.0f} ms) 余量={rs['margin_ms']:+.1f} ms"
            )
        else:
            lines.append(f"  路由耗时 [{label}]：未触发 (n=0)")

    # (D) Optional EMQX & clock skew
    lines.append("\n[D] 双机协同配置与系统时钟快检（只读可选）")
    ps_status = str(ps.get("status") or "skip").upper()
    if not ps.get("configured"):
        lines.append(f"  EMQX 状态       ：{ps_status}（{ps.get('tls_note', '未配置')}）")
    else:
        summary = ps.get("preset_summary") or {}
        lines.append(
            f"  EMQX 配置       ：{ps_status} | room_id={summary.get('room_id', '')} | "
            f"port={summary.get('broker_port', '')} | {ps.get('tls_note', '')}"
        )
    lines.append(f"  时钟偏差提示    ：{ps.get('clock_note', '')}")

    # Verdict
    verdict = "PASS" if report.get("passed") else "FAIL"
    lines.append("\n" + "-" * 72)
    lines.append(f"体检结论：{verdict}（总耗时 {report.get('elapsed_s', 0.0):.2f}s，退出码 {0 if report.get('passed') else 1}）")
    if failures:
        lines.append("失败项明细：")
        for item in failures:
            lines.append(f"  [FAIL] {item}")
    lines.append("=" * 72)
    return "\n".join(lines)


def run_model_self_test(
    *,
    bundle_override: str | Path | None = None,
    threads: int = 4,
    requested_device: str = "auto",
    report_path: str | Path | None = None,
    skip_network_probe: bool = False,
) -> int:
    """CLI entry point for ``guance --self-test-model``."""
    _ensure_console_stdio()
    report = execute_model_self_test(
        bundle_override=bundle_override,
        threads=threads,
        requested_device=requested_device,
        skip_network_probe=skip_network_probe,
    )
    text = format_self_test_report(report)
    if sys.stdout is not None:
        print(text, flush=True)
    if report_path:
        out_path = Path(report_path).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0 if report.get("passed") else 1


__all__ = [
    "EXPECTED_S1_CONTRACT",
    "EXPECTED_S1_MODEL_ID",
    "EXPECTED_S1_SHA256",
    "SELF_TEST_SCENARIOS",
    "SelfTestScenarioSpec",
    "collect_hardware_info",
    "execute_model_self_test",
    "format_self_test_report",
    "parse_s1_runtime_profile",
    "query_process_peak_rss_mb",
    "resolve_self_test_bundle",
    "run_model_self_test",
]
