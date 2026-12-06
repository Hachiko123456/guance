"""Tests for scripts/preview_ui.py full-flow storyboard, hot-reload, and capture loader."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import pytest
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[2]
PREVIEW_SCRIPT = ROOT / "scripts/preview_ui.py"


def _load_preview_module():
    spec = importlib.util.spec_from_file_location("guance_preview_ui", PREVIEW_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["guance_preview_ui"] = module
    spec.loader.exec_module(module)
    return module


def test_storyboard_all_12_steps_and_qml_hot_reload(qapp: QApplication, tmp_path: Path) -> None:
    mod = _load_preview_module()
    harness = mod.PreviewHarness(qapp)
    try:
        assert len(harness.steps) == 12
        # Step 4 (index 4): 27-card opening Free Lead with Top-5 candidates
        harness.jump_to(4)
        assert len(harness.vm.displayHandCards) == 27
        assert len(harness.vm.adviceCandidates) == 5
        assert harness.vm.adviceVisible is True

        # Step 7 (index 7): Follow vs 4-bomb -> Top-1 is 1-wild StraightFlush
        harness.jump_to(7)
        assert harness.vm.adviceVisible is True
        assert harness.vm.adviceCandidates[0]["kind"] == "同花顺"
        assert "7" in harness.vm.adviceCandidates[0]["claimText"]

        # Step 11 (index 11): Settled match updates winStats
        before_games = int(harness.vm.winStats["total"]["games"])
        harness.jump_to(11)
        after_games = int(harness.vm.winStats["total"]["games"])
        assert after_games == before_games + 1

        # Walk every step across all 4 pages without error
        for idx in range(len(harness.steps)):
            harness.jump_to(idx)
        for page in ("assistant", "stats", "settings", "diagnostics"):
            harness.vm.navigate(page)
            qapp.processEvents()

        # Verify QML hot-reload preserves current step & page
        harness.vm.navigate("stats")
        harness.jump_to(7)
        harness.reload_qml()
        assert harness.current_index == 7
        assert harness.vm.page == "stats"
        assert harness.root_window is not None
    finally:
        harness.cleanup()


def test_real_capture_loader_builds_timeline() -> None:
    sample_capture = ROOT / "debug/captures/20260930-012733/frames.jsonl"
    if not sample_capture.is_file():
        pytest.skip("sample debug capture not present")
    mod = _load_preview_module()
    steps = mod.load_capture_steps(sample_capture, with_model=False)
    assert len(steps) > 5
    assert any(step.table and len(step.table.get("hand", ())) > 0 for step in steps)
