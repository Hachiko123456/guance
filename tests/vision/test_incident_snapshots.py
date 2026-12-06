"""Tests for the bounded incident screenshot ring buffer and hand failure diagnostics."""
from __future__ import annotations

from pathlib import Path
import threading
import time

import cv2
import numpy as np

from guance.infrastructure.vision.hand import diagnose_hand_failure
from guance.infrastructure.vision.incident_snapshots import IncidentSnapshotStore


def _wait_idle(store: IncidentSnapshotStore, expected_written: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = store.stats()
        if st["pending"] == 0 and int(st["written"]) + int(st["errors"]) >= expected_written:
            return True
        time.sleep(0.01)
    return False


def test_incident_store_enforces_max_files_and_max_total_bytes_ceilings(tmp_path: Path) -> None:
    now = [100.0]
    byte_dir = tmp_path / "byte_cap"
    store = IncidentSnapshotStore(
        byte_dir,
        max_files=5,
        max_total_bytes=64 * 1024,
        min_interval_seconds=1.0,
        max_width=320,
        jpeg_quality=75,
        clock=lambda: now[0],
    )
    rng = np.random.default_rng(2026)
    try:
        accepted = []
        for idx in range(15):
            # High-entropy textured frame (~20-35 KiB JPEG at 320x180) exercises byte-cap pruning.
            rgb = rng.integers(0, 256, size=(180, 320, 3), dtype=np.uint8)
            now[0] += 2.0
            name = store.submit(rgb, trigger="turn_wait_stalled", game_id=f"game-{idx:04d}", state_version=idx)
            assert name is not None
            accepted.append(name)
            assert _wait_idle(store, idx + 1)
    finally:
        store.close()

    jpgs = sorted(byte_dir.glob("*.jpg"))
    tmps = list(byte_dir.glob("*.tmp"))
    total_bytes = sum(p.stat().st_size for p in jpgs)
    assert tmps == []
    assert 1 <= len(jpgs) <= 5
    assert total_bytes <= 64 * 1024
    names_on_disk = {p.name for p in jpgs}
    assert accepted[-1] in names_on_disk
    assert accepted[0] not in names_on_disk

    # Separately test file-count cap with compact frames (~2 KiB each) so max_files=5 binds first.
    file_dir = tmp_path / "file_cap"
    file_store = IncidentSnapshotStore(
        file_dir,
        max_files=5,
        max_total_bytes=1024 * 1024,
        min_interval_seconds=0.0,
        max_width=320,
        clock=lambda: now[0],
    )
    try:
        file_accepted = []
        for idx in range(12):
            rgb = np.full((180, 320, 3), (idx * 20) % 255, dtype=np.uint8)
            name = file_store.submit(rgb, trigger="pause_click_error", game_id=f"g-{idx}", state_version=idx)
            assert name is not None
            file_accepted.append(name)
            assert _wait_idle(file_store, idx + 1)
    finally:
        file_store.close()

    file_jpgs = sorted(file_dir.glob("*.jpg"))
    assert len(file_jpgs) == 5
    assert file_accepted[-1] in {p.name for p in file_jpgs}
    assert file_accepted[0] not in {p.name for p in file_jpgs}


def test_incident_store_rate_limits_and_downscales_wide_frames(tmp_path: Path) -> None:
    now = [10.0]
    store = IncidentSnapshotStore(
        tmp_path,
        max_files=10,
        max_total_bytes=2 * 1024 * 1024,
        min_interval_seconds=3.0,
        max_width=960,
        clock=lambda: now[0],
    )
    try:
        wide = np.full((1080, 1920, 3), 120, dtype=np.uint8)
        first = store.submit(wide, trigger="pause_click_error", game_id="game-0001", state_version=12)
        assert first is not None
        # Inside 3.0s cooldown -> suppressed.
        now[0] += 1.5
        second = store.submit(wide, trigger="pause_click_error", game_id="game-0001", state_version=12)
        assert second is None
        # Past 3.0s cooldown -> accepted.
        now[0] += 2.0
        third = store.submit(wide, trigger="settlement_wait_stalled", game_id="game-0001", state_version=-2)
        assert third is not None
        assert _wait_idle(store, 2)
    finally:
        store.close()

    saved = tmp_path / first
    assert saved.is_file()
    decoded = cv2.imread(str(saved))
    assert decoded is not None
    assert decoded.shape[1] == 960
    assert decoded.shape[0] == 540


def test_incident_store_drops_queue_overflow_and_survives_disk_errors(tmp_path: Path) -> None:
    now = [10.0]
    gate = threading.Event()
    entered = threading.Event()
    fail_once = [True]

    class FaultyStore(IncidentSnapshotStore):
        def _write_one(self, filename: str, rgb: np.ndarray) -> None:
            entered.set()
            gate.wait(timeout=2.0)
            if fail_once[0]:
                fail_once[0] = False
                raise OSError("simulated disk full")
            super()._write_one(filename, rgb)

    store = FaultyStore(
        tmp_path,
        max_files=5,
        max_total_bytes=1024 * 1024,
        min_interval_seconds=0.0,
        max_queue=1,
        clock=lambda: now[0],
    )
    try:
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        f1 = store.submit(frame, trigger="t1", game_id="g1", state_version=1)
        assert f1 is not None
        assert entered.wait(timeout=2.0)
        # Worker is busy on f1; queue capacity is 1 so f2 queues and f3 drops cleanly.
        f2 = store.submit(frame, trigger="t2", game_id="g1", state_version=2)
        f3 = store.submit(frame, trigger="t3", game_id="g1", state_version=3)
        assert f2 is not None
        assert f3 is None
        gate.set()
        assert _wait_idle(store, 2)
        stats = store.stats()
        assert stats["errors"] == 1
        assert stats["written"] == 1
        assert stats["dropped"] == 1
        assert (tmp_path / f2).is_file()
    finally:
        gate.set()
        store.close()


def test_diagnose_hand_failure_returns_privacy_safe_codes() -> None:
    blank = np.zeros((484, 861, 3), dtype=np.uint8)
    assert diagnose_hand_failure(blank) == "no_table"

    # Synthetic dark-green felt table without card paper triggers no_paper (zero face text).
    felt = np.zeros((484, 861, 3), dtype=np.uint8)
    felt[:, :] = (28, 86, 62)
    detail = diagnose_hand_failure(felt)
    assert detail in {"no_table", "no_paper"}
    for rank in ("RJ", "BJ", "10", "A", "K", "Q", "J"):
        assert rank not in detail


def test_incident_store_default_preserves_native_1330_resolution(tmp_path: Path) -> None:
    now = [10.0]
    store = IncidentSnapshotStore(tmp_path, min_interval_seconds=0.0, clock=lambda: now[0])
    try:
        frame = np.full((792, 1330, 3), 140, dtype=np.uint8)
        name = store.submit(frame, trigger="turn_wait_stalled", game_id="game-0001", state_version=3)
        assert name is not None
        assert _wait_idle(store, 1)
    finally:
        store.close()
    decoded = cv2.imread(str(tmp_path / name))
    assert decoded is not None
    assert decoded.shape[:2] == (792, 1330)


def test_diagnose_hand_changed_returns_privacy_safe_subcodes() -> None:
    from guance.application.hand_review import HandReading, VisibleCard
    from guance.contracts import CanonicalPublicGameView
    from guance.domain.cards import encode_card
    from guance.presentation.autoplay_session import _diagnose_hand_changed

    hand = (encode_card(1, 10, 0), encode_card(2, 6, 0))
    view = CanonicalPublicGameView(
        session_id="s1", game_id="g1", state_version=1,
        my_seat=0, current_seat=0, first_seat=0, partner_seat=2,
        level=6, trick=1, hand=hand, remaining=(2, 27, 27, 27),
        public_history=(), lead_action=None, free_lead=True,
    )
    # 1. Wild marker missing on level heart 6H -> wild_mismatch.
    r_wild = HandReading((VisibleCard("10S", False, (0, 0, 20, 50)), VisibleCard("6H", False, (30, 0, 50, 50))))
    assert _diagnose_hand_changed(r_wild, view) == "wild_mismatch"
    # 2. Suit-only flip (10S -> 10C) -> face_diff(delta=1,suit_only=1), zero card names!
    r_suit = HandReading((VisibleCard("10C", False, (0, 0, 20, 50)), VisibleCard("6H*", False, (30, 0, 50, 50))))
    code = _diagnose_hand_changed(r_suit, view)
    assert code == "face_diff(delta=1,suit_only=1)"
    for forbidden in ("10C", "10S", "6H"):
        assert forbidden not in code
