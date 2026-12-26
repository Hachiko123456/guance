"""Unit tests for P0 client hot-path zero-copy frames, singleflight vision dedup, and advice/IPC slimming."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import os
from pathlib import PurePosixPath
import threading
import time

import numpy as np
import pytest
from PySide6.QtGui import QColor, QGuiApplication, QImage

import guance.contracts as contracts_mod
from guance.application.autoplay import AutoPlayEngine
from guance.contracts import (
    DECLARED_FACTS_SCHEMA,
    ActionDeclarationFact,
    AdviceCandidate,
    CanonicalAdviceResult,
    CanonicalPublicGameView,
    CurrentWinningDeclarationFact,
    DeclaredFacts,
    PublicAction,
    PublicRecommendationRequest,
    PublicRecommendationRequestV2,
    RequestIdentity,
)
from guance.infrastructure.model.client import InferenceClient
from guance.infrastructure.model.package_assets import allowed_qt_or_media_file
from guance.infrastructure.vision import hand as hand_mod
from guance.infrastructure.vision import rematch as rematch_mod
from guance.infrastructure.vision.hand import HEIGHT, WIDTH, HandReader
from guance.infrastructure.vision.play_buttons import PlayButtonDetector
from guance.infrastructure.vision.rematch import RematchDetector
from guance.infrastructure.vision.window import image_rgb
from guance.presentation.autoplay_session import AutoPlaySession, _retain_watch_frame
from guance.presentation.hand_session import install_hand_review
from guance.presentation.live_hand import LiveHandPresenter
from guance.presentation.viewmodel import GuanceViewModel

from test_play_buttons import _stamp_button
from test_window_replay import synthetic_hand

cv2 = pytest.importorskip("cv2")


@pytest.fixture(scope="module")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QGuiApplication.instance() or QGuiApplication([])


def _build_720p_turn_frame(raised: list[int] | None = None, *, read_only: bool = True) -> np.ndarray:
    base, _ = synthetic_hand(raised or [0])
    _stamp_button(base, "pass", 229, 170, (115, 165, 245))
    _stamp_button(base, "hint", 433, 170, (115, 165, 245))
    _stamp_button(base, "play", 569, 170, (245, 170, 35))
    scaled = cv2.resize(base, (1216, 684), interpolation=cv2.INTER_CUBIC)
    full = np.zeros((720, 1280, 3), dtype=np.uint8)
    full[0:36, 32:1248] = (246, 246, 246)
    full[36:720, 32:1248] = scaled
    if read_only:
        qimg = QImage(full.data, 1280, 720, 1280 * 3, QImage.Format.Format_RGB888).copy()
        return image_rgb(qimg)
    return full


def test_image_rgb_returns_readonly_c_contiguous_and_presenter_zero_copies(qt_app) -> None:
    qimg = QImage(113, 64, QImage.Format.Format_ARGB32)
    qimg.fill(QColor(35, 140, 210))
    rgb = image_rgb(qimg)
    assert rgb.shape == (64, 113, 3)
    assert rgb.dtype == np.uint8
    assert rgb.flags.c_contiguous
    assert not rgb.flags.writeable
    assert np.all(rgb == (35, 140, 210))
    with pytest.raises(ValueError, match="read-only"):
        rgb[0, 0, 0] = 99

    # AutoPlay watch-frame retention reuses read-only C-contiguous buffer without copying,
    # while copying mutable buffers defensively.
    assert _retain_watch_frame(rgb) is rgb
    mutable = np.array(rgb, copy=True)
    assert mutable.flags.writeable
    copied_watch = _retain_watch_frame(mutable)
    assert copied_watch is not mutable
    mutable[:] = 0
    assert np.all(copied_watch == (35, 140, 210))

    # LiveHandPresenter.offer_frame passes read-only C-contiguous array directly (0-copy),
    # while copying mutable buffers defensively.
    hand = (0x38, 0x4C, 0x1C, 0x2C, 0x3C)
    lead = PublicAction(1, 1, "play", (0x12,), 1, 0, 0)
    view = CanonicalPublicGameView(
        "s1", "g1", 1, 0, 0, 0, 2, 7, 0, hand, (5, 26, 27, 27), (lead,), lead, False
    )
    res = CanonicalAdviceResult(
        *view.key,
        "req1",
        (AdviceCandidate(hand[:1], "single", "single", score_kind="policy"),),
        score_kind="policy",
        provider="danks_v3",
        model_version="v3",
    )
    presenter = LiveHandPresenter(source_factory=None)
    captured_jobs = []
    try:
        presenter.set_running(True)
        presenter.set_context(view, res)

        class _CaptureWorker:
            def offer(self, job):
                captured_jobs.append(job)

            def invalidate(self, _epoch):
                pass

            def take_completed(self):
                return None

            def close(self):
                pass

        presenter._worker = _CaptureWorker()
        ro_frame = _build_720p_turn_frame([0], read_only=True)
        presenter.offer_frame(ro_frame)
        assert len(captured_jobs) == 1
        assert captured_jobs[0].rgb is ro_frame

        rw_frame = _build_720p_turn_frame([1], read_only=False)
        presenter.offer_frame(rw_frame)
        assert len(captured_jobs) == 2
        assert captured_jobs[1].rgb is not rw_frame
        assert not captured_jobs[1].rgb.flags.writeable
        expected_pixel = int(captured_jobs[1].rgb[400, 600, 0])
        rw_frame[:] = 0
        assert int(captured_jobs[1].rgb[400, 600, 0]) == expected_pixel
    finally:
        presenter.close()


def test_shared_hand_reader_singleflight_concurrent_dedup_and_no_dirty_hits(qt_app) -> None:
    reader = HandReader()
    ro_frame_a = _build_720p_turn_frame([0], read_only=True)
    ro_frame_b = _build_720p_turn_frame([2], read_only=True)

    orig_uncached = reader._read_uncached
    uncached_calls = 0
    call_lock = threading.Lock()
    entered = threading.Event()
    release = threading.Event()

    def gated_uncached(frame: np.ndarray):
        nonlocal uncached_calls
        with call_lock:
            uncached_calls += 1
            idx = uncached_calls
        if idx == 1:
            entered.set()
            release.wait(timeout=2.0)
        return orig_uncached(frame)

    reader._read_uncached = gated_uncached  # type: ignore[method-assign]
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut1 = pool.submit(reader.read, ro_frame_a)
        assert entered.wait(timeout=2.0)
        fut2 = pool.submit(reader.read, ro_frame_a)
        # Allow follower thread to block on the singleflight Event before releasing leader.
        time.sleep(0.03)
        release.set()
        res1 = fut1.result(timeout=4.0)
        res2 = fut2.result(timeout=4.0)

    assert uncached_calls == 1
    assert res1 is res2
    assert res1.readable
    assert [i for i, c in enumerate(res1.cards) if c.raised] == [0]

    # Distinct read-only frame MUST NOT hit previous frame's cache entry.
    res_b = reader.read(ro_frame_b)
    assert uncached_calls == 2
    assert res_b.readable
    assert [i for i, c in enumerate(res_b.cards) if c.raised] == [2]

    # Mutable buffer mutated in-place MUST always bypass cache and never return stale cards.
    rw_frame = _build_720p_turn_frame([1], read_only=False)
    assert rw_frame.flags.writeable
    res_rw1 = reader.read(rw_frame)
    assert uncached_calls == 3
    assert [i for i, c in enumerate(res_rw1.cards) if c.raised] == [1]

    # Mutate the exact same array object in-place to lift card 3 instead of card 1.
    rw_replacement = _build_720p_turn_frame([3], read_only=False)
    rw_frame[:] = rw_replacement
    res_rw2 = reader.read(rw_frame)
    assert uncached_calls == 4
    assert [i for i, c in enumerate(res_rw2.cards) if c.raised] == [3]

    # Cache deque stays bounded to maxlen=2 and holds direct frame object references.
    assert reader._cache.maxlen == 2
    ro_frame_c = _build_720p_turn_frame([4], read_only=True)
    reader.read(ro_frame_c)
    assert len(reader._cache) == 2
    assert any(entry.frame is ro_frame_b for entry in reader._cache)
    assert any(entry.frame is ro_frame_c for entry in reader._cache)


def test_locate_table_bounds_reused_once_across_hand_and_buttons_bit_exact(
    qt_app, monkeypatch
) -> None:
    hand_mod._BOUNDS_CACHE.clear()
    rematch_mod._CONTENT_BOX_CACHE.clear()

    ro_frame = _build_720p_turn_frame([0, 2], read_only=True)
    rw_reference = np.array(ro_frame, copy=True)
    assert rw_reference.flags.writeable

    reader = HandReader()
    buttons_detector = PlayButtonDetector()
    rematch_detector = RematchDetector()

    # Baseline outputs from uncached mutable frame
    expected_hand = HandReader().read(rw_reference)
    expected_buttons = PlayButtonDetector().detect(rw_reference)
    expected_captain = rematch_detector.detect_teammate_captain(rw_reference)
    expected_scene = rematch_detector.detect_for_autoplay(rw_reference)

    orig_bounds = hand_mod._locate_table_bounds_uncached
    bounds_calls = 0

    def counting_bounds(frame: np.ndarray):
        nonlocal bounds_calls
        bounds_calls += 1
        return orig_bounds(frame)

    monkeypatch.setattr(hand_mod, "_locate_table_bounds_uncached", counting_bounds)

    orig_content_box = rematch_mod._content_box_uncached
    content_box_calls = 0

    def counting_content_box(frame: np.ndarray):
        nonlocal content_box_calls
        content_box_calls += 1
        return orig_content_box(frame)

    monkeypatch.setattr(rematch_mod, "_content_box_uncached", counting_content_box)

    actual_hand = reader.read(ro_frame)
    actual_buttons = buttons_detector.detect(ro_frame)
    assert bounds_calls == 1
    assert actual_hand == expected_hand
    assert actual_buttons == expected_buttons

    actual_captain = rematch_detector.detect_teammate_captain(ro_frame)
    actual_scene = rematch_detector.detect_for_autoplay(ro_frame)
    assert content_box_calls == 1
    assert actual_captain == expected_captain
    assert actual_scene == expected_scene


def test_viewmodel_deduplicates_advice_validation_and_submit_avoids_roundtrip(
    qt_app, tmp_path, monkeypatch
) -> None:
    class _NoopSource:
        class _Sig:
            def connect(self, *_a, **_kw):
                pass

            def disconnect(self, *_a, **_kw):
                pass

        frame = _Sig()
        waiting = _Sig()
        captured = _Sig()

        def start(self):
            pass

        def stop(self):
            pass

        def discard_pending(self):
            pass

        def add_demand_predicate(self, _p):
            pass

        def remove_demand_predicate(self, _p):
            pass

    paths = {
        "data_dir": tmp_path / "data",
        "exports_dir": tmp_path / "exports",
        "root_dir": tmp_path,
    }
    paths["data_dir"].mkdir()
    paths["exports_dir"].mkdir()

    vm = GuanceViewModel()
    src_obj = _NoopSource()
    hand_session = install_hand_review(
        vm,
        paths,
        source_factory=lambda _o: src_obj,
        store_factory=lambda _p: None,
    )
    autoplay = AutoPlaySession(
        vm,
        src_obj,
        AutoPlayEngine(),
        HandReader(),
        PlayButtonDetector(),
        lambda *_a: None,
        lambda *_a, **_kw: None,
    )

    try:
        vm.apply_status({"phase": "ready", "running": True, "connected": True})
        hand = (0x35, 0x135, 0x4B)
        history = (PublicAction(1, 0, "pass"), PublicAction(2, 1, "pass"))
        view = CanonicalPublicGameView(
            "s-dedup",
            "g-dedup",
            5,
            my_seat=0,
            current_seat=0,
            first_seat=0,
            partner_seat=2,
            level=7,
            trick=1,
            hand=hand,
            remaining=(3, 27, 27, 27),
            public_history=history,
            free_lead=True,
        )
        facts = DeclaredFacts(
            DECLARED_FACTS_SCHEMA,
            CurrentWinningDeclarationFact("absent"),
            (ActionDeclarationFact(1, "absent"), ActionDeclarationFact(2, "absent")),
            "live_capture",
            "known",
            "known",
            True,
            True,
        )
        result = CanonicalAdviceResult(
            *view.key,
            "req-dedup",
            provider="danks_v3",
            model_version="v3",
            score_kind="logit",
            candidates=(
                AdviceCandidate((0x4B,), "single", "单张", 1.0, (11,), "logit", {}, 1, "declared"),
            ),
        )
        source_payload = {
            "view": view.to_dict(),
            "result": result.to_dict(),
            "declared_facts": facts.to_dict(),
        }

        orig_validate = contracts_mod.validate_advice_for_view
        orig_from_dict = CanonicalPublicGameView.from_dict
        validate_calls = 0
        from_dict_calls = 0

        def counting_validate(*args, **kwargs):
            nonlocal validate_calls
            validate_calls += 1
            return orig_validate(*args, **kwargs)

        def counting_from_dict(cls, data):
            nonlocal from_dict_calls
            from_dict_calls += 1
            return orig_from_dict(data)

        monkeypatch.setattr(contracts_mod, "validate_advice_for_view", counting_validate)
        monkeypatch.setattr(
            CanonicalPublicGameView, "from_dict", classmethod(counting_from_dict)
        )

        obs = {
            "session_id": "s-dedup",
            "game_id": "g-dedup",
            "state_version": 5,
            "level": 7,
            "my_seat": 0,
            "current_seat": 0,
            "first_seat": 0,
            "trick": 1,
            "seat_confirmed": True,
            "hand": list(hand),
            "remaining": [3, 27, 27, 27],
            "history": [],
            "free_lead": True,
        }
        vm.apply_observation(obs)
        vm.apply_table_state(obs)
        validate_calls = 0
        from_dict_calls = 0

        vm.apply_advice({**result.to_dict(), "_hand_review_source": source_payload})
        assert validate_calls == 1
        assert from_dict_calls == 1
        assert hand_session.presenter.snapshot["reason"] == "waiting_frame"
        assert autoplay._active_view == view

        # Clearing advice synchronously invalidates the cached parsed tuple.
        vm.clear_advice("turn_changed")
        assert vm._hand_source_cache is None

        # Direct unvalidated calls to LiveHandPresenter.set_context preserve rejection contracts.
        bad_result = replace(result, request_id="req-bad-card", candidates=(
            AdviceCandidate((0x4D,), "single", "单张", 1.0, (13,), "logit", {}, 1, "declared"),
        ))
        hand_session.presenter.set_context(view.to_dict(), bad_result.to_dict())
        assert hand_session.presenter.snapshot["reason"] == "invalid_context"

        empty_result = replace(result, request_id="req-empty", candidates=())
        hand_session.presenter.set_context(view, empty_result)
        assert hand_session.presenter.snapshot["reason"] == "no_candidates"
    finally:
        autoplay.close()
        hand_session.close()

    # Verify InferenceClient.submit performs 0 from_dict round-trips and 1 to_dict serialization.
    class _NoStartClient(InferenceClient):
        def start(self) -> None:
            pass

    statuses = []
    client = _NoStartClient(
        tmp_path / "synthetic.npz",
        on_result=lambda _r: None,
        on_status=statuses.append,
    )
    try:
        orig_view_to_dict = CanonicalPublicGameView.to_dict
        orig_facts_to_dict = DeclaredFacts.to_dict
        to_dict_calls = 0
        facts_to_dict_calls = 0
        from_dict_calls = 0

        def counting_to_dict(self):
            nonlocal to_dict_calls
            to_dict_calls += 1
            return orig_view_to_dict(self)

        def counting_facts_to_dict(self):
            nonlocal facts_to_dict_calls
            facts_to_dict_calls += 1
            return orig_facts_to_dict(self)

        monkeypatch.setattr(CanonicalPublicGameView, "to_dict", counting_to_dict)
        monkeypatch.setattr(DeclaredFacts, "to_dict", counting_facts_to_dict)

        req_v2 = PublicRecommendationRequestV2(
            RequestIdentity("", view.session_id, view.game_id, view.state_version),
            view,
            facts,
        )
        req_id = client.submit(req_v2)
        assert req_id is not None
        assert from_dict_calls == 0
        assert to_dict_calls == 1
        assert facts_to_dict_calls == 1
        queued = client._requests.get_nowait()
        assert len(queued) == 5
        assert queued[4]["observation"]["game_id"] == "g-dedup"
        assert queued[4]["declared_facts"]["schema"] == DECLARED_FACTS_SCHEMA

        # Invalid view still fails closed with exact error code and 0 queued items.
        bad_req = PublicRecommendationRequest(
            RequestIdentity("", view.session_id, view.game_id, view.state_version),
            replace(view, visibility="private"),
        )
        assert client.submit(bad_req) is None
        assert client._requests.qsize() == 0
        assert statuses[-1]["error_code"] == "MODEL_INPUT_UNSUPPORTED"
    finally:
        client.close()


def test_package_assets_rejects_dead_qt_pyds_and_keeps_required_qt_dlls(tmp_path) -> None:
    from pathlib import Path
    import subprocess
    import sys

    assert not allowed_qt_or_media_file(PurePosixPath("PySide6/QtOpenGL.pyd"), hand_review=True)
    assert not allowed_qt_or_media_file(PurePosixPath("PySide6/QtOpenGL.pyd"), hand_review=False)
    assert not allowed_qt_or_media_file(PurePosixPath("PySide6/QtNetwork.pyd"), hand_review=True)
    assert not allowed_qt_or_media_file(PurePosixPath("PySide6/QtNetwork.pyd"), hand_review=False)

    assert allowed_qt_or_media_file(PurePosixPath("PySide6/Qt6OpenGL.dll"), hand_review=True)
    assert allowed_qt_or_media_file(PurePosixPath("PySide6/Qt6OpenGL.dll"), hand_review=False)
    assert allowed_qt_or_media_file(PurePosixPath("PySide6/Qt6Network.dll"), hand_review=True)
    assert allowed_qt_or_media_file(PurePosixPath("PySide6/Qt6Network.dll"), hand_review=False)
    assert allowed_qt_or_media_file(PurePosixPath("PySide6/Qt6Multimedia.dll"), hand_review=True)
    assert allowed_qt_or_media_file(PurePosixPath("PySide6/QtMultimedia.pyd"), hand_review=True)
    assert allowed_qt_or_media_file(
        PurePosixPath("PySide6/plugins/multimedia/ffmpegmediaplugin.dll"), hand_review=True
    )

    # Verify qt_runtime_hook + full QML & QWindowCapture startup when QtOpenGL.pyd / QtNetwork.pyd are stripped.
    root = Path(__file__).resolve().parents[2]
    fake_meipass = tmp_path / "meipass"
    (fake_meipass / "PySide6").mkdir(parents=True)
    hook_path = root / "scripts" / "qt_runtime_hook.py"
    probe = f"""
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["GUANCE_DATA_DIR"] = {str(tmp_path / "guance_data")!r}
sys.path.insert(0, {str(root / "src")!r})

class _BlockStrippedQtPyds:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("PySide6.QtOpenGL", "PySide6.QtNetwork"):
            raise ModuleNotFoundError(fullname, name=fullname)
        return None

sys.meta_path.insert(0, _BlockStrippedQtPyds())
sys._MEIPASS = {str(fake_meipass)!r}
hook = {str(hook_path)!r}
exec(compile(open(hook, encoding="utf-8").read(), hook, "exec"), {{}})

from PySide6.QtMultimedia import QMediaCaptureSession, QVideoSink, QWindowCapture
from guance.__main__ import main
cap, sess, sink = QWindowCapture(), QMediaCaptureSession(), QVideoSink()
sess.setWindowCapture(cap)
sess.setVideoSink(sink)
sys.argv = ["guance", "--demo", "--exit-after", "0.5"]
raise SystemExit(main())
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
