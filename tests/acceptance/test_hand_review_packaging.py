"""Phase 1 build gates for the Windows hand-review dependency closure."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from uuid import uuid4

import pytest

from scripts import build_release as build

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="Windows wheel and PE layout")
FFMPEG = {"avcodec-61.dll", "avformat-61.dll", "avutil-59.dll", "swresample-5.dll", "swscale-8.dll"}
PLUGIN = "PySide6/plugins/multimedia/ffmpegmediaplugin.dll"
GLYPHS = "guance/infrastructure/vision/hand_glyphs.json"
REMATCH = "guance/infrastructure/vision/rematch_templates.json"
PLAY_BUTTONS = "guance/infrastructure/vision/play_button_templates.json"


@pytest.mark.parametrize("clean", [False, True])
def test_rules_can_come_from_another_release_but_not_from_selected_output(tmp_path, clean):
    dist = tmp_path / "release"
    rules = dist / "Guance/_internal/danks_runtime/rules"
    work = tmp_path / "work"
    with pytest.raises(RuntimeError, match="rules source overlaps"):
        build._validate_rules_output(rules, dist, work, clean=clean)
    build._validate_rules_output(rules, tmp_path / "candidate", work, clean=clean)


def test_danks_profile_rejects_self_consistent_substitute_weights(tmp_path):
    from hashlib import sha256

    artifact = tmp_path / "weights.pt"
    artifact.write_bytes(b"substitute")
    digest = sha256(artifact.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "provider": "danks_v3", "runtime": "torch",
        "artifact": artifact.name, "artifact_sha256": digest,
    }), encoding="utf-8")
    (tmp_path / "SHA256SUMS").write_text(f"{digest}  {artifact.name}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unexpected DanKS checkpoint identity"):
        build._validate_danks_bundle(tmp_path)


def _spec_options(tmp_path, monkeypatch, profile, exclude_capture):
    """Execute the production spec up to Analysis. Do not freeze the application."""
    from PyInstaller.building import build_main

    tree = tmp_path / "source"
    for name in ("src/guance/presentation/qml/Main.qml", "scripts/qt_runtime_hook.py",
                 "app.ico", "runtime/mitmproxy/mitmdump.exe", "runtime/mitmproxy/addon.py",
                 "src/" + GLYPHS, "src/" + REMATCH, "src/" + PLAY_BUTTONS):
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (tree / "runtime/mitmproxy/_internal").mkdir(parents=True, exist_ok=True)
    env = build._build_environment(exclude_capture_runtime=exclude_capture, profile=profile)
    monkeypatch.setenv(build.BUILD_PROFILE_ENV, env[build.BUILD_PROFILE_ENV])
    if exclude_capture:
        monkeypatch.setenv(build.CAPTURE_RUNTIME_ENV, env[build.CAPTURE_RUNTIME_ENV])
    else:
        monkeypatch.delenv(build.CAPTURE_RUNTIME_ENV, raising=False)

    class BeforeAnalysis(Exception):
        pass

    def record(scripts, **options):
        raise BeforeAnalysis(options)

    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.setattr(build_main, "Analysis", record)
    with pytest.raises(BeforeAnalysis) as stopped:
        runpy.run_path(str(ROOT / "Guance.spec"), init_globals={"SPECPATH": str(tree)})
    return stopped.value.args[0]


@WINDOWS
@pytest.mark.parametrize(("profile", "exclude_capture", "enabled"), [
    ("default", False, False), ("marvel-gpu", True, False),
    ("danks-cpu", True, True), ("danks-cpu", False, True),
])
def test_spec_inputs_and_lazy_imports_follow_profile(tmp_path, monkeypatch, profile, exclude_capture, enabled):
    monkeypatch.setenv(build.BUILD_PROFILE_ENV, "inherited-wrong-profile")
    options = _spec_options(tmp_path, monkeypatch, profile, exclude_capture)
    binaries = {(Path(dest) / Path(src).name).as_posix() for src, dest in options["binaries"]}
    datas = {(Path(dest) / Path(src).name).as_posix() for src, dest in options["datas"]}
    media = {PLUGIN, "PySide6/Qt6Multimedia.dll", *(f"PySide6/{name}" for name in FFMPEG)}
    assert binaries & media == (media if enabled else set())
    assert (GLYPHS in datas) is enabled
    assert (REMATCH in datas) is enabled
    assert (PLAY_BUTTONS in datas) is enabled
    lazy = {"cv2", "PySide6.QtMultimedia", "win32gui", "guance.presentation.live_hand",
            "guance.infrastructure.vision.hand", "guance.infrastructure.vision.window"}
    if enabled:
        assert lazy <= set(options["hiddenimports"])
        assert not lazy.intersection(options["excludes"])
    else:
        assert {"cv2", "PySide6.QtMultimedia"} <= set(options["excludes"])
    assert "PySide6.QtMultimediaWidgets" in options["excludes"]
    assert "PySide6.QtQuickControls2" in options["hiddenimports"]


@WINDOWS
def test_ffmpeg_manifest_matches_installed_plugin_pe_imports():
    import pefile

    sources = build.hand_review_sources(ROOT)
    with pefile.PE(str(sources[PLUGIN]), fast_load=True) as pe:
        pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
        imports = {entry.dll.decode().lower() for entry in pe.DIRECTORY_ENTRY_IMPORT}
    actual = {name for name in imports if name.startswith(("avcodec-", "avformat-", "avutil-", "sw"))}
    assert actual == FFMPEG
    assert {sources[f"PySide6/{name}"].name for name in actual} == actual


@WINDOWS
def test_release_and_phase8_validate_exact_files_and_profiles(tmp_path):
    from scripts.run_phase8_package_acceptance import _hand_review_report

    internal = tmp_path / "_internal"
    (internal / "danks_runtime").mkdir(parents=True)
    assert _hand_review_report(internal, "danks-cpu")["status"] == "failed"
    for name, source in build.hand_review_sources(ROOT).items():
        target = internal / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    build.validate_hand_review_package(ROOT, internal, enabled=True)
    assert _hand_review_report(internal, None) == {"required": True, "status": "passed"}
    assert _hand_review_report(internal, "default")["status"] == "failed"
    with pytest.raises(RuntimeError, match="excluded Qt/hand-review"):
        build.validate_hand_review_package(ROOT, internal, enabled=False)
    for name in ("PySide6/plugins/multimedia/windowsmediaplugin.dll", "avcodec-61.dll",
                 "PySide6/Qt6MultimediaWidgets.dll", "cv2/opencv_videoio_ffmpeg4130_64.dll"):
        extra = internal / name
        extra.touch()
        with pytest.raises(RuntimeError, match="excluded Qt/hand-review"):
            build.validate_hand_review_package(ROOT, internal, enabled=True)
        extra.unlink()
    for name in (PLUGIN, "PySide6/swscale-8.dll", "cv2/config-3.py", "win32/win32gui.pyd"):
        path = internal / name
        other = tmp_path / "file-outside-package"
        path.rename(other)
        assert name in _hand_review_report(internal, "danks-cpu")["error"]
        other.rename(path)
    (internal / GLYPHS).write_text("{}", encoding="utf-8")
    assert "differs from build input" in _hand_review_report(internal, None)["error"]


def _dependency_probe():
    """Also runs as a standalone entry in an isolated dependency-only onedir."""
    import ctypes
    from ctypes import wintypes
    from importlib.resources import files
    import json
    from pathlib import Path
    import sys

    import cv2
    import numpy as np
    import PySide6
    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QColor, QImage
    from PySide6.QtMultimedia import QMediaCaptureSession, QVideoFrame, QVideoSink, QWindowCapture
    from PySide6.QtWidgets import QApplication
    import pywintypes
    import win32gui
    from guance.infrastructure.vision.glyphs import _bank
    from guance.infrastructure.vision.hand import HandReader
    from guance.infrastructure.vision.window import image_rgb

    app = QApplication([])
    capture = QWindowCapture()
    session = QMediaCaptureSession()
    sink = QVideoSink()
    session.setWindowCapture(capture)
    session.setVideoSink(sink)
    assert session.windowCapture() is capture and session.videoSink() is sink
    assert capture.error() == QWindowCapture.Error.NoError
    picture = QImage(71, 32, QImage.Format.Format_RGB888)
    picture.fill(QColor(19, 115, 190))
    sink.setVideoFrame(QVideoFrame(picture))
    rgb = image_rgb(sink.videoFrame().toImage())
    assert rgb.shape == (32, 71, 3)
    assert np.all(rgb == (19, 115, 190)) and cv2.mean(rgb)[:3] == (19, 115, 190)
    assert HandReader().read(rgb).wait_reason == "waiting_table"
    bank = _bank()
    assert {"rank", "suit", "joker"} == set(bank)
    templates = sum(len(bits) for _, labels in bank.values() for bits, counts in labels.values())
    assert templates > 0

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel.GetModuleHandleW.restype = wintypes.HMODULE
    kernel.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    kernel.GetModuleFileNameW.restype = wintypes.DWORD
    qt = Path(PySide6.__file__).resolve().parent
    for name in ("plugins/multimedia/ffmpegmediaplugin.dll", "Qt6Multimedia.dll",
                 "avcodec-61.dll", "avformat-61.dll", "avutil-59.dll", "swresample-5.dll", "swscale-8.dll"):
        handle = kernel.GetModuleHandleW(Path(name).name)
        buf = ctypes.create_unicode_buffer(32768)
        assert handle and kernel.GetModuleFileNameW(handle, buf, len(buf)), name
        assert Path(buf.value).resolve() == (qt / name).resolve(), name
    assert not kernel.GetModuleHandleW("windowsmediaplugin.dll")
    if getattr(sys, "frozen", False):
        base = Path(sys._MEIPASS).resolve()
        glyph = files("guance.infrastructure.vision").joinpath("hand_glyphs.json")
        for path in (qt, cv2._native.__file__, win32gui.__file__, pywintypes.__file__, str(glyph)):
            assert Path(path).resolve().is_relative_to(base), path

    live_frame = False
    if len(sys.argv) == 2:
        from guance.infrastructure.vision import window

        # Enumerate only for this run's unique title. The target's pixels are
        # synthetic. The production source owns all capture/session lifecycle.
        window.game_title = lambda name: name == sys.argv[1]
        source = window.GameWindowSource()

        def receive(frame):
            nonlocal live_frame
            center = frame[frame.shape[0] // 2, frame.shape[1] // 2].astype(int)
            if max(abs(center - (19, 115, 190))) <= 10:
                live_frame = True
                app.quit()

        source.frame.connect(receive)
        QTimer.singleShot(400, source.start)
        QTimer.singleShot(10000, app.quit)
        app.exec()
        source.stop()
        assert live_frame, "no matching native frame from the test-owned window"
    print(json.dumps({"backend": "ffmpeg", "templates": templates, "platform": app.platformName(),
                      "opencv": cv2.__version__, "frame_rgb": list(rgb.shape), "live_frame": live_frame}))


def _target_window():
    import sys
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication, QLabel, QWidget

    app = QApplication([])
    widget = QWidget()
    widget.setWindowTitle(sys.argv[1])
    widget.resize(520, 310)
    widget.setStyleSheet("background: rgb(19,115,190)")
    widget.setAttribute(Qt.WA_ShowWithoutActivating)
    label = QLabel("Test", widget)
    timer = QTimer()
    timer.timeout.connect(lambda: label.setVisible(not label.isVisible()))
    timer.start(100)
    widget.show()
    QTimer.singleShot(20000, app.quit)
    app.exec()


def _clean_env():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "QT_", "QML", "GUANCE_"))}
    windows = Path(os.environ["SystemRoot"])
    env.update(PATH=os.pathsep.join(map(str, (windows / "System32", windows))),
               PYTHONDONTWRITEBYTECODE="1", QT_QPA_PLATFORM="windows")
    return env


@WINDOWS
def test_installed_backend_template_and_frame_smoke(tmp_path):
    source = f"import sys\nsys.path.insert(0, {str(ROOT / 'src')!r})\n"
    source += inspect.getsource(_dependency_probe) + "\n_dependency_probe()\n"
    process = subprocess.run([sys.executable, "-B", "-c", source], cwd=tmp_path, env=_clean_env(),
                             capture_output=True, timeout=25, text=True)
    assert process.returncode == 0, process.stderr
    report = json.loads(process.stdout)
    assert report["backend"] == "ffmpeg" and report["templates"] == 141
    assert report["frame_rgb"] == [32, 71, 3]


@WINDOWS
def test_lightweight_profile_qml_startup_with_vision_modules_unavailable(tmp_path):
    source = """
import sys
class WithoutVision:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ('cv2', 'PySide6.QtMultimedia'):
            raise ModuleNotFoundError(fullname, name=fullname)
sys.meta_path.insert(0, WithoutVision())
from guance.presentation.live_hand import LiveHandPresenter
from guance.__main__ import main
raise SystemExit(main())
"""
    env = _clean_env()
    env.update(PYTHONPATH=str(ROOT / "src"), GUANCE_DATA_DIR=str(tmp_path / "data"),
               QT_QPA_PLATFORM="offscreen", QT_QUICK_BACKEND="software")
    report = tmp_path / "qml.json"
    result = subprocess.run([sys.executable, "-B", "-c", source, "--frozen-smoke",
                             "--smoke-report", str(report)], cwd=tmp_path, env=env,
                            capture_output=True, text=True, errors="replace", timeout=25)
    assert result.returncode == 0, result.stderr
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["status"] == "passed" and payload["main_window_created"]


@WINDOWS
@pytest.mark.windows_integration
@pytest.mark.skipif(os.environ.get("GUANCE_TEST_FROZEN_HAND_REVIEW") != "1",
                    reason="set GUANCE_TEST_FROZEN_HAND_REVIEW=1 to freeze the dependency probe")
def test_frozen_dependencies_launch_without_source_or_developer_path(tmp_path, monkeypatch):
    options = _spec_options(tmp_path, monkeypatch, "danks-cpu", True)
    entry = tmp_path / "probe.py"
    entry.write_text(inspect.getsource(_dependency_probe) + "\n_dependency_probe()\n", encoding="utf-8")
    # Exercise the real Qt plugin/DLL entries, OpenCV hook and Windows DLL
    # runtime hook. This small EXE has no Guance GUI, model, or capture helper.
    media = {*FFMPEG, "Qt6Multimedia.dll", "ffmpegmediaplugin.dll"}
    binaries = [(src, dest) for src, dest in options["binaries"] if Path(src).name in media]
    datas = [(str(ROOT / "src" / GLYPHS), str(Path(GLYPHS).parent))]
    excludes = [*options["excludes"], "torch", "matplotlib", "pandas", "scipy", "tensorflow",
                "IPython", "PyQt5", "PyQt6", "PySide6.QtQuick", "PySide6.QtQml"]
    spec = tmp_path / "VisionDependencies.spec"
    spec.write_text(f"""
from pathlib import PurePosixPath
import sys
sys.path.insert(0, {str(ROOT)!r})
from scripts.build_release import allowed_qt_or_media_file
a = Analysis([{str(entry)!r}], pathex=[{str(ROOT / 'src')!r}],
             binaries={binaries!r}, datas={datas!r}, excludes={excludes!r},
             runtime_hooks=[{str(ROOT / 'scripts/qt_runtime_hook.py')!r}])
def allowed(entry):
    return allowed_qt_or_media_file(PurePosixPath(entry[0].replace(chr(92), '/')), hand_review=True)
a.binaries = [entry for entry in a.binaries if allowed(entry)]
a.datas = [entry for entry in a.datas if allowed(entry)]
exe = EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name='VisionDependencies',
          console=True, upx=False)
COLLECT(exe, a.binaries, a.datas, name='VisionDependencies', upx=False)
""", encoding="utf-8")
    env = build._build_environment(exclude_capture_runtime=True, profile="danks-cpu")
    env.update(PYINSTALLER_CONFIG_DIR=str(tmp_path / "cache"), PYTHONDONTWRITEBYTECODE="1")
    freeze = subprocess.run([sys.executable, "-B", "-m", "PyInstaller", "--log-level", "WARN",
                             str(spec)], cwd=tmp_path, env=env, capture_output=True,
                            text=True, errors="replace", timeout=300)
    assert freeze.returncode == 0, freeze.stderr[-4000:]
    package = tmp_path / "dist/VisionDependencies"
    build.validate_hand_review_package(ROOT, package / "_internal", enabled=True)
    clean = tmp_path / "empty"
    clean.mkdir()
    title = f"Guance packaging {uuid4().hex}"
    window = inspect.getsource(_target_window) + "\n_target_window()\n"
    with subprocess.Popen([sys.executable, "-B", "-c", window, title], cwd=clean, env=_clean_env()) as child:
        try:
            result = subprocess.run([str(package / "VisionDependencies.exe"), title], cwd=clean,
                                    env=_clean_env(), capture_output=True, text=True,
                                    errors="replace", timeout=30)
        finally:
            child.terminate()
    assert result.returncode == 0, result.stderr[-4000:]
    report = json.loads(result.stdout)
    assert report["templates"] == 141 and report["live_frame"] is True


def test_slim_filters_exclude_duplicate_torch_dev_deps_and_unused_qt_payload(tmp_path, monkeypatch):
    from pathlib import PurePosixPath

    # Qt/non-runtime slimming filter checks
    assert not build.allowed_qt_or_media_file(PurePosixPath("PySide6/opengl32sw.dll"), hand_review=True)
    assert not build.allowed_qt_or_media_file(PurePosixPath("PySide6/translations/qtbase_de.qm"), hand_review=True)
    assert build.allowed_qt_or_media_file(PurePosixPath("PySide6/translations/qtbase_zh_CN.qm"), hand_review=True)
    assert build.allowed_qt_or_media_file(PurePosixPath("PySide6/translations/qtbase_en.qm"), hand_review=True)
    assert not build.allowed_qt_or_media_file(PurePosixPath("PySide6/qml/QtQuick/plugins.qmltypes"), hand_review=True)
    assert not build.allowed_qt_or_media_file(PurePosixPath("Pythonwin/mfc140u.dll"), hand_review=True)
    assert not build.allowed_qt_or_media_file(PurePosixPath("win32com/shell/shell.pyd"), hand_review=True)
    assert not build.allowed_qt_or_media_file(PurePosixPath("libcrypto-3-x64.dll"), hand_review=True)
    assert build.allowed_qt_or_media_file(PurePosixPath("libcrypto-3.dll"), hand_review=True)

    # DanKS site-packages slimming filter checks
    assert build._skip_danks_runtime_file("torch", Path("_inductor/ir.py"))
    assert build._skip_danks_runtime_file("torch", Path("_dynamo/eval_frame.py"))
    assert build._skip_danks_runtime_file("torch", Path("onnx/utils.py"))
    assert build._skip_danks_runtime_file("torch", Path("testing/_internal/common_methods_invocations.py"))
    assert not build._skip_danks_runtime_file("torch", Path("testing/_internal/common_dtype.py"))
    assert build._skip_danks_runtime_file("sympy", Path("physics/quantum/tests/test_spin.py"))
    assert build._skip_danks_runtime_file("sympy", Path("polys/benchmarks/bench_solvers.py"))
    assert build._skip_danks_runtime_file("torchgen", Path("packaged/ATen/native/native_functions.yaml"))
    assert not build._skip_danks_runtime_file("torch", Path("lib/torch_cpu.dll"))
    assert not build._skip_danks_runtime_file("torch", Path("nn/modules/linear.py"))
    assert not build._skip_danks_runtime_file("sympy", Path("__init__.py"))

    # Spec excludes duplicate torch + dev packages cleanly
    if sys.platform == "win32":
        options = _spec_options(tmp_path, monkeypatch, "danks-cpu", True)
        excluded = set(options["excludes"])
        assert {"torch", "torchgen", "sympy", "mpmath", "PIL", "lxml", "pytest", "Pythonwin", "win32com"} <= excluded
