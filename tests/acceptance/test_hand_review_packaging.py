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
    monkeypatch.delenv(build.CATALOG_BUNDLES_ENV, raising=False)
    monkeypatch.delenv(build.EXCLUDE_LEGACY_MODEL_ENV, raising=False)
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
    ("danks-onnx", True, True), ("danks-onnx", False, True),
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
    lazy = {"cv2", "PySide6.QtMultimedia", "win32gui", "win32timezone", "guance.presentation.live_hand",
            "guance.infrastructure.vision.hand", "guance.infrastructure.vision.window"}
    if enabled:
        assert lazy <= set(options["hiddenimports"])
        assert not lazy.intersection(options["excludes"])
    else:
        assert {"cv2", "PySide6.QtMultimedia"} <= set(options["excludes"])
    assert "PySide6.QtMultimediaWidgets" in options["excludes"]
    assert {"onnxruntime", "onnx"} <= set(options["excludes"])
    assert "importlib.metadata" in options["hiddenimports"]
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
    from PySide6.QtGui import QColor, QGuiApplication, QImage
    from PySide6.QtMultimedia import QMediaCaptureSession, QVideoFrame, QVideoSink, QWindowCapture
    import pywintypes
    import win32gui
    from guance.infrastructure.vision.glyphs import _bank
    from guance.infrastructure.vision.hand import HandReader
    from guance.infrastructure.vision.window import image_rgb

    app = QGuiApplication([])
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
        assert {"torch", "torchgen", "sympy", "mpmath", "onnxruntime", "onnx", "PIL", "lxml", "pytest", "Pythonwin", "win32com"} <= excluded


def _make_danks_catalog_bundle(bundle_dir: Path, *, runtime: str) -> Path:
    from hashlib import sha256

    ext = "onnx" if runtime == "onnx" else "pt"
    weights = bundle_dir / "weights" / f"actor.{ext}"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(f"synthetic-{runtime}-payload".encode("utf-8"))
    digest = sha256(weights.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 2,
        "model_id": bundle_dir.name,
        "provider": "danks_v3",
        "backend": runtime,
        "runtime": runtime,
        "artifact": f"weights/actor.{ext}",
        "artifact_format": ext,
        "artifact_sha256": digest,
        "runtime_contract": "danks.declared-facts.v1",
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (bundle_dir / "SHA256SUMS").write_text(f"{digest}  weights/actor.{ext}\n", encoding="utf-8")
    return bundle_dir


def _spec_options_with_tree(tree: Path, monkeypatch, *, profile: str, exclude_capture: bool = True,
                            catalog_bundles: tuple[Path, ...] = ()):
    from PyInstaller.building import build_main

    for name in ("src/guance/presentation/qml/Main.qml", "scripts/qt_runtime_hook.py",
                 "app.ico", "runtime/mitmproxy/mitmdump.exe", "runtime/mitmproxy/addon.py",
                 "src/" + GLYPHS, "src/" + REMATCH, "src/" + PLAY_BUTTONS):
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.touch()
    (tree / "runtime/mitmproxy/_internal").mkdir(parents=True, exist_ok=True)
    env = build._build_environment(
        exclude_capture_runtime=exclude_capture, profile=profile, catalog_bundles=catalog_bundles,
    )
    monkeypatch.setenv(build.BUILD_PROFILE_ENV, env[build.BUILD_PROFILE_ENV])
    monkeypatch.delenv(build.EXCLUDE_LEGACY_MODEL_ENV, raising=False)
    if exclude_capture:
        monkeypatch.setenv(build.CAPTURE_RUNTIME_ENV, env[build.CAPTURE_RUNTIME_ENV])
    else:
        monkeypatch.delenv(build.CAPTURE_RUNTIME_ENV, raising=False)
    if catalog_bundles:
        monkeypatch.setenv(build.CATALOG_BUNDLES_ENV, env[build.CATALOG_BUNDLES_ENV])
    else:
        monkeypatch.delenv(build.CATALOG_BUNDLES_ENV, raising=False)

    class BeforeAnalysis(Exception):
        pass

    def record(scripts, **options):
        raise BeforeAnalysis(options)

    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.setattr(build_main, "Analysis", record)
    with pytest.raises(BeforeAnalysis) as stopped:
        runpy.run_path(str(ROOT / "Guance.spec"), init_globals={"SPECPATH": str(tree)})
    return stopped.value.args[0]


def test_danks_onnx_constants_and_spec_ast_hidden_imports():
    import ast

    assert build.PROFILE_DANKS_ONNX == "danks-onnx"
    assert build.HAND_REVIEW_PROFILES == frozenset({"danks-cpu", "danks-onnx"})
    assert build.bundle_provider_runtimes("danks-onnx")["danks_v3"] == ("onnx", 2)
    assert build.bundle_provider_runtimes("danks-cpu")["danks_v3"] == ("torch", 2)
    tree = ast.parse((ROOT / "Guance.spec").read_text(encoding="utf-8"))
    values = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(target, "id", None) == "TARGET_HIDDEN_IMPORTS" for target in node.targets):
            values = ast.literal_eval(node.value)
    assert values is not None
    assert "importlib.metadata" in set(values)


@WINDOWS
def test_danks_onnx_spec_bidirectional_bundle_isolation(tmp_path, monkeypatch):
    tree = tmp_path / "source"
    pt_bundle = _make_danks_catalog_bundle(tree / "data/models/catalog/danks-v3-pt-sample", runtime="torch")
    onnx_bundle = _make_danks_catalog_bundle(tree / "data/models/catalog/danks-v3-onnx-sample", runtime="onnx")

    # Explicit --catalog-bundle with .pt under danks-onnx MUST fail fast.
    with pytest.raises(SystemExit, match="does not accept danks_v3/torch"):
        _spec_options_with_tree(tree, monkeypatch, profile="danks-onnx", catalog_bundles=(pt_bundle,))

    # Explicit --catalog-bundle with .onnx under danks-cpu MUST fail fast.
    with pytest.raises(SystemExit, match="does not accept danks_v3/onnx"):
        _spec_options_with_tree(tree, monkeypatch, profile="danks-cpu", catalog_bundles=(onnx_bundle,))

    # Explicit --catalog-bundle with .onnx under danks-onnx succeeds.
    options = _spec_options_with_tree(tree, monkeypatch, profile="danks-onnx", catalog_bundles=(onnx_bundle,))
    datas = {(Path(dest) / Path(src).name).as_posix() for src, dest in options["datas"]}
    assert "data/models/catalog/danks-v3-onnx-sample/weights/actor.onnx" in datas
    assert not any(item.endswith(".pt") for item in datas)

    # Omitted --catalog-bundle under danks-onnx auto-scan skips .pt dirs and keeps .onnx dirs.
    options_auto = _spec_options_with_tree(tree, monkeypatch, profile="danks-onnx")
    auto_datas = {(Path(dest) / Path(src).name).as_posix() for src, dest in options_auto["datas"]}
    assert "data/models/catalog/danks-v3-onnx-sample/weights/actor.onnx" in auto_datas
    assert not any("danks-v3-pt-sample" in item for item in auto_datas)

    # Symmetric auto-scan: danks-cpu and default skip .onnx dirs and keep .pt dirs.
    for torch_profile in ("danks-cpu", "default"):
        options_torch = _spec_options_with_tree(tree, monkeypatch, profile=torch_profile)
        torch_datas = {(Path(dest) / Path(src).name).as_posix() for src, dest in options_torch["datas"]}
        assert "data/models/catalog/danks-v3-pt-sample/weights/actor.pt" in torch_datas
        assert not any("danks-v3-onnx-sample" in item for item in torch_datas)

    # Corrupt/unknown runtime value in catalog MUST fail fast (never silently skipped).
    bad_dir = tree / "data/models/catalog/danks-v3-corrupt-runtime"
    bad_dir.mkdir(parents=True)
    (bad_dir / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "provider": "danks_v3", "runtime": "corrupt",
        "artifact": "weights/a.bin", "artifact_sha256": "0" * 64,
    }), encoding="utf-8")
    for checked_profile in ("danks-onnx", "danks-cpu"):
        with pytest.raises(SystemExit, match="does not accept danks_v3/corrupt"):
            _spec_options_with_tree(tree, monkeypatch, profile=checked_profile)


@WINDOWS
def test_runtime_hook_registers_danks_onnx_capi_dll_directory(tmp_path):
    site = tmp_path / "danks_runtime" / "site-packages"
    capi = site / "onnxruntime" / "capi"
    capi.mkdir(parents=True)
    hook = ROOT / "scripts" / "qt_runtime_hook.py"
    script = (
        "import os, sys\n"
        "recorded = []\n"
        "orig_add = os.add_dll_directory\n"
        "def wrapped(path):\n"
        "    recorded.append(path)\n"
        "    return orig_add(path)\n"
        "os.add_dll_directory = wrapped\n"
        "sys.frozen = True\n"
        f"sys._MEIPASS = {str(tmp_path)!r}\n"
        f"hook = {str(hook)!r}\n"
        "exec(compile(open(hook, encoding='utf-8').read(), hook, 'exec'))\n"
        f"assert {str(site)!r} in sys.path and sys.path[0] != {str(site)!r}\n"
        f"assert {str(capi)!r} in recorded, recorded\n"
        f"assert {str(capi)!r} in os.environ['PATH'].split(os.pathsep)\n"
        "print('ORT_HOOK_OK')\n"
    )
    result = subprocess.run([sys.executable, "-I", "-B", "-c", script],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "ORT_HOOK_OK" in result.stdout


def _fake_ort_site(site: Path) -> tuple[Path, Path]:
    ort_root = site / "onnxruntime"
    capi = ort_root / "capi"
    capi.mkdir(parents=True)
    for name in ("__init__.py", "LICENSE", "ThirdPartyNotices.txt", "Privacy.md"):
        (ort_root / name).write_text(f"# {name}\n", encoding="utf-8")
    (capi / "__init__.py").write_text("", encoding="utf-8")
    (capi / "onnxruntime.dll").write_bytes(b"fake-ort-dll-v1")
    (capi / "onnxruntime_pybind11_state.pyd").write_bytes(b"fake-ort-pybind-v1")
    (capi / "onnxruntime_providers_shared.dll").write_bytes(b"fake-ort-shared-v1")
    # Decoys that MUST be stripped by _install_danks_onnx_runtime (including uppercase/codecvt CRT)
    (capi / "VCRUNTIME140.DLL").write_bytes(b"crt-dup-upper")
    (capi / "msvcp140.dll").write_bytes(b"crt-dup")
    (capi / "msvcp140_codecvt_ids.dll").write_bytes(b"crt-dup-codecvt")
    (capi / "concrt140.dll").write_bytes(b"crt-dup")
    (capi / "onnxruntime.lib").write_bytes(b"static-lib")
    (capi / "__pycache__").mkdir()
    (capi / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (capi / "tests").mkdir()
    (capi / "tests" / "test_ort.py").write_text("", encoding="utf-8")
    for extra_pkg in ("transformers", "quantization", "tools"):
        (ort_root / extra_pkg).mkdir()
        (ort_root / extra_pkg / "__init__.py").write_text("", encoding="utf-8")
    dist_info = site / "onnxruntime-1.32.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: onnxruntime\nVersion: 1.32.0\nLicense: MIT\n", encoding="utf-8")
    (dist_info / "top_level.txt").write_text("onnxruntime\n", encoding="utf-8")
    (dist_info / "RECORD").write_text("unused\n", encoding="utf-8")
    return site, dist_info


def test_danks_onnx_build_release_isolation_crt_stripping_and_binary_validation(tmp_path, monkeypatch, capsys):
    # 1. Bidirectional catalog isolation in _model_bundle_files
    root = tmp_path / "repo"
    pt_bundle = _make_danks_catalog_bundle(root / "data/models/catalog/danks-v3-pt", runtime="torch")
    onnx_bundle = _make_danks_catalog_bundle(root / "data/models/catalog/danks-v3-onnx", runtime="onnx")
    with pytest.raises(RuntimeError, match="does not accept danks_v3/torch"):
        build._model_bundle_files(root, catalog_bundles=(pt_bundle,), profile="danks-onnx")
    with pytest.raises(RuntimeError, match="does not accept danks_v3/onnx"):
        build._model_bundle_files(root, catalog_bundles=(onnx_bundle,), profile="danks-cpu")
    explicit_pairs = build._model_bundle_files(root, catalog_bundles=(onnx_bundle,), profile="danks-onnx")
    assert any(dest.as_posix().endswith("weights/actor.onnx") for _, dest in explicit_pairs)
    auto_pairs = build._model_bundle_files(root, profile="danks-onnx")
    assert any("danks-v3-onnx" in dest.as_posix() for _, dest in auto_pairs)
    assert not any("danks-v3-pt" in dest.as_posix() for _, dest in auto_pairs)
    for torch_profile in ("danks-cpu", "default"):
        torch_pairs = build._model_bundle_files(root, profile=torch_profile)
        assert any("danks-v3-pt" in dest.as_posix() for _, dest in torch_pairs)
        assert not any("danks-v3-onnx" in dest.as_posix() for _, dest in torch_pairs)

    # Corrupt/unknown runtime value is NEVER skipped by is_skipped_catalog_bundle and fails fast.
    for bad_runtime in ("corrupt", None):
        bad_dir = tmp_path / f"bad-{bad_runtime}"
        bad_dir.mkdir()
        (bad_dir / "manifest.json").write_text(json.dumps({
            "schema_version": 2, "provider": "danks_v3", "runtime": bad_runtime,
            "artifact": "weights/a.bin", "artifact_sha256": "0" * 64,
        }), encoding="utf-8")
        assert build.is_skipped_catalog_bundle(bad_dir, profile="danks-onnx") is False
        assert build.is_skipped_catalog_bundle(bad_dir, profile="danks-cpu") is False
    bad_cat = root / "data/models/catalog/danks-v3-corrupt"
    bad_cat.mkdir(parents=True)
    (bad_cat / "manifest.json").write_text(json.dumps({
        "schema_version": 2, "provider": "danks_v3", "runtime": "corrupt",
        "artifact": "weights/a.bin", "artifact_sha256": "0" * 64,
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not accept danks_v3/corrupt"):
        build._model_bundle_files(root, profile="danks-onnx")
    shutil.rmtree(bad_cat)

    # Missing SHA256SUMS fails _validate_danks_onnx_bundle
    no_sums = _make_danks_catalog_bundle(tmp_path / "no-sums-onnx", runtime="onnx")
    (no_sums / "SHA256SUMS").unlink()
    with pytest.raises(RuntimeError, match="SHA256SUMS is missing"):
        build._validate_danks_onnx_bundle(no_sums)

    # 2. Capture CLI gate requires --danks-rules-source under danks-onnx
    monkeypatch.setattr(sys, "argv", ["build_release.py", "--profile", "danks-onnx"])
    with pytest.raises(SystemExit) as error:
        build.main()
    assert error.value.code == 2
    assert "danks-onnx with capture requires --danks-rules-source" in capsys.readouterr().err

    # 2b. Zero ONNX bundles under auto-scan fails closed (does not fall back to .pt)
    monkeypatch.setattr(sys, "argv", [
        "build_release.py", "--profile", "danks-onnx", "--exclude-capture-runtime",
    ])
    with pytest.raises(SystemExit, match="found no DanKS V3 ONNX bundle"):
        build.main()

    # 3. _danks_onnx_inputs + _install_danks_onnx_runtime + _validate_danks_onnx_package
    site, dist_info = _fake_ort_site(tmp_path / "site")

    class _FakeDist:
        _path = dist_info

        def locate_file(self, path):
            return site / path

    monkeypatch.setattr(build.metadata, "distribution", lambda name: _FakeDist() if name == "onnxruntime" else (_ for _ in ()).throw(build.metadata.PackageNotFoundError(name)))
    inputs = build._danks_onnx_inputs(None)
    assert inputs["site_packages"] == site.resolve()
    assert inputs["ort_dist_info"] == dist_info.resolve()

    # Forbidden GPU/DML/TRT provider DLLs fail _danks_onnx_inputs
    bad_gpu = site / "onnxruntime/capi/onnxruntime_providers_cuda.dll"
    bad_gpu.write_bytes(b"cuda")
    with pytest.raises(RuntimeError, match="CPU-only onnxruntime"):
        build._danks_onnx_inputs(None)
    bad_gpu.unlink()

    # Install strips CRT DLLs, .lib, __pycache__, tests, and non-core ORT subpackages
    package = tmp_path / "Guance"
    internal = package / "_internal"
    packaged_bundle = internal / "data/models/catalog/danks-v3-onnx"
    shutil.copytree(onnx_bundle, packaged_bundle)
    installed = build._install_danks_onnx_runtime(package, inputs)
    assert installed["dist_info_files"] == 2
    installed_site = internal / "danks_runtime/site-packages"
    installed_capi = installed_site / "onnxruntime/capi"
    assert (installed_capi / "onnxruntime.dll").is_file()
    assert (installed_capi / "onnxruntime_pybind11_state.pyd").is_file()
    assert (installed_capi / "onnxruntime_providers_shared.dll").is_file()
    assert (installed_site / dist_info.name / "METADATA").is_file()
    assert not (installed_site / dist_info.name / "RECORD").exists()
    for stripped in ("VCRUNTIME140.DLL", "vcruntime140.dll", "msvcp140.dll",
                     "msvcp140_codecvt_ids.dll", "concrt140.dll",
                     "onnxruntime.lib", "__pycache__", "tests"):
        assert not (installed_capi / stripped).exists(), stripped
    for extra_pkg in ("transformers", "quantization", "tools"):
        assert not (installed_site / "onnxruntime" / extra_pkg).exists(), extra_pkg

    # Full validation passes cleanly
    build._validate_danks_onnx_package(package, inputs, catalog_bundles=(onnx_bundle,))

    # Zero packaged ONNX bundles fails validation
    shutil.rmtree(packaged_bundle)
    with pytest.raises(RuntimeError, match="at least one verified DanKS V3 ONNX bundle"):
        build._validate_danks_onnx_package(package, inputs)
    shutil.copytree(onnx_bundle, packaged_bundle)

    # Stray .PT file anywhere inside package fails validation (case-insensitive)
    stray_pt = internal / "stray_model.PT"
    stray_pt.write_bytes(b"pt")
    with pytest.raises(RuntimeError, match=r"\.pt weights are present"):
        build._validate_danks_onnx_package(package, inputs, catalog_bundles=(onnx_bundle,))
    stray_pt.unlink()

    # Tampering any of the 3 binaries fails SHA-256 verification
    for bin_name in ("onnxruntime.dll", "onnxruntime_pybind11_state.pyd", "onnxruntime_providers_shared.dll"):
        target = installed_capi / bin_name
        original = target.read_bytes()
        target.write_bytes(original + b"X")
        with pytest.raises(RuntimeError, match="differs from wheel"):
            build._validate_danks_onnx_package(package, inputs, catalog_bundles=(onnx_bundle,))
        target.write_bytes(original)

    # Duplicate CRT DLL in danks_runtime fails validation
    dup_crt = installed_capi / "vcruntime140.dll"
    dup_crt.write_bytes(b"dup")
    with pytest.raises(RuntimeError, match="duplicate CRT"):
        build._validate_danks_onnx_package(package, inputs, catalog_bundles=(onnx_bundle,))
    dup_crt.unlink()

    # Stray torch DLL fails validation
    stray_torch = internal / "torch_cpu.dll"
    stray_torch.write_bytes(b"torch")
    with pytest.raises(RuntimeError, match="torch DLLs"):
        build._validate_danks_onnx_package(package, inputs, catalog_bundles=(onnx_bundle,))
    stray_torch.unlink()


def test_danks_onnx_inputs_succeeds_without_torch_installed(tmp_path):
    script = f"""
import importlib.metadata as metadata
import sys

class _BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("torch blocked", name=fullname)
        return None

sys.meta_path.insert(0, _BlockTorch())
_orig_dist = metadata.distribution
def _blocked_dist(name):
    if name == "torch":
        raise metadata.PackageNotFoundError("torch")
    return _orig_dist(name)
metadata.distribution = _blocked_dist

sys.path.insert(0, {str(ROOT)!r})
from scripts import build_release as build
inputs = build._danks_onnx_inputs(None)
assert "site_packages" in inputs and "ort_dist_info" in inputs
assert "torch" not in sys.modules
print("NO_TORCH_OK")
"""
    result = subprocess.run([sys.executable, "-B", "-c", script], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert "NO_TORCH_OK" in result.stdout


@WINDOWS
def test_phase8_acceptance_handles_danks_onnx_privacy_and_license(tmp_path, monkeypatch):
    from hashlib import sha256
    from scripts import run_phase8_package_acceptance as phase8

    package = tmp_path / "Guance"
    internal = package / "_internal"
    (internal / "danks_runtime" / "site-packages" / "onnxruntime" / "capi").mkdir(parents=True)
    dist_info = internal / "danks_runtime" / "site-packages" / "onnxruntime-9.99.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Name: onnxruntime\nVersion: 9.99.0-packaged\nLicense: MIT\n", encoding="utf-8",
    )
    (internal / "PySide6").mkdir(parents=True)
    (internal / "shiboken6").mkdir(parents=True)
    (package / "Guance.exe").write_bytes(b"not-a-pe")
    for name, source in build.hand_review_sources(ROOT).items():
        target = internal / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    # _hand_review_report recognizes danks-onnx and rejects a Torch danks-cpu runtime under danks-onnx
    assert phase8._hand_review_report(internal, "danks-onnx") == {"required": True, "status": "passed"}
    torch_dir = internal / "danks_runtime" / "site-packages" / "torch"
    torch_dir.mkdir()
    assert phase8._hand_review_report(internal, "danks-onnx")["status"] == "failed"
    torch_dir.rmdir()

    # Force host metadata lookup for onnxruntime to fail, proving packaged .dist-info is used!
    orig_meta = phase8.metadata.metadata
    orig_ver = phase8.metadata.version

    def _no_host_ort_meta(name):
        if name.lower() == "onnxruntime":
            raise phase8.metadata.PackageNotFoundError(name)
        return orig_meta(name)

    def _no_host_ort_ver(name):
        if name.lower() == "onnxruntime":
            raise phase8.metadata.PackageNotFoundError(name)
        return orig_ver(name)

    monkeypatch.setattr(phase8.metadata, "metadata", _no_host_ort_meta)
    monkeypatch.setattr(phase8.metadata, "version", _no_host_ort_ver)

    # Declared .onnx bundle passes privacy scan & records packaged onnxruntime metadata
    bundle_dir = _make_danks_catalog_bundle(internal / "data/models/catalog/danks-v3-onnx-test", runtime="onnx")
    evidence_ok = tmp_path / "evidence_ok"
    monkeypatch.setattr(sys, "argv", [
        "run_phase8_package_acceptance.py",
        "--package-root", str(package),
        "--evidence-root", str(evidence_ok),
        "--profile", "danks-onnx",
    ])
    phase8.main()
    privacy_ok = json.loads((evidence_ok / "reports/privacy-scan.json").read_text(encoding="utf-8"))
    assert privacy_ok["status"] == "passed", privacy_ok
    assert privacy_ok["declared_model_weights"] == 1
    assert privacy_ok["checkpoint_present"] is False
    assert privacy_ok["forbidden_paths"] == []
    license_ok = json.loads((evidence_ok / "reports/license-redistribution.json").read_text(encoding="utf-8"))
    pkg_map = {item["name"]: item for item in license_ok["packages"]}
    assert pkg_map["onnxruntime"]["version"] == "9.99.0-packaged"

    # Negative (a): rogue _internal/data/models/catalog/rogue/evil.onnx without SHA256SUMS
    rogue_dir = internal / "data/models/catalog/rogue"
    rogue_dir.mkdir(parents=True)
    rogue_onnx = rogue_dir / "evil.onnx"
    rogue_onnx.write_bytes(b"rogue-onnx")
    evidence_rogue = tmp_path / "evidence_rogue"
    monkeypatch.setattr(sys, "argv", [
        "run_phase8_package_acceptance.py",
        "--package-root", str(package),
        "--evidence-root", str(evidence_rogue),
        "--profile", "danks-onnx",
    ])
    assert phase8.main() == 2
    privacy_rogue = json.loads((evidence_rogue / "reports/privacy-scan.json").read_text(encoding="utf-8"))
    assert privacy_rogue["status"] == "failed"
    assert privacy_rogue["checkpoint_present"] is True
    assert "_internal/data/models/catalog/rogue/evil.onnx" in privacy_rogue["forbidden_paths"]

    # Negative (c): matching SHA256SUMS WITHOUT valid manifest.json MUST still be flagged!
    rogue_digest = sha256(rogue_onnx.read_bytes()).hexdigest()
    (rogue_dir / "SHA256SUMS").write_text(f"{rogue_digest}  evil.onnx\n", encoding="utf-8")
    evidence_nomanifest = tmp_path / "evidence_nomanifest"
    monkeypatch.setattr(sys, "argv", [
        "run_phase8_package_acceptance.py",
        "--package-root", str(package),
        "--evidence-root", str(evidence_nomanifest),
        "--profile", "danks-onnx",
    ])
    assert phase8.main() == 2
    privacy_nm = json.loads((evidence_nomanifest / "reports/privacy-scan.json").read_text(encoding="utf-8"))
    assert privacy_nm["status"] == "failed"
    assert privacy_nm["checkpoint_present"] is True
    assert "_internal/data/models/catalog/rogue/evil.onnx" in privacy_nm["forbidden_paths"]
    shutil.rmtree(rogue_dir)

    # Negative (b): tampered SHA256SUMS on an otherwise valid bundle MUST be flagged!
    sums_file = bundle_dir / "SHA256SUMS"
    orig_sums = sums_file.read_text(encoding="utf-8")
    sums_file.write_text(("f" * 64) + "  weights/actor.onnx\n", encoding="utf-8")
    evidence_tampered = tmp_path / "evidence_tampered"
    monkeypatch.setattr(sys, "argv", [
        "run_phase8_package_acceptance.py",
        "--package-root", str(package),
        "--evidence-root", str(evidence_tampered),
        "--profile", "danks-onnx",
    ])
    assert phase8.main() == 2
    privacy_t = json.loads((evidence_tampered / "reports/privacy-scan.json").read_text(encoding="utf-8"))
    assert privacy_t["status"] == "failed"
    assert privacy_t["checkpoint_present"] is True
    assert "_internal/data/models/catalog/danks-v3-onnx-test/weights/actor.onnx" in privacy_t["forbidden_paths"]
    sums_file.write_text(orig_sums, encoding="utf-8")

    # Negative (d): undeclared top-level stray .onnx file MUST fail privacy scan
    stray = internal / "stray.onnx"
    stray.write_bytes(b"undeclared-onnx")
    evidence_bad = tmp_path / "evidence_bad"
    monkeypatch.setattr(sys, "argv", [
        "run_phase8_package_acceptance.py",
        "--package-root", str(package),
        "--evidence-root", str(evidence_bad),
        "--profile", "danks-onnx",
    ])
    assert phase8.main() == 2
    privacy_bad = json.loads((evidence_bad / "reports/privacy-scan.json").read_text(encoding="utf-8"))
    assert privacy_bad["status"] == "failed"
    assert privacy_bad["checkpoint_present"] is True
    assert "_internal/stray.onnx" in privacy_bad["forbidden_paths"]


def test_qtwidgets_trim_and_dist_archive_7z_and_zip_roundtrip(tmp_path, monkeypatch):
    import zipfile
    from pathlib import PurePosixPath

    # QtWidgets, deprecated Qt.labs.platform, and zero-referenced QtOpenGL/QtNetwork Python bindings
    # are excluded; underlying C++ Qt6OpenGL.dll / Qt6Network.dll + QtQuick.Dialogs stay allowed.
    assert not build.allowed_qt_or_media_file(PurePosixPath("PySide6/QtWidgets.pyd"), hand_review=True)
    assert not build.allowed_qt_or_media_file(PurePosixPath("PySide6/QtOpenGL.pyd"), hand_review=True)
    assert not build.allowed_qt_or_media_file(PurePosixPath("PySide6/QtNetwork.pyd"), hand_review=True)
    assert not build.allowed_qt_or_media_file(PurePosixPath("PySide6/Qt6Widgets.dll"), hand_review=True)
    assert not build.allowed_qt_or_media_file(PurePosixPath("PySide6/Qt6LabsPlatform.dll"), hand_review=True)
    assert not build.allowed_qt_or_media_file(
        PurePosixPath("PySide6/plugins/styles/qmodernwindowsstyle.dll"), hand_review=True,
    )
    assert build.allowed_qt_or_media_file(PurePosixPath("PySide6/Qt6OpenGL.dll"), hand_review=True)
    assert build.allowed_qt_or_media_file(PurePosixPath("PySide6/Qt6Network.dll"), hand_review=True)
    assert build.allowed_qt_or_media_file(PurePosixPath("PySide6/Qt6QuickDialogs2.dll"), hand_review=True)
    assert build.allowed_qt_or_media_file(PurePosixPath("PySide6/Qt6QuickDialogs2QuickImpl.dll"), hand_review=True)

    if sys.platform == "win32":
        options = _spec_options(tmp_path, monkeypatch, "danks-onnx", True)
        assert {"PySide6.QtWidgets", "PySide6.QtOpenGL", "PySide6.QtNetwork", "py7zr"} <= set(options["excludes"])
        assert "PySide6.QtOpenGL" not in options["hiddenimports"]
        assert "PySide6.QtNetwork" not in options["hiddenimports"]
        packaged_bins = {(Path(dest) / Path(src).name).as_posix() for src, dest in options["binaries"]}
        assert {"PySide6/Qt6OpenGL.dll", "PySide6/Qt6Network.dll"} <= packaged_bins

    # Distribution archive (.7z LZMA2 solid + .zip) round-trip and .sha256 sidecar verification
    pkg = tmp_path / "Guance"
    (pkg / "_internal").mkdir(parents=True)
    sample_a = b"guance-compressible-payload-" * 512
    sample_b = bytes(range(256)) * 16
    (pkg / "Guance.exe").write_bytes(sample_a)
    (pkg / "_internal" / "data.bin").write_bytes(sample_b)

    archive_zip = tmp_path / "out" / "Guance-0.1.0-danks-onnx-win64.zip"
    info_zip = build.create_distribution_archive(pkg, archive_zip, fmt="zip")
    assert archive_zip.is_file()
    assert Path(info_zip["sha256_file"]).read_text(encoding="utf-8") == f"{info_zip['sha256']}  {archive_zip.name}\n"
    with zipfile.ZipFile(archive_zip, "r") as zf:
        assert zf.read("Guance/Guance.exe") == sample_a
        assert zf.read("Guance/_internal/data.bin") == sample_b

    py7zr = pytest.importorskip("py7zr")
    archive_7z = tmp_path / "out" / "Guance-0.1.0-danks-onnx-win64.7z"
    info_7z = build.create_distribution_archive(pkg, archive_7z, fmt="7z")
    assert archive_7z.is_file()
    assert info_7z["bytes"] < info_zip["bytes"]
    assert Path(info_7z["sha256_file"]).read_text(encoding="utf-8") == f"{info_7z['sha256']}  {archive_7z.name}\n"
    extract_dir = tmp_path / "extracted_7z"
    with py7zr.SevenZipFile(archive_7z, "r") as sz:
        sz.extractall(path=extract_dir)
    assert (extract_dir / "Guance" / "Guance.exe").read_bytes() == sample_a
    assert (extract_dir / "Guance" / "_internal" / "data.bin").read_bytes() == sample_b


def test_validate_hand_review_pyz_modules_checks_required_hidden_modules(tmp_path, monkeypatch):
    from PyInstaller.archive import readers

    fake_exe = tmp_path / "Guance.exe"
    fake_exe.write_bytes(b"MZ")

    class FakeCArchive:
        toc = {"PYZ.pyz": (0, 0, 0, 0, "z", "PYZ.pyz")}

        def __init__(self, _path):
            pass

        def extract(self, _name):
            return b"pyz"

    present_toc = {"win32con": (0, 0, 0)}

    class FakeZlibArchive:
        def __init__(self, _path):
            self.toc = dict(present_toc)

    monkeypatch.setattr(readers, "CArchiveReader", FakeCArchive)
    monkeypatch.setattr(readers, "ZlibArchiveReader", FakeZlibArchive)

    with pytest.raises(RuntimeError, match="win32timezone"):
        build.validate_hand_review_pyz_modules(fake_exe)

    present_toc["win32timezone"] = (0, 0, 0)
    build.validate_hand_review_pyz_modules(fake_exe)


def _install_fake_winreg(monkeypatch, entries: dict[tuple[int, str], dict[str, str]], *, always_fail: bool = False):
    import types

    class _FakeKey:
        def __init__(self, values: dict[str, str]):
            self._values = values

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    fake_winreg = types.SimpleNamespace(
        HKEY_LOCAL_MACHINE=1,
        HKEY_CURRENT_USER=2,
        KEY_READ=131097,
    )

    def _open_key(hive, subkey, _reserved=0, _access=0):
        if always_fail or (hive, subkey) not in entries:
            raise OSError("missing registry key")
        return _FakeKey(entries[(hive, subkey)])

    def _query_value_ex(key, value_name):
        if value_name not in key._values:
            raise OSError("missing registry value")
        return key._values[value_name], 1

    fake_winreg.OpenKey = _open_key
    fake_winreg.QueryValueEx = _query_value_ex
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)
    return fake_winreg


def test_find_7z_executable_winreg_fallback_and_errors(tmp_path, monkeypatch):
    custom_dir = tmp_path / "Custom7Zip"
    custom_dir.mkdir()
    custom_exe = custom_dir / "7z.exe"
    custom_exe.write_bytes(b"MZ")

    monkeypatch.setattr(build.shutil, "which", lambda _name: None)
    monkeypatch.setattr(build.os, "name", "nt")
    orig_is_file = Path.is_file
    monkeypatch.setattr(
        Path,
        "is_file",
        lambda self: False if "Program Files" in str(self) else orig_is_file(self),
    )

    _install_fake_winreg(
        monkeypatch,
        {(2, r"SOFTWARE\7-Zip"): {"Path64": str(custom_dir)}},
    )
    assert build._find_7z_executable() == str(custom_exe)

    _install_fake_winreg(monkeypatch, {}, always_fail=True)
    assert build._find_7z_executable() is None


def test_create_distribution_archive_mixed_onnx_fast_and_invalid_level(tmp_path, monkeypatch):
    pkg = tmp_path / "Guance"
    nested = pkg / "_internal" / "data" / "models" / "catalog" / "demo" / "weights"
    nested.mkdir(parents=True)
    files = {
        "Guance.exe": b"guance-exe-payload-" * 512,
        "top.onnx": b"top-onnx-" + bytes(range(256)) * 12,
        "_internal/data.bin": b"misc-data-" * 256,
        "_internal/data/models/catalog/demo/weights/model.onnx": b"nested-onnx-" + bytes(range(256)) * 20,
        "_internal/data/models/catalog/demo/weights/UPPER.ONNX": b"upper-onnx-" + bytes(range(256)) * 6,
    }
    for rel, content in files.items():
        (pkg / rel).write_bytes(content)

    with pytest.raises(ValueError, match="unsupported distribution archive level"):
        build.create_distribution_archive(
            pkg, tmp_path / "out" / "bad.7z", fmt="7z", archive_level="bogus",
        )

    archive_fast = tmp_path / "out" / "Guance-mixed-fast.7z"
    info_fast = build.create_distribution_archive(
        pkg, archive_fast, fmt="7z", archive_level="fast",
    )
    assert archive_fast.is_file()
    assert info_fast["archive_level"] == "fast"
    assert Path(info_fast["sha256_file"]).read_text(encoding="utf-8") == (
        f"{info_fast['sha256']}  {archive_fast.name}\n"
    )
    if info_fast["backend"] == "7z-cli":
        sevenz = build._find_7z_executable()
        assert sevenz is not None
        listing = subprocess.run(
            [sevenz, "l", "-slt", str(archive_fast)],
            capture_output=True, text=True, check=True,
        ).stdout
        current_path = None
        methods: dict[str, str] = {}
        for line in listing.splitlines():
            if line.startswith("Path = "):
                current_path = line.removeprefix("Path = ").replace("\\", "/")
            elif line.startswith("Method = ") and current_path:
                methods[current_path] = line.removeprefix("Method = ")
        for rel in files:
            key = f"Guance/{rel}"
            assert key in methods
            if rel.lower().endswith(".onnx"):
                assert methods[key] == "Copy", (key, methods[key])
            else:
                assert "LZMA2" in methods[key], (key, methods[key])

    py7zr = pytest.importorskip("py7zr")
    extract_dir = tmp_path / "extracted_mixed"
    with py7zr.SevenZipFile(archive_fast, "r") as sz:
        sz.extractall(path=extract_dir)
    for rel, content in files.items():
        assert (extract_dir / "Guance" / rel).read_bytes() == content

    # Verify CLI invocation strategy for balanced (two-step), ultra (single-step), and non-mixed (single-step)
    recorded_cmds: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        recorded_cmds.append(list(cmd))
        if cmd[1] == "a":
            Path(cmd[cmd.index("-y") + 1]).write_bytes(b"fake-7z")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(build, "_find_7z_executable", lambda: "fake-7z.exe")
    monkeypatch.setattr(build.subprocess, "run", _fake_run)

    recorded_cmds.clear()
    info_bal = build.create_distribution_archive(pkg, tmp_path / "out" / "bal.7z", fmt="7z", archive_level="balanced")
    assert info_bal["archive_level"] == "balanced"
    assert len(recorded_cmds) == 3
    assert "-mx=3" in recorded_cmds[0] and "-mmt=on" in recorded_cmds[0] and "-ms=16m" in recorded_cmds[0]
    assert "-xr!*.onnx" in recorded_cmds[0]
    assert "-mx=0" in recorded_cmds[1] and r"-ir!Guance\*.onnx" in recorded_cmds[1]
    assert recorded_cmds[2][1] == "t"

    recorded_cmds.clear()
    info_ultra = build.create_distribution_archive(pkg, tmp_path / "out" / "ultra.7z", fmt="7z", archive_level="ultra")
    assert info_ultra["archive_level"] == "ultra"
    assert len(recorded_cmds) == 2
    assert "-mx=9" in recorded_cmds[0] and "-mmt=on" in recorded_cmds[0] and "-ms=on" in recorded_cmds[0]
    assert recorded_cmds[1][1] == "t"

    only_txt = tmp_path / "OnlyTxt"
    only_txt.mkdir()
    (only_txt / "readme.txt").write_text("hi", encoding="utf-8")
    recorded_cmds.clear()
    build.create_distribution_archive(only_txt, tmp_path / "out" / "txt.7z", fmt="7z", archive_level="fast")
    assert len(recorded_cmds) == 2
    assert "-mx=1" in recorded_cmds[0] and "-xr!*.onnx" not in recorded_cmds[0]

    only_onnx = tmp_path / "OnlyOnnx"
    only_onnx.mkdir()
    (only_onnx / "m.onnx").write_bytes(b"onnx")
    recorded_cmds.clear()
    build.create_distribution_archive(only_onnx, tmp_path / "out" / "onnx.7z", fmt="7z", archive_level="fast")
    assert len(recorded_cmds) == 2
    assert "-mx=1" in recorded_cmds[0] and "-xr!*.onnx" not in recorded_cmds[0]


def test_danks_onnx_sha256_dedup_and_tamper_fail_closed(tmp_path, monkeypatch):
    import ast
    from hashlib import sha256

    root = tmp_path / "repo"
    qml_src = root / "src" / "guance" / "presentation" / "qml"
    qml_src.mkdir(parents=True)
    (qml_src / "Main.qml").write_text("// main\n", encoding="utf-8")
    (qml_src / "SettingsPage.qml").write_text("// settings\n", encoding="utf-8")

    onnx_bundle = _make_danks_catalog_bundle(root / "data/models/catalog/danks-v3-onnx", runtime="onnx")
    source_onnx = (onnx_bundle / "weights" / "actor.onnx").resolve()

    site, dist_info = _fake_ort_site(tmp_path / "site")

    class _FakeDist:
        _path = dist_info

        def locate_file(self, path):
            return site / path

    monkeypatch.setattr(
        build.metadata,
        "distribution",
        lambda name: _FakeDist() if name == "onnxruntime" else (_ for _ in ()).throw(build.metadata.PackageNotFoundError(name)),
    )
    inputs = build._danks_onnx_inputs(None)

    package = tmp_path / "Guance"
    internal = package / "_internal"
    shutil.copytree(onnx_bundle, internal / "data/models/catalog/danks-v3-onnx")
    packaged_onnx = (internal / "data/models/catalog/danks-v3-onnx/weights/actor.onnx").resolve()
    build._install_danks_onnx_runtime(package, inputs)

    (package / "Guance.exe").write_bytes(b"MZ")
    (internal / "app.ico").write_bytes(b"ICO")
    shutil.copytree(qml_src, internal / "guance/presentation/qml")
    for rel in (
        "PySide6/plugins/platforms/qwindows.dll",
        "PySide6/plugins/platforms/qoffscreen.dll",
        *(f"PySide6/{name}" for name in sorted(build.QT_ROOT_DLLS)),
        "PySide6/qml/QtQuick/qmldir",
        "PySide6/qml/QtQuick/Controls/qmldir",
        "PySide6/qml/QtQuick/Controls/qtquickcontrols2plugin.dll",
        "PySide6/qml/QtQuick/Controls/Basic/qmldir",
        "PySide6/qml/QtQuick/Controls/Basic/impl/qtquickcontrols2basicstyleimplplugin.dll",
        "PySide6/qml/QtQuick/Controls/impl/qtquickcontrols2implplugin.dll",
        "PySide6/qml/QtQuick/Templates/qtquicktemplates2plugin.dll",
        "PySide6/qml/QtQuick/Layouts/qmldir",
        "PySide6/qml/QtQuick/Window/qmldir",
        "PySide6/qml/QtQuick/Dialogs/qmldir",
        "PySide6/qml/QtQuick/Dialogs/qtquickdialogsplugin.dll",
        "PySide6/qml/QtQuick/Dialogs/quickimpl/qmldir",
        "PySide6/qml/QtQuick/Dialogs/quickimpl/qtquickdialogs2quickimplplugin.dll",
        "PySide6/qml/QtQuick/Controls/Basic/qtquickcontrols2basicstyleplugin.dll",
        "PySide6/qml/QtQuick/Layouts/qquicklayoutsplugin.dll",
        "PySide6/qml/QtQuick/Window/quickwindowplugin.dll",
    ):
        target = internal / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"stub")

    monkeypatch.setattr(build, "validate_hand_review_package", lambda *_a, **_kw: None)
    monkeypatch.setattr(build, "validate_hand_review_pyz_modules", lambda *_a, **_kw: None)

    orig_sha256 = build._sha256
    counts: dict[Path, int] = {}

    def _counting_sha256(path: Path) -> str:
        resolved = Path(path).resolve()
        counts[resolved] = counts.get(resolved, 0) + 1
        return orig_sha256(path)

    monkeypatch.setattr(build, "_sha256", _counting_sha256)

    # Explicit catalog_bundles path: source and packaged .onnx each hashed <= 1 time (exactly 1)
    counts.clear()
    build._validate_package(
        root, package, capture_runtime=False, danks_onnx_inputs=inputs,
        catalog_bundles=(onnx_bundle,), exclude_legacy_model=True, profile="danks-onnx",
    )
    assert counts[source_onnx] == 1
    assert counts[packaged_onnx] == 1

    # Auto-scan catalog path: source and packaged .onnx each hashed <= 1 time (exactly 1)
    counts.clear()
    build._validate_package(
        root, package, capture_runtime=False, danks_onnx_inputs=inputs,
        catalog_bundles=(), exclude_legacy_model=True, profile="danks-onnx",
    )
    assert counts[source_onnx] == 1
    assert counts[packaged_onnx] == 1

    # Direct _validate_danks_onnx_bundle (default prevalidated=False) hashes .onnx once
    counts.clear()
    build._validate_danks_onnx_bundle(onnx_bundle)
    assert counts[source_onnx] == 1

    # All 6 tamper scenarios fail closed (source & packaged: .onnx, SHA256SUMS, manifest.json)
    orig_onnx_bytes = source_onnx.read_bytes()
    orig_sums_text = (onnx_bundle / "SHA256SUMS").read_text(encoding="utf-8")
    orig_manifest_text = (onnx_bundle / "manifest.json").read_text(encoding="utf-8")
    bad_manifest = json.loads(orig_manifest_text)
    bad_manifest["artifact_sha256"] = "0" * 64
    bad_manifest_text = json.dumps(bad_manifest)
    bad_sums_text = f"{'f' * 64}  weights/actor.onnx\n"

    for label, target, original, mutated in (
        ("src_onnx", source_onnx, orig_onnx_bytes, orig_onnx_bytes + b"!"),
        ("src_sums", onnx_bundle / "SHA256SUMS", orig_sums_text, bad_sums_text),
        ("src_manifest", onnx_bundle / "manifest.json", orig_manifest_text, bad_manifest_text),
        ("pkg_onnx", packaged_onnx, orig_onnx_bytes, orig_onnx_bytes + b"!"),
        ("pkg_sums", internal / "data/models/catalog/danks-v3-onnx/SHA256SUMS", orig_sums_text, bad_sums_text),
        ("pkg_manifest", internal / "data/models/catalog/danks-v3-onnx/manifest.json", orig_manifest_text, bad_manifest_text),
    ):
        if isinstance(mutated, bytes):
            target.write_bytes(mutated)
        else:
            target.write_text(mutated, encoding="utf-8")
        try:
            with pytest.raises(RuntimeError):
                build._validate_package(
                    root, package, capture_runtime=False, danks_onnx_inputs=inputs,
                    catalog_bundles=(onnx_bundle,), exclude_legacy_model=True, profile="danks-onnx",
                )
        finally:
            if isinstance(original, bytes):
                target.write_bytes(original)
            else:
                target.write_text(original, encoding="utf-8")

    # Direct _validate_danks_onnx_bundle also fails closed on all 3 bundle mutations
    for target, original, mutated in (
        (source_onnx, orig_onnx_bytes, orig_onnx_bytes + b"!"),
        (onnx_bundle / "SHA256SUMS", orig_sums_text, bad_sums_text),
        (onnx_bundle / "manifest.json", orig_manifest_text, bad_manifest_text),
    ):
        if isinstance(mutated, bytes):
            target.write_bytes(mutated)
        else:
            target.write_text(mutated, encoding="utf-8")
        try:
            with pytest.raises(RuntimeError):
                build._validate_danks_onnx_bundle(onnx_bundle)
        finally:
            if isinstance(original, bytes):
                target.write_bytes(original)
            else:
                target.write_text(original, encoding="utf-8")

    # Guance.spec _validated_bundle_entries hashes main artifact only once and fails closed on mismatch
    spec_src = (ROOT / "Guance.spec").read_text(encoding="utf-8")
    spec_ast = ast.parse(spec_src)
    func_node = next(
        node for node in spec_ast.body
        if isinstance(node, ast.FunctionDef) and node.name == "_validated_bundle_entries"
    )
    spec_calls = 0

    def _spec_sha256(data: bytes):
        nonlocal spec_calls
        spec_calls += 1
        return sha256(data)

    ns = {
        "Path": Path,
        "PurePosixPath": build.PurePosixPath,
        "json": json,
        "sha256": _spec_sha256,
        "_BUNDLE_PROVIDER_RUNTIMES": build.bundle_provider_runtimes("danks-onnx"),
    }
    exec(compile(ast.Module(body=[func_node], type_ignores=[]), "Guance.spec", "exec"), ns)
    ns["_validated_bundle_entries"](onnx_bundle)
    assert spec_calls == 1

    (onnx_bundle / "SHA256SUMS").write_text(bad_sums_text, encoding="utf-8")
    try:
        with pytest.raises(SystemExit, match="model checksum mismatch"):
            ns["_validated_bundle_entries"](onnx_bundle)
    finally:
        (onnx_bundle / "SHA256SUMS").write_text(orig_sums_text, encoding="utf-8")


def test_self_test_launcher_bat_and_spec_hidden_import(tmp_path):
    import ast

    bat = build._write_self_test_launcher(tmp_path)
    assert bat.name == build.SELF_TEST_BAT_NAME
    raw = bat.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "Windows .bat must not start with UTF-8 BOM"
    assert b"\r\n" in raw
    text = raw.decode("utf-8")
    assert "chcp 65001" in text
    assert '"%~dp0Guance.exe" --self-test-model' in text
    assert "pause" in text

    tree = ast.parse((ROOT / "Guance.spec").read_text(encoding="utf-8"))
    values = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(target, "id", None) == "TARGET_HIDDEN_IMPORTS" for target in node.targets):
            values = ast.literal_eval(node.value)
    assert values is not None
    assert "guance.model_self_test" in set(values)
    assert {
        "guance.infrastructure.model.danks_v5.vendor.dual_native_schema",
        "guance.infrastructure.model.danks_v5.vendor.dual_native_features",
        "guance.infrastructure.model.danks_v5.vendor.s1_guard",
        "guance.infrastructure.model.danks_v5.vendor.s1_engine",
        "guance.infrastructure.model.danks_v5.vendor.belief_sir",
    } <= set(values)
