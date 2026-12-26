# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for the Guance Windows onedir package.

The PySide6 wheel contains bindings, tools, every Qt module, and every QML
module. The application only needs the Qt modules imported by the Python
composition root plus the small QML import graph used by the UI. The built-in
PyInstaller Qt hooks still collect dependencies for the imported bindings; the
QML data emitted by the broad QtQml hook is filtered below and replaced with
the validated application subset.
"""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from hashlib import sha256
import json
import os
import sys

import PySide6
from PyInstaller.building.build_main import Analysis, COLLECT, EXE, PYZ
from PyInstaller.building.datastruct import TOC


ROOT = Path(SPECPATH).resolve()
sys.path.insert(0, str(ROOT))
from scripts.build_release import (
    BUILD_PROFILE_ENV, CAPTURE_BACKEND_ENV, CATALOG_BUNDLES_ENV, DANKS_V4_VENDOR_MANIFEST,
    DANKS_V5_VENDOR_MANIFEST, DANKS_VENDOR_MANIFEST, EXCLUDE_LEGACY_MODEL_ENV,
    HAND_REVIEW_GLYPHS, HAND_REVIEW_PLUGIN, HAND_REVIEW_PROFILES, HAND_REVIEW_QT_DLLS,
    NO_BUNDLED_MODELS_ENV, PLAY_BUTTON_TEMPLATES, REMATCH_TEMPLATES,
    PROFILE_DANKS_CPU, PROFILE_DANKS_ONNX, PROFILE_DEFAULT,
    allowed_qt_or_media_file, bundle_provider_runtimes, hand_review_sources,
    is_skipped_catalog_bundle,
)

PYSIDE6_ROOT = Path(PySide6.__file__).resolve().parent
QML_ROOT = PYSIDE6_ROOT / "qml"
BUILD_PROFILE = os.environ.get(BUILD_PROFILE_ENV, PROFILE_DEFAULT)
HAND_REVIEW = BUILD_PROFILE in HAND_REVIEW_PROFILES


def _qml_data(source: Path, *, recursive: bool) -> list[tuple[str, str]]:
    """Return data entries that preserve the PySide6 QML import layout."""

    if not source.is_dir():
        raise SystemExit(f"required PySide6 QML directory is missing: {source}")

    files = source.rglob("*") if recursive else source.glob("*")
    entries: list[tuple[str, str]] = []
    for file in sorted(path for path in files if path.is_file()):
        if file.suffix.lower() in {".qmltypes", ".metainfo"}:
            continue
        relative = file.relative_to(QML_ROOT)
        destination = Path("PySide6") / "qml" / relative.parent
        entries.append((str(file), destination.as_posix()))
    return entries


TARGET_QML_DESTINATIONS: set[str] = set()


def _is_qml_entry(entry: tuple[str, str, str]) -> bool:
    """Identify QML entries emitted by PyInstaller's broad QtQml hook."""

    destination = PurePosixPath(str(entry[0]).replace("\\", "/"))
    return (
        destination.parts[:2] == ("PySide6", "qml")
        and destination.as_posix() not in TARGET_QML_DESTINATIONS
    )


APP_ICON = ROOT / "app.ico"
APP_QML = ROOT / "src" / "guance" / "presentation" / "qml"
CAPTURE_RUNTIME = ROOT / "runtime" / "capture"
MITMPROXY_RUNTIME = ROOT / "runtime" / "mitmproxy"
MODEL = ROOT / "data" / "profiles" / "tencent_daguandan" / "models" / "best.npz"
MODEL_BUNDLE_ROOT = ROOT / "data" / "models"
VENDOR_MANIFEST = ROOT / "src" / DANKS_VENDOR_MANIFEST
V4_VENDOR_MANIFEST = ROOT / "src" / DANKS_V4_VENDOR_MANIFEST
V5_VENDOR_MANIFEST = ROOT / "src" / DANKS_V5_VENDOR_MANIFEST
RUNTIME_HOOK = ROOT / "scripts" / "qt_runtime_hook.py"
EXCLUDE_CAPTURE_RUNTIME = os.environ.get("GUANCE_EXPERIMENTAL_PACKAGE_NO_CAPTURE_RUNTIME") == "1"
CAPTURE_BACKEND = os.environ.get(CAPTURE_BACKEND_ENV, "auto").strip().lower() or "auto"
EXCLUDE_LEGACY_MODEL = os.environ.get(EXCLUDE_LEGACY_MODEL_ENV) == "1"
NO_BUNDLED_MODELS = os.environ.get(NO_BUNDLED_MODELS_ENV) == "1"
SELECTED_CATALOG_BUNDLES = tuple(
    Path(item).resolve()
    for item in os.environ.get(CATALOG_BUNDLES_ENV, "").split(os.pathsep)
    if item.strip()
)

required_inputs = [APP_ICON, APP_QML, RUNTIME_HOOK]
for required in required_inputs:
    if not required.exists():
        raise SystemExit(f"required packaging input is missing: {required}")

USE_GO_CAPTURE = False
if not EXCLUDE_CAPTURE_RUNTIME:
    if CAPTURE_BACKEND == "go":
        USE_GO_CAPTURE = True
    elif CAPTURE_BACKEND == "mitmproxy":
        USE_GO_CAPTURE = False
    elif CAPTURE_BACKEND == "auto":
        USE_GO_CAPTURE = (CAPTURE_RUNTIME / "guance-capture.exe").is_file()
    else:
        raise SystemExit(f"unsupported capture backend: {CAPTURE_BACKEND}")
    if USE_GO_CAPTURE:
        if not (CAPTURE_RUNTIME / "guance-capture.exe").is_file():
            raise SystemExit(f"guance-capture.exe is missing from the prepared runtime: {CAPTURE_RUNTIME}")
    else:
        if not MITMPROXY_RUNTIME.exists():
            raise SystemExit(f"required packaging input is missing: {MITMPROXY_RUNTIME}")
        if not (MITMPROXY_RUNTIME / "mitmdump.exe").is_file():
            raise SystemExit(f"mitmdump.exe is missing from the prepared runtime: {MITMPROXY_RUNTIME}")
        if not (MITMPROXY_RUNTIME / "_internal").is_dir():
            raise SystemExit(
                f"mitmproxy _internal directory is missing: {MITMPROXY_RUNTIME / '_internal'}"
            )
        if not (MITMPROXY_RUNTIME / "addon.py").is_file():
            raise SystemExit(f"mitmproxy addon is missing: {MITMPROXY_RUNTIME / 'addon.py'}")


# These are imported by the application or are needed by its QML plugin graph.
# QtQuickControls2 is a QML-only import in this application, so make its
# binding explicit to ensure the corresponding Qt shared library is retained.
TARGET_HIDDEN_IMPORTS = [
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickControls2",
    # The optional marvel-gpu profile vendors Torch at build time and imports it
    # lazily at runtime, so PyInstaller's static analysis cannot see Torch's
    # standard-library imports.  These pure-Python modules are imported by
    # Torch/sympy (`timeit`, `heapq`, `pickletools`, `cProfile`, `profile`,
    # `pstats`, `colorsys`) and would otherwise be absent from the frozen
    # archive, turning a valid GPU load into MODEL_UNAVAILABLE.  Including them
    # is inert for profiles that never import Torch.
    "bz2",
    "cProfile",
    "cmath",
    "colorsys",
    "csv",
    "ctypes.util",
    "difflib",
    "dis",
    "gzip",
    "heapq",
    "importlib.metadata",
    "lzma",
    "numbers",
    "pickletools",
    "pkgutil",
    "pprint",
    "profile",
    "pstats",
    "runpy",
    "sysconfig",
    "tarfile",
    "timeit",
    "token",
    "tokenize",
    "unittest.mock",
    "uuid",
    "sqlite3",
    "_sqlite3",
    "guance.domain.table_economics",
    "guance.domain.win_stats",
    "guance.infrastructure.win_stats_store",
    "guance.infrastructure.storage",
    "guance.infrastructure.storage.db",
    "guance.infrastructure.storage.device",
    "guance.infrastructure.storage.data_transfer",
    "guance.infrastructure.storage.lifecycle",
    "guance.infrastructure.storage.replays",
    "guance.infrastructure.storage.win_stats_repository",
    "guance.ports.peer_sync",
    "guance.ports.model_hub",
    "guance.application.offline_eval_sync",
    "guance.application.peer_sync_service",
    "guance.application.peer_win_stats_sync",
    "guance.infrastructure.model.hub_preset",
    "guance.infrastructure.model.hub_sync",
    "guance.infrastructure.sync",
    "guance.infrastructure.sync.e2ee",
    "guance.infrastructure.sync.preset_store",
    "guance.infrastructure.sync.emqx_mqtt",
    "paho",
    "paho.mqtt",
    "paho.mqtt.client",
    "paho.mqtt.enums",
    "cryptography",
    "cryptography.hazmat.primitives.ciphers.aead",
    "cryptography.hazmat.primitives.kdf.hkdf",
    "guance.infrastructure.model.danks_v4",
    "guance.infrastructure.model.danks_v4.provider",
    "guance.infrastructure.model.danks_v4.onnx_runtime",
    "guance.infrastructure.model.danks_v4.adapter",
    "guance.infrastructure.model.danks_v4.vendor",
    "guance.infrastructure.model.danks_v4.vendor.schema",
    "guance.infrastructure.model.danks_v4.vendor.canonical",
    "guance.infrastructure.model.danks_v4.vendor.features",
    "guance.infrastructure.model.danks_v5",
    "guance.infrastructure.model.danks_v5.provider",
    "guance.infrastructure.model.danks_v5.onnx_runtime",
    "guance.infrastructure.model.danks_v5.native_loader",
    "guance.infrastructure.model.danks_v5.adapter",
    "guance.infrastructure.model.danks_v5.vendor",
    "guance.infrastructure.model.danks_v5.vendor.schema",
    "guance.infrastructure.model.danks_v5.vendor.canonical",
    "guance.infrastructure.model.danks_v5.vendor.features",
    "guance.infrastructure.model.danks_v5.vendor.blade_math",
    "guance.infrastructure.model.danks_v5.vendor.belief_sir",
    "guance.infrastructure.model.danks_v5.vendor.dual_native_schema",
    "guance.infrastructure.model.danks_v5.vendor.dual_native_features",
    "guance.infrastructure.model.danks_v5.vendor.s1_guard",
    "guance.infrastructure.model.danks_v5.vendor.s1_engine",
    "guance.model_self_test",
]
hand_review_datas = []
hand_review_binaries = []
hand_review_excludes = []
hand_review_upx_excludes = []
if HAND_REVIEW:
    sources = hand_review_sources(ROOT)
    for asset in (HAND_REVIEW_GLYPHS, REMATCH_TEMPLATES, PLAY_BUTTON_TEMPLATES):
        hand_review_datas.append((str(sources[asset]), str(PurePosixPath(asset).parent)))
    for relative in (HAND_REVIEW_PLUGIN, *(f"PySide6/{name}" for name in HAND_REVIEW_QT_DLLS)):
        hand_review_binaries.append((str(sources[relative]), str(PurePosixPath(relative).parent)))
    # Release validation compares these native files with the installed wheels.
    hand_review_upx_excludes = [
        path.name for path in sources.values() if path.suffix in {".dll", ".pyd"}
    ]
    TARGET_HIDDEN_IMPORTS.extend((
        "guance.presentation.live_hand", "guance.infrastructure.vision.hand",
        "guance.infrastructure.vision.window", "PySide6.QtMultimedia", "cv2", "win32gui", "pywintypes",
        "guance.infrastructure.vision.rematch", "guance.infrastructure.windows.rematch_input",
        "guance.infrastructure.vision.play_buttons", "guance.infrastructure.windows.mouse_input",
        "guance.application.autoplay", "guance.presentation.autoplay_session",
        "win32api", "win32con", "win32event", "win32file", "win32job", "win32process", "win32service",
        # pywintypes312.dll dynamically imports win32timezone from C when converting
        # FILETIME (e.g. win32file.GetFileInformationByHandle in rematch_input._official_host).
        "win32timezone",
    ))
else:
    hand_review_excludes = ["PySide6.QtMultimedia", "cv2"]

# QML imports used by the application:
#   QtQuick, QtQuick.Controls, QtQuick.Controls.Basic,
#   QtQuick.Dialogs, QtQuick.Layouts, QtQuick.Templates, and QtQuick.Window.
# Keep the base Controls/impl/Templates plugins because Basic controls depend
# on them. Other built-in styles and the large FluentWinUI3 tree are not used.
TARGET_QML_PATHS = [
    ("QtQuick", False),
    ("QtQuick/Controls", False),
    ("QtQuick/Controls/Basic", True),
    ("QtQuick/Controls/impl", True),
    ("QtQuick/Dialogs", True),
    ("QtQuick/Templates", False),
    ("QtQuick/Layouts", False),
    ("QtQuick/Window", False),
]

target_qml_datas: list[tuple[str, str]] = []
seen_qml_destinations: set[tuple[str, str]] = set()
for relative, recursive in TARGET_QML_PATHS:
    for source, destination in _qml_data(QML_ROOT / relative, recursive=recursive):
        key = (source, destination)
        if key not in seen_qml_destinations:
            seen_qml_destinations.add(key)
            target_qml_datas.append(key)
            TARGET_QML_DESTINATIONS.add(
                (Path(destination) / Path(source).name).as_posix()
            )

# QML plugin DLLs are data from Qt's point of view, but they must remain next
# to their qmldir files so the QML engine can discover them.
TARGET_QT_DLLS = [
    "Qt6Network.dll",
    "Qt6OpenGL.dll",
    "Qt6QuickControls2.dll",
    "Qt6QuickControls2Basic.dll",
    "Qt6QuickControls2BasicStyleImpl.dll",
    "Qt6QuickControls2Impl.dll",
    "Qt6QuickDialogs2.dll",
    "Qt6QuickDialogs2QuickImpl.dll",
    "Qt6QuickDialogs2Utils.dll",
    "Qt6QmlWorkerScript.dll",
    "Qt6QuickLayouts.dll",
    "Qt6QuickTemplates2.dll",
]
target_qt_binaries: list[tuple[str, str]] = []
for name in TARGET_QT_DLLS:
    source = PYSIDE6_ROOT / name
    if not source.is_file():
        raise SystemExit(f"required Qt shared library is missing: {source}")
    # Analysis expects the destination directory for an input binary and
    # appends the source basename itself.
    target_qt_binaries.append((str(source), "PySide6"))

# PySide6 wheels carry a coherent VC runtime set for the main executable.
# The separately frozen capture helper retains its own complete DLL set.
CONTROLLED_CRT_NAMES = {
    "concrt140.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
    "msvcp140_codecvt_ids.dll", "vcruntime140.dll", "vcruntime140_1.dll",
}
CONTROLLED_CRT_SOURCES = []
for name in sorted(CONTROLLED_CRT_NAMES):
    source = PYSIDE6_ROOT / name
    if not source.is_file():
        raise SystemExit(f"required controlled CRT is missing: {source}")
    CONTROLLED_CRT_SOURCES.append(source)


def _is_controlled_crt(entry: tuple[str, str, str]) -> bool:
    destination = PurePosixPath(str(entry[0]).replace("\\", "/"))
    return destination.name.lower() in CONTROLLED_CRT_NAMES


def _is_uncontrolled_icu(entry: tuple[str, str, str]) -> bool:
    destination = PurePosixPath(str(entry[0]).replace("\\", "/"))
    if not destination.name.lower().startswith("icu") or not destination.name.lower().endswith(".dll"):
        return False
    try:
        source = Path(str(entry[1])).resolve()
        return not source.is_relative_to(PYSIDE6_ROOT.resolve())
    except (OSError, ValueError):
        return True


def _allowed_qt_or_media_entry(entry: tuple[str, str, str]) -> bool:
    destination = PurePosixPath(str(entry[0]).replace("\\", "/"))
    return allowed_qt_or_media_file(destination, hand_review=HAND_REVIEW)


# Provider families the package may ship. The legacy top-level layout stays
# FableDan/numpy only; the strict catalog layout enforces bidirectional
# runtime isolation (danks-onnx accepts only onnx; danks-cpu/default accept
# only torch).
_BUNDLE_PROVIDER_RUNTIMES = bundle_provider_runtimes(BUILD_PROFILE)


def _validated_bundle_entries(bundle_root: Path) -> list[tuple[Path, Path]]:
    """Strictly validate one bundle directory and map its packaged files.

    The checks mirror the runtime catalog discovery (manifest identity,
    artifact containment and hash, SHA256SUMS coverage, no extra files);
    failures abort the build instead of shipping an unverified bundle.
    """
    manifest_path = bundle_root / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"model bundle manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        provider = manifest.get("provider")
        runtime = manifest.get("runtime")
        artifact = manifest.get("artifact")
        expected_runtime, expected_schema = _BUNDLE_PROVIDER_RUNTIMES.get(provider, (None, None))
        if expected_runtime is None or runtime != expected_runtime:
            raise ValueError(f"package does not accept {provider}/{runtime} bundles")
        if expected_schema is not None and manifest.get("schema_version") != expected_schema:
            raise ValueError(f"{provider} bundle must declare schema_version={expected_schema}")
        relative = PurePosixPath(artifact)
        if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
            raise ValueError("invalid artifact path")
        artifact_path = (bundle_root.joinpath(*relative.parts)).resolve()
        if not artifact_path.is_relative_to(bundle_root.resolve()) or not artifact_path.is_file():
            raise ValueError("artifact is missing or escapes bundle")
        digest = sha256(artifact_path.read_bytes()).hexdigest()
        if manifest.get("artifact_sha256") != digest:
            raise ValueError("artifact hash does not match manifest")
    except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid default model bundle: {manifest_path}: {exc}") from None
    allowed = {manifest_path.resolve(), artifact_path}
    is_dual_shared_blade = (
        provider == "danks_v5"
        and manifest.get("runtime_contract") == "danks.v5.dual_shared_blade.v1"
    )
    is_dual_native_s1 = (
        provider == "danks_v5"
        and manifest.get("runtime_contract") == "danks.v5.dual_native_s1.v1"
    )
    companion_rel = (relative.parent / "u0080_batched.onnx").as_posix() if is_dual_shared_blade else None
    belief_rel = (relative.parent / "dual_belief_v2.onnx").as_posix() if is_dual_shared_blade else None
    sums = bundle_root / "SHA256SUMS"
    if sums.exists():
        if not sums.is_file():
            raise SystemExit(f"invalid model checksum file: {sums}")
        seen: set[str] = set()
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 2 or len(parts[0]) != 64 or any(c not in "0123456789abcdef" for c in parts[0]):
                raise SystemExit(f"invalid model checksum entry: {sums}")
            checksum_path = PurePosixPath(parts[1].lstrip("*"))
            if checksum_path.is_absolute() or any(part in {"", ".", ".."} for part in checksum_path.parts):
                raise SystemExit(f"invalid model checksum path: {sums}")
            key = checksum_path.as_posix()
            if key in seen:
                raise SystemExit(f"duplicate model checksum entry: {sums}")
            seen.add(key)
            target = (bundle_root.joinpath(*checksum_path.parts)).resolve()
            if not target.is_relative_to(bundle_root.resolve()) or not target.is_file():
                raise SystemExit(f"model checksum mismatch: {sums}")
            target_digest = digest if target == artifact_path else sha256(target.read_bytes()).hexdigest()
            if target_digest != parts[0]:
                raise SystemExit(f"model checksum mismatch: {sums}")
            if companion_rel is not None and key == companion_rel:
                allowed.add(target)
            if belief_rel is not None and key == belief_rel:
                allowed.add(target)
        if str(relative) not in seen or manifest.get("artifact_sha256") != digest:
            raise SystemExit(f"model checksum does not cover artifact: {sums}")
        if companion_rel is not None and companion_rel not in seen:
            raise SystemExit(f"model checksum does not cover companion artifact {companion_rel}: {sums}")
        allowed.add(sums.resolve())
    elif is_dual_shared_blade or is_dual_native_s1:
        raise SystemExit(f"{manifest.get('runtime_contract')} bundle requires SHA256SUMS: {bundle_root}")
    extras = [path for path in bundle_root.rglob("*") if path.is_file() and path.resolve() not in allowed]
    if extras:
        raise SystemExit(f"unexpected files in model bundle: {[str(path) for path in extras[:4]]}")
    return [(path, path.relative_to(bundle_root)) for path in sorted(allowed) if path.is_file()]


def _model_bundle_datas() -> list[tuple[str, str]]:
    """Collect only declared, strictly validated bundle files; never copy a model tree."""
    if NO_BUNDLED_MODELS:
        return []
    if SELECTED_CATALOG_BUNDLES:
        entries: list[tuple[str, str]] = []
        seen_names: set[str] = set()
        for bundle_root in SELECTED_CATALOG_BUNDLES:
            if not bundle_root.is_dir():
                raise SystemExit(f"selected catalog bundle directory is missing: {bundle_root}")
            if bundle_root.name in seen_names:
                raise SystemExit(f"duplicate selected catalog bundle name: {bundle_root.name}")
            seen_names.add(bundle_root.name)
            for source, relative in _validated_bundle_entries(bundle_root):
                destination = Path("data/models/catalog") / bundle_root.name / relative.parent
                entries.append((str(source), destination.as_posix()))
        return entries
    if not MODEL_BUNDLE_ROOT.is_dir():
        return []
    entries: list[tuple[str, str]] = []
    legacy_roots = [path for path in sorted(MODEL_BUNDLE_ROOT.iterdir())
                    if path.is_dir() and path.name != "catalog"]
    for bundle_root in legacy_roots:
        # Legacy top-level layout keeps its historical FableDan-only contract.
        manifest_path = bundle_root / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"model bundle manifest is missing: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest.get("provider") != "fabledan" or manifest.get("runtime") != "numpy"):
                raise ValueError("top-level default bundles accept only FableDan/numpy bundles")
        except (OSError, UnicodeError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise SystemExit(f"invalid default model bundle: {manifest_path}: {exc}") from None
        for source, relative in _validated_bundle_entries(bundle_root):
            destination = Path("data/models") / bundle_root.name / relative.parent
            entries.append((str(source), destination.as_posix()))
    catalog_root = MODEL_BUNDLE_ROOT / "catalog"
    if catalog_root.is_dir():
        for bundle_root in sorted(path for path in catalog_root.iterdir() if path.is_dir()):
            if is_skipped_catalog_bundle(bundle_root, profile=BUILD_PROFILE):
                continue
            for source, relative in _validated_bundle_entries(bundle_root):
                destination = Path("data/models/catalog") / bundle_root.name / relative.parent
                entries.append((str(source), destination.as_posix()))
    return entries


MODEL_BUNDLE_DATAS = _model_bundle_datas()

datas = [
    (str(APP_ICON), "."),
    (str(APP_QML), "guance/presentation/qml"),
    *([(str(VENDOR_MANIFEST), "guance/infrastructure/model/danks_v3/vendor")] if VENDOR_MANIFEST.is_file() else []),
    *([(str(V4_VENDOR_MANIFEST), "guance/infrastructure/model/danks_v4/vendor")] if V4_VENDOR_MANIFEST.is_file() else []),
    *([(str(V5_VENDOR_MANIFEST), "guance/infrastructure/model/danks_v5/vendor")] if V5_VENDOR_MANIFEST.is_file() else []),
    *([(str(MODEL), "data/profiles/tencent_daguandan/models")] if MODEL.is_file() and not EXCLUDE_LEGACY_MODEL else []),
    *MODEL_BUNDLE_DATAS,
    *target_qml_datas,
    *hand_review_datas,
]
binaries = [*target_qt_binaries, *hand_review_binaries]

a = Analysis(
    [str(ROOT / "src" / "guance" / "__main__.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=TARGET_HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(RUNTIME_HOOK)],
    excludes=[
        # Torch/sympy/mpmath/torchgen are never bundled into top-level _internal
        # or PYZ.pyz; profiles that need Torch vendor an explicit runtime tree
        # under _internal/danks_runtime or _internal/marvel_runtime and append it
        # in qt_runtime_hook.py. Excluding them here prevents ~430 MB of
        # duplicate Torch + dev-dependency bloat in Guance.exe/_internal.
        "torch",
        "torchgen",
        "sympy",
        "mpmath",
        "functorch",
        "onnxruntime",
        "onnx",
        "onnxscript",
        "PIL",
        "Pillow",
        "lxml",
        "bs4",
        "yaml",
        "google",
        "protobuf",
        "pytest",
        "_pytest",
        "pygments",
        "networkx",
        "setuptools",
        "pkg_resources",
        "jinja2",
        "markupsafe",
        "requests",
        "urllib3",
        "fsspec",
        "filelock",
        "tqdm",
        "matplotlib",
        "scipy",
        "pandas",
        "IPython",
        "mitmproxy",
        "py7zr",
        "pybcj",
        "pyppmd",
        "inflate64",
        "multivolumefile",
        "texttable",
        "brotli",
        "backports.zstd",
        "Cryptodome",
        "tkinter",
        "_tkinter",
        "tcl",
        "tk",
        "Pythonwin",
        "win32ui",
        "win32com",
        "pythoncom",
        "distutils",
        "_distutils_hack",
        "lib2to3",
        "pydoc_data",
        # The CA store is not part of any packaged model flow (torch/sympy do
        # not import it at runtime; the capture runtime is excluded here).
        # The package acceptance exercises the full model chain, which proves
        # nothing needed it.
        "certifi",
        "PySide6.Qt3DAnimation",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DExtras",
        "PySide6.Qt3DInput",
        "PySide6.Qt3DLogic",
        "PySide6.Qt3DRender",
        "PySide6.QtBluetooth",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.QtDesigner",
        "PySide6.QtGraphs",
        "PySide6.QtGraphsWidgets",
        "PySide6.QtHelp",
        "PySide6.QtLocation",
        *hand_review_excludes,
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtNetwork",
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtWidgets",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtPositioning",
        "PySide6.QtPrintSupport",
        "PySide6.QtQuick3D",
        "PySide6.QtQuickTest",
        "PySide6.QtRemoteObjects",
        "PySide6.QtScxml",
        "PySide6.QtSensors",
        "PySide6.QtSerialBus",
        "PySide6.QtSerialPort",
        "PySide6.QtSpatialAudio",
        "PySide6.QtSql",
        "PySide6.QtStateMachine",
        "PySide6.QtSvg",
        "PySide6.QtSvgWidgets",
        "PySide6.QtTest",
        "PySide6.QtTextToSpeech",
        "PySide6.QtUiTools",
        "PySide6.QtWebChannel",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebSockets",
        "PySide6.QtWebView",
        "PySide6.QtXml",
    ],
    noarchive=False,
    optimize=0,
)

# hook-PySide6.QtQml.py intentionally collects every QML module installed in
# the wheel. Keep the hook's useful Qt dependency processing, but discard
# that broad QML payload before adding the validated subset above.
a.datas = TOC(
    entry for entry in a.datas if not _is_qml_entry(entry) and _allowed_qt_or_media_entry(entry)
)
a.binaries = TOC(
    entry
    for entry in a.binaries
    if (
        not _is_qml_entry(entry) and _allowed_qt_or_media_entry(entry)
        and not _is_controlled_crt(entry) and not _is_uncontrolled_icu(entry)
    )
)
for source in CONTROLLED_CRT_SOURCES:
    a.binaries.append((source.name, str(source), "BINARY"))

# The capture helper is a separate executable. Add it after Analysis to keep it
# verbatim and out of the main EXE's DLL search path.
if not EXCLUDE_CAPTURE_RUNTIME:
    if USE_GO_CAPTURE:
        go_helper = CAPTURE_RUNTIME / "guance-capture.exe"
        a.datas.append((str(Path("runtime") / "capture" / "guance-capture.exe"), str(go_helper), "DATA"))
    else:
        capture_destination = Path("runtime") / "mitmproxy"
        a.datas.extend(
            (str(capture_destination / path.relative_to(MITMPROXY_RUNTIME)), str(path), "DATA")
            for path in sorted(MITMPROXY_RUNTIME.rglob("*")) if path.is_file()
        )

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Guance",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(APP_ICON),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=hand_review_upx_excludes,
    name="Guance",
)
