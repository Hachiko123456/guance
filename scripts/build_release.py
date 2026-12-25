"""Build and validate the portable Windows onedir package."""
from __future__ import annotations

import argparse
import json
import os
from hashlib import sha256
from importlib import metadata
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile

# Keep the builder and the frozen runtime on the same bundle and rules identities.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from guance.infrastructure.model.danks_v3.native_loader import (
    REQUIRED_EXTENSIONS as DANKS_NATIVE_EXTENSIONS,
    expected_native_specs,
)
from guance.infrastructure.model.danks_v5.native_loader import (
    OPTIONAL_V5_EXTENSIONS as DANKS_V5_NATIVE_EXTENSIONS,
    expected_native_specs as expected_v5_native_specs,
)
from guance.infrastructure.model.danks_v3.source_identity import CHECKPOINT_BYTES, CHECKPOINT_SHA256
from guance.infrastructure.model.marvel_v2.rules_oracle import verified_rules_files
from guance.infrastructure.model.package_assets import (
    DANKS_BUNDLE_DIR_NAME, DANKS_RULES_DIR_NAME, DANKS_RUNTIME_DIR_NAME,
)


def _tree_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def _remove_tree(path: Path, *, root: Path) -> None:
    """Remove only a known build child when --clean was explicitly requested."""

    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if resolved_path == resolved_root or not resolved_path.is_relative_to(resolved_root):
        raise RuntimeError(f"refusing to remove path outside the project build root: {resolved_path}")
    if path.exists():
        shutil.rmtree(path)


def _validate_output_paths(root: Path, dist: Path, work: Path, *, custom: bool) -> None:
    """Keep custom clean/build outputs inside build/acceptance and non-overlapping."""
    for selected, label in ((dist, "dist"), (work, "work")):
        if selected == root or not selected.is_relative_to(root):
            raise RuntimeError(f"{label} directory must be a child of the repository: {selected}")
    if custom:
        acceptance = (root / "build" / "acceptance").resolve()
        for selected, label in ((dist, "dist"), (work, "work")):
            if selected == acceptance or not selected.is_relative_to(acceptance):
                raise RuntimeError(
                    f"custom {label} directory must stay inside build/acceptance: {selected}"
                )
    if dist == work or dist.is_relative_to(work) or work.is_relative_to(dist):
        raise RuntimeError("dist and work directories must not overlap")


CAPTURE_RUNTIME_ENV = "GUANCE_EXPERIMENTAL_PACKAGE_NO_CAPTURE_RUNTIME"
CAPTURE_BACKEND_ENV = "GUANCE_CAPTURE_BACKEND"
CAPTURE_BACKEND_AUTO = "auto"
CAPTURE_BACKEND_GO = "go"
CAPTURE_BACKEND_MITMPROXY = "mitmproxy"
CATALOG_BUNDLES_ENV = "GUANCE_BUILD_CATALOG_BUNDLES"
EXCLUDE_LEGACY_MODEL_ENV = "GUANCE_BUILD_EXCLUDE_LEGACY_MODEL"
NO_BUNDLED_MODELS_ENV = "GUANCE_BUILD_NO_BUNDLED_MODELS"
PROFILE_DEFAULT = "default"
PROFILE_MARVEL_GPU = "marvel-gpu"
PROFILE_DANKS_CPU = "danks-cpu"
PROFILE_DANKS_ONNX = "danks-onnx"
HAND_REVIEW_PROFILES = frozenset({PROFILE_DANKS_CPU, PROFILE_DANKS_ONNX})
BUILD_PROFILE_ENV = "GUANCE_BUILD_PROFILE"
DANKS_NATIVE_DIR_NAME = "native"
DANKS_VENDOR_MANIFEST = "guance/infrastructure/model/danks_v3/vendor/vendor_manifest.json"
DANKS_V4_VENDOR_MANIFEST = "guance/infrastructure/model/danks_v4/vendor/vendor_manifest.json"
DANKS_V5_VENDOR_MANIFEST = "guance/infrastructure/model/danks_v5/vendor/vendor_manifest.json"
_DANKS_ONNX_PROVIDERS = frozenset({"danks_v3", "danks_v4", "danks_v5"})
_CONTROLLED_CRT_NAMES = frozenset({
    "concrt140.dll", "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
    "msvcp140_codecvt_ids.dll", "vcruntime140.dll", "vcruntime140_1.dll",
})
_ORT_REQUIRED_TOP_FILES = ("__init__.py", "LICENSE", "ThirdPartyNotices.txt", "Privacy.md")
_ORT_FORBIDDEN_PROVIDER_TOKENS = ("cuda", "directml", "tensorrt")
_ORT_SKIP_DIRS = frozenset({"__pycache__", "test", "tests"})
_ORT_SKIP_SUFFIXES = frozenset({".exp", ".lib", ".pdb", ".pyc", ".pyo"})
_ORT_DIST_INFO_KEEP_NAMES = frozenset({"METADATA", "top_level.txt"})
_DANKS_KNOWN_RUNTIMES = frozenset({"torch", "onnx"})
# Windows PySide6 6.11.1 loads this backend for QWindowCapture. Its PE imports
# name all five FFmpeg DLLs. Keep their wheel layout for the Qt runtime hook.
HAND_REVIEW_QT_DLLS = (
    "Qt6Multimedia.dll", "avcodec-61.dll", "avformat-61.dll", "avutil-59.dll",
    "swresample-5.dll", "swscale-8.dll",
)
HAND_REVIEW_PLUGIN = "PySide6/plugins/multimedia/ffmpegmediaplugin.dll"
HAND_REVIEW_GLYPHS = "guance/infrastructure/vision/hand_glyphs.json"
REMATCH_TEMPLATES = "guance/infrastructure/vision/rematch_templates.json"
PLAY_BUTTON_TEMPLATES = "guance/infrastructure/vision/play_button_templates.json"
# C-level dynamic imports required by pywin32 (e.g. pywintypes312.dll imports
# win32timezone when converting FILETIME in GetFileInformationByHandle).
HAND_REVIEW_PYZ_MODULES = ("win32timezone",)
_CV2_LOADER_FILES = ("__init__.py", "cv2.pyd", "config.py", "config-3.py", "load_config_py3.py")
_FFMPEG_PREFIXES = ("avcodec-", "avdevice-", "avfilter-", "avformat-", "avutil-",
                    "postproc-", "swresample-", "swscale-")
_ALLOWED_QT_TRANSLATION_SUFFIXES = ("_zh_cn.qm", "_zh_tw.qm", "_en.qm")
_EXCLUDED_NON_RUNTIME_DLLS = {
    "libcrypto-3-x64.dll", "libssl-3-x64.dll",
    "mfc140u.dll", "pythoncom312.dll", "win32ui.pyd",
}
QT_ROOT_DLLS = {
    "Qt6Core.dll", "Qt6Gui.dll", "Qt6Network.dll", "Qt6OpenGL.dll",
    "Qt6Qml.dll", "Qt6QmlMeta.dll", "Qt6QmlModels.dll", "Qt6QmlWorkerScript.dll",
    "Qt6Quick.dll", "Qt6QuickControls2.dll", "Qt6QuickControls2Basic.dll",
    "Qt6QuickControls2BasicStyleImpl.dll", "Qt6QuickControls2Impl.dll",
    "Qt6QuickDialogs2.dll", "Qt6QuickDialogs2QuickImpl.dll", "Qt6QuickDialogs2Utils.dll",
    "Qt6QuickLayouts.dll", "Qt6QuickTemplates2.dll",
}
QT_PLUGINS = {
    "PySide6/plugins/platforms/qwindows.dll", "PySide6/plugins/platforms/qoffscreen.dll",
    "PySide6/plugins/imageformats/qgif.dll",
    "PySide6/plugins/imageformats/qico.dll", "PySide6/plugins/imageformats/qjpeg.dll",
    "PySide6/plugins/networkinformation/qnetworklistmanager.dll",
    "PySide6/plugins/tls/qcertonlybackend.dll", "PySide6/plugins/tls/qschannelbackend.dll",
}
MARVEL_SITE_ENV = "GUANCE_MARVEL_SITE_PACKAGES"
MARVEL_SOURCE_ENV = "GUANCE_MARVEL_SOURCE"
MARVEL_CHECKPOINT_ENV = "GUANCE_MARVEL_CHECKPOINT"
MARVEL_BUNDLE_ENV = "GUANCE_MARVEL_BUNDLE"
EXPECTED_MARVEL_CHECKPOINT_SHA256 = (
    "af0df1eaeb67c88e467ee78bf6b0494c49d000f5733d655ee81b40351d4ca9c8"
)
EXPECTED_MARVEL_CHECKPOINT_BYTES = 8588181
_TORCH_SKIP_DIRS = {"__pycache__", "bin", "include", "share", "test"}
_TORCH_SKIP_NESTED_DIRS = {"__pycache__", "test", "tests", "benchmarks"}
_TORCH_SKIP_SUFFIXES = {".cmake", ".cpp", ".cuh", ".h", ".hpp", ".lib", ".pyc", ".pyi", ".pyo"}
# DanKS V3 runs eager CPU ``torch.inference_mode()`` only; compiler/ONNX/test-data
# trees are never imported by ``load_selector`` or ``RecommendationEngine``.
_DANKS_TORCH_SKIP_PREFIXES = (
    ("torch", "_inductor"),
    ("torch", "_dynamo"),
    ("torch", "onnx"),
    ("torch", "testing", "_internal", "data"),
    ("torch", "testing", "_internal", "distributed"),
    ("torch", "testing", "_internal", "generated"),
    ("torch", "testing", "_internal", "opinfo"),
    ("torchgen", "packaged"),
)
_DANKS_TORCH_SKIP_FILES = {
    ("torch", "testing", "_internal", "common_methods_invocations.py"),
}
# ``torch`` imports the top-level ``torchgen`` package unconditionally (for
# example through ``torch.utils._python_dispatch``) and imports ``sympy`` (and
# ``mpmath`` through sympy) from ``torch.fx.experimental.symbolic_shapes``.
# Omitting any of them makes the frozen worker report MODEL_UNAVAILABLE instead
# of loading.  ``numpy`` is supplied by the frozen application itself.  Keep
# this list explicit rather than copying the whole site-packages tree.
_TORCH_RUNTIME_PACKAGES = ("torch", "torchgen", "sympy", "mpmath")
_MARVEL_BUNDLE_FILES = ("deployment.json", "manifest.json", "SHA256SUMS")


def _build_identity(*, exclude_capture_runtime: bool) -> str:
    return "evaluation-no-capture" if exclude_capture_runtime else "development-with-capture"


def _mode_work_directory(work: Path, *, exclude_capture_runtime: bool) -> Path:
    """Use separate PyInstaller caches for capture-included and no-capture builds."""
    return work / _build_identity(exclude_capture_runtime=exclude_capture_runtime)


def _validate_packaging_inputs(
    root: Path,
    *,
    exclude_capture_runtime: bool,
    capture_backend: str = CAPTURE_BACKEND_AUTO,
) -> None:
    """Validate only inputs used by the selected package identity."""
    required = [
        root / "app.ico",
        root / "src" / "guance" / "presentation" / "qml",
        root / "scripts" / "qt_runtime_hook.py",
    ]
    if not exclude_capture_runtime:
        go_helper = root / "runtime" / "capture" / "guance-capture.exe"
        mitm_runtime = root / "runtime" / "mitmproxy"
        if capture_backend == CAPTURE_BACKEND_GO:
            required.append(go_helper)
        elif capture_backend == CAPTURE_BACKEND_MITMPROXY:
            required.extend((
                mitm_runtime,
                mitm_runtime / "mitmdump.exe",
                mitm_runtime / "_internal",
                mitm_runtime / "addon.py",
            ))
        elif capture_backend == CAPTURE_BACKEND_AUTO:
            if not go_helper.is_file():
                required.extend((
                    go_helper,
                    mitm_runtime,
                    mitm_runtime / "mitmdump.exe",
                    mitm_runtime / "_internal",
                    mitm_runtime / "addon.py",
                ))
        else:
            raise RuntimeError(f"unsupported capture backend: {capture_backend}")
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"required packaging input is missing: {missing}")


def _build_environment(*, exclude_capture_runtime: bool,
                       profile: str = PROFILE_DEFAULT,
                       catalog_bundles: tuple[Path, ...] = (),
                       exclude_legacy_model: bool = False,
                       no_bundled_models: bool = False,
                       capture_backend: str = CAPTURE_BACKEND_AUTO) -> dict[str, str]:
    """Return an explicit environment so build modes cannot inherit each other."""
    env = os.environ.copy()
    env[BUILD_PROFILE_ENV] = profile
    env.pop(CAPTURE_RUNTIME_ENV, None)
    env.pop(CAPTURE_BACKEND_ENV, None)
    env.pop(CATALOG_BUNDLES_ENV, None)
    env.pop(EXCLUDE_LEGACY_MODEL_ENV, None)
    env.pop(NO_BUNDLED_MODELS_ENV, None)
    if no_bundled_models:
        env[NO_BUNDLED_MODELS_ENV] = "1"
    elif catalog_bundles:
        env[CATALOG_BUNDLES_ENV] = os.pathsep.join(str(path) for path in catalog_bundles)
    if exclude_legacy_model:
        env[EXCLUDE_LEGACY_MODEL_ENV] = "1"
    if exclude_capture_runtime:
        env[CAPTURE_RUNTIME_ENV] = "1"
        windows = Path(os.environ.get("WINDIR", r"C:\Windows"))
        python_root = Path(sys.executable).resolve().parent
        env["PATH"] = os.pathsep.join(str(path) for path in (
            python_root, python_root / "Scripts", windows / "System32", windows,
            windows / "System32" / "Wbem",
        ) if path.exists())
    elif capture_backend != CAPTURE_BACKEND_AUTO:
        env[CAPTURE_BACKEND_ENV] = capture_backend
    return env


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hand_review_sources(root: Path) -> dict[str, Path]:
    """Map exact frozen destinations to the source wheel or project resource."""
    import PySide6

    qt = Path(PySide6.__file__).resolve().parent
    try:
        cv2 = metadata.distribution("opencv-python").locate_file("cv2")
        win32 = metadata.distribution("pywin32")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"hand-review profiles require .[vision] and pywin32: {exc}") from None
    sources = {
        HAND_REVIEW_GLYPHS: root / "src" / HAND_REVIEW_GLYPHS,
        REMATCH_TEMPLATES: root / "src" / REMATCH_TEMPLATES,
        PLAY_BUTTON_TEMPLATES: root / "src" / PLAY_BUTTON_TEMPLATES,
        HAND_REVIEW_PLUGIN: qt / HAND_REVIEW_PLUGIN.removeprefix("PySide6/"),
        **{f"PySide6/{name}": qt / name for name in ("QtMultimedia.pyd", *HAND_REVIEW_QT_DLLS)},
        **{f"cv2/{name}": cv2 / name for name in _CV2_LOADER_FILES},
        **{name: win32.locate_file(name) for name in
           ("win32/win32gui.pyd", "win32/win32api.pyd", "win32/win32file.pyd",
            "win32/win32process.pyd", "win32/win32service.pyd", "pywin32_system32/pywintypes312.dll")},
    }
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"missing hand-review build inputs: {missing}")
    return sources


def allowed_qt_or_media_file(path: PurePosixPath, *, hand_review: bool) -> bool:
    """Apply the same destination policy to Analysis output and the onedir."""
    relative = path.as_posix()
    name = path.name.lower()
    if path.parts[:2] == ("PySide6", "plugins"):
        return relative in QT_PLUGINS or (hand_review and relative == HAND_REVIEW_PLUGIN)
    if path.parts[:2] == ("PySide6", "translations"):
        return name.endswith(_ALLOWED_QT_TRANSLATION_SUFFIXES)
    if path.parts[:2] == ("PySide6", "qml") and (name.endswith(".qmltypes") or name.endswith(".metainfo")):
        return False
    if path.parent.parts == ("PySide6",) and name in {"opengl32sw.dll", "qtwidgets.pyd"}:
        return False
    if path.parts[:1] in {("Pythonwin",), ("win32com",)} or name in _EXCLUDED_NON_RUNTIME_DLLS:
        return False
    if name.endswith(".dll") and (name.startswith(_FFMPEG_PREFIXES)
                                  or name == "qt6multimedia.dll"):
        return hand_review and path.parent.parts == ("PySide6",) and path.name in HAND_REVIEW_QT_DLLS
    if path.parent.parts == ("PySide6",) and name.startswith("qt6") and name.endswith(".dll"):
        return path.name in QT_ROOT_DLLS
    if name.startswith("qtmultimedia") and name.endswith(".pyd"):
        return hand_review and relative == "PySide6/QtMultimedia.pyd"
    if path.parts[:1] == ("cv2",) and path.suffix.lower() in {".pyd", ".dll"}:
        return hand_review and relative == "cv2/cv2.pyd"
    if name == "cv2.pyd" or name.endswith("mediaplugin.dll") or name.startswith("opencv_videoio_"):
        return False
    return True


def validate_hand_review_package(root: Path, internal: Path, *, enabled: bool) -> None:
    qt = internal / "PySide6"
    # Include the executable's DLL search directory. A second FFmpeg version
    # here can shadow the wheel DLL even when the right file exists in PySide6.
    candidates = [*internal.glob("*.dll"), *internal.glob("*.pyd"), *qt.glob("*.dll"), *qt.glob("*.pyd"),
                  *(qt / "plugins").rglob("*"), *(internal / "cv2").rglob("*.dll"),
                  *(internal / "cv2").rglob("*.pyd")]
    unexpected = [p.relative_to(internal).as_posix() for p in candidates if p.is_file()
                  and not allowed_qt_or_media_file(p.relative_to(internal), hand_review=enabled)]
    if (qt / "qml" / "QtMultimedia").exists():
        unexpected.append("PySide6/qml/QtMultimedia")
    if not enabled:
        unexpected.extend(name for name in ("cv2", HAND_REVIEW_GLYPHS) if (internal / name).exists())
    if unexpected:
        raise RuntimeError(f"excluded Qt/hand-review payload is present: {sorted(unexpected)}")
    if enabled:
        for relative, source in hand_review_sources(root).items():
            packaged = internal / relative
            if not packaged.is_file():
                raise RuntimeError(f"missing hand-review package file: {relative}")
            if _sha256(packaged) != _sha256(source):
                raise RuntimeError(f"hand-review package file differs from build input: {relative}")


def validate_hand_review_pyz_modules(exe_path: Path) -> None:
    """Verify frozen Guance.exe bundles C-level dynamic Python modules needed by hand-review."""
    if not exe_path.is_file():
        raise RuntimeError(f"missing frozen executable for PYZ validation: {exe_path}")
    from PyInstaller.archive.readers import CArchiveReader, ZlibArchiveReader

    archive = CArchiveReader(str(exe_path))
    if "PYZ.pyz" not in archive.toc:
        raise RuntimeError(f"frozen executable is missing PYZ.pyz: {exe_path}")
    with tempfile.TemporaryDirectory(prefix="guance-pyz-check-") as temp_dir:
        pyz_path = Path(temp_dir) / "PYZ.pyz"
        pyz_path.write_bytes(archive.extract("PYZ.pyz"))
        pyz = ZlibArchiveReader(str(pyz_path))
        present = set(pyz.toc.keys())
    missing = [name for name in HAND_REVIEW_PYZ_MODULES if name not in present]
    if missing:
        raise RuntimeError(
            f"hand-review frozen PYZ is missing required hidden modules: {missing}"
        )


def _file_inventory(root: Path) -> dict[str, tuple[int, str]]:
    return {
        file.relative_to(root).as_posix(): (file.stat().st_size, _sha256(file))
        for file in root.rglob("*")
        if file.is_file()
    }


def _require_same_inventory(source: Path, packaged: Path, *, label: str) -> None:
    expected = _file_inventory(source)
    actual = _file_inventory(packaged)
    missing = sorted(set(expected) - set(actual))
    mismatched = sorted(
        relative
        for relative in set(expected) & set(actual)
        if expected[relative] != actual[relative]
    )
    if missing or mismatched:
        details = [f"{label} validation failed"]
        if missing:
            details.append(f"missing={missing[:8]}")
        if mismatched:
            details.append(f"size_mismatch={mismatched[:8]}")
        raise RuntimeError("; ".join(details))


def bundle_provider_runtimes(profile: str = PROFILE_DEFAULT) -> dict[str, tuple[str, int | None]]:
    """Return allowed (runtime, schema_version) pairs per provider for one profile."""
    if profile == PROFILE_DANKS_ONNX:
        return {
            "fabledan": ("numpy", None),
            "danks_v3": ("onnx", 2),
            "danks_v4": ("onnx", 2),
            "danks_v5": ("onnx", 2),
        }
    return {
        "fabledan": ("numpy", None),
        "danks_v3": ("torch", 2),
    }


_BUNDLE_PROVIDER_RUNTIMES = bundle_provider_runtimes(PROFILE_DEFAULT)


def is_skipped_catalog_bundle(bundle: Path, *, profile: str) -> bool:
    """Return True when a catalog dir is a valid DanKS bundle for another runtime.

    Corrupt manifests or unknown runtime values return False so validation fails fast.
    """
    allowed = bundle_provider_runtimes(profile)
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if not isinstance(manifest, dict):
        return False
    provider = manifest.get("provider")
    runtime = manifest.get("runtime")
    if provider not in _DANKS_ONNX_PROVIDERS or runtime not in _DANKS_KNOWN_RUNTIMES:
        return False
    expected = allowed.get(provider)
    return expected is None or runtime != expected[0]


def _validate_bundle_directory(bundle: Path, *, legacy: bool,
                               profile: str = PROFILE_DEFAULT,
                               digests: dict[Path, str] | None = None) -> list[Path]:
    """Strictly validate one bundle directory; return its allowed file set.

    ``legacy=True`` keeps the historical top-level FableDan/numpy-only
    contract; the catalog layout enforces profile-specific DanKS V3 runtimes
    (``torch`` under ``danks-cpu``/``default`` and ``onnx`` under ``danks-onnx``).
    When ``digests`` is provided, computed SHA-256 digests are recorded in that
    caller-local mapping for reuse within the same validation call.
    """
    allowed_runtimes = bundle_provider_runtimes(profile)
    resolved_bundle = bundle.resolve()
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"model bundle manifest is missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        artifact = manifest["artifact"]
        provider = manifest.get("provider")
        expected_runtime, expected_schema = allowed_runtimes.get(provider, (None, None))
        if (expected_runtime is None or manifest.get("runtime") != expected_runtime
                or not isinstance(artifact, str)):
            raise ValueError(
                f"profile {profile!r} does not accept {provider}/{manifest.get('runtime')} bundles"
            )
        if legacy and provider != "fabledan":
            raise ValueError("only FableDan/numpy bundles are allowed in the default package")
        if expected_schema is not None and manifest.get("schema_version") != expected_schema:
            raise ValueError(f"{provider} bundle must declare schema_version={expected_schema}")
        relative = Path(*PurePosixPath(artifact).parts)
        if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
            raise ValueError("invalid artifact path")
        artifact_path = (bundle / relative).resolve()
        if not artifact_path.is_relative_to(resolved_bundle) or not artifact_path.is_file():
            raise ValueError("artifact is missing or escapes bundle")
        digest = _sha256(artifact_path)
        if digests is not None:
            digests[artifact_path] = digest
        if manifest.get("artifact_sha256") != digest:
            raise ValueError("artifact hash does not match manifest")
    except (OSError, UnicodeError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid default model bundle {manifest_path}: {exc}") from None
    allowed = {manifest_path.resolve(), artifact_path}
    is_dual_shared_blade = (
        provider == "danks_v5"
        and manifest.get("runtime_contract") == "danks.v5.dual_shared_blade.v1"
    )
    is_dual_native_s1 = (
        provider == "danks_v5"
        and manifest.get("runtime_contract") == "danks.v5.dual_native_s1.v1"
    )
    companion_rel = (
        (PurePosixPath(artifact).parent / "u0080_batched.onnx").as_posix()
        if is_dual_shared_blade
        else None
    )
    belief_rel = (
        (PurePosixPath(artifact).parent / "dual_belief_v2.onnx").as_posix()
        if is_dual_shared_blade
        else None
    )
    sums = bundle / "SHA256SUMS"
    if sums.exists():
        if not sums.is_file():
            raise RuntimeError(f"invalid model checksum file: {sums}")
        seen: set[str] = set()
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 2 or len(parts[0]) != 64 or any(c not in "0123456789abcdef" for c in parts[0]):
                raise RuntimeError(f"invalid model checksum entry: {sums}")
            checksum_path = PurePosixPath(parts[1].lstrip("*"))
            if checksum_path.is_absolute() or any(part in {"", ".", ".."} for part in checksum_path.parts):
                raise RuntimeError(f"invalid model checksum path: {sums}")
            key = checksum_path.as_posix()
            if key in seen:
                raise RuntimeError(f"duplicate model checksum entry: {sums}")
            seen.add(key)
            target = (bundle / Path(*checksum_path.parts)).resolve()
            if not target.is_relative_to(resolved_bundle) or not target.is_file():
                raise RuntimeError(f"model checksum mismatch: {sums}")
            if target == artifact_path:
                target_digest = digest
            else:
                target_digest = _sha256(target)
                if digests is not None:
                    digests[target] = target_digest
            if target_digest != parts[0]:
                raise RuntimeError(f"model checksum mismatch: {sums}")
            if companion_rel is not None and key == companion_rel:
                allowed.add(target)
            if belief_rel is not None and key == belief_rel:
                allowed.add(target)
        if PurePosixPath(artifact).as_posix() not in seen or manifest.get("artifact_sha256") != digest:
            raise RuntimeError(f"model checksum does not cover artifact: {sums}")
        if companion_rel is not None and companion_rel not in seen:
            raise RuntimeError(f"model checksum does not cover companion artifact {companion_rel}: {sums}")
        allowed.add(sums.resolve())
    elif is_dual_shared_blade or is_dual_native_s1:
        raise RuntimeError(f"{manifest.get('runtime_contract')} bundle requires SHA256SUMS: {bundle}")
    extras = [path for path in bundle.rglob("*") if path.is_file() and path.resolve() not in allowed]
    if extras:
        raise RuntimeError(f"unexpected files in model bundle: {[str(path) for path in extras[:4]]}")
    return sorted(allowed)


def _model_bundle_files(root: Path, *,
                        catalog_bundles: tuple[Path, ...] = (),
                        no_bundled_models: bool = False,
                        profile: str = PROFILE_DEFAULT,
                        digests: dict[Path, str] | None = None) -> list[tuple[Path, Path]]:
    """Return explicit source/package file pairs for approved default bundles."""
    if no_bundled_models:
        return []
    if catalog_bundles:
        pairs: list[tuple[Path, Path]] = []
        seen_names: set[str] = set()
        for bundle in catalog_bundles:
            resolved = bundle.resolve()
            if not resolved.is_dir():
                raise RuntimeError(f"selected catalog bundle directory is missing: {resolved}")
            if resolved.name in seen_names:
                raise RuntimeError(f"duplicate catalog bundle name: {resolved.name}")
            seen_names.add(resolved.name)
            for path in _validate_bundle_directory(resolved, legacy=False, profile=profile, digests=digests):
                destination = Path("data/models/catalog") / resolved.name
                pairs.append((path, destination.joinpath(*path.relative_to(resolved).parts)))
        return pairs
    source_root = root / "data" / "models"
    if not source_root.is_dir():
        return []
    pairs: list[tuple[Path, Path]] = []
    for bundle in sorted(path for path in source_root.iterdir() if path.is_dir()):
        if bundle.name == "catalog":
            continue  # strict catalog layout, scanned below
        for path in _validate_bundle_directory(bundle, legacy=True, profile=profile, digests=digests):
            destination = Path("data/models") / bundle.name
            pairs.append((path, destination.joinpath(*path.relative_to(bundle).parts)))
    catalog_root = source_root / "catalog"
    if catalog_root.is_dir():
        for bundle in sorted(path for path in catalog_root.iterdir() if path.is_dir()):
            if is_skipped_catalog_bundle(bundle, profile=profile):
                continue
            for path in _validate_bundle_directory(bundle, legacy=False, profile=profile, digests=digests):
                destination = Path("data/models/catalog") / bundle.name
                pairs.append((path, destination.joinpath(*path.relative_to(bundle).parts)))
    return pairs


def _marvel_inputs() -> dict[str, Path]:
    """Resolve and validate the explicit local-only MARVEL GPU build allowlist."""
    values = {
        "site_packages": os.environ.get(MARVEL_SITE_ENV, "").strip(),
        "source": os.environ.get(MARVEL_SOURCE_ENV, "").strip(),
        "checkpoint": os.environ.get(MARVEL_CHECKPOINT_ENV, "").strip(),
        "bundle": os.environ.get(MARVEL_BUNDLE_ENV, "").strip(),
    }
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise RuntimeError(f"marvel-gpu profile requires explicit asset env vars: {missing}")
    resolved = {name: Path(value).resolve() for name, value in values.items()}
    for name in ("site_packages", "source", "bundle"):
        if not resolved[name].is_dir():
            raise RuntimeError(f"marvel-gpu asset directory is missing: {name}={resolved[name]}")
    if not resolved["checkpoint"].is_file():
        raise RuntimeError(f"marvel-gpu checkpoint is missing: {resolved['checkpoint']}")
    torch_root = resolved["site_packages"] / "torch"
    if not (torch_root / "__init__.py").is_file():
        raise RuntimeError(f"marvel-gpu site-packages does not contain torch: {torch_root}")
    _sha, size = _sha256_size(resolved["checkpoint"])
    if (_sha != EXPECTED_MARVEL_CHECKPOINT_SHA256 or size != EXPECTED_MARVEL_CHECKPOINT_BYTES):
        raise RuntimeError("marvel-gpu checkpoint identity does not match the accepted iter2000 artifact")
    descriptor = json.loads((resolved["bundle"] / "deployment.json").read_text(encoding="utf-8"))
    if descriptor.get("checkpoint", {}).get("sha256") != EXPECTED_MARVEL_CHECKPOINT_SHA256:
        raise RuntimeError("marvel-gpu descriptor does not pin the accepted iter2000 checkpoint")
    _verify_source_tree(resolved["source"], descriptor)
    native = resolved["source"] / "nanopokerlib" / descriptor["runtime"]["native_filename"]
    native_sha, native_bytes = _sha256_size(native)
    if (native_sha != descriptor["runtime"]["native_sha256"]
            or native_bytes != descriptor["runtime"]["native_bytes"]):
        raise RuntimeError("marvel-gpu native extension identity does not match the descriptor")
    expected_bundle = set(_MARVEL_BUNDLE_FILES)
    actual_bundle = {path.name for path in resolved["bundle"].iterdir() if path.is_file()}
    if actual_bundle != expected_bundle:
        raise RuntimeError(
            f"marvel-gpu descriptor bundle must contain exactly {sorted(expected_bundle)}; "
            f"found {sorted(actual_bundle)}"
        )
    for line in (resolved["bundle"] / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2:
            raise RuntimeError("invalid marvel-gpu descriptor checksum entry")
        checksum, relative = parts[0], parts[1].lstrip("*")
        target = resolved["bundle"] / relative
        if not target.is_file() or _sha256(target) != checksum:
            raise RuntimeError(f"marvel-gpu descriptor checksum mismatch: {relative}")
    return resolved


def _sha256_size(path: Path) -> tuple[str, int]:
    digest = sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _verify_source_tree(source: Path, descriptor: dict) -> None:
    """Verify every descriptor-pinned source file exactly as the runtime will."""
    components = descriptor.get("source_fingerprint", {}).get("components", {})
    if not isinstance(components, dict) or not components:
        raise RuntimeError("marvel-gpu descriptor has no source fingerprint")
    seen = 0
    for component in components.values():
        for entry in component.get("files", []):
            relative = entry.get("path")
            if not isinstance(relative, str) or not relative:
                raise RuntimeError("invalid source fingerprint path")
            target = source.joinpath(*PurePosixPath(relative).parts)
            if not target.is_file():
                raise RuntimeError(f"marvel-gpu source file is missing: {relative}")
            raw = target.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            if (len(raw), sha256(raw).hexdigest()) != (entry.get("bytes"), entry.get("sha256")):
                raise RuntimeError(f"marvel-gpu source file identity mismatch: {relative}")
            seen += 1
    if seen < 100:
        raise RuntimeError(f"marvel-gpu source fingerprint is unexpectedly small: {seen}")


def _copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _install_marvel_runtime(package: Path, inputs: dict[str, Path]) -> dict[str, int]:
    """Copy the explicit local-only runtime allowlist into the frozen package."""
    internal = package / "_internal"
    runtime_root = internal / "marvel_runtime"
    site_target = runtime_root / "site-packages"
    copied = 0
    for package_name in _TORCH_RUNTIME_PACKAGES:
        package_source = inputs["site_packages"] / package_name
        if not (package_source / "__init__.py").is_file():
            raise RuntimeError(
                f"marvel-gpu site-packages does not contain required runtime package: {package_name}")
        package_target = site_target / package_name
        for path in sorted(package_source.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(package_source)
            if relative.parts and relative.parts[0] in _TORCH_SKIP_DIRS:
                continue
            if path.suffix.lower() in _TORCH_SKIP_SUFFIXES:
                continue
            _copy_file(path, package_target / relative)
            copied += 1
    typing_extensions = inputs["site_packages"] / "typing_extensions.py"
    if typing_extensions.is_file():
        _copy_file(typing_extensions, site_target / "typing_extensions.py")
    source_target = runtime_root / "source"
    if source_target.exists():
        shutil.rmtree(source_target)
    shutil.copytree(inputs["source"], source_target)
    checkpoint_target = runtime_root / "checkpoint" / inputs["checkpoint"].name
    _copy_file(inputs["checkpoint"], checkpoint_target)
    bundle_target = runtime_root / "bundles" / inputs["bundle"].name
    for name in _MARVEL_BUNDLE_FILES:
        _copy_file(inputs["bundle"] / name, bundle_target / name)
    return {
        "torch_files": copied,
        "source_files": sum(1 for path in source_target.rglob("*") if path.is_file()),
        "bundle_files": len(_MARVEL_BUNDLE_FILES),
    }


def _validate_marvel_package(package: Path, inputs: dict[str, Path]) -> None:
    internal = package / "_internal"
    runtime_root = internal / "marvel_runtime"
    torch_root = runtime_root / "site-packages" / "torch"
    required = [
        torch_root / "__init__.py",
        torch_root / "lib" / "torch_cuda.dll",
        torch_root / "lib" / "cudart64_12.dll",
        runtime_root / "site-packages" / "torchgen" / "__init__.py",
        runtime_root / "site-packages" / "sympy" / "__init__.py",
        runtime_root / "site-packages" / "mpmath" / "__init__.py",
        runtime_root / "source" / "nanopokerlib" / "_guandan_cpp.cp312-win_amd64.pyd",
        runtime_root / "source" / "guandan_marvel" / "__init__.py",
        runtime_root / "checkpoint" / inputs["checkpoint"].name,
        runtime_root / "bundles" / inputs["bundle"].name / "deployment.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"marvel-gpu package validation failed; missing: {missing}")
    if not any(torch_root.glob("_C*.pyd")):
        raise RuntimeError("marvel-gpu package validation failed; torch._C extension is missing")
    checkpoint = runtime_root / "checkpoint" / inputs["checkpoint"].name
    digest, size = _sha256_size(checkpoint)
    if (digest, size) != (EXPECTED_MARVEL_CHECKPOINT_SHA256, EXPECTED_MARVEL_CHECKPOINT_BYTES):
        raise RuntimeError("marvel-gpu package validation failed; checkpoint identity mismatch")
    descriptor = json.loads(
        (runtime_root / "bundles" / inputs["bundle"].name / "deployment.json").read_text(encoding="utf-8"))
    _verify_source_tree(runtime_root / "source", descriptor)
    if (internal / "runtime" / "mitmproxy").exists() or (internal / "runtime" / "capture").exists():
        raise RuntimeError("marvel-gpu package validation failed; capture runtime must be excluded")
    if list(package.rglob("python314.dll")):
        raise RuntimeError("marvel-gpu package validation failed; Python 3.14 payload is present")
    if list((torch_root / "lib").glob("*.lib")):
        raise RuntimeError("marvel-gpu package validation failed; static torch libraries are present")


def _verified_danks_native_files(native_dir: Path) -> list[tuple[str, Path]]:
    """Verify both manifest-pinned B1 DanKS native ``.pyd`` binaries."""
    specs = expected_native_specs()
    verified: list[tuple[str, Path]] = []
    for ext_name in DANKS_NATIVE_EXTENSIONS:
        spec = specs.get(ext_name)
        if not spec:
            raise RuntimeError(f"vendor_manifest.json missing native spec for {ext_name}")
        filename = str(spec.get("filename") or "")
        expected_sha = str(spec.get("sha256") or "")
        expected_bytes = int(spec.get("bytes") or 0)
        candidate = (native_dir / filename).resolve()
        if not candidate.is_file():
            raise RuntimeError(f"DanKS native binary missing: {candidate}")
        if candidate.stat().st_size != expected_bytes or _sha256(candidate) != expected_sha:
            raise RuntimeError(f"DanKS native binary identity mismatch: {candidate}")
        verified.append((filename, candidate))
    return verified


def _optional_verified_danks_v5_native_files(native_dir: Path) -> list[tuple[str, Path]]:
    """Verify optional manifest-pinned DanKS v5 C++20 native ``.pyd`` binaries when present."""
    specs = expected_v5_native_specs()
    verified: list[tuple[str, Path]] = []
    for ext_name in DANKS_V5_NATIVE_EXTENSIONS:
        spec = specs.get(ext_name)
        if not spec:
            continue
        filename = str(spec.get("filename") or "")
        expected_sha = str(spec.get("sha256") or "")
        expected_bytes = int(spec.get("bytes") or 0)
        if not filename or "/" in filename or "\\" in filename or len(expected_sha) != 64 or expected_bytes <= 0:
            raise RuntimeError(f"danks_v5 vendor_manifest.json has invalid native spec for {ext_name}")
        candidate = (native_dir / filename).resolve()
        if not candidate.is_file():
            continue
        if candidate.stat().st_size != expected_bytes or _sha256(candidate) != expected_sha:
            raise RuntimeError(f"DanKS v5 native binary identity mismatch: {candidate}")
        verified.append((filename, candidate))
    return verified


def _danks_inputs(rules_source: Path | None, *,
                  native_dir: Path | None = None,
                  root: Path | None = None) -> dict[str, Path]:
    """Resolve the local CPU Torch runtime allowlist for the danks-cpu profile.

    The DanKS V3 loader is strictly CPU (fail-closed device policy), so the
    current interpreter's own site-packages supply the trusted runtime; no
    CUDA payload and no MARVEL assets are required.
    """
    try:
        site_packages = Path(metadata.distribution("torch").locate_file("")).resolve()
    except metadata.PackageNotFoundError:
        raise RuntimeError("danks-cpu profile requires a CPU torch wheel in the build interpreter") from None
    torch_lib = site_packages / "torch" / "lib"
    if not (torch_lib.parent / "__init__.py").is_file():
        raise RuntimeError(f"danks-cpu profile requires torch in the current interpreter: {site_packages}")
    if not (torch_lib / "torch_cpu.dll").is_file() or any(torch_lib.glob("*cuda*.dll")):
        raise RuntimeError(f"danks-cpu profile requires the Windows CPU torch wheel: {torch_lib}")
    if not list((site_packages / "torch").glob("_C*.pyd")):
        raise RuntimeError("danks-cpu profile validation failed; torch._C extension is missing")
    inputs = {"site_packages": site_packages}
    if rules_source is not None:
        rules_source = rules_source.resolve()
        verified_rules_files(rules_source)
        inputs["rules_source"] = rules_source
    resolved_native: Path | None = None
    if native_dir is not None:
        resolved_native = native_dir.resolve()
        _verified_danks_native_files(resolved_native)
    elif root is not None:
        default_native = (root / "runtime" / "local" / "danks_native").resolve()
        if default_native.is_dir():
            _verified_danks_native_files(default_native)
            resolved_native = default_native
    if resolved_native is not None:
        inputs["native_dir"] = resolved_native
    return inputs


def _validate_rules_output(rules: Path, dist: Path, work: Path, *, clean: bool) -> None:
    # COLLECT replaces dist/Guance even without --clean. The last release can
    # itself be the input for the next build's four verified rules files.
    if rules.is_relative_to(dist if clean else dist / "Guance") or rules.is_relative_to(work):
        raise RuntimeError("DanKS rules source overlaps build output; select separate --dist-dir and --work-dir")


def _validate_danks_bundle(bundle: Path, *,
                           expected_sha256: str | None = CHECKPOINT_SHA256,
                           expected_bytes: int | None = CHECKPOINT_BYTES) -> None:
    _validate_bundle_directory(bundle, legacy=False)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("provider") != "danks_v3":
        raise RuntimeError("danks-cpu package validation failed; default bundle must be DanKS V3")
    if expected_sha256 is not None and manifest.get("artifact_sha256") != expected_sha256:
        raise RuntimeError("danks-cpu package validation failed; unexpected DanKS checkpoint identity")
    if expected_bytes is not None and (bundle / manifest["artifact"]).stat().st_size != expected_bytes:
        raise RuntimeError("danks-cpu package validation failed; unexpected DanKS checkpoint identity")


def _skip_danks_runtime_file(package_name: str, relative: Path) -> bool:
    if relative.parts and relative.parts[0] in _TORCH_SKIP_DIRS:
        return True
    if any(part in _TORCH_SKIP_NESTED_DIRS for part in relative.parts[:-1]):
        return True
    if relative.suffix.lower() in _TORCH_SKIP_SUFFIXES:
        return True
    full_parts = (package_name, *relative.parts)
    if full_parts in _DANKS_TORCH_SKIP_FILES:
        return True
    return any(
        full_parts[:len(prefix)] == prefix for prefix in _DANKS_TORCH_SKIP_PREFIXES
    )


def _install_danks_runtime(package: Path, inputs: dict[str, Path]) -> dict[str, int]:
    """Copy the explicit CPU Torch allowlist into the frozen package."""
    internal = package / "_internal"
    runtime_root = internal / DANKS_RUNTIME_DIR_NAME
    site_target = runtime_root / "site-packages"
    copied = 0
    for package_name in _TORCH_RUNTIME_PACKAGES:
        package_source = inputs["site_packages"] / package_name
        if not (package_source / "__init__.py").is_file():
            raise RuntimeError(
                f"danks-cpu site-packages does not contain required runtime package: {package_name}")
        package_target = site_target / package_name
        for path in sorted(package_source.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(package_source)
            if _skip_danks_runtime_file(package_name, relative):
                continue
            _copy_file(path, package_target / relative)
            copied += 1
    typing_extensions = inputs["site_packages"] / "typing_extensions.py"
    if typing_extensions.is_file():
        _copy_file(typing_extensions, site_target / "typing_extensions.py")
        copied += 1
    rules_source = inputs.get("rules_source")
    if rules_source is not None:
        for relative in verified_rules_files(rules_source):
            _copy_file(rules_source / relative, runtime_root / DANKS_RULES_DIR_NAME / relative)
            copied += 1
    native_dir = inputs.get("native_dir")
    native_copied = 0
    if native_dir is not None:
        for filename, source in (
            *_verified_danks_native_files(native_dir),
            *_optional_verified_danks_v5_native_files(native_dir),
        ):
            _copy_file(source, runtime_root / DANKS_NATIVE_DIR_NAME / filename)
            native_copied += 1
            copied += 1
    return {"copied": copied, "native_binaries": native_copied}


def _validate_danks_package(package: Path, inputs: dict[str, Path], *,
                            catalog_bundles: tuple[Path, ...] = (),
                            root: Path | None = None) -> None:
    internal = package / "_internal"
    runtime_root = internal / DANKS_RUNTIME_DIR_NAME
    torch_root = runtime_root / "site-packages" / "torch"
    required = [
        torch_root / "__init__.py",
        torch_root / "lib" / "torch_cpu.dll",
        runtime_root / "site-packages" / "torchgen" / "__init__.py",
        runtime_root / "site-packages" / "sympy" / "__init__.py",
        runtime_root / "site-packages" / "mpmath" / "__init__.py",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"danks-cpu package validation failed; missing: {missing}")
    if (internal / "torch").exists():
        raise RuntimeError("danks-cpu package validation failed; duplicate top-level _internal/torch is present")
    if not any(torch_root.glob("_C*.pyd")):
        raise RuntimeError("danks-cpu package validation failed; torch._C extension is missing")
    if any((torch_root / "lib").glob("*cuda*.dll")):
        raise RuntimeError("danks-cpu package validation failed; CUDA libraries are present")
    if catalog_bundles:
        for bundle in catalog_bundles:
            _validate_danks_bundle(
                internal / "data" / "models" / "catalog" / bundle.name,
                expected_sha256=None, expected_bytes=None,
            )
    else:
        _validate_danks_bundle(internal / "data" / "models" / "catalog" / DANKS_BUNDLE_DIR_NAME)
    if (internal / "marvel_runtime").exists():
        raise RuntimeError("danks-cpu package validation failed; MARVEL runtime is present")
    if "native_dir" in inputs:
        packaged_native = runtime_root / DANKS_NATIVE_DIR_NAME
        _verified_danks_native_files(packaged_native)
        packaged_manifest = internal / DANKS_VENDOR_MANIFEST
        if not packaged_manifest.is_file():
            raise RuntimeError("danks-cpu package validation failed; vendor_manifest.json is missing")
        if root is not None:
            source_manifest = root / "src" / DANKS_VENDOR_MANIFEST
            if source_manifest.is_file() and _sha256(packaged_manifest) != _sha256(source_manifest):
                raise RuntimeError("danks-cpu package validation failed; vendor_manifest.json differs from source")
    go_helper = internal / "runtime" / "capture" / "guance-capture.exe"
    mitm_helper = internal / "runtime" / "mitmproxy"
    if "rules_source" in inputs:
        rules_root = runtime_root / DANKS_RULES_DIR_NAME
        try:
            verified = set(verified_rules_files(rules_root))
        except ValueError as exc:
            raise RuntimeError(f"packaged DanKS rules validation failed: {exc}") from exc
        if set(_file_inventory(rules_root)) != {path.as_posix() for path in verified}:
            raise RuntimeError("packaged DanKS rules contain unexpected files")
    elif go_helper.is_file() or mitm_helper.exists():
        raise RuntimeError("danks-cpu capture runtime requires verified rules")
    if any(
        not (mitm_helper.exists() and path.is_relative_to(mitm_helper / "_internal"))
        for path in package.rglob("python314.dll")
    ):
        raise RuntimeError("danks-cpu package validation failed; Python 3.14 payload is present")
    if list((torch_root / "lib").glob("*.lib")):
        raise RuntimeError("danks-cpu package validation failed; static torch libraries are present")


def _ort_required_binaries(ort_capi: Path) -> dict[str, Path]:
    """Return all 3 required Windows CPU ONNX Runtime native binaries under capi/."""
    required: dict[str, Path] = {}
    for fixed in ("onnxruntime.dll", "onnxruntime_providers_shared.dll"):
        candidate = ort_capi / fixed
        if not candidate.is_file():
            raise RuntimeError(f"danks-onnx profile missing required onnxruntime binary: {candidate}")
        required[fixed] = candidate
    pybind = sorted(
        path for path in ort_capi.glob("onnxruntime_pybind11_state*.pyd") if path.is_file()
    )
    if len(pybind) != 1:
        raise RuntimeError(
            "danks-onnx profile requires exactly one onnxruntime_pybind11_state*.pyd "
            f"in {ort_capi}; found {[path.name for path in pybind]}"
        )
    required[pybind[0].name] = pybind[0]
    return required


def _forbidden_ort_provider_files(root: Path) -> list[str]:
    found: set[str] = set()
    if not root.is_dir():
        return []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        lower = path.name.lower()
        if any(token in lower for token in _ORT_FORBIDDEN_PROVIDER_TOKENS):
            found.add(path.relative_to(root).as_posix())
    return sorted(found)


def _validate_danks_onnx_bundle(bundle: Path, *, prevalidated: bool = False) -> None:
    """Strictly verify one DanKS V3/V4/V5 ONNX bundle directory."""
    if not prevalidated:
        _validate_bundle_directory(bundle, legacy=False, profile=PROFILE_DANKS_ONNX)
    if not (bundle / "SHA256SUMS").is_file():
        raise RuntimeError(f"danks-onnx package validation failed; SHA256SUMS is missing: {bundle}")
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("provider") not in _DANKS_ONNX_PROVIDERS:
        raise RuntimeError("danks-onnx package validation failed; bundle must be DanKS V3, V4, or V5")
    if (manifest.get("runtime") != "onnx"
            or manifest.get("backend") != "onnx"
            or manifest.get("artifact_format") != "onnx"):
        raise RuntimeError(
            f"danks-onnx package validation failed; bundle must declare onnx runtime/backend/format: {bundle}"
        )
    if Path(str(manifest.get("artifact") or "")).suffix.lower() != ".onnx":
        raise RuntimeError(f"danks-onnx package validation failed; artifact must be .onnx: {bundle}")


def _danks_onnx_inputs(rules_source: Path | None, *,
                       native_dir: Path | None = None,
                       root: Path | None = None) -> dict[str, Path]:
    """Resolve the CPU ONNX Runtime wheel allowlist without requiring torch."""
    try:
        dist = metadata.distribution("onnxruntime")
        site_packages = Path(dist.locate_file("")).resolve()
    except metadata.PackageNotFoundError:
        raise RuntimeError(
            "danks-onnx profile requires a CPU onnxruntime wheel in the build interpreter"
        ) from None
    ort_root = site_packages / "onnxruntime"
    ort_capi = ort_root / "capi"
    missing_top = [
        str(ort_root / name)
        for name in _ORT_REQUIRED_TOP_FILES
        if not (ort_root / name).is_file()
    ]
    if missing_top or not ort_capi.is_dir() or not (ort_capi / "__init__.py").is_file():
        raise RuntimeError(
            f"danks-onnx profile requires a complete onnxruntime package in {site_packages}; "
            f"missing={missing_top}"
        )
    forbidden = _forbidden_ort_provider_files(ort_capi)
    if forbidden:
        raise RuntimeError(
            f"danks-onnx profile requires a CPU-only onnxruntime wheel; forbidden provider files: {forbidden}"
        )
    _ort_required_binaries(ort_capi)
    dist_info_raw = getattr(dist, "_path", None)
    dist_info = Path(dist_info_raw).resolve() if dist_info_raw is not None else None
    if dist_info is None or not dist_info.is_dir():
        matches = sorted(path for path in site_packages.glob("onnxruntime-*.dist-info") if path.is_dir())
        dist_info = matches[0].resolve() if matches else None
    if dist_info is None or not (dist_info / "METADATA").is_file():
        raise RuntimeError(
            f"danks-onnx profile requires onnxruntime .dist-info METADATA in {site_packages}"
        )
    inputs: dict[str, Path] = {
        "site_packages": site_packages,
        "ort_dist_info": dist_info,
    }
    if rules_source is not None:
        rules_source = rules_source.resolve()
        verified_rules_files(rules_source)
        inputs["rules_source"] = rules_source
    resolved_native: Path | None = None
    if native_dir is not None:
        resolved_native = native_dir.resolve()
        _verified_danks_native_files(resolved_native)
    elif root is not None:
        default_native = (root / "runtime" / "local" / "danks_native").resolve()
        if default_native.is_dir():
            _verified_danks_native_files(default_native)
            resolved_native = default_native
    if resolved_native is not None:
        inputs["native_dir"] = resolved_native
    return inputs


def _skip_ort_capi_file(relative: Path) -> bool:
    if any(part in _ORT_SKIP_DIRS for part in relative.parts[:-1]):
        return True
    if relative.suffix.lower() in _ORT_SKIP_SUFFIXES:
        return True
    lower = relative.name.lower()
    if lower in _CONTROLLED_CRT_NAMES:
        return True
    return any(token in lower for token in _ORT_FORBIDDEN_PROVIDER_TOKENS)


def _install_danks_onnx_runtime(package: Path, inputs: dict[str, Path]) -> dict[str, int]:
    """Copy ONLY the verified minimal CPU ONNX Runtime closure into danks_runtime."""
    internal = package / "_internal"
    runtime_root = internal / DANKS_RUNTIME_DIR_NAME
    site_target = runtime_root / "site-packages"
    if site_target.exists():
        shutil.rmtree(site_target)
    ort_source = inputs["site_packages"] / "onnxruntime"
    ort_target = site_target / "onnxruntime"
    copied = 0
    for name in _ORT_REQUIRED_TOP_FILES:
        source_file = ort_source / name
        if not source_file.is_file():
            raise RuntimeError(f"danks-onnx required top-level file is missing: {source_file}")
        _copy_file(source_file, ort_target / name)
        copied += 1
    capi_source = ort_source / "capi"
    capi_target = ort_target / "capi"
    for path in sorted(capi_source.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(capi_source)
        if _skip_ort_capi_file(relative):
            continue
        _copy_file(path, capi_target / relative)
        copied += 1
    dist_info_source = inputs["ort_dist_info"]
    dist_info_target = site_target / dist_info_source.name
    dist_info_copied = 0
    for path in sorted(dist_info_source.iterdir()):
        if not path.is_file():
            continue
        upper = path.name.upper()
        if path.name in _ORT_DIST_INFO_KEEP_NAMES or upper.startswith(("LICENSE", "NOTICE", "COPYING")):
            _copy_file(path, dist_info_target / path.name)
            dist_info_copied += 1
            copied += 1
    if not (dist_info_target / "METADATA").is_file():
        raise RuntimeError(f"danks-onnx failed to install METADATA from {dist_info_source}")
    rules_source = inputs.get("rules_source")
    if rules_source is not None:
        for relative in verified_rules_files(rules_source):
            _copy_file(rules_source / relative, runtime_root / DANKS_RULES_DIR_NAME / relative)
            copied += 1
    native_dir = inputs.get("native_dir")
    native_copied = 0
    if native_dir is not None:
        for filename, source in (
            *_verified_danks_native_files(native_dir),
            *_optional_verified_danks_v5_native_files(native_dir),
        ):
            _copy_file(source, runtime_root / DANKS_NATIVE_DIR_NAME / filename)
            native_copied += 1
            copied += 1
    return {
        "copied": copied,
        "dist_info_files": dist_info_copied,
        "native_binaries": native_copied,
    }


def _validate_danks_onnx_package(package: Path, inputs: dict[str, Path], *,
                                 catalog_bundles: tuple[Path, ...] = (),
                                 no_bundled_models: bool = False,
                                 root: Path | None = None,
                                 bundles_prevalidated: bool = False) -> None:
    internal = package / "_internal"
    runtime_root = internal / DANKS_RUNTIME_DIR_NAME
    site_root = runtime_root / "site-packages"
    ort_root = site_root / "onnxruntime"
    ort_capi = ort_root / "capi"
    required = [
        *(ort_root / name for name in _ORT_REQUIRED_TOP_FILES),
        ort_capi / "__init__.py",
        site_root / inputs["ort_dist_info"].name / "METADATA",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"danks-onnx package validation failed; missing: {missing}")
    source_bins = _ort_required_binaries(inputs["site_packages"] / "onnxruntime" / "capi")
    packaged_bins = _ort_required_binaries(ort_capi)
    if set(packaged_bins) != set(source_bins):
        raise RuntimeError(
            "danks-onnx package validation failed; onnxruntime binary set mismatch: "
            f"expected={sorted(source_bins)} actual={sorted(packaged_bins)}"
        )
    for name, source_path in source_bins.items():
        packaged_path = packaged_bins[name]
        if (packaged_path.stat().st_size != source_path.stat().st_size
                or _sha256(packaged_path) != _sha256(source_path)):
            raise RuntimeError(
                f"danks-onnx package validation failed; onnxruntime binary differs from wheel: {name}"
            )
    if (internal / "torch").exists() or (site_root / "torch").exists():
        raise RuntimeError("danks-onnx package validation failed; torch package is present")
    if (internal / "onnxruntime").exists() or (internal / "onnx").exists():
        raise RuntimeError("danks-onnx package validation failed; top-level _internal/onnxruntime is present")
    if (internal / "marvel_runtime").exists():
        raise RuntimeError("danks-onnx package validation failed; MARVEL runtime is present")
    torch_dlls = sorted(
        path.relative_to(package).as_posix()
        for path in package.rglob("*")
        if path.is_file() and path.suffix.lower() == ".dll" and path.name.lower().startswith("torch")
    )
    if torch_dlls:
        raise RuntimeError(f"danks-onnx package validation failed; torch DLLs are present: {torch_dlls}")
    forbidden_providers = _forbidden_ort_provider_files(runtime_root)
    if forbidden_providers:
        raise RuntimeError(
            f"danks-onnx package validation failed; forbidden GPU/DML/TRT provider files present: {forbidden_providers}"
        )
    duplicate_crts = sorted(
        path.relative_to(runtime_root).as_posix()
        for path in runtime_root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".dll" and path.name.lower() in _CONTROLLED_CRT_NAMES
    )
    if duplicate_crts:
        raise RuntimeError(
            f"danks-onnx package validation failed; duplicate CRT DLLs in danks_runtime: {duplicate_crts}"
        )
    if any(path.is_file() and path.suffix.lower() == ".lib" for path in runtime_root.rglob("*")):
        raise RuntimeError("danks-onnx package validation failed; static libraries are present in danks_runtime")
    stray_pt = sorted(
        path.relative_to(package).as_posix()
        for path in package.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pt"
    )
    if stray_pt:
        raise RuntimeError(f"danks-onnx package validation failed; .pt weights are present: {stray_pt}")
    models_root = internal / "data" / "models"
    catalog_root = models_root / "catalog"
    if no_bundled_models:
        stray_onnx = sorted(
            path.relative_to(package).as_posix()
            for path in package.rglob("*")
            if path.is_file() and path.suffix.lower() == ".onnx"
        )
        if stray_onnx:
            raise RuntimeError(
                f"danks-onnx thin package validation failed; bundled .onnx weights present: {stray_onnx}"
            )
    else:
        if not catalog_root.is_dir():
            raise RuntimeError("danks-onnx package validation failed; catalog directory is missing")
        validated_dirs: set[Path] = set()
        if catalog_bundles:
            for bundle in catalog_bundles:
                packaged_bundle = (catalog_root / bundle.name).resolve()
                if bundles_prevalidated:
                    if not packaged_bundle.is_dir():
                        raise RuntimeError(
                            f"danks-onnx package validation failed; catalog bundle is missing: {packaged_bundle}"
                        )
                elif packaged_bundle not in validated_dirs:
                    _validate_bundle_directory(packaged_bundle, legacy=False, profile=PROFILE_DANKS_ONNX)
                    validated_dirs.add(packaged_bundle)
        danks_bundle_count = 0
        for bundle_dir in sorted(path for path in catalog_root.iterdir() if path.is_dir()):
            resolved_dir = bundle_dir.resolve()
            if not bundles_prevalidated and resolved_dir not in validated_dirs:
                _validate_bundle_directory(bundle_dir, legacy=False, profile=PROFILE_DANKS_ONNX)
                validated_dirs.add(resolved_dir)
            manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("provider") in _DANKS_ONNX_PROVIDERS:
                _validate_danks_onnx_bundle(bundle_dir, prevalidated=True)
                danks_bundle_count += 1
        if danks_bundle_count == 0:
            raise RuntimeError(
                "danks-onnx package validation failed; at least one verified DanKS V3 ONNX bundle (or DanKS V4/V5 ONNX bundle) is required"
            )
    if "native_dir" in inputs:
        packaged_native = runtime_root / DANKS_NATIVE_DIR_NAME
        _verified_danks_native_files(packaged_native)
        src_v5_native = _optional_verified_danks_v5_native_files(inputs["native_dir"])
        pkg_v5_native = _optional_verified_danks_v5_native_files(packaged_native)
        if [name for name, _ in pkg_v5_native] != [name for name, _ in src_v5_native]:
            raise RuntimeError("danks-onnx package validation failed; DanKS v5 native binary mismatch")
        packaged_manifest = internal / DANKS_VENDOR_MANIFEST
        if not packaged_manifest.is_file():
            raise RuntimeError("danks-onnx package validation failed; vendor_manifest.json is missing")
        if root is not None:
            source_manifest = root / "src" / DANKS_VENDOR_MANIFEST
            if source_manifest.is_file() and _sha256(packaged_manifest) != _sha256(source_manifest):
                raise RuntimeError("danks-onnx package validation failed; vendor_manifest.json differs from source")
            source_v5_manifest = root / "src" / DANKS_V5_VENDOR_MANIFEST
            packaged_v5_manifest = internal / DANKS_V5_VENDOR_MANIFEST
            if source_v5_manifest.is_file():
                if not packaged_v5_manifest.is_file():
                    raise RuntimeError("danks-onnx package validation failed; danks_v5 vendor_manifest.json is missing")
                if _sha256(packaged_v5_manifest) != _sha256(source_v5_manifest):
                    raise RuntimeError("danks-onnx package validation failed; danks_v5 vendor_manifest.json differs from source")
    go_helper = internal / "runtime" / "capture" / "guance-capture.exe"
    mitm_helper = internal / "runtime" / "mitmproxy"
    if "rules_source" in inputs:
        rules_root = runtime_root / DANKS_RULES_DIR_NAME
        try:
            verified = set(verified_rules_files(rules_root))
        except ValueError as exc:
            raise RuntimeError(f"packaged DanKS rules validation failed: {exc}") from exc
        if set(_file_inventory(rules_root)) != {path.as_posix() for path in verified}:
            raise RuntimeError("packaged DanKS rules contain unexpected files")
    elif go_helper.is_file() or mitm_helper.exists():
        raise RuntimeError("danks-onnx capture runtime requires verified rules")
    if any(
        not (mitm_helper.exists() and path.is_relative_to(mitm_helper / "_internal"))
        for path in package.rglob("python314.dll")
    ):
        raise RuntimeError("danks-onnx package validation failed; Python 3.14 payload is present")


def _validate_package(root: Path, package: Path | None = None, *, capture_runtime: bool = True,
                      capture_backend: str = CAPTURE_BACKEND_AUTO,
                      marvel_inputs: dict[str, Path] | None = None,
                      danks_inputs: dict[str, Path] | None = None,
                      danks_onnx_inputs: dict[str, Path] | None = None,
                      catalog_bundles: tuple[Path, ...] = (),
                      exclude_legacy_model: bool = False,
                      no_bundled_models: bool = False,
                      profile: str | None = None) -> None:
    package = package if package is not None else root / "release" / "Guance"
    internal = package / "_internal"
    if profile is not None:
        resolved_profile = profile
    elif danks_onnx_inputs is not None:
        resolved_profile = PROFILE_DANKS_ONNX
    elif danks_inputs is not None:
        resolved_profile = PROFILE_DANKS_CPU
    elif marvel_inputs is not None:
        resolved_profile = PROFILE_MARVEL_GPU
    else:
        resolved_profile = PROFILE_DEFAULT
    use_go_capture = False
    if capture_runtime:
        if capture_backend == CAPTURE_BACKEND_GO:
            use_go_capture = True
        elif capture_backend == CAPTURE_BACKEND_MITMPROXY:
            use_go_capture = False
        else:
            use_go_capture = (internal / "runtime" / "capture" / "guance-capture.exe").is_file()
    capture_required: list[Path] = []
    if capture_runtime:
        if use_go_capture:
            capture_required = [internal / "runtime" / "capture" / "guance-capture.exe"]
        else:
            capture_required = [
                internal / "runtime" / "mitmproxy" / "mitmdump.exe",
                internal / "runtime" / "mitmproxy" / "addon.py",
                internal / "runtime" / "mitmproxy" / "_internal",
            ]
    required = [
        package / "Guance.exe",
        internal / "app.ico",
        internal / "guance" / "presentation" / "qml" / "Main.qml",
        internal / "guance" / "presentation" / "qml" / "SettingsPage.qml",
        internal / "PySide6" / "plugins" / "platforms" / "qwindows.dll",
        internal / "PySide6" / "plugins" / "platforms" / "qoffscreen.dll",
        *(internal / "PySide6" / name for name in sorted(QT_ROOT_DLLS)),
        internal / "PySide6" / "qml" / "QtQuick" / "qmldir",
        internal / "PySide6" / "qml" / "QtQuick" / "Controls" / "qmldir",
        internal / "PySide6" / "qml" / "QtQuick" / "Controls" / "qtquickcontrols2plugin.dll",
        internal / "PySide6" / "qml" / "QtQuick" / "Controls" / "Basic" / "qmldir",
        internal / "PySide6" / "qml" / "QtQuick" / "Controls" / "Basic" / "impl" / "qtquickcontrols2basicstyleimplplugin.dll",
        internal / "PySide6" / "qml" / "QtQuick" / "Controls" / "impl" / "qtquickcontrols2implplugin.dll",
        internal / "PySide6" / "qml" / "QtQuick" / "Templates" / "qtquicktemplates2plugin.dll",
        internal / "PySide6" / "qml" / "QtQuick" / "Layouts" / "qmldir",
        internal / "PySide6" / "qml" / "QtQuick" / "Window" / "qmldir",
        internal / "PySide6" / "qml" / "QtQuick" / "Dialogs" / "qmldir",
        internal / "PySide6" / "qml" / "QtQuick" / "Dialogs" / "qtquickdialogsplugin.dll",
        internal / "PySide6" / "qml" / "QtQuick" / "Dialogs" / "quickimpl" / "qmldir",
        internal / "PySide6" / "qml" / "QtQuick" / "Dialogs" / "quickimpl" / "qtquickdialogs2quickimplplugin.dll",
        internal / "PySide6" / "qml" / "QtQuick" / "Controls" / "Basic" / "qtquickcontrols2basicstyleplugin.dll",
        internal / "PySide6" / "qml" / "QtQuick" / "Layouts" / "qquicklayoutsplugin.dll",
        internal / "PySide6" / "qml" / "QtQuick" / "Window" / "quickwindowplugin.dll",
        *capture_required,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"package validation failed; missing required files: {missing}")
    hand_review_enabled = danks_inputs is not None or danks_onnx_inputs is not None
    validate_hand_review_package(
        root, internal, enabled=hand_review_enabled,
    )
    if hand_review_enabled:
        validate_hand_review_pyz_modules(package / "Guance.exe")

    _require_same_inventory(
        root / "src" / "guance" / "presentation" / "qml",
        internal / "guance" / "presentation" / "qml",
        label="application QML",
    )
    if capture_runtime:
        if use_go_capture:
            source_go = root / "runtime" / "capture" / "guance-capture.exe"
            packaged_go = internal / "runtime" / "capture" / "guance-capture.exe"
            if not source_go.is_file() or _sha256(source_go) != _sha256(packaged_go):
                raise RuntimeError("package validation failed; packaged guance-capture.exe differs from build input")
            if (internal / "runtime" / "mitmproxy").exists():
                raise RuntimeError("package validation failed; legacy mitmproxy runtime is present alongside Go capture helper")
            if list(package.rglob("python314.dll")):
                raise RuntimeError("package validation failed; Python 3.14 payload is present in Go capture package")
        else:
            _require_same_inventory(
                root / "runtime" / "mitmproxy",
                internal / "runtime" / "mitmproxy",
                label="mitmproxy frozen runtime",
            )
            if (internal / "runtime" / "capture").exists():
                raise RuntimeError("package validation failed; Go capture runtime is present alongside legacy mitmproxy")
    elif (internal / "runtime" / "mitmproxy").exists() or (internal / "runtime" / "capture").exists():
        raise RuntimeError("package validation failed; excluded capture runtime is present")
    model = root / "data" / "profiles" / "tencent_daguandan" / "models" / "best.npz"
    packaged_model = internal / "data" / "profiles" / "tencent_daguandan" / "models" / "best.npz"
    if exclude_legacy_model:
        if packaged_model.exists():
            raise RuntimeError("package validation failed; excluded legacy model best.npz is present")
    elif model.is_file() and (not packaged_model.is_file() or _sha256(model) != _sha256(packaged_model)):
        raise RuntimeError("package validation failed; packaged legacy model differs from the source model")

    source_digests: dict[Path, str] = {}
    expected_bundles = _model_bundle_files(
        root, catalog_bundles=catalog_bundles, no_bundled_models=no_bundled_models,
        profile=resolved_profile, digests=source_digests,
    )
    actual_bundle_root = internal / "data" / "models"
    # Expected destinations are relative to _internal (they carry the
    # data/models prefix); compare against the same base.
    actual_bundle_files = {path.relative_to(internal).as_posix(): path
                           for path in actual_bundle_root.rglob("*") if path.is_file()} if actual_bundle_root.is_dir() else {}
    expected_bundle_names = {destination.as_posix().replace("\\", "/"): source
                             for source, destination in expected_bundles}
    if set(actual_bundle_files) != set(expected_bundle_names):
        raise RuntimeError("package validation failed; model bundle contains undeclared or missing files")
    for relative, source in expected_bundle_names.items():
        packaged = actual_bundle_files[relative]
        source_digest = source_digests.get(source.resolve())
        if source_digest is None:
            source_digest = _sha256(source)
        if source_digest != _sha256(packaged):
            raise RuntimeError(f"package validation failed; model bundle file differs: {relative}")

    # These are deliberate guardrails against accidentally reintroducing the
    # broad PySide6 collection that caused the original 800 MB package.
    forbidden = [
        internal / "PySide6" / "qml" / "QtQuick3D",
        internal / "PySide6" / "qml" / "QtQuick" / "VirtualKeyboard",
        internal / "PySide6" / "qml" / "QtQuick" / "Controls" / "FluentWinUI3",
        internal / "PySide6" / "opengl32sw.dll",
        internal / "PySide6" / "QtWidgets.pyd",
        internal / "PySide6" / "Qt6Widgets.dll",
        internal / "PySide6" / "Qt6LabsPlatform.dll",
        internal / "torch",
        internal / "onnxruntime",
        internal / "onnx",
        internal / "PIL",
        internal / "lxml",
        internal / "Pythonwin",
        internal / "win32com",
    ]
    present = [str(path) for path in forbidden if path.exists()]
    if present:
        raise RuntimeError(f"package validation failed; excluded Qt payload is present: {present}")

    if marvel_inputs is not None:
        _validate_marvel_package(package, marvel_inputs)
    elif (internal / "marvel_runtime").exists():
        raise RuntimeError("package validation failed; MARVEL runtime is present in a non-GPU profile")
    if danks_inputs is not None and danks_onnx_inputs is not None:
        raise RuntimeError("package validation failed; danks-cpu and danks-onnx inputs are mutually exclusive")
    if danks_inputs is not None:
        _validate_danks_package(
            package, danks_inputs, catalog_bundles=catalog_bundles, root=root,
        )
    elif danks_onnx_inputs is not None:
        _validate_danks_onnx_package(
            package, danks_onnx_inputs, catalog_bundles=catalog_bundles,
            no_bundled_models=no_bundled_models, root=root,
            bundles_prevalidated=True,
        )
    elif (internal / DANKS_RUNTIME_DIR_NAME).exists():
        raise RuntimeError("package validation failed; DanKS runtime is present in a non-danks profile")


def _project_version(root: Path) -> str:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return "0.1.0"
    try:
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        version = str(data.get("project", {}).get("version") or "").strip()
        return version or "0.1.0"
    except (OSError, ValueError):
        return "0.1.0"


ARCHIVE_LEVELS = ("fast", "balanced", "ultra")
SELF_TEST_BAT_NAME = "自检模型与环境.bat"
_SELF_TEST_BAT_CONTENT = (
    "@echo off\r\n"
    "setlocal EnableExtensions\r\n"
    "chcp 65001 >nul\r\n"
    "title 掼策 Guance - 模型与环境真机自检\r\n"
    "set \"PYTHONUTF8=1\"\r\n"
    "set \"PYTHONIOENCODING=utf-8\"\r\n"
    "echo ================================================================\r\n"
    "echo   掼策 Guance - 新王 S1 模型与运行环境真机自检（免开局）\r\n"
    "echo ================================================================\r\n"
    "echo.\r\n"
    "\"%~dp0Guance.exe\" --self-test-model %*\r\n"
    "set \"RC=%ERRORLEVEL%\"\r\n"
    "echo.\r\n"
    "if %RC% EQU 0 (\r\n"
    "    echo [自检结果] PASS ^(退出码 0^) - 本机环境与双原生加速正常，可直接实战！\r\n"
    ") else (\r\n"
    "    echo [自检结果] FAIL ^(退出码 %RC%^) - 请查看上方报错信息，勿直接上桌。\r\n"
    ")\r\n"
    "echo.\r\n"
    "pause\r\n"
    "exit /b %RC%\r\n"
)


def _write_self_test_launcher(package_dir: Path) -> Path:
    """Write double-click Windows self-test launcher into the release package root."""
    launcher = package_dir / SELF_TEST_BAT_NAME
    launcher.write_bytes(_SELF_TEST_BAT_CONTENT.encode("utf-8"))
    return launcher


_ARCHIVE_LEVEL_MX = {
    "fast": 1,
    "balanced": 3,
    "ultra": 9,
}


def _find_7z_executable() -> str | None:
    found = shutil.which("7z") or shutil.which("7za")
    if found:
        return found
    for candidate in (
        Path(r"C:\Program Files\7-Zip\7z.exe"),
        Path(r"C:\Program Files (x86)\7-Zip\7z.exe"),
    ):
        if candidate.is_file():
            return str(candidate)
    if os.name == "nt":
        try:
            import winreg
        except ImportError:
            return None
        for hive, subkey in (
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\7-Zip"),
            (winreg.HKEY_CURRENT_USER, r"SOFTWARE\7-Zip"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\7-Zip"),
        ):
            try:
                with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ) as key:
                    for value_name in ("Path64", "Path"):
                        try:
                            raw_dir, _ = winreg.QueryValueEx(key, value_name)
                        except OSError:
                            continue
                        if isinstance(raw_dir, str) and raw_dir.strip():
                            candidate = Path(raw_dir.strip()) / "7z.exe"
                            if candidate.is_file():
                                return str(candidate)
            except OSError:
                continue
    return None


def create_distribution_archive(
    package_dir: Path,
    archive_path: Path,
    *,
    fmt: str,
    archive_level: str = "fast",
) -> dict[str, object]:
    """Create a verified portable distribution archive (.7z LZMA2 or .zip) plus .sha256."""
    if fmt not in {"7z", "zip"}:
        raise ValueError(f"unsupported distribution archive format: {fmt}")
    if archive_level not in _ARCHIVE_LEVEL_MX:
        raise ValueError(f"unsupported distribution archive level: {archive_level}")
    package_dir = package_dir.resolve()
    if not package_dir.is_dir():
        raise RuntimeError(f"distribution archive source directory is missing: {package_dir}")
    archive_path = archive_path.resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(path for path in package_dir.rglob("*") if path.is_file())
    if not files:
        raise RuntimeError(f"distribution archive source directory is empty: {package_dir}")
    source_bytes = sum(path.stat().st_size for path in files)
    tmp_archive = archive_path.with_name(archive_path.name + ".tmp")
    if tmp_archive.exists():
        tmp_archive.unlink()
    try:
        if fmt == "7z":
            sevenz = _find_7z_executable()
            if sevenz:
                mx = _ARCHIVE_LEVEL_MX[archive_level]
                has_onnx = any(path.suffix.lower() == ".onnx" for path in files)
                has_non_onnx = any(path.suffix.lower() != ".onnx" for path in files)
                if archive_level in {"fast", "balanced"} and has_onnx and has_non_onnx:
                    step1 = [
                        sevenz, "a", "-t7z", "-m0=lzma2", f"-mx={mx}", "-mmt=on", "-ms=16m",
                        "-xr!*.onnx", "-y", str(tmp_archive), package_dir.name,
                    ]
                    proc1 = subprocess.run(
                        step1, cwd=package_dir.parent, capture_output=True, text=True, check=False,
                    )
                    if proc1.returncode != 0 or not tmp_archive.is_file():
                        raise RuntimeError(
                            f"7z archive creation step 1 failed (exit={proc1.returncode}): {proc1.stderr[-500:]}"
                        )
                    step2 = [
                        sevenz, "a", "-t7z", "-mx=0", "-y", str(tmp_archive),
                        f"-ir!{package_dir.name}\\*.onnx",
                    ]
                    proc2 = subprocess.run(
                        step2, cwd=package_dir.parent, capture_output=True, text=True, check=False,
                    )
                    if proc2.returncode != 0 or not tmp_archive.is_file():
                        raise RuntimeError(
                            f"7z archive creation step 2 (store .onnx) failed (exit={proc2.returncode}): {proc2.stderr[-500:]}"
                        )
                else:
                    solid_flag = "-ms=on" if archive_level == "ultra" else "-ms=16m"
                    cmd = [
                        sevenz, "a", "-t7z", "-m0=lzma2", f"-mx={mx}", "-mmt=on", solid_flag,
                        "-y", str(tmp_archive), package_dir.name,
                    ]
                    proc = subprocess.run(
                        cmd, cwd=package_dir.parent, capture_output=True, text=True, check=False,
                    )
                    if proc.returncode != 0 or not tmp_archive.is_file():
                        raise RuntimeError(
                            f"7z archive creation failed (exit={proc.returncode}): {proc.stderr[-500:]}"
                        )
                verify = subprocess.run(
                    [sevenz, "t", str(tmp_archive)],
                    cwd=package_dir.parent, capture_output=True, text=True, check=False,
                )
                if verify.returncode != 0:
                    raise RuntimeError(f"7z archive integrity test failed: {verify.stderr[-500:]}")
                backend = "7z-cli"
            else:
                try:
                    import py7zr
                except ImportError as exc:
                    raise RuntimeError(
                        "7z archive creation requires 7z.exe on PATH or py7zr (pip install py7zr)"
                    ) from exc
                filters = [{"id": py7zr.FILTER_LZMA2, "preset": 7}]
                with py7zr.SevenZipFile(tmp_archive, mode="w", filters=filters) as zf:
                    for file in files:
                        arcname = f"{package_dir.name}/{file.relative_to(package_dir).as_posix()}"
                        zf.write(file, arcname=arcname)
                with py7zr.SevenZipFile(tmp_archive, mode="r") as check:
                    bad = check.testzip()
                    if bad is not None:
                        raise RuntimeError(f"7z archive integrity check failed on member: {bad}")
                backend = f"py7zr-{getattr(py7zr, '__version__', 'unknown')}"
        else:
            with zipfile.ZipFile(
                tmp_archive, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
            ) as zf:
                for file in files:
                    arcname = f"{package_dir.name}/{file.relative_to(package_dir).as_posix()}"
                    zf.write(file, arcname=arcname)
            with zipfile.ZipFile(tmp_archive, mode="r") as check:
                bad = check.testzip()
                if bad is not None:
                    raise RuntimeError(f"zip archive integrity check failed on member: {bad}")
            backend = "zipfile-deflate6"

        tmp_archive.replace(archive_path)
    except Exception:
        if tmp_archive.exists():
            tmp_archive.unlink()
        raise

    digest = _sha256(archive_path)
    archive_bytes = archive_path.stat().st_size
    sha256_path = archive_path.with_name(archive_path.name + ".sha256")
    sha256_path.write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    return {
        "archive": str(archive_path),
        "sha256_file": str(sha256_path),
        "format": fmt,
        "archive_level": archive_level,
        "backend": backend,
        "bytes": archive_bytes,
        "source_bytes": source_bytes,
        "ratio": round(archive_bytes / max(1, source_bytes), 4),
        "file_count": len(files),
        "sha256": digest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="remove only the selected dist/work directories before rebuilding",
    )
    parser.add_argument(
        "--dist-dir", type=Path, default=None,
        help="PyInstaller dist root (defaults to repository release/)",
    )
    parser.add_argument(
        "--work-dir", type=Path, default=None,
        help="PyInstaller analysis/work root (defaults to build/pyinstaller/)",
    )
    parser.add_argument(
        "--exclude-capture-runtime", action="store_true",
        help="build an evaluation-only package without the independently frozen capture helper",
    )
    parser.add_argument(
        "--capture-backend",
        choices=(CAPTURE_BACKEND_GO, CAPTURE_BACKEND_MITMPROXY),
        default=CAPTURE_BACKEND_GO,
        help="capture helper backend when capture runtime is included (default: go single-binary guance-capture.exe)",
    )
    parser.add_argument(
        "--profile",
        choices=(PROFILE_DEFAULT, PROFILE_MARVEL_GPU, PROFILE_DANKS_CPU, PROFILE_DANKS_ONNX),
        default=PROFILE_DEFAULT,
        help="packaging profile; marvel-gpu adds the explicit local Torch/MARVEL allowlist, "
             "danks-cpu adds CPU Torch, the DanKS catalog bundle and window hand review, "
             "danks-onnx replaces CPU Torch with minimal CPU ONNX Runtime for .onnx bundles",
    )
    parser.add_argument("--danks-rules-source", type=Path,
                        help="verified GD-RULES source root for danks-cpu/danks-onnx builds that include capture")
    parser.add_argument(
        "--danks-native-dir", type=Path, default=None,
        help="optional directory containing manifest-verified B1 DanKS native .pyd binaries "
             "(auto-detects runtime/local/danks_native when present for danks-cpu/danks-onnx)",
    )
    parser.add_argument(
        "--catalog-bundle", action="append", type=Path, default=[],
        help="explicit verified catalog bundle directory to package instead of sweeping all data/models/",
    )
    parser.add_argument(
        "--exclude-legacy-model", action="store_true",
        help="omit legacy data/profiles/tencent_daguandan/models/best.npz from the package",
    )
    parser.add_argument(
        "--no-bundled-models", action="store_true",
        help="omit bundled catalog model weights (thin danks-onnx release synced via remote model hub)",
    )
    parser.add_argument(
        "--model-hub-preset",
        type=Path,
        default=None,
        help="optional local model_hub.json to seal as portable_v1 into <package>/config/model_hub.json (never committed to Git)",
    )
    parser.add_argument(
        "--dist-archive",
        choices=("none", "7z", "zip"),
        default="none",
        help="optional portable distribution archive to build after validation (7z uses parallel LZMA2)",
    )
    parser.add_argument(
        "--archive-level",
        choices=ARCHIVE_LEVELS,
        default="balanced",
        help="compression preset for --dist-archive 7z when using 7z-cli (default: balanced)",
    )
    parser.add_argument(
        "--dist-output",
        type=Path,
        default=None,
        help="optional output path for --dist-archive (defaults to <dist>/Guance-<version>-<profile>-win64.<ext>)",
    )
    parser.add_argument(
        "--emqx-preset",
        type=Path,
        default=None,
        help="optional local EMQX preset JSON to seal as portable_v1 into <package>/config/emqx_preset.json (never committed to Git)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    catalog_bundles = tuple(path.resolve() for path in args.catalog_bundle)
    marvel_inputs = None
    danks_inputs = None
    danks_onnx_inputs = None
    if args.danks_rules_source is not None and (args.profile not in HAND_REVIEW_PROFILES
                                               or args.exclude_capture_runtime):
        parser.error("--danks-rules-source is only used by danks-cpu/danks-onnx with capture")
    if args.danks_native_dir is not None and args.profile not in HAND_REVIEW_PROFILES:
        parser.error("--danks-native-dir is only used by danks-cpu/danks-onnx")
    if args.profile == PROFILE_MARVEL_GPU:
        if not args.exclude_capture_runtime:
            raise SystemExit("marvel-gpu profile requires --exclude-capture-runtime")
        try:
            marvel_inputs = _marvel_inputs()
        except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise SystemExit(f"marvel-gpu asset validation failed: {exc}") from None
    if args.profile == PROFILE_DANKS_CPU:
        if not args.exclude_capture_runtime and args.danks_rules_source is None:
            parser.error("danks-cpu with capture requires --danks-rules-source")
        try:
            danks_inputs = _danks_inputs(
                args.danks_rules_source, native_dir=args.danks_native_dir, root=root,
            )
            if catalog_bundles:
                for bundle in catalog_bundles:
                    _validate_danks_bundle(bundle, expected_sha256=None, expected_bytes=None)
            else:
                _validate_danks_bundle(root / "data" / "models" / "catalog" / DANKS_BUNDLE_DIR_NAME)
            hand_review_sources(root)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SystemExit(f"danks-cpu asset validation failed: {exc}") from None
    if args.profile == PROFILE_DANKS_ONNX:
        if not args.exclude_capture_runtime and args.danks_rules_source is None:
            parser.error("danks-onnx with capture requires --danks-rules-source")
        try:
            danks_onnx_inputs = _danks_onnx_inputs(
                args.danks_rules_source, native_dir=args.danks_native_dir, root=root,
            )
            if args.no_bundled_models:
                if catalog_bundles:
                    raise RuntimeError("--no-bundled-models cannot be combined with --catalog-bundle")
            elif catalog_bundles:
                danks_count = 0
                for bundle in catalog_bundles:
                    _validate_bundle_directory(bundle, legacy=False, profile=PROFILE_DANKS_ONNX)
                    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
                    if manifest.get("provider") in _DANKS_ONNX_PROVIDERS:
                        _validate_danks_onnx_bundle(bundle, prevalidated=True)
                        danks_count += 1
                if danks_count == 0:
                    raise RuntimeError(
                        "danks-onnx profile requires at least one verified DanKS V3 ONNX bundle (or DanKS V4/V5 ONNX bundle)"
                    )
            else:
                catalog_root = root / "data" / "models" / "catalog"
                danks_count = 0
                if catalog_root.is_dir():
                    for bundle in sorted(path for path in catalog_root.iterdir() if path.is_dir()):
                        if is_skipped_catalog_bundle(bundle, profile=PROFILE_DANKS_ONNX):
                            continue
                        _validate_bundle_directory(bundle, legacy=False, profile=PROFILE_DANKS_ONNX)
                        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
                        if manifest.get("provider") in _DANKS_ONNX_PROVIDERS:
                            _validate_danks_onnx_bundle(bundle, prevalidated=True)
                            danks_count += 1
                if danks_count == 0:
                    raise RuntimeError(
                        "danks-onnx profile found no DanKS V3 ONNX bundle (or DanKS V4/V5 ONNX bundle) in data/models/catalog; "
                        "pass --catalog-bundle <onnx-bundle-dir>"
                    )
            hand_review_sources(root)
        except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            raise SystemExit(f"danks-onnx asset validation failed: {exc}") from None
    dist = (args.dist_dir if args.dist_dir is not None else root / "release").resolve()
    work_root = (args.work_dir if args.work_dir is not None else root / "build" / "pyinstaller").resolve()
    work = _mode_work_directory(
        work_root, exclude_capture_runtime=args.exclude_capture_runtime
    ).resolve()
    if args.profile != PROFILE_DEFAULT:
        work = (work_root / f"{_mode_work_directory(work_root, exclude_capture_runtime=args.exclude_capture_runtime).name}-{args.profile}").resolve()
    active_danks_inputs = danks_inputs if danks_inputs is not None else danks_onnx_inputs
    try:
        _validate_output_paths(
            root, dist, work,
            custom=args.dist_dir is not None or args.work_dir is not None,
        )
        if active_danks_inputs is not None and "rules_source" in active_danks_inputs:
            _validate_rules_output(active_danks_inputs["rules_source"], dist, work, clean=args.clean)
        if args.exclude_capture_runtime:
            _validate_packaging_inputs(root, exclude_capture_runtime=True)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None

    identity = _build_identity(exclude_capture_runtime=args.exclude_capture_runtime)
    print(json.dumps({
        "build_identity": identity,
        "profile": args.profile,
        "capture_runtime": "excluded" if args.exclude_capture_runtime else "included",
        "capture_backend": None if args.exclude_capture_runtime else args.capture_backend,
        "catalog_bundles": [path.name for path in catalog_bundles],
        "no_bundled_models": bool(args.no_bundled_models),
        "exclude_legacy_model": bool(args.exclude_legacy_model),
        "archive_level": args.archive_level,
        "danks_native": str(active_danks_inputs["native_dir"]) if active_danks_inputs and "native_dir" in active_danks_inputs else None,
        "dist": str(dist),
        "work": str(work),
    }, sort_keys=True))

    before_size = _tree_size(dist / "Guance")
    started = time.perf_counter()
    try:
        if args.clean:
            _remove_tree(dist, root=root)
            _remove_tree(work, root=root)

        if not args.exclude_capture_runtime:
            prepare = subprocess.run(
                [sys.executable, str(root / "scripts" / "prepare_runtime.py"),
                 "--backend", args.capture_backend],
                cwd=root,
                check=False,
            )
            if prepare.returncode:
                raise RuntimeError(f"runtime preparation failed with exit code {prepare.returncode}")
            _validate_packaging_inputs(
                root,
                exclude_capture_runtime=False,
                capture_backend=args.capture_backend,
            )

        command = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--distpath",
            str(dist),
            "--workpath",
            str(work),
        ]
        if args.clean:
            command.append("--clean")
        command.append(str(root / "Guance.spec"))

        build_env = _build_environment(
            exclude_capture_runtime=args.exclude_capture_runtime,
            profile=args.profile,
            catalog_bundles=catalog_bundles,
            exclude_legacy_model=args.exclude_legacy_model,
            no_bundled_models=bool(args.no_bundled_models),
            capture_backend=args.capture_backend,
        )
        build = subprocess.run(command, cwd=root, env=build_env, check=False)
        if build.returncode:
            raise RuntimeError(f"PyInstaller failed with exit code {build.returncode}")

        if marvel_inputs is not None:
            installed = _install_marvel_runtime(dist / "Guance", marvel_inputs)
            print(json.dumps({"marvel_runtime_installed": installed}, sort_keys=True))
        if danks_inputs is not None:
            installed = _install_danks_runtime(dist / "Guance", danks_inputs)
            print(json.dumps({"danks_runtime_installed": installed}, sort_keys=True))
        if danks_onnx_inputs is not None:
            installed = _install_danks_onnx_runtime(dist / "Guance", danks_onnx_inputs)
            print(json.dumps({"danks_onnx_runtime_installed": installed}, sort_keys=True))
        _validate_package(
            root, dist / "Guance", capture_runtime=not args.exclude_capture_runtime,
            capture_backend=args.capture_backend,
            marvel_inputs=marvel_inputs, danks_inputs=danks_inputs,
            danks_onnx_inputs=danks_onnx_inputs,
            catalog_bundles=catalog_bundles,
            exclude_legacy_model=args.exclude_legacy_model,
            no_bundled_models=bool(args.no_bundled_models),
            profile=args.profile,
        )
        if args.model_hub_preset is not None:
            from dataclasses import replace as _dc_replace
            from guance.infrastructure.model.hub_preset import (
                DEFAULT_MODEL_HUB_FILENAME,
                load_model_hub_preset_file,
                redact_model_hub_config,
                write_portable_model_hub_preset,
            )

            hub_cfg = load_model_hub_preset_file(args.model_hub_preset.resolve(), source="release_build")
            dest_hub_dir = dist / "Guance" / "config"
            dest_hub_dir.mkdir(parents=True, exist_ok=True)
            if hub_cfg.ca_cert_path:
                src_ca = Path(hub_cfg.ca_cert_path)
                if src_ca.is_file():
                    dest_ca = dest_hub_dir / "model_hub_ca.pem"
                    shutil.copy2(src_ca, dest_ca)
                    hub_cfg = _dc_replace(hub_cfg, ca_cert_path="model_hub_ca.pem")
            dest_hub = dest_hub_dir / DEFAULT_MODEL_HUB_FILENAME
            write_portable_model_hub_preset(dest_hub, hub_cfg)
            print(
                json.dumps(
                    {
                        "model_hub_preset_installed": str(dest_hub),
                        "model_hub_preset": redact_model_hub_config(hub_cfg),
                    },
                    sort_keys=True,
                )
            )
        if args.emqx_preset is not None:
            from guance.infrastructure.sync.preset_store import (
                DEFAULT_PRESET_FILENAME,
                load_preset_file,
                redact_peer_sync_config,
                write_portable_preset,
            )

            preset_cfg = load_preset_file(args.emqx_preset.resolve(), source="release_build")
            dest_preset = dist / "Guance" / "config" / DEFAULT_PRESET_FILENAME
            write_portable_preset(dest_preset, preset_cfg)
            print(
                json.dumps(
                    {
                        "emqx_preset_installed": str(dest_preset),
                        "emqx_preset": redact_peer_sync_config(preset_cfg),
                    },
                    sort_keys=True,
                )
            )
        self_test_bat = _write_self_test_launcher(dist / "Guance")
        print(json.dumps({"self_test_launcher_installed": str(self_test_bat)}, sort_keys=True))
        if args.dist_archive != "none":
            version = _project_version(root)
            default_name = f"Guance-{version}-{args.profile}-win64.{args.dist_archive}"
            archive_path = (args.dist_output if args.dist_output is not None else dist / default_name).resolve()
            archive_info = create_distribution_archive(
                dist / "Guance", archive_path, fmt=args.dist_archive,
                archive_level=args.archive_level,
            )
            print(json.dumps({"dist_archive": archive_info}, sort_keys=True))
    except (OSError, RuntimeError) as exc:
        elapsed = time.perf_counter() - started
        print(f"build failed after {elapsed:.1f}s: {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - started
    after_size = _tree_size(dist / "Guance")
    print(f"build complete: {dist / 'Guance'}")
    print(f"size: before={before_size:,} bytes after={after_size:,} bytes")
    print(f"elapsed: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
