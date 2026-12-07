"""Prepare the bundled capture helper runtime for a local Windows build.

Defaults to compiling the single-binary Go capture helper
``runtime/capture/guance-capture.exe`` from ``tools/guance-capture``.
Pass ``--backend mitmproxy`` to prepare the legacy standalone mitmproxy runtime.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


def _metadata(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _source_files(source: Path) -> dict[Path, Path]:
    files = {Path("mitmdump.exe"): source / "mitmdump.exe"}
    files.update(
        {
            file.relative_to(source): file
            for file in (source / "_internal").rglob("*")
            if file.is_file()
        }
    )
    return files


def _matches(source: Path, destination: Path, addon: Path) -> bool:
    try:
        for relative, source_file in _source_files(source).items():
            if _metadata(source_file) != _metadata(destination / relative):
                return False
        return _metadata(addon) == _metadata(destination / "addon.py")
    except FileNotFoundError:
        return False


def _write_manifest(path: Path, source: Path, addon: Path) -> None:
    payload = {
        "source": str(source),
        "source_files": {
            relative.as_posix(): {
                "size": source_file.stat().st_size,
                "mtime_ns": source_file.stat().st_mtime_ns,
            }
            for relative, source_file in _source_files(source).items()
        },
        "addon": {
            "size": addon.stat().st_size,
            "mtime_ns": addon.stat().st_mtime_ns,
        },
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _go_source_files(source_dir: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for name in ("go.mod", "go.sum"):
        candidate = source_dir / name
        if candidate.is_file():
            files[name] = candidate
    for path in sorted(source_dir.rglob("*.go")):
        if path.is_file() and not path.name.endswith("_test.go"):
            files[path.relative_to(source_dir).as_posix()] = path
    return files


def _go_manifest_payload(source_dir: Path, output_binary: Path) -> dict[str, object]:
    return {
        "backend": "go",
        "source": str(source_dir),
        "source_files": {
            key: {
                "size": path.stat().st_size,
                "mtime_ns": path.stat().st_mtime_ns,
            }
            for key, path in sorted(_go_source_files(source_dir).items())
        },
        "binary": {
            "name": output_binary.name,
            "size": output_binary.stat().st_size,
            "mtime_ns": output_binary.stat().st_mtime_ns,
        },
    }


def _go_matches(manifest_path: Path, source_dir: Path, output_binary: Path) -> bool:
    if not output_binary.is_file() or not manifest_path.is_file():
        return False
    try:
        recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
        current = _go_manifest_payload(source_dir, output_binary)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return recorded == current


def _find_go_executable() -> str:
    found = shutil.which("go")
    if found:
        return found
    default_win = Path(r"C:\Program Files\Go\bin\go.exe")
    if default_win.is_file():
        return str(default_win)
    raise SystemExit("Go toolchain (go.exe) was not found; install Go or pass --backend mitmproxy")


def _prepare_go(root: Path, destination: Path, *, force: bool) -> int:
    source_dir = (root / "tools" / "guance-capture").resolve()
    if not (source_dir / "go.mod").is_file() or not (source_dir / "main.go").is_file():
        raise SystemExit(f"guance-capture Go source is missing under {source_dir}")

    destination.mkdir(parents=True, exist_ok=True)
    output_binary = destination / "guance-capture.exe"
    manifest_path = destination.parent / ".capture-runtime.json"

    if not force and _go_matches(manifest_path, source_dir, output_binary):
        print(f"prepared {output_binary} (incremental; unchanged)")
        return 0

    go_exe = _find_go_executable()
    env = os.environ.copy()
    env.setdefault("CGO_ENABLED", "0")
    command = [
        go_exe,
        "build",
        "-trimpath",
        "-ldflags=-s -w",
        "-o",
        str(output_binary),
        ".",
    ]
    result = subprocess.run(command, cwd=source_dir, env=env, check=False)
    if result.returncode != 0 or not output_binary.is_file():
        raise SystemExit(f"failed to build guance-capture.exe (exit={result.returncode})")

    payload = _go_manifest_payload(source_dir, output_binary)
    temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    print(f"prepared {output_binary} ({output_binary.stat().st_size:,} bytes)")
    return 0


def _prepare_mitmproxy(root: Path, source: Path, destination: Path, *, force: bool) -> int:
    addon = root / "src" / "guance" / "infrastructure" / "capture" / "addon.py"
    helper = source / "mitmdump.exe"
    internal = source / "_internal"

    if not helper.is_file() or not internal.is_dir():
        raise SystemExit(f"mitmproxy standalone runtime not found under {source}")
    if not addon.is_file():
        raise SystemExit(f"Guance capture addon is missing: {addon}")

    destination.mkdir(parents=True, exist_ok=True)
    if not force and _matches(source, destination, addon):
        print(f"prepared {destination} (incremental; unchanged)")
        return 0

    copied = 0
    for relative, source_file in _source_files(source).items():
        destination_file = destination / relative
        destination_file.parent.mkdir(parents=True, exist_ok=True)
        if force or not destination_file.is_file() or _metadata(source_file) != _metadata(destination_file):
            shutil.copy2(source_file, destination_file)
            copied += 1

    destination_addon = destination / "addon.py"
    if force or not destination_addon.is_file() or _metadata(addon) != _metadata(destination_addon):
        shutil.copy2(addon, destination_addon)
        copied += 1

    # The manifest lives beside runtime/mitmproxy, so it is not included in
    # the shipped frozen runtime. Unknown existing files are intentionally
    # retained; this pass never deletes mitmproxy _internal files.
    _write_manifest(destination.parent / ".mitmproxy-runtime.json", source, addon)
    print(f"prepared {destination} ({copied} files copied; existing files retained)")
    return 0


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("go", "mitmproxy"),
        default="go",
        help="capture helper backend to prepare (default: go single-binary guance-capture.exe)",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(r"C:\Program Files\mitmproxy\bin"),
        help="mitmproxy standalone bin directory (used only with --backend mitmproxy)",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=None,
        help="prepared runtime directory (defaults to runtime/capture or runtime/mitmproxy)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rebuild or recopy even when the incremental check matches",
    )
    args = parser.parse_args()

    if args.backend == "go":
        destination = (args.destination or (root / "runtime" / "capture")).resolve()
        return _prepare_go(root, destination, force=args.force)

    source = args.source.resolve()
    destination = (args.destination or (root / "runtime" / "mitmproxy")).resolve()
    return _prepare_mitmproxy(root, source, destination, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())
