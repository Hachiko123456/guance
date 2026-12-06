"""Prepare and SHA-256-verify local DanKS V3 native C++ extensions (B1).

Copies the manifest-pinned ``cp312-win_amd64.pyd`` extensions from an upstream
DanKS checkout into the gitignored ``runtime/local/danks_native/`` directory
and verifies that an isolated ``python -I`` subprocess loads both modules
cleanly under ``GUANCE_DANKS_NATIVE=1``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from guance.infrastructure.model.danks_v3.native_loader import (  # noqa: E402
    NATIVE_DIR_ENV,
    NATIVE_MODE_ENV,
    REQUIRED_EXTENSIONS,
    expected_native_specs,
    resolve_native_dir,
)

DEFAULT_SOURCE = Path(r"D:\project\DanKS\versions\v3\DanKS\retrieval\native_cpp")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_native_binaries(source_dir: Path, dest_dir: Path) -> dict[str, object]:
    specs = expected_native_specs()
    missing_specs = [name for name in REQUIRED_EXTENSIONS if name not in specs]
    if missing_specs:
        raise RuntimeError(f"vendor_manifest.json missing optional_native_binaries specs: {missing_specs}")

    source_dir = source_dir.resolve()
    dest_dir = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)

    staged: dict[str, dict[str, object]] = {}
    for ext_name in REQUIRED_EXTENSIONS:
        spec = specs[ext_name]
        filename = str(spec["filename"])
        expected_sha = str(spec["sha256"])
        expected_bytes = int(spec["bytes"])
        src_path = source_dir / filename
        if not src_path.is_file():
            raise RuntimeError(f"upstream native extension missing: {src_path}")
        if src_path.stat().st_size != expected_bytes:
            raise RuntimeError(
                f"source size mismatch for {filename}: "
                f"{src_path.stat().st_size} != {expected_bytes}"
            )
        src_sha = _sha256_file(src_path)
        if src_sha != expected_sha:
            raise RuntimeError(
                f"source SHA-256 mismatch for {filename}: {src_sha} != {expected_sha}"
            )
        dst_path = dest_dir / filename
        if dst_path.is_file() and dst_path.stat().st_size == expected_bytes and _sha256_file(dst_path) == expected_sha:
            action = "up_to_date"
        else:
            tmp_path = dest_dir / f".{filename}.staging"
            shutil.copy2(src_path, tmp_path)
            if _sha256_file(tmp_path) != expected_sha:
                tmp_path.unlink(missing_ok=True)
                raise RuntimeError(f"staged copy verification failed for {filename}")
            os.replace(tmp_path, dst_path)
            action = "copied"
        staged[ext_name] = {
            "path": str(dst_path),
            "bytes": expected_bytes,
            "sha256": expected_sha,
            "action": action,
        }

    # Verify in a real isolated subprocess from an unrelated working directory.
    probe = (
        "import json, sys; "
        f"sys.path.insert(0, {str(SRC_ROOT)!r}); "
        "from guance.infrastructure.model.danks_v3.native_loader import ensure_native_ready, native_status; "
        "from guance.infrastructure.model.danks_v3.vendor.danks.retrieval import native_cover, native_actor_core; "
        "mode = ensure_native_ready(); "
        "print(json.dumps({'backend': mode, 'cover': native_cover.available(), "
        "'actor': native_actor_core.available(), 'status': native_status()}))"
    )
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env[NATIVE_MODE_ENV] = "1"
    env[NATIVE_DIR_ENV] = str(dest_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    with tempfile.TemporaryDirectory(prefix="guance-native-probe-") as tmp_cwd:
        completed = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", "-c", probe],
            cwd=tmp_cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"isolated native probe failed (rc={completed.returncode}): "
            f"{completed.stderr or completed.stdout}"
        )
    probe_result = json.loads(completed.stdout.strip().splitlines()[-1])
    if probe_result.get("backend") != "native" or not (probe_result.get("cover") and probe_result.get("actor")):
        raise RuntimeError(f"unexpected native probe result: {probe_result}")
    return {"dest_dir": str(dest_dir), "binaries": staged, "probe": probe_result}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="directory containing upstream DanKS cp312-win_amd64.pyd files",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="target runtime directory (defaults to runtime/local/danks_native)",
    )
    args = parser.parse_args()
    dest = args.dest if args.dest is not None else resolve_native_dir()
    report = prepare_native_binaries(args.source, dest)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
