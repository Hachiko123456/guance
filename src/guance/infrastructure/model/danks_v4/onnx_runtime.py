"""Strict CPU ONNX Runtime loader & inference wrapper for DanKS v4 (v45) deploy models.

Security & fail-closed contract (aligned with danks_v3/onnx_runtime.py):
- Never imports ``onnxruntime`` or ``torch`` at module import time (lazy load inside
  :func:`load_onnx_v4_model` only, preserving architecture import boundaries).
- Rejects symlinks / Windows reparse points and oversized files (> 128 MB).
- Performs a single ``path.read_bytes()`` read, verifies SHA-256 on the in-memory
  buffer (eliminating TOCTOU races), and constructs ``ort.InferenceSession`` strictly
  from in-memory bytes so ``TensorProto.EXTERNAL`` relative-path traversal fails closed.
- Pins ``providers=["CPUExecutionProvider"]``, ``ORT_SEQUENTIAL``, ``ORT_ENABLE_ALL``,
  ``inter_op_num_threads=1``, and ``log_severity_level=3`` (prevents C++ stdout noise
  from corrupting the JSONL worker protocol).
- Verifies all 12 semantic contract fields (including ``schema_sha256``) directly from
  ``session.get_modelmeta().custom_metadata_map`` (zero runtime dependency on ``onnx``)
  and validates exact 3-input / 2-output ``tensor(float)`` signatures (with dynamic
  ``num_actions`` axis) plus probe forwards at ``N=1`` and ``N=2``.
- Rejects non-finite inputs and empty action sets (``N < 1``) explicitly before ORT.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..selection import is_reparse_point
from .vendor import schema

MAX_ONNX_V4_MODEL_BYTES = 128 * 1024 * 1024
THREADS_ENV = "GUANCE_DANKS_ONNX_THREADS"
DEFAULT_INTRA_OP_THREADS = 2


class DanksV4LoaderError(ValueError):
    """Strict loader / contract failure for DanKS v4 ONNX models."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


EXPECTED_SEMANTIC_METADATA: dict[str, str] = {
    "model_family": "danks_v4",
    "schema_version": str(schema.SCHEMA_VERSION),
    "schema_sha256": str(schema.SCHEMA_SHA256),
    "arch_version": "v45",
    "state_dim": str(schema.STATE_DIM),
    "action_dim": str(schema.ACTION_DIM),
    "history_len": str(schema.HISTORY_LEN),
    "history_dim": str(schema.HISTORY_DIM),
    "action_kind_dim": str(schema.ACTION_KIND_DIM),
    "use_belief_in_actor": "true",
    "use_card_conv": "true",
    "history_encoder_type": "transformer",
}


def verify_v4_vendor_manifest() -> dict[str, Any]:
    """Verify vendored DanKS v4 pure-NumPy core files against vendor_manifest.json."""
    vendor_dir = Path(__file__).resolve().parent / "vendor"
    manifest_path = vendor_dir / "vendor_manifest.json"
    if not manifest_path.is_file():
        raise DanksV4LoaderError("MODEL_LOAD_FAILED", "danks_v4 vendor_manifest.json is missing")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != schema.SCHEMA_VERSION:
        raise DanksV4LoaderError("MODEL_VERSION_UNSUPPORTED", "danks_v4 vendor schema_version mismatch")
    if data.get("schema_sha256") != schema.SCHEMA_SHA256:
        raise DanksV4LoaderError("MODEL_VERSION_UNSUPPORTED", "danks_v4 vendor schema_sha256 mismatch")
    entries = data.get("files") or []
    for item in entries:
        fname = Path(str(item["vendored_path"])).name
        target = vendor_dir / fname
        if not target.is_file():
            raise DanksV4LoaderError("MODEL_LOAD_FAILED", f"missing vendored file: {fname}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != item["vendored_sha256"]:
            raise DanksV4LoaderError("MODEL_LOAD_FAILED", f"vendored sha256 mismatch: {fname}")
    return {
        "files": len(entries),
        "schema_version": schema.SCHEMA_VERSION,
        "schema_sha256": schema.SCHEMA_SHA256,
    }


def _resolve_intra_op_threads(threads: int | None) -> int:
    if threads is not None:
        return max(1, min(int(threads), 4))
    for env_name in (THREADS_ENV, "OMP_NUM_THREADS"):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            try:
                return max(1, min(int(raw), 4))
            except ValueError:
                continue
    return DEFAULT_INTRA_OP_THREADS


def _as_checked_f32(value: Any, *, name: str) -> np.ndarray:
    arr = np.ascontiguousarray(value, dtype=np.float32)
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _is_dynamic_dim(dim: Any) -> bool:
    return dim is None or isinstance(dim, str)


def _validate_ort_io_signature(session: Any) -> None:
    inputs = list(session.get_inputs())
    outputs = list(session.get_outputs())
    if len(inputs) != 3 or len(outputs) != 2:
        raise DanksV4LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            f"ONNX v4 I/O count mismatch: inputs={len(inputs)} outputs={len(outputs)}",
        )

    i0, i1, i2 = inputs
    if (
        (i0.name, i0.type, tuple(i0.shape)) != ("state_vec", "tensor(float)", (1, schema.STATE_DIM))
        or (i1.name, i1.type, tuple(i1.shape))
        != ("history_seq", "tensor(float)", (1, schema.HISTORY_LEN, schema.HISTORY_DIM))
        or i2.name != "flat_actions"
        or i2.type != "tensor(float)"
        or len(i2.shape) != 2
        or not _is_dynamic_dim(i2.shape[0])
        or i2.shape[1] != schema.ACTION_DIM
    ):
        raise DanksV4LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "ONNX v4 input signature mismatch: "
            f"{[(x.name, x.type, tuple(x.shape)) for x in inputs]!r}",
        )

    o0, o1 = outputs
    if (
        o0.name != "logits"
        or o0.type != "tensor(float)"
        or len(o0.shape) != 1
        or not _is_dynamic_dim(o0.shape[0])
        or (o1.name, o1.type, tuple(o1.shape)) != ("v_pub", "tensor(float)", (1,))
    ):
        raise DanksV4LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "ONNX v4 output signature mismatch: "
            f"{[(x.name, x.type, tuple(x.shape)) for x in outputs]!r}",
        )


class OnnxDanKSv4Model:
    """CPU ONNX Runtime wrapper for single-step DanKS v4 (v45) full-action-set scoring."""

    def __init__(
        self,
        session: Any,
        *,
        checkpoint_sha256: str,
        metadata: dict[str, str],
        runtime_version: str = "",
        intra_op_num_threads: int = DEFAULT_INTRA_OP_THREADS,
    ) -> None:
        self._session = session
        self.checkpoint_sha256 = checkpoint_sha256
        self.metadata = dict(metadata)
        self.runtime_version = runtime_version
        self.intra_op_num_threads = intra_op_num_threads

    def forward(
        self,
        state_vec: Any,
        history_seq: Any,
        flat_actions: Any,
    ) -> tuple[np.ndarray, float]:
        """Score all ``N >= 1`` canonical actions and return ``(logits [N], v_pub scalar)``."""
        s_arr = _as_checked_f32(state_vec, name="state_vec")
        if s_arr.ndim == 1:
            s_arr = np.ascontiguousarray(s_arr[None, :], dtype=np.float32)
        if s_arr.shape != (1, schema.STATE_DIM):
            raise ValueError(
                f"state_vec shape {s_arr.shape} != expected {(1, schema.STATE_DIM)}"
            )

        h_arr = _as_checked_f32(history_seq, name="history_seq")
        if h_arr.ndim == 2:
            h_arr = np.ascontiguousarray(h_arr[None, :, :], dtype=np.float32)
        if h_arr.shape != (1, schema.HISTORY_LEN, schema.HISTORY_DIM):
            raise ValueError(
                f"history_seq shape {h_arr.shape} != expected "
                f"{(1, schema.HISTORY_LEN, schema.HISTORY_DIM)}"
            )

        a_arr = _as_checked_f32(flat_actions, name="flat_actions")
        if a_arr.ndim != 2 or a_arr.shape[0] < 1 or a_arr.shape[1] != schema.ACTION_DIM:
            raise ValueError(
                f"flat_actions shape {a_arr.shape} != expected (N>=1, {schema.ACTION_DIM})"
            )
        num_actions = int(a_arr.shape[0])

        outputs = self._session.run(
            ["logits", "v_pub"],
            {
                "state_vec": s_arr,
                "history_seq": h_arr,
                "flat_actions": a_arr,
            },
        )
        if len(outputs) != 2:
            raise ValueError(f"ONNX v4 session returned {len(outputs)} outputs (expected 2)")
        logits = np.asarray(outputs[0], dtype=np.float32)
        v_pub_arr = np.asarray(outputs[1], dtype=np.float32)
        if logits.shape != (num_actions,):
            raise ValueError(f"ONNX v4 logits shape {logits.shape} != expected {(num_actions,)}")
        if v_pub_arr.shape != (1,):
            raise ValueError(f"ONNX v4 v_pub shape {v_pub_arr.shape} != expected (1,)")
        if not bool(np.isfinite(logits).all()):
            raise ValueError("ONNX v4 forward produced non-finite logits")
        v_pub = float(v_pub_arr[0])
        if not np.isfinite(v_pub):
            raise ValueError("ONNX v4 forward produced non-finite v_pub")
        return logits, v_pub


def _probe_onnx_v4_forward(model: OnnxDanKSv4Model) -> None:
    """Probe both singleton (N=1) and multi-action (N=2) dynamic shapes on load."""
    state = np.zeros((1, schema.STATE_DIM), dtype=np.float32)
    state[0, schema.STATE_OFFSET_LEVEL_OH] = 1.0
    history = np.zeros((1, schema.HISTORY_LEN, schema.HISTORY_DIM), dtype=np.float32)

    for n_probe in (1, 2):
        actions = np.zeros((n_probe, schema.ACTION_DIM), dtype=np.float32)
        for row in range(n_probe):
            actions[row, schema.ACTION_OFFSET_KIND_OH + row] = 1.0
        try:
            logits, v_pub = model.forward(state, history, actions)
        except ValueError as exc:
            raise DanksV4LoaderError("MODEL_WEIGHTS_INVALID", str(exc)) from exc
        except Exception as exc:
            raise DanksV4LoaderError("MODEL_CHECKPOINT_INVALID", "ONNX v4 probe forward failed") from exc
        if logits.shape != (n_probe,) or not bool(np.isfinite(logits).all()) or not np.isfinite(v_pub):
            raise DanksV4LoaderError("MODEL_WEIGHTS_INVALID", "ONNX v4 probe produced invalid values")


def load_onnx_v4_model(
    model_path: str | Path,
    *,
    expected_sha256: str,
    requested_device: str = "cpu",
    threads: int | None = None,
) -> OnnxDanKSv4Model:
    """Strictly verify and load a self-contained DanKS v4 (v45) ONNX model in memory."""
    if requested_device not in ("auto", "cpu"):
        raise DanksV4LoaderError(
            "MODEL_UNAVAILABLE",
            f"requested device {requested_device!r} is unsupported on CPU-only ONNX runtime",
        )
    path = Path(model_path)
    if (
        path.is_symlink()
        or is_reparse_point(path)
        or path.parent.is_symlink()
        or is_reparse_point(path.parent)
    ):
        raise DanksV4LoaderError(
            "MODEL_SOURCE_INVALID",
            "onnx model path must not be a symlink or reparse point",
        )
    if not path.is_file():
        raise DanksV4LoaderError("MODEL_SOURCE_INVALID", "onnx model file not found")
    try:
        stat_size = path.stat().st_size
    except OSError as exc:
        raise DanksV4LoaderError("MODEL_SOURCE_INVALID", "unable to stat onnx model file") from exc
    if stat_size <= 0 or stat_size > MAX_ONNX_V4_MODEL_BYTES:
        raise DanksV4LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            f"onnx model size {stat_size} outside safe bounds (1..{MAX_ONNX_V4_MODEL_BYTES})",
        )
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DanksV4LoaderError("MODEL_SOURCE_INVALID", "unable to read onnx model file") from exc
    if not raw or len(raw) > MAX_ONNX_V4_MODEL_BYTES:
        raise DanksV4LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "onnx model byte length outside safe bounds",
        )
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if not isinstance(expected_sha256, str) or actual_sha256 != expected_sha256:
        raise DanksV4LoaderError(
            "MODEL_SOURCE_IDENTITY_MISMATCH",
            f"onnx sha256 {actual_sha256} != expected {expected_sha256}",
        )

    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise DanksV4LoaderError(
            "MODEL_UNAVAILABLE",
            "onnxruntime CPU runtime is unavailable",
        ) from exc

    intra_threads = _resolve_intra_op_threads(threads)
    try:
        opts = ort.SessionOptions()
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = intra_threads
        opts.log_severity_level = 3
        session = ort.InferenceSession(
            raw,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    except (ImportError, OSError) as exc:
        raise DanksV4LoaderError(
            "MODEL_UNAVAILABLE",
            "onnxruntime CPU provider failed to initialize",
        ) from exc
    except Exception as exc:
        raise DanksV4LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "invalid ONNX model payload",
        ) from exc

    if list(session.get_providers()) != ["CPUExecutionProvider"]:
        raise DanksV4LoaderError(
            "MODEL_UNAVAILABLE",
            f"unexpected ONNX execution providers: {session.get_providers()!r}",
        )

    try:
        metadata_map = dict(session.get_modelmeta().custom_metadata_map)
    except Exception as exc:
        raise DanksV4LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "failed to read ONNX custom metadata",
        ) from exc

    for key, expected_value in EXPECTED_SEMANTIC_METADATA.items():
        if metadata_map.get(key) != expected_value:
            raise DanksV4LoaderError(
                "MODEL_VERSION_UNSUPPORTED",
                f"onnx metadata {key}={metadata_map.get(key)!r} != expected {expected_value!r}",
            )

    _validate_ort_io_signature(session)

    runtime_version = str(getattr(ort, "__version__", "") or "")
    model = OnnxDanKSv4Model(
        session,
        checkpoint_sha256=actual_sha256,
        metadata=metadata_map,
        runtime_version=runtime_version,
        intra_op_num_threads=intra_threads,
    )
    _probe_onnx_v4_forward(model)
    return model


__all__ = [
    "DEFAULT_INTRA_OP_THREADS",
    "DanksV4LoaderError",
    "EXPECTED_SEMANTIC_METADATA",
    "MAX_ONNX_V4_MODEL_BYTES",
    "OnnxDanKSv4Model",
    "THREADS_ENV",
    "load_onnx_v4_model",
    "verify_v4_vendor_manifest",
]
