"""Strict CPU ONNX Runtime loader & inference wrapper for DanKS V3 top10 selector.

Security & fail-closed contract:
- Never imports ``onnxruntime`` or ``torch`` at module import time (lazy load inside
  :func:`load_onnx_model` only, preserving architecture import boundaries).
- Rejects symlinks / Windows reparse points and oversized files (> 64 MB).
- Performs a single ``path.read_bytes()`` read, verifies SHA-256 on the in-memory
  buffer (eliminating TOCTOU races), and constructs ``ort.InferenceSession`` strictly
  from in-memory bytes so ``TensorProto.EXTERNAL`` relative-path traversal fails closed.
- Pins ``providers=["CPUExecutionProvider"]``, ``ORT_SEQUENTIAL``, ``ORT_ENABLE_ALL``,
  ``inter_op_num_threads=1``, and ``log_severity_level=3`` (prevents C++ stdout noise
  from corrupting the JSONL worker protocol).
- Verifies all 11 semantic contract fields directly from
  ``session.get_modelmeta().custom_metadata_map`` (zero runtime dependency on ``onnx``)
  and validates exact 4-input / 1-output ``tensor(float)`` shapes plus a probe forward.
- Rejects non-finite inputs and all-zero candidate masks explicitly before invoking ORT.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..selection import is_reparse_point
from .vendor.danks.training import schema

MAX_ONNX_MODEL_BYTES = 64 * 1024 * 1024
THREADS_ENV = "GUANCE_DANKS_ONNX_THREADS"
DEFAULT_INTRA_OP_THREADS = 2

EXPECTED_SEMANTIC_METADATA: dict[str, str] = {
    "state_dim": str(schema.STATE_DIM),
    "candidate_dim": str(schema.CANDIDATE_DIM),
    "history_length": str(schema.HISTORY_LENGTH),
    "history_event_dim": str(schema.HISTORY_EVENT_DIM),
    "candidate_capacity": str(schema.TOPK),
    "feature_version": str(schema.FEATURE_VERSION),
    "model_type": str(schema.FEATURE_VERSION),
    "history_protocol": str(schema.HISTORY_PROTOCOL),
    "history_event_semantics": str(schema.HISTORY_EVENT_SEMANTICS),
    "action_support": str(schema.STRUCTURED_TOPK),
    "team_belief_protocol": str(schema.TEAM_BELIEF_PROTOCOL),
}

EXPECTED_INPUTS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("state", "tensor(float)", (1, schema.STATE_DIM)),
    ("candidates", "tensor(float)", (1, schema.TOPK, schema.CANDIDATE_DIM)),
    ("mask", "tensor(float)", (1, schema.TOPK)),
    ("history", "tensor(float)", (1, schema.HISTORY_LENGTH, schema.HISTORY_EVENT_DIM)),
)
EXPECTED_OUTPUTS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("logits", "tensor(float)", (1, schema.TOPK)),
)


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


def _as_checked_f32(value: Any, *, name: str, expected_shape: tuple[int, ...]) -> np.ndarray:
    arr = np.ascontiguousarray(value, dtype=np.float32)
    if arr.shape != expected_shape:
        raise ValueError(f"{name} shape {arr.shape} != expected {expected_shape}")
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{name} contains non-finite values")
    return arr


class OnnxSelectorModel:
    """Actor-only ONNX Runtime wrapper exposing the DanKS V3 ``policy_forward`` contract."""

    def __init__(
        self,
        session: Any,
        *,
        runtime_version: str = "",
        intra_op_num_threads: int = DEFAULT_INTRA_OP_THREADS,
    ) -> None:
        self._session = session
        self.runtime_version = runtime_version
        self.intra_op_num_threads = intra_op_num_threads

    def policy_forward(
        self,
        state: Any,
        candidates: Any,
        mask: Any,
        history: Any | None = None,
    ) -> np.ndarray:
        """Run CPU ONNX actor forward after explicit finiteness & non-empty mask checks."""
        state_arr = _as_checked_f32(
            state, name="state", expected_shape=(1, schema.STATE_DIM),
        )
        candidates_arr = _as_checked_f32(
            candidates,
            name="candidates",
            expected_shape=(1, schema.TOPK, schema.CANDIDATE_DIM),
        )
        mask_arr = _as_checked_f32(
            mask, name="mask", expected_shape=(1, schema.TOPK),
        )
        if history is None:
            history_arr = np.zeros(
                (1, schema.HISTORY_LENGTH, schema.HISTORY_EVENT_DIM),
                dtype=np.float32,
            )
        else:
            history_arr = _as_checked_f32(
                history,
                name="history",
                expected_shape=(1, schema.HISTORY_LENGTH, schema.HISTORY_EVENT_DIM),
            )
        if not bool(np.any(mask_arr > 0, axis=-1).all()):
            raise ValueError("candidate mask has no valid slot")

        outputs = self._session.run(
            ["logits"],
            {
                "state": state_arr,
                "candidates": candidates_arr,
                "mask": mask_arr,
                "history": history_arr,
            },
        )
        if not outputs:
            raise ValueError("ONNX session returned no outputs")
        logits = np.asarray(outputs[0], dtype=np.float32)
        if logits.shape != (1, schema.TOPK):
            raise ValueError(f"ONNX logits shape {logits.shape} != expected {(1, schema.TOPK)}")
        if not bool(np.isfinite(logits).all()):
            raise ValueError("ONNX policy_forward produced non-finite logits")
        return logits


def load_onnx_model(
    model_path: str | Path,
    *,
    expected_sha256: str,
    requested_device: str = "cpu",
    threads: int | None = None,
) -> tuple[OnnxSelectorModel, str, dict[str, str]]:
    """Strictly verify and load a self-contained DanKS V3 Actor ONNX model in memory."""
    from .loader import DanksV3LoaderError

    if requested_device not in ("auto", "cpu"):
        raise DanksV3LoaderError(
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
        raise DanksV3LoaderError(
            "MODEL_SOURCE_INVALID",
            "onnx model path must not be a symlink or reparse point",
        )
    if not path.is_file():
        raise DanksV3LoaderError("MODEL_SOURCE_INVALID", "onnx model file not found")
    try:
        stat_size = path.stat().st_size
    except OSError as exc:
        raise DanksV3LoaderError("MODEL_SOURCE_INVALID", "unable to stat onnx model file") from exc
    if stat_size <= 0 or stat_size > MAX_ONNX_MODEL_BYTES:
        raise DanksV3LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            f"onnx model size {stat_size} outside safe bounds (1..{MAX_ONNX_MODEL_BYTES})",
        )
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DanksV3LoaderError("MODEL_SOURCE_INVALID", "unable to read onnx model file") from exc
    if not raw or len(raw) > MAX_ONNX_MODEL_BYTES:
        raise DanksV3LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "onnx model byte length outside safe bounds",
        )
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if not isinstance(expected_sha256, str) or actual_sha256 != expected_sha256:
        raise DanksV3LoaderError(
            "MODEL_SOURCE_IDENTITY_MISMATCH",
            f"onnx sha256 {actual_sha256} != expected {expected_sha256}",
        )

    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise DanksV3LoaderError(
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
        raise DanksV3LoaderError(
            "MODEL_UNAVAILABLE",
            "onnxruntime CPU provider failed to initialize",
        ) from exc
    except Exception as exc:
        raise DanksV3LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "invalid ONNX model payload",
        ) from exc

    if list(session.get_providers()) != ["CPUExecutionProvider"]:
        raise DanksV3LoaderError(
            "MODEL_UNAVAILABLE",
            f"unexpected ONNX execution providers: {session.get_providers()!r}",
        )

    try:
        metadata_map = dict(session.get_modelmeta().custom_metadata_map)
    except Exception as exc:
        raise DanksV3LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "failed to read ONNX custom metadata",
        ) from exc

    for key, expected_value in EXPECTED_SEMANTIC_METADATA.items():
        if metadata_map.get(key) != expected_value:
            raise DanksV3LoaderError(
                "MODEL_VERSION_UNSUPPORTED",
                f"onnx metadata {key}={metadata_map.get(key)!r} != expected {expected_value!r}",
            )

    actual_inputs = tuple(
        (item.name, item.type, tuple(item.shape)) for item in session.get_inputs()
    )
    actual_outputs = tuple(
        (item.name, item.type, tuple(item.shape)) for item in session.get_outputs()
    )
    if actual_inputs != EXPECTED_INPUTS or actual_outputs != EXPECTED_OUTPUTS:
        raise DanksV3LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            f"ONNX I/O signature mismatch: inputs={actual_inputs!r} outputs={actual_outputs!r}",
        )

    runtime_version = str(getattr(ort, "__version__", "") or "")
    model = OnnxSelectorModel(
        session,
        runtime_version=runtime_version,
        intra_op_num_threads=intra_threads,
    )
    _probe_onnx_forward(model)
    return model, actual_sha256, metadata_map


def _probe_onnx_forward(model: OnnxSelectorModel) -> None:
    """Zero-tensor probe forward with all slots valid; verifies wiring & finiteness."""
    from .loader import DanksV3LoaderError

    state = np.zeros((1, schema.STATE_DIM), dtype=np.float32)
    candidates = np.zeros((1, schema.TOPK, schema.CANDIDATE_DIM), dtype=np.float32)
    mask = np.ones((1, schema.TOPK), dtype=np.float32)
    history = np.zeros((1, schema.HISTORY_LENGTH, schema.HISTORY_EVENT_DIM), dtype=np.float32)
    try:
        logits = model.policy_forward(state, candidates, mask, history)
    except ValueError as exc:
        raise DanksV3LoaderError("MODEL_WEIGHTS_INVALID", str(exc)) from exc
    except Exception as exc:
        raise DanksV3LoaderError("MODEL_CHECKPOINT_INVALID", "ONNX probe forward failed") from exc
    if logits.shape != (1, schema.TOPK) or not bool(np.isfinite(logits).all()):
        raise DanksV3LoaderError("MODEL_WEIGHTS_INVALID", "ONNX probe forward produced invalid logits")


__all__ = [
    "DEFAULT_INTRA_OP_THREADS",
    "EXPECTED_INPUTS",
    "EXPECTED_OUTPUTS",
    "EXPECTED_SEMANTIC_METADATA",
    "MAX_ONNX_MODEL_BYTES",
    "OnnxSelectorModel",
    "THREADS_ENV",
    "load_onnx_model",
]
