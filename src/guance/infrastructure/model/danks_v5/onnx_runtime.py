"""Strict CPU ONNX Runtime loader & inference wrapper for DanKS v5 (v50) deploy models.

Security & fail-closed contract (aligned with danks_v4/onnx_runtime.py):
- Never imports ``onnxruntime``, ``numpy``, or ``torch`` at module import time (lazy load
  inside runtime functions only, preserving architecture import boundaries).
- Rejects symlinks / Windows reparse points and oversized files (> 128 MB).
- Performs a single ``path.read_bytes()`` read, verifies SHA-256 on the in-memory
  buffer (eliminating TOCTOU races), and constructs ``ort.InferenceSession`` strictly
  from in-memory bytes so ``TensorProto.EXTERNAL`` relative-path traversal fails closed.
- Pins ``providers=["CPUExecutionProvider"]``, ``ORT_SEQUENTIAL``, ``ORT_ENABLE_ALL``,
  ``inter_op_num_threads=1``, and ``log_severity_level=3`` (prevents C++ stdout noise
  from corrupting the JSONL worker protocol).
- Verifies all 14 semantic contract fields (including ``schema_sha256``,
  ``belief_bomb_dim``, ``history_encoder_type``, and ``num_params``) directly from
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

from ..selection import is_reparse_point

MAX_ONNX_V5_MODEL_BYTES = 128 * 1024 * 1024
THREADS_ENV = "GUANCE_DANKS_ONNX_THREADS"
DEFAULT_INTRA_OP_THREADS = 2

SCHEMA_VERSION = "danks_v5_schema_v3"
SCHEMA_SHA256 = "8a1edd3c6aa144435dceee3e28a4414e0c1fb32c2aa0f40e8ccdb7210d2df133"
STATE_DIM = 606
ACTION_DIM = 144
HISTORY_LEN = 128
HISTORY_DIM = 42
ACTION_KIND_DIM = 11
BELIEF_BOMB_DIM = 15
STATE_OFFSET_LEVEL_OH = 490
ACTION_OFFSET_KIND_OH = 54


class DanksV5LoaderError(ValueError):
    """Strict loader / contract failure for DanKS v5 ONNX models."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


EXPECTED_SEMANTIC_METADATA: dict[str, str] = {
    "model_family": "danks_v5",
    "schema_version": SCHEMA_VERSION,
    "schema_sha256": SCHEMA_SHA256,
    "arch_version": "v50",
    "state_dim": str(STATE_DIM),
    "action_dim": str(ACTION_DIM),
    "history_len": str(HISTORY_LEN),
    "history_dim": str(HISTORY_DIM),
    "action_kind_dim": str(ACTION_KIND_DIM),
    "belief_bomb_dim": str(BELIEF_BOMB_DIM),
    "use_belief_in_actor": "true",
    "use_card_conv": "true",
    "history_encoder_type": "seat_attentive_transformer",
    "num_params": "20545855",
}


def verify_v5_vendor_manifest() -> dict[str, Any]:
    """Verify vendored DanKS v5 pure-NumPy core files against vendor_manifest.json."""
    from .vendor import schema

    vendor_dir = Path(__file__).resolve().parent / "vendor"
    manifest_path = vendor_dir / "vendor_manifest.json"
    if not manifest_path.is_file():
        raise DanksV5LoaderError("MODEL_LOAD_FAILED", "danks_v5 vendor_manifest.json is missing")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if schema.SCHEMA_VERSION != SCHEMA_VERSION or data.get("schema_version") != schema.SCHEMA_VERSION:
        raise DanksV5LoaderError("MODEL_VERSION_UNSUPPORTED", "danks_v5 vendor schema_version mismatch")
    if schema.SCHEMA_SHA256 != SCHEMA_SHA256 or data.get("schema_sha256") != schema.SCHEMA_SHA256:
        raise DanksV5LoaderError("MODEL_VERSION_UNSUPPORTED", "danks_v5 vendor schema_sha256 mismatch")
    if (
        schema.STATE_DIM != STATE_DIM
        or schema.ACTION_DIM != ACTION_DIM
        or schema.HISTORY_LEN != HISTORY_LEN
        or schema.HISTORY_DIM != HISTORY_DIM
        or schema.ACTION_KIND_DIM != ACTION_KIND_DIM
        or schema.BELIEF_BOMB_DIM != BELIEF_BOMB_DIM
    ):
        raise DanksV5LoaderError("MODEL_VERSION_UNSUPPORTED", "danks_v5 vendor schema dimensions mismatch")
    entries = data.get("files") or []
    if not entries:
        raise DanksV5LoaderError("MODEL_LOAD_FAILED", "danks_v5 vendor_manifest.json has no file entries")
    for item in entries:
        fname = Path(str(item["vendored_path"])).name
        target = vendor_dir / fname
        if not target.is_file():
            raise DanksV5LoaderError("MODEL_LOAD_FAILED", f"missing vendored file: {fname}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != item["vendored_sha256"]:
            raise DanksV5LoaderError("MODEL_LOAD_FAILED", f"vendored sha256 mismatch: {fname}")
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


def _as_checked_f32(np_mod: Any, value: Any, *, name: str) -> Any:
    arr = np_mod.ascontiguousarray(value, dtype=np_mod.float32)
    if not bool(np_mod.isfinite(arr).all()):
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _is_dynamic_dim(dim: Any) -> bool:
    return dim is None or isinstance(dim, str)


def _validate_ort_io_signature(session: Any) -> None:
    inputs = list(session.get_inputs())
    outputs = list(session.get_outputs())
    if len(inputs) != 3 or len(outputs) != 2:
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            f"ONNX v5 I/O count mismatch: inputs={len(inputs)} outputs={len(outputs)}",
        )

    i0, i1, i2 = inputs
    if (
        (i0.name, i0.type, tuple(i0.shape)) != ("state_vec", "tensor(float)", (1, STATE_DIM))
        or (i1.name, i1.type, tuple(i1.shape))
        != ("history_seq", "tensor(float)", (1, HISTORY_LEN, HISTORY_DIM))
        or i2.name != "flat_actions"
        or i2.type != "tensor(float)"
        or len(i2.shape) != 2
        or not _is_dynamic_dim(i2.shape[0])
        or i2.shape[1] != ACTION_DIM
    ):
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "ONNX v5 input signature mismatch: "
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
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "ONNX v5 output signature mismatch: "
            f"{[(x.name, x.type, tuple(x.shape)) for x in outputs]!r}",
        )


class OnnxDanKSv5Model:
    """CPU ONNX Runtime wrapper for single-step DanKS v5 (v50) full-action-set scoring."""

    def __init__(
        self,
        session: Any,
        *,
        checkpoint_sha256: str,
        metadata: dict[str, str],
        runtime_version: str = "",
        intra_op_num_threads: int = DEFAULT_INTRA_OP_THREADS,
    ) -> None:
        import numpy as np

        self._np = np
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
    ) -> tuple[Any, float]:
        """Score all ``N >= 1`` canonical actions and return ``(logits [N], v_pub scalar)``."""
        np_mod = self._np
        s_arr = _as_checked_f32(np_mod, state_vec, name="state_vec")
        if s_arr.ndim == 1:
            s_arr = np_mod.ascontiguousarray(s_arr[None, :], dtype=np_mod.float32)
        if s_arr.shape != (1, STATE_DIM):
            raise ValueError(
                f"state_vec shape {s_arr.shape} != expected {(1, STATE_DIM)}"
            )

        h_arr = _as_checked_f32(np_mod, history_seq, name="history_seq")
        if h_arr.ndim == 2:
            h_arr = np_mod.ascontiguousarray(h_arr[None, :, :], dtype=np_mod.float32)
        if h_arr.shape != (1, HISTORY_LEN, HISTORY_DIM):
            raise ValueError(
                f"history_seq shape {h_arr.shape} != expected "
                f"{(1, HISTORY_LEN, HISTORY_DIM)}"
            )

        a_arr = _as_checked_f32(np_mod, flat_actions, name="flat_actions")
        if a_arr.ndim != 2 or a_arr.shape[0] < 1 or a_arr.shape[1] != ACTION_DIM:
            raise ValueError(
                f"flat_actions shape {a_arr.shape} != expected (N>=1, {ACTION_DIM})"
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
            raise ValueError(f"ONNX v5 session returned {len(outputs)} outputs (expected 2)")
        logits = np_mod.asarray(outputs[0], dtype=np_mod.float32)
        v_pub_arr = np_mod.asarray(outputs[1], dtype=np_mod.float32)
        if logits.shape != (num_actions,):
            raise ValueError(f"ONNX v5 logits shape {logits.shape} != expected {(num_actions,)}")
        if v_pub_arr.shape != (1,):
            raise ValueError(f"ONNX v5 v_pub shape {v_pub_arr.shape} != expected (1,)")
        if not bool(np_mod.isfinite(logits).all()):
            raise ValueError("ONNX v5 forward produced non-finite logits")
        v_pub = float(v_pub_arr[0])
        if not np_mod.isfinite(v_pub):
            raise ValueError("ONNX v5 forward produced non-finite v_pub")
        return logits, v_pub


def _probe_onnx_v5_forward(model: OnnxDanKSv5Model) -> None:
    """Probe both singleton (N=1) and multi-action (N=2) dynamic shapes on load."""
    import numpy as np

    state = np.zeros((1, STATE_DIM), dtype=np.float32)
    state[0, STATE_OFFSET_LEVEL_OH] = 1.0
    history = np.zeros((1, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)

    for n_probe in (1, 2):
        actions = np.zeros((n_probe, ACTION_DIM), dtype=np.float32)
        for row in range(n_probe):
            actions[row, ACTION_OFFSET_KIND_OH + row] = 1.0
        try:
            logits, v_pub = model.forward(state, history, actions)
        except ValueError as exc:
            raise DanksV5LoaderError("MODEL_WEIGHTS_INVALID", str(exc)) from exc
        except Exception as exc:
            raise DanksV5LoaderError("MODEL_CHECKPOINT_INVALID", "ONNX v5 probe forward failed") from exc
        if logits.shape != (n_probe,) or not bool(np.isfinite(logits).all()) or not np.isfinite(v_pub):
            raise DanksV5LoaderError("MODEL_WEIGHTS_INVALID", "ONNX v5 probe produced invalid values")


def load_onnx_v5_model(
    model_path: str | Path,
    *,
    expected_sha256: str,
    requested_device: str = "cpu",
    threads: int | None = None,
) -> OnnxDanKSv5Model:
    """Strictly verify and load a self-contained DanKS v5 (v50) ONNX model in memory."""
    if requested_device not in ("auto", "cpu"):
        raise DanksV5LoaderError(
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
        raise DanksV5LoaderError(
            "MODEL_SOURCE_INVALID",
            "onnx model path must not be a symlink or reparse point",
        )
    if not path.is_file():
        raise DanksV5LoaderError("MODEL_SOURCE_INVALID", "onnx model file not found")
    try:
        stat_size = path.stat().st_size
    except OSError as exc:
        raise DanksV5LoaderError("MODEL_SOURCE_INVALID", "unable to stat onnx model file") from exc
    if stat_size <= 0 or stat_size > MAX_ONNX_V5_MODEL_BYTES:
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            f"onnx model size {stat_size} outside safe bounds (1..{MAX_ONNX_V5_MODEL_BYTES})",
        )
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise DanksV5LoaderError("MODEL_SOURCE_INVALID", "unable to read onnx model file") from exc
    if not raw or len(raw) > MAX_ONNX_V5_MODEL_BYTES:
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "onnx model byte length outside safe bounds",
        )
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if not isinstance(expected_sha256, str) or actual_sha256 != expected_sha256:
        raise DanksV5LoaderError(
            "MODEL_SOURCE_IDENTITY_MISMATCH",
            f"onnx sha256 {actual_sha256} != expected {expected_sha256}",
        )

    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise DanksV5LoaderError(
            "MODEL_UNAVAILABLE",
            "onnxruntime CPU runtime is unavailable",
        ) from exc

    from .vendor import schema

    if (
        schema.SCHEMA_VERSION != SCHEMA_VERSION
        or schema.SCHEMA_SHA256 != SCHEMA_SHA256
        or schema.STATE_DIM != STATE_DIM
        or schema.ACTION_DIM != ACTION_DIM
        or schema.HISTORY_LEN != HISTORY_LEN
        or schema.HISTORY_DIM != HISTORY_DIM
        or schema.ACTION_KIND_DIM != ACTION_KIND_DIM
        or schema.BELIEF_BOMB_DIM != BELIEF_BOMB_DIM
    ):
        raise DanksV5LoaderError(
            "MODEL_VERSION_UNSUPPORTED",
            "vendored danks_v5 schema constants diverged from runtime contract",
        )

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
        raise DanksV5LoaderError(
            "MODEL_UNAVAILABLE",
            "onnxruntime CPU provider failed to initialize",
        ) from exc
    except Exception as exc:
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "invalid ONNX model payload",
        ) from exc

    if list(session.get_providers()) != ["CPUExecutionProvider"]:
        raise DanksV5LoaderError(
            "MODEL_UNAVAILABLE",
            f"unexpected ONNX execution providers: {session.get_providers()!r}",
        )

    try:
        metadata_map = dict(session.get_modelmeta().custom_metadata_map)
    except Exception as exc:
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "failed to read ONNX custom metadata",
        ) from exc

    for key, expected_value in EXPECTED_SEMANTIC_METADATA.items():
        if metadata_map.get(key) != expected_value:
            raise DanksV5LoaderError(
                "MODEL_VERSION_UNSUPPORTED",
                f"onnx metadata {key}={metadata_map.get(key)!r} != expected {expected_value!r}",
            )

    _validate_ort_io_signature(session)

    runtime_version = str(getattr(ort, "__version__", "") or "")
    model = OnnxDanKSv5Model(
        session,
        checkpoint_sha256=actual_sha256,
        metadata=metadata_map,
        runtime_version=runtime_version,
        intra_op_num_threads=intra_threads,
    )
    _probe_onnx_v5_forward(model)
    return model


__all__ = [
    "ACTION_DIM",
    "ACTION_KIND_DIM",
    "BELIEF_BOMB_DIM",
    "DEFAULT_INTRA_OP_THREADS",
    "DanksV5LoaderError",
    "EXPECTED_SEMANTIC_METADATA",
    "HISTORY_DIM",
    "HISTORY_LEN",
    "MAX_ONNX_V5_MODEL_BYTES",
    "OnnxDanKSv5Model",
    "SCHEMA_SHA256",
    "SCHEMA_VERSION",
    "STATE_DIM",
    "THREADS_ENV",
    "load_onnx_v5_model",
    "verify_v5_vendor_manifest",
]
