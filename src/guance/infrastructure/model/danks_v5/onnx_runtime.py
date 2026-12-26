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

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Sequence

from ..selection import is_reparse_point

MAX_ONNX_V5_MODEL_BYTES = 128 * 1024 * 1024
THREADS_ENV = "GUANCE_DANKS_ONNX_THREADS"
DEFAULT_INTRA_OP_THREADS = 2

SCHEMA_VERSION = "danks_v5_schema_v3"
SCHEMA_SHA256 = "8a1edd3c6aa144435dceee3e28a4414e0c1fb32c2aa0f40e8ccdb7210d2df133"
SHARED_SCHEMA_VERSION = "danks_v5_dual_shared_v1"
SHARED_SCHEMA_SHA256 = "ec55c9d669e254cbfa77f50a95a41925f7c5d4c4041aa12a0f4c3c22ef76ac48"
DUAL_NATIVE_SCHEMA_VERSION = "danks_v5_dual_native_v2"
DUAL_NATIVE_SCHEMA_SHA256 = "91cd08929d04ae03e39cf81e0e1d239b3652909d1e755dea30bfbdfd997a7914"
STATE_DIM = 606
ACTION_DIM = 144
HISTORY_LEN = 128
HISTORY_DIM = 42
ACTION_KIND_DIM = 11
BELIEF_BOMB_DIM = 15
PARTNER_STATE_DIM = 132
PARTNER_BELIEF_GT_DIM = 21
PARTNER_SYNERGY_DIM = 16
DUAL_NATIVE_STATE_DIM = 184
DUAL_NATIVE_ACTION_DIM = 52
PHYS_V3_STATE_DIM = 48
PHYS_V3_ACTION_DIM = 28
DEFAULT_S1_INTRA_OP_THREADS = 4
DEFAULT_S1_FREE_LEAD_SOFT_FUSE_MS = 2450.0
DEFAULT_S1_FREE_LEAD_HARD_FUSE_MS = 2800.0
DEFAULT_S1_FOLLOW_SOFT_FUSE_MS = 2150.0
DEFAULT_S1_FOLLOW_HARD_FUSE_MS = 2450.0
SLOW_CPU_S1_FREE_LEAD_SOFT_FUSE_MS = 4600.0
SLOW_CPU_S1_FREE_LEAD_HARD_FUSE_MS = 5100.0
SLOW_CPU_S1_FOLLOW_SOFT_FUSE_MS = 4150.0
SLOW_CPU_S1_FOLLOW_HARD_FUSE_MS = 4650.0
LOCKED_HQ1_SHA256 = "f3733d7027bce2b2e995e3fc1322d93d9e6fa898e88e8dcd67085ff2343da64c"
LOCKED_B05_SHA256 = "fdcb382b8354173a5595130a3c2f32a4425dc20e4073d62b6d6bd3a5ff780431"
LOCKED_M1_M2_DIGEST = "2808fe5a5ed2ba9ee0a3fb0bf7c322e1e7f3aa978f91b1fff21060fff3310988"
LOCKED_B05_LAMBDA_PRIOR = "0.25"
STATE_OFFSET_LEVEL_OH = 490
ACTION_OFFSET_KIND_OH = 54
DEFAULT_DEAL_TS_TOLERANCE_SEC = 60.0
DEFAULT_FREE_LEAD_HARD_FUSE_MS = 3200.0
DEFAULT_FOLLOW_HARD_FUSE_MS = 2800.0
SLOW_CPU_BENCH_B8_MS_THRESHOLD = 35.0
SLOW_CPU_RAM_GB_THRESHOLD = 10.0
SLOW_CPU_FREE_LEAD_HARD_FUSE_MS = 5500.0
SLOW_CPU_FOLLOW_HARD_FUSE_MS = 5000.0
SLOW_CPU_BLADE_ARM = "Arm3_Core3_Plus_SoloClose"
SLOW_CPU_BENCH_ENV = "GUANCE_DANKS_V5_SLOW_CPU_BENCH_MS"
SLOW_CPU_RAM_ENV = "GUANCE_DANKS_V5_SLOW_CPU_RAM_GB"
BLADE_ARM_ENV = "GUANCE_DANKS_V5_BLADE_ARM"
BELIEF_NET_ENV = "GUANCE_DANKS_V5_BELIEF_NET"
BELIEF_POSTGATE_ENV = "GUANCE_DANKS_V5_BELIEF_POSTGATE"
CARD_DIM = 54
BELIEF_THREAT_DIM = 14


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

EXPECTED_DUAL_SHARED_BATCHED_METADATA: dict[str, str] = {
    "model_family": "danks_v5_dual_shared",
    "schema_version": SCHEMA_VERSION,
    "schema_sha256": SCHEMA_SHA256,
    "shared_schema_version": SHARED_SCHEMA_VERSION,
    "shared_schema_sha256": SHARED_SCHEMA_SHA256,
    "arch_version": "v50_dual_shared",
    "state_dim": str(STATE_DIM),
    "action_dim": str(ACTION_DIM),
    "history_len": str(HISTORY_LEN),
    "history_dim": str(HISTORY_DIM),
    "action_kind_dim": str(ACTION_KIND_DIM),
    "belief_bomb_dim": str(BELIEF_BOMB_DIM),
    "partner_state_dim": str(PARTNER_STATE_DIM),
    "partner_belief_gt_dim": str(PARTNER_BELIEF_GT_DIM),
    "partner_synergy_dim": str(PARTNER_SYNERGY_DIM),
    "use_belief_in_actor": "true",
    "use_card_conv": "true",
    "history_encoder_type": "seat_attentive_transformer",
    "native_shared_4p": "true",
    "shared_partner_hand": "true",
    "use_partner_action_synergy": "true",
    "batched_padded_onnx": "true",
    "dynamic_history_trim": "true",
    "num_params": "20637759",
}

EXPECTED_ENEMY_BATCHED_METADATA: dict[str, str] = {
    **EXPECTED_SEMANTIC_METADATA,
    "batched_padded_onnx": "true",
    "dynamic_history_trim": "true",
}

EXPECTED_BELIEF_METADATA: dict[str, str] = {
    "model_family": "danks_v5_dual_belief",
    "schema_version": SCHEMA_VERSION,
    "schema_sha256": SCHEMA_SHA256,
    "shared_schema_version": SHARED_SCHEMA_VERSION,
    "shared_schema_sha256": SHARED_SCHEMA_SHA256,
    "state_dim": str(STATE_DIM),
    "partner_state_dim": str(PARTNER_STATE_DIM),
    "history_dim": str(HISTORY_DIM),
    "card_dim": str(CARD_DIM),
    "threat_dim": str(BELIEF_THREAT_DIM),
}

EXPECTED_DUAL_NATIVE_S1_METADATA: dict[str, str] = {
    "model_family": "danks_v5_hq1_b05_s1_merged",
    "hq1_sha256": LOCKED_HQ1_SHA256,
    "b05_sha256": LOCKED_B05_SHA256,
    "m1_m2_digest": LOCKED_M1_M2_DIGEST,
    "lambda_prior": LOCKED_B05_LAMBDA_PRIOR,
    "schema_version": SCHEMA_VERSION,
    "schema_sha256": SCHEMA_SHA256,
    "shared_schema_version": SHARED_SCHEMA_VERSION,
    "shared_schema_sha256": SHARED_SCHEMA_SHA256,
    "dual_native_schema_version": DUAL_NATIVE_SCHEMA_VERSION,
    "dual_native_schema_sha256": DUAL_NATIVE_SCHEMA_SHA256,
    "phys_v3_state_dim": str(PHYS_V3_STATE_DIM),
    "phys_v3_action_dim": str(PHYS_V3_ACTION_DIM),
    "batched_padded_onnx": "true",
    "dynamic_history_trim": "true",
    "fp32_only": "true",
}


def _env_flag_enabled(env_name: str, default: bool = True) -> bool:
    raw = os.environ.get(env_name, "").strip().lower()
    if not raw:
        return bool(default)
    if raw in ("0", "false", "off", "no"):
        return False
    if raw in ("1", "true", "on", "yes"):
        return True
    return bool(default)


def _validate_ort_belief_io_signature(session: Any) -> None:
    inputs = list(session.get_inputs())
    outputs = list(session.get_outputs())
    if len(inputs) != 3 or len(outputs) != 2:
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            f"ONNX dual_belief I/O count mismatch: inputs={len(inputs)} outputs={len(outputs)}",
        )
    i0, i1, i2 = inputs
    if (
        i0.name != "state_vec"
        or i0.type != "tensor(float)"
        or len(i0.shape) != 2
        or not _is_dynamic_dim(i0.shape[0])
        or i0.shape[1] != STATE_DIM
        or i1.name != "partner_state"
        or i1.type != "tensor(float)"
        or len(i1.shape) != 2
        or not _is_dynamic_dim(i1.shape[0])
        or i1.shape[1] != PARTNER_STATE_DIM
        or i2.name != "history_seq"
        or i2.type != "tensor(float)"
        or len(i2.shape) != 3
        or not _is_dynamic_dim(i2.shape[0])
        or not _is_dynamic_dim(i2.shape[1])
        or i2.shape[2] != HISTORY_DIM
    ):
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            f"ONNX dual_belief input signature mismatch: {[(x.name, x.type, tuple(x.shape)) for x in inputs]!r}",
        )
    o0, o1 = outputs
    if (
        o0.name != "card_owner_logits"
        or o0.type != "tensor(float)"
        or len(o0.shape) != 2
        or not _is_dynamic_dim(o0.shape[0])
        or o0.shape[1] != CARD_DIM
        or o1.name != "enemy_threat_logits"
        or o1.type != "tensor(float)"
        or len(o1.shape) != 2
        or not _is_dynamic_dim(o1.shape[0])
        or o1.shape[1] != BELIEF_THREAT_DIM
    ):
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            f"ONNX dual_belief output signature mismatch: {[(x.name, x.type, tuple(x.shape)) for x in outputs]!r}",
        )


def _probe_onnx_belief_session(session: Any) -> None:
    import numpy as np

    for bsz, hlen in ((1, 1), (2, 16)):
        s = np.zeros((bsz, STATE_DIM), dtype=np.float32)
        s[:, STATE_OFFSET_LEVEL_OH] = 1.0
        ps = np.zeros((bsz, PARTNER_STATE_DIM), dtype=np.float32)
        h = np.zeros((bsz, hlen, HISTORY_DIM), dtype=np.float32)
        h[:, -1, 37] = 1.0
        try:
            co, th = session.run(
                ["card_owner_logits", "enemy_threat_logits"],
                {"state_vec": s, "partner_state": ps, "history_seq": h},
            )
        except Exception as exc:
            raise DanksV5LoaderError("MODEL_CHECKPOINT_INVALID", "ONNX dual_belief probe forward failed") from exc
        co_arr = np.asarray(co, dtype=np.float32)
        th_arr = np.asarray(th, dtype=np.float32)
        if (
            co_arr.shape != (bsz, CARD_DIM)
            or th_arr.shape != (bsz, BELIEF_THREAT_DIM)
            or not bool(np.isfinite(co_arr).all())
            or not bool(np.isfinite(th_arr).all())
        ):
            raise DanksV5LoaderError("MODEL_WEIGHTS_INVALID", "ONNX dual_belief probe produced invalid outputs")


def verify_v5_vendor_manifest() -> dict[str, Any]:
    """Verify vendored DanKS v5 pure-NumPy core & blade files against vendor_manifest.json."""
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
        schema.SHARED_SCHEMA_VERSION != SHARED_SCHEMA_VERSION
        or data.get("shared_schema_version") != schema.SHARED_SCHEMA_VERSION
    ):
        raise DanksV5LoaderError("MODEL_VERSION_UNSUPPORTED", "danks_v5 vendor shared_schema_version mismatch")
    if (
        schema.SHARED_SCHEMA_SHA256 != SHARED_SCHEMA_SHA256
        or data.get("shared_schema_sha256") != schema.SHARED_SCHEMA_SHA256
    ):
        raise DanksV5LoaderError("MODEL_VERSION_UNSUPPORTED", "danks_v5 vendor shared_schema_sha256 mismatch")
    if (
        schema.STATE_DIM != STATE_DIM
        or schema.ACTION_DIM != ACTION_DIM
        or schema.HISTORY_LEN != HISTORY_LEN
        or schema.HISTORY_DIM != HISTORY_DIM
        or schema.ACTION_KIND_DIM != ACTION_KIND_DIM
        or schema.BELIEF_BOMB_DIM != BELIEF_BOMB_DIM
        or schema.PARTNER_STATE_DIM != PARTNER_STATE_DIM
        or schema.PARTNER_BELIEF_GT_DIM != PARTNER_BELIEF_GT_DIM
        or schema.PARTNER_SYNERGY_DIM != PARTNER_SYNERGY_DIM
    ):
        raise DanksV5LoaderError("MODEL_VERSION_UNSUPPORTED", "danks_v5 vendor schema dimensions mismatch")
    entries = data.get("files") or []
    if not entries:
        raise DanksV5LoaderError("MODEL_LOAD_FAILED", "danks_v5 vendor_manifest.json has no file entries")
    blade_entries = data.get("blade_files") or []
    s1_entries = data.get("dual_native_s1_files") or []
    if s1_entries:
        from .vendor import dual_native_schema

        if (
            dual_native_schema.DUAL_NATIVE_SCHEMA_VERSION != DUAL_NATIVE_SCHEMA_VERSION
            or data.get("dual_native_schema_version") != dual_native_schema.DUAL_NATIVE_SCHEMA_VERSION
            or dual_native_schema.DUAL_NATIVE_SCHEMA_SHA256 != DUAL_NATIVE_SCHEMA_SHA256
            or data.get("dual_native_schema_sha256") != dual_native_schema.DUAL_NATIVE_SCHEMA_SHA256
            or dual_native_schema.DUAL_NATIVE_STATE_DIM != DUAL_NATIVE_STATE_DIM
            or dual_native_schema.DUAL_NATIVE_ACTION_DIM != DUAL_NATIVE_ACTION_DIM
        ):
            raise DanksV5LoaderError("MODEL_VERSION_UNSUPPORTED", "danks_v5 vendor dual_native_schema mismatch")
    for item in (*entries, *blade_entries, *s1_entries):
        fname = Path(str(item["vendored_path"])).name
        target = vendor_dir / fname
        if not target.is_file():
            raise DanksV5LoaderError("MODEL_LOAD_FAILED", f"missing vendored file: {fname}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != item["vendored_sha256"]:
            raise DanksV5LoaderError("MODEL_LOAD_FAILED", f"vendored sha256 mismatch: {fname}")
    return {
        "files": len(entries),
        "blade_files": len(blade_entries),
        "dual_native_s1_files": len(s1_entries),
        "total_files": len(entries) + len(blade_entries),
        "schema_version": schema.SCHEMA_VERSION,
        "schema_sha256": schema.SCHEMA_SHA256,
        "shared_schema_version": schema.SHARED_SCHEMA_VERSION,
        "shared_schema_sha256": schema.SHARED_SCHEMA_SHA256,
        "dual_native_schema_version": DUAL_NATIVE_SCHEMA_VERSION,
        "dual_native_schema_sha256": DUAL_NATIVE_SCHEMA_SHA256,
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


# ---------------------------------------------------------------------------
# P3-2 Dual-Shared + Lossless Blade Micro-Rollout Runtime (`danks.v5.dual_shared_blade.v1`)
# ---------------------------------------------------------------------------


def _resolve_blade_intra_op_threads(threads: int | None) -> int:
    if threads is not None:
        return max(1, min(int(threads), 16))
    raw = os.environ.get(THREADS_ENV, "").strip()
    if raw:
        try:
            return max(1, min(int(raw), 16))
        except ValueError:
            pass
    return min(4, int(os.cpu_count() or 4))


def _read_verified_onnx_bytes(model_path: str | Path, *, expected_sha256: str) -> tuple[bytes, str]:
    """Single-read anti-reparse + bounded-size + SHA-256 verification for ONNX model payloads."""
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
    return raw, actual_sha256


def _validate_ort_batched_io_signature(session: Any, *, is_shared: bool) -> None:
    inputs = list(session.get_inputs())
    outputs = list(session.get_outputs())
    expected_in_count = 7 if is_shared else 4
    if len(inputs) != expected_in_count or len(outputs) != 2:
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            f"ONNX v5 batched I/O count mismatch: inputs={len(inputs)} outputs={len(outputs)}",
        )

    def _check_in(inp: Any, name: str, shape_spec: tuple[Any, ...]) -> bool:
        if inp.name != name or inp.type != "tensor(float)" or len(inp.shape) != len(shape_spec):
            return False
        for dim, spec in zip(inp.shape, shape_spec):
            if spec is None:
                if not _is_dynamic_dim(dim):
                    return False
            elif dim != spec:
                return False
        return True

    checks: list[tuple[str, tuple[Any, ...]]] = [
        ("state_vec", (None, STATE_DIM)),
        ("history_seq", (None, None, HISTORY_DIM)),
        ("flat_actions", (None, None, ACTION_DIM)),
        ("action_mask", (None, None)),
    ]
    if is_shared:
        checks.extend(
            [
                ("partner_state", (None, PARTNER_STATE_DIM)),
                ("partner_belief_gt", (None, PARTNER_BELIEF_GT_DIM)),
                ("action_synergy", (None, None, PARTNER_SYNERGY_DIM)),
            ]
        )
    if not all(_check_in(inp, nm, shp) for inp, (nm, shp) in zip(inputs, checks)):
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "ONNX v5 batched input signature mismatch: "
            f"{[(x.name, x.type, tuple(x.shape)) for x in inputs]!r}",
        )

    o0, o1 = outputs
    if (
        o0.name != "logits"
        or o0.type != "tensor(float)"
        or len(o0.shape) != 2
        or not _is_dynamic_dim(o0.shape[0])
        or not _is_dynamic_dim(o0.shape[1])
        or o1.name != "v_pub"
        or o1.type != "tensor(float)"
        or len(o1.shape) != 1
        or not _is_dynamic_dim(o1.shape[0])
    ):
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "ONNX v5 batched output signature mismatch: "
            f"{[(x.name, x.type, tuple(x.shape)) for x in outputs]!r}",
        )


def _probe_onnx_batched_sessions(sess_shared: Any, sess_enemy: Any) -> None:
    """Probe both singleton (B=1, N=1) and batched (B=2, N=2) dynamic shapes on load."""
    import numpy as np

    for bsz, n_probe, l_hist in ((1, 1, 1), (2, 2, 4)):
        state = np.zeros((bsz, STATE_DIM), dtype=np.float32)
        state[:, STATE_OFFSET_LEVEL_OH] = 1.0
        history = np.zeros((bsz, l_hist, HISTORY_DIM), dtype=np.float32)
        actions = np.zeros((bsz, n_probe, ACTION_DIM), dtype=np.float32)
        for row in range(n_probe):
            actions[:, row, ACTION_OFFSET_KIND_OH + row] = 1.0
        mask = np.ones((bsz, n_probe), dtype=np.float32)
        ps = np.zeros((bsz, PARTNER_STATE_DIM), dtype=np.float32)
        pb = np.zeros((bsz, PARTNER_BELIEF_GT_DIM), dtype=np.float32)
        sy = np.zeros((bsz, n_probe, PARTNER_SYNERGY_DIM), dtype=np.float32)
        try:
            l_sh, v_sh = sess_shared.run(
                ["logits", "v_pub"],
                {
                    "state_vec": state,
                    "history_seq": history,
                    "flat_actions": actions,
                    "action_mask": mask,
                    "partner_state": ps,
                    "partner_belief_gt": pb,
                    "action_synergy": sy,
                },
            )
            l_en, v_en = sess_enemy.run(
                ["logits", "v_pub"],
                {
                    "state_vec": state,
                    "history_seq": history,
                    "flat_actions": actions,
                    "action_mask": mask,
                },
            )
        except Exception as exc:
            raise DanksV5LoaderError("MODEL_CHECKPOINT_INVALID", "ONNX v5 batched probe forward failed") from exc
        for logits_out, v_out in ((l_sh, v_sh), (l_en, v_en)):
            l_arr = np.asarray(logits_out, dtype=np.float32)
            v_arr = np.asarray(v_out, dtype=np.float32)
            if (
                l_arr.shape != (bsz, n_probe)
                or v_arr.shape != (bsz,)
                or not bool(np.isfinite(l_arr).all())
                or not bool(np.isfinite(v_arr).all())
            ):
                raise DanksV5LoaderError("MODEL_WEIGHTS_INVALID", "ONNX v5 batched probe produced invalid values")


def _query_nvidia_smi_gpu() -> tuple[str, float] | None:
    """Query primary NVIDIA GPU name and VRAM (GB) via ``nvidia-smi`` without importing PyTorch."""
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 1.5,
            "check": False,
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            **kwargs,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 2:
            return None
        name = parts[0]
        vram_gb = float(parts[1]) / 1024.0
        if not name or vram_gb <= 0.0:
            return None
        return name, vram_gb
    except Exception:
        return None


@dataclass(frozen=True)
class BladeHardwareProfile:
    """Resolved execution profile for ``danks.v5.dual_shared_blade.v1``."""

    backend: str  # "gpu_cuda" | "cpu_ort"
    actual_device: str  # "cuda" | "cpu"
    arm_name: str
    m_worlds_4p: int
    device_name: str
    vram_gb: float
    device_reason: str  # strict ModelMetadata token ([A-Za-z0-9._:+-]{1,128})
    device_evidence: str  # strict ModelMetadata token ([A-Za-z0-9._:+-]{1,128})
    startup_gpu_ms: float | None = None
    startup_cpu_ms: float | None = None
    startup_max_logit_diff: float | None = None
    total_ram_gb: float | None = None
    follow_hard_fuse_ms: float = DEFAULT_FOLLOW_HARD_FUSE_MS
    free_lead_hard_fuse_ms: float = DEFAULT_FREE_LEAD_HARD_FUSE_MS
    slow_cpu_adapted: bool = False
    slow_cpu_reason: str = ""


def _resolve_slow_cpu_bench_threshold() -> float:
    raw = os.environ.get(SLOW_CPU_BENCH_ENV, "").strip()
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val) and val > 0.0:
                return val
        except ValueError:
            pass
    return SLOW_CPU_BENCH_B8_MS_THRESHOLD


def _resolve_slow_cpu_ram_threshold() -> float:
    raw = os.environ.get(SLOW_CPU_RAM_ENV, "").strip()
    if raw:
        try:
            val = float(raw)
            if math.isfinite(val) and val >= 0.0:
                return val
        except ValueError:
            pass
    return SLOW_CPU_RAM_GB_THRESHOLD


def _detect_total_ram_gb() -> float | None:
    """Return installed usable physical RAM in GiB without external dependencies."""
    try:
        if os.name == "nt":
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = float(stat.ullTotalPhys) / float(1024**3)
                if math.isfinite(gb) and gb > 0.0:
                    return round(gb, 2)
            return None
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
                gb = float(pages * page_size) / float(1024**3)
                if math.isfinite(gb) and gb > 0.0:
                    return round(gb, 2)
    except Exception:
        return None
    return None


def detect_blade_hardware_profile(
    *,
    sess_shared_cpu: Any,
    sess_shared_cuda: Any | None = None,
    requested_device: str = "auto",
    available_providers: Sequence[str] | None = None,
    hardware_probe_override: dict[str, Any] | None = None,
    bench_budget_s: float = 0.20,
    bench_batch_size: int = 8,
    bench_n_act: int = 24,
    bench_hist_len: int = 48,
) -> BladeHardwareProfile:
    """Adaptive discrete-GPU vs multi-core CPU selection with realistic ``Batch=8`` wave probe."""
    import numpy as np
    from .vendor.blade_math import (
        C1_ARM_NAME,
        DEFAULT_CPU_M_WORLDS,
        DEFAULT_GPU_M_WORLDS,
        MIN_DISCRETE_GPU_VRAM_GB,
        P3_1_ARM_ALLOWED_BLADES,
        is_integrated_gpu_name,
        make_startup_bench_tensors,
    )

    env_arm = os.environ.get(BLADE_ARM_ENV, "").strip()
    active_arm = env_arm if env_arm in P3_1_ARM_ALLOWED_BLADES else C1_ARM_NAME
    slow_cpu_threshold = _resolve_slow_cpu_bench_threshold()
    slow_ram_threshold = _resolve_slow_cpu_ram_threshold()

    if requested_device not in ("auto", "cpu", "cuda"):
        raise DanksV5LoaderError(
            "MODEL_UNAVAILABLE",
            f"unsupported requested_device {requested_device!r}",
        )

    def _bench_cpu_ms() -> float | None:
        if hardware_probe_override is not None and "startup_cpu_ms" in hardware_probe_override:
            raw_ms = hardware_probe_override.get("startup_cpu_ms")
            if raw_ms is None:
                return None
            try:
                val = float(raw_ms)
                return val if math.isfinite(val) and val > 0.0 else None
            except (TypeError, ValueError):
                return None
        if sess_shared_cpu is None or not callable(getattr(sess_shared_cpu, "run", None)):
            return None
        try:
            bench_loc = make_startup_bench_tensors(
                batch_size=int(bench_batch_size),
                n_act=int(bench_n_act),
                hist_len=int(bench_hist_len),
            )
            feed_loc = {
                "state_vec": bench_loc["state_vec"],
                "history_seq": bench_loc["history_seq_trim"],
                "flat_actions": bench_loc["flat_actions"],
                "action_mask": bench_loc["action_mask"],
                "partner_state": bench_loc["partner_state"],
                "partner_belief_gt": bench_loc["partner_belief_gt"],
                "action_synergy": bench_loc["action_synergy"],
            }
            # 1 warmup + >=2 timed runs (capped near bench_budget_s) to classify fast vs slow CPU.
            sess_shared_cpu.run(["logits", "v_pub"], feed_loc)
            times: list[float] = []
            t_b0 = time.perf_counter()
            while len(times) < 2 or (
                len(times) < 4 and (time.perf_counter() - t_b0) < bench_budget_s
            ):
                t_c = time.perf_counter()
                sess_shared_cpu.run(["logits", "v_pub"], feed_loc)
                times.append((time.perf_counter() - t_c) * 1000.0)
            med = float(np.median(times))
            return med if math.isfinite(med) and med > 0.0 else None
        except Exception:
            return None

    def _cpu_or_fail(reason: str, dev_name: str = "CPU", vram: float = 0.0, **metrics: Any) -> BladeHardwareProfile:
        if requested_device == "cuda":
            raise DanksV5LoaderError(
                "MODEL_UNAVAILABLE",
                f"requested cuda unavailable for dual_shared_blade ({reason})",
            )
        cpu_ms = metrics.get("startup_cpu_ms")
        if cpu_ms is None:
            cpu_ms = _bench_cpu_ms()
        if hardware_probe_override is not None:
            raw_ram = hardware_probe_override.get("total_ram_gb")
            try:
                ram_gb = float(raw_ram) if raw_ram is not None else None
                if ram_gb is not None and (not math.isfinite(ram_gb) or ram_gb <= 0.0):
                    ram_gb = None
            except (TypeError, ValueError):
                ram_gb = None
        else:
            ram_gb = _detect_total_ram_gb()
        slow_by_bench = bool(cpu_ms is not None and float(cpu_ms) >= slow_cpu_threshold)
        slow_by_ram = bool(
            ram_gb is not None and slow_ram_threshold > 0.0 and float(ram_gb) <= slow_ram_threshold
        )
        is_slow = bool(slow_by_bench or slow_by_ram)
        if slow_by_ram and slow_by_bench:
            slow_reason = "low_ram_and_slow_bench"
        elif slow_by_ram:
            slow_reason = "low_ram_le_10gb"
        elif slow_by_bench:
            slow_reason = "slow_bench_b8"
        else:
            slow_reason = ""
        if is_slow:
            cpu_arm = env_arm if env_arm in P3_1_ARM_ALLOWED_BLADES else SLOW_CPU_BLADE_ARM
            follow_fuse = SLOW_CPU_FOLLOW_HARD_FUSE_MS
            free_lead_fuse = SLOW_CPU_FREE_LEAD_HARD_FUSE_MS
            dev_evidence = "danks.v5.dual_shared_blade.cpu.m4.slow_cpu"
        else:
            cpu_arm = active_arm
            follow_fuse = DEFAULT_FOLLOW_HARD_FUSE_MS
            free_lead_fuse = DEFAULT_FREE_LEAD_HARD_FUSE_MS
            dev_evidence = "danks.v5.dual_shared_blade.cpu.m4"
        return BladeHardwareProfile(
            backend="cpu_ort",
            actual_device="cpu",
            arm_name=cpu_arm,
            m_worlds_4p=DEFAULT_CPU_M_WORLDS,
            device_name=dev_name,
            vram_gb=round(float(vram), 2),
            device_reason=reason,
            device_evidence=dev_evidence,
            startup_gpu_ms=metrics.get("startup_gpu_ms"),
            startup_cpu_ms=(round(float(cpu_ms), 2) if cpu_ms is not None else None),
            startup_max_logit_diff=metrics.get("startup_max_logit_diff"),
            total_ram_gb=(round(float(ram_gb), 2) if ram_gb is not None else None),
            follow_hard_fuse_ms=follow_fuse,
            free_lead_hard_fuse_ms=free_lead_fuse,
            slow_cpu_adapted=is_slow,
            slow_cpu_reason=slow_reason,
        )

    if requested_device == "cpu":
        return _cpu_or_fail("cpu_ort_m4_forced", dev_name="CPU", vram=0.0)

    has_cuda = False
    dev_name = "CPU"
    vram_gb = 0.0
    has_ort_cuda = False

    if hardware_probe_override is not None:
        has_cuda = bool(hardware_probe_override.get("has_cuda", False))
        dev_name = str(hardware_probe_override.get("device_name", "CPU"))
        vram_gb = float(hardware_probe_override.get("vram_gb", 0.0))
        if "has_ort_cuda" in hardware_probe_override:
            has_ort_cuda = bool(hardware_probe_override["has_ort_cuda"])
        else:
            has_ort_cuda = sess_shared_cuda is not None
    else:
        if available_providers is not None:
            has_ort_cuda = "CUDAExecutionProvider" in list(available_providers)
        else:
            try:
                import onnxruntime as ort

                has_ort_cuda = "CUDAExecutionProvider" in list(ort.get_available_providers())
            except Exception:
                has_ort_cuda = False
        smi = _query_nvidia_smi_gpu()
        if smi is not None:
            dev_name, vram_gb = smi
            has_cuda = True

    if not has_cuda:
        return _cpu_or_fail("cpu_ort_m4_no_cuda", dev_name=dev_name, vram=0.0)
    if is_integrated_gpu_name(dev_name):
        return _cpu_or_fail("cpu_ort_m4_integrated_gpu", dev_name=dev_name, vram=vram_gb)
    if vram_gb < MIN_DISCRETE_GPU_VRAM_GB:
        return _cpu_or_fail("cpu_ort_m4_vram_below_2gb", dev_name=dev_name, vram=vram_gb)
    if not has_ort_cuda or sess_shared_cuda is None:
        return _cpu_or_fail("cpu_ort_m4_no_cuda_ep", dev_name=dev_name, vram=vram_gb)

    bench = make_startup_bench_tensors(
        batch_size=int(bench_batch_size),
        n_act=int(bench_n_act),
        hist_len=int(bench_hist_len),
    )
    feed = {
        "state_vec": bench["state_vec"],
        "history_seq": bench["history_seq_trim"],
        "flat_actions": bench["flat_actions"],
        "action_mask": bench["action_mask"],
        "partner_state": bench["partner_state"],
        "partner_belief_gt": bench["partner_belief_gt"],
        "action_synergy": bench["action_synergy"],
    }

    try:
        l_cpu_mat, _ = sess_shared_cpu.run(["logits", "v_pub"], feed)
        l_gpu_mat, _ = sess_shared_cuda.run(["logits", "v_pub"], feed)
        l_cpu = np.asarray(l_cpu_mat, dtype=np.float32)
        l_gpu = np.asarray(l_gpu_mat, dtype=np.float32)
        if not bool(np.isfinite(l_gpu).all()) or not bool(np.isfinite(l_cpu).all()):
            return _cpu_or_fail("cpu_ort_m4_gpu_check_failed", dev_name=dev_name, vram=vram_gb)
        max_diff = float(np.max(np.abs(l_gpu - l_cpu)))

        cpu_times: list[float] = []
        gpu_times: list[float] = []
        t_c0 = time.perf_counter()
        while len(cpu_times) < 2 or (
            len(cpu_times) < 6 and (time.perf_counter() - t_c0) < bench_budget_s * 0.55
        ):
            tc = time.perf_counter()
            sess_shared_cpu.run(["logits", "v_pub"], feed)
            cpu_times.append((time.perf_counter() - tc) * 1000.0)

        t_g0 = time.perf_counter()
        while len(gpu_times) < 2 or (
            len(gpu_times) < 8 and (time.perf_counter() - t_g0) < bench_budget_s * 0.45
        ):
            tg = time.perf_counter()
            sess_shared_cuda.run(["logits", "v_pub"], feed)
            gpu_times.append((time.perf_counter() - tg) * 1000.0)
    except Exception:
        return _cpu_or_fail("cpu_ort_m4_gpu_check_failed", dev_name=dev_name, vram=vram_gb)

    cpu_ms = float(np.median(cpu_times))
    gpu_ms = float(np.median(gpu_times))
    if gpu_ms < 0.8 * cpu_ms and max_diff < 1e-4:
        return BladeHardwareProfile(
            backend="gpu_cuda",
            actual_device="cuda",
            arm_name=active_arm,
            m_worlds_4p=DEFAULT_GPU_M_WORLDS,
            device_name=dev_name,
            vram_gb=round(vram_gb, 2),
            device_reason="cuda_ort_m6_verified",
            device_evidence="danks.v5.dual_shared_blade.cuda.m6",
            startup_gpu_ms=round(gpu_ms, 2),
            startup_cpu_ms=round(cpu_ms, 2),
            startup_max_logit_diff=round(max_diff, 7),
        )
    return _cpu_or_fail(
        "cpu_ort_m4_gpu_check_failed",
        dev_name=dev_name,
        vram=vram_gb,
        startup_gpu_ms=round(gpu_ms, 2),
        startup_cpu_ms=round(cpu_ms, 2),
        startup_max_logit_diff=round(max_diff, 7),
    )


@dataclass(frozen=True)
class DualBladeDecision:
    """In-memory decision result from :class:`OnnxDanKSv5DualBladeModel` (zero partner cards)."""

    action_idx: int
    logits: Any
    v_pub: float
    route: str  # "shared_v1" | "shared_v1_blade" | "blind_fallback"
    use_shared_model: bool
    partner_reason: str
    partner_reconciled: bool
    blade_triggered: bool
    blade_name: str | None
    blade_overridden: bool
    fuse_tripped: bool
    rollouts: int
    ort_calls: int
    backend: str
    fast_table_ok: bool | None = None
    fast_table_fail_code: str = ""
    belief_used: bool = False
    belief_k_1t: float = 0.0
    belief_p_1t: float = 0.0
    belief_postgate: bool = False


class OnnxDanKSv5DualBladeModel:
    """Pure-ONNX dual-shared + lossless Blade micro-rollout runtime (zero PyTorch)."""

    def __init__(
        self,
        *,
        sess_shared_cpu: Any,
        sess_enemy_cpu: Any,
        sess_shared_cuda: Any | None,
        sess_enemy_cuda: Any | None,
        shared_sha256: str,
        enemy_sha256: str,
        shared_metadata: dict[str, str],
        enemy_metadata: dict[str, str],
        hardware_profile: BladeHardwareProfile,
        fast_table_cls: Any | None,
        native_mod: Any | None = None,
        sess_belief_cpu: Any | None = None,
        belief_sha256: str = "",
        belief_metadata: dict[str, Any] | None = None,
        runtime_version: str = "",
        intra_op_num_threads: int = 4,
        allow_suffix_reconcile: bool = True,
        deal_ts_tolerance_sec: float = DEFAULT_DEAL_TS_TOLERANCE_SEC,
        wave_size: int = 2,
        max_cands: int = 4,
    ) -> None:
        import numpy as np

        self._np = np
        self._sess_shared_cpu = sess_shared_cpu
        self._sess_enemy_cpu = sess_enemy_cpu
        self._sess_shared_cuda = sess_shared_cuda if hardware_profile.backend == "gpu_cuda" else None
        self._sess_enemy_cuda = sess_enemy_cuda if hardware_profile.backend == "gpu_cuda" else None
        self._sess_belief_cpu = sess_belief_cpu
        self.checkpoint_sha256 = shared_sha256
        self.enemy_sha256 = enemy_sha256
        self.belief_sha256 = str(belief_sha256)
        self.metadata = dict(shared_metadata)
        self.enemy_metadata = dict(enemy_metadata)
        self.belief_metadata = dict(belief_metadata or {})
        self.hardware_profile = hardware_profile
        self._fast_table_cls = fast_table_cls
        self._native_mod = native_mod
        self.runtime_version = runtime_version
        self.intra_op_num_threads = int(intra_op_num_threads)
        self.allow_suffix_reconcile = bool(allow_suffix_reconcile)
        self.deal_ts_tolerance_sec = float(deal_ts_tolerance_sec)
        self.wave_size = max(1, int(wave_size))
        self.max_cands = max(2, int(max_cands))
        self.last_decision_meta: dict[str, Any] = {}

    @property
    def native_available(self) -> bool:
        return self._fast_table_cls is not None

    def _active_sessions(self) -> tuple[Any, Any]:
        if (
            self.hardware_profile.backend == "gpu_cuda"
            and self._sess_shared_cuda is not None
            and self._sess_enemy_cuda is not None
        ):
            return self._sess_shared_cuda, self._sess_enemy_cuda
        return self._sess_shared_cpu, self._sess_enemy_cpu

    def decide_turn(
        self,
        *,
        my_seat_cw: int,
        level_label: str,
        hand_labels: Sequence[str],
        public_counts_rel: Sequence[int],
        played_rel_4x54: Any,
        current_kind: str | None,
        current_rank: str | None,
        current_size: int,
        current_cards: Sequence[str] | None,
        last_player_rel: int | None,
        history_events: Sequence[dict[str, Any]],
        canonical_actions: Sequence[Any],
        first_finisher_rel: int = -1,
        partner_obs: Any | None = None,
        local_match_id: str | None = None,
        local_first_seat_cw: int | None = None,
        local_deal_ts: float | None = None,
        hard_fuse_ms: float = DEFAULT_FREE_LEAD_HARD_FUSE_MS,
    ) -> DualBladeDecision:
        """Execute dual-shared routing, seamless ``u0080`` fallback, and lossless Blade micro-rollout."""
        from .vendor.blade_math import (
            C1_BLADE_KEYS,
            C1_MAX_CANDS,
            align_fast_table_to_canonical,
            canonical_actions_to_meta,
            classify_blade_trigger,
            map_fast_table_action_to_canonical_idx,
            reconstruct_midgame_fast_table,
            run_wave_pruned_blade_decision_ort,
            select_c1_safe_candidates,
            select_p3_0_self_candidates,
            trim_history_batch,
        )
        from .vendor.features import encode_dual_shared_v1_step
        from .vendor.schema import CARD_DIM, CARD_TO_IDX, level_to_idx, normalize_card

        np_mod = self._np
        t0 = time.perf_counter()

        step = encode_dual_shared_v1_step(
            my_seat=int(my_seat_cw),
            level=level_label,
            my_hand=hand_labels,
            public_counts_rel=public_counts_rel,
            played_by_rel_seat=played_rel_4x54,
            current_kind=current_kind,
            current_rank=current_rank,
            current_size=int(current_size),
            current_cards=current_cards,
            last_player_rel=last_player_rel,
            history_events=history_events,
            canonical_actions=canonical_actions,
            partner_obs=partner_obs,
            first_finisher_rel=int(first_finisher_rel),
            local_match_id=local_match_id,
            local_first_seat=local_first_seat_cw,
            local_deal_ts=local_deal_ts,
            deal_ts_tolerance_sec=self.deal_ts_tolerance_sec,
            allow_suffix_reconcile=self.allow_suffix_reconcile,
            infer_empty_when_partner_finished=True,
        )

        sess_sh, sess_en = self._active_sessions()
        n_act = int(step.flat_actions.shape[0])
        if n_act < 1:
            raise ValueError("canonical_actions must be non-empty")
        h_trim = trim_history_batch(step.history_seq[None, :, :])
        a_mask = np_mod.ones((1, n_act), dtype=np_mod.float32)

        if not step.use_shared_model:
            l_mat, v_arr = sess_en.run(
                ["logits", "v_pub"],
                {
                    "state_vec": np_mod.ascontiguousarray(step.state_vec[None, :], dtype=np_mod.float32),
                    "history_seq": h_trim,
                    "flat_actions": np_mod.ascontiguousarray(step.flat_actions[None, :, :], dtype=np_mod.float32),
                    "action_mask": a_mask,
                },
            )
            logits = np_mod.asarray(l_mat[0, :n_act], dtype=np_mod.float32).copy()
            v_pub = float(np_mod.asarray(v_arr, dtype=np_mod.float32)[0])
            if not bool(np_mod.isfinite(logits).all()) or not bool(np_mod.isfinite(v_pub)):
                raise ValueError("ONNX v5 fallback forward produced non-finite values")
            chosen_idx = int(np_mod.argsort(-logits, kind="stable")[0])
            decision = DualBladeDecision(
                action_idx=chosen_idx,
                logits=logits,
                v_pub=v_pub,
                route="blind_fallback",
                use_shared_model=False,
                partner_reason=step.partner_reason,
                partner_reconciled=step.partner_reconciled,
                blade_triggered=False,
                blade_name=None,
                blade_overridden=False,
                fuse_tripped=False,
                rollouts=0,
                ort_calls=1,
                backend=self.hardware_profile.backend,
            )
            self._record_telemetry(decision)
            return decision

        assert (
            step.partner_state is not None
            and step.partner_belief_gt is not None
            and step.action_synergy is not None
        )
        l_mat, v_arr = sess_sh.run(
            ["logits", "v_pub"],
            {
                "state_vec": np_mod.ascontiguousarray(step.state_vec[None, :], dtype=np_mod.float32),
                "history_seq": h_trim,
                "flat_actions": np_mod.ascontiguousarray(step.flat_actions[None, :, :], dtype=np_mod.float32),
                "action_mask": a_mask,
                "partner_state": np_mod.ascontiguousarray(step.partner_state[None, :], dtype=np_mod.float32),
                "partner_belief_gt": np_mod.ascontiguousarray(step.partner_belief_gt[None, :], dtype=np_mod.float32),
                "action_synergy": np_mod.ascontiguousarray(step.action_synergy[None, :, :], dtype=np_mod.float32),
            },
        )
        logits = np_mod.asarray(l_mat[0, :n_act], dtype=np_mod.float32).copy()
        v_pub = float(np_mod.asarray(v_arr, dtype=np_mod.float32)[0])
        if not bool(np_mod.isfinite(logits).all()) or not bool(np_mod.isfinite(v_pub)):
            raise ValueError("ONNX v5 shared forward produced non-finite values")

        chosen_idx = int(np_mod.argsort(-logits, kind="stable")[0])
        route = "shared_v1"
        blade_trig = False
        blade_name: str | None = None
        blade_ovr = False
        fuse_tripped = False
        rollouts = 0
        ort_calls = 1
        fast_table_ok: bool | None = None
        fast_table_fail_code = ""
        belief_used = False
        belief_k_1t = 0.0
        belief_p_1t = 0.0
        belief_postgate = False
        belief_enabled_now = (
            self._sess_belief_cpu is not None
            and self._native_mod is not None
            and _env_flag_enabled(BELIEF_NET_ENV, True)
        )
        postgate_enabled_now = belief_enabled_now and _env_flag_enabled(BELIEF_POSTGATE_ENV, True)
        eff_m_worlds_4p = 4 if belief_enabled_now else self.hardware_profile.m_worlds_4p

        if n_act > 1:
            pc_abs = [0, 0, 0, 0]
            for off in range(4):
                pc_abs[(int(my_seat_cw) + off) % 4] = int(public_counts_rel[off])
            canon_meta = canonical_actions_to_meta(canonical_actions)
            my_54_pre = np_mod.rint(step.state_vec[:CARD_DIM] * 2.0).astype(np_mod.int16)
            lvl_idx_pre = level_to_idx(level_label)
            canon_card_lists = [
                [CARD_TO_IDX[normalize_card(c)] for c in act.cards]
                for act in canonical_actions
            ]
            pre_blade, _pre_ae, _pre_m, pre_fmask = classify_blade_trigger(
                arm_name=self.hardware_profile.arm_name,
                public_counts=(pc_abs[0], pc_abs[1], pc_abs[2], pc_abs[3]),
                seat=int(my_seat_cw),
                a_arr=step.flat_actions,
                syn_arr=step.action_synergy,
                action_meta=canon_meta,
                m20_top1=chosen_idx,
                m_worlds_4p=self.hardware_profile.m_worlds_4p,
                step_count=len(history_events),
                hand_54=my_54_pre,
                level_idx=lvl_idx_pre,
                action_card_lists=canon_card_lists,
            )
            if pre_blade is not None:
                if pre_blade in C1_BLADE_KEYS:
                    pre_cands = select_c1_safe_candidates(
                        blade=pre_blade,
                        m20_logits=logits,
                        a_arr=step.flat_actions,
                        action_meta=canon_meta,
                        action_card_lists=canon_card_lists,
                        hand_54=my_54_pre,
                        level_idx=lvl_idx_pre,
                        max_cands=min(self.max_cands, C1_MAX_CANDS),
                    )
                else:
                    pre_cands = select_p3_0_self_candidates(
                        m20_logits=logits,
                        a_arr=step.flat_actions,
                        syn_arr=step.action_synergy,
                        feed_mask_nb=pre_fmask,
                        max_cands=self.max_cands,
                    )
                if len(pre_cands) >= 2:
                    if self._fast_table_cls is None:
                        fast_table_ok = False
                        fast_table_fail_code = "native_unavailable"
                    else:
                        ft_diag: dict[str, Any] = {}
                        try:
                            my_54 = my_54_pre
                            part_54 = np_mod.rint(step.partner_state[:CARD_DIM] * 2.0).astype(np_mod.int16)
                            active_tbl = reconstruct_midgame_fast_table(
                                fast_table_cls=self._fast_table_cls,
                                my_seat=int(my_seat_cw),
                                level=level_label,
                                my_hand_54=my_54,
                                partner_hand_54=part_54,
                                public_counts_rel=public_counts_rel,
                                played_by_rel_seat=played_rel_4x54,
                                history_events=history_events,
                                current_kind=current_kind,
                                current_rank=current_rank,
                                current_size=int(current_size),
                                local_first_seat=local_first_seat_cw,
                                diag_out=ft_diag,
                            )
                            fast_table_ok = active_tbl is not None
                            fast_table_fail_code = (
                                ""
                                if fast_table_ok
                                else str(ft_diag.get("fail_code") or "reconstruct_failed")
                            )
                            if active_tbl is not None:
                                perm = align_fast_table_to_canonical(active_tbl, canonical_actions)
                                precomputed: dict[str, Any] | None = None
                                if perm is not None:
                                    perm_arr = np_mod.asarray(perm, dtype=np_mod.int64)
                                    precomputed = {
                                        "logits": logits[perm_arr],
                                        "v_pub": v_pub,
                                        "a_arr": step.flat_actions[perm_arr],
                                        "syn_arr": step.action_synergy[perm_arr],
                                        "action_meta": active_tbl.legal_actions_arrays()[0],
                                    }
                                seed_bytes = hashlib.sha256(
                                    str(local_match_id or "guance_blade").encode("utf-8")
                                ).digest()
                                deal_seed = int.from_bytes(seed_bytes[:8], "little") & 0x7FFFFFFF
                                res = run_wave_pruned_blade_decision_ort(
                                    tbl=active_tbl,
                                    seat=int(my_seat_cw),
                                    arm_name=self.hardware_profile.arm_name,
                                    deal_seed=deal_seed,
                                    mirror_id=0,
                                    sess_shared_batched=sess_sh,
                                    sess_enemy_batched=sess_en,
                                    max_cands=self.max_cands,
                                    m_worlds_4p=eff_m_worlds_4p,
                                    wave_size=self.wave_size,
                                    hard_fuse_ms=float(hard_fuse_ms),
                                    t0_override=t0,
                                    precomputed_step0=precomputed,
                                    sess_belief=(self._sess_belief_cpu if belief_enabled_now else None),
                                    belief_meta=self.belief_metadata,
                                    native_mod=self._native_mod,
                                    history_steps=ft_diag.get("history_steps"),
                                    use_postgate=postgate_enabled_now,
                                )
                                mapped_idx = map_fast_table_action_to_canonical_idx(
                                    active_tbl, int(res["chosen_action"]), canonical_actions
                                )
                                if mapped_idx is not None and 0 <= mapped_idx < n_act:
                                    chosen_idx = int(mapped_idx)
                                    blade_trig = bool(res["triggered"])
                                    blade_name = res.get("blade")
                                    blade_ovr = bool(res["overridden"])
                                    fuse_tripped = bool(res["fuse_tripped"])
                                    rollouts = int(res["rollouts"])
                                    ort_calls += int(res.get("ort_calls", 0))
                                    belief_used = bool(res.get("belief_used", False))
                                    belief_k_1t = float(res.get("belief_k_1t", 0.0))
                                    belief_p_1t = float(res.get("belief_p_1t", 0.0))
                                    belief_postgate = bool(res.get("postgate_enabled", False))
                                    if blade_trig:
                                        route = "shared_v1_blade"
                        except Exception:
                            if fast_table_ok is None:
                                fast_table_ok = False
                            if not fast_table_fail_code:
                                fast_table_fail_code = "blade_exception"
                            # Fail-safe fallback to 15ms M20 Top-1 on any unexpected replay/rollout failure
                            pass

        decision = DualBladeDecision(
            action_idx=chosen_idx,
            logits=logits,
            v_pub=v_pub,
            route=route,
            use_shared_model=True,
            partner_reason=step.partner_reason,
            partner_reconciled=step.partner_reconciled,
            blade_triggered=blade_trig,
            blade_name=blade_name,
            blade_overridden=blade_ovr,
            fuse_tripped=fuse_tripped,
            rollouts=rollouts,
            ort_calls=ort_calls,
            backend=self.hardware_profile.backend,
            fast_table_ok=fast_table_ok,
            fast_table_fail_code=fast_table_fail_code,
            belief_used=belief_used,
            belief_k_1t=belief_k_1t,
            belief_p_1t=belief_p_1t,
            belief_postgate=belief_postgate,
        )
        self._record_telemetry(decision)
        return decision

    def _record_telemetry(self, decision: DualBladeDecision) -> None:
        """Record secret-free scalar telemetry (strictly zero card data)."""
        meta: dict[str, Any] = {
            "route": decision.route,
            "use_shared_model": decision.use_shared_model,
            "partner_reason": decision.partner_reason,
            "partner_reconciled": decision.partner_reconciled,
            "blade_triggered": decision.blade_triggered,
            "blade_name": decision.blade_name,
            "blade_overridden": decision.blade_overridden,
            "fuse_tripped": decision.fuse_tripped,
            "rollouts": decision.rollouts,
            "ort_calls": decision.ort_calls,
            "backend": decision.backend,
            "m_worlds_4p": self.hardware_profile.m_worlds_4p,
            "action_idx": decision.action_idx,
            "belief_used": decision.belief_used,
            "belief_postgate": decision.belief_postgate,
        }
        if decision.belief_used:
            meta["belief_k_1t"] = round(float(decision.belief_k_1t), 2)
            meta["belief_p_1t"] = round(float(decision.belief_p_1t), 4)
        if decision.fast_table_ok is not None:
            meta["fast_table_ok"] = bool(decision.fast_table_ok)
        if decision.fast_table_fail_code:
            meta["fast_table_fail_code"] = str(decision.fast_table_fail_code)
        self.last_decision_meta = meta


def load_onnx_v5_dual_shared_blade_model(
    shared_model_path: str | Path,
    enemy_model_path: str | Path,
    *,
    expected_shared_sha256: str,
    expected_enemy_sha256: str,
    belief_model_path: str | Path | None = None,
    expected_belief_sha256: str | None = None,
    requested_device: str = "auto",
    threads: int | None = None,
    hardware_probe_override: dict[str, Any] | None = None,
    load_native: bool = True,
) -> OnnxDanKSv5DualBladeModel:
    """Strictly verify and load P3-2 dual-shared + companion fallback batched ONNX sessions."""
    if requested_device not in ("auto", "cpu", "cuda"):
        raise DanksV5LoaderError(
            "MODEL_UNAVAILABLE",
            f"unsupported requested_device {requested_device!r}",
        )

    shared_raw, shared_sha = _read_verified_onnx_bytes(
        shared_model_path, expected_sha256=expected_shared_sha256
    )
    enemy_raw, enemy_sha = _read_verified_onnx_bytes(
        enemy_model_path, expected_sha256=expected_enemy_sha256
    )

    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise DanksV5LoaderError(
            "MODEL_UNAVAILABLE",
            "onnxruntime runtime is unavailable",
        ) from exc

    from .vendor import schema

    if (
        schema.SCHEMA_VERSION != SCHEMA_VERSION
        or schema.SCHEMA_SHA256 != SCHEMA_SHA256
        or schema.SHARED_SCHEMA_VERSION != SHARED_SCHEMA_VERSION
        or schema.SHARED_SCHEMA_SHA256 != SHARED_SCHEMA_SHA256
        or schema.STATE_DIM != STATE_DIM
        or schema.ACTION_DIM != ACTION_DIM
        or schema.HISTORY_LEN != HISTORY_LEN
        or schema.HISTORY_DIM != HISTORY_DIM
        or schema.ACTION_KIND_DIM != ACTION_KIND_DIM
        or schema.BELIEF_BOMB_DIM != BELIEF_BOMB_DIM
        or schema.PARTNER_STATE_DIM != PARTNER_STATE_DIM
        or schema.PARTNER_BELIEF_GT_DIM != PARTNER_BELIEF_GT_DIM
        or schema.PARTNER_SYNERGY_DIM != PARTNER_SYNERGY_DIM
    ):
        raise DanksV5LoaderError(
            "MODEL_VERSION_UNSUPPORTED",
            "vendored danks_v5 dual-shared schema constants diverged from runtime contract",
        )

    intra_threads = _resolve_blade_intra_op_threads(threads)
    try:
        opts = ort.SessionOptions()
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = intra_threads
        opts.log_severity_level = 3
        sess_shared_cpu = ort.InferenceSession(
            shared_raw,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        sess_enemy_cpu = ort.InferenceSession(
            enemy_raw,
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
            "invalid ONNX dual-shared model payload",
        ) from exc

    if (
        list(sess_shared_cpu.get_providers()) != ["CPUExecutionProvider"]
        or list(sess_enemy_cpu.get_providers()) != ["CPUExecutionProvider"]
    ):
        raise DanksV5LoaderError(
            "MODEL_UNAVAILABLE",
            "unexpected ONNX CPU execution providers",
        )

    try:
        shared_meta = dict(sess_shared_cpu.get_modelmeta().custom_metadata_map)
        enemy_meta = dict(sess_enemy_cpu.get_modelmeta().custom_metadata_map)
    except Exception as exc:
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "failed to read ONNX dual-shared custom metadata",
        ) from exc

    for key, expected_value in EXPECTED_DUAL_SHARED_BATCHED_METADATA.items():
        if shared_meta.get(key) != expected_value:
            raise DanksV5LoaderError(
                "MODEL_VERSION_UNSUPPORTED",
                f"shared onnx metadata {key}={shared_meta.get(key)!r} != expected {expected_value!r}",
            )
    for key, expected_value in EXPECTED_ENEMY_BATCHED_METADATA.items():
        if enemy_meta.get(key) != expected_value:
            raise DanksV5LoaderError(
                "MODEL_VERSION_UNSUPPORTED",
                f"companion onnx metadata {key}={enemy_meta.get(key)!r} != expected {expected_value!r}",
            )

    _validate_ort_batched_io_signature(sess_shared_cpu, is_shared=True)
    _validate_ort_batched_io_signature(sess_enemy_cpu, is_shared=False)
    _probe_onnx_batched_sessions(sess_shared_cpu, sess_enemy_cpu)

    # Optionally build ORT CUDA sessions when discrete GPU + CUDAExecutionProvider are feasible
    sess_shared_cuda: Any | None = None
    sess_enemy_cuda: Any | None = None
    avail_eps = list(ort.get_available_providers())
    if requested_device != "cpu" and "CUDAExecutionProvider" in avail_eps:
        allow_try_cuda = True
        if hardware_probe_override is not None:
            from .vendor.blade_math import MIN_DISCRETE_GPU_VRAM_GB, is_integrated_gpu_name

            allow_try_cuda = (
                bool(hardware_probe_override.get("has_cuda", False))
                and bool(hardware_probe_override.get("has_ort_cuda", True))
                and not is_integrated_gpu_name(str(hardware_probe_override.get("device_name", "")))
                and float(hardware_probe_override.get("vram_gb", 0.0)) >= MIN_DISCRETE_GPU_VRAM_GB
            )
        else:
            from .vendor.blade_math import MIN_DISCRETE_GPU_VRAM_GB, is_integrated_gpu_name

            smi = _query_nvidia_smi_gpu()
            allow_try_cuda = (
                smi is not None
                and not is_integrated_gpu_name(smi[0])
                and smi[1] >= MIN_DISCRETE_GPU_VRAM_GB
            )
        if allow_try_cuda:
            try:
                opts_gpu = ort.SessionOptions()
                opts_gpu.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                opts_gpu.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts_gpu.log_severity_level = 3
                s_sh_g = ort.InferenceSession(
                    shared_raw,
                    sess_options=opts_gpu,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                s_en_g = ort.InferenceSession(
                    enemy_raw,
                    sess_options=opts_gpu,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                if (
                    "CUDAExecutionProvider" in s_sh_g.get_providers()
                    and "CUDAExecutionProvider" in s_en_g.get_providers()
                ):
                    sess_shared_cuda = s_sh_g
                    sess_enemy_cuda = s_en_g
            except Exception:
                sess_shared_cuda = None
                sess_enemy_cuda = None

    profile = detect_blade_hardware_profile(
        sess_shared_cpu=sess_shared_cpu,
        sess_shared_cuda=sess_shared_cuda,
        requested_device=requested_device,
        available_providers=avail_eps,
        hardware_probe_override=hardware_probe_override,
    )
    if profile.backend != "gpu_cuda":
        sess_shared_cuda = None
        sess_enemy_cuda = None

    sess_belief_cpu: Any | None = None
    belief_sha = ""
    belief_meta_parsed: dict[str, Any] = {}
    if belief_model_path is not None and _env_flag_enabled(BELIEF_NET_ENV, True):
        if not expected_belief_sha256:
            raise DanksV5LoaderError("MODEL_SOURCE_IDENTITY_MISMATCH", "belief_model_path requires expected_belief_sha256")
        belief_raw, belief_sha = _read_verified_onnx_bytes(
            belief_model_path, expected_sha256=expected_belief_sha256
        )
        try:
            sess_belief_cpu = ort.InferenceSession(
                belief_raw,
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            raw_bmeta = dict(sess_belief_cpu.get_modelmeta().custom_metadata_map)
        except Exception as exc:
            raise DanksV5LoaderError("MODEL_CHECKPOINT_INVALID", "invalid ONNX dual_belief model payload") from exc
        for key, expected_value in EXPECTED_BELIEF_METADATA.items():
            if raw_bmeta.get(key) != expected_value:
                raise DanksV5LoaderError(
                    "MODEL_VERSION_UNSUPPORTED",
                    f"dual_belief onnx metadata {key}={raw_bmeta.get(key)!r} != expected {expected_value!r}",
                )
        try:
            import math as _math

            belief_meta_parsed = dict(raw_bmeta)
            for ck in ("t_card", "t_threat", "platt_1t_a", "platt_1t_b"):
                if ck in raw_bmeta:
                    val = float(raw_bmeta[ck])
                    if not _math.isfinite(val):
                        raise ValueError(ck)
                    belief_meta_parsed[ck] = val
        except (TypeError, ValueError) as exc:
            raise DanksV5LoaderError("MODEL_CHECKPOINT_INVALID", "invalid dual_belief calibration metadata") from exc
        _validate_ort_belief_io_signature(sess_belief_cpu)
        _probe_onnx_belief_session(sess_belief_cpu)

    native_mod: Any | None = None
    fast_table_cls: Any | None = None
    if load_native:
        from .native_loader import DanksV5NativeError, load_native_extension

        try:
            native_mod = load_native_extension()
        except DanksV5NativeError as exc:
            raise DanksV5LoaderError("MODEL_UNAVAILABLE", str(exc)) from exc
        if native_mod is not None:
            fast_table_cls = getattr(native_mod, "FastTable", None)

    runtime_version = str(getattr(ort, "__version__", "") or "")
    return OnnxDanKSv5DualBladeModel(
        sess_shared_cpu=sess_shared_cpu,
        sess_enemy_cpu=sess_enemy_cpu,
        sess_shared_cuda=sess_shared_cuda,
        sess_enemy_cuda=sess_enemy_cuda,
        shared_sha256=shared_sha,
        enemy_sha256=enemy_sha,
        shared_metadata=shared_meta,
        enemy_metadata=enemy_meta,
        hardware_profile=profile,
        fast_table_cls=fast_table_cls,
        native_mod=native_mod,
        sess_belief_cpu=sess_belief_cpu,
        belief_sha256=belief_sha,
        belief_metadata=belief_meta_parsed,
        runtime_version=runtime_version,
        intra_op_num_threads=intra_threads,
    )


# ---------------------------------------------------------------------------
# Dual-Native S1 Merged Single-Graph Runtime (`danks.v5.dual_native_s1.v1`)
# ---------------------------------------------------------------------------


def _resolve_s1_intra_op_threads(threads: int | None) -> int:
    if threads is not None:
        return max(1, min(int(threads), 16))
    raw = os.environ.get(THREADS_ENV, "").strip()
    if raw:
        try:
            return max(1, min(int(raw), 16))
        except ValueError:
            pass
    return DEFAULT_S1_INTRA_OP_THREADS


def _validate_ort_dual_native_s1_io_signature(session: Any) -> None:
    inputs = list(session.get_inputs())
    outputs = list(session.get_outputs())
    if len(inputs) != 10 or len(outputs) != 4:
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            f"ONNX dual_native_s1 I/O count mismatch: inputs={len(inputs)} outputs={len(outputs)}",
        )

    def _check_tensor(item: Any, name: str, shape_spec: tuple[Any, ...]) -> bool:
        if item.name != name or item.type != "tensor(float)" or len(item.shape) != len(shape_spec):
            return False
        for dim, spec in zip(item.shape, shape_spec):
            if spec is None:
                if not _is_dynamic_dim(dim):
                    return False
            elif dim != spec:
                return False
        return True

    in_specs: tuple[tuple[str, tuple[Any, ...]], ...] = (
        ("state_vec", (None, STATE_DIM)),
        ("history_seq", (None, None, HISTORY_DIM)),
        ("flat_actions", (None, None, ACTION_DIM)),
        ("action_mask", (None, None)),
        ("partner_state", (None, PARTNER_STATE_DIM)),
        ("action_synergy", (None, None, PARTNER_SYNERGY_DIM)),
        ("dual_phys_state", (None, DUAL_NATIVE_STATE_DIM)),
        ("dual_phys_action", (None, None, DUAL_NATIVE_ACTION_DIM)),
        ("phys_v3_state", (None, PHYS_V3_STATE_DIM)),
        ("phys_v3_action", (None, None, PHYS_V3_ACTION_DIM)),
    )
    out_specs: tuple[tuple[str, tuple[Any, ...]], ...] = (
        ("b05_total_scores", (None, None)),
        ("q_ev", (None, None)),
        ("m2_owner_probs_54", (None, CARD_DIM)),
        ("m2_threat_probs_14", (None, BELIEF_THREAT_DIM)),
    )
    if not all(_check_tensor(inp, nm, shp) for inp, (nm, shp) in zip(inputs, in_specs)):
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "ONNX dual_native_s1 input signature mismatch: "
            f"{[(x.name, x.type, tuple(x.shape)) for x in inputs]!r}",
        )
    if not all(_check_tensor(out, nm, shp) for out, (nm, shp) in zip(outputs, out_specs)):
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "ONNX dual_native_s1 output signature mismatch: "
            f"{[(x.name, x.type, tuple(x.shape)) for x in outputs]!r}",
        )


def _probe_onnx_dual_native_s1_session(session: Any) -> None:
    """Probe both singleton (B=1, N=1) and batched (B=2, N=2) dynamic shapes on load."""
    import numpy as np

    for bsz, n_probe, l_hist in ((1, 1, 1), (2, 2, 4)):
        state = np.zeros((bsz, STATE_DIM), dtype=np.float32)
        state[:, STATE_OFFSET_LEVEL_OH] = 1.0
        history = np.zeros((bsz, l_hist, HISTORY_DIM), dtype=np.float32)
        actions = np.zeros((bsz, n_probe, ACTION_DIM), dtype=np.float32)
        for row in range(n_probe):
            actions[:, row, ACTION_OFFSET_KIND_OH + row] = 1.0
        mask = np.ones((bsz, n_probe), dtype=np.float32)
        feed = {
            "state_vec": state,
            "history_seq": history,
            "flat_actions": actions,
            "action_mask": mask,
            "partner_state": np.zeros((bsz, PARTNER_STATE_DIM), dtype=np.float32),
            "action_synergy": np.zeros((bsz, n_probe, PARTNER_SYNERGY_DIM), dtype=np.float32),
            "dual_phys_state": np.zeros((bsz, DUAL_NATIVE_STATE_DIM), dtype=np.float32),
            "dual_phys_action": np.zeros((bsz, n_probe, DUAL_NATIVE_ACTION_DIM), dtype=np.float32),
            "phys_v3_state": np.zeros((bsz, PHYS_V3_STATE_DIM), dtype=np.float32),
            "phys_v3_action": np.zeros((bsz, n_probe, PHYS_V3_ACTION_DIM), dtype=np.float32),
        }
        try:
            o_sc, o_q, o_own, o_th = session.run(
                ["b05_total_scores", "q_ev", "m2_owner_probs_54", "m2_threat_probs_14"],
                feed,
            )
        except Exception as exc:
            raise DanksV5LoaderError(
                "MODEL_CHECKPOINT_INVALID",
                "ONNX dual_native_s1 probe forward failed",
            ) from exc
        sc_a = np.asarray(o_sc, dtype=np.float32)
        q_a = np.asarray(o_q, dtype=np.float32)
        own_a = np.asarray(o_own, dtype=np.float32)
        th_a = np.asarray(o_th, dtype=np.float32)
        if (
            sc_a.shape != (bsz, n_probe)
            or q_a.shape != (bsz, n_probe)
            or own_a.shape != (bsz, CARD_DIM)
            or th_a.shape != (bsz, BELIEF_THREAT_DIM)
            or not bool(np.isfinite(sc_a).all())
            or not bool(np.isfinite(q_a).all())
            or not bool(np.isfinite(own_a).all())
            or not bool(np.isfinite(th_a).all())
        ):
            raise DanksV5LoaderError(
                "MODEL_WEIGHTS_INVALID",
                "ONNX dual_native_s1 probe produced invalid outputs",
            )


@dataclass(frozen=True)
class S1HardwareProfile:
    """Resolved CPU execution & stopwatch fuse profile for ``danks.v5.dual_native_s1.v1``."""

    backend: str = "cpu_ort"
    actual_device: str = "cpu"
    m_worlds_4p: int = 6
    device_reason: str = "cpu_ort_s1_m6"
    device_evidence: str = "danks.v5.dual_native_s1.cpu.m6"
    startup_cpu_ms: float | None = None
    total_ram_gb: float | None = None
    free_lead_soft_fuse_ms: float = DEFAULT_S1_FREE_LEAD_SOFT_FUSE_MS
    free_lead_hard_fuse_ms: float = DEFAULT_S1_FREE_LEAD_HARD_FUSE_MS
    follow_soft_fuse_ms: float = DEFAULT_S1_FOLLOW_SOFT_FUSE_MS
    follow_hard_fuse_ms: float = DEFAULT_S1_FOLLOW_HARD_FUSE_MS
    slow_cpu_adapted: bool = False
    slow_cpu_reason: str = ""


def detect_s1_hardware_profile(
    *,
    session: Any,
    bench_budget_s: float = 0.20,
    run_bench: bool = True,
) -> S1HardwareProfile:
    """Classify normal vs slow CPU for S1 stopwatch fuses (keeps UI click margin on desktop)."""
    import numpy as np

    slow_cpu_threshold = _resolve_slow_cpu_bench_threshold()
    slow_ram_threshold = _resolve_slow_cpu_ram_threshold()
    ram_gb = _detect_total_ram_gb()
    cpu_ms: float | None = None

    if run_bench and session is not None and callable(getattr(session, "run", None)):
        bsz, n_act, l_hist = 8, 24, 48
        state = np.zeros((bsz, STATE_DIM), dtype=np.float32)
        state[:, STATE_OFFSET_LEVEL_OH] = 1.0
        history = np.zeros((bsz, l_hist, HISTORY_DIM), dtype=np.float32)
        actions = np.zeros((bsz, n_act, ACTION_DIM), dtype=np.float32)
        actions[:, :, ACTION_OFFSET_KIND_OH + 1] = 1.0
        feed = {
            "state_vec": state,
            "history_seq": history,
            "flat_actions": actions,
            "action_mask": np.ones((bsz, n_act), dtype=np.float32),
            "partner_state": np.zeros((bsz, PARTNER_STATE_DIM), dtype=np.float32),
            "action_synergy": np.zeros((bsz, n_act, PARTNER_SYNERGY_DIM), dtype=np.float32),
            "dual_phys_state": np.zeros((bsz, DUAL_NATIVE_STATE_DIM), dtype=np.float32),
            "dual_phys_action": np.zeros((bsz, n_act, DUAL_NATIVE_ACTION_DIM), dtype=np.float32),
            "phys_v3_state": np.zeros((bsz, PHYS_V3_STATE_DIM), dtype=np.float32),
            "phys_v3_action": np.zeros((bsz, n_act, PHYS_V3_ACTION_DIM), dtype=np.float32),
        }
        try:
            session.run(["b05_total_scores", "q_ev", "m2_owner_probs_54", "m2_threat_probs_14"], feed)
            times: list[float] = []
            t_b0 = time.perf_counter()
            while len(times) < 2 or (len(times) < 4 and (time.perf_counter() - t_b0) < bench_budget_s):
                tc = time.perf_counter()
                session.run(["b05_total_scores", "q_ev", "m2_owner_probs_54", "m2_threat_probs_14"], feed)
                times.append((time.perf_counter() - tc) * 1000.0)
            med = float(np.median(times))
            if math.isfinite(med) and med > 0.0:
                cpu_ms = med
        except Exception:
            cpu_ms = None

    slow_by_bench = bool(cpu_ms is not None and float(cpu_ms) >= slow_cpu_threshold)
    slow_by_ram = bool(ram_gb is not None and slow_ram_threshold > 0.0 and float(ram_gb) <= slow_ram_threshold)
    is_slow = bool(slow_by_bench or slow_by_ram)
    if slow_by_ram and slow_by_bench:
        slow_reason = "low_ram_and_slow_bench"
    elif slow_by_ram:
        slow_reason = "low_ram_le_10gb"
    elif slow_by_bench:
        slow_reason = "slow_bench_b8"
    else:
        slow_reason = ""
    if is_slow:
        return S1HardwareProfile(
            startup_cpu_ms=(round(float(cpu_ms), 2) if cpu_ms is not None else None),
            total_ram_gb=(round(float(ram_gb), 2) if ram_gb is not None else None),
            free_lead_soft_fuse_ms=SLOW_CPU_S1_FREE_LEAD_SOFT_FUSE_MS,
            free_lead_hard_fuse_ms=SLOW_CPU_S1_FREE_LEAD_HARD_FUSE_MS,
            follow_soft_fuse_ms=SLOW_CPU_S1_FOLLOW_SOFT_FUSE_MS,
            follow_hard_fuse_ms=SLOW_CPU_S1_FOLLOW_HARD_FUSE_MS,
            slow_cpu_adapted=True,
            slow_cpu_reason=slow_reason,
            device_evidence="danks.v5.dual_native_s1.cpu.m6.slow_cpu",
        )
    return S1HardwareProfile(
        startup_cpu_ms=(round(float(cpu_ms), 2) if cpu_ms is not None else None),
        total_ram_gb=(round(float(ram_gb), 2) if ram_gb is not None else None),
    )


class OnnxDanKSv5DualNativeS1Model:
    """Pure-ONNX runtime wrapper for single-graph merged ``HQ1 + B05 + S1`` (zero PyTorch)."""

    def __init__(
        self,
        *,
        session: Any,
        checkpoint_sha256: str,
        metadata: dict[str, str],
        hardware_profile: S1HardwareProfile,
        native_mod: Any | None,
        q15m_mod: Any | None,
        runtime_version: str = "",
        intra_op_num_threads: int = DEFAULT_S1_INTRA_OP_THREADS,
        deal_ts_tolerance_sec: float = DEFAULT_DEAL_TS_TOLERANCE_SEC,
        allow_suffix_reconcile: bool = True,
    ) -> None:
        from .vendor.s1_engine import OrtDualNativeS1Engine

        self._session = session
        self._native_mod = native_mod
        self._q15m_mod = q15m_mod
        self.checkpoint_sha256 = checkpoint_sha256
        self.metadata = dict(metadata)
        self.hardware_profile = hardware_profile
        self.runtime_version = runtime_version
        self.intra_op_num_threads = int(intra_op_num_threads)
        self.engine = OrtDualNativeS1Engine(
            session,
            cpp_mod=native_mod,
            q15m_mod=q15m_mod,
            deal_ts_tolerance_sec=float(deal_ts_tolerance_sec),
            allow_suffix_reconcile=bool(allow_suffix_reconcile),
        )
        self.last_decision_meta: dict[str, Any] = {}

    @property
    def native_available(self) -> bool:
        return self._native_mod is not None and self._q15m_mod is not None

    def decide_turn(
        self,
        *,
        my_seat_cw: int,
        level_label: str,
        hand_labels: Sequence[str],
        public_counts_rel: Sequence[int],
        played_rel_4x54: Any,
        current_kind: str | None,
        current_rank: str | None,
        current_size: int,
        current_cards: Sequence[str] | None,
        last_player_rel: int | None,
        history_events: Sequence[dict[str, Any]],
        canonical_actions: Sequence[Any],
        first_finisher_rel: int = -1,
        partner_obs: Any | None = None,
        local_match_id: str | None = None,
        local_first_seat_cw: int | None = None,
        local_deal_ts: float | None = None,
        soft_fuse_ms: float | None = None,
        hard_fuse_ms: float | None = None,
        enable_search: bool = True,
        seed_base: int | None = None,
        seat_double_mults_cw: tuple[int, int, int, int] | Sequence[int] | None = None,
        room_tag: str = "",
    ) -> Any:
        is_free = current_kind is None
        eff_hard = (
            float(self.hardware_profile.free_lead_hard_fuse_ms if is_free else self.hardware_profile.follow_hard_fuse_ms)
            if hard_fuse_ms is None
            else float(hard_fuse_ms)
        )
        eff_soft = (
            float(self.hardware_profile.free_lead_soft_fuse_ms if is_free else self.hardware_profile.follow_soft_fuse_ms)
            if soft_fuse_ms is None
            else float(soft_fuse_ms)
        )
        decision = self.engine.decide_turn(
            my_seat_cw=my_seat_cw,
            level_label=level_label,
            hand_labels=hand_labels,
            public_counts_rel=public_counts_rel,
            played_rel_4x54=played_rel_4x54,
            current_kind=current_kind,
            current_rank=current_rank,
            current_size=current_size,
            current_cards=current_cards,
            last_player_rel=last_player_rel,
            history_events=history_events,
            canonical_actions=canonical_actions,
            first_finisher_rel=first_finisher_rel,
            partner_obs=partner_obs,
            local_match_id=local_match_id,
            local_first_seat_cw=local_first_seat_cw,
            local_deal_ts=local_deal_ts,
            soft_fuse_ms=eff_soft,
            hard_fuse_ms=eff_hard,
            enable_search=enable_search,
            seed_base=seed_base,
            seat_double_mults_cw=seat_double_mults_cw,
            room_tag=room_tag,
        )
        meta: dict[str, Any] = {
            "route": str(decision.route),
            "gate_kind": str(decision.gate_kind),
            "use_shared_model": bool(decision.use_shared_model),
            "partner_reason": str(decision.partner_reason),
            "partner_reconciled": bool(decision.partner_reconciled),
            "search_triggered": bool(decision.search_triggered),
            "search_overridden": bool(decision.search_overridden),
            "soft_fuse_tripped": bool(decision.soft_fuse_tripped),
            "hard_fuse_tripped": bool(decision.hard_fuse_tripped),
            "wave_cap_tripped": bool(decision.wave_cap_tripped),
            "fuse_tripped": bool(decision.soft_fuse_tripped or decision.hard_fuse_tripped),
            "rollouts": max(0, int(decision.rollout_branches)),
            "ort_calls": max(0, int(decision.ort_calls)),
            "m_worlds_4p": max(0, int(self.hardware_profile.m_worlds_4p)),
            "decision_backend": str(decision.backend or "cpu"),
            "mult_applied": bool(getattr(decision, "mult_applied", False)),
            "human_pass_cal_applied": bool(getattr(decision, "human_pass_cal_applied", False)),
            "switched_via_3lock_1t": bool(getattr(decision, "switched_via_3lock_1t", False)),
            "v2_engine_tag": str(getattr(decision, "v2_engine_tag", "v2_pure_search") or "v2_pure_search"),
        }
        if decision.fast_table_ok is not None:
            meta["fast_table_ok"] = bool(decision.fast_table_ok)
        if decision.fast_table_fail_code:
            meta["fast_table_fail_code"] = str(decision.fast_table_fail_code)
        self.last_decision_meta = meta
        return decision


def load_onnx_v5_dual_native_s1_model(
    model_path: str | Path,
    *,
    expected_sha256: str,
    requested_device: str = "cpu",
    threads: int | None = None,
    load_native: bool = True,
    run_hw_bench: bool = True,
) -> OnnxDanKSv5DualNativeS1Model:
    """Strictly verify and load single-graph merged ``HQ1 + B05 + S1`` FP32 ONNX in memory."""
    if requested_device not in ("auto", "cpu"):
        raise DanksV5LoaderError(
            "MODEL_UNAVAILABLE",
            f"requested device {requested_device!r} is unsupported on CPU-only dual_native_s1 runtime",
        )

    raw, actual_sha = _read_verified_onnx_bytes(model_path, expected_sha256=expected_sha256)

    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise DanksV5LoaderError(
            "MODEL_UNAVAILABLE",
            "onnxruntime CPU runtime is unavailable",
        ) from exc

    from .vendor import dual_native_schema, schema

    if (
        schema.SCHEMA_VERSION != SCHEMA_VERSION
        or schema.SCHEMA_SHA256 != SCHEMA_SHA256
        or schema.SHARED_SCHEMA_VERSION != SHARED_SCHEMA_VERSION
        or schema.SHARED_SCHEMA_SHA256 != SHARED_SCHEMA_SHA256
        or dual_native_schema.DUAL_NATIVE_SCHEMA_VERSION != DUAL_NATIVE_SCHEMA_VERSION
        or dual_native_schema.DUAL_NATIVE_SCHEMA_SHA256 != DUAL_NATIVE_SCHEMA_SHA256
        or dual_native_schema.DUAL_NATIVE_STATE_DIM != DUAL_NATIVE_STATE_DIM
        or dual_native_schema.DUAL_NATIVE_ACTION_DIM != DUAL_NATIVE_ACTION_DIM
    ):
        raise DanksV5LoaderError(
            "MODEL_VERSION_UNSUPPORTED",
            "vendored danks_v5 dual_native_s1 schema constants diverged from runtime contract",
        )

    intra_threads = _resolve_s1_intra_op_threads(threads)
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
            "invalid ONNX dual_native_s1 model payload",
        ) from exc

    if list(session.get_providers()) != ["CPUExecutionProvider"]:
        raise DanksV5LoaderError(
            "MODEL_UNAVAILABLE",
            f"unexpected ONNX execution providers: {session.get_providers()!r}",
        )

    try:
        meta_map = dict(session.get_modelmeta().custom_metadata_map)
    except Exception as exc:
        raise DanksV5LoaderError(
            "MODEL_CHECKPOINT_INVALID",
            "failed to read ONNX dual_native_s1 custom metadata",
        ) from exc

    for key, expected_value in EXPECTED_DUAL_NATIVE_S1_METADATA.items():
        if meta_map.get(key) != expected_value:
            raise DanksV5LoaderError(
                "MODEL_VERSION_UNSUPPORTED",
                f"dual_native_s1 onnx metadata {key}={meta_map.get(key)!r} != expected {expected_value!r}",
            )

    _validate_ort_dual_native_s1_io_signature(session)
    _probe_onnx_dual_native_s1_session(session)

    native_mod: Any | None = None
    q15m_mod: Any | None = None
    if load_native:
        from .native_loader import (
            DanksV5NativeError,
            load_native_extension,
            load_q15m_native_extension,
            native_mode,
            verify_dual_native_extension,
        )

        mode = native_mode()
        try:
            native_mod = load_native_extension()
            if native_mod is not None:
                verify_dual_native_extension(native_mod)
            q15m_mod = load_q15m_native_extension()
        except DanksV5NativeError as exc:
            if mode == "1":
                raise DanksV5LoaderError("MODEL_UNAVAILABLE", str(exc)) from exc
            native_mod = None
            q15m_mod = None

    profile = detect_s1_hardware_profile(session=session, run_bench=run_hw_bench)
    runtime_version = str(getattr(ort, "__version__", "") or "")
    return OnnxDanKSv5DualNativeS1Model(
        session=session,
        checkpoint_sha256=actual_sha,
        metadata=meta_map,
        hardware_profile=profile,
        native_mod=native_mod,
        q15m_mod=q15m_mod,
        runtime_version=runtime_version,
        intra_op_num_threads=intra_threads,
    )


__all__ = [
    "ACTION_DIM",
    "ACTION_KIND_DIM",
    "BELIEF_BOMB_DIM",
    "BladeHardwareProfile",
    "DEFAULT_DEAL_TS_TOLERANCE_SEC",
    "DEFAULT_FOLLOW_HARD_FUSE_MS",
    "DEFAULT_FREE_LEAD_HARD_FUSE_MS",
    "DEFAULT_INTRA_OP_THREADS",
    "DEFAULT_S1_FOLLOW_HARD_FUSE_MS",
    "DEFAULT_S1_FOLLOW_SOFT_FUSE_MS",
    "DEFAULT_S1_FREE_LEAD_HARD_FUSE_MS",
    "DEFAULT_S1_FREE_LEAD_SOFT_FUSE_MS",
    "DEFAULT_S1_INTRA_OP_THREADS",
    "DUAL_NATIVE_ACTION_DIM",
    "DUAL_NATIVE_SCHEMA_SHA256",
    "DUAL_NATIVE_SCHEMA_VERSION",
    "DUAL_NATIVE_STATE_DIM",
    "SLOW_CPU_BENCH_B8_MS_THRESHOLD",
    "SLOW_CPU_BENCH_ENV",
    "SLOW_CPU_BLADE_ARM",
    "SLOW_CPU_FOLLOW_HARD_FUSE_MS",
    "SLOW_CPU_FREE_LEAD_HARD_FUSE_MS",
    "SLOW_CPU_RAM_ENV",
    "SLOW_CPU_RAM_GB_THRESHOLD",
    "SLOW_CPU_S1_FOLLOW_HARD_FUSE_MS",
    "SLOW_CPU_S1_FOLLOW_SOFT_FUSE_MS",
    "SLOW_CPU_S1_FREE_LEAD_HARD_FUSE_MS",
    "SLOW_CPU_S1_FREE_LEAD_SOFT_FUSE_MS",
    "DanksV5LoaderError",
    "DualBladeDecision",
    "EXPECTED_DUAL_NATIVE_S1_METADATA",
    "EXPECTED_DUAL_SHARED_BATCHED_METADATA",
    "EXPECTED_ENEMY_BATCHED_METADATA",
    "EXPECTED_SEMANTIC_METADATA",
    "HISTORY_DIM",
    "HISTORY_LEN",
    "MAX_ONNX_V5_MODEL_BYTES",
    "OnnxDanKSv5DualBladeModel",
    "OnnxDanKSv5DualNativeS1Model",
    "OnnxDanKSv5Model",
    "PARTNER_BELIEF_GT_DIM",
    "PARTNER_STATE_DIM",
    "PARTNER_SYNERGY_DIM",
    "PHYS_V3_ACTION_DIM",
    "PHYS_V3_STATE_DIM",
    "S1HardwareProfile",
    "SCHEMA_SHA256",
    "SCHEMA_VERSION",
    "SHARED_SCHEMA_SHA256",
    "SHARED_SCHEMA_VERSION",
    "STATE_DIM",
    "THREADS_ENV",
    "detect_blade_hardware_profile",
    "detect_s1_hardware_profile",
    "load_onnx_v5_dual_native_s1_model",
    "load_onnx_v5_dual_shared_blade_model",
    "load_onnx_v5_model",
    "verify_v5_vendor_manifest",
]
