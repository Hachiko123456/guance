"""DanKS v5 (v50) ONNX provider: PyTorch-free ModelAdvisor over CPU ONNX Runtime.

Contract notes:
- Input contract stays ``CanonicalPublicGameView.v1`` with declared facts via
  ``runtime_contract = "danks.declared-facts.v1"`` (or ``"danks.v5.onnx.cpu.v1"``).
- Evaluation-only family: production/strength claims fail closed.
- CPU-only ONNX Runtime deployment: requesting ``cuda`` fails closed (zero silent fallback).
- Zero PyTorch dependency: runs exclusively on NumPy + CPU ``onnxruntime``.
- Scores are raw full-action-set policy logits, explicitly not win rates.
"""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
import re
import shutil
from time import perf_counter
from typing import Any, Mapping

from guance.contracts import (
    ADVICE_CONTRACT,
    ADVICE_CONTRACT_ALIASES,
    AdviceCandidate,
    CanonicalAdviceResult,
    CanonicalPublicGameView,
    DeclaredFacts,
    ModelMetadata,
    PUBLIC_GAME_CONTRACT,
    PUBLIC_GAME_CONTRACT_ALIASES,
    PartnerEvalObservationWire,
    TableMultObservationWire,
    validate_advice_for_view,
)
from ..errors import ModelBackendError
from ..factory import AbstractProviderFactory
from ..manifest import (
    MAX_MANIFEST_BYTES,
    ModelBundle,
    ModelManifest,
    _relative_artifact,
    sha256_file,
)
from ..selection import is_reparse_point

# Heavy imports (numpy / onnxruntime via onnx_runtime / adapter) MUST stay method-local:
# default_registry() must never eagerly import an optional runtime (architecture guard).

DANKS_V5_PROVIDER = "danks_v5"
DANKS_V5_BACKEND = "onnx"
DANKS_V5_RUNTIME = "onnx"
DANKS_V5_ARTIFACT_FORMAT = "onnx"
DANKS_V5_RUNTIME_CONTRACT = "danks.v5.onnx.cpu.v1"
DANKS_V5_FACTS_CONTRACT = "danks.declared-facts.v1"
DANKS_V5_DUAL_SHARED_BLADE_CONTRACT = "danks.v5.dual_shared_blade.v1"
DANKS_V5_DUAL_SHARED_COMPANION_REL = "weights/u0080_batched.onnx"
DANKS_V5_DUAL_NATIVE_S1_CONTRACT = "danks.v5.dual_native_s1.v1"
DANKS_V5_INPUT_CONTRACT = PUBLIC_GAME_CONTRACT
DANKS_V5_SCORE_KIND = "danks_v5_policy_logit"
DANKS_V5_RULES_VERSION = "danks.gd-rules.c618f537.v1"
DANKS_V5_ACTION_VERSION = "danks_v5.action.v1"
DANKS_V5_ENVIRONMENT_VERSION = "danks_v5.environment.v1"
DANKS_V5_ENCODING_VERSION = "danks_v5_schema_v3"
DANKS_V5_ALGORITHM = "danks-v5-full-action-set"
DANKS_V5_ARCHITECTURE = "DanKSv5Net-v50"
DANKS_V5_DUAL_ARCHITECTURE = "DanKSv5Net-v50-dual-shared"
DANKS_V5_DUAL_NATIVE_S1_ARCHITECTURE = "DualNativeQ15MNet-hq1-b05-s1"
DANKS_V5_ALLOWED_CLASSIFICATIONS = frozenset({"experimental", "evaluation_only"})
DANKS_V5_EXPECTED_READINESS = {
    "experimental": True,
    "production_ready": False,
    "strength_claim": False,
}
_ALLOWED_RUNTIME_CONTRACTS = frozenset({
    DANKS_V5_RUNTIME_CONTRACT,
    DANKS_V5_FACTS_CONTRACT,
    DANKS_V5_DUAL_SHARED_BLADE_CONTRACT,
    DANKS_V5_DUAL_NATIVE_S1_CONTRACT,
})

_LOADER_ERROR_MAP: dict[str, str] = {
    "MODEL_UNAVAILABLE": "MODEL_UNAVAILABLE",
    "MODEL_SOURCE_IDENTITY_MISMATCH": "ARTIFACT_HASH_MISMATCH",
    "MODEL_SOURCE_INVALID": "MODEL_SOURCE_INVALID",
    "MODEL_VERSION_UNSUPPORTED": "MODEL_VERSION_UNSUPPORTED",
    "MODEL_CHECKPOINT_INVALID": "MODEL_LOAD_FAILED",
    "MODEL_WEIGHTS_INVALID": "MODEL_LOAD_FAILED",
}

_KIND_TO_VALIDATOR: dict[str, str] = {
    "Single": "single",
    "Pair": "pair",
    "Triple": "triple",
    "TriplePlus": "full",
    "Straight": "straight",
    "StraightPair": "serial_pair",
    "StraightTriple": "serial_triple",
    "Bomb": "bomb",
    "StraightFlush": "sflush",
    "FourKings": "rocket",
    "PASS": "pass",
}

_KIND_LABELS: dict[str, str] = {
    "Single": "单张",
    "Pair": "对子",
    "Triple": "三张",
    "TriplePlus": "三带二",
    "Straight": "顺子",
    "StraightPair": "三连对",
    "StraightTriple": "钢板",
    "Bomb": "炸弹",
    "StraightFlush": "同花顺",
    "FourKings": "四王炸",
    "PASS": "不出",
}


class DanksV5ProviderError(ValueError):
    """Provider-boundary failure; carries a stable wire-visible code."""

    def __init__(self, code: str, message: str = "") -> None:
        self.code = code
        super().__init__(message or code)


def _map_loader_error(code: str) -> str:
    return _LOADER_ERROR_MAP.get(code, "MODEL_LOAD_FAILED")


def _reject_bundle_relpath_reparse(bundle: ModelBundle, rel_posix: str) -> Path:
    """Reject symlinks/Windows reparse points on bundle root or any relative segment."""
    root = bundle.root
    if root.is_symlink() or is_reparse_point(root):
        raise ModelBackendError("ARTIFACT_PATH_INVALID")
    current = root
    for part in PurePosixPath(rel_posix).parts:
        current = current / part
        if current.is_symlink() or is_reparse_point(current):
            raise ModelBackendError("ARTIFACT_PATH_INVALID")
    resolved_root = root.resolve()
    resolved_target = current.resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise ModelBackendError("ARTIFACT_PATH_INVALID")
    return resolved_target


def _reject_bundle_artifact_reparse(bundle: ModelBundle) -> None:
    """Reject symlinks/Windows reparse points on bundle root or any relative artifact segment."""
    _reject_bundle_relpath_reparse(bundle, bundle.manifest.artifact)


def _read_bundle_sha256sums(bundle: ModelBundle) -> dict[str, str]:
    """Read and strictly validate ``SHA256SUMS`` from ``bundle.root``."""
    checksums = _reject_bundle_relpath_reparse(bundle, "SHA256SUMS")
    if not checksums.is_file():
        raise ModelBackendError("SHA256SUMS_INVALID")
    try:
        raw = checksums.read_bytes()
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ValueError
        entries: dict[str, str] = {}
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
                raise ValueError
            rel = str(_relative_artifact(parts[1].lstrip("*")))
            if rel in entries:
                raise ValueError
            entries[rel] = parts[0]
        return entries
    except (OSError, UnicodeError, ValueError, ModelBackendError):
        raise ModelBackendError("SHA256SUMS_INVALID") from None


def _verify_bundle_manifest_and_sums(
    bundle: ModelBundle, *, require_sums: bool = False
) -> dict[str, str] | None:
    """Validate manifest, reparse guards, stat size, and SHA256SUMS pinning without hashing ONNX payloads.

    The authoritative full-file SHA-256 verification happens exactly once in memory inside
    ``load_onnx_v5_model`` / ``load_onnx_v5_dual_shared_blade_model`` right before constructing
    ``ort.InferenceSession`` from the verified ``bytes`` buffer (zero TOCTOU, zero redundant passes).
    """
    ModelManifest.from_dict(bundle.manifest.to_dict())
    _reject_bundle_artifact_reparse(bundle)
    artifact = bundle.artifact_path
    if not artifact.is_file():
        raise ModelBackendError("ARTIFACT_MISSING")
    if (
        bundle.manifest.artifact_bytes is not None
        and artifact.stat().st_size != bundle.manifest.artifact_bytes
    ):
        raise ModelBackendError("ARTIFACT_SIZE_MISMATCH")
    checksums = _reject_bundle_relpath_reparse(bundle, "SHA256SUMS")
    if checksums.exists() or require_sums:
        entries = _read_bundle_sha256sums(bundle)
        rel_artifact = str(_relative_artifact(bundle.manifest.artifact))
        if entries.get(rel_artifact) != bundle.manifest.artifact_sha256:
            raise ModelBackendError("SHA256SUMS_INVALID")
        return entries
    return None


def _resolve_dual_companion_artifact(
    bundle: ModelBundle,
    *,
    verify_hash: bool = True,
    sums: Mapping[str, str] | None = None,
) -> tuple[Path, str]:
    """Resolve and SHA256SUMS-pin the companion ``u0080_batched.onnx`` for dual-blade bundles."""
    artifact_parent = PurePosixPath(bundle.manifest.artifact).parent
    rel_companion = str(artifact_parent / "u0080_batched.onnx")
    companion_path = _reject_bundle_relpath_reparse(bundle, rel_companion)
    if not companion_path.is_file():
        raise ModelBackendError("ARTIFACT_MISSING")
    entries = sums if sums is not None else _read_bundle_sha256sums(bundle)
    expected_sha = entries.get(rel_companion)
    if not expected_sha:
        raise ModelBackendError("SHA256SUMS_INVALID")
    if verify_hash and sha256_file(companion_path) != expected_sha:
        raise ModelBackendError("ARTIFACT_HASH_MISMATCH")
    return companion_path, expected_sha


def _resolve_optional_dual_belief_artifact(
    bundle: ModelBundle,
    *,
    verify_hash: bool = True,
    sums: Mapping[str, str] | None = None,
) -> tuple[Path | None, str | None]:
    """Resolve optional SHA256SUMS-pinned ``dual_belief_v2.onnx`` for P3-3 posterior Blade."""
    artifact_parent = PurePosixPath(bundle.manifest.artifact).parent
    rel_belief = str(artifact_parent / "dual_belief_v2.onnx")
    belief_path = _reject_bundle_relpath_reparse(bundle, rel_belief)
    if not belief_path.exists():
        return None, None
    if not belief_path.is_file():
        raise ModelBackendError("ARTIFACT_PATH_INVALID")
    entries = sums if sums is not None else _read_bundle_sha256sums(bundle)
    expected_sha = entries.get(rel_belief)
    if not expected_sha:
        raise ModelBackendError("SHA256SUMS_INVALID")
    if verify_hash and sha256_file(belief_path) != expected_sha:
        raise ModelBackendError("ARTIFACT_HASH_MISMATCH")
    return belief_path, expected_sha


def validate_danks_v5_claims(manifest: ModelManifest) -> None:
    if manifest.classification is None and manifest.readiness is None:
        return
    if (
        manifest.classification not in DANKS_V5_ALLOWED_CLASSIFICATIONS
        or manifest.readiness is None
        or dict(manifest.readiness) != DANKS_V5_EXPECTED_READINESS
    ):
        raise ModelBackendError("CLAIM_UNSUPPORTED")


class DanksV5Advisor:
    """Real-weight ONNX advisor for DanKS v5 (single-view v50 & dual-shared blade); loaded in worker."""

    supports_declared_facts = True

    def __init__(self, bundle: ModelBundle, *, requested_device: str = "auto") -> None:
        self.bundle = bundle
        self._requested_device = requested_device
        self._loaded: Any = None
        self._closed = False

    @property
    def is_dual_shared_blade(self) -> bool:
        return self.bundle.manifest.runtime_contract == DANKS_V5_DUAL_SHARED_BLADE_CONTRACT

    @property
    def is_dual_native_s1(self) -> bool:
        return self.bundle.manifest.runtime_contract == DANKS_V5_DUAL_NATIVE_S1_CONTRACT

    @property
    def supports_partner_eval_obs(self) -> bool:
        return self.is_dual_shared_blade or self.is_dual_native_s1

    @property
    def supports_table_mult_obs(self) -> bool:
        return self.is_dual_native_s1

    @property
    def last_decision_meta(self) -> dict[str, Any]:
        if self._loaded is None:
            return {}
        meta = getattr(self._loaded, "last_decision_meta", None)
        return dict(meta) if isinstance(meta, Mapping) else {}

    def load(self) -> ModelMetadata:
        if self._closed:
            raise ModelBackendError("MODEL_CLOSED")
        manifest = self.bundle.manifest
        sums = _verify_bundle_manifest_and_sums(
            self.bundle,
            require_sums=self.is_dual_shared_blade or self.is_dual_native_s1,
        )

        if self.is_dual_native_s1:
            if self._requested_device not in ("auto", "cpu"):
                raise ModelBackendError("MODEL_UNAVAILABLE")
            if self._loaded is None:
                from .onnx_runtime import (
                    DanksV5LoaderError,
                    load_onnx_v5_dual_native_s1_model,
                )

                try:
                    self._loaded = load_onnx_v5_dual_native_s1_model(
                        self.bundle.artifact_path,
                        expected_sha256=manifest.artifact_sha256,
                        requested_device=self._requested_device,
                    )
                except DanksV5LoaderError as exc:
                    raise ModelBackendError(_map_loader_error(exc.code)) from None

            profile = self._loaded.hardware_profile
            caps = dict(manifest.capabilities) if isinstance(manifest.capabilities, Mapping) else {}
            caps["native_available"] = bool(self._loaded.native_available)
            if bool(getattr(profile, "slow_cpu_adapted", False)):
                caps["slow_cpu_adapted"] = True
            slow_reason = str(getattr(profile, "slow_cpu_reason", "") or "")
            if slow_reason in ("low_ram_le_10gb", "low_ram_and_slow_bench"):
                caps["slow_cpu_low_ram"] = True
            if slow_reason in ("slow_bench_b8", "low_ram_and_slow_bench"):
                caps["slow_cpu_slow_bench"] = True
            reason_parts = [str(profile.device_reason or "cpu_ort_s1_m6")]
            if slow_reason:
                reason_parts.append(slow_reason)
            if getattr(profile, "total_ram_gb", None) is not None:
                reason_parts.append(f"ram_{float(profile.total_ram_gb):.1f}gb")
            if getattr(profile, "startup_cpu_ms", None) is not None:
                reason_parts.append(f"b8_{float(profile.startup_cpu_ms):.1f}ms")
            device_reason_token = ".".join(reason_parts)[:128]
            return ModelMetadata(
                status="loaded",
                provider=manifest.provider,
                backend=manifest.backend,
                runtime=manifest.runtime,
                runtime_version=str(getattr(self._loaded, "runtime_version", "") or ""),
                runtime_contract=DANKS_V5_DUAL_NATIVE_S1_CONTRACT,
                model_version=manifest.model_version,
                iteration=0,
                model_sha256=manifest.artifact_sha256,
                bundle_fingerprint=manifest.artifact_sha256,
                score_kind=DANKS_V5_SCORE_KIND,
                test_only=False,
                experimental=True,
                public_self_supported=True,
                requested_device=self._requested_device,
                actual_device="cpu",
                device_fallback=False,
                device_reason=device_reason_token,
                device_evidence=profile.device_evidence,
                input_contract=manifest.input_contract,
                output_contract=manifest.output_contract,
                wire_input_contract=PUBLIC_GAME_CONTRACT,
                wire_output_contract=ADVICE_CONTRACT,
                capabilities=caps,
            )

        if self.is_dual_shared_blade:
            if self._requested_device not in ("auto", "cpu", "cuda"):
                raise ModelBackendError("MODEL_UNAVAILABLE")
            companion_path, companion_sha = _resolve_dual_companion_artifact(
                self.bundle, verify_hash=False, sums=sums
            )
            belief_path, belief_sha = _resolve_optional_dual_belief_artifact(
                self.bundle, verify_hash=False, sums=sums
            )
            if self._loaded is None:
                from .onnx_runtime import (
                    DanksV5LoaderError,
                    load_onnx_v5_dual_shared_blade_model,
                )

                try:
                    self._loaded = load_onnx_v5_dual_shared_blade_model(
                        self.bundle.artifact_path,
                        companion_path,
                        expected_shared_sha256=manifest.artifact_sha256,
                        expected_enemy_sha256=companion_sha,
                        belief_model_path=belief_path,
                        expected_belief_sha256=belief_sha,
                        requested_device=self._requested_device,
                    )
                except DanksV5LoaderError as exc:
                    raise ModelBackendError(_map_loader_error(exc.code)) from None

            profile = self._loaded.hardware_profile
            caps = dict(manifest.capabilities) if isinstance(manifest.capabilities, Mapping) else {}
            caps["native_available"] = bool(self._loaded.native_available)
            if bool(getattr(profile, "slow_cpu_adapted", False)):
                caps["slow_cpu_adapted"] = True
            slow_reason = str(getattr(profile, "slow_cpu_reason", "") or "")
            if slow_reason in ("low_ram_le_10gb", "low_ram_and_slow_bench"):
                caps["slow_cpu_low_ram"] = True
            if slow_reason in ("slow_bench_b8", "low_ram_and_slow_bench"):
                caps["slow_cpu_slow_bench"] = True
            reason_parts = [str(profile.device_reason or "cpu_ort_m4")]
            if slow_reason:
                reason_parts.append(slow_reason)
            if getattr(profile, "total_ram_gb", None) is not None:
                reason_parts.append(f"ram_{float(profile.total_ram_gb):.1f}gb")
            if getattr(profile, "startup_cpu_ms", None) is not None:
                reason_parts.append(f"b8_{float(profile.startup_cpu_ms):.1f}ms")
            device_reason_token = ".".join(reason_parts)[:128]
            return ModelMetadata(
                status="loaded",
                provider=manifest.provider,
                backend=manifest.backend,
                runtime=manifest.runtime,
                runtime_version=str(getattr(self._loaded, "runtime_version", "") or ""),
                runtime_contract=DANKS_V5_DUAL_SHARED_BLADE_CONTRACT,
                model_version=manifest.model_version,
                iteration=0,
                model_sha256=manifest.artifact_sha256,
                bundle_fingerprint=manifest.artifact_sha256,
                score_kind=DANKS_V5_SCORE_KIND,
                test_only=False,
                experimental=True,
                public_self_supported=True,
                requested_device=self._requested_device,
                actual_device=profile.actual_device,
                device_fallback=False,
                device_reason=device_reason_token,
                device_evidence=profile.device_evidence,
                input_contract=manifest.input_contract,
                output_contract=manifest.output_contract,
                wire_input_contract=PUBLIC_GAME_CONTRACT,
                wire_output_contract=ADVICE_CONTRACT,
                capabilities=caps,
            )

        if self._requested_device not in ("auto", "cpu"):
            raise ModelBackendError("MODEL_UNAVAILABLE")
        if self._loaded is None:
            from .onnx_runtime import DanksV5LoaderError, load_onnx_v5_model

            try:
                self._loaded = load_onnx_v5_model(
                    self.bundle.artifact_path,
                    expected_sha256=manifest.artifact_sha256,
                    requested_device=self._requested_device,
                )
            except DanksV5LoaderError as exc:
                raise ModelBackendError(_map_loader_error(exc.code)) from None

        return ModelMetadata(
            status="loaded",
            provider=manifest.provider,
            backend=manifest.backend,
            runtime=manifest.runtime,
            runtime_version=str(getattr(self._loaded, "runtime_version", "") or ""),
            runtime_contract=manifest.runtime_contract or DANKS_V5_RUNTIME_CONTRACT,
            model_version=manifest.model_version,
            iteration=0,
            model_sha256=manifest.artifact_sha256,
            bundle_fingerprint=manifest.artifact_sha256,
            score_kind=DANKS_V5_SCORE_KIND,
            test_only=False,
            experimental=True,
            public_self_supported=True,
            requested_device=self._requested_device,
            actual_device="cpu",
            device_fallback=False,
            device_reason="cpu_only_runtime",
            device_evidence="danks.v5.onnx.cpu",
            input_contract=manifest.input_contract,
            output_contract=manifest.output_contract,
            wire_input_contract=PUBLIC_GAME_CONTRACT,
            wire_output_contract=ADVICE_CONTRACT,
            capabilities=manifest.capabilities if isinstance(manifest.capabilities, Mapping) else {},
        )

    def recommend(
        self,
        view: CanonicalPublicGameView,
        request_id: str,
        declared_facts: DeclaredFacts | None = None,
        partner_eval_obs: PartnerEvalObservationWire | None = None,
        table_mult_obs: TableMultObservationWire | None = None,
    ) -> CanonicalAdviceResult:
        if self._closed:
            raise ModelBackendError("MODEL_CLOSED")
        if self._loaded is None:
            raise ModelBackendError("MODEL_NOT_LOADED")
        started = perf_counter()
        view.validate()

        if self.is_dual_native_s1:
            from .adapter import (
                DanksV5AdapterError,
                declaration_interpretations,
                partner_eval_wire_to_observation,
                prepare_v5_dual_turn,
                reflect_wire_seat_mults_to_cw,
                validate_danks_history_provenance,
            )
            from .onnx_runtime import (
                DEFAULT_S1_FOLLOW_HARD_FUSE_MS,
                DEFAULT_S1_FOLLOW_SOFT_FUSE_MS,
                DEFAULT_S1_FREE_LEAD_HARD_FUSE_MS,
                DEFAULT_S1_FREE_LEAD_SOFT_FUSE_MS,
            )

            replay = validate_danks_history_provenance(view, declared_facts)
            assert declared_facts is not None
            target_declaration = self._resolve_target(
                view,
                declared_facts,
                declaration_interpretations,
            )
            try:
                dual_turn = prepare_v5_dual_turn(view, target_declaration, declared_facts, replay)
            except DanksV5AdapterError as exc:
                if exc.code in ("FOLLOW_TARGET_UNSUPPORTED", "MODEL_INPUT_UNSUPPORTED"):
                    raise ModelBackendError("MODEL_INPUT_UNSUPPORTED") from None
                raise ModelBackendError("MODEL_INPUT_INVALID") from None

            partner_obs = partner_eval_wire_to_observation(partner_eval_obs)
            local_deal_ts = (
                float(partner_eval_obs.local_deal_ts)
                if partner_eval_obs is not None and partner_eval_obs.local_deal_ts is not None
                else None
            )
            seat_double_mults_cw = (
                reflect_wire_seat_mults_to_cw(table_mult_obs.seat_double_mults_wire)
                if table_mult_obs is not None
                else None
            )
            room_tag = str(table_mult_obs.room_tag or "") if table_mult_obs is not None else ""
            hw_profile = getattr(self._loaded, "hardware_profile", None)
            if view.free_lead:
                soft_fuse_ms = float(getattr(hw_profile, "free_lead_soft_fuse_ms", DEFAULT_S1_FREE_LEAD_SOFT_FUSE_MS))
                hard_fuse_ms = float(getattr(hw_profile, "free_lead_hard_fuse_ms", DEFAULT_S1_FREE_LEAD_HARD_FUSE_MS))
            else:
                soft_fuse_ms = float(getattr(hw_profile, "follow_soft_fuse_ms", DEFAULT_S1_FOLLOW_SOFT_FUSE_MS))
                hard_fuse_ms = float(getattr(hw_profile, "follow_hard_fuse_ms", DEFAULT_S1_FOLLOW_HARD_FUSE_MS))
            try:
                decision = self._loaded.decide_turn(
                    my_seat_cw=dual_turn.my_seat_cw,
                    level_label=dual_turn.level_label,
                    hand_labels=dual_turn.hand_labels,
                    public_counts_rel=dual_turn.public_counts_rel,
                    played_rel_4x54=dual_turn.played_rel_4x54,
                    current_kind=dual_turn.current_kind,
                    current_rank=dual_turn.current_rank,
                    current_size=dual_turn.current_size,
                    current_cards=dual_turn.current_cards,
                    last_player_rel=dual_turn.last_player_rel,
                    history_events=dual_turn.history_events,
                    canonical_actions=dual_turn.canonical_actions,
                    first_finisher_rel=dual_turn.first_finisher_rel,
                    partner_obs=partner_obs,
                    local_match_id=view.game_id,
                    local_first_seat_cw=dual_turn.first_seat_cw,
                    local_deal_ts=local_deal_ts,
                    soft_fuse_ms=soft_fuse_ms,
                    hard_fuse_ms=hard_fuse_ms,
                    seat_double_mults_cw=seat_double_mults_cw,
                    room_tag=room_tag,
                )
            except Exception:
                raise ModelBackendError("MODEL_INFERENCE_FAILED") from None

            candidates = self._display_candidates(
                view,
                dual_turn.canonical_actions,
                decision.b05_scores,
                chosen_idx=decision.action_idx,
            )
            s1_meta: dict[str, Any] = {
                "route": str(decision.route or ""),
                "gate_kind": str(decision.gate_kind or "none"),
                "use_shared_model": bool(decision.use_shared_model),
                "partner_reason": str(decision.partner_reason or ""),
                "partner_reconciled": bool(decision.partner_reconciled),
                "search_triggered": bool(decision.search_triggered),
                "search_overridden": bool(decision.search_overridden),
                "soft_fuse_tripped": bool(decision.soft_fuse_tripped),
                "hard_fuse_tripped": bool(decision.hard_fuse_tripped),
                "wave_cap_tripped": bool(decision.wave_cap_tripped),
                "fuse_tripped": bool(decision.soft_fuse_tripped or decision.hard_fuse_tripped),
                "rollouts": max(0, int(decision.rollout_branches)),
                "ort_calls": max(0, int(decision.ort_calls)),
                "m_worlds_4p": max(0, int(getattr(hw_profile, "m_worlds_4p", 6))),
                "decision_backend": str(decision.backend or "cpu"),
                "mult_applied": bool(getattr(decision, "mult_applied", False)),
                "human_pass_cal_applied": bool(getattr(decision, "human_pass_cal_applied", False)),
                "switched_via_3lock_1t": bool(getattr(decision, "switched_via_3lock_1t", False)),
                "v2_engine_tag": str(getattr(decision, "v2_engine_tag", "v2_pure_search") or "v2_pure_search"),
            }
            if decision.fast_table_ok is not None:
                s1_meta["fast_table_ok"] = bool(decision.fast_table_ok)
            if decision.fast_table_fail_code:
                s1_meta["fast_table_fail_code"] = str(decision.fast_table_fail_code)
            result = CanonicalAdviceResult(
                view.session_id,
                view.game_id,
                view.state_version,
                request_id,
                candidates=candidates,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                model_fingerprint=self.bundle.manifest.artifact_sha256,
                score_kind=DANKS_V5_SCORE_KIND,
                metadata=s1_meta,
                provider=self.bundle.manifest.provider,
                model_version=self.bundle.manifest.model_version,
            )
            validate_advice_for_view(view, result, declared_facts=declared_facts)
            return result

        if self.is_dual_shared_blade:
            del table_mult_obs
            from .adapter import (
                DanksV5AdapterError,
                declaration_interpretations,
                partner_eval_wire_to_observation,
                prepare_v5_dual_turn,
                validate_danks_history_provenance,
            )
            from .onnx_runtime import (
                DEFAULT_FOLLOW_HARD_FUSE_MS,
                DEFAULT_FREE_LEAD_HARD_FUSE_MS,
            )

            replay = validate_danks_history_provenance(view, declared_facts)
            assert declared_facts is not None
            target_declaration = self._resolve_target(
                view,
                declared_facts,
                declaration_interpretations,
            )
            try:
                dual_turn = prepare_v5_dual_turn(view, target_declaration, declared_facts, replay)
            except DanksV5AdapterError as exc:
                if exc.code in ("FOLLOW_TARGET_UNSUPPORTED", "MODEL_INPUT_UNSUPPORTED"):
                    raise ModelBackendError("MODEL_INPUT_UNSUPPORTED") from None
                raise ModelBackendError("MODEL_INPUT_INVALID") from None

            partner_obs = partner_eval_wire_to_observation(partner_eval_obs)
            local_deal_ts = (
                float(partner_eval_obs.local_deal_ts)
                if partner_eval_obs is not None and partner_eval_obs.local_deal_ts is not None
                else None
            )
            hw_profile = getattr(self._loaded, "hardware_profile", None)
            hard_fuse_ms = (
                float(getattr(hw_profile, "free_lead_hard_fuse_ms", DEFAULT_FREE_LEAD_HARD_FUSE_MS))
                if view.free_lead
                else float(getattr(hw_profile, "follow_hard_fuse_ms", DEFAULT_FOLLOW_HARD_FUSE_MS))
            )
            try:
                decision = self._loaded.decide_turn(
                    my_seat_cw=dual_turn.my_seat_cw,
                    level_label=dual_turn.level_label,
                    hand_labels=dual_turn.hand_labels,
                    public_counts_rel=dual_turn.public_counts_rel,
                    played_rel_4x54=dual_turn.played_rel_4x54,
                    current_kind=dual_turn.current_kind,
                    current_rank=dual_turn.current_rank,
                    current_size=dual_turn.current_size,
                    current_cards=dual_turn.current_cards,
                    last_player_rel=dual_turn.last_player_rel,
                    history_events=dual_turn.history_events,
                    canonical_actions=dual_turn.canonical_actions,
                    first_finisher_rel=dual_turn.first_finisher_rel,
                    partner_obs=partner_obs,
                    local_match_id=view.game_id,
                    local_first_seat_cw=dual_turn.first_seat_cw,
                    local_deal_ts=local_deal_ts,
                    hard_fuse_ms=hard_fuse_ms,
                )
            except Exception:
                raise ModelBackendError("MODEL_INFERENCE_FAILED") from None

            candidates = self._display_candidates(
                view,
                dual_turn.canonical_actions,
                decision.logits,
                chosen_idx=decision.action_idx,
            )
            decision_meta: dict[str, Any] = {
                "route": str(decision.route or ""),
                "use_shared_model": bool(decision.use_shared_model),
                "partner_reason": str(decision.partner_reason or ""),
                "partner_reconciled": bool(decision.partner_reconciled),
                "blade_triggered": bool(decision.blade_triggered),
                "blade_overridden": bool(decision.blade_overridden),
                "fuse_tripped": bool(decision.fuse_tripped),
                "rollouts": max(0, int(decision.rollouts)),
                "ort_calls": max(0, int(decision.ort_calls)),
                "m_worlds_4p": max(0, int(self._loaded.hardware_profile.m_worlds_4p)),
                "decision_backend": str(decision.backend or ""),
            }
            if decision.blade_name:
                decision_meta["blade_name"] = str(decision.blade_name)
            if decision.fast_table_ok is not None:
                decision_meta["fast_table_ok"] = bool(decision.fast_table_ok)
            if decision.fast_table_fail_code:
                decision_meta["fast_table_fail_code"] = str(decision.fast_table_fail_code)
            decision_meta["belief_used"] = bool(decision.belief_used)
            decision_meta["belief_postgate"] = bool(decision.belief_postgate)
            if bool(getattr(hw_profile, "slow_cpu_adapted", False)):
                decision_meta["slow_cpu_adapted"] = True
            decision_meta["hard_fuse_ms"] = int(round(hard_fuse_ms))
            if decision.belief_used:
                decision_meta["belief_k_1t"] = int(round(float(decision.belief_k_1t)))
                decision_meta["belief_p_1t"] = round(float(decision.belief_p_1t), 4)
            result = CanonicalAdviceResult(
                view.session_id,
                view.game_id,
                view.state_version,
                request_id,
                candidates=candidates,
                elapsed_ms=(perf_counter() - started) * 1000.0,
                model_fingerprint=self.bundle.manifest.artifact_sha256,
                score_kind=DANKS_V5_SCORE_KIND,
                metadata=decision_meta,
                provider=self.bundle.manifest.provider,
                model_version=self.bundle.manifest.model_version,
            )
            validate_advice_for_view(view, result, declared_facts=declared_facts)
            return result

        del partner_eval_obs, table_mult_obs
        from .adapter import (
            DanksV5AdapterError,
            declaration_interpretations,
            prepare_v5_turn,
            validate_danks_history_provenance,
        )

        replay = validate_danks_history_provenance(view, declared_facts)
        assert declared_facts is not None
        target_declaration = self._resolve_target(
            view,
            declared_facts,
            declaration_interpretations,
        )
        try:
            prepared = prepare_v5_turn(view, target_declaration, declared_facts, replay)
        except DanksV5AdapterError as exc:
            if exc.code in ("FOLLOW_TARGET_UNSUPPORTED", "MODEL_INPUT_UNSUPPORTED"):
                raise ModelBackendError("MODEL_INPUT_UNSUPPORTED") from None
            raise ModelBackendError("MODEL_INPUT_INVALID") from None

        try:
            logits, _v_pub = self._loaded.forward(
                prepared.state_vec[None, :],
                prepared.history_mat[None, :, :],
                prepared.action_mat,
            )
        except Exception:
            raise ModelBackendError("MODEL_INFERENCE_FAILED") from None

        candidates = self._display_candidates(view, prepared.canonical_actions, logits)
        single_meta: dict[str, Any] = {
            "route": "single_v50",
            "use_shared_model": False,
            "blade_triggered": False,
            "blade_overridden": False,
            "fuse_tripped": False,
            "rollouts": 0,
            "ort_calls": 1,
            "decision_backend": "cpu",
        }
        result = CanonicalAdviceResult(
            view.session_id,
            view.game_id,
            view.state_version,
            request_id,
            candidates=candidates,
            elapsed_ms=(perf_counter() - started) * 1000.0,
            model_fingerprint=self.bundle.manifest.artifact_sha256,
            score_kind=DANKS_V5_SCORE_KIND,
            metadata=single_meta,
            provider=self.bundle.manifest.provider,
            model_version=self.bundle.manifest.model_version,
        )
        validate_advice_for_view(view, result, declared_facts=declared_facts)
        return result

    def _resolve_target(
        self,
        view: CanonicalPublicGameView,
        declared_facts: DeclaredFacts | None,
        declaration_interpretations: Any,
    ) -> Any:
        fact = (
            declared_facts.current_winning_declaration
            if declared_facts is not None
            else None
        )
        if view.free_lead:
            if fact is not None and fact.status == "known":
                raise DanksV5ProviderError(
                    "MODEL_INPUT_INVALID",
                    "confirmed declaration on a free lead",
                )
            return None
        if fact is not None and fact.status == "known":
            return fact.declaration
        if view.lead_action is None:
            raise ModelBackendError("MODEL_INPUT_INVALID")
        interpretations = declaration_interpretations(
            tuple(view.lead_action.cards),
            view.level,
        )
        if len(interpretations) == 1:
            return interpretations[0]
        if fact is not None and fact.status == "absent":
            raise DanksV5ProviderError(
                "MODEL_INPUT_INVALID",
                "absent declaration on a follow state",
            )
        raise ModelBackendError("MODEL_INPUT_AMBIGUOUS")

    def _display_candidates(
        self,
        view: CanonicalPublicGameView,
        canonical_actions: list[Any],
        logits: Any,
        *,
        chosen_idx: int | None = None,
    ) -> tuple[AdviceCandidate, ...]:
        """Rank canonical actions by policy logit (promoting Blade override to rank 1) and emit top-5."""
        from .adapter import wire_cards_to_labels

        logits_list = logits.tolist()
        if chosen_idx is not None:
            if not (0 <= int(chosen_idx) < len(canonical_actions)):
                raise ModelBackendError("MODEL_OUTPUT_INVALID")
            ranked = sorted(
                enumerate(zip(logits_list, canonical_actions)),
                key=lambda item: (-float(item[1][0]), int(item[1][1].canonical_idx)),
            )
            chosen = int(chosen_idx)
            if ranked and ranked[0][0] == chosen:
                paired = [item for _, item in ranked[:5]]
            else:
                paired = [(logits_list[chosen], canonical_actions[chosen])] + [
                    item for idx, item in ranked if idx != chosen
                ][:4]
        else:
            paired = sorted(
                zip(logits_list, canonical_actions),
                key=lambda item: (-float(item[0]), int(item[1].canonical_idx)),
            )[:5]

        label_codes: dict[str, list[int]] = {}
        for code in view.hand:
            label = wire_cards_to_labels([code])[0]
            label_codes.setdefault(label, []).append(code)
        for codes in label_codes.values():
            codes.sort()

        candidates: list[AdviceCandidate] = []
        for order, (logit, action) in enumerate(paired, 1):
            kind = _KIND_TO_VALIDATOR.get(action.kind)
            if kind is None:
                raise ModelBackendError("MODEL_OUTPUT_INVALID")
            codes: list[int] = []
            taken: set[int] = set()
            for label in action.cards:
                available = [c for c in label_codes.get(label, []) if c not in taken]
                if not available:
                    raise ModelBackendError("MODEL_OUTPUT_INVALID")
                chosen = available[0]
                taken.add(chosen)
                codes.append(chosen)
            candidates.append(
                AdviceCandidate(
                    cards=tuple(sorted(codes)),
                    kind=kind,
                    label=_KIND_LABELS.get(action.kind, action.kind),
                    score=float(logit),
                    score_kind=DANKS_V5_SCORE_KIND,
                    rank=order,
                    metadata={"model_version": self.bundle.manifest.model_version},
                )
            )
        return tuple(candidates)

    def recommend_confirmed(self, decision: Any, request_id: str) -> CanonicalAdviceResult:
        del decision, request_id
        raise ModelBackendError("REQUEST_KIND_UNSUPPORTED")

    def close(self) -> None:
        self._closed = True
        self._loaded = None


class DanksV5Provider(AbstractProviderFactory):
    def validate(self, manifest: ModelManifest) -> None:
        if manifest.provider != DANKS_V5_PROVIDER or manifest.backend != DANKS_V5_BACKEND:
            raise ModelBackendError("BACKEND_UNSUPPORTED")
        if manifest.runtime != DANKS_V5_RUNTIME:
            raise ModelBackendError("RUNTIME_UNSUPPORTED")
        if (
            manifest.input_contract not in PUBLIC_GAME_CONTRACT_ALIASES
            or manifest.output_contract not in ADVICE_CONTRACT_ALIASES
        ):
            raise ModelBackendError("CONTRACT_UNSUPPORTED")
        if manifest.artifact_format != DANKS_V5_ARTIFACT_FORMAT:
            raise ModelBackendError("MODEL_VERSION_UNSUPPORTED")
        if (
            manifest.runtime_contract is not None
            and manifest.runtime_contract not in _ALLOWED_RUNTIME_CONTRACTS
        ):
            raise ModelBackendError("RUNTIME_UNSUPPORTED")
        expected = {
            "rules_version": DANKS_V5_RULES_VERSION,
            "action_version": DANKS_V5_ACTION_VERSION,
            "environment_version": DANKS_V5_ENVIRONMENT_VERSION,
            "encoding_version": DANKS_V5_ENCODING_VERSION,
            "algorithm": DANKS_V5_ALGORITHM,
        }
        if any(getattr(manifest, name) != value for name, value in expected.items()):
            raise ModelBackendError("MODEL_VERSION_UNSUPPORTED")
        if manifest.runtime_contract == DANKS_V5_DUAL_SHARED_BLADE_CONTRACT:
            allowed_archs = {DANKS_V5_ARCHITECTURE, DANKS_V5_DUAL_ARCHITECTURE}
        elif manifest.runtime_contract == DANKS_V5_DUAL_NATIVE_S1_CONTRACT:
            allowed_archs = {DANKS_V5_DUAL_NATIVE_S1_ARCHITECTURE}
        else:
            allowed_archs = {DANKS_V5_ARCHITECTURE}
        if manifest.architecture not in allowed_archs:
            raise ModelBackendError("MODEL_VERSION_UNSUPPORTED")
        validate_danks_v5_claims(manifest)

    def validate_discovery(self, manifest: ModelManifest) -> None:
        if manifest.provider != DANKS_V5_PROVIDER or manifest.backend != DANKS_V5_BACKEND:
            raise ModelBackendError("BACKEND_UNSUPPORTED")
        if manifest.runtime != DANKS_V5_RUNTIME:
            raise ModelBackendError("RUNTIME_UNSUPPORTED")
        if manifest.artifact_format != DANKS_V5_ARTIFACT_FORMAT:
            raise ModelBackendError("MODEL_VERSION_UNSUPPORTED")
        if (
            manifest.input_contract not in PUBLIC_GAME_CONTRACT_ALIASES
            or manifest.output_contract not in ADVICE_CONTRACT_ALIASES
        ):
            raise ModelBackendError("CONTRACT_UNSUPPORTED")
        if (
            manifest.runtime_contract is not None
            and manifest.runtime_contract not in _ALLOWED_RUNTIME_CONTRACTS
        ):
            raise ModelBackendError("RUNTIME_UNSUPPORTED")
        validate_danks_v5_claims(manifest)

    def create_observation_adapter(self) -> Any:
        return None

    def create_runtime(self, bundle: ModelBundle, *, requested_device: str = "auto") -> Any:
        del bundle, requested_device
        return None

    def create(self, bundle: ModelBundle, *, requested_device: str = "auto") -> DanksV5Advisor:
        self.validate(bundle.manifest)
        return DanksV5Advisor(bundle, requested_device=requested_device)


def build_bundle(
    onnx_path: str | Path,
    bundle_root: str | Path,
    *,
    expected_sha256: str,
    model_id: str,
    model_version: str = DANKS_V5_ENCODING_VERSION,
    training_version: str = "v50-unknown",
    artifact_name: str | None = None,
) -> ModelBundle:
    """Materialize a Schema v2 catalog bundle for a strictly verified DanKS v5 ONNX model.

    Requires zero PyTorch: validates size, SHA-256, ONNX 14-field metadata contract, I/O
    shapes, and N=1/N=2 probe forwards before writing ``weights/<name>.onnx``,
    ``manifest.json``, and ``SHA256SUMS``.
    """
    source = Path(onnx_path)
    if source.is_symlink() or is_reparse_point(source):
        raise ModelBackendError("MODEL_SOURCE_INVALID")
    if not source.is_file():
        raise ModelBackendError("ARTIFACT_MISSING")
    if source.suffix.lower() != ".onnx":
        raise ModelBackendError("MODEL_SOURCE_INVALID")

    from .onnx_runtime import DanksV5LoaderError, MAX_ONNX_V5_MODEL_BYTES, load_onnx_v5_model

    try:
        source_size = source.stat().st_size
    except OSError:
        raise ModelBackendError("ARTIFACT_MISSING") from None
    if source_size <= 0 or source_size > MAX_ONNX_V5_MODEL_BYTES:
        raise ModelBackendError("MODEL_LOAD_FAILED")

    digest = sha256_file(source)
    if digest != expected_sha256:
        raise ModelBackendError("ARTIFACT_HASH_MISMATCH")

    try:
        load_onnx_v5_model(source, expected_sha256=digest)
    except DanksV5LoaderError as exc:
        raise ModelBackendError(_map_loader_error(exc.code)) from None

    target_artifact_name = artifact_name or source.name
    if not target_artifact_name.endswith(".onnx") or "/" in target_artifact_name or "\\" in target_artifact_name:
        raise ModelBackendError("ARTIFACT_PATH_INVALID")

    root = Path(bundle_root)
    artifact_dir = root / "weights"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_rel = f"weights/{target_artifact_name}"
    artifact = artifact_dir / target_artifact_name
    if not artifact.exists() or sha256_file(artifact) != digest:
        shutil.copyfile(source, artifact)

    manifest = ModelManifest.from_dict(
        {
            "schema_version": 2,
            "model_id": model_id,
            "backend": DANKS_V5_BACKEND,
            "provider": DANKS_V5_PROVIDER,
            "artifact": artifact_rel,
            "artifact_format": DANKS_V5_ARTIFACT_FORMAT,
            "artifact_sha256": digest,
            "artifact_bytes": source_size,
            "input_contract": DANKS_V5_INPUT_CONTRACT,
            "output_contract": ADVICE_CONTRACT,
            "runtime_contract": DANKS_V5_FACTS_CONTRACT,
            "model_version": model_version,
            "training_version": training_version,
            "rules_version": DANKS_V5_RULES_VERSION,
            "action_version": DANKS_V5_ACTION_VERSION,
            "environment_version": DANKS_V5_ENVIRONMENT_VERSION,
            "encoding_version": DANKS_V5_ENCODING_VERSION,
            "algorithm": DANKS_V5_ALGORITHM,
            "architecture": DANKS_V5_ARCHITECTURE,
            "runtime": DANKS_V5_RUNTIME,
            "classification": "experimental",
            "readiness": dict(DANKS_V5_EXPECTED_READINESS),
            "capabilities": {
                "recommend": True,
                "top_n": True,
                "complete_action": False,
                "next_token_policy": False,
                "confirmed_decision": False,
                "beam_search": False,
                "belief": True,
                "search": False,
                "public_plus_self": True,
            },
        }
    )
    DanksV5Provider().validate(manifest)
    (root / "SHA256SUMS").write_text(f"{digest} *{artifact_rel}\n", encoding="utf-8")
    (root / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    bundle = ModelBundle(manifest, root)
    bundle.verify()
    return bundle


def build_dual_shared_blade_bundle(
    shared_onnx_path: str | Path,
    enemy_onnx_path: str | Path,
    bundle_root: str | Path,
    *,
    expected_shared_sha256: str,
    expected_enemy_sha256: str,
    model_id: str = "danks-v5-p3-2-dual-shared-blade",
    model_version: str = "danks_v5_schema_v3-p3-2-dual-shared-blade",
    training_version: str = "v50-dual-shared-p3-2-r2-blade",
    shared_artifact_name: str = "M20_R2_best_batched.onnx",
    enemy_artifact_name: str = "u0080_batched.onnx",
) -> ModelBundle:
    """Materialize a Schema v2 catalog bundle for P3-2 dual-shared + Blade ONNX models."""
    shared_src = Path(shared_onnx_path)
    enemy_src = Path(enemy_onnx_path)
    for src in (shared_src, enemy_src):
        if src.is_symlink() or is_reparse_point(src):
            raise ModelBackendError("MODEL_SOURCE_INVALID")
        if not src.is_file():
            raise ModelBackendError("ARTIFACT_MISSING")
        if src.suffix.lower() != ".onnx":
            raise ModelBackendError("MODEL_SOURCE_INVALID")

    for name in (shared_artifact_name, enemy_artifact_name):
        if not name.endswith(".onnx") or "/" in name or "\\" in name:
            raise ModelBackendError("ARTIFACT_PATH_INVALID")
    if enemy_artifact_name != "u0080_batched.onnx":
        raise ModelBackendError("ARTIFACT_PATH_INVALID")

    from .onnx_runtime import (
        DanksV5LoaderError,
        MAX_ONNX_V5_MODEL_BYTES,
        load_onnx_v5_dual_shared_blade_model,
    )

    try:
        shared_size = shared_src.stat().st_size
        enemy_size = enemy_src.stat().st_size
    except OSError:
        raise ModelBackendError("ARTIFACT_MISSING") from None
    if (
        shared_size <= 0
        or shared_size > MAX_ONNX_V5_MODEL_BYTES
        or enemy_size <= 0
        or enemy_size > MAX_ONNX_V5_MODEL_BYTES
    ):
        raise ModelBackendError("MODEL_LOAD_FAILED")

    shared_digest = sha256_file(shared_src)
    enemy_digest = sha256_file(enemy_src)
    if shared_digest != expected_shared_sha256 or enemy_digest != expected_enemy_sha256:
        raise ModelBackendError("ARTIFACT_HASH_MISMATCH")

    try:
        load_onnx_v5_dual_shared_blade_model(
            shared_src,
            enemy_src,
            expected_shared_sha256=shared_digest,
            expected_enemy_sha256=enemy_digest,
            requested_device="cpu",
            load_native=False,
        )
    except DanksV5LoaderError as exc:
        raise ModelBackendError(_map_loader_error(exc.code)) from None

    root = Path(bundle_root)
    artifact_dir = root / "weights"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    shared_rel = f"weights/{shared_artifact_name}"
    enemy_rel = f"weights/{enemy_artifact_name}"
    shared_dst = artifact_dir / shared_artifact_name
    enemy_dst = artifact_dir / enemy_artifact_name
    if not shared_dst.exists() or sha256_file(shared_dst) != shared_digest:
        shutil.copyfile(shared_src, shared_dst)
    if not enemy_dst.exists() or sha256_file(enemy_dst) != enemy_digest:
        shutil.copyfile(enemy_src, enemy_dst)

    manifest = ModelManifest.from_dict(
        {
            "schema_version": 2,
            "model_id": model_id,
            "backend": DANKS_V5_BACKEND,
            "provider": DANKS_V5_PROVIDER,
            "artifact": shared_rel,
            "artifact_format": DANKS_V5_ARTIFACT_FORMAT,
            "artifact_sha256": shared_digest,
            "artifact_bytes": shared_size,
            "input_contract": DANKS_V5_INPUT_CONTRACT,
            "output_contract": ADVICE_CONTRACT,
            "runtime_contract": DANKS_V5_DUAL_SHARED_BLADE_CONTRACT,
            "model_version": model_version,
            "training_version": training_version,
            "rules_version": DANKS_V5_RULES_VERSION,
            "action_version": DANKS_V5_ACTION_VERSION,
            "environment_version": DANKS_V5_ENVIRONMENT_VERSION,
            "encoding_version": DANKS_V5_ENCODING_VERSION,
            "algorithm": DANKS_V5_ALGORITHM,
            "architecture": DANKS_V5_DUAL_ARCHITECTURE,
            "runtime": DANKS_V5_RUNTIME,
            "classification": "experimental",
            "readiness": dict(DANKS_V5_EXPECTED_READINESS),
            "capabilities": {
                "recommend": True,
                "top_n": True,
                "complete_action": False,
                "next_token_policy": False,
                "confirmed_decision": False,
                "beam_search": False,
                "belief": True,
                "search": True,
                "public_plus_self": True,
            },
        }
    )
    DanksV5Provider().validate(manifest)
    (root / "SHA256SUMS").write_text(
        f"{shared_digest} *{shared_rel}\n{enemy_digest} *{enemy_rel}\n",
        encoding="utf-8",
    )
    (root / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    bundle = ModelBundle(manifest, root)
    bundle.verify()
    _resolve_dual_companion_artifact(bundle)
    return bundle


def build_dual_native_s1_bundle(
    merged_onnx_path: str | Path,
    bundle_root: str | Path,
    *,
    expected_sha256: str,
    model_id: str = "danks-v5-hq1-b05-s1-20261225",
    model_version: str = "danks_v5_dual_native_v2-hq1-b05-s1-20261225",
    training_version: str = "v5-hq1-b05-s1-merged-fp32",
    artifact_name: str = "hq1_b05_merged_fp32.onnx",
) -> ModelBundle:
    """Materialize a Schema v2 catalog bundle for single-graph merged ``HQ1 + B05 + S1`` ONNX."""
    source = Path(merged_onnx_path)
    if source.is_symlink() or is_reparse_point(source):
        raise ModelBackendError("MODEL_SOURCE_INVALID")
    if not source.is_file():
        raise ModelBackendError("ARTIFACT_MISSING")
    if source.suffix.lower() != ".onnx":
        raise ModelBackendError("MODEL_SOURCE_INVALID")
    if not artifact_name.endswith(".onnx") or "/" in artifact_name or "\\" in artifact_name:
        raise ModelBackendError("ARTIFACT_PATH_INVALID")

    from .onnx_runtime import (
        DanksV5LoaderError,
        MAX_ONNX_V5_MODEL_BYTES,
        load_onnx_v5_dual_native_s1_model,
    )

    try:
        source_size = source.stat().st_size
    except OSError:
        raise ModelBackendError("ARTIFACT_MISSING") from None
    if source_size <= 0 or source_size > MAX_ONNX_V5_MODEL_BYTES:
        raise ModelBackendError("MODEL_LOAD_FAILED")

    digest = sha256_file(source)
    if digest != expected_sha256:
        raise ModelBackendError("ARTIFACT_HASH_MISMATCH")

    try:
        load_onnx_v5_dual_native_s1_model(
            source,
            expected_sha256=digest,
            requested_device="cpu",
            load_native=False,
            run_hw_bench=False,
        )
    except DanksV5LoaderError as exc:
        raise ModelBackendError(_map_loader_error(exc.code)) from None

    root = Path(bundle_root)
    artifact_dir = root / "weights"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_rel = f"weights/{artifact_name}"
    artifact = artifact_dir / artifact_name
    if not artifact.exists() or sha256_file(artifact) != digest:
        shutil.copyfile(source, artifact)

    manifest = ModelManifest.from_dict(
        {
            "schema_version": 2,
            "model_id": model_id,
            "backend": DANKS_V5_BACKEND,
            "provider": DANKS_V5_PROVIDER,
            "artifact": artifact_rel,
            "artifact_format": DANKS_V5_ARTIFACT_FORMAT,
            "artifact_sha256": digest,
            "artifact_bytes": source_size,
            "input_contract": DANKS_V5_INPUT_CONTRACT,
            "output_contract": ADVICE_CONTRACT,
            "runtime_contract": DANKS_V5_DUAL_NATIVE_S1_CONTRACT,
            "model_version": model_version,
            "training_version": training_version,
            "rules_version": DANKS_V5_RULES_VERSION,
            "action_version": DANKS_V5_ACTION_VERSION,
            "environment_version": DANKS_V5_ENVIRONMENT_VERSION,
            "encoding_version": DANKS_V5_ENCODING_VERSION,
            "algorithm": DANKS_V5_ALGORITHM,
            "architecture": DANKS_V5_DUAL_NATIVE_S1_ARCHITECTURE,
            "runtime": DANKS_V5_RUNTIME,
            "classification": "experimental",
            "readiness": dict(DANKS_V5_EXPECTED_READINESS),
            "capabilities": {
                "recommend": True,
                "top_n": True,
                "complete_action": False,
                "next_token_policy": False,
                "confirmed_decision": False,
                "beam_search": False,
                "belief": True,
                "search": True,
                "public_plus_self": True,
            },
        }
    )
    DanksV5Provider().validate(manifest)
    (root / "SHA256SUMS").write_text(f"{digest} *{artifact_rel}\n", encoding="utf-8")
    (root / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    bundle = ModelBundle(manifest, root)
    bundle.verify()
    return bundle


__all__ = [
    "DANKS_V5_ACTION_VERSION",
    "DANKS_V5_ALGORITHM",
    "DANKS_V5_ALLOWED_CLASSIFICATIONS",
    "DANKS_V5_ARCHITECTURE",
    "DANKS_V5_ARTIFACT_FORMAT",
    "DANKS_V5_BACKEND",
    "DANKS_V5_DUAL_ARCHITECTURE",
    "DANKS_V5_DUAL_NATIVE_S1_ARCHITECTURE",
    "DANKS_V5_DUAL_NATIVE_S1_CONTRACT",
    "DANKS_V5_DUAL_SHARED_BLADE_CONTRACT",
    "DANKS_V5_DUAL_SHARED_COMPANION_REL",
    "DANKS_V5_ENCODING_VERSION",
    "DANKS_V5_ENVIRONMENT_VERSION",
    "DANKS_V5_EXPECTED_READINESS",
    "DANKS_V5_FACTS_CONTRACT",
    "DANKS_V5_INPUT_CONTRACT",
    "DANKS_V5_PROVIDER",
    "DANKS_V5_RULES_VERSION",
    "DANKS_V5_RUNTIME",
    "DANKS_V5_RUNTIME_CONTRACT",
    "DANKS_V5_SCORE_KIND",
    "DanksV5Advisor",
    "DanksV5Provider",
    "DanksV5ProviderError",
    "build_bundle",
    "build_dual_native_s1_bundle",
    "build_dual_shared_blade_bundle",
    "validate_danks_v5_claims",
]
