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
    validate_advice_for_view,
)
from ..errors import ModelBackendError
from ..factory import AbstractProviderFactory
from ..manifest import ModelBundle, ModelManifest, sha256_file
from ..selection import is_reparse_point

# Heavy imports (numpy / onnxruntime via onnx_runtime / adapter) MUST stay method-local:
# default_registry() must never eagerly import an optional runtime (architecture guard).

DANKS_V5_PROVIDER = "danks_v5"
DANKS_V5_BACKEND = "onnx"
DANKS_V5_RUNTIME = "onnx"
DANKS_V5_ARTIFACT_FORMAT = "onnx"
DANKS_V5_RUNTIME_CONTRACT = "danks.v5.onnx.cpu.v1"
DANKS_V5_FACTS_CONTRACT = "danks.declared-facts.v1"
DANKS_V5_INPUT_CONTRACT = PUBLIC_GAME_CONTRACT
DANKS_V5_SCORE_KIND = "danks_v5_policy_logit"
DANKS_V5_RULES_VERSION = "danks.gd-rules.c618f537.v1"
DANKS_V5_ACTION_VERSION = "danks_v5.action.v1"
DANKS_V5_ENVIRONMENT_VERSION = "danks_v5.environment.v1"
DANKS_V5_ENCODING_VERSION = "danks_v5_schema_v3"
DANKS_V5_ALGORITHM = "danks-v5-full-action-set"
DANKS_V5_ARCHITECTURE = "DanKSv5Net-v50"
DANKS_V5_ALLOWED_CLASSIFICATIONS = frozenset({"experimental", "evaluation_only"})
DANKS_V5_EXPECTED_READINESS = {
    "experimental": True,
    "production_ready": False,
    "strength_claim": False,
}
_ALLOWED_RUNTIME_CONTRACTS = frozenset({
    DANKS_V5_RUNTIME_CONTRACT,
    DANKS_V5_FACTS_CONTRACT,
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


def _reject_bundle_artifact_reparse(bundle: ModelBundle) -> None:
    """Reject symlinks/Windows reparse points on bundle root or any relative artifact segment."""
    root = bundle.root
    if root.is_symlink() or is_reparse_point(root):
        raise ModelBackendError("ARTIFACT_PATH_INVALID")
    current = root
    for part in PurePosixPath(bundle.manifest.artifact).parts:
        current = current / part
        if current.is_symlink() or is_reparse_point(current):
            raise ModelBackendError("ARTIFACT_PATH_INVALID")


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
    """Real-weight ONNX advisor for DanKS v5 (v50); loaded inside the worker process."""

    supports_declared_facts = True

    def __init__(self, bundle: ModelBundle, *, requested_device: str = "auto") -> None:
        self.bundle = bundle
        self._requested_device = requested_device
        self._loaded: Any = None
        self._closed = False

    def load(self) -> ModelMetadata:
        if self._closed:
            raise ModelBackendError("MODEL_CLOSED")
        manifest = self.bundle.manifest
        _reject_bundle_artifact_reparse(self.bundle)
        self.bundle.verify()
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
            _reject_bundle_artifact_reparse(self.bundle)
            self.bundle.verify()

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
    ) -> CanonicalAdviceResult:
        if self._closed:
            raise ModelBackendError("MODEL_CLOSED")
        if self._loaded is None:
            raise ModelBackendError("MODEL_NOT_LOADED")
        started = perf_counter()
        view.validate()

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
        result = CanonicalAdviceResult(
            view.session_id,
            view.game_id,
            view.state_version,
            request_id,
            candidates=candidates,
            elapsed_ms=(perf_counter() - started) * 1000.0,
            model_fingerprint=self.bundle.manifest.artifact_sha256,
            score_kind=DANKS_V5_SCORE_KIND,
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
    ) -> tuple[AdviceCandidate, ...]:
        """Rank all canonical actions by policy logit and emit top-5 entity-card candidates."""
        from .adapter import wire_cards_to_labels

        paired = sorted(
            zip(logits.tolist(), canonical_actions),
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
            "architecture": DANKS_V5_ARCHITECTURE,
        }
        if any(getattr(manifest, name) != value for name, value in expected.items()):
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


__all__ = [
    "DANKS_V5_ACTION_VERSION",
    "DANKS_V5_ALGORITHM",
    "DANKS_V5_ALLOWED_CLASSIFICATIONS",
    "DANKS_V5_ARCHITECTURE",
    "DANKS_V5_ARTIFACT_FORMAT",
    "DANKS_V5_BACKEND",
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
    "validate_danks_v5_claims",
]
