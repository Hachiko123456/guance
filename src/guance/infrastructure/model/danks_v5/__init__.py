"""DanKS v5 (v50) pure-ONNX provider package.

Top-level imports remain lightweight (no numpy, torch, onnx, or onnxruntime).
"""
from __future__ import annotations

from .provider import (
    DANKS_V5_ACTION_VERSION,
    DANKS_V5_ALGORITHM,
    DANKS_V5_ARCHITECTURE,
    DANKS_V5_ARTIFACT_FORMAT,
    DANKS_V5_BACKEND,
    DANKS_V5_DUAL_ARCHITECTURE,
    DANKS_V5_DUAL_SHARED_BLADE_CONTRACT,
    DANKS_V5_DUAL_SHARED_COMPANION_REL,
    DANKS_V5_ENCODING_VERSION,
    DANKS_V5_ENVIRONMENT_VERSION,
    DANKS_V5_FACTS_CONTRACT,
    DANKS_V5_INPUT_CONTRACT,
    DANKS_V5_PROVIDER,
    DANKS_V5_RULES_VERSION,
    DANKS_V5_RUNTIME,
    DANKS_V5_RUNTIME_CONTRACT,
    DANKS_V5_SCORE_KIND,
    DanksV5Advisor,
    DanksV5Provider,
    DanksV5ProviderError,
    build_bundle,
    build_dual_shared_blade_bundle,
    validate_danks_v5_claims,
)

__all__ = [
    "DANKS_V5_ACTION_VERSION",
    "DANKS_V5_ALGORITHM",
    "DANKS_V5_ARCHITECTURE",
    "DANKS_V5_ARTIFACT_FORMAT",
    "DANKS_V5_BACKEND",
    "DANKS_V5_DUAL_ARCHITECTURE",
    "DANKS_V5_DUAL_SHARED_BLADE_CONTRACT",
    "DANKS_V5_DUAL_SHARED_COMPANION_REL",
    "DANKS_V5_ENCODING_VERSION",
    "DANKS_V5_ENVIRONMENT_VERSION",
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
    "build_dual_shared_blade_bundle",
    "validate_danks_v5_claims",
]
