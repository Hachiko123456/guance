"""DanKS v4 (v45) pure-ONNX provider package.

Top-level imports remain lightweight (no numpy, torch, onnx, or onnxruntime).
"""
from __future__ import annotations

from .provider import (
    DANKS_V4_ACTION_VERSION,
    DANKS_V4_ALGORITHM,
    DANKS_V4_ARCHITECTURE,
    DANKS_V4_ARTIFACT_FORMAT,
    DANKS_V4_BACKEND,
    DANKS_V4_ENCODING_VERSION,
    DANKS_V4_ENVIRONMENT_VERSION,
    DANKS_V4_FACTS_CONTRACT,
    DANKS_V4_INPUT_CONTRACT,
    DANKS_V4_PROVIDER,
    DANKS_V4_RULES_VERSION,
    DANKS_V4_RUNTIME,
    DANKS_V4_RUNTIME_CONTRACT,
    DANKS_V4_SCORE_KIND,
    DanksV4Advisor,
    DanksV4Provider,
    DanksV4ProviderError,
    build_bundle,
    validate_danks_v4_claims,
)

__all__ = [
    "DANKS_V4_ACTION_VERSION",
    "DANKS_V4_ALGORITHM",
    "DANKS_V4_ARCHITECTURE",
    "DANKS_V4_ARTIFACT_FORMAT",
    "DANKS_V4_BACKEND",
    "DANKS_V4_ENCODING_VERSION",
    "DANKS_V4_ENVIRONMENT_VERSION",
    "DANKS_V4_FACTS_CONTRACT",
    "DANKS_V4_INPUT_CONTRACT",
    "DANKS_V4_PROVIDER",
    "DANKS_V4_RULES_VERSION",
    "DANKS_V4_RUNTIME",
    "DANKS_V4_RUNTIME_CONTRACT",
    "DANKS_V4_SCORE_KIND",
    "DanksV4Advisor",
    "DanksV4Provider",
    "DanksV4ProviderError",
    "build_bundle",
    "validate_danks_v4_claims",
]
