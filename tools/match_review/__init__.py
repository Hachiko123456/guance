"""Guance / DanKS standalone match review, dual-LLM cross-validation, and tuning backlog CLI.

Strictly read-only against Guance local_data (replays & guance.db). Never modifies live
inference, autoplay, or model weights, and never exports private/hidden opponent or synced
teammate hands.
"""
from __future__ import annotations

from .models import (
    DIMENSIONS,
    MATERIAL_VERSION,
    QUADRANTS,
    RULES_VERSION,
    SCHEMA_VERSION,
    TAXONOMY_VERSION,
    TOOL_VERSION,
)

__all__ = [
    "DIMENSIONS",
    "MATERIAL_VERSION",
    "QUADRANTS",
    "RULES_VERSION",
    "SCHEMA_VERSION",
    "TAXONOMY_VERSION",
    "TOOL_VERSION",
]
