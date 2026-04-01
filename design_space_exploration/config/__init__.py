"""Structured configuration assembly for DSE runtimes and agentic flow."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict

from .agentic_flow_config import AGENTIC_FLOW_CONFIG
from .blackbox_config import BLACKBOX_DSE_CONFIG
from .design_space import OVERALL_DESIGN_SPACE
from .evaluation_config import EVALUATION_CONFIG
from .optuna_config import OPTUNA_DSE_CONFIG


def build_dse_config() -> Dict[str, Any]:
    """Return a fresh mutable DSE configuration assembled from split config modules."""
    return {
        "overall_design_space": deepcopy(OVERALL_DESIGN_SPACE),
        **deepcopy(BLACKBOX_DSE_CONFIG),
        **deepcopy(EVALUATION_CONFIG),
        "optuna_config": deepcopy(OPTUNA_DSE_CONFIG),
        "agentic_flow": deepcopy(AGENTIC_FLOW_CONFIG),
    }


__all__ = [
    "AGENTIC_FLOW_CONFIG",
    "BLACKBOX_DSE_CONFIG",
    "EVALUATION_CONFIG",
    "OPTUNA_DSE_CONFIG",
    "OVERALL_DESIGN_SPACE",
    "build_dse_config",
]
