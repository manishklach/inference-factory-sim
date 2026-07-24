"""Inference Factory: trace-driven inference economics simulation."""

from .models import OptimizationConfig, SimulationConfig, WorkloadConfig
from .simulator import ComparisonResult, SimulationResult, compare, simulate

__all__ = [
    "ComparisonResult",
    "OptimizationConfig",
    "SimulationConfig",
    "SimulationResult",
    "WorkloadConfig",
    "compare",
    "simulate",
]

__version__ = "0.1.0"

