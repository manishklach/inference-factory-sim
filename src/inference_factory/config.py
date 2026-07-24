from __future__ import annotations

import tomllib
from dataclasses import fields
from pathlib import Path
from typing import Any, TypeVar

from .models import OptimizationConfig, SimulationConfig, WorkloadConfig


T = TypeVar("T")


def _known_values(cls: type[T], values: dict[str, Any]) -> dict[str, Any]:
    valid = {item.name for item in fields(cls)}
    unknown = set(values) - valid
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {', '.join(sorted(unknown))}")
    return values


def load_config(path: str | Path) -> SimulationConfig:
    with Path(path).open("rb") as handle:
        raw = tomllib.load(handle)
    workload = WorkloadConfig(**_known_values(WorkloadConfig, raw.pop("workload", {})))
    optimizations = OptimizationConfig(
        **_known_values(OptimizationConfig, raw.pop("optimizations", {}))
    )
    config = SimulationConfig(
        workload=workload,
        optimizations=optimizations,
        **_known_values(SimulationConfig, raw),
    )
    config.validate()
    return config

