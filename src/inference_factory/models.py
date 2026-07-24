from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class WorkloadConfig:
    requests: int = 20_000
    arrival_rate_rps: float = 100.0
    mean_prompt_tokens: int = 8_000
    mean_output_tokens: int = 900
    shared_prefix_fraction: float = 0.65
    mean_shared_prefix_tokens: int = 6_000
    hot_prefixes: int = 128
    user_stream_tps: float = 32.0
    seed: int = 7

    def validate(self) -> None:
        if self.requests <= 0:
            raise ValueError("requests must be positive")
        if self.arrival_rate_rps <= 0 or self.user_stream_tps <= 0:
            raise ValueError("arrival_rate_rps and user_stream_tps must be positive")
        if not 0 <= self.shared_prefix_fraction <= 1:
            raise ValueError("shared_prefix_fraction must be between 0 and 1")
        if min(self.mean_prompt_tokens, self.mean_output_tokens) <= 0:
            raise ValueError("mean token counts must be positive")


@dataclass(slots=True)
class OptimizationConfig:
    continuous_batching: bool = True
    prefill_decode_disaggregation: bool = True
    tiered_kv_cache: bool = True
    speculative_decoding: bool = True
    workload_aware_speculation: bool = True
    expert_replication: bool = True
    communication_overlap: bool = True
    low_precision: bool = True
    fused_kernels: bool = True

    draft_tokens: int = 3
    redundant_experts: int = 32
    low_precision_gain: float = 1.45
    fused_kernel_gain: float = 1.15
    overlap_gain: float = 1.12


@dataclass(slots=True)
class SimulationConfig:
    name: str = "factory"
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    optimizations: OptimizationConfig = field(default_factory=OptimizationConfig)

    prefill_gpus: int = 32
    decode_gpus: int = 320
    gpu_capex_usd: float = 20_000.0
    gpu_power_kw: float = 0.7
    electricity_usd_per_kwh: float = 0.08
    useful_life_years: float = 5.0
    target_utilization: float = 0.90

    base_prefill_tps_per_gpu: float = 4_000.0
    base_decode_tps_per_gpu: float = 700.0
    saturation_sequences_per_gpu: int = 48

    routed_experts: int = 256
    experts_per_token: int = 8

    kv_bytes_per_token: int = 576
    # Prefix-cache budgets, not the total physical capacity of each tier.
    hbm_cache_gib: float = 0.25
    dram_cache_gib: float = 1.0
    nvme_cache_gib: float = 64.0
    hbm_bandwidth_gib_s: float = 2_000.0
    dram_bandwidth_gib_s: float = 80.0
    nvme_bandwidth_gib_s: float = 12.0

    cache_hit_input_usd_per_million: float = 0.0028
    cache_miss_input_usd_per_million: float = 0.14
    output_usd_per_million: float = 0.28

    def validate(self) -> None:
        self.workload.validate()
        if min(self.prefill_gpus, self.decode_gpus) <= 0:
            raise ValueError("GPU pool sizes must be positive")
        if not 0 < self.target_utilization <= 1:
            raise ValueError("target_utilization must be in (0, 1]")
        if self.routed_experts < self.experts_per_token:
            raise ValueError("routed_experts must be >= experts_per_token")
        if min(
            self.base_prefill_tps_per_gpu,
            self.base_decode_tps_per_gpu,
            self.gpu_capex_usd,
            self.useful_life_years,
        ) <= 0:
            raise ValueError("throughput and economic inputs must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
