from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Any

from .cache import TieredKVCache
from .models import OptimizationConfig, SimulationConfig
from .moe import estimate_expert_balance
from .workload import Request, generate_trace


SECONDS_PER_YEAR = 365.25 * 24 * 60 * 60
GIB = 1024**3


@dataclass(frozen=True, slots=True)
class SimulationResult:
    scenario: str
    requests: int
    duration_s: float
    input_tokens: int
    output_tokens: int
    cache_hit_tokens: int
    cache_hit_rate: float
    cache_hits_by_tier: dict[str, int]
    cache_restore_seconds: float
    average_concurrency: float
    batch_efficiency: float
    speculation_tokens_per_pass: float
    expert_efficiency: float
    expert_imbalance_ratio: float
    effective_prefill_tps_per_gpu: float
    effective_decode_tps_per_gpu: float
    prefill_gpu_seconds: float
    decode_gpu_seconds: float
    required_gpu_seconds: float
    fleet_capacity_gpu_seconds: float
    fleet_utilization: float
    revenue_usd: float
    capex_depreciation_usd: float
    energy_usd: float
    gross_profit_usd: float
    gross_margin: float
    annualized_revenue_per_gpu_usd: float
    payback_months: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    baseline: SimulationResult
    factory: SimulationResult
    decode_throughput_gain: float
    gpu_seconds_reduction: float
    margin_point_gain: float
    payback_month_reduction: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _make_cache(config: SimulationConfig) -> TieredKVCache:
    return TieredKVCache(
        capacities_bytes={
            "hbm": int(config.hbm_cache_gib * GIB),
            "dram": int(config.dram_cache_gib * GIB),
            "nvme": int(config.nvme_cache_gib * GIB),
        },
        bandwidth_bytes_s={
            "hbm": config.hbm_bandwidth_gib_s * GIB,
            "dram": config.dram_bandwidth_gib_s * GIB,
            "nvme": config.nvme_bandwidth_gib_s * GIB,
        },
    )


def _cache_trace(
    config: SimulationConfig, trace: list[Request]
) -> tuple[int, dict[str, int], float]:
    if not config.optimizations.tiered_kv_cache:
        return 0, {"hbm": 0, "dram": 0, "nvme": 0}, 0.0
    cache = _make_cache(config)
    hit_tokens = 0
    hits = {"hbm": 0, "dram": 0, "nvme": 0}
    restore_seconds = 0.0
    for request in trace:
        lookup = cache.lookup(request.prefix_key)
        reusable = min(request.prefix_tokens, lookup.tokens)
        if reusable:
            hit_tokens += reusable
            hits[lookup.tier or "nvme"] += reusable
            restore_seconds += lookup.restore_seconds
        cache.put(request.prefix_key, request.prefix_tokens, config.kv_bytes_per_token)
    return hit_tokens, hits, restore_seconds


def _speculation_gain(config: SimulationConfig, trace: list[Request]) -> float:
    options = config.optimizations
    if not options.speculative_decoding or options.draft_tokens <= 0:
        return 1.0
    total_tokens = sum(request.output_tokens for request in trace)
    weighted_pass_tokens = 0.0
    for request in trace:
        probability = request.predictability
        if not options.workload_aware_speculation:
            probability = min(probability, 0.68)
        expected = 1.0 + sum(probability**position for position in range(1, options.draft_tokens + 1))
        weighted_pass_tokens += request.output_tokens * expected
    theoretical_gain = weighted_pass_tokens / total_tokens if total_tokens else 1.0
    # Verification, draft-head, and batch-divergence overhead prevent production
    # systems from realizing the full accepted-token ratio as wall-clock speedup.
    return 1.0 + 0.60 * (theoretical_gain - 1.0)


def _batch_efficiency(config: SimulationConfig, trace: list[Request]) -> tuple[float, float]:
    mean_output = fmean(request.output_tokens for request in trace)
    concurrency = config.workload.arrival_rate_rps * mean_output / config.workload.user_stream_tps
    saturation = config.decode_gpus * config.saturation_sequences_per_gpu
    raw_fill = min(1.0, concurrency / saturation)
    if config.optimizations.continuous_batching:
        efficiency = 0.55 + 0.45 * math.sqrt(raw_fill)
    else:
        efficiency = 0.22 + 0.43 * raw_fill
    return concurrency, min(efficiency, 1.0)


def simulate(config: SimulationConfig, trace: list[Request] | None = None) -> SimulationResult:
    config.validate()
    trace = trace or generate_trace(config.workload)
    if not trace:
        raise ValueError("trace cannot be empty")

    input_tokens = sum(request.prompt_tokens for request in trace)
    output_tokens = sum(request.output_tokens for request in trace)
    duration = max(trace[-1].arrival_s - trace[0].arrival_s, 1.0)
    hit_tokens, hits_by_tier, restore_seconds = _cache_trace(config, trace)
    computed_input_tokens = input_tokens - hit_tokens

    concurrency, batch_efficiency = _batch_efficiency(config, trace)
    spec_gain = _speculation_gain(config, trace)
    options = config.optimizations
    expert = estimate_expert_balance(
        trace,
        min(config.decode_gpus, config.routed_experts),
        config.routed_experts,
        config.experts_per_token,
        options.redundant_experts if options.expert_replication else 0,
    )

    precision_gain = options.low_precision_gain if options.low_precision else 1.0
    kernel_gain = options.fused_kernel_gain if options.fused_kernels else 1.0
    overlap_gain = options.overlap_gain if options.communication_overlap else 1.0
    pd_gain = 1.10 if options.prefill_decode_disaggregation else 1.0

    prefill_tps = (
        config.base_prefill_tps_per_gpu
        * precision_gain
        * kernel_gain
        * pd_gain
        * batch_efficiency
    )
    decode_tps = (
        config.base_decode_tps_per_gpu
        * precision_gain
        * kernel_gain
        * overlap_gain
        * spec_gain
        * expert.efficiency
        * batch_efficiency
    )
    prefill_gpu_seconds = computed_input_tokens / prefill_tps
    decode_gpu_seconds = output_tokens / decode_tps
    required_gpu_seconds = prefill_gpu_seconds + decode_gpu_seconds
    fleet_capacity = (config.prefill_gpus + config.decode_gpus) * duration
    fleet_utilization = min(1.0, required_gpu_seconds / fleet_capacity)

    revenue = (
        hit_tokens * config.cache_hit_input_usd_per_million
        + computed_input_tokens * config.cache_miss_input_usd_per_million
        + output_tokens * config.output_usd_per_million
    ) / 1_000_000

    billable_gpu_seconds = required_gpu_seconds / config.target_utilization
    depreciation_per_gpu_s = config.gpu_capex_usd / (
        config.useful_life_years * SECONDS_PER_YEAR
    )
    depreciation = billable_gpu_seconds * depreciation_per_gpu_s
    energy = (
        billable_gpu_seconds
        / 3600
        * config.gpu_power_kw
        * config.electricity_usd_per_kwh
    )
    gross_profit = revenue - depreciation - energy
    gross_margin = gross_profit / revenue if revenue else 0.0
    revenue_per_gpu_second = revenue / billable_gpu_seconds if billable_gpu_seconds else 0.0
    annualized_revenue_per_gpu = revenue_per_gpu_second * SECONDS_PER_YEAR
    payback_months = (
        12 * config.gpu_capex_usd / annualized_revenue_per_gpu
        if annualized_revenue_per_gpu
        else math.inf
    )

    return SimulationResult(
        scenario=config.name,
        requests=len(trace),
        duration_s=duration,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_hit_tokens=hit_tokens,
        cache_hit_rate=hit_tokens / input_tokens if input_tokens else 0.0,
        cache_hits_by_tier=hits_by_tier,
        cache_restore_seconds=restore_seconds,
        average_concurrency=concurrency,
        batch_efficiency=batch_efficiency,
        speculation_tokens_per_pass=spec_gain,
        expert_efficiency=expert.efficiency,
        expert_imbalance_ratio=expert.imbalance_ratio,
        effective_prefill_tps_per_gpu=prefill_tps,
        effective_decode_tps_per_gpu=decode_tps,
        prefill_gpu_seconds=prefill_gpu_seconds,
        decode_gpu_seconds=decode_gpu_seconds,
        required_gpu_seconds=required_gpu_seconds,
        fleet_capacity_gpu_seconds=fleet_capacity,
        fleet_utilization=fleet_utilization,
        revenue_usd=revenue,
        capex_depreciation_usd=depreciation,
        energy_usd=energy,
        gross_profit_usd=gross_profit,
        gross_margin=gross_margin,
        annualized_revenue_per_gpu_usd=annualized_revenue_per_gpu,
        payback_months=payback_months,
    )


def compare(config: SimulationConfig) -> ComparisonResult:
    trace = generate_trace(config.workload)
    factory_config = copy.deepcopy(config)
    baseline_config = copy.deepcopy(config)
    factory_config.name = "factory"
    baseline_config.name = "baseline"
    baseline_config.optimizations = OptimizationConfig(
        continuous_batching=False,
        prefill_decode_disaggregation=False,
        tiered_kv_cache=False,
        speculative_decoding=False,
        workload_aware_speculation=False,
        expert_replication=False,
        communication_overlap=False,
        low_precision=False,
        fused_kernels=False,
        draft_tokens=0,
        redundant_experts=0,
    )
    baseline = simulate(baseline_config, trace)
    factory = simulate(factory_config, trace)
    return ComparisonResult(
        baseline=baseline,
        factory=factory,
        decode_throughput_gain=(
            factory.effective_decode_tps_per_gpu / baseline.effective_decode_tps_per_gpu
        ),
        gpu_seconds_reduction=1 - factory.required_gpu_seconds / baseline.required_gpu_seconds,
        margin_point_gain=100 * (factory.gross_margin - baseline.gross_margin),
        payback_month_reduction=baseline.payback_months - factory.payback_months,
    )
