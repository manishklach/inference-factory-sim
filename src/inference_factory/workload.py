from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass

from .models import WorkloadConfig


WORKLOAD_PROFILES: dict[str, tuple[float, int]] = {
    "chat": (0.78, 0),
    "code": (0.88, 31),
    "reasoning": (0.61, 67),
    "agent": (0.72, 103),
}


@dataclass(frozen=True, slots=True)
class Request:
    request_id: int
    arrival_s: float
    prompt_tokens: int
    output_tokens: int
    prefix_key: str | None
    prefix_tokens: int
    workload: str
    predictability: float
    expert_offset: int


def _lognormal_int(rng: random.Random, mean: int, sigma: float, minimum: int) -> int:
    mu = math.log(mean) - sigma * sigma / 2
    return max(minimum, int(rng.lognormvariate(mu, sigma)))


def _zipf_weights(size: int, exponent: float = 1.08) -> list[float]:
    return [1 / (rank**exponent) for rank in range(1, size + 1)]


def generate_trace(config: WorkloadConfig) -> list[Request]:
    """Generate a deterministic mixed inference trace with reusable exact prefixes."""
    config.validate()
    rng = random.Random(config.seed)
    profile_names = list(WORKLOAD_PROFILES)
    profile_weights = [0.38, 0.24, 0.20, 0.18]
    prefix_ids = list(range(config.hot_prefixes))
    prefix_weights = _zipf_weights(config.hot_prefixes)
    prefix_lengths = {
        prefix_id: _lognormal_int(rng, config.mean_shared_prefix_tokens, 0.35, 64)
        for prefix_id in prefix_ids
    }
    trace: list[Request] = []
    arrival = 0.0

    for request_id in range(config.requests):
        arrival += rng.expovariate(config.arrival_rate_rps)
        workload = rng.choices(profile_names, profile_weights, k=1)[0]
        predictability, expert_offset = WORKLOAD_PROFILES[workload]
        prompt_tokens = _lognormal_int(rng, config.mean_prompt_tokens, 0.72, 64)
        output_scale = 1.9 if workload == "reasoning" else 1.35 if workload == "agent" else 1.0
        output_tokens = _lognormal_int(
            rng, int(config.mean_output_tokens * output_scale), 0.65, 16
        )

        prefix_key: str | None = None
        prefix_tokens = 0
        if rng.random() < config.shared_prefix_fraction:
            prefix_id = rng.choices(prefix_ids, prefix_weights, k=1)[0]
            canonical_tokens = prefix_lengths[prefix_id]
            if prompt_tokens >= canonical_tokens:
                prefix_tokens = canonical_tokens
                raw_key = f"{workload}:{prefix_id}:{canonical_tokens}"
                prefix_key = hashlib.blake2s(raw_key.encode(), digest_size=8).hexdigest()

        trace.append(
            Request(
                request_id=request_id,
                arrival_s=arrival,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                prefix_key=prefix_key,
                prefix_tokens=prefix_tokens,
                workload=workload,
                predictability=predictability,
                expert_offset=expert_offset,
            )
        )
    return trace
