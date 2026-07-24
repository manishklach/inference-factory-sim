from __future__ import annotations

import hashlib
from dataclasses import dataclass
from statistics import fmean

from .workload import Request


@dataclass(frozen=True, slots=True)
class ExpertBalance:
    efficiency: float
    imbalance_ratio: float
    hottest_expert: int
    hottest_load: float
    gpu_loads: tuple[float, ...]


def _expert_ids(request: Request, routed_experts: int, experts_per_token: int) -> list[int]:
    seed = hashlib.blake2s(
        f"{request.request_id}:{request.expert_offset}".encode(), digest_size=16
    ).digest()
    ids: list[int] = []
    cursor = 0
    while len(ids) < experts_per_token:
        value = int.from_bytes(seed[cursor : cursor + 2], "little")
        candidate = (value + request.expert_offset) % routed_experts
        if candidate not in ids:
            ids.append(candidate)
        cursor += 2
        if cursor + 2 > len(seed):
            seed = hashlib.blake2s(seed, digest_size=16).digest()
            cursor = 0
    return ids


def estimate_expert_balance(
    requests: list[Request],
    gpu_count: int,
    routed_experts: int,
    experts_per_token: int,
    redundant_experts: int,
) -> ExpertBalance:
    """Estimate slowest-rank efficiency with optional hot-expert replication."""
    expert_loads = [0.0] * routed_experts
    for request in requests:
        ids = _expert_ids(request, routed_experts, experts_per_token)
        per_expert = request.output_tokens / len(ids)
        # Workload-local experts are deliberately hotter than the long tail.
        for rank, expert_id in enumerate(ids):
            expert_loads[expert_id] += per_expert * (1.45 if rank < 2 else 1.0)

    hot_order = sorted(range(routed_experts), key=expert_loads.__getitem__, reverse=True)
    projected_loads = [0.0] * gpu_count
    for expert, load in enumerate(expert_loads):
        projected_loads[expert % gpu_count] += load

    for expert in hot_order[: max(0, redundant_experts)]:
        original = expert % gpu_count
        candidate = min(
            (gpu for gpu in range(gpu_count) if gpu != original),
            key=projected_loads.__getitem__,
            default=None,
        )
        if candidate is not None:
            load = expert_loads[expert]
            original_other = projected_loads[original] - load
            candidate_before = projected_loads[candidate]
            original_share = max(
                0.0,
                min(load, (candidate_before + load - original_other) / 2),
            )
            proposed_original = original_other + original_share
            proposed_candidate = candidate_before + load - original_share
            current_peak = max(projected_loads)
            if max(proposed_original, proposed_candidate) <= current_peak:
                projected_loads[original] = proposed_original
                projected_loads[candidate] = proposed_candidate

    average = fmean(projected_loads) if projected_loads else 0.0
    peak = max(projected_loads, default=0.0)
    efficiency = average / peak if peak else 1.0
    hottest = max(range(routed_experts), key=expert_loads.__getitem__)
    return ExpertBalance(
        efficiency=efficiency,
        imbalance_ratio=peak / average if average else 1.0,
        hottest_expert=hottest,
        hottest_load=expert_loads[hottest],
        gpu_loads=tuple(projected_loads),
    )
