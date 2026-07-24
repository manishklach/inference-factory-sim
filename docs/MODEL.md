# Model and extension guide

## Flow

```text
request trace
    |
    +--> exact-prefix lookup --> HBM / DRAM / NVMe --> skipped prefill tokens
    |
    +--> uncached prefill --> prefill GPU-seconds
    |
    +--> output decode
           +--> continuous batch fill
           +--> speculative verification
           +--> MoE expert routing and replicas
           +--> precision, fusion, and overlap
           `--> decode GPU-seconds
    |
    `--> token billing --> revenue, cost, margin, payback
```

## Continuous batching

Average active sequences follow a Little's-law approximation:

```text
concurrency = arrival_rate
            × mean_output_tokens
            / visible_stream_tokens_per_second
```

The concurrency is compared with the configured saturation point. Continuous
batching has a higher utilization floor and approaches saturation with the
square root of fill. The baseline uses a lower linear curve.

This deliberately represents a scheduler's economic effect without pretending
to reproduce request-by-request CUDA execution.

## Prefix KV hierarchy

The cache uses exclusive LRU tiers. A new exact prefix enters HBM. Evictions
flow to DRAM and then NVMe. A lower-tier hit is promoted to HBM and may trigger
further demotions.

Restore time is:

```text
t_restore = tier_latency + KV_bytes / tier_bandwidth
```

The current economics model records restore time but does not charge it as GPU
compute. A more detailed event simulator could overlap restoration with
tokenization and queueing.

## Speculative decoding

Each workload profile has a next-token predictability `p`. With `d` draft
positions, theoretical accepted progress is approximated by:

```text
theoretical tokens/pass = 1 + sum(p^k for k=1..d)
```

Only 60% of the improvement above one is realized. This accounts for draft
execution, verification, and divergence. Replace this with measured acceptance
histograms when real telemetry is available.

## Expert balancing

Each request deterministically activates `experts_per_token` experts with two
workload-local hotspots. The simulator:

1. places one copy of each routed expert round-robin;
2. ranks experts by trace load;
3. duplicates the hottest configured experts onto the least-loaded GPUs;
4. splits duplicated-expert work evenly;
5. computes efficiency as average load divided by peak load.

The slowest expert rank limits the MoE stage, so this efficiency directly
scales decode throughput.

## Economics

Token revenue uses separate cached-input, uncached-input, and output prices.
Infrastructure cost includes:

```text
depreciation = GPU_seconds / target_utilization
             × GPU_capex / useful_life_seconds

energy = GPU_hours / target_utilization
       × GPU_power_kW
       × electricity_price
```

Payback annualizes observed revenue per charged GPU-second:

```text
payback_months = 12 × GPU_capex / annualized_revenue_per_GPU
```

It is intentionally not equivalent to GAAP gross margin.

## Recommended next extensions

1. Import real JSONL request traces.
2. Replace analytical batching with a discrete-event P/D scheduler.
3. Add per-model expert-activation telemetry.
4. Model KV-transfer contention against MoE RDMA traffic.
5. Separate draft and verifier GPU pools.
6. Add SLO constraints and goodput rather than raw throughput.
7. Calibrate factors from vLLM, SGLang, TensorRT-LLM, or internal measurements.

