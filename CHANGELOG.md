# Changelog

All notable changes to this project are documented in this file.

## [0.1.0] - 2026-07-24

### Added

- A deterministic, trace-driven simulator for comparing a generic LLM serving
  stack with an integrated inference-factory design.
- Continuous-batching efficiency derived from request rate, response length,
  visible stream speed, fleet size, and sequence saturation.
- Separate prefill and decode capacity and throughput accounting.
- An exclusive HBM, DRAM, and NVMe LRU hierarchy for exact-prefix KV reuse,
  including tier promotion, demotion, latency, and bandwidth accounting.
- Mixed chat, code, reasoning, and agent workload profiles with deterministic
  prefix popularity and expert activation tendencies.
- Workload-aware speculative decoding with configurable draft depth and an
  explicit discount for draft, verification, and batch-divergence overhead.
- MoE expert-load estimation, hotspot discovery, and load-aware redundant
  expert placement.
- Low-precision, fused-kernel, communication-overlap, and P/D-disaggregation
  controls.
- Token revenue, accelerator depreciation, energy, contribution margin,
  annualized revenue per GPU, and implied payback calculations.
- Strict TOML configuration with factory and conservative example scenarios.
- Human-readable and JSON command-line output.
- Unit tests covering cache movement, expert-replica balance, determinism, and
  comparative economics.
- A detailed architecture and model-boundaries guide.
- A responsive standalone HTML article explaining the inference-factory thesis,
  public evidence, simulation design, modeled results, and limitations.

[0.1.0]: https://github.com/manishklach/inference-factory-sim/releases/tag/v0.1.0

