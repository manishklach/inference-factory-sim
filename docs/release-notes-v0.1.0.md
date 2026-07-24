# Inference Factory Simulator v0.1.0

The first public release turns a systems hypothesis about low-cost frontier-model
serving into inspectable, configurable software.

## Why this project exists

Disk-backed KV caching can make repeated prompts dramatically cheaper, but it
cannot by itself explain inexpensive output generation. This project tests a
broader thesis: extraordinary inference economics can emerge when continuous
batching, speculative decoding, MoE expert balancing, low precision,
communication overlap, prefill/decode separation, and tiered KV storage are
designed as one production system.

The simulator is intended for architecture exploration and sensitivity
analysis. It does not claim to reproduce any provider's private infrastructure.

## Release highlights

### Trace-driven workload generation

- Deterministic chat, code, reasoning, and agent request mixtures.
- Configurable arrival rate, prompt and response sizes, and visible stream rate.
- Zipf-distributed reusable exact prefixes.
- Stable workload-specific expert activation tendencies.

### Tiered KV-cache simulation

- Exclusive HBM, DRAM, and NVMe LRU tiers.
- Promotion on access and demotion under capacity pressure.
- Configurable KV bytes per token, capacity, bandwidth, and access latency.
- Separate accounting for cache-hit tokens and restoration time by tier.
- Correct distinction between prefix restoration and live decode-state access.

### Decode-factory modeling

- Continuous batch fill derived from request concurrency.
- Workload-aware multi-token speculation with configurable draft depth.
- Explicit realization discount for drafting, verification, and divergence.
- MoE hotspot measurement and load-aware redundant expert placement.
- Slowest-rank efficiency applied to end-to-end decode throughput.
- Independent controls for low precision, fused kernels, communication overlap,
  and prefill/decode disaggregation.

### Inference economics

- Separate cached-input, uncached-input, and output-token revenue.
- GPU-capex depreciation across a configurable useful life.
- Electricity cost based on accelerator power and target utilization.
- Hardware-and-energy contribution margin.
- Annualized revenue per GPU and implied capex-payback period.
- Baseline-versus-factory comparisons over one identical trace.

### Developer experience

- Python 3.11+ with no runtime dependencies.
- Strict TOML configuration with unknown-field rejection.
- Readable console reports and structured JSON output.
- Factory and conservative sample scenarios.
- Unit tests for cache movement, expert balancing, repeatability, and economics.
- MIT license.

### Companion article

The release includes a responsive, standalone technical article:

**[The model is not the product. The factory is.](https://manishklach.github.io/inference-factory-sim/)**

It explains the inference thesis, public technical signals, system design,
modeled results, and the important distinction between a comparative
hardware-and-energy model and audited corporate margins.

## Default modeled result

For the included 20,000-request factory scenario:

- Decode throughput improves by approximately **10.25×**.
- Required GPU-seconds fall by approximately **86.2%**.
- Exact-prefix cache hits cover approximately **22.4%** of input tokens.
- Modeled hardware-and-energy contribution margin reaches approximately
  **77.5%**.
- Implied accelerator payback is approximately **12.0 months**.

These values are outputs of the checked-in assumptions. They are not reported
results from DeepSeek or another provider.

## Install and run

```bash
git clone https://github.com/manishklach/inference-factory-sim.git
cd inference-factory-sim
python -m pip install -e .
inference-factory compare --config configs/factory.toml
```

Without installing the console entry point:

```bash
PYTHONPATH=src python -m inference_factory compare --config configs/factory.toml
```

Run the test suite:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Model boundaries

- This is not a cycle-accurate GPU simulator.
- Optimization multipliers require calibration for a specific model and fleet.
- Prefix reuse requires exact token-prefix identity.
- NVMe models persistent KV restoration, not synchronous reads for every token.
- Restore time is measured but is not yet scheduled against GPU or RDMA work.
- The cost model omits storage and network capex, CPUs, staff, R&D, taxes,
  financing, and datacenter overhead outside configured GPU electricity.
- Contribution margin is not equivalent to GAAP gross margin.

## Recommended next work

- JSONL import for real request traces.
- A discrete-event prefill/decode scheduler with explicit SLO goodput.
- Measured MTP acceptance histograms by workload.
- Real expert-activation trace import.
- KV restoration and MoE RDMA contention.
- Separate draft and verifier accelerator pools.
- Calibration presets for vLLM, SGLang, and TensorRT-LLM measurements.

## Compatibility

- Python 3.11 or newer.
- Windows, Linux, and macOS.
- No GPU is required to run the simulator.

