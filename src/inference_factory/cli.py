from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .config import load_config
from .models import SimulationConfig
from .simulator import ComparisonResult, SimulationResult, compare, simulate


def _money(value: float) -> str:
    return f"${value:,.2f}"


def _print_result(result: SimulationResult) -> None:
    print(f"\n{result.scenario.upper()}")
    print(f"  input / output tokens       {result.input_tokens:,} / {result.output_tokens:,}")
    print(f"  cache hit rate              {result.cache_hit_rate:8.1%}")
    print(f"  batch efficiency            {result.batch_efficiency:8.1%}")
    print(f"  speculative tokens/pass     {result.speculation_tokens_per_pass:8.2f}")
    print(f"  expert execution efficiency {result.expert_efficiency:8.1%}")
    print(f"  effective prefill tok/s/GPU {result.effective_prefill_tps_per_gpu:8,.0f}")
    print(f"  effective decode tok/s/GPU  {result.effective_decode_tps_per_gpu:8,.0f}")
    print(f"  required GPU-hours          {result.required_gpu_seconds / 3600:8,.1f}")
    print(f"  revenue                     {_money(result.revenue_usd):>12}")
    print(f"  modeled infra cost          {_money(result.capex_depreciation_usd + result.energy_usd):>12}")
    print(f"  modeled gross margin        {result.gross_margin:8.1%}")
    print(f"  implied GPU payback         {result.payback_months:8.1f} months")


def _print_comparison(result: ComparisonResult) -> None:
    _print_result(result.baseline)
    _print_result(result.factory)
    print("\nDELTA")
    print(f"  decode throughput gain      {result.decode_throughput_gain:8.2f}x")
    print(f"  GPU-seconds reduction       {result.gpu_seconds_reduction:8.1%}")
    print(f"  gross-margin improvement    {result.margin_point_gain:8.1f} points")
    print(f"  payback improvement         {result.payback_month_reduction:8.1f} months")


def _write_json(payload: object, path: str | None) -> None:
    text = json.dumps(asdict(payload), indent=2)
    if path:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inference-factory",
        description="Model how inference-system optimizations change token economics.",
    )
    parser.add_argument("--config", help="TOML scenario file")
    parser.add_argument("--requests", type=int, help="override generated request count")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    parser.add_argument("--output", help="write JSON to this path")
    parser.add_argument(
        "command",
        choices=("compare", "simulate"),
        nargs="?",
        default="compare",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config) if args.config else SimulationConfig()
    if args.requests is not None:
        config.workload.requests = args.requests
    result = compare(config) if args.command == "compare" else simulate(config)
    if args.json or args.output:
        _write_json(result, args.output)
    else:
        if isinstance(result, ComparisonResult):
            _print_comparison(result)
        else:
            _print_result(result)
    return 0

