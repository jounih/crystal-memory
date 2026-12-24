#!/usr/bin/env python3
"""65,536-distractor stress test: Softmax vs Zero-Softmax (k-WTA, ReLU^2, Tropical) + Async Overlap."""

from __future__ import annotations

import argparse
import json

from crystal_memory.cli import _print_bench_report, run_distractor_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Softmax vs Zero-Softmax at N=65,536 distractors.")
    parser.add_argument("--slots", type=int, default=65536, help="Total memory slots (default: 65536).")
    parser.add_argument("--dim", type=int, default=128, help="Embedding dimensionality (default: 128).")
    parser.add_argument("--queries", type=int, default=64, help="Number of needle queries (default: 64).")
    parser.add_argument("--negatives", type=int, default=100, help="Number of unrelated negative queries (default: 100).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args()

    report = run_distractor_benchmark(
        n_slots=args.slots,
        dim=args.dim,
        n_queries=args.queries,
        n_negatives=args.negatives,
        seed=args.seed,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_bench_report(report)


if __name__ == "__main__":
    main()
