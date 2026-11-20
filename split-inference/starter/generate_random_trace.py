#!/usr/bin/env python3
from __future__ import annotations

"""
Generate a 10,000-sample random bandwidth trace in [0.1, 100.0] Mbps
with the same (elapsed_s, bw_mbps) CSV schema as Belgian 4G/LTE traces.

Usage:
    python3 generate_random_trace.py
    python3 generate_random_trace.py --samples 10000 --min-bw 0.1 --max-bw 100.0 --seed 42
"""
import argparse
import csv
import random
from pathlib import Path


def main():
    repo_root = Path(__file__).resolve().parents[2]
    default_out = repo_root / "split-inference" / "traces" / "random_0_100_10k.csv"

    ap = argparse.ArgumentParser(description="Generate random (elapsed_s, bw_mbps) CSV trace.")
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--min-bw", type=float, default=0.1,
                    help="Minimum bw_mbps (default 0.1 to avoid division by zero)")
    ap.add_argument("--max-bw", type=float, default=100.0)
    ap.add_argument("--step-s", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=default_out)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    bws = []
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["elapsed_s", "bw_mbps"])
        for i in range(args.samples):
            elapsed_s = round(i * args.step_s, 3)
            bw = round(rng.uniform(args.min_bw, args.max_bw), 4)
            w.writerow([elapsed_s, bw])
            bws.append(bw)

    bws.sort()
    n = len(bws)
    print(f"Generated {n:,} samples -> {args.out}")
    print(f"bw_mbps stats: min={bws[0]:.2f}, p5={bws[int(0.05*n)]:.2f}, "
          f"p50={bws[n//2]:.2f}, p95={bws[int(0.95*n)]:.2f}, max={bws[-1]:.2f} Mbps")


if __name__ == "__main__":
    main()
