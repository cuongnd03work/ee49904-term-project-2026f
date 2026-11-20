#!/usr/bin/env python3
from __future__ import annotations

"""
Extract Belgian 4G/LTE logs into clean (elapsed_s, bw_mbps) CSV traces.

Usage:
    python3 prepare_belgian_traces.py
    python3 prepare_belgian_traces.py --min-bw 0.1 --out-dir ../traces
"""
import argparse
import csv
from pathlib import Path


def parse_belgian_log(log_path: Path, min_bw: float) -> list[tuple[float, float]]:
    rows = []
    first_elapsed_ms = None
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            elapsed_ms = float(parts[1])
            bytes_received = float(parts[4])
            duration_ms = float(parts[5])
            if duration_ms <= 0:
                continue
            if first_elapsed_ms is None:
                first_elapsed_ms = elapsed_ms
            elapsed_s = round((elapsed_ms - first_elapsed_ms) / 1000.0, 3)
            bw_mbps = (bytes_received * 8.0) / (duration_ms * 1000.0)
            if min_bw > 0:
                bw_mbps = max(bw_mbps, min_bw)
            rows.append((elapsed_s, round(bw_mbps, 4)))
    return rows


def main():
    repo_root = Path(__file__).resolve().parents[2]
    default_in = repo_root / "dataset" / "belgian4G_LTE" / "logs_all"
    default_out = repo_root / "split-inference" / "traces"

    ap = argparse.ArgumentParser(description="Convert Belgian 4G/LTE logs to (elapsed_s, bw_mbps) CSVs.")
    ap.add_argument("--in-dir", type=Path, default=default_in)
    ap.add_argument("--out-dir", type=Path, default=default_out)
    ap.add_argument("--min-bw", type=float, default=0.1,
                    help="Minimum clamp for bw_mbps to prevent division-by-zero (default: 0.1 Mbps)")
    args = ap.parse_args()

    log_files = sorted(args.in_dir.glob("*.log"))
    if not log_files:
        raise FileNotFoundError(f"No .log files found in {args.in_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_bws = []
    for log_path in log_files:
        rows = parse_belgian_log(log_path, args.min_bw)
        out_csv = args.out_dir / f"{log_path.stem}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["elapsed_s", "bw_mbps"])
            writer.writerows(rows)
        all_bws.extend(bw for _, bw in rows)

    all_bws.sort()
    n = len(all_bws)
    print(f"Converted {len(log_files)} files ({n:,} samples) -> {args.out_dir}")
    print(f"bw_mbps stats: min={all_bws[0]:.2f}, p5={all_bws[int(0.05*n)]:.2f}, "
          f"p50={all_bws[n//2]:.2f}, p95={all_bws[int(0.95*n)]:.2f}, max={all_bws[-1]:.2f} Mbps")


if __name__ == "__main__":
    main()
