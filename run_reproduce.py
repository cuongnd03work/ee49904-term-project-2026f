#!/usr/bin/env python3
"""One-command reproduction entrypoint for EE49904 Brief 2 (Split Inference).

Always uses frozen profiles in `profiles/<layout>/` by default so results are
identical on any machine (laptop or Linux server).

Examples:
    python run_reproduce.py --stage smoke       # Fast end-to-end verification (~10 s)
    python run_reproduce.py --stage q1          # Exact Q1 boundaries + Q2 item 4 corrections (< 1 s)
    python run_reproduce.py --stage main        # Official 25-fold LOMO+70/30 run
    python run_reproduce.py --stage ablations   # Official A1–A5 ablations
    python run_reproduce.py --stage all         # Full suite: q1 + main + ablations
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="One-command reproduction entrypoint.")
    ap.add_argument("--stage", choices=["smoke", "q1", "main", "ablations", "all"], default="main")
    ap.add_argument("--layout", choices=["nchw", "nhwc"], default="nchw")
    ap.add_argument("--models", default="mobilenet_v3_large,resnet18")
    ap.add_argument("--modes", default="all", help="'all' (5 non-bicycle modes) or comma-separated subset e.g. 'car'")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    args = ap.parse_args()

    py = sys.executable

    if args.stage == "smoke":
        _run([
            py, "src/evaluation/run_eval.py",
            "--models", "mobilenet_v3_large",
            "--layout", args.layout,
            "--modes", "car",
            "--seeds", "0",
            "--workers", str(args.workers),
            "--out", str(ROOT / "results" / "smoke_check"),
        ])
        return

    if args.stage in ("q1", "all"):
        _run([py, "src/evaluation/run_q1_q2_regimes.py", "--models", args.models])

    if args.stage in ("main", "all"):
        _run([
            py, "src/evaluation/run_eval.py",
            "--models", args.models,
            "--layout", args.layout,
            "--modes", args.modes,
            "--seeds", args.seeds,
            "--workers", str(args.workers),
            "--out", str(ROOT / "results" / f"main_lomo7030_{args.layout}"),
        ])

    if args.stage in ("ablations", "all"):
        _run([
            py, "src/evaluation/run_ablations.py",
            "--models", args.models,
            "--layout", args.layout,
            "--modes", args.modes,
            "--seeds", args.seeds,
            "--workers", str(args.workers),
        ])


if __name__ == "__main__":
    main()
