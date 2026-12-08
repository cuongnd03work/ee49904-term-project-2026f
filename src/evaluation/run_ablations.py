#!/usr/bin/env python3
"""Unified ablation study runner (A1–A5) on the exact same frozen profile and split.

Ablations included:
  A1_no_probe        — Forces probe_every=0 to quantify all_local blindness.
  A2_no_timeout      — Disables wire timeout (Exp 2) to quantify unbounded outage tails.
  A3_no_local_finish — Keeps timeout abort but disables local finish (Clause 5 safety check).
  A4_switch_cost     — Sweeps per-switch penalty C in {0, 5, 10, 20, 50} ms under full mechanisms.
  A5_w_sweep         — Sweeps fixed risk weight w in {0.0, 0.05, 0.10, 0.15, 0.20} for exp_tmo
                       to trace the Mean vs p99 Pareto frontier without test-set tuning.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.run_eval import build_parser as eval_parser, run_evaluation  # noqa: E402


def _read_overall_pooled(out_dir: Path, model: str) -> list[dict[str, Any]]:
    p = out_dir / "summary_overall.csv"
    with p.open("r", encoding="utf-8", newline="") as f:
        return [
            r for r in csv.DictReader(f)
            if r["model"] == model and r["scope"] == "all_folds" and r["rtt_ms"] == "pooled"
        ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run all official Extension A ablations (A1–A5).")
    ap.add_argument("--models", default="mobilenet_v3_large,resnet18")
    ap.add_argument("--layout", choices=["nchw", "nhwc"], default="nchw")
    ap.add_argument("--split-mode", choices=["lomo7030", "lomo"], default="lomo7030")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--modes", default="all")
    ap.add_argument("--which", default="A1,A2,A3,A4,A5", help="Comma-separated subset of A1..A5")
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out-root", type=Path, default=ROOT / "results" / "ablations")
    args = ap.parse_args()

    selected = {x.strip().upper() for x in args.which.split(",") if x.strip()}
    out_root = args.out_root / args.layout
    out_root.mkdir(parents=True, exist_ok=True)
    ep = eval_parser()

    def _run(name: str, extra: list[str]) -> Path:
        base_argv = [
            "--models", args.models,
            "--layout", args.layout,
            "--split-mode", args.split_mode,
            "--seeds", args.seeds,
            "--modes", args.modes,
            "--workers", str(args.workers),
            "--out", str(out_root / name),
        ] + extra
        print(f"\n================ Running Ablation {name} ================", flush=True)
        return run_evaluation(ep.parse_args(base_argv))

    ran: list[tuple[str, Path]] = []
    if "A1" in selected:
        ran.append(("A1_no_probe", _run("A1_no_probe", ["--disable-probe"])))
    if "A2" in selected:
        ran.append(("A2_no_timeout", _run("A2_no_timeout", ["--no-timeout"])))
    if "A3" in selected:
        ran.append(("A3_no_local_finish", _run("A3_no_local_finish", ["--no-local-finish"])))
    if "A4" in selected:
        for c in (0, 5, 10, 20, 50):
            ran.append((f"A4_switch_cost_C{c}", _run(f"A4_switch_cost_C{c}", ["--switch-cost", str(c)])))
    if "A5" in selected:
        w_specs = "exp_tmo:0.0,exp_tmo:0.05,exp_tmo:0.10,exp_tmo:0.15,exp_tmo:0.20"
        ran.append(("A5_w_sweep", _run("A5_w_sweep", ["--policies", w_specs])))

    # Consolidate summary Markdown
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    lines = [
        f"# Ablation Study Summary (`layout={args.layout}`, `split={args.split_mode}`)",
        "",
    ]
    for model in models:
        lines.append(f"## Model: `{model}`")
        lines.append("")
        for name, odir in ran:
            rows = _read_overall_pooled(odir, model)
            lines.append(f"### {name}")
            lines.append("")
            lines.append("| Policy | Mean (ms) | Gain vs BF(train) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                lines.append(
                    f"| `{r['policy']}` | {float(r['mean_ms']):.2f} | {float(r['gain_vs_bf_train_pct']):+.2f}% | "
                    f"{float(r['p95_ms']):.1f} | {float(r['p99_ms']):.1f} | {float(r['deadline_miss_pct']):.2f}% | "
                    f"{float(r['timeout_pct']):.2f}% | {float(r['switch_per_100']):.2f} | {r['probes']} |"
                )
            lines.append("")
    summary_path = out_root / "ABLATION_SUMMARY.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote consolidated ablation summary: {summary_path}")


if __name__ == "__main__":
    main()
