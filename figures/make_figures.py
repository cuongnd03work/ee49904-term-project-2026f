#!/usr/bin/env python3
"""Generate Figure 1 (`fig1_q1_envelope.{pdf,png}`) directly from frozen NCHW profiles.

Reads `profiles/nchw/{mobilenet_v3_large,resnet18}.json` and solves the exact Q1 paper-model
lower envelope via `src/evaluation/run_q1_q2_regimes.py`. Requires `matplotlib`.

Usage:
    python3 figures/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.run_q1_q2_regimes import build_lines, solve_lines  # noqa: E402
from src.policies.cost_model import load_profile  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9893", "#e6e5e1"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 150,
})


def fig1() -> None:
    rtt, ds, ts = 20.0, 25.0, 40.0
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    sources = []
    for ax, model, title in zip(axes, ("mobilenet_v3_large", "resnet18"), ("MobileNetV3-Large", "ResNet-18")):
        pfile = ROOT / "profiles" / "nchw" / f"{model}.json"
        sources.append(pfile)
        prof = load_profile(ROOT / "profiles", "nchw", model)["splits"]
        lines = build_lines(prof, model, rtt, ds, ts, frozenset(), None)
        bws = [0.1 * (10000 ** (i / 400)) for i in range(401)]
        for j, (k, a, cut) in enumerate(lines):
            ax.plot(bws, [a + k / b for b in bws], color=SERIES[j % 8], lw=1.0, label=cut)
        env = [min(a + k / b for k, a, _ in lines) for b in bws]
        ax.plot(bws, env, color=INK, lw=2.2, ls=(0, (1, 1.2)), label="optimal (envelope)")
        regs = solve_lines(lines)
        for r in regs:
            x = r["bw_hi_mbps"]
            if x is not None:
                ax.axvline(x, color=INK2, lw=0.7, ls="--")
                ax.annotate(
                    f"{x:.2f}" if x < 10 else f"{x:.1f}", (x, 1.0),
                    xycoords=("data", "axes fraction"), ha="center", va="bottom", fontsize=6.5, color=INK2,
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.1, 1000)
        ax.set_ylim(30, 30000)
        ax.set_xlabel("bandwidth (Mb/s)")
        ax.set_title(title, pad=10, loc="left")
        ax.legend(
            loc="upper right", ncol=2, handlelength=1.2, fontsize=5.8,
            columnspacing=0.8, labelspacing=0.25, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0,
        )
    axes[0].set_ylabel("predicted latency (ms)")
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"fig1_q1_envelope.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("fig1_q1_envelope: " + "; ".join(str(s.relative_to(ROOT)) for s in sources))


if __name__ == "__main__":
    fig1()
