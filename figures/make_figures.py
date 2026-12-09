#!/usr/bin/env python3
"""Generate publication-quality report and workshop figures directly from repository results.

Reads exclusively from `profiles/`, `results/q1_q2/`, `results/main_lomo7030_{nchw,nhwc}/`,
and `results/ablations/{nchw,nhwc}/`. Requires `matplotlib`.

Figures generated into `figures/`:
  - fig1_q1_envelope.{pdf,png}   Q1 analytical latency vs bandwidth envelope & boundaries (25x/40x, RTT 20)
  - fig2_policies.{pdf,png}      Extension A Mean vs p99 across 25 folds (Exp 1 timeout+local vs Exp 2 no-timeout)
  - fig3_switch_cost.{pdf,png}   Switch-cost sensitivity (C = 0, 5, 10, 20, 50 ms) on MobileNetV3-Large
  - fig4_q2_spread.{pdf,png}     Q2 live-harness error spread across 1-100 Mb/s (5 runs per rate)
  - fig5_pareto_w.{pdf,png}      exp_tmo risk-weight w Mean vs p99 Pareto frontier (A5)

Usage:
    python3 figures/make_figures.py
"""
from __future__ import annotations

import csv
import json
import statistics as st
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


def save(fig: plt.Figure, name: str, sources: list[Path]) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"{name}: " + "; ".join(str(Path(s).relative_to(ROOT)) for s in sources))


def load_pooled(summary_csv: Path, model: str = "mobilenet_v3_large") -> dict[str, dict[str, str]]:
    with summary_csv.open("r", encoding="utf-8", newline="") as f:
        rows = [
            r for r in csv.DictReader(f)
            if r["model"] == model and r["scope"] == "all_folds" and r["rtt_ms"] == "pooled"
        ]
    return {r["policy"]: r for r in rows}


def fig1() -> None:
    rtt, ds, ts = 20.0, 25.0, 40.0
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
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
    save(fig, "fig1_q1_envelope", sources)


FINAL_COLORS = {"exp_tmo": SERIES[0], "exp_lat_cvar": SERIES[1], "exp_lat": SERIES[2]}


def fig2() -> None:
    e1 = ROOT / "results" / "main_lomo7030_nchw" / "summary_overall.csv"
    e2 = ROOT / "results" / "ablations" / "nchw" / "A2_no_timeout" / "summary_overall.csv"
    if not (e1.exists() and e2.exists()):
        print("fig2_policies: skipped (missing main or A2_no_timeout NCHW results)")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, path, title in zip(axes, (e1, e2), ("Exp 1: timeout + local finish", "Exp 2: no timeout")):
        P = load_pooled(path, "mobilenet_v3_large")
        for name, r in P.items():
            if name == "best_fixed(hindsight)":
                continue
            x, y = float(r["mean_ms"]), float(r["p99_ms"])
            if name in FINAL_COLORS:
                ax.scatter(x, y, s=42, color=FINAL_COLORS[name], zorder=3, edgecolor="white", linewidth=1.4)
                ax.annotate(name, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7, color=INK)
            else:
                ax.scatter(x, y, s=36, marker="D", color=INK, zorder=3, edgecolor="white", linewidth=1.4)
                ax.annotate(name, (x, y), xytext=(5, -9), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_yscale("log")
        ax.set_xlabel("mean latency (ms)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("p99 latency (ms, log)")
    fig.suptitle(
        "Extension A: MobileNetV3-Large (NCHW), 25-fold LOMO+70/30, RTT 5/20/50 pooled. Lower-left is better.",
        fontsize=7.5, color=INK2, y=1.02,
    )
    save(fig, "fig2_policies", [e1, e2])


def fig3() -> None:
    srcs: dict[float, Path] = {}
    for c in (0, 5, 10, 20, 50):
        p = ROOT / "results" / "ablations" / "nchw" / f"A4_switch_cost_C{c}" / "summary_overall.csv"
        if p.exists():
            srcs[float(c)] = p
    if len(srcs) < 2:
        print("fig3_switch_cost: skipped (missing A4 switch-cost NCHW results)")
        return
    data = {C: load_pooled(p, "mobilenet_v3_large") for C, p in srcs.items()}
    Cs = sorted(data)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, key, lab in zip(axes, ("mean_ms", "p99_ms"), ("mean latency (ms)", "p99 latency (ms)")):
        for name, col in FINAL_COLORS.items():
            ys = [float(data[C][name][key]) for C in Cs]
            ax.plot(Cs, ys, color=col, marker="o", ms=4.5, mec="white", mew=1.2, label=name)
        ys = [float(data[C]["best_fixed(train)"][key]) for C in Cs]
        if key == "mean_ms":
            ax.plot(Cs, ys, color=MUTED, ls="--", lw=1.2, label="best_fixed(train)")
        ax.set_xticks(Cs)
        ax.set_xlabel("switch cost C per cut change (ms)")
        ax.set_ylabel(lab)
    axes[0].legend(loc="upper left")
    bf99 = float(data[Cs[0]]["best_fixed(train)"]["p99_ms"])
    axes[1].annotate(
        f"best_fixed(train) p99 = {bf99:.1f} ms at every C", (0.02, 0.96),
        xycoords="axes fraction", fontsize=6.5, color=INK2, va="top",
    )
    fig.suptitle(
        "Switch-cost sensitivity (NCHW, 25 folds, MobileNetV3-Large). Measured switch: preload <=0.7 ms, reload 6-14 ms",
        fontsize=7.5, color=INK2, y=1.03,
    )
    save(fig, "fig3_switch_cost", list(srcs.values()))


def fig4() -> None:
    jsonl = ROOT / "results" / "q1_q2" / "q2_live_runs" / "extra_20261207_112759.jsonl"
    if not jsonl.exists():
        print("fig4_q2_spread: skipped (missing Q2 extra jsonl)")
        return
    rs = [json.loads(line) for line in jsonl.open(encoding="utf-8")]
    B = [r for r in rs if r.get("exp") == "B"]
    fig, ax = plt.subplots(figsize=(3.6, 2.5))
    for j, (m, c, lab) in enumerate((("mobilenet_v3_large", "input", "MobileNetV3 / input"), ("resnet18", "layer2", "ResNet-18 / layer2"))):
        bws = sorted({r["bw_target"] for r in B if r["model"] == m})
        mid, lo, hi = [], [], []
        for bw in bws:
            e = [r["error_pct"] for r in B if r["model"] == m and r["split"] == c and r["bw_target"] == bw]
            med = st.median(e)
            mid.append(med)
            lo.append(med - min(e))
            hi.append(max(e) - med)
        ax.errorbar(bws, mid, yerr=[lo, hi], color=SERIES[j], marker="o", ms=4, mec="white", mew=1.0, capsize=2.5, lw=1.4, label=lab)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("target bandwidth (Mb/s)")
    ax.set_ylabel("(measured - predicted) / predicted (%)")
    ax.legend(loc="upper right")
    ax.set_title("Q2: live harness vs prediction, 1x/1x, RTT 20 ms\nmedian of 5 runs, bars = min-max", loc="left", fontsize=7.5)
    save(fig, "fig4_q2_spread", [jsonl])


def fig5_pareto() -> None:
    a5 = ROOT / "results" / "ablations" / "nchw" / "A5_w_sweep" / "summary_overall.csv"
    e1 = ROOT / "results" / "main_lomo7030_nchw" / "summary_overall.csv"
    if not (a5.exists() and e1.exists()):
        print("fig5_pareto_w: skipped (missing A5_w_sweep or main NCHW results)")
        return
    P5 = load_pooled(a5, "mobilenet_v3_large")
    P1 = load_pooled(e1, "mobilenet_v3_large")
    ws = ["exp_tmo:0.0", "exp_tmo:0.05", "exp_tmo:0.10", "exp_tmo:0.15", "exp_tmo:0.20"]
    xs = [float(P5[w]["mean_ms"]) for w in ws]
    ys = [float(P5[w]["p99_ms"]) for w in ws]

    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    ax.plot(xs, ys, color=SERIES[0], marker="o", ms=5.5, mec="white", mew=1.2, lw=1.8, label="exp_tmo (w sweep)")
    for w, x, y in zip(ws, xs, ys):
        tag = w.split(":")[1]
        ax.annotate(f"w={tag}", (x, y), xytext=(5, 4), textcoords="offset points", fontsize=6.8, color=SERIES[0])
    for name, col, mk in (
        ("exp_lat", SERIES[2], "s"),
        ("exp_lat_cvar", SERIES[1], "^"),
        ("best_fixed(train)", INK2, "D"),
        ("oracle", INK, "*"),
    ):
        r = P1[name]
        x, y = float(r["mean_ms"]), float(r["p99_ms"])
        ax.scatter(x, y, s=48, color=col, marker=mk, zorder=4, edgecolor="white", linewidth=1.0, label=name)
    ax.axhline(1018.8, color=MUTED, ls=":", lw=1.0)
    ax.set_xlabel("mean latency (ms)")
    ax.set_ylabel("p99 latency (ms)")
    ax.set_title("A5: exp_tmo Mean vs p99 Pareto Frontier (NCHW, 25 folds)", loc="left", fontsize=8)
    ax.legend(loc="upper right", fontsize=6.5)
    save(fig, "fig5_pareto_w", [a5, e1])


if __name__ == "__main__":
    for fn in (fig1, fig2, fig3, fig4, fig5_pareto):
        fn()
