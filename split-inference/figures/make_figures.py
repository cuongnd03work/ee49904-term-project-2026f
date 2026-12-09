#!/usr/bin/env python3
"""
Report figures from result folders already in this branch (no new measurements).

    cd split-inference/figures
    ~/split-inference-venv/bin/python make_figures.py        # needs matplotlib

  fig1_q1_envelope       Q1: latency vs bandwidth per cut, lower envelope, regime boundaries (25x/40x, RTT 20)
  fig2_policies          Extension A: mean vs p99 per policy, all 6 folds pooled (Exp 1 timeout+local finish, Exp 2 none)
  fig3_switch_cost       Extension A: mean and p99 vs switch cost C for the three finalists
  fig4_q2_spread         Q2: live-harness error vs bandwidth, 5 runs per point (min-max)
  fig5_live_timeline     Extension A on the live harness: bandwidth, chosen cut, latency along one car trace
Every input path is printed next to the figure it feeds.
"""
from __future__ import annotations

import csv
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "q1_regimes"))

# dataviz reference palette, light mode (categorical slots in fixed order)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#9a9893", "#e6e5e1"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 150,
})


def save(fig, name, sources):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"{name}: " + "; ".join(str(Path(s).relative_to(REPO)) for s in sources))


def latest(pattern):
    hits = sorted(glob.glob(str(REPO / pattern)))
    return Path(hits[-1]) if hits else None


# ---------------------------------------------------------------- fig 1
def fig1():
    # Q1 paper model (numel x 4 bytes, no ser/deser, no header) on the frozen NCHW profile,
    # i.e. the "Q1 paper model" column of run_q1_q2_regimes.py / q2_item4_frozen.py
    from run_q1_regimes import envelope
    from q2_item4_frozen import PROF, lines
    rtt = 20.0
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for ax, model, title in zip(axes, ("mobilenet_v3_large", "resnet18"), ("MobileNetV3-Large", "ResNet-18")):
        cuts = lines(model, "NCHW", rtt, set(), None)
        bws = [0.1 * (10000 ** (i / 400)) for i in range(401)]
        for j, (c, (C, k)) in enumerate(cuts.items()):
            ax.plot(bws, [C + k / b for b in bws], color=SERIES[j % 8], lw=1.0, label=c)
        env = [min(C + k / b for C, k in cuts.values()) for b in bws]
        ax.plot(bws, env, color=INK, lw=2.2, ls=(0, (1, 1.2)), label="optimal (envelope)")
        bnds, _, _ = envelope(cuts, rtt)
        for x, _, _ in bnds:
            ax.axvline(x, color=INK2, lw=0.7, ls="--")
            ax.annotate(f"{x:.2f}" if x < 10 else f"{x:.1f}", (x, 1.0), xycoords=("data", "axes fraction"), ha="center", va="bottom",
                        fontsize=6.5, color=INK2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.1, 1000); ax.set_ylim(30, 30000)
        ax.set_xlabel("bandwidth (Mb/s)"); ax.set_title(title, pad=10, loc="left")
        ax.legend(loc="upper right", ncol=2, handlelength=1.2, fontsize=5.8, columnspacing=0.8,
                  labelspacing=0.25, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)
    axes[0].set_ylabel("predicted latency (ms)")
    save(fig, "fig1_q1_envelope", [PROF["NCHW"] / f"{m}.json" for m in ("mobilenet_v3_large", "resnet18")])


# ---------------------------------------------------------------- fig 2
FINAL = {"exp_tmo": SERIES[0], "exp_lat_cvar": SERIES[1], "exp_lat": SERIES[2], "adaptive_p1": SERIES[3], "ema": SERIES[4]}
REFS = ("oracle", "best_fixed(train)")
LIVE_POL = "exp_tmo"   # policy drawn in the live timeline (fig5)


def pooled(summary, model):
    rows = [r for r in csv.DictReader(open(summary)) if r["model"] == model and r["rtt_ms"] == "pooled"
            and r["fold"].startswith("all")]
    return {r["policy"]: r for r in rows}


def fig2():
    e1 = latest("team_eval/results/all_rate_M5mono_25x40_norow0_timeout_localfinish_2026*/summary.csv")
    e2 = latest("team_eval/results/all_rate_M5mono_25x40_norow0_2026*/summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, path, title in zip(axes, (e1, e2), ("Exp 1: timeout + local finish", "Exp 2: no timeout")):
        P = pooled(path, "mobilenet_v3_large")
        for n, r in P.items():
            if n in ("best_fixed(hindsight)", "last+probe0"):
                continue
            x, y = float(r["mean_ms"]), float(r["p99_ms"])
            if n in FINAL:
                ax.scatter(x, y, s=34, color=FINAL[n], zorder=3, edgecolor="white", linewidth=1.5)
                ax.annotate(n, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=7, color=INK)
            elif n in REFS:
                ax.scatter(x, y, s=30, marker="D", color=INK, zorder=3, edgecolor="white", linewidth=1.5)
                ax.annotate(n, (x, y), xytext=(5, -9), textcoords="offset points", fontsize=7, color=INK2)
            else:
                ax.scatter(x, y, s=18, color=MUTED, zorder=2, edgecolor="white", linewidth=1.0)
                ax.annotate(n, (x, y), xytext=(4, 2), textcoords="offset points", fontsize=6, color=MUTED)
        ax.set_yscale("log"); ax.set_xlabel("mean latency (ms)"); ax.set_title(title, loc="left")
    axes[0].set_ylabel("p99 latency (ms, log)")
    fig.suptitle("Extension A: MobileNetV3-Large, all 6 leave-one-mode-out folds, RTT 5/20/50 pooled "
                 "(53,988 requests per policy). Lower-left is better.", fontsize=7.5, color=INK2, y=1.02)
    save(fig, "fig2_policies", [e1, e2])


# ---------------------------------------------------------------- fig 3
def fig3():
    srcs = {0.0: latest("team_eval/results/all_rate_M5mono_25x40_norow0_timeout_localfinish_2026*/summary.csv")}
    for c in (5, 20, 50):
        srcs[float(c)] = latest(f"team_eval/results/all_rate_M5mono_25x40_norow0_timeout_localfinish_sw{c}_*/summary.csv")
    data = {C: pooled(p, "mobilenet_v3_large") for C, p in srcs.items()}
    Cs = sorted(data)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for ax, key, lab in zip(axes, ("mean_ms", "p99_ms"), ("mean latency (ms)", "p99 latency (ms)")):
        for n, col in FINAL.items():
            ys = [float(data[C][n][key]) for C in Cs]
            ax.plot(Cs, ys, color=col, marker="o", ms=4.5, mec="white", mew=1.2, label=n)
        ys = [float(data[C]["best_fixed(train)"][key]) for C in Cs]
        if key == "mean_ms":
            ax.plot(Cs, ys, color=MUTED, ls="--", lw=1.2, label="best_fixed(train)")
        ax.set_xticks(Cs); ax.set_xlabel("switch cost C per cut change (ms)"); ax.set_ylabel(lab)
    axes[0].legend(loc="upper left")
    bf99 = float(data[Cs[0]]["best_fixed(train)"]["p99_ms"])
    axes[1].annotate(f"best_fixed(train) p99 = {bf99:.1f} at every C", (0.02, 0.96), xycoords="axes fraction",
                     fontsize=6.5, color=INK2, va="top")
    fig.suptitle("Switch-cost sensitivity, Exp 1, MobileNetV3-Large, all folds. Measured partition switch: "
                 "preload <=0.7 ms, reload 6-14 ms, recompile 53-209 ms", fontsize=7.5, color=INK2, y=1.03)
    save(fig, "fig3_switch_cost", list(srcs.values()))


# ---------------------------------------------------------------- fig 4
def fig4():
    folder = None
    for f in sorted(glob.glob(str(REPO / "q2_live/results/extra_*")), reverse=True):
        rs = [json.loads(l) for l in open(Path(f) / "runs.jsonl")]
        if len({r["bw_target"] for r in rs if r["exp"] == "B"}) >= 6:
            folder = Path(f); break
    if folder is None:
        print("fig4_q2_spread: skipped (no 6-rate x 5-run folder yet)"); return
    B = [r for r in rs if r["exp"] == "B"]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for j, (m, c, lab) in enumerate((("mobilenet_v3_large", "input", "MobileNetV3 / input"),
                                     ("resnet18", "layer2", "ResNet-18 / layer2"))):
        bws = sorted({r["bw_target"] for r in B if r["model"] == m})
        mid, lo, hi = [], [], []
        for bw in bws:
            e = [r["error_pct"] for r in B if r["model"] == m and r["split"] == c and r["bw_target"] == bw]
            mid.append(st.median(e)); lo.append(st.median(e) - min(e)); hi.append(max(e) - st.median(e))
        ax.errorbar(bws, mid, yerr=[lo, hi], color=SERIES[j], marker="o", ms=4, mec="white", mew=1.0,
                    capsize=2.5, lw=1.4, label=lab)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xscale("log"); ax.set_xlabel("target bandwidth (Mb/s)"); ax.set_ylabel("(measured - predicted) / predicted (%)")
    ax.legend(loc="upper right")
    ax.set_title("Q2: live harness vs prediction, 1x/1x, RTT 20 ms\nmedian of 5 runs, bars = min-max", loc="left", fontsize=7.5)
    save(fig, "fig4_q2_spread", [folder / "runs.jsonl"])


# ---------------------------------------------------------------- fig 5
def fig5():
    folder = latest("live_policy/results/mobilenet_v3_large_car_*")
    if folder is None or not (folder / "steps.csv").exists():
        print("fig5_live_timeline: skipped (no live_policy run yet)"); return
    rows = list(csv.DictReader(open(folder / "steps.csv")))
    tr = sorted({r["trace"] for r in rows})[0]
    g = {p: [r for r in rows if r["policy"] == p and r["trace"] == tr] for p in ("oracle(model)", LIVE_POL)}
    order = ["all_local", "features13_17", "features7_13", "features4_7", "features2_4", "features0_2", "input"]
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.2, 1.2]})
    steps = [int(r["step"]) for r in g[LIVE_POL]]
    axes[0].step(steps, [float(r["bw_mbps"]) for r in g[LIVE_POL]], where="post", color=INK2, lw=1.2)
    axes[0].set_ylabel("bandwidth\n(Mb/s)")
    for j, p in enumerate(("oracle(model)", LIVE_POL)):
        axes[1].step([int(r["step"]) for r in g[p]], [order.index(r["cut"]) + (0.12 if j else -0.12) for r in g[p]],
                     where="post", color=(INK if j == 0 else SERIES[0]), lw=1.4, label=p)
    axes[1].set_yticks(range(len(order))); axes[1].set_yticklabels(order, fontsize=6.5)
    axes[1].set_ylabel("cut"); axes[1].legend(loc="upper right", ncol=2)
    axes[2].plot(steps, [float(r["measured_ms"]) for r in g[LIVE_POL]], color=SERIES[0], lw=1.4, label=f"{LIVE_POL} measured (live)")
    axes[2].plot(steps, [float(r["predicted_ms"]) for r in g[LIVE_POL]], color=MUTED, lw=1.2, ls="--", label="scenario-model prediction")
    axes[2].set_yscale("log"); axes[2].set_ylabel("latency (ms)"); axes[2].set_xlabel("request (1 per trace second)")
    axes[2].legend(loc="upper right")
    meta = json.loads((folder / "meta.json").read_text())
    fig.suptitle(f"Live harness, {tr}: device 25x (sleep-padded), server 1x (M5), RTT 20 ms", fontsize=7.5, color=INK2, y=1.0)
    save(fig, "fig5_live_timeline", [folder / "steps.csv"])


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
