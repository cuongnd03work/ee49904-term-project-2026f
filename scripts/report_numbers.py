#!/usr/bin/env python3
"""Compute auxiliary statistics cited in the final report from repository traces, profiles, and results.

Stdlib only. Reads directly from `data/traces/`, `profiles/`, `results/main_lomo7030_{nchw,nhwc}/`,
and `results/ablations/{nchw,nhwc}/`.

Usage:
    python3 scripts/report_numbers.py
"""
from __future__ import annotations

import bisect
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.run_q1_q2_regimes import build_lines, solve_lines  # noqa: E402
from src.policies.cost_model import load_belgian_traces, load_profile  # noqa: E402


def acf(x: list[float], k: int) -> float:
    m = st.mean(x)
    d = [a - m for a in x]
    denom = sum(a * a for a in d)
    if denom <= 0:
        return 0.0
    return sum(d[i] * d[i + k] for i in range(len(d) - k)) / denom


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _overall_row(rows: list[dict[str, str]], policy: str, scope: str = "all_folds", model: str = "mobilenet_v3_large") -> dict[str, str]:
    return next(
        r for r in rows
        if r["model"] == model and r["scope"] == scope and r["rtt_ms"] == "pooled" and r["policy"] == policy
    )


def _fold_win_counts(by_fold_rows: list[dict[str, str]], pol: str, model: str = "mobilenet_v3_large") -> dict[str, int]:
    folds: dict[str, dict[str, dict[str, str]]] = {}
    for r in by_fold_rows:
        if r["model"] == model and r["rtt_ms"] == "pooled":
            folds.setdefault(r["fold"], {})[r["policy"]] = r
    bf = "best_fixed(train)"
    g = lambda row, k: float(row[k])  # noqa: E731
    return {
        "n": len(folds),
        "mean_lower": sum(g(v[pol], "mean_ms") < g(v[bf], "mean_ms") for v in folds.values()),
        "miss_lower": sum(g(v[pol], "deadline_miss_pct") < g(v[bf], "deadline_miss_pct") for v in folds.values()),
        "p99_lower": sum(g(v[pol], "p99_ms") < g(v[bf], "p99_ms") - 0.5 for v in folds.values()),
        "p99_higher": sum(g(v[pol], "p99_ms") > g(v[bf], "p99_ms") + 0.5 for v in folds.values()),
        "p95_higher": sum(g(v[pol], "p95_ms") > g(v[bf], "p95_ms") for v in folds.values()),
    }


def setup_and_q1() -> None:
    traces = load_belgian_traces(ROOT / "data" / "traces", drop_row0=True)
    allv = sorted(x for tr in traces.values() for x in tr.bws)
    q = lambda p: allv[int(p * (len(allv) - 1))]  # noqa: E731
    print("== Setup / Q1: traces (row 0 dropped)")
    print(f"traces {len(traces)}, samples {len(allv)}, x3 RTTs {3 * len(allv)}")
    print(f"pooled median {st.median(allv):.1f} Mb/s; p5-p95 {q(0.05):.1f}-{q(0.95):.1f} Mb/s")
    print(f"median per-trace lag-1 ACF {st.median(acf(tr.bws, 1) for tr in traces.values()):.2f}")
    print(f"median per-trace lag-30 ACF {st.median(acf(tr.bws, 30) for tr in traces.values()):.2f}")

    prof = load_profile(ROOT / "profiles", "nchw", "mobilenet_v3_large")["splits"]
    regs = solve_lines(build_lines(prof, "mobilenet_v3_large", 20.0, 25.0, 40.0, frozenset(), None))
    bounds = [r["bw_hi_mbps"] for r in regs if r["bw_hi_mbps"] is not None]
    print(f"MobileNetV3 boundaries, Q1 paper cost model, RTT 20 ms: {bounds}")

    runs: list[int] = []
    for tr in traces.values():
        reg = [bisect.bisect(bounds, x) for x in tr.bws]
        n = 1
        for a, c in zip(reg, reg[1:]):
            if a == c:
                n += 1
            else:
                runs.append(n)
                n = 1
        runs.append(n)
    print(
        f"regime persistence: median {st.median(runs)} s, mean {st.mean(runs):.1f} s, "
        f"single-sample visits {100 * sum(r == 1 for r in runs) / len(runs):.0f}%"
    )


def profile_spread() -> None:
    print("\n== Setup: monotonic stage profile spread")
    for lay in ("nchw", "nhwc"):
        for m in ("mobilenet_v3_large", "resnet18"):
            doc = load_profile(ROOT / "profiles", lay, m)
            sp = doc.get("stage_spread_ms_min_med_max", {})
            if not sp:
                continue
            r = {n: (v[2] / v[0] if v[0] else 0.0, v[1] / v[0] if v[0] else 0.0) for n, v in sp.items()}
            worst = max(r, key=lambda n: r[n][0])
            print(
                f"{lay.upper()} {m}: max stage spread (max/min) {r[worst][0]:.2f}x at {worst}, "
                f"median/min there {r[worst][1]:.2f}"
            )


def extension_a_stats() -> None:
    pols = ("exp_tmo", "exp_lat", "exp_lat_cvar")
    for lay in ("nchw", "nhwc"):
        main_dir = ROOT / "results" / f"main_lomo7030_{lay}"
        if not (main_dir / "summary_overall.csv").exists():
            continue
        ov = _read_csv(main_dir / "summary_overall.csv")
        bf_rows = _read_csv(main_dir / "summary_by_fold.csv")
        print(f"\n== Extension A Main ({lay.upper()}, 25 folds, MobileNetV3-Large)")
        orc = float(_overall_row(ov, "oracle")["mean_ms"])
        bf = _overall_row(ov, "best_fixed(train)")
        tmo = float(_overall_row(ov, "exp_tmo")["mean_ms"])
        print(
            f"best_fixed(train): mean {float(bf['mean_ms']):.1f}, p95 {float(bf['p95_ms']):.1f}, "
            f"p99 {float(bf['p99_ms']):.1f} ms"
        )
        print(f"dynamic regret of exp_tmo: ({tmo:.1f} - {orc:.1f}) / {orc:.1f} = {100 * (tmo - orc) / orc:.1f}% (gap {tmo - orc:.1f} ms)")
        for pol in ("best_fixed(train)", "best_fixed(hindsight)") + pols:
            vals = [float(_overall_row(ov, pol, scope=f"seed:seed{i}")["mean_ms"]) for i in range(5)]
            print(f"seed-to-seed SD of pooled mean, {pol}: {st.stdev(vals):.1f} ms")
        for pol in pols:
            r = _overall_row(ov, pol)
            w = _fold_win_counts(bf_rows, pol)
            print(
                f"{pol}: mean {float(r['mean_ms']):.1f} ({float(r['vs_bf_train_pct']):+.2f}%), "
                f"p95 {float(r['p95_ms']):.1f}, p99 {float(r['p99_ms']):.1f}, miss {float(r['deadline_miss_pct']):.2f}%, "
                f"lower mean {w['mean_lower']}/{w['n']}, lower miss {w['miss_lower']}/{w['n']}, "
                f"p99 lower {w['p99_lower']}/{w['n']}, p99 higher {w['p99_higher']}/{w['n']}"
            )

        # Ablation Exp 2 (no timeout) and Switch Cost if present
        abl_root = ROOT / "results" / "ablations" / lay
        a2 = abl_root / "A2_no_timeout"
        if (a2 / "summary_overall.csv").exists():
            print(f"\n== Extension A Exp 2 / A2_no_timeout ({lay.upper()})")
            ov2 = _read_csv(a2 / "summary_overall.csv")
            bf2 = _read_csv(a2 / "summary_by_fold.csv")
            b = _overall_row(ov2, "best_fixed(train)")
            print(f"best_fixed(train): mean {float(b['mean_ms']):.1f}, p95 {float(b['p95_ms']):.1f}, p99 {float(b['p99_ms']):.1f} ms")
            for pol in pols:
                r = _overall_row(ov2, pol)
                cuts = json.loads(r["cuts_count_json"])
                share = 100.0 * cuts.get("all_local", 0) / max(1, sum(cuts.values()))
                w = _fold_win_counts(bf2, pol)
                print(
                    f"{pol}: mean {float(r['mean_ms']):.1f} ({float(r['vs_bf_train_pct']):+.1f}%), "
                    f"p95 {float(r['p95_ms']):.1f}, p99 {float(r['p99_ms']):.1f}, miss {float(r['deadline_miss_pct']):.2f}%, "
                    f"all_local {share:.1f}%, lower mean {w['mean_lower']}/{w['n']}"
                )

        sw_dirs = [(c, abl_root / f"A4_switch_cost_C{c}") for c in (5, 10, 20, 50)]
        if any((d / "summary_overall.csv").exists() for _, d in sw_dirs):
            print(f"\n== Extension A Switch Cost A4 ({lay.upper()})")
            for c, d in sw_dirs:
                if not (d / "summary_overall.csv").exists():
                    continue
                ovc = _read_csv(d / "summary_overall.csv")
                bf_m = float(_overall_row(ovc, "best_fixed(train)")["mean_ms"])
                parts = []
                for pol in pols:
                    r = _overall_row(ovc, pol)
                    parts.append(f"{pol} {float(r['mean_ms']):.1f} ms ({float(r['vs_bf_train_pct']):+.2f}%, miss {float(r['deadline_miss_pct']):.2f}%)")
                print(f"C={c} ms: best fixed {bf_m:.1f} ms; " + ", ".join(parts))


if __name__ == "__main__":
    setup_and_q1()
    profile_spread()
    extension_a_stats()
