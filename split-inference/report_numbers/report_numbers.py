#!/usr/bin/env python3
"""Numbers in the final report that were computed outside the run scripts.

Run from anywhere:  python3 split-inference/report_numbers/report_numbers.py
Stdlib only. Reads the Belgian traces (traces/), the frozen profiles (team_eval/profiles_monotonic*),
the earlier per-cut profile (profiles/) and the team_eval result folders cited in the report.
Output of the run used for the report: report_numbers_output.txt (same folder).
"""
import bisect
import csv
import glob
import json
import statistics as st
import sys
from pathlib import Path

SI = Path(__file__).resolve().parents[1]          # split-inference/
RES = SI / "team_eval" / "results"


def traces(drop_row0=True):
    out = {}
    for p in sorted(glob.glob(str(SI / "traces" / "report_*.csv"))):
        v = [float(r["bw_mbps"]) for r in csv.DictReader(open(p))]
        out[Path(p).stem] = v[1:] if drop_row0 else v
    return out


def acf(x, k):
    m = st.mean(x)
    d = [a - m for a in x]
    return sum(d[i] * d[i + k] for i in range(len(d) - k)) / sum(a * a for a in d)


def setup_and_q1():
    T = traces()
    allv = sorted(x for v in T.values() for x in v)
    q = lambda p: allv[int(p * (len(allv) - 1))]
    print("== Setup / Q1: traces (row 0 dropped)")
    print(f"traces {len(T)}, samples {len(allv)}, x3 RTTs {3 * len(allv)}")
    print(f"pooled median {st.median(allv):.1f} Mb/s; p5-p95 {q(.05):.1f}-{q(.95):.1f} Mb/s")
    print(f"median per-trace lag-1 ACF {st.median(acf(v, 1) for v in T.values()):.2f}")
    print(f"median per-trace lag-30 ACF {st.median(acf(v, 30) for v in T.values()):.2f}")

    # Q1 reference cost model (numel x 4 B, no ser/deser) on the frozen NCHW profile, as in Fig. 1;
    # the same boundaries are in results/q1_q2/q1_q2_item4.json ("Q1 paper model") on the Nghia branch.
    sys.path.insert(0, str(SI / "q1_regimes"))
    from q2_item4_frozen import lines
    from run_q1_regimes import envelope
    bnds, _, _ = envelope(lines("mobilenet_v3_large", "NCHW", 20.0, set(), None), 20.0)
    B = [round(b[0], 3) for b in bnds]
    print(f"MobileNetV3 boundaries, Q1 reference cost model, RTT 20 ms: {B}")
    runs = []
    for v in T.values():
        reg = [bisect.bisect(B, x) for x in v]
        n = 1
        for a, c in zip(reg, reg[1:]):
            if a == c:
                n += 1
            else:
                runs.append(n)
                n = 1
        runs.append(n)
    print(f"regime persistence: median {st.median(runs)} s, mean {st.mean(runs):.1f} s, "
          f"single-sample visits {100 * sum(r == 1 for r in runs) / len(runs):.0f}%")


def pooled_25(run_glob, model="mobilenet_v3_large"):
    """Step-weighted pooling over the non-bicycle test folds (exact for mean, miss, switches)."""
    d = glob.glob(str(RES / run_glob))
    assert len(d) == 1, (run_glob, d)
    acc = {}
    for x in csv.DictReader(open(Path(d[0]) / "summary.csv")):
        if x["model"] != model or not x["fold"].startswith("test=") or "bicycle" in x["fold"] or x["rtt_ms"] == "pooled":
            continue
        n = int(x["steps"])
        a = acc.setdefault(x["policy"], [0, 0.0, 0.0, 0.0])
        a[0] += n
        a[1] += n * float(x["mean_ms"])
        a[2] += n * float(x["deadline_miss_pct"])
        a[3] += n * float(x["switch_per_100"])
    return {p: (a[1] / a[0], a[2] / a[0], a[3] / a[0], a[0]) for p, a in acc.items()}


def switch_cost():
    print("\n== Ext A, cost of re-planning (R7): 30-fold runs re-pooled over the 25 non-bicycle folds")
    for c in (5, 20, 50):
        r = pooled_25(f"lomo7030_01234_rate_M5mono_25x40_norow0_timeout_localfinish_sw{c}_only-exp_lat-exp_lat_cvar-exp_tmo_*")
        bf = r["best_fixed(train)"][0]
        line = ", ".join(f"{p} {m:.1f} ms ({100 * (m / bf - 1):+.2f}%, miss {miss:.2f}%)"
                         for p, (m, miss, _, _) in r.items() if p in ("exp_tmo", "exp_lat", "exp_lat_cvar"))
        print(f"C={c} ms: best fixed {bf:.1f} ms; {line}; requests {r['best_fixed(train)'][3]}")


def per_fold():
    print("\n== Ext A, per-fold comparison exp_tmo vs best fixed (R4, Exp. 1)")
    d = glob.glob(str(RES / "lomo7030_01234_bus-car-foot-train-tram_rate_M5mono_25x40_norow0_timeout_localfinish_*_220025"))[0]
    f = {}
    for x in csv.DictReader(open(Path(d) / "summary.csv")):
        if x["model"] == "mobilenet_v3_large" and x["fold"].startswith("test=") and x["rtt_ms"] == "pooled":
            f.setdefault(x["fold"], {})[x["policy"]] = x
    t, b = "exp_tmo", "best_fixed(train)"
    g = lambda r, k: float(r[k])
    print(f"folds {len(f)}")
    print(f"mean lower {sum(g(v[t], 'mean_ms') < g(v[b], 'mean_ms') for v in f.values())}")
    print(f"miss lower {sum(g(v[t], 'deadline_miss_pct') < g(v[b], 'deadline_miss_pct') for v in f.values())}")
    print(f"p99 lower {sum(g(v[t], 'p99_ms') < g(v[b], 'p99_ms') - 0.5 for v in f.values())}, "
          f"p99 higher {sum(g(v[t], 'p99_ms') > g(v[b], 'p99_ms') + 0.5 for v in f.values())}")
    print(f"p95 higher {sum(g(v[t], 'p95_ms') > g(v[b], 'p95_ms') for v in f.values())}")


def profiles():
    print("\n== Setup: monotonic stage profile")
    old = json.loads((SI / "profiles/resnet18.json").read_text())
    dev = {k: round(v.get("dev_ms", 0), 2) for k, v in old["splits"].items() if k in ("layer4", "all_local")}
    print("earlier per-cut profile (profiles/resnet18.json), ResNet-18 device ms:", dev)
    for lay, d in (("NCHW", "profiles_monotonic"), ("NHWC", "profiles_monotonic_nhwc")):
        for m in ("mobilenet_v3_large", "resnet18"):
            j = json.loads((SI / "team_eval" / d / f"{m}.json").read_text())
            sp = j.get("stage_spread_ms_min_med_max", {})
            if not sp:
                continue
            r = {n: (v[2] / v[0] if v[0] else 0, v[1] / v[0] if v[0] else 0) for n, v in sp.items()}
            worst = max(r, key=lambda n: r[n][0])
            print(f"{lay} {m}: max stage spread (max/min) {r[worst][0]:.2f}x at {worst}, "
                  f"median/min there {r[worst][1]:.2f}")


if __name__ == "__main__":
    setup_and_q1()
    profiles()
    switch_cost()
    per_fold()
