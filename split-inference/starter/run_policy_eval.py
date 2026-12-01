#!/usr/bin/env python3
"""
Extension A — adaptive split policies on the Belgian 4G/LTE traces, scenario model,
leave-one-mobility-mode-out cross-validation.

    $SPLIT_VENV/bin/python run_policy_eval.py
    $SPLIT_VENV/bin/python run_policy_eval.py --models resnet18 --rtts 20

Design (each choice and its basis):
  * Cost: frozen M5 profiles (../profiles/*.json, freeze_profile.py) × scenario 25x/40x (team).
  * Traces: the 40 Belgian 4G/LTE traces (../traces/report_*.csv). random_0_100_10k is excluded:
    its samples are i.i.d. (lag-1 autocorrelation 0.00), so no causal policy can predict from it.
  * Split: leave-one-mobility-mode-out. For each of the 6 modes, tune on the other 5 modes and test
    on the held-out one, so every trace is tested exactly once and always on a mode the policy was
    not tuned on (acceptance clause 1, "conditions not seen before"). No split ratio or seed.
  * Tuning: each family's parameters minimise the mean latency pooled over the training traces and
    all RTTs. Grids: ema alpha 0.1..0.9 step 0.1 (approved); hm k in {5, 20} and robust_hm k=5
    (papers, see adaptive_policies.py); probe_every 1..30, widened while the optimum sits on the
    upper edge, so the data — not the grid — decides it.
  * Baselines (BRIEF §4 A): every fixed cut, best_fixed(train) = the fixed cut chosen on the
    fold's training traces, best_fixed(hindsight) = best fixed cut per test trace, oracle.
    Ablation: last+probe0 (no probing) shows the all_local blindness.
  * Regret, per request: dynamic = policy − oracle; static = policy − best fixed cut of that trace
    in hindsight. Both in ms; % of the oracle mean is a secondary, cross-model view.
  * Detection delay (approved definition): when the oracle's cut changes at step t to c, the number
    of steps until the policy also picks c, within that oracle regime; otherwise "missed".
  * Re-planning cost (clause 3): wall-clock time of each decide() call.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from adaptive_policies import ALL_LOCAL, ExpectedLatencyPolicy, FixedPolicy, OraclePolicy, Scenario, make_policy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FAMILIES = {
    "last": [{}],
    "ema": [{"alpha": round(a / 10, 1)} for a in range(1, 10)],
    "hm": [{"k": 5}, {"k": 20}],
    "robust_hm": [{"k": 5}],
    "exp_lat": [{"n_bins": b, "tail_weight": 0.0} for b in (10, 15, 20, 30)],
    "exp_lat_cvar": [{"n_bins": b, "tail_weight": 0.1} for b in (10, 15, 20, 30)],
}
PROBE_MAX = 30


def percentile(sorted_vals, p):              # same nearest-rank rule as run_trace_eval.py
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def load_trace(path: Path) -> list[float]:
    with path.open(encoding="utf-8") as f:
        return [float(r["bw_mbps"]) for r in csv.DictReader(f)]


def simulate(policy, sc: Scenario, bws: list[float]) -> dict:
    policy.reset(sc)
    lat, cuts, dns = [], [], []
    for bw in bws:
        t0 = time.perf_counter_ns()
        c = policy.decide(bw)
        dns.append(time.perf_counter_ns() - t0)
        lat.append(sc.latency(c, bw))
        cuts.append(c)
        policy.observe(c, None if c == ALL_LOCAL else bw)
    return {"lat": lat, "cuts": cuts, "decide_ns": dns, "probes": policy.probes}


def detection(cuts: list[str], oracle_cuts: list[str]) -> tuple[int, list[int]]:
    """(number of oracle regime changes, delays of the ones the policy caught within the regime)"""
    events, delays = 0, []
    n = len(oracle_cuts)
    t = 1
    while t < n:
        if oracle_cuts[t] != oracle_cuts[t - 1]:
            events += 1
            c, end = oracle_cuts[t], t
            while end < n and oracle_cuts[end] == c:
                end += 1
            d = next((d for d in range(end - t) if cuts[t + d] == c), None)
            if d is not None:
                delays.append(d)
            t = end
        else:
            t += 1
    return events, delays


def summarize(lat, oracle_lat, hind_lat, cuts, oracle_cuts_list, dns, probes) -> dict:
    s = sorted(lat)
    n = len(lat)
    om = sum(oracle_lat) / n
    dyn = sum(a - b for a, b in zip(lat, oracle_lat)) / n
    sta = sum(a - b for a, b in zip(lat, hind_lat)) / n
    sw = sum(1 for i in range(1, n) if cuts[i] != cuts[i - 1])
    ev, dl = 0, []
    for cs, ocs in oracle_cuts_list:
        e, d = detection(cs, ocs)
        ev += e
        dl += d
    dl.sort()
    dn = sorted(dns)
    return {
        "steps": n, "mean_ms": round(sum(lat) / n, 3), "p50_ms": round(percentile(s, 50), 3),
        "p95_ms": round(percentile(s, 95), 3), "p99_ms": round(percentile(s, 99), 3),
        "regret_dyn_ms": round(dyn, 3), "regret_dyn_pct": round(100 * dyn / om, 2),
        "regret_static_ms": round(sta, 3),
        "switch_per_100": round(100 * sw / n, 2), "probes": probes,
        "oracle_changes": ev, "detected_pct": round(100 * len(dl) / ev, 1) if ev else 0.0,
        "delay_median": percentile(dl, 50) if dl else "", "delay_mean": round(sum(dl) / len(dl), 2) if dl else "",
        "decide_us_mean": round(sum(dn) / len(dn) / 1000, 2), "decide_us_p99": round(percentile(dn, 99) / 1000, 2),
        "cuts_used": dict(Counter(cuts).most_common()),
    }


def run_fold(job):
    """Tune on the training modes, evaluate on the held-out mode. One process per (model, mode)."""
    model, mode, profile, traces, rtts, ds, ts = job
    train = {k: v for k, v in traces.items() if k.split("_")[1] != mode}
    test = {k: v for k, v in traces.items() if k.split("_")[1] == mode}
    scs = {r: Scenario(profile, r, ds, ts) for r in rtts}

    def train_mean(make):
        tot = cnt = 0
        for r in rtts:
            for bws in train.values():
                lat = simulate(make(), scs[r], bws)["lat"]
                tot += sum(lat); cnt += len(lat)
        return tot / cnt

    tuned = {}
    fitted_states = {}
    for fam, params_list in FAMILIES.items():
        is_prob = fam in ("exp_lat", "exp_lat_cvar")
        if is_prob:
            for params in params_list:
                key = (fam, params["n_bins"], params["tail_weight"])
                fitted_states[key] = ExpectedLatencyPolicy.fit_state(
                    train, n_bins=params["n_bins"], tail_weight=params["tail_weight"]
                )
        best, hi, lo = None, PROBE_MAX, (0 if is_prob else 1)
        while True:
            for params in params_list:
                extra = {"model_state": fitted_states[(fam, params["n_bins"], params["tail_weight"])]} if is_prob else {}
                for p in range(lo, hi + 1):
                    m = train_mean(lambda: make_policy(fam, p, **params, **extra))
                    if best is None or m < best[0]:
                        best = (m, params, p)
            if best[2] < hi:                    # optimum inside the range → done
                break
            lo, hi = hi + 1, hi * 2             # optimum on the edge → widen
        tuned[fam] = {"params": best[1], "probe_every": best[2], "train_mean_ms": round(best[0], 3)}

    fixed_train = {}
    for r in rtts:
        means = {c: sum(sum(simulate(FixedPolicy(c), scs[r], b)["lat"]) for b in train.values())
                 for c in profile}
        fixed_train[r] = min(means, key=means.get)

    rows = []
    for r in rtts:
        sc = scs[r]
        policies = [FixedPolicy(c) for c in profile]
        for f, t in tuned.items():
            extra = {"model_state": fitted_states[(f, t["params"]["n_bins"], t["params"]["tail_weight"])]} if f in ("exp_lat", "exp_lat_cvar") else {}
            policies.append(make_policy(f, t["probe_every"], **t["params"], **extra))
        policies += [make_policy("last", 0)]                       # ablation: no probing
        for tr, bws in test.items():
            orc = simulate(OraclePolicy(), sc, bws)
            fixed = {c: simulate(FixedPolicy(c), sc, bws) for c in profile}
            hb = min(fixed, key=lambda c: sum(fixed[c]["lat"]))
            res = {"oracle": orc, **{f"fix:{c}": v for c, v in fixed.items()}}
            for pol in policies[len(profile):]:
                res[pol.name] = simulate(pol, sc, bws)
            res[f"best_fixed(train)"] = {**fixed[fixed_train[r]]}
            res["best_fixed(hindsight)"] = fixed[hb]
            for name, x in res.items():
                rows.append({"model": model, "fold_mode": mode, "rtt_ms": r, "trace": tr, "policy": name,
                             "tuned_as": json.dumps(tuned[name.split("(")[0].split("+")[0]])
                             if name.split("(")[0].split("+")[0] in tuned and name != "last+probe0" else "",
                             "fixed_cut": fixed_train[r] if name == "best_fixed(train)" else
                             (hb if name == "best_fixed(hindsight)" else ""),
                             "_lat": x["lat"], "_cuts": x["cuts"], "_dns": x["decide_ns"],
                             "_probes": x["probes"], "_olat": orc["lat"], "_ocuts": orc["cuts"],
                             "_hlat": fixed[hb]["lat"]})
    return model, mode, tuned, fixed_train, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="resnet18,mobilenet_v3_large")
    ap.add_argument("--rtts", default="5,20,50")
    ap.add_argument("--device-slowdown", type=float, default=25.0)
    ap.add_argument("--tail-speedup", type=float, default=40.0)
    ap.add_argument("--profiles", type=Path, default=ROOT / "profiles")
    ap.add_argument("--traces", type=Path, default=ROOT / "traces")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    rtts = [float(x) for x in a.rtts.split(",") if x.strip()]
    traces = {p.name: load_trace(p) for p in sorted(a.traces.glob("report_*.csv"))}
    modes = sorted({k.split("_")[1] for k in traces})
    out = a.out or ROOT / "results" / f"policy_eval_{datetime.datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)

    jobs = []
    for m in models:
        prof = json.loads((a.profiles / f"{m}.json").read_text())["splits"]
        jobs += [(m, mode, prof, traces, rtts, a.device_slowdown, a.tail_speedup) for mode in modes]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(run_fold, jobs))
    print(f"{len(jobs)} folds done in {time.time() - t0:.0f} s")

    report, tuned_all, per_trace, pooled = [], {}, [], []

    def log(s=""):
        print(s, flush=True); report.append(s)

    log(f"=== LOMO policy eval · Belgian 4G/LTE {len(traces)} traces · {a.device_slowdown:g}x/{a.tail_speedup:g}x "
        f"· RTT {rtts} ===")
    for model, mode, tuned, fixed_train, rows in results:
        tuned_all.setdefault(model, {})[mode] = {"tuned": tuned, "best_fixed_train": {str(k): v for k, v in fixed_train.items()}}
        for r in rows:
            st = summarize(r["_lat"], r["_olat"], r["_hlat"], r["_cuts"], [(r["_cuts"], r["_ocuts"])],
                           r["_dns"], r["_probes"])
            per_trace.append({k: v for k, v in r.items() if not k.startswith("_")} | st)

    # pool every test step (each trace appears once, in its own fold)
    for model in models:
        log(f"\n######## {model}")
        for mode in modes:
            t = tuned_all[model][mode]
            log(f"  fold test={mode:<8} tuned: " + "; ".join(
                f"{f} {v['params'] or ''} probe{v['probe_every']}" for f, v in t["tuned"].items())
                + f" | best_fixed(train) {t['best_fixed_train']}")
        for r_ms in rtts:
            groups: dict[str, dict] = {}
            for (model_, mode, tuned, ft, rows) in results:
                if model_ != model:
                    continue
                for r in rows:
                    if r["rtt_ms"] != r_ms:
                        continue
                    key = r["policy"]
                    if key.startswith(("last", "ema", "hm", "robust_hm", "exp_lat")) and key != "last+probe0":
                        key = key.split("(")[0].split("+")[0] + " (tuned/fold)"
                    g = groups.setdefault(key, {"lat": [], "olat": [], "hlat": [], "cuts": [], "pairs": [],
                                                "dns": [], "probes": 0})
                    g["lat"] += r["_lat"]; g["olat"] += r["_olat"]; g["hlat"] += r["_hlat"]
                    g["cuts"] += r["_cuts"]; g["pairs"].append((r["_cuts"], r["_ocuts"]))
                    g["dns"] += r["_dns"]; g["probes"] += r["_probes"]
            log(f"\n  [{model} · RTT {r_ms:g} ms · all 40 traces, each tested in its held-out fold · "
                f"{len(groups['oracle']['lat']):,} steps]")
            log(f"  {'policy':<24}{'mean':>8}{'p95':>9}{'p99':>9}{'dynReg':>8}{'dyn%':>7}{'statReg':>8}"
                f"{'sw/100':>7}{'probes':>7}{'det%':>6}{'delay':>6}{'dec_us':>7}")
            order = ["oracle", "best_fixed(hindsight)", "best_fixed(train)",
                     "exp_lat (tuned/fold)", "exp_lat_cvar (tuned/fold)",
                     "last (tuned/fold)", "ema (tuned/fold)", "hm (tuned/fold)",
                     "robust_hm (tuned/fold)", "last+probe0"]
            for name in order + sorted(k for k in groups if k not in order):
                g = groups[name]
                st = summarize(g["lat"], g["olat"], g["hlat"], g["cuts"], g["pairs"], g["dns"], g["probes"])
                pooled.append({"model": model, "rtt_ms": r_ms, "policy": name} | st)
                if name.startswith("fix:"):
                    continue
                log(f"  {name:<24}{st['mean_ms']:>8.1f}{st['p95_ms']:>9.1f}{st['p99_ms']:>9.1f}"
                    f"{st['regret_dyn_ms']:>8.1f}{st['regret_dyn_pct']:>7.1f}{st['regret_static_ms']:>8.1f}"
                    f"{st['switch_per_100']:>7.1f}{st['probes']:>7}{st['detected_pct']:>6.1f}"
                    f"{str(st['delay_median']):>6}{st['decide_us_mean']:>7.1f}")

    (out / "tuned.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()},
                                                "families": FAMILIES, "tuned": tuned_all}, indent=2))
    for name, rows in (("per_trace.csv", per_trace), ("pooled.csv", pooled)):
        with (out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({**r, "cuts_used": str(r["cuts_used"])})
    (out / "report.txt").write_text("\n".join(report) + "\n")
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
