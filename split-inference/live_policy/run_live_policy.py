#!/usr/bin/env python3
"""
Run split policies on the LIVE two-process harness along a bandwidth trace (Extension A, second
testbed; also the workshop demo).

Testbed: Nghia's LiveSocketEnv (src/env/live_socket_env.py, origin/Nghia c623d72, unmodified). It
drives the kit's unmodified `split_serve.py --role server` over loopback TCP. The kit's userspace
pacer emulates each request's bandwidth and the server sleeps the RTT. Tensors really go through
torch.save / torch.load.

Device emulation: at 1x/1x all_local always wins on the M5 (q2_live), so no policy would ever
switch. LiveSocketEnv's `emulate_device_slowdown` pads the device's measured head compute with
sleep up to DS times. The server runs at 1x on the M5. So this is a slow device (DS = 25, the team
scenario factor) with an M5-class edge server. It is **not** the 25x/40x scenario, and the sleep
padding is an emulation, not a physical phone.

Policies (the per-request loop is the same as team_eval/run_all_policies.run):
  oracle(model)      the cut with the lowest *predicted* latency at the request's true bandwidth.
                     A live oracle over realized latencies would need every cut run per request.
  best_fixed(train)  the train-fold best fixed cut, from the simulator run named in --tuned
  exp_lat, exp_lat_cvar   Cuong's policies, with the parameters from --tuned
  all_local          the fallback

Observation: after an offloaded request the policy sees bytes * 8 / transfer time, where transfer
= wire - RTT - remote - deser. That is the same passive estimate the kit's report uses.

    cd split-inference/live_policy
    ~/split-inference-venv/bin/python run_live_policy.py --tuned ../team_eval/results/<car 25x1 run>/tuned.json
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO / "starter"), str(REPO / "team_eval"), str(REPO)]

from adaptive_policies import ALL_LOCAL, FixedPolicy, OraclePolicy, Scenario  # noqa: E402
import cuong_policies as CP  # noqa: E402
from src.env.live_socket_env import LiveSocketEnv  # noqa: E402


def pct(xs, p):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))]   # = run_policy_eval.percentile


def load_traces(mode, max_steps, drop_row0=True):
    out = {}
    for p in sorted((REPO / "traces").glob(f"report_{mode}_*.csv")):
        with p.open() as f:
            v = [float(r["bw_mbps"]) for r in csv.DictReader(f)]
        v = v[1:] if drop_row0 else v
        out[p.name] = v[:max_steps] if max_steps else v
    return out


def make(name, tuned, fold, model, all_traces, test_mode):
    if name == "oracle(model)":
        return OraclePolicy()
    if name == "all_local":
        return FixedPolicy(ALL_LOCAL)
    t = tuned[model][fold]
    if name == "best_fixed(train)":
        return FixedPolicy(t["best_fixed_train"][next(iter(t["best_fixed_train"]))])
    prm = t["tuned"][name]
    train = {k: v for k, v in all_traces.items() if k.split("_")[1] != test_mode}
    stt = CP.ExpectedLatencyPolicy.fit_state(train, n_bins=prm["params"]["n_bins"],
                                             tail_weight=prm["params"]["tail_weight"])
    return CP.make_policy(name, prm["probe_every"], **prm["params"], model_state=stt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mobilenet_v3_large")
    ap.add_argument("--mode", default="car", help="test mobility mode (its traces are replayed)")
    ap.add_argument("--max-steps", type=int, default=100, help="requests per trace (0 = whole trace)")
    ap.add_argument("--rtt", type=float, default=20.0)
    ap.add_argument("--ds", type=float, default=25.0)
    ap.add_argument("--tuned", type=Path, required=True, help="tuned.json of a run_all_policies run with --ts 1 --rtts <rtt>")
    ap.add_argument("--policies", default="oracle(model),best_fixed(train),exp_lat,exp_lat_cvar,all_local")
    ap.add_argument("--port", type=int, default=8490)
    ap.add_argument("--verbose", action="store_true", help="print every request (demo)")
    a = ap.parse_args()

    profile = json.loads((REPO / "team_eval" / "profiles_monotonic" / f"{a.model}.json").read_text())["splits"]
    sc = Scenario(profile, a.rtt, a.ds, 1.0)
    tuned = json.loads(a.tuned.read_text())
    all_traces = {}
    for p in sorted((REPO / "traces").glob("report_*.csv")):
        with p.open() as f:
            all_traces[p.name] = [float(r["bw_mbps"]) for r in csv.DictReader(f)][1:]
    traces = load_traces(a.mode, a.max_steps)
    out = HERE / "results" / datetime.now().strftime(f"{a.model}_{a.mode}_ds{a.ds:g}_rtt{a.rtt:g}_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    (out / "meta.json").write_text(json.dumps({"argv": sys.argv[1:], "tuned": str(a.tuned),
                                               "traces": {k: len(v) for k, v in traces.items()},
                                               "params": {n: tuned[a.model][a.mode]["tuned"].get(n) for n in ("exp_lat", "exp_lat_cvar")},
                                               "best_fixed_train": tuned[a.model][a.mode]["best_fixed_train"]}, indent=1))
    rows = []
    with LiveSocketEnv(a.model, port=a.port, threads=4, emulate_device_slowdown=a.ds) as env:
        for name in a.policies.split(","):
            t0 = time.time()
            for tr, bws in traces.items():
                pol = make(name, tuned, a.mode, a.model, all_traces, a.mode)
                pol.reset(sc)
                for i, bw in enumerate(bws):
                    c = pol.decide(bw)
                    if isinstance(pol, OraclePolicy):
                        c = sc.best(bw)
                    fb = env.execute_raw(c, bw_mbps=bw, rtt_ms=a.rtt, step_idx=i, timeout_s=None)
                    obs = None
                    if c != ALL_LOCAL:
                        transfer = fb.t_wire_s - fb.t_rtt_s - fb.t_remote_s - fb.t_deser_s
                        obs = fb.nbytes_sent * 8 / max(transfer, 1e-6) / 1e6
                    pol.observe(c, obs)
                    r = dict(policy=name, trace=tr, step=i, bw_mbps=bw, cut=c,
                             measured_ms=round(fb.t_e2e_s * 1e3, 3), predicted_ms=round(sc.latency(c, bw), 3),
                             dev_ms=round(fb.t_dev_s * 1e3, 3), ser_ms=round(fb.t_ser_s * 1e3, 3),
                             wire_ms=round(fb.t_wire_s * 1e3, 3), remote_ms=round(fb.t_remote_s * 1e3, 3),
                             deser_ms=round(fb.t_deser_s * 1e3, 3), rtt_ms=round(fb.t_rtt_s * 1e3, 3),
                             obs_bw=None if obs is None else round(obs, 3))
                    rows.append(r)
                    if a.verbose:
                        print(f"{name:<18} {tr:<26} {i:4d} bw {bw:7.2f}  cut {c:<13} meas {r['measured_ms']:8.1f}  "
                              f"pred {r['predicted_ms']:8.1f}", flush=True)
            print(f"{name}: {time.time() - t0:.0f} s", flush=True)

    with (out / "steps.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    orc = {(r["trace"], r["step"]): r["measured_ms"] for r in rows if r["policy"] == "oracle(model)"}
    L = [f"# Live-harness policy run: {a.model}, {a.mode} traces, device {a.ds:g}x (sleep-padded), server 1x, RTT {a.rtt:g} ms\n",
         f"- traces: {len(traces)} × first {a.max_steps or 'all'} requests (row 0 dropped) = {len(orc) or len(rows) // len(a.policies.split(','))} requests per policy",
         f"- parameters and best_fixed(train) from `{a.tuned}` (fold {a.mode}, tuned in the simulator at {a.ds:g}x/1x)",
         "- measured = client end-to-end time on the live harness; predicted = scenario model (monotonic profile, same factors)\n",
         "| policy | mean meas | p95 | p99 | mean pred | meas/pred | vs oracle(model) | switches/100 | cuts used |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name in a.policies.split(","):
        g = [r for r in rows if r["policy"] == name]
        m = [r["measured_ms"] for r in g]; pdx = [r["predicted_ms"] for r in g]
        sw = sum(1 for x, y in zip(g, g[1:]) if x["trace"] == y["trace"] and x["cut"] != y["cut"])
        cuts = {}
        for r in g:
            cuts[r["cut"]] = cuts.get(r["cut"], 0) + 1
        vs = (st.mean(m) / st.mean(orc.values()) - 1) * 100 if orc else float("nan")
        L.append(f"| {name} | {st.mean(m):.1f} | {pct(m, 95):.1f} | {pct(m, 99):.1f} | {st.mean(pdx):.1f} | "
                 f"{st.mean(m) / st.mean(pdx):.3f} | {vs:+.1f}% | {100 * sw / max(1, len(g) - len(traces)):.1f} | "
                 f"{', '.join(f'{k}:{v}' for k, v in sorted(cuts.items(), key=lambda kv: -kv[1]))} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L)); print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
