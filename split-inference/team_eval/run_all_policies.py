#!/usr/bin/env python3
"""
All team policies (Kyuhee, Cuong, Nghia) in ONE loop, with ONE latency model (Kyuhee's
Scenario.realized_parts, --link rate|trace), ONE tuning rule (mean latency on the fold's training
traces, all RTTs pooled), and ONE set of metrics (run_policy_eval.summarize + deadline miss%).

  Kyuhee : last, ema, hm, robust_hm (+ last+probe0 ablation)      — starter/adaptive_policies.py
  Cuong  : exp_lat, exp_lat_cvar, exp_tmo                         — cuong_policies.py
  Nghia  : adaptive_p1, ans_ns (+ vanilla_ans baseline)           — origin/Nghia src/policy/*

Run from split-inference/team_eval (see README.md):
    $SPLIT_VENV/bin/python run_all_policies.py                 # = Kyuhee's car run (rate, 25x/40x, RTT 5/20/50)
Grids are each author's own; Nghia's two-stage grids are reproduced from run_unified_lomo_benchmark.py.
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent          # split-inference/team_eval
REPO = HERE.parent                                # split-inference
NGHIA = REPO                                      # Nghia's code lives at split-inference/src, configs/
sys.path[:0] = [str(REPO / "starter"), str(HERE), str(REPO)]

from adaptive_policies import ALL_LOCAL, FixedPolicy, OraclePolicy, Scenario, make_policy  # noqa: E402
from run_policy_eval import percentile, summarize  # noqa: E402
import cuong_policies as CP  # noqa: E402
from src.policy.adaptive_policy import AdaptivePolicy  # noqa: E402
from src.policy.bandit_policy import ANSConfig, NonStationaryANSPolicy, make_vanilla_ans_policy  # noqa: E402
from src.policy.base import AdaptiveConfig, StepFeedback  # noqa: E402
from src.policy.cost_model import CostModel  # noqa: E402


class HystExpLat(CP.ExpectedLatencyPolicy):
    """Cuong's ExpectedLatencyPolicy + Nghia's relative hysteresis (src/policy/decision_engine.py):
    keep the current cut unless (T_curr - T_best) / T_curr >= theta, both predicted at the policy's
    effective bandwidth. Probes do not change the current cut. Added for the hysteresis ablation (--hyst)."""

    def __init__(self, theta, **kw):
        super().__init__(**kw)
        self.theta = theta
        self.name = self.name.replace("exp_lat", "exp_lat_hyst", 1) + f",th={theta:g}"

    def reset(self, sc):
        super().reset(sc)
        self.cur = None

    def decide(self, true_bw):
        eff = self.prior_eff_bw if self.last_bw is None else self.bin_eff_bw[CP.bisect.bisect_right(self.edges, self.last_bw)]
        best = self.sc.best(eff)
        if self.cur is not None and best != self.cur:
            t_cur, t_best = self.sc.latency(self.cur, eff), self.sc.latency(best, eff)
            if (t_cur - t_best) / max(t_cur, 1e-9) < self.theta:
                best = self.cur
        self.cur = best
        if best == ALL_LOCAL and self.probe_every and self.unobserved >= self.probe_every:
            self.probes += 1
            return self.sc.probe_cut
        return best


def cu_make(fam, probe_every, **kw):
    if fam.endswith("_hyst"):
        return HystExpLat(kw["theta"], n_bins=kw["n_bins"], probe_every=probe_every,
                          tail_weight=kw["tail_weight"], model_state=kw.get("model_state"))
    if fam == "exp_tmo":
        return CP.make_policy(
            fam, probe_every, **kw,
            timeout_on=TIMEOUT["on"],
            timeout_local_finish=TIMEOUT["local_finish"],
            timeout_ratio=TIMEOUT["ratio"],
            timeout_floor_ms=TIMEOUT["floor_ms"],
        )
    return CP.make_policy(fam, probe_every, **kw)

PROBE_MAX = 30
KY_FAMILIES = {"last": [{}], "ema": [{"alpha": round(a / 10, 1)} for a in range(1, 10)],
               "hm": [{"k": 5}, {"k": 20}], "robust_hm": [{"k": 5}]}
CU_FAMILIES = {"exp_lat": [{"n_bins": b, "tail_weight": 0.0} for b in (10, 15, 20, 30)],
               "exp_lat_cvar": [{"n_bins": b, "tail_weight": 0.1} for b in (10, 15, 20, 30)],
               "exp_tmo": [{"n_bins": b, "tail_weight": 0.05} for b in (10, 15, 20, 30)]}
HYST_THETAS = (0.05, 0.08, 0.12)   # = Nghia's adaptive_p1 stage-1 grid for hysteresis_theta (p1_stage1)
HYST_FAMILIES = {f"{f}_hyst": [{"n_bins": b, "tail_weight": w, "theta": th} for b in (10, 15, 20, 30) for th in HYST_THETAS]
                 for f, w in (("exp_lat", 0.0), ("exp_lat_cvar", 0.1))}
PROFILE_SETS = {   # (Kyuhee/Cuong layout, Nghia layout)
    "team": (REPO / "profiles", HERE / "profiles_nghia_format"),                    # per-cut medians (live harness)
    "monotonic": (HERE / "profiles_monotonic", HERE / "profiles_monotonic_nghia"),  # per-stage minima (kit splitlib, NCHW)
    "monotonic_nhwc": (HERE / "profiles_monotonic_nhwc", HERE / "profiles_monotonic_nhwc_nghia"),  # per-stage minima (NHWC)
}
PROF = {"set": "team"}


# ------------------------------------------------------------------ Nghia adapter
class NghiaWrap:
    """Runs a Nghia BaseSplitPolicy inside Kyuhee's loop; feedback comes from realized_parts."""

    def __init__(self, factory, name, model):
        self.factory, self.name, self.model = factory, name, model

    def reset(self, sc):
        self.sc, self.probes, self.i = sc, 0, 0
        cm = CostModel.load_json(PROFILE_SETS[PROF["set"]][1] / f"{self.model}_nchw_profile.json",
                                 device_slowdown=sc.ds, tail_speedup=sc.ts)
        self.pol = self.factory()
        self.pol.reset(cm, trace_meta={"trace_id": "t"})

    def decide(self, true_bw):
        d = self.pol.decide(self.i)
        if d.mode == "PROBE":
            self.probes += 1
        return d.split_point

    def observe_parts(self, c, p, i):
        ms = 1e-3
        self.pol.observe(StepFeedback(
            step_idx=i, split_point=c, nbytes_sent=int(p["bytes"]), t_dev_s=p["dev"] * ms, t_ser_s=p["ser"] * ms,
            t_wire_s=(p["transfer"] + p["rtt"] + p["deser"] + p["remote"]) * ms, t_deser_s=p["deser"] * ms,
            t_remote_s=p["remote"] * ms, t_rtt_s=p["rtt"] * ms, t_e2e_s=p["total"] * ms,
            timed_out=bool(p.get("timed_out", False))))
        self.i += 1


def p1_factory(cfg):
    return lambda: AdaptivePolicy(copy.deepcopy(cfg), name="adaptive_p1")


def p2_factory(cfg):
    return lambda: NonStationaryANSPolicy(copy.deepcopy(cfg), name="ans_ns")


def p1_base():
    b = AdaptiveConfig.from_json(NGHIA / "configs" / "adaptive_v1_default.json")
    b.estimator.bocpd_backend = "numpy"
    return b


def p2_base():
    b = ANSConfig.from_json(NGHIA / "configs" / "ans_v2_default.json")
    b.drift.bocpd_backend = "numpy"
    return b


def p1_stage1():
    out = []
    for a_lo, a_hi, lam, cp, th in itertools.product([0.15, 0.25, 0.35], [0.75, 0.85, 0.95], [30.0, 50.0, 80.0],
                                                    [0.40, 0.50, 0.65], [0.05, 0.08, 0.12]):
        c = p1_base()
        c.estimator.alpha_low, c.estimator.alpha_high, c.estimator.hazard_lam = a_lo, a_hi, lam
        c.estimator.cp_threshold, c.decision.hysteresis_theta = cp, th
        out.append(c)
    return out


def p1_stage2(base):
    out = []
    for lag, k in itertools.product([1, 2], [4, 6, 8]):
        c = copy.deepcopy(base)
        c.estimator.cp_lag, c.fallback.probe_k_min, c.fallback.probe_k_max = lag, k, max(10, 2 * k)
        out.append(c)
    return out


def p2_stage1():
    out = []
    for proxy, g, ucb, lam, th in itertools.product(["flops", "device_stage_ratio"], [0.75, 0.85, 0.92],
                                                   [0.002, 0.005, 0.015], [0.05, 0.15, 0.25], [0.05, 0.08, 0.12]):
        c = p2_base()
        c.features.tail_proxy, c.regressor.discount_gamma, c.decision.alpha_ucb = proxy, g, ucb
        c.regressor.ridge_lambda, c.decision.hysteresis_theta = lam, th
        out.append(c)
    return out


def p2_stage2(base):
    out = []
    for g_rst, cp, k in itertools.product([0.15, 0.25, 0.40], [0.40, 0.50, 0.65], [4, 6, 8]):
        c = copy.deepcopy(base)
        c.regressor.gamma_reset, c.drift.cp_threshold = g_rst, cp
        c.fallback.probe_k_min, c.fallback.probe_k_max = k, max(10, 2 * k)
        out.append(c)
    return out


def p1_label(c):
    return (f"a_lo={c.estimator.alpha_low},a_hi={c.estimator.alpha_high},lam={c.estimator.hazard_lam},"
            f"cp={c.estimator.cp_threshold},lag={c.estimator.cp_lag},theta={c.decision.hysteresis_theta},"
            f"k_min={c.fallback.probe_k_min}")


def p2_label(c):
    return (f"proxy={c.features.tail_proxy},gamma={c.regressor.discount_gamma},ucb={c.decision.alpha_ucb},"
            f"lam={c.regressor.ridge_lambda},theta={c.decision.hysteresis_theta},g_rst={c.regressor.gamma_reset},"
            f"cp={c.drift.cp_threshold},k_min={c.fallback.probe_k_min}")


# ------------------------------------------------------------------ simulation
TIMEOUT = {"on": False, "ratio": 2.5, "floor_ms": 250.0,     # Nghia: max(0.25 s, 2.5 x T_local)
           "local_finish": False}   # (a): after the abort the device finishes the rest of the model locally


def parts(sc, split, bws, i, link):
    """realized_parts + optional hard timeout, as in Nghia's src/env/scenario_env.py:
    if transfer+rtt+deser+remote exceeds the timeout, the request is aborted at the timeout
    (latency = dev + ser + timeout, no result) and the client observes bytes / timeout."""
    p = sc.realized_parts(split, bws, i, link)
    p["timed_out"] = False
    if TIMEOUT["on"] and split != ALL_LOCAL:
        t_local = sc.latency(ALL_LOCAL, 1.0)
        tmo = max(TIMEOUT["floor_ms"], TIMEOUT["ratio"] * t_local)
        wire = p["transfer"] + p["rtt"] + p["deser"] + p["remote"]
        if wire > tmo:
            # remaining device work to still produce a result: all_local - what the device already ran
            finish = max(0.0, t_local - p["dev"]) if TIMEOUT["local_finish"] else 0.0
            p = {**p, "transfer": tmo, "rtt": 0.0, "deser": 0.0, "remote": 0.0, "timed_out": True,
                 "local_finish": finish, "total": p["dev"] + p["ser"] + tmo + finish,
                 "obs_bw": p["bytes"] * 8.0 / (tmo / 1000.0) / 1e6}
    return p


SWITCH = {"ms": 0.0}   # sensitivity: latency added to a request whose cut differs from the previous request's


def run(policy, sc, bws, link):
    policy.reset(sc)
    lat, cuts, dns = [], [], []
    prev = None
    for i, bw in enumerate(bws):
        t0 = time.perf_counter_ns()
        c = policy.decide(bw)
        dns.append(time.perf_counter_ns() - t0)
        if isinstance(policy, OraclePolicy):          # clairvoyant: lowest realized latency
            c = min(sc.splits, key=lambda s: parts(sc, s, bws, i, link)["total"])
        p = parts(sc, c, bws, i, link)
        # switch cost (an assumption, swept as a sensitivity): charged to the request at the new cut,
        # probes included. Not fed back to the policy as bandwidth. The oracle still picks the lowest
        # per-request latency, so with a switch cost it is no longer a lower bound.
        sw = SWITCH["ms"] if (prev is not None and c != prev) else 0.0
        lat.append(p["total"] + sw)
        cuts.append(c)
        prev = c
        if hasattr(policy, "observe_parts"):
            policy.observe_parts(c, p, i)
        else:
            policy.observe(c, p["obs_bw"])
    return {"lat": lat, "cuts": cuts, "decide_ns": dns, "probes": getattr(policy, "probes", 0)}


G = {}


def init(state):
    G.update(state)
    TIMEOUT.update(state.get("timeout", {}))
    SWITCH.update(state.get("switch", {}))
    PROF.update(state.get("prof", {}))
    OBJ.update(state.get("obj", {}))


ONLY = {"names": None}   # --only: tune/evaluate just these policies (references oracle/best_fixed/fix:* always run)


def want(name):
    return ONLY["names"] is None or name in ONLY["names"]


OBJ = {"kind": "mean"}   # mean = pooled mean ms (default); composite = Nghia's tuning score (--objective composite)


def episode_composite(lat, cuts, olat, t_local):
    """Nghia's per-episode terms (src/run_unified_lomo_benchmark.py::_run_our_tuning_episode_fast):
    relative regret vs the oracle's summed latency, miss = latency > deadline (= 1.0 x all_local, his
    deadline_ratio) or timed out (a timed-out request here always exceeds all_local), switch rate per request pair."""
    reg = (sum(lat) - sum(olat)) / sum(olat)
    miss = sum(x > t_local + 1e-9 for x in lat) / len(lat)
    sw = sum(a != b for a, b in zip(cuts, cuts[1:])) / max(1, len(cuts) - 1)
    return reg + 0.5 * miss + 0.1 * sw     # weights as in his code (line 539); no cited source for 0.5 / 0.1


def train_mean(make):
    """Tuning objective. mean: pooled mean ms over all train requests and RTTs.
    composite: average over (train trace x RTT) episodes of Nghia's score (each episode weighted equally)."""
    tot = cnt = 0
    for r in G["rtts"]:
        sc = G["scs"][r]
        for name, bws in G["train"].items():
            x = run(make(), sc, bws, G["link"])
            if OBJ["kind"] == "composite":
                tot += episode_composite(x["lat"], x["cuts"], G["olat"][(r, name)], G["t_local"])
                cnt += 1
            else:
                tot += sum(x["lat"])
                cnt += len(x["lat"])
    return tot / cnt


def task(t):
    kind, key, payload = t
    if kind == "ky":
        fam, params, p = payload
        return key, train_mean(lambda: make_policy(fam, p, **params))
    if kind == "cu":
        fam, params, p = payload
        st_kind = "exp_tmo" if fam == "exp_tmo" else "exp_lat"
        st = G["cu_states"][(st_kind, params["n_bins"], params["tail_weight"])]
        return key, train_mean(lambda: cu_make(fam, p, **params, model_state=st))
    if kind in ("p1", "p2"):
        cfg = payload
        fac = p1_factory(cfg) if kind == "p1" else p2_factory(cfg)
        return key, train_mean(lambda: NghiaWrap(fac, kind, G["model"]))
    raise ValueError(kind)


def pmap(ex, tasks):
    return dict(ex.map(task, tasks, chunksize=1))


def tune_fold(model, profile, train, rtts, ds, ts, link, workers, owners=("kyuhee", "cuong", "nghia")):
    scs = {r: Scenario(profile, r, ds, ts) for r in rtts}
    cu_states = {}
    if "cuong" in owners:
        for fam, plist in CU_FAMILIES.items():
            st_kind = "exp_tmo" if fam == "exp_tmo" else "exp_lat"
            for p in plist:
                k = (st_kind, p["n_bins"], p["tail_weight"])
                if k not in cu_states:
                    if st_kind == "exp_tmo":
                        cu_states[k] = CP.TimeoutAwareExpectedLatencyPolicy.fit_state(train, n_bins=p["n_bins"])
                    else:
                        cu_states[k] = CP.ExpectedLatencyPolicy.fit_state(
                            train, n_bins=p["n_bins"], tail_weight=p["tail_weight"])
    state = {"model": model, "scs": scs, "train": train, "rtts": rtts, "link": link, "cu_states": cu_states,
             "timeout": dict(TIMEOUT), "prof": dict(PROF), "switch": dict(SWITCH), "obj": dict(OBJ),
             "t_local": scs[rtts[0]].latency(ALL_LOCAL, 1.0)}
    if OBJ["kind"] == "composite":
        state["olat"] = {(r, n): run(OraclePolicy(), scs[r], b, link)["lat"] for r in rtts for n, b in train.items()}
    tuned = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=(state,)) as ex:
        # Kyuhee + Cuong: params x probe_every, widened while the optimum sits on the upper edge
        for owner_key, kind, fams in (("kyuhee", "ky", KY_FAMILIES), ("cuong", "cu", CU_FAMILIES)):
            if owner_key not in owners:
                continue
            for fam, plist in fams.items():
                lo, hi, best = (0 if kind == "cu" else 1), PROBE_MAX, None
                while True:
                    res = pmap(ex, [(kind, (i, p), (fam, prm, p)) for i, prm in enumerate(plist)
                                    for p in range(lo, hi + 1)])
                    for (i, p), m in res.items():
                        if best is None or m < best[0]:
                            best = (m, plist[i], p)
                    if best[2] < hi:
                        break
                    lo, hi = hi + 1, hi * 2
                tuned[fam] = {"params": best[1], "probe_every": best[2], "train_mean_ms": round(best[0], 3)}
                print(f"    [{model}] {fam:13s} {best[1]} probe{best[2]}  train mean {best[0]:.2f}", flush=True)
        # Nghia: two-stage grids, same objective (mean)
        if "nghia" in owners:
            for kind, s1, s2, lab in (("p1", p1_stage1, p1_stage2, p1_label), ("p2", p2_stage1, p2_stage2, p2_label)):
                if not want("adaptive_p1" if kind == "p1" else "ans_ns"):
                    continue
                c1 = s1()
                r1 = pmap(ex, [(kind, i, c) for i, c in enumerate(c1)])
                b1 = min(r1, key=r1.get)
                c2 = s2(c1[b1])
                r2 = pmap(ex, [(kind, i, c) for i, c in enumerate(c2)])
                b2 = min(r2, key=r2.get)
                cfg = c2[b2]
                name = "adaptive_p1" if kind == "p1" else "ans_ns"
                tuned[name] = {"cfg": cfg, "params": lab(cfg), "train_mean_ms": round(r2[b2], 3)}
                print(f"    [{model}] {name:13s} {lab(cfg)}  train mean {r2[b2]:.2f}", flush=True)
    fixed_train = {}
    for r in rtts:
        if OBJ["kind"] == "composite":
            t_loc = scs[r].latency(ALL_LOCAL, 1.0)
            means = {}
            for c in profile:
                sc_ = []
                for n, b in train.items():
                    x = run(FixedPolicy(c), scs[r], b, link)
                    sc_.append(episode_composite(x["lat"], x["cuts"], state["olat"][(r, n)], t_loc))
                means[c] = sum(sc_) / len(sc_)
        else:
            means = {c: sum(sum(run(FixedPolicy(c), scs[r], b, link)["lat"]) for b in train.values()) for c in profile}
        fixed_train[r] = min(means, key=means.get)
    return scs, cu_states, tuned, fixed_train


def evaluate(model, profile, test, scs, cu_states, tuned, fixed_train, link, owners=("kyuhee", "cuong", "nghia")):
    groups = {}
    for r, sc in scs.items():
        for tr, bws in test.items():
            orc = run(OraclePolicy(), sc, bws, link)
            fixed = {c: run(FixedPolicy(c), sc, bws, link) for c in profile}
            hb = min(fixed, key=lambda c: sum(fixed[c]["lat"]))
            res = {"oracle": orc, "best_fixed(train)": fixed[fixed_train[r]], "best_fixed(hindsight)": fixed[hb],
                   **{f"fix:{c}": v for c, v in fixed.items()}}
            if "kyuhee" in owners:
                for fam in KY_FAMILIES:
                    t = tuned[fam]
                    res[fam] = run(make_policy(fam, t["probe_every"], **t["params"]), sc, bws, link)
                if want("last+probe0"):
                    res["last+probe0"] = run(make_policy("last", 0), sc, bws, link)
            if "cuong" in owners:
                for fam in CU_FAMILIES:
                    t = tuned[fam]
                    st_kind = "exp_tmo" if fam == "exp_tmo" else "exp_lat"
                    st = cu_states[(st_kind, t["params"]["n_bins"], t["params"]["tail_weight"])]
                    res[fam] = run(cu_make(fam, t["probe_every"], **t["params"], model_state=st), sc, bws, link)
            if "nghia" in owners:
                if want("adaptive_p1"):
                    res["adaptive_p1"] = run(NghiaWrap(p1_factory(tuned["adaptive_p1"]["cfg"]), "p1", model), sc, bws, link)
                if want("ans_ns"):
                    res["ans_ns"] = run(NghiaWrap(p2_factory(tuned["ans_ns"]["cfg"]), "p2", model), sc, bws, link)
                if want("vanilla_ans"):
                    van = make_vanilla_ans_policy(p2_base(), name="vanilla_ans")
                    res["vanilla_ans"] = run(NghiaWrap(lambda: copy.deepcopy(van), "van", model), sc, bws, link)
            for name, x in res.items():
                g = groups.setdefault((r, name), {"lat": [], "olat": [], "hlat": [], "cuts": [], "pairs": [],
                                                   "dns": [], "probes": 0})
                g["lat"] += x["lat"]; g["olat"] += orc["lat"]; g["hlat"] += fixed[hb]["lat"]
                g["cuts"] += x["cuts"]; g["pairs"].append((x["cuts"], orc["cuts"]))
                g["dns"] += x["decide_ns"]; g["probes"] += x["probes"]
    return groups


OWNER = {"last": "Kyuhee", "ema": "Kyuhee", "hm": "Kyuhee", "robust_hm": "Kyuhee", "last+probe0": "Kyuhee(ablation)",
         "exp_lat": "Cuong", "exp_lat_cvar": "Cuong", "exp_tmo": "Cuong", "exp_lat_hyst": "Cuong+hyst", "exp_lat_cvar_hyst": "Cuong+hyst", "adaptive_p1": "Nghia", "ans_ns": "Nghia",
         "vanilla_ans": "Nghia(baseline)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mobilenet_v3_large,resnet18")
    ap.add_argument("--folds", default="car", help="comma-separated modes, or 'all' for the 6-fold LOMO")
    ap.add_argument("--rtts", default="5,20,50")
    ap.add_argument("--ds", type=float, default=25.0)
    ap.add_argument("--ts", type=float, default=40.0)
    ap.add_argument("--link", choices=["rate", "trace"], default="rate")
    ap.add_argument("--profile-set", choices=list(PROFILE_SETS), default="team",
                    help="team = profiles/*.json (per-cut medians); monotonic = per-stage minima (build_monotonic_profile.py)")
    ap.add_argument("--timeout", action="store_true",
                    help="hard timeout for every policy: abort at max(0.25 s, 2.5 x T_local) (Nghia's rule)")
    ap.add_argument("--timeout-local-finish", action="store_true",
                    help="with --timeout: an aborted request also pays the rest of the model on the device "
                         "(all_local - device time already spent), so every request still yields a result")
    ap.add_argument("--drop-row0", action="store_true",
                    help="drop the first row of every trace (Nghia's no_row0); default keeps it")
    ap.add_argument("--switch-cost", type=float, default=0.0,
                    help="sensitivity: ms added to every request whose cut differs from the previous one (default 0)")
    ap.add_argument("--hyst", action="store_true",
                    help="ablation: also tune/evaluate exp_lat_hyst and exp_lat_cvar_hyst (Cuong + Nghia's relative hysteresis)")
    ap.add_argument("--test-trace", type=Path, default=None,
                    help="stress test: tune on ALL Belgian traces, test on this trace file (e.g. ../traces/random_0_100_10k.csv)")
    ap.add_argument("--split-7030", default=None, metavar="SEEDS",
                    help="instead of leave-one-mode-out: per seed (e.g. 0,1,2,3,4), a trace-level random split stratified "
                         "by mobility mode, round(0.3 n) test traces per mode (at least 1), the rest train")
    ap.add_argument("--lomo-7030", default=None, metavar="SEEDS",
                    help="leave-one-mode-out + 70/30: per seed, hold out the same round(0.3 n) traces per mode as "
                         "--split-7030 (at least 1). Fold (seed, f): test = every trace of mode f + the held-out 30%% of "
                         "the other 5 modes; train = the other 70%% of the other 5 modes")
    ap.add_argument("--objective", choices=["mean", "composite"], default="mean",
                    help="tuning objective for EVERY policy: mean = pooled mean ms; composite = Nghia's "
                         "rel_regret + 0.5 x miss_rate + 0.1 x switch_rate, averaged over (trace, RTT) episodes")
    ap.add_argument("--owners", default="kyuhee,cuong,nghia",
                    help="comma-separated subset of policy owners to run: kyuhee, cuong, nghia (default: all three)")
    ap.add_argument("--workers", type=int, default=max(1, min(9, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--lomo-modes", default=None, metavar="MODES",
                    help="with --lomo-7030: keep only the folds whose held-out mode is listed (e.g. car). "
                         "Per-fold results are unchanged; the pooled rows then cover these folds only")
    ap.add_argument("--only", default=None, metavar="POLICIES",
                    help="comma-separated policies to tune and evaluate (e.g. exp_tmo); oracle and best_fixed always run. "
                         "Default: all. Other policies' results are unchanged by this option (deterministic simulator)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    owners = tuple(x.strip().lower() for x in a.owners.split(",") if x.strip())
    rtts = [float(x) for x in a.rtts.split(",")]
    traces = {}
    for p in sorted((REPO / "traces").glob("report_*.csv")):
        with p.open() as f:
            traces[p.name] = [float(r["bw_mbps"]) for r in csv.DictReader(f)]
    if a.drop_row0:
        traces = {k: v[1:] for k, v in traces.items()}
    PROF["set"] = a.profile_set
    OBJ["kind"] = a.objective
    if a.hyst:
        CU_FAMILIES.update(HYST_FAMILIES)
    if a.only:
        ONLY["names"] = set(a.only.split(","))
        for fams in (KY_FAMILIES, CU_FAMILIES):
            for k in [k for k in fams if k not in ONLY["names"]]:
                del fams[k]
    stress = None
    if a.test_trace:
        with a.test_trace.open() as f:
            stress = {a.test_trace.name: [float(r["bw_mbps"]) for r in csv.DictReader(f)]}
        a.folds = "stress"
    split_test, lomo_part = {}, {}

    def held_out_30(seed):
        import random
        rng, test_names = random.Random(int(seed)), []
        for mode in sorted({k.split("_")[1] for k in traces}):
            names = sorted(k for k in traces if k.split("_")[1] == mode)
            rng.shuffle(names)
            test_names += names[:max(1, round(0.3 * len(names)))]
        return sorted(test_names)

    if a.lomo_7030:
        for seed in a.lomo_7030.split(","):
            h = held_out_30(seed)
            for mode in sorted({k.split("_")[1] for k in traces}):
                if a.lomo_modes and mode not in a.lomo_modes.split(","):
                    continue
                unseen = sorted(k for k in traces if k.split("_")[1] == mode)
                seen30 = [k for k in h if k.split("_")[1] != mode]
                split_test[f"seed{seed}_{mode}"] = sorted(unseen + seen30)
                lomo_part[f"seed{seed}_{mode}"] = {"unseen_mode": unseen, "seen_mode_30": seen30}
        a.folds = "lomo7030_" + a.lomo_7030.replace(",", "") + (f"_{a.lomo_modes.replace(',', '-')}" if a.lomo_modes else "")
    if a.split_7030:
        import random
        for seed in a.split_7030.split(","):
            rng, test_names = random.Random(int(seed)), []
            for mode in sorted({k.split("_")[1] for k in traces}):
                names = sorted(k for k in traces if k.split("_")[1] == mode)
                rng.shuffle(names)
                test_names += names[:max(1, round(0.3 * len(names)))]
            split_test[f"seed{seed}"] = sorted(test_names)
        a.folds = "7030_" + a.split_7030.replace(",", "")
    TIMEOUT["on"] = a.timeout or a.timeout_local_finish
    TIMEOUT["local_finish"] = a.timeout_local_finish
    SWITCH["ms"] = a.switch_cost
    owners_tag = "" if set(owners) == {"kyuhee", "cuong", "nghia"} else "_" + "-".join(owners)
    prof_tag = {"team": "", "monotonic": "mono", "monotonic_nhwc": "mononhwc"}[a.profile_set]
    a.out = a.out or HERE / "results" / (f"{a.folds.replace(',', '-')}_{a.link}_M5{prof_tag}_{a.ds:g}x{a.ts:g}"
                                        + ("_norow0" if a.drop_row0 else "") + (("_timeout_localfinish" if a.timeout_local_finish else "_timeout") if TIMEOUT["on"] else "") + (f"_sw{a.switch_cost:g}" if a.switch_cost else "") + ("_hyst" if a.hyst else "") + ("_objcomp" if a.objective == "composite" else "") + owners_tag + (f"_only-{a.only.replace(',', '-')}" if a.only else "") + time.strftime("_%Y%m%d_%H%M%S"))
    a.out.mkdir(parents=True, exist_ok=True)
    rows, lines = [], []

    def log(s):
        print(s, flush=True); lines.append(s)

    log(f"=== all team policies · M5 profiles ({a.profile_set}) · {a.ds:g}x/{a.ts:g}x · link={a.link} · RTT {rtts} · folds {a.folds} "
        f"· row0={'dropped' if a.drop_row0 else 'kept'} · timeout={('on+local_finish' if a.timeout_local_finish else 'on') if TIMEOUT['on'] else 'off'} · switch_cost={a.switch_cost:g} ms · hyst={'on' if a.hyst else 'off'} · objective={a.objective}"
        + (f" · stress test={a.test_trace.name}, train = all {len(traces)} Belgian traces" if stress else "") + " ===")
    modes = sorted({k.split("_")[1] for k in traces})
    folds = modes if a.folds == "all" else (list(split_test) if split_test else a.folds.split(","))
    tuned_log = {}
    if lomo_part:
        for fold in folds:
            u, s30 = lomo_part[fold]["unseen_mode"], lomo_part[fold]["seen_mode_30"]
            n_train = len(traces) - len(u) - len(s30)
            log(f"  split {fold}: test {len(u) + len(s30)} = unseen mode {len(u)} + seen-mode 30% {len(s30)} "
                f"({', '.join(k.replace('report_', '').replace('.csv', '') for k in s30)}); train {n_train}")

    def emit(model, label, groups, t_local, ft_desc, tuned):
        mean = lambda xs: sum(xs) / len(xs)
        for r in rtts:
            names = sorted({n for (rr, n) in groups if rr == r and not n.startswith("fix:")},
                           key=lambda n: mean(groups[(r, n)]["lat"]))
            log(f"\n  [{model} · {label} · RTT {r:g} ms · best_fixed(train)={ft_desc(r)}]")
            log(f"  {'policy':<22}{'owner':<17}{'mean':>8}{'p95':>8}{'p99':>9}{'dynReg':>8}{'dyn%':>7}"
                f"{'statReg':>8}{'vsTrain%':>9}{'miss%':>7}{'sw/100':>7}{'probes':>7}{'det%':>6}{'delay':>6}{'dec_us':>8}")
            bft = mean(groups[(r, "best_fixed(train)")]["lat"])
            for n in names:
                g = groups[(r, n)]
                st = summarize(g["lat"], g["olat"], g["hlat"], g["cuts"], g["pairs"], g["dns"], g["probes"])
                miss = 100 * sum(x > t_local + 1e-9 for x in g["lat"]) / len(g["lat"])
                vs_train = 100 * (st["mean_ms"] - bft) / bft
                log(f"  {n:<22}{OWNER.get(n, 'reference'):<17}{st['mean_ms']:8.1f}{st['p95_ms']:8.1f}{st['p99_ms']:9.1f}"
                    f"{st['regret_dyn_ms']:8.1f}{st['regret_dyn_pct']:7.1f}{st['regret_static_ms']:8.1f}{vs_train:9.1f}"
                    f"{miss:7.2f}{st['switch_per_100']:7.1f}{st['probes']:7d}{st['detected_pct']:6.1f}"
                    f"{str(st['delay_median']):>6}{st['decide_us_p99']:8.1f}")
                rows.append({"model": model, "fold": label, "rtt_ms": r, "policy": n, "owner": OWNER.get(n, "reference"),
                             "vs_best_fixed_train_pct": round(vs_train, 2), "deadline_miss_pct": round(miss, 2),
                             "tuned": json.dumps({k: v for k, v in tuned.get(n, {}).items() if k != "cfg"}),
                             **{k: v for k, v in st.items() if k != "cuts_used"}, "cuts_used": json.dumps(st["cuts_used"])})
        names = {n for (_, n) in groups if not n.startswith("fix:")}
        pooled = {}
        for n in names:
            g = {"lat": [], "olat": [], "hlat": [], "cuts": [], "pairs": [], "dns": [], "probes": 0}
            for r in rtts:
                x = groups[(r, n)]
                for k in ("lat", "olat", "hlat", "cuts", "pairs", "dns"):
                    g[k] += x[k]
                g["probes"] += x["probes"]
            pooled[n] = g
        o_m, bt_m, bh_m = (mean(pooled[k]["lat"]) for k in ("oracle", "best_fixed(train)", "best_fixed(hindsight)"))
        log(f"\n  [{model} · {label} · pooled over RTT {rtts}]")
        log(f"  | Policy | Author | Pooled Mean (ms) | p99 (ms) | Dyn Regret% | Gain vs BF(train) | "
            f"Gain vs BF(hind) | Miss% | Sw/100 | Replan p99 (us) |")
        log("  |---|---|---|---|---|---|---|---|---|---|")
        ref = ["oracle", "best_fixed(hindsight)", "best_fixed(train)"]
        rest = sorted((n for n in names if n not in ref), key=lambda n: mean(pooled[n]["lat"]))
        for n in ref + rest:
            g = pooled[n]
            st = summarize(g["lat"], g["olat"], g["hlat"], g["cuts"], g["pairs"], g["dns"], g["probes"])
            m = st["mean_ms"]
            miss = 100 * sum(x > t_local + 1e-9 for x in g["lat"]) / len(g["lat"])
            rp = 0.0 if n.startswith("best_fixed") else st["decide_us_p99"]
            log(f"  | {n} | {OWNER.get(n, 'Ref')} | {m:.2f} | {st['p99_ms']:.1f} | {100 * (m - o_m) / o_m:+.2f}% | "
                f"{100 * (bt_m - m) / bt_m:+.2f}% | {100 * (bh_m - m) / bh_m:+.2f}% | {miss:.2f}% | "
                f"{st['switch_per_100']:.2f} | {rp:.1f} |")
            rows.append({"model": model, "fold": label, "rtt_ms": "pooled", "policy": n,
                         "owner": OWNER.get(n, "Ref"), "vs_best_fixed_train_pct": round(100 * (m - bt_m) / bt_m, 2),
                         "deadline_miss_pct": round(miss, 2),
                         "tuned": json.dumps({k: v for k, v in tuned.get(n, {}).items() if k != "cfg"}),
                         **{k: v for k, v in st.items() if k != "cuts_used"}, "cuts_used": json.dumps(st["cuts_used"])})

    for model in a.models.split(","):
        profile = json.loads((PROFILE_SETS[PROF["set"]][0] / f"{model}.json").read_text())["splits"]
        merged, ft_all = {}, {}
        part_merged = {"unseen_mode": {}, "seen_mode_30": {}}
        seed_merged = {}

        def add_into(dst, groups):
            for key, g in groups.items():
                m = dst.setdefault(key, {"lat": [], "olat": [], "hlat": [], "cuts": [], "pairs": [], "dns": [], "probes": 0})
                for k in ("lat", "olat", "hlat", "cuts", "pairs", "dns"):
                    m[k] += g[k]
                m["probes"] += g["probes"]

        for fold in folds:
            if stress:
                train, test = traces, stress
            elif split_test:
                test = {k: traces[k] for k in split_test[fold]}
                train = {k: v for k, v in traces.items() if k not in test}
            else:
                train = {k: v for k, v in traces.items() if k.split("_")[1] != fold}
                test = {k: v for k, v in traces.items() if k.split("_")[1] == fold}
            t0 = time.time()
            log(f"\n######## {model} · test={fold} ({len(test)} traces) · train {len(train)} traces")
            scs, cu_states, tuned, fixed_train = tune_fold(model, profile, train, rtts, a.ds, a.ts, a.link, a.workers, owners=owners)
            t_local = scs[rtts[0]].latency(ALL_LOCAL, 1.0)
            if lomo_part:
                groups = {}
                for part in ("unseen_mode", "seen_mode_30"):
                    pt = {k: test[k] for k in lomo_part[fold][part]}
                    pg = evaluate(model, profile, pt, scs, cu_states, tuned, fixed_train, a.link, owners=owners)
                    add_into(groups, pg)
                    add_into(part_merged[part], pg)
                add_into(seed_merged.setdefault(fold.split("_")[0], {}), groups)
            else:
                groups = evaluate(model, profile, test, scs, cu_states, tuned, fixed_train, a.link, owners=owners)
            emit(model, f"test={fold}", groups, t_local, lambda r: fixed_train[r], tuned)
            tuned_clean = {k: {kk: vv for kk, vv in v.items() if kk != "cfg"} for k, v in tuned.items()}
            tuned_log.setdefault(model, {})[fold] = {"tuned": tuned_clean, "test_traces": sorted(test),
                                                     "train_traces": sorted(train),
                                                     **({"test_parts": lomo_part[fold]} if lomo_part else {}),
                                                     "best_fixed_train": {str(r): c for r, c in fixed_train.items()}}
            log(f"\n  tuned: " + "; ".join(f"{k}={v}" for k, v in tuned_clean.items()))
            log(f"  fold time {time.time() - t0:.0f} s")
            add_into(merged, groups)
            for r, c in fixed_train.items():
                ft_all.setdefault(r, []).append(f"{fold}:{c}")
        if len(folds) > 1:
            if lomo_part:
                ft = lambda r: f"{len(folds)} per-fold choices"
                for sd, g in seed_merged.items():
                    log(f"\n######## {model} · {sd}: all 6 modes (each test set = unseen mode + seen-mode 30%)")
                    emit(model, f"{sd} all modes", g, t_local, ft, {})
                log(f"\n######## {model} · ALL FOLDS · unseen-mode part only (every trace of the held-out mode; "
                    f"each trace once per seed)")
                emit(model, "all folds · unseen mode", part_merged["unseen_mode"], t_local, ft, {})
                log(f"\n######## {model} · ALL FOLDS · seen-mode 30% part only (held-out traces of modes that "
                    f"were tuned on; each held-out trace is tested in 5 folds per seed)")
                emit(model, "all folds · seen-mode 30%", part_merged["seen_mode_30"], t_local, ft, {})
                log(f"\n######## {model} · ALL FOLDS ({len(folds)} folds = seeds x modes; both parts)")
            elif split_test:
                n_tr = sum(len(v) for v in split_test.values())
                log(f"\n######## {model} · ALL FOLDS ({len(folds)} seeds of a 70/30 split, {n_tr} test traces in total; "
                    f"a trace can be tested under several seeds)")
            else:
                n_tr = sum(1 for k in traces if k.split("_")[1] in folds)
                log(f"\n######## {model} · ALL FOLDS ({len(folds)} folds, {n_tr} test traces, each tested once)")
            emit(model, f"all {len(folds)} folds", merged, t_local, lambda r: ", ".join(ft_all[r]), {})
    (a.out / "tuned.json").write_text(json.dumps(tuned_log, indent=1, default=str))
    with (a.out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    log(f"Saved {a.out}")


if __name__ == "__main__":
    main()
