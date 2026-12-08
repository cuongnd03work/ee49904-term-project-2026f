"""
Adaptive split policies for Extension A, and the scenario cost model they are priced with.

Information model (what a real device could know) — from BRIEF.md §4 A: "The only honest input to
the policy is what the client can measure — for example, the effective bandwidth of the requests
it has already sent."
  * The cut for request t is chosen from observations up to request t-1 only.
  * After request t the policy observes that transfer's effective bandwidth — only if it sent
    something. all_local sends nothing, so it observes nothing.
  * Probe (team-approved design): after `probe_every` consecutive unobserved requests, the next
    request is offloaded at the cut with the smallest payload instead of run locally. It is a real
    inference request, priced by the frozen profile like any other, so it hides no cost.
  * Oracle is the one non-causal policy: it is told the current bandwidth before deciding.

Cost model: identical to run_trace_eval.estimate_split_ms.

Estimators and their sources:
  last       — the last observed effective bandwidth (the BRIEF's input, used as is)
  ema(alpha) — the team plan (dataset/DATASET_PLAN.md); alpha has no published value, it is tuned
  hm(k)      — harmonic mean of the last k observations.
               k=5: Yin et al., SIGCOMM'15 §7.1 (RB/FastMPC)  https://dl.acm.org/doi/10.1145/2785956.2787486
               k=20: Jiang et al., CoNEXT'12 §3.4 (FESTIVE)     https://conferences.sigcomm.org/co-next/2012/eproceedings/conext/p97.pdf
  robust_hm  — hm(5) / (1 + max abs. percentage prediction error of the past 5): RobustMPC,
               Yin et al., SIGCOMM'15 §4.3 Thm. 1 and §7.1
  exp_lat    — Fugu-style probabilistic expected-latency policy (Yan et al., USENIX NSDI'20):
               https://www.usenix.org/conference/nsdi20/presentation/yan
               Because L(c, B) = A(c) + K(c)/B is linear in slowness 1/B (and strictly convex in B),
               minimizing E[L(c, B_t) | B_{t-1}] is exact by evaluating L(c, 1 / E[1/B_t | B_{t-1}]).
               Fits quantile-binned conditional inverse-bandwidth expectations strictly on the
               training traces of each LOMO fold (zero test leakage).
  exp_lat_cvar — Risk-averse extension minimizing (1 - w)*E[L] + w*CVaR_95[L] (w = 0.1) using the
               same conditional inverse-bandwidth distribution to tighten p99 tail latency.
  exp_tmo    — Timeout-aware probabilistic expected-latency + CVaR_95 policy (w = 0.05). Evaluates
               the exact piecewise timeout-capped cost L_tmo(c, B_t) over compressed conditional
               quantiles of P(B_t | B_{t-1}), precomputing a 1-D bin->cut table on reset() for
               O(log B) (~0.2 us) per-request decision time.
No hysteresis: the measured cost of switching cuts is ~0 (results/switch_cost_*.csv), so with a
free switch hysteresis can only delay a better choice. It is to be added only with evidence of a
non-zero switching cost.
"""
from __future__ import annotations

import bisect
from collections import deque

ALL_LOCAL = "all_local"


# ------------------------------------------------------------------ cost model
class Scenario:
    def __init__(self, profile: dict[str, dict], rtt_ms: float,
                 device_slowdown: float, tail_speedup: float):
        self.profile = profile
        self.splits = list(profile)
        self.rtt_ms = rtt_ms
        self.ds = device_slowdown
        self.ts = tail_speedup
        # the probe cut: the offloading cut with the fewest bytes on the wire
        self.probe_cut = min((s for s in self.splits if s != ALL_LOCAL),
                             key=lambda s: profile[s]["tx_bytes"])

    def latency(self, split: str, bw_mbps: float) -> float:
        e = self.profile[split]
        dev = e["dev_ms"] * self.ds
        if split == ALL_LOCAL:
            return dev
        link = (e["tx_bytes"] * 8.0) / (max(bw_mbps, 1e-6) * 1e6) * 1000.0 + self.rtt_ms
        return dev + e["ser_ms"] + link + e["deser_ms"] + e["remote_ms"] / max(self.ts, 1e-6)

    def best(self, bw_mbps: float) -> str:
        return min(self.splits, key=lambda s: self.latency(s, bw_mbps))


# ------------------------------------------------------------------ estimators
class LastSample:
    name = "last"

    def __init__(self):
        self.v = None

    def reset(self):
        self.v = None

    def update(self, x):
        self.v = x

    def value(self):
        return self.v

    def label(self):
        return "last"


class EMA:
    name = "ema"

    def __init__(self, alpha):
        self.alpha = alpha
        self.v = None

    def reset(self):
        self.v = None

    def update(self, x):
        self.v = x if self.v is None else self.alpha * x + (1 - self.alpha) * self.v

    def value(self):
        return self.v

    def label(self):
        return f"ema(a={self.alpha:g})"


class HarmonicMean:
    name = "hm"

    def __init__(self, k):
        self.k = k
        self.w: deque = deque(maxlen=k)

    def reset(self):
        self.w.clear()

    def update(self, x):
        self.w.append(max(x, 1e-6))

    def value(self):
        return len(self.w) / sum(1.0 / x for x in self.w) if self.w else None

    def label(self):
        return f"hm(k={self.k})"


class RobustHarmonicMean(HarmonicMean):
    name = "robust_hm"

    def __init__(self, k):
        super().__init__(k)
        self.err: deque = deque(maxlen=k)
        self.pred = None

    def reset(self):
        super().reset()
        self.err.clear()
        self.pred = None

    def update(self, x):
        if self.pred is not None:
            self.err.append(abs(self.pred - x) / max(x, 1e-6))
        super().update(x)
        self.pred = HarmonicMean.value(self)       # point prediction for the next transfer

    def value(self):
        hm = HarmonicMean.value(self)
        return None if hm is None else hm / (1.0 + (max(self.err) if self.err else 0.0))

    def label(self):
        return f"robust_hm(k={self.k})"


# ------------------------------------------------------------------ policies
class Policy:
    name = "policy"

    def reset(self, sc: Scenario):
        self.sc = sc
        self.probes = 0

    def decide(self, true_bw: float) -> str:          # true_bw is read by Oracle only
        raise NotImplementedError

    def observe(self, split: str, bw_obs: float | None):
        pass


class FixedPolicy(Policy):
    def __init__(self, split):
        self.split = split
        self.name = f"fix:{split}"

    def decide(self, true_bw):
        return self.split


class OraclePolicy(Policy):
    name = "oracle"

    def decide(self, true_bw):
        return self.sc.best(true_bw)


class EstimatorPolicy(Policy):
    """estimate bandwidth → cut with the lowest predicted latency; probe when blind."""

    def __init__(self, estimator, probe_every: int):
        self.est = estimator
        self.probe_every = probe_every          # 0 = never probe
        self.name = f"{estimator.label()}+probe{probe_every}"

    def reset(self, sc):
        super().reset(sc)
        self.est.reset()
        self.unobserved = 0

    def decide(self, true_bw):
        e = self.est.value()
        if e is None:                            # cold start: nothing observed yet → probe
            self.probes += 1
            return self.sc.probe_cut
        cut = self.sc.best(e)
        if cut == ALL_LOCAL and self.probe_every and self.unobserved >= self.probe_every:
            self.probes += 1
            return self.sc.probe_cut
        return cut

    def observe(self, split, bw_obs):
        if bw_obs is None:
            self.unobserved += 1
        else:
            self.est.update(bw_obs)
            self.unobserved = 0


class ExpectedLatencyPolicy(Policy):
    """
    Probabilistic Expected-Latency / Risk-Averse Policy (inspired by Fugu, Yan et al., NSDI'20).

    Instead of plugging a point bandwidth estimate into sc.best(hat_bw) — which ignores the
    convex 1/B latency explosion under sudden drops (Jensen's inequality) — this policy fits
    the empirical conditional distribution P(B_t | B_{t-1}) on the training traces using
    n_bins quantile bins of B_{t-1}. Because L(c, B) is affine in slowness s = 1/B,
      argmin_c E[L(c, B_t) | B_{t-1}] == sc.best(1 / E[1/B_t | B_{t-1}]).
    When tail_weight > 0, it blends mean slowness with CVaR_95 slowness:
      (1 - w) * E[1/B] + w * CVaR_95[1/B].
    """

    def __init__(self, n_bins: int = 20, probe_every: int = 4, tail_weight: float = 0.0,
                 model_state: dict | None = None):
        self.n_bins = n_bins
        self.probe_every = probe_every
        self.tail_weight = tail_weight
        prefix = "exp_lat_cvar" if tail_weight > 0 else "exp_lat"
        tw_str = f",w={tail_weight:g}" if tail_weight > 0 else ""
        self.name = f"{prefix}(b={n_bins}{tw_str})+probe{probe_every}"
        if model_state is not None:
            self.edges = model_state["edges"]
            self.bin_eff_bw = model_state["bin_eff_bw"]
            self.prior_eff_bw = model_state["prior_eff_bw"]
        else:
            self.edges = []
            self.bin_eff_bw = []
            self.prior_eff_bw = 1.0

    @staticmethod
    def fit_state(train_traces: dict[str, list[float]], n_bins: int = 20,
                  tail_weight: float = 0.0) -> dict:
        def _eff_bw(vals: list[float]) -> float:
            inv = sorted(1.0 / max(b, 1e-6) for b in vals)
            mean_inv = sum(inv) / len(inv)
            if tail_weight <= 0.0:
                return 1.0 / mean_inv
            k0 = int(0.95 * len(inv))
            tail = inv[k0:] or [inv[-1]]
            cvar_inv = sum(tail) / len(tail)
            return 1.0 / ((1.0 - tail_weight) * mean_inv + tail_weight * cvar_inv)

        pairs, all_b = [], []
        for bws in train_traces.values():
            all_b.extend(bws)
            for i in range(1, len(bws)):
                pairs.append((bws[i - 1], bws[i]))
        prior = _eff_bw(all_b)
        xs = sorted(p[0] for p in pairs)
        n = len(xs)
        edges = [xs[int(n * k / n_bins)] for k in range(1, n_bins)]
        buckets: list[list[float]] = [[] for _ in range(n_bins)]
        for x, y in pairs:
            buckets[bisect.bisect_right(edges, x)].append(y)
        bin_eff_bw = [_eff_bw(bk) if bk else prior for bk in buckets]
        return {"edges": edges, "bin_eff_bw": bin_eff_bw, "prior_eff_bw": prior}

    def reset(self, sc: Scenario):
        super().reset(sc)
        self.last_bw = None
        self.unobserved = 0

    def decide(self, true_bw: float) -> str:
        if self.last_bw is None:
            eff_bw = self.prior_eff_bw
        else:
            eff_bw = self.bin_eff_bw[bisect.bisect_right(self.edges, self.last_bw)]
        cut = self.sc.best(eff_bw)
        if cut == ALL_LOCAL and self.probe_every and self.unobserved >= self.probe_every:
            self.probes += 1
            return self.sc.probe_cut
        return cut

    def observe(self, split: str, bw_obs: float | None):
        if bw_obs is None:
            self.unobserved += 1
        else:
            self.last_bw = bw_obs
            self.unobserved = 0


class TimeoutAwareExpectedLatencyPolicy(Policy):
    """
    Timeout-Aware Probabilistic Expected-Latency + CVaR_95 Policy (exp_tmo).

    Under a hard timeout rule, realized latency L_tmo(c, B_t) is piecewise and non-affine in 1/B_t:
    once wire time exceeds max(floor_ms, ratio * T_local), the request aborts at the timeout
    (optionally paying remaining local finish time). Evaluating L_tmo(c, B_t) directly over
    compressed empirical conditional quantiles of P(B_t | B_{t-1}) avoids the Jensen / unbounded-1/B
    distortion of ExpectedLatencyPolicy while precomputing an O(1) bin->cut lookup table on reset().
    """

    def __init__(self, n_bins: int = 20, probe_every: int = 1, tail_weight: float = 0.05,
                 model_state: dict | None = None, timeout_on: bool = False,
                 timeout_local_finish: bool = False, timeout_ratio: float = 2.5,
                 timeout_floor_ms: float = 250.0):
        self.n_bins = n_bins
        self.probe_every = probe_every
        self.tail_weight = tail_weight
        self.timeout_on = timeout_on
        self.timeout_local_finish = timeout_local_finish
        self.timeout_ratio = timeout_ratio
        self.timeout_floor_ms = timeout_floor_ms
        tw_str = f",w={tail_weight:g}" if tail_weight > 0 else ""
        self.name = f"exp_tmo(b={n_bins}{tw_str})+probe{probe_every}"
        if model_state is not None:
            self.edges = model_state["edges"]
            self.buckets = model_state["buckets"]
            self.all_b = model_state["all_b"]
            self._cache = model_state.setdefault("_cache", {})
        else:
            self.edges = []
            self.buckets = [[1.0]]
            self.all_b = [1.0]
            self._cache = {}

    @staticmethod
    def fit_state(train_traces: dict[str, list[float]], n_bins: int = 20, max_q: int = 60) -> dict:
        def _compress(vals: list[float]) -> list[float]:
            s = sorted(vals)
            if len(s) <= max_q:
                return s
            return [s[int(round(i * (len(s) - 1) / (max_q - 1)))] for i in range(max_q)]

        pairs, all_b = [], []
        for bws in train_traces.values():
            all_b.extend(bws)
            for i in range(1, len(bws)):
                pairs.append((bws[i - 1], bws[i]))
        xs = sorted(p[0] for p in pairs)
        n = len(xs)
        edges = [xs[int(n * k / n_bins)] for k in range(1, n_bins)]
        raw_buckets: list[list[float]] = [[] for _ in range(n_bins)]
        for x, y in pairs:
            raw_buckets[bisect.bisect_right(edges, x)].append(y)
        all_q = _compress(all_b)
        buckets = [_compress(bk) if bk else all_q for bk in raw_buckets]
        return {"edges": edges, "buckets": buckets, "all_b": all_q}

    def _cost(self, sc: Scenario, cut: str, bw: float) -> float:
        e = sc.profile[cut]
        dev = e["dev_ms"] * sc.ds
        if cut == ALL_LOCAL:
            return dev
        transfer = (e["tx_bytes"] * 8.0) / (max(bw, 1e-6) * 1e6) * 1000.0
        wire = transfer + sc.rtt_ms + e["deser_ms"] + e["remote_ms"] / max(sc.ts, 1e-6)
        total = dev + e["ser_ms"] + wire
        if not self.timeout_on:
            return total
        all_local = sc.profile[ALL_LOCAL]["dev_ms"] * sc.ds
        tmo = max(self.timeout_floor_ms, self.timeout_ratio * all_local)
        if wire > tmo:
            finish = max(0.0, all_local - dev) if self.timeout_local_finish else 0.0
            return dev + e["ser_ms"] + tmo + finish
        return total

    def _best_for_samples(self, sc: Scenario, vals: list[float]) -> str:
        best_c, best_obj = sc.splits[0], float("inf")
        w = self.tail_weight
        for c in sc.splits:
            costs = sorted(self._cost(sc, c, y) for y in vals)
            mean_c = sum(costs) / len(costs)
            if w <= 0.0:
                obj = mean_c
            else:
                k0 = int(0.95 * len(costs))
                tail = costs[k0:] or [costs[-1]]
                cvar_c = sum(tail) / len(tail)
                obj = (1.0 - w) * mean_c + w * cvar_c
            if obj < best_obj:
                best_obj, best_c = obj, c
        return best_c

    def reset(self, sc: Scenario):
        super().reset(sc)
        self.last_bw = None
        self.unobserved = 0
        key = (id(sc), self.tail_weight, self.timeout_on, self.timeout_local_finish,
               self.timeout_ratio, self.timeout_floor_ms)
        if key not in self._cache:
            self._cache[key] = (
                self._best_for_samples(sc, self.all_b),
                [self._best_for_samples(sc, bk) for bk in self.buckets],
            )
        self.prior_cut, self.bin_cuts = self._cache[key]

    def decide(self, true_bw: float) -> str:
        if self.last_bw is None:
            cut = self.prior_cut
        else:
            cut = self.bin_cuts[bisect.bisect_right(self.edges, self.last_bw)]
        if cut == ALL_LOCAL and self.probe_every and self.unobserved >= self.probe_every:
            self.probes += 1
            return self.sc.probe_cut
        return cut

    def observe(self, split: str, bw_obs: float | None):
        if bw_obs is None:
            self.unobserved += 1
        else:
            self.last_bw = bw_obs
            self.unobserved = 0


def make_policy(family: str, probe_every: int, **kw) -> Policy:
    if family == "exp_tmo":
        return TimeoutAwareExpectedLatencyPolicy(
            n_bins=kw.get("n_bins", 20),
            probe_every=probe_every,
            tail_weight=kw.get("tail_weight", 0.05),
            model_state=kw.get("model_state"),
            timeout_on=kw.get("timeout_on", False),
            timeout_local_finish=kw.get("timeout_local_finish", False),
            timeout_ratio=kw.get("timeout_ratio", 2.5),
            timeout_floor_ms=kw.get("timeout_floor_ms", 250.0),
        )
    if family in ("exp_lat", "exp_lat_cvar"):
        return ExpectedLatencyPolicy(
            n_bins=kw.get("n_bins", 20),
            probe_every=probe_every,
            tail_weight=kw.get("tail_weight", 0.1 if family == "exp_lat_cvar" else 0.0),
            model_state=kw.get("model_state"),
        )
    est = {"last": lambda: LastSample(), "ema": lambda: EMA(kw.get("alpha")),
           "hm": lambda: HarmonicMean(kw.get("k")), "robust_hm": lambda: RobustHarmonicMean(kw.get("k"))}[family]()
    return EstimatorPolicy(est, probe_every)
