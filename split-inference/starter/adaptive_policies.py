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
No hysteresis: the measured cost of switching cuts is ~0 (results/switch_cost_*.csv), so with a
free switch hysteresis can only delay a better choice. It is to be added only with evidence of a
non-zero switching cost.
"""
from __future__ import annotations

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

    # --- realized latency of request i on a trace (what the request actually experiences) ---
    # link="rate":  the request sees one constant rate, bws[i], for its whole transfer (= run_trace_eval).
    # link="trace": the payload drains through the trace second by second, starting when the device
    #               finishes (i + (dev+ser)/1000 s); a zero/near-zero second delays it until the link
    #               returns. The observed effective bandwidth is payload bits / transfer time.
    def realized(self, split: str, bws: list[float], i: int, link: str = "rate"):
        p = self.realized_parts(split, bws, i, link)
        return p["total"], p["obs_bw"]

    def realized_parts(self, split: str, bws: list[float], i: int, link: str = "rate") -> dict:
        """Per-term breakdown (ms) of request i's realized latency, plus the observed bandwidth."""
        e = self.profile[split]
        dev = e["dev_ms"] * self.ds
        if split == ALL_LOCAL:
            return {"dev": dev, "ser": 0.0, "transfer": 0.0, "rtt": 0.0, "deser": 0.0, "remote": 0.0,
                    "bytes": 0, "total": dev, "obs_bw": None}
        if link == "rate":
            transfer_ms = (e["tx_bytes"] * 8.0) / (max(bws[i], 1e-6) * 1e6) * 1000.0
            obs = bws[i]
        else:
            start = i + (dev + e["ser_ms"]) / 1000.0
            bits, tau = e["tx_bytes"] * 8.0, start
            while bits > 0:
                sec = int(tau)
                rate = max(bws[min(sec, len(bws) - 1)], 1e-6) * 1e6           # bit/s
                cap = rate * (sec + 1 - tau)
                if cap >= bits:
                    tau += bits / rate
                    bits = 0.0
                else:
                    bits -= cap
                    tau = sec + 1
            transfer_ms = (tau - start) * 1000.0
            obs = e["tx_bytes"] * 8.0 / (transfer_ms / 1000.0) / 1e6
        remote = e["remote_ms"] / max(self.ts, 1e-6)
        total = dev + e["ser_ms"] + transfer_ms + self.rtt_ms + e["deser_ms"] + remote
        return {"dev": dev, "ser": e["ser_ms"], "transfer": transfer_ms, "rtt": self.rtt_ms,
                "deser": e["deser_ms"], "remote": remote, "bytes": e["tx_bytes"], "total": total, "obs_bw": obs}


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


def make_policy(family: str, probe_every: int, **kw) -> EstimatorPolicy:
    est = {"last": lambda: LastSample(), "ema": lambda: EMA(kw.get("alpha")),
           "hm": lambda: HarmonicMean(kw.get("k")), "robust_hm": lambda: RobustHarmonicMean(kw.get("k"))}[family]()
    return EstimatorPolicy(est, probe_every)
