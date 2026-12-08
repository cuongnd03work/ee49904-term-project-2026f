"""Probabilistic adaptive split policies (Cuong's family) and reference baselines.

Policies included:
  * oracle        — Non-causal lower bound (reads true bandwidth at step t).
  * fix:<split>   — Static single cut baseline (used for best_fixed(train) and hindsight).
  * exp_lat       — Fugu-style conditional expected-latency policy (w = 0.0).
  * exp_lat_cvar  — Risk-averse Mean + CVaR_95 policy on uncapped 1/B (w = 0.10).
  * exp_tmo       — Timeout-aware piecewise-cost Mean + CVaR_95 lookup policy (default w = 0.05).

All learned policies fit strictly on training traces (zero test leakage) and support
JSON state serialization (`export_state()` / `from_state()`) so frozen models can be
reloaded directly by offline evaluation scripts and the interactive UI.
"""
from __future__ import annotations

import bisect
from typing import Any

from src.policies.cost_model import ALL_LOCAL, Scenario


class Policy:
    """Base interface shared by all adaptive and reference policies."""

    name: str = "policy"

    def reset(self, sc: Scenario) -> None:
        self.sc = sc
        self.probes = 0

    def decide(self, true_bw: float, rtt_ms: float | None = None) -> str:
        raise NotImplementedError

    def observe(self, split: str, bw_obs: float | None, timed_out: bool = False) -> None:
        pass


class FixedPolicy(Policy):
    """Always selects a single fixed split point."""

    def __init__(self, split: str) -> None:
        self.split = split
        self.name = f"fix:{split}"

    def decide(self, true_bw: float, rtt_ms: float | None = None) -> str:
        return self.split


class OraclePolicy(Policy):
    """Non-causal clairvoyant policy selecting the minimum-latency split at step t."""

    name = "oracle"

    def decide(self, true_bw: float, rtt_ms: float | None = None) -> str:
        return self.sc.best_realized(true_bw, rtt_ms=rtt_ms)


class ExpectedLatencyPolicy(Policy):
    """Probabilistic Expected-Latency / CVaR_95 Policy (`exp_lat` and `exp_lat_cvar`).

    Learns the empirical conditional distribution P(B_t | B_{t-1}) on training traces via
    `n_bins` quantile bins of B_{t-1}. Because uncapped latency L(c, B) is affine in
    slowness 1/B, minimizing (1 - w) * E[L] + w * CVaR_95[L] reduces to evaluating
    sc.best(eff_bw) at the effective bandwidth:
        eff_bw = 1 / ((1 - w) * E[1/B | bin] + w * CVaR_95[1/B | bin]).
    """

    def __init__(
        self,
        n_bins: int = 20,
        probe_every: int = 1,
        tail_weight: float = 0.0,
        model_state: dict[str, Any] | None = None,
    ) -> None:
        self.n_bins = int(n_bins)
        self.probe_every = int(probe_every)
        self.tail_weight = float(tail_weight)
        prefix = "exp_lat_cvar" if self.tail_weight > 0 else "exp_lat"
        tw_str = f",w={self.tail_weight:g}" if self.tail_weight > 0 else ""
        self.name = f"{prefix}(b={self.n_bins}{tw_str})+probe{self.probe_every}"
        if model_state is not None:
            self.edges: list[float] = list(model_state["edges"])
            self.bin_eff_bw: list[float] = list(model_state["bin_eff_bw"])
            self.prior_eff_bw: float = float(model_state["prior_eff_bw"])
        else:
            self.edges = []
            self.bin_eff_bw = [1.0]
            self.prior_eff_bw = 1.0
        self.last_bw: float | None = None
        self.unobserved: int = 0

    @staticmethod
    def fit_state(
        train_traces: dict[str, list[float]],
        n_bins: int = 20,
        tail_weight: float = 0.0,
    ) -> dict[str, Any]:
        """Fit quantile-binned conditional inverse-bandwidth statistics on training traces."""

        def _eff_bw(vals: list[float]) -> float:
            inv = sorted(1.0 / max(b, 1e-6) for b in vals)
            mean_inv = sum(inv) / len(inv)
            if tail_weight <= 0.0:
                return 1.0 / mean_inv
            k0 = int(0.95 * len(inv))
            tail = inv[k0:] or [inv[-1]]
            cvar_inv = sum(tail) / len(tail)
            return 1.0 / ((1.0 - tail_weight) * mean_inv + tail_weight * cvar_inv)

        pairs: list[tuple[float, float]] = []
        all_b: list[float] = []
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
        return {
            "kind": "exp_lat",
            "n_bins": n_bins,
            "tail_weight": tail_weight,
            "edges": edges,
            "bin_eff_bw": bin_eff_bw,
            "prior_eff_bw": prior,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "kind": "exp_lat",
            "n_bins": self.n_bins,
            "tail_weight": self.tail_weight,
            "probe_every": self.probe_every,
            "edges": self.edges,
            "bin_eff_bw": self.bin_eff_bw,
            "prior_eff_bw": self.prior_eff_bw,
        }

    def reset(self, sc: Scenario) -> None:
        super().reset(sc)
        self.last_bw = None
        self.unobserved = 0

    def decide(self, true_bw: float, rtt_ms: float | None = None) -> str:
        if self.last_bw is None:
            eff_bw = self.prior_eff_bw
        else:
            eff_bw = self.bin_eff_bw[bisect.bisect_right(self.edges, self.last_bw)]
        cut = self.sc.best(eff_bw, rtt_ms=rtt_ms)
        if cut == ALL_LOCAL and self.probe_every and self.unobserved >= self.probe_every:
            self.probes += 1
            return self.sc.probe_cut
        return cut

    def observe(self, split: str, bw_obs: float | None, timed_out: bool = False) -> None:
        if bw_obs is None:
            self.unobserved += 1
        else:
            self.last_bw = bw_obs
            self.unobserved = 0


class TimeoutAwareExpectedLatencyPolicy(Policy):
    """Timeout-Aware Probabilistic Expected-Latency + CVaR_95 Policy (`exp_tmo`).

    Evaluates the exact piecewise timeout-capped cost L_tmo(c, B_t, rtt) over compressed
    empirical conditional quantiles (`max_q = 60`) of P(B_t | B_{t-1}) fitted strictly on
    training traces, precomputing an O(log B) (~0.2 us) bin->cut lookup table per RTT.
    """

    def __init__(
        self,
        n_bins: int = 20,
        probe_every: int = 1,
        tail_weight: float = 0.05,
        model_state: dict[str, Any] | None = None,
    ) -> None:
        self.n_bins = int(n_bins)
        self.probe_every = int(probe_every)
        self.tail_weight = float(tail_weight)
        tw_str = f",w={self.tail_weight:g}" if self.tail_weight > 0 else ""
        self.name = f"exp_tmo(b={self.n_bins}{tw_str})+probe{self.probe_every}"
        if model_state is not None:
            self.edges: list[float] = list(model_state["edges"])
            self.buckets: list[list[float]] = model_state["buckets"]
            self.all_b: list[float] = model_state["all_b"]
            self._cache: dict[tuple[Any, ...], tuple[str, list[str]]] = model_state.setdefault("_cache", {})
        else:
            self.edges = []
            self.buckets = [[1.0]]
            self.all_b = [1.0]
            self._cache = {}
        self.last_bw: float | None = None
        self.unobserved: int = 0
        self._active_rtt: float | None = None
        self.prior_cut: str = ALL_LOCAL
        self.bin_cuts: list[str] = [ALL_LOCAL]

    @staticmethod
    def fit_state(
        train_traces: dict[str, list[float]],
        n_bins: int = 20,
        max_q: int = 60,
    ) -> dict[str, Any]:
        """Fit compressed empirical conditional bandwidth quantiles on training traces."""

        def _compress(vals: list[float]) -> list[float]:
            s = sorted(vals)
            if len(s) <= max_q:
                return s
            return [s[int(round(i * (len(s) - 1) / (max_q - 1)))] for i in range(max_q)]

        pairs: list[tuple[float, float]] = []
        all_b: list[float] = []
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
        return {
            "kind": "exp_tmo",
            "n_bins": n_bins,
            "max_q": max_q,
            "edges": edges,
            "buckets": buckets,
            "all_b": all_q,
        }

    def export_state(self) -> dict[str, Any]:
        return {
            "kind": "exp_tmo",
            "n_bins": self.n_bins,
            "tail_weight": self.tail_weight,
            "probe_every": self.probe_every,
            "edges": self.edges,
            "buckets": self.buckets,
            "all_b": self.all_b,
        }

    def _cost(self, sc: Scenario, cut: str, bw: float, rtt_ms: float) -> float:
        e = sc.profile[cut]
        dev = e["dev_ms"] * sc.ds
        if cut == ALL_LOCAL:
            return dev
        transfer = (e["tx_bytes"] * 8.0) / (max(bw, 1e-6) * 1e6) * 1000.0
        wire = transfer + rtt_ms + e["deser_ms"] + e["remote_ms"] / max(sc.ts, 1e-6)
        total = dev + e["ser_ms"] + wire
        if not sc.timeout_on:
            return total
        if wire > sc.timeout_ms:
            finish = max(0.0, sc.all_local_ms - dev) if sc.timeout_local_finish else 0.0
            return dev + e["ser_ms"] + sc.timeout_ms + finish
        return total

    def _best_for_samples(self, sc: Scenario, vals: list[float], rtt_ms: float) -> str:
        best_c, best_obj = sc.splits[0], float("inf")
        w = self.tail_weight
        for c in sc.splits:
            costs = sorted(self._cost(sc, c, y, rtt_ms) for y in vals)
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

    def _ensure_table(self, rtt_ms: float) -> None:
        if self._active_rtt == rtt_ms:
            return
        key = (
            id(self.sc),
            rtt_ms,
            self.tail_weight,
            self.sc.timeout_on,
            self.sc.timeout_local_finish,
            self.sc.timeout_ratio,
            self.sc.timeout_floor_ms,
        )
        if key not in self._cache:
            self._cache[key] = (
                self._best_for_samples(self.sc, self.all_b, rtt_ms),
                [self._best_for_samples(self.sc, bk, rtt_ms) for bk in self.buckets],
            )
        self.prior_cut, self.bin_cuts = self._cache[key]
        self._active_rtt = rtt_ms

    def reset(self, sc: Scenario) -> None:
        super().reset(sc)
        self.last_bw = None
        self.unobserved = 0
        self._active_rtt = None
        self._ensure_table(sc.rtt_ms)

    def decide(self, true_bw: float, rtt_ms: float | None = None) -> str:
        r = self.sc.rtt_ms if rtt_ms is None else float(rtt_ms)
        if r != self._active_rtt:
            self._ensure_table(r)
        if self.last_bw is None:
            cut = self.prior_cut
        else:
            cut = self.bin_cuts[bisect.bisect_right(self.edges, self.last_bw)]
        if cut == ALL_LOCAL and self.probe_every and self.unobserved >= self.probe_every:
            self.probes += 1
            return self.sc.probe_cut
        return cut

    def observe(self, split: str, bw_obs: float | None, timed_out: bool = False) -> None:
        if bw_obs is None:
            self.unobserved += 1
        else:
            self.last_bw = bw_obs
            self.unobserved = 0


def parse_policy_spec(spec: str) -> tuple[str, float]:
    """Parse a policy specification string into `(family, tail_weight)`.

    Examples:
      - `"exp_lat"`        -> `("exp_lat", 0.0)`
      - `"exp_lat_cvar"`   -> `("exp_lat_cvar", 0.10)`
      - `"exp_tmo"`        -> `("exp_tmo", 0.05)`
      - `"exp_tmo:0.15"`   -> `("exp_tmo", 0.15)`
    """
    if ":" in spec:
        fam, w_str = spec.split(":", 1)
        return fam.strip(), float(w_str)
    defaults = {"exp_lat": 0.0, "exp_lat_cvar": 0.10, "exp_tmo": 0.05}
    if spec not in defaults:
        raise ValueError(f"Unknown policy spec '{spec}'. Expected one of {list(defaults)} or '<family>:<w>'.")
    return spec, defaults[spec]


def make_cuong_policy(
    spec: str,
    n_bins: int,
    probe_every: int,
    model_state: dict[str, Any] | None = None,
) -> Policy:
    """Instantiate a Cuong policy from a policy spec string."""
    fam, w = parse_policy_spec(spec)
    if fam == "exp_tmo":
        return TimeoutAwareExpectedLatencyPolicy(
            n_bins=n_bins,
            probe_every=probe_every,
            tail_weight=w,
            model_state=model_state,
        )
    if fam in ("exp_lat", "exp_lat_cvar"):
        return ExpectedLatencyPolicy(
            n_bins=n_bins,
            probe_every=probe_every,
            tail_weight=w,
            model_state=model_state,
        )
    raise ValueError(f"Unsupported policy family: {fam}")
