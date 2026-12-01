"""Adapter wrapping unmodified teammate policies into our shared `BaseSplitPolicy` interface.

This module bridges Kyuhee's classical bandwidth-estimator policies (`last`, `ema`, `hm`,
`robust_hm`) and Cuong's Fugu-style probabilistic policies (`exp_lat`, `exp_lat_cvar`) from
`src/teammate_policies/adaptive_policies.py` directly onto our `ScenarioModelEnv` /
`LiveSocketEnv` and Q2-calibrated `CostModel` without modifying a single line of teammate
algorithm logic.

Causality guarantee:
  - `decide(step_idx)` NEVER receives ground-truth bandwidth; it delegates strictly to the
    wrapped policy's causal decision rule using past observations only.
  - `observe(feedback)` extracts post-step effective bandwidth strictly from `StepFeedback`
    (`nbytes_sent`, `t_wire_s`, `t_rtt_s`, `t_deser_s`, `t_remote_s`, `timed_out`). When
    `split_point == "all_local"`, `None` is passed so the wrapped policy tracks consecutive
    unobserved steps and triggers its own `probe_every` rule identically to its standalone
    harness.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from ..policy.base import BaseSplitPolicy, PolicyDecision, StepFeedback
from ..policy.cost_model import CostModel
from .adaptive_policies import (
    ALL_LOCAL,
    ExpectedLatencyPolicy,
    Policy as RawTeammatePolicy,
    Scenario as TeammateScenario,
    make_policy as make_raw_teammate_policy,
)

# Exact search grids copied verbatim from teammate `run_policy_eval.py`.
TEAMMATE_FAMILIES: dict[str, list[dict[str, Any]]] = {
    "last": [{}],
    "ema": [{"alpha": round(a / 10.0, 1)} for a in range(1, 10)],
    "hm": [{"k": 5}, {"k": 20}],
    "robust_hm": [{"k": 5}],
    "exp_lat": [{"n_bins": b, "tail_weight": 0.0} for b in (10, 15, 20, 30)],
    "exp_lat_cvar": [{"n_bins": b, "tail_weight": 0.1} for b in (10, 15, 20, 30)],
}

TEAMMATE_PROBE_MAX: int = 30


def cost_model_to_teammate_scenario(
    cost_model: CostModel,
    rtt_ms: float,
) -> TeammateScenario:
    """Convert our Q2-calibrated `CostModel` into a bit-exact `TeammateScenario`.

    Uses `cost_model.wire_bytes(sp)` and `1x` stage timings so `TeammateScenario.latency()`
    matches `CostModel.breakdown_s()["total_s"] * 1000.0` to machine precision across every
    split point, `device_slowdown`, `tail_speedup`, and `rtt_ms`.
    """
    profile: dict[str, dict[str, Any]] = {}
    for sp in cost_model.split_order:
        entry = cost_model.entries[sp]
        profile[sp] = {
            "tx_bytes": int(cost_model.wire_bytes(sp)),
            "dev_ms": float(entry.dev_ms_1x),
            "ser_ms": float(entry.ser_ms) if cost_model.include_q2_overhead else 0.0,
            "deser_ms": float(entry.deser_ms) if cost_model.include_q2_overhead else 0.0,
            "remote_ms": float(entry.remote_ms_1x),
        }
    return TeammateScenario(
        profile=profile,
        rtt_ms=float(rtt_ms),
        device_slowdown=float(cost_model.device_slowdown),
        tail_speedup=float(cost_model.tail_speedup),
    )


def extract_post_step_bw_mbps(feedback: StepFeedback) -> Optional[float]:
    """Infer causal post-step effective bandwidth (Mbps) strictly from `StepFeedback`.

    Returns:
      - `None` when `all_local` executed (zero wire bytes -> unobserved step).
      - Exact effective transfer bandwidth (Mbps) on normal offloaded steps.
      - Conservative upper-bound bandwidth on hard-timed-out offloaded steps using the
        elapsed timeout budget (`nbytes_sent * 8 / t_wire_s`).
    """
    if feedback.split_point == ALL_LOCAL or feedback.nbytes_sent <= 0:
        return None
    if feedback.timed_out:
        denom_s = max(1e-6, float(feedback.t_wire_s))
        return max(1e-4, (feedback.nbytes_sent * 8.0) / denom_s / 1e6)

    transfer_s = float(
        feedback.t_wire_s - feedback.t_rtt_s - feedback.t_deser_s - feedback.t_remote_s
    )
    if transfer_s <= 1e-9:
        return None
    return max(1e-4, (feedback.nbytes_sent * 8.0) / transfer_s / 1e6)


class TeammatePolicyAdapter(BaseSplitPolicy):
    """Thin `BaseSplitPolicy` adapter around an unmodified teammate policy instance."""

    def __init__(
        self,
        raw_policy: RawTeammatePolicy,
        rtt_ms: float,
        name: Optional[str] = None,
        deadline_ratio: float = 1.0,
        hard_timeout_mult: float = 2.5,
        hard_timeout_min_s: float = 0.25,
    ) -> None:
        self.raw_policy = raw_policy
        self.rtt_ms = float(rtt_ms)
        self.name = name if name is not None else str(raw_policy.name)
        self.deadline_ratio = float(deadline_ratio)
        self.hard_timeout_mult = float(hard_timeout_mult)
        self.hard_timeout_min_s = float(hard_timeout_min_s)

        self._cost_model: Optional[CostModel] = None
        self._scenario: Optional[TeammateScenario] = None
        self._timeout_s: Optional[float] = None
        self._probes_before: int = 0

    def reset(
        self,
        cost_model: CostModel,
        trace_meta: Optional[dict[str, Any]] = None,
    ) -> None:
        self._cost_model = cost_model
        self._scenario = cost_model_to_teammate_scenario(cost_model, rtt_ms=self.rtt_ms)
        self.raw_policy.reset(self._scenario)
        dl_ms = cost_model.resolve_deadline_ms(deadline_ratio=self.deadline_ratio, deadline_ms=None)
        if dl_ms is not None and dl_ms > 0.0:
            self._timeout_s = max(self.hard_timeout_min_s, self.hard_timeout_mult * (dl_ms / 1000.0))
        else:
            self._timeout_s = None
        self._probes_before = 0

    def decide(self, step_idx: int) -> PolicyDecision:
        if self._scenario is None or self._cost_model is None:
            raise RuntimeError("TeammatePolicyAdapter.reset() must be called before decide().")
        self._probes_before = int(self.raw_policy.probes)
        t0 = time.perf_counter_ns()
        # Pass 0.0 placeholder: causal teammate policies ignore the `true_bw` parameter.
        split_point = self.raw_policy.decide(0.0)
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0

        is_probe = int(self.raw_policy.probes) > self._probes_before
        mode = "PROBE" if is_probe else ("FALLBACK" if split_point == ALL_LOCAL else "NORMAL")
        # Estimate predicted latency under the policy's internal point/effective BW if available.
        est_bw = self._current_estimate_mbps()
        pred_s = (
            self._scenario.latency(split_point, est_bw) / 1000.0
            if est_bw is not None and est_bw > 0.0
            else (self._scenario.latency(ALL_LOCAL, 1.0) / 1000.0 if split_point == ALL_LOCAL else 0.0)
        )
        return PolicyDecision(
            split_point=split_point,
            mode=mode,
            pred_latency_s=pred_s,
            replan_cost_us=elapsed_us,
            reason="teammate_probe" if is_probe else "teammate_decide",
            timeout_s=None if split_point == ALL_LOCAL else self._timeout_s,
        )

    def observe(self, feedback: StepFeedback) -> dict[str, Any]:
        bw_obs = extract_post_step_bw_mbps(feedback)
        self.raw_policy.observe(feedback.split_point, bw_obs)
        est_bw = self._current_estimate_mbps()
        return {
            "bw_obs_mbps": float(bw_obs) if bw_obs is not None else 0.0,
            "rtt_obs_ms": float(feedback.t_rtt_s * 1000.0),
            "bw_hat_mbps": float(est_bw) if est_bw is not None else 0.0,
            "rtt_hat_ms": self.rtt_ms,
            "cp_prob": 0.0,
            "map_run_length": 0,
            "cp_triggered": False,
            "in_boost_mode": False,
            "fallback_state": "FALLBACK" if feedback.split_point == ALL_LOCAL else "NORMAL",
            "probe_interval": int(getattr(self.raw_policy, "probe_every", 0)),
            "bocpd_backend": "none",
        }

    def _current_estimate_mbps(self) -> Optional[float]:
        if hasattr(self.raw_policy, "est"):
            return self.raw_policy.est.value()
        if isinstance(self.raw_policy, ExpectedLatencyPolicy):
            if self.raw_policy.last_bw is None:
                return float(self.raw_policy.prior_eff_bw)
            import bisect
            idx = bisect.bisect_right(self.raw_policy.edges, self.raw_policy.last_bw)
            return float(self.raw_policy.bin_eff_bw[idx])
        return None


def make_teammate_adapter(
    family: str,
    probe_every: int,
    rtt_ms: float,
    name: Optional[str] = None,
    deadline_ratio: float = 1.0,
    hard_timeout_mult: float = 2.5,
    hard_timeout_min_s: float = 0.25,
    **kwargs: Any,
) -> TeammatePolicyAdapter:
    """Factory creating a `TeammatePolicyAdapter` for any Kyuhee or Cuong family."""
    raw = make_raw_teammate_policy(family, probe_every, **kwargs)
    return TeammatePolicyAdapter(
        raw_policy=raw,
        rtt_ms=rtt_ms,
        name=name,
        deadline_ratio=deadline_ratio,
        hard_timeout_mult=hard_timeout_mult,
        hard_timeout_min_s=hard_timeout_min_s,
    )
