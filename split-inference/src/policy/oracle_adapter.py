"""Non-causal Oracle upper-bound adapter (`OraclePolicy`).

Implements Decision 1 from `docs/ARCHITECTURE_EXTENSION_A.md`:
  - Mirrors the exact per-step minimization logic of the teammate's
    `src/teammate_ref/run_trace_eval.py::pick_oracle_split()`.
  - Shares the exact same Q2-calibrated `CostModel` instance as `AdaptivePolicy` and
    static baselines so `Regret = T_policy - T_oracle >= 0` holds strictly on ScenarioModelEnv.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from .base import BaseSplitPolicy, PolicyDecision, StepFeedback
from .cost_model import CostModel


class OraclePolicy(BaseSplitPolicy):
    """Non-causal clairvoyant policy knowing exact `(bw_mbps[t], rtt_ms[t])` at step `t`."""

    def __init__(self, name: str = "oracle") -> None:
        self.name = name
        self._cost_model: Optional[CostModel] = None
        self._trace_bws: list[float] = []
        self._trace_rtts: list[float] = []
        self._edge_speedups: Optional[list[float]] = None

    def reset(self, cost_model: CostModel, trace_meta: Optional[dict[str, Any]] = None) -> None:
        """Bind unified `CostModel` and non-causal trace arrays provided in `trace_meta`."""
        self._cost_model = cost_model
        if not trace_meta or "bw_mbps" not in trace_meta or "rtt_ms" not in trace_meta:
            raise ValueError(
                "OraclePolicy.reset() requires trace_meta with 'bw_mbps' and 'rtt_ms' sequences."
            )
        self._trace_bws = [float(x) for x in trace_meta["bw_mbps"]]
        self._trace_rtts = [float(x) for x in trace_meta["rtt_ms"]]
        es = trace_meta.get("edge_speedup")
        self._edge_speedups = [float(x) for x in es] if es is not None else None

    def decide(self, step_idx: int) -> PolicyDecision:
        """Pick exact minimum-latency split point for `(bw[step_idx], rtt[step_idx])`."""
        if self._cost_model is None:
            raise RuntimeError("OraclePolicy must be reset before decide().")
        bw = self._trace_bws[step_idx]
        rtt = self._trace_rtts[step_idx]
        ts_ov = (
            self._edge_speedups[step_idx]
            if self._edge_speedups is not None and step_idx < len(self._edge_speedups)
            else None
        )
        best_sp, best_s = self._cost_model.optimal_split(bw, rtt, tail_speedup_override=ts_ov)
        return PolicyDecision(
            split_point=best_sp,
            mode="ORACLE",
            pred_latency_s=best_s,
            replan_cost_us=0.0,
            reason="oracle_optimal",
            timeout_s=None,
        )

    def observe(self, feedback: StepFeedback) -> dict[str, Any]:
        bw = self._trace_bws[feedback.step_idx]
        rtt = self._trace_rtts[feedback.step_idx]
        return {
            "bw_obs_mbps": bw,
            "rtt_obs_ms": rtt,
            "obs_valid": True,
            "obs_reason": "oracle_clairvoyant",
            "bw_hat_mbps": bw,
            "rtt_hat_ms": rtt,
            "cp_prob": 0.0,
            "map_run_length": 0,
            "cp_triggered": False,
            "in_boost_mode": False,
            "fallback_state": "ORACLE",
            "probe_interval": 0,
            "observe_overhead_us": 0.0,
            "bocpd_backend": "none",
        }


def find_best_fixed_split(
    cost_model: CostModel,
    bw_series: Sequence[float],
    rtt_series: Sequence[float],
    edge_speedup_series: Optional[Sequence[float]] = None,
) -> tuple[str, float]:
    """Return `(best_fixed_split, mean_latency_s)` in hindsight across a full trace."""
    best_sp = cost_model.split_order[0]
    best_mean = float("inf")
    n = max(1, len(bw_series))
    for sp in cost_model.split_order:
        total_s = 0.0
        for idx, (bw, rtt) in enumerate(zip(bw_series, rtt_series)):
            ts_ov = (
                float(edge_speedup_series[idx])
                if edge_speedup_series is not None and idx < len(edge_speedup_series)
                else None
            )
            total_s += cost_model.predict(sp, bw, rtt, tail_speedup_override=ts_ov)
        mean_s = total_s / n
        if mean_s < best_mean:
            best_mean = mean_s
            best_sp = sp
    return best_sp, best_mean
