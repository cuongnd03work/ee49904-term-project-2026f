"""Block 4: Adaptive Decision Engine with SLA Filtering and Hysteresis (`SplitDecisionEngine`).

Provenance:
  - Minimum-latency cut search follows Neurosurgeon (Kang et al., ASPLOS 2017, Alg. 1).
  - Hard-deadline feasibility filtering with best-effort fallback follows SPINN
    (Laskaridis et al., MobiCom 2020, Sec. 3.5 & Alg. 1 `RemoveInfeasiblePoints`).
  - Team refinement: explicit relative Hysteresis (`theta`) to suppress boundary ping-pong
    (`S3a/b/c`) combined with Urgency Bypass (SLA rescue & BOCPD changepoint fast-switch),
    plus direct `time.perf_counter()` instrumentation for Clause 3 decision overhead.
"""

from __future__ import annotations

import time
from typing import Optional

from .base import DecisionConfig, DecisionProposal, LinkEstimate
from .cost_model import CostModel


class SplitDecisionEngine:
    """Selects candidate split points balancing latency, SLA compliance, and stability."""

    def __init__(self, cfg: DecisionConfig) -> None:
        self.cfg = cfg

    def decide(
        self,
        estimate: LinkEstimate,
        curr_split: Optional[str],
        cost_model: CostModel,
    ) -> DecisionProposal:
        """Compute candidate split decision and record exact replanning latency in microseconds."""
        t0 = time.perf_counter()

        t_map = cost_model.predict_all(estimate.bw_hat_mbps, estimate.rtt_hat_ms)
        deadline_ms = (
            cost_model.resolve_deadline_ms(self.cfg.deadline_ratio, self.cfg.deadline_ms)
            if self.cfg.enable_sla_filter
            else None
        )

        # Step 1: Hard SLA constraint filter with best-effort fallback (SPINN Alg. 1).
        if deadline_ms is not None:
            feasible = [sp for sp, lat_s in t_map.items() if lat_s * 1000.0 <= deadline_ms]
            candidates = feasible if feasible else list(t_map.keys())
        else:
            candidates = list(t_map.keys())

        sp_best = min(candidates, key=lambda sp: t_map[sp])

        # Step 2: Relative hysteresis with urgency bypass (Team refinement).
        if curr_split is None or curr_split not in t_map or sp_best == curr_split:
            replan_us = (time.perf_counter() - t0) * 1e6
            return DecisionProposal(
                split_point=sp_best,
                pred_latency_s=t_map[sp_best],
                curr_pred_latency_s=t_map.get(curr_split, t_map[sp_best]) if curr_split else t_map[sp_best],
                switched=(curr_split is not None and sp_best != curr_split),
                switch_reason="stay_optimal",
                replan_cost_us=replan_us,
            )

        t_curr = t_map[curr_split]
        t_best = t_map[sp_best]
        rel_gain = (t_curr - t_best) / max(t_curr, 1e-9)

        # Trigger SLA rescue bypass only when `curr_split` violates the deadline by more than
        # the relative hysteresis band (`theta`); tiny <=theta wiggles around `T_all_local`
        # (e.g. ResNet-18 at 28.47 Mbps boundary on S3c) are absorbed by Hysteresis instead
        # of oscillating into FALLBACK + PROBE.
        sla_rescue_threshold_ms = (
            deadline_ms * (1.0 + float(self.cfg.hysteresis_theta))
            if deadline_ms is not None
            else None
        )
        curr_violates_sla = (
            sla_rescue_threshold_ms is not None
            and (t_curr * 1000.0 > sla_rescue_threshold_ms)
            and (t_best * 1000.0 <= deadline_ms)
        )

        if not self.cfg.enable_hysteresis:
            sp_out = sp_best
            reason = "switch_gain"
        elif curr_violates_sla:
            sp_out = sp_best
            reason = "switch_sla_rescue"
        elif estimate.cp_triggered and rel_gain > float(self.cfg.cp_bypass_gain):
            sp_out = sp_best
            reason = "switch_cp_boost"
        elif rel_gain >= float(self.cfg.hysteresis_theta):
            sp_out = sp_best
            reason = "switch_gain"
        else:
            sp_out = curr_split
            reason = "stay_hysteresis"

        replan_us = (time.perf_counter() - t0) * 1e6
        return DecisionProposal(
            split_point=sp_out,
            pred_latency_s=t_map[sp_out],
            curr_pred_latency_s=t_curr,
            switched=(sp_out != curr_split),
            switch_reason=reason,
            replan_cost_us=replan_us,
        )
