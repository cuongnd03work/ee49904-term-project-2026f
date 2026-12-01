"""Priority-1 Model-Based Adaptive Split Policy (`AdaptivePolicy`).

Composes Blocks 1-5 from `docs/ARCHITECTURE_EXTENSION_A.md`:
  - Block 1: `CostModel` (monotonic stage profile + Q2 calibration)
  - Block 2: `LinkMonitor` (strictly causal passive telemetry extractor)
  - Block 3: `HybridLinkEstimator` (Log-space streaming BOCPD + Dual-Speed Log-EMA)
  - Block 4: `SplitDecisionEngine` (SLA filter + relative Hysteresis + Urgency Bypass)
  - Block 5: `FallbackController` (Clause 5 outage guard + min-payload Forced Sampling)
"""

from __future__ import annotations

import time
from typing import Any, Optional

from .base import AdaptiveConfig, BaseSplitPolicy, PolicyDecision, StepFeedback
from .bocpd_estimator import HybridLinkEstimator
from .cost_model import CostModel
from .decision_engine import SplitDecisionEngine
from .fallback_controller import FallbackController
from .link_monitor import LinkMonitor


class AdaptivePolicy(BaseSplitPolicy):
    """Priority-1 Closed-Loop Adaptive Split Inference Controller."""

    def __init__(self, config: Optional[AdaptiveConfig] = None, name: str = "adaptive_p1") -> None:
        self.config = config or AdaptiveConfig()
        self.name = name
        self.monitor = LinkMonitor()
        self.estimator = HybridLinkEstimator(self.config.estimator)
        self.decision_engine = SplitDecisionEngine(self.config.decision)
        self.fallback = FallbackController(self.config.fallback)

        self._cost_model: Optional[CostModel] = None
        self._curr_split: Optional[str] = None
        self._last_decision: Optional[PolicyDecision] = None
        self._last_observe_overhead_us: float = 0.0

    def reset(self, cost_model: CostModel, trace_meta: Optional[dict[str, Any]] = None) -> None:
        """Reset all controller sub-blocks before a new trace starts."""
        self._cost_model = cost_model
        self._cost_model.reset_runtime_state()
        self.estimator.reset()
        self.fallback.reset()
        self._curr_split = None
        self._last_decision = None
        self._last_observe_overhead_us = 0.0

    def decide(self, step_idx: int) -> PolicyDecision:
        """Select split point for `step_idx` strictly using causal estimates up to `step_idx - 1`."""
        if self._cost_model is None:
            raise RuntimeError("Policy must be initialized via reset(cost_model) before decide().")

        t0 = time.perf_counter()
        estimate = self.estimator.current_estimate
        proposal = self.decision_engine.decide(estimate, self._curr_split, self._cost_model)
        decision = self.fallback.filter_decision(proposal, self._cost_model, estimate)
        total_decide_us = (time.perf_counter() - t0) * 1e6

        # Report total control-plane latency (decide + previous step's BOCPD/EMA update)
        # so Clause 3 captures the complete per-request decision overhead transparently.
        decision.replan_cost_us = total_decide_us + self._last_observe_overhead_us
        self._last_decision = decision
        return decision

    def observe(self, feedback: StepFeedback) -> dict[str, Any]:
        """Consume measured execution feedback from step `t` and update internal models."""
        if self._cost_model is None:
            raise RuntimeError("Policy must be initialized via reset(cost_model) before observe().")

        t0 = time.perf_counter()

        # Optional SPINN runtime scaling factor updates (both off by default on Main Track).
        self._cost_model.update_runtime_sf(feedback.split_point, feedback.t_dev_s)
        if not feedback.timed_out:
            is_probe = self._last_decision is not None and self._last_decision.mode == "PROBE"
            self._cost_model.update_server_sf(
                feedback.split_point, feedback.t_remote_s, snap=is_probe
            )

        # Block 2: Passive link observation (strictly skips `all_local`).
        obs = self.monitor.extract(feedback)

        # Block 5: Check outage/probe state BEFORE estimator update so recovery probes
        # immediately trigger fast-adaptation (`alpha_high`) on the recovered sample.
        deadline_ms = self._cost_model.resolve_deadline_ms(
            self.config.decision.deadline_ratio,
            self.config.decision.deadline_ms,
        )
        recovered = self.fallback.observe_outcome(feedback, obs, self._cost_model, deadline_ms)
        if recovered:
            # Snap directly to fresh post-outage probe measurement so stale outage BW/RTT
            # does not drag the recovered state back into `all_local` on the very next step.
            estimate = self.estimator.snap_to_observation(obs)
            self._curr_split = None
        else:
            if self._last_decision is None or self._last_decision.mode != "PROBE":
                self._curr_split = feedback.split_point
            # Block 3: Log-space BOCPD + Dual-Speed Log-EMA update.
            estimate = self.estimator.update(obs)
            # A hard timeout during normal offloading is an immediate observable outage drift.
            if feedback.timed_out and (self._last_decision is None or self._last_decision.mode == "NORMAL"):
                estimate.cp_triggered = True
                estimate.cp_prob = 1.0
        self._last_observe_overhead_us = (time.perf_counter() - t0) * 1e6

        return {
            "bw_obs_mbps": obs.bw_obs_mbps if obs.bw_obs_mbps is not None else 0.0,
            "rtt_obs_ms": obs.rtt_obs_ms if obs.rtt_obs_ms is not None else 0.0,
            "obs_valid": obs.valid,
            "obs_reason": obs.reason,
            "bw_hat_mbps": estimate.bw_hat_mbps,
            "rtt_hat_ms": estimate.rtt_hat_ms,
            "cp_prob": estimate.cp_prob,
            "map_run_length": estimate.map_run_length,
            "cp_triggered": estimate.cp_triggered,
            "in_boost_mode": estimate.in_boost_mode,
            "fallback_state": self.fallback.state,
            "probe_interval": self.fallback.probe_interval,
            "observe_overhead_us": self._last_observe_overhead_us,
            "bocpd_backend": self.estimator.active_backend,
            "server_sf": float(self._cost_model.server_sf),
        }
