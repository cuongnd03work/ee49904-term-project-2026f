"""Block 5: Safety Fallback & Minimum-Payload Forced-Sampling Controller (`FallbackController`).

Provenance:
  - Periodic Forced Sampling to escape the `all_local` zero-byte observability blind spot
    is adapted from Autodidactic Neurosurgeon (Zhang et al., MobiCom 2021, `muLinUCB.py`
    Mitigation #2) and SPINN (Laskaridis et al., MobiCom 2020, Sec. 3.5).
  - Team refinements:
      1. Explicit 3-state FSM (`NORMAL` <-> `FALLBACK` <-> `PROBE`) satisfying Clause 5
         safety fallback under both hard TCP timeouts and soft consecutive SLA violations.
      2. Minimum-payload probe selection (`cost_model.probe_split()`: `layer4` for ResNet-18,
         `features7_13` for MobileNetV3-Large) minimizing outage exposure by ~6-7x vs `input`.
      3. Exponential backoff (`probe_k_min` -> `probe_k_max`) while link remains degraded,
         with instant reset and estimator boost upon recovery.
"""

from __future__ import annotations

from typing import Optional

from .base import DecisionProposal, FallbackConfig, LinkEstimate, LinkObservation, PolicyDecision, StepFeedback
from .cost_model import CostModel


class FallbackController:
    """3-state safety guard and forced-sampling recovery controller (Clause 5)."""

    def __init__(self, cfg: FallbackConfig) -> None:
        self.cfg = cfg
        self.state: str = "NORMAL"
        self.fallback_reason: str = ""
        self.steps_in_fallback: int = 0
        self.probe_interval: int = int(cfg.probe_k_min)
        self.consecutive_misses: int = 0
        self.probe_count: int = 0
        self.fallback_entries: int = 0
        self.recoveries: int = 0
        self._last_was_probe: bool = False

    def reset(self) -> None:
        """Reset FSM state before starting a new trace."""
        self.state = "NORMAL"
        self.fallback_reason = ""
        self.steps_in_fallback = 0
        self.probe_interval = max(1, int(self.cfg.probe_k_min))
        self.consecutive_misses = 0
        self.probe_count = 0
        self.fallback_entries = 0
        self.recoveries = 0
        self._last_was_probe = False

    def hard_timeout_s(self, cost_model: CostModel) -> float:
        """Return safe per-request socket timeout bound for LiveSocketEnv."""
        return max(
            cost_model.all_local_latency_s() * float(self.cfg.hard_timeout_mult),
            float(self.cfg.hard_timeout_min_s),
        )

    def _enter_fallback(self, reason: str, is_outage: bool) -> None:
        if self.state != "FALLBACK":
            self.fallback_entries += 1
            self.steps_in_fallback = 0
            self.probe_interval = max(1, int(self.cfg.probe_k_min))
        self.state = "FALLBACK"
        self.fallback_reason = reason
        if is_outage:
            self.consecutive_misses = 0

    def filter_decision(
        self,
        proposal: DecisionProposal,
        cost_model: CostModel,
        estimate: LinkEstimate,
    ) -> PolicyDecision:
        """Arbitrate final action between Decision Engine proposal, Fallback guard, and Probe."""
        timeout_s = self.hard_timeout_s(cost_model)
        self._last_was_probe = False

        if not self.cfg.enable_fallback:
            return PolicyDecision(
                split_point=proposal.split_point,
                mode="NORMAL",
                pred_latency_s=proposal.pred_latency_s,
                replan_cost_us=proposal.replan_cost_us,
                reason=proposal.switch_reason,
                timeout_s=timeout_s,
            )

        # If currently in NORMAL and Decision Engine itself chooses `all_local`, enter
        # model-driven FALLBACK so Forced Sampling will periodically check for link recovery.
        if self.state == "NORMAL" and proposal.split_point == "all_local":
            self._enter_fallback(reason="model_local_regime", is_outage=False)

        if self.state == "FALLBACK":
            self.steps_in_fallback += 1
            if self.cfg.enable_forced_probe and self.steps_in_fallback >= self.probe_interval:
                # Transition to PROBE using the lightest non-local split point.
                self.state = "PROBE"
                self._last_was_probe = True
                self.probe_count += 1
                probe_sp = cost_model.probe_split()
                return PolicyDecision(
                    split_point=probe_sp,
                    mode="PROBE",
                    pred_latency_s=cost_model.predict(probe_sp, estimate.bw_hat_mbps, estimate.rtt_hat_ms),
                    replan_cost_us=proposal.replan_cost_us,
                    reason=f"forced_probe_k{self.probe_interval}",
                    timeout_s=timeout_s,
                )

            return PolicyDecision(
                split_point="all_local",
                mode="FALLBACK",
                pred_latency_s=cost_model.all_local_latency_s(),
                replan_cost_us=proposal.replan_cost_us,
                reason=self.fallback_reason or "fallback_local",
                timeout_s=None,
            )

        # Normal offloading execution.
        return PolicyDecision(
            split_point=proposal.split_point,
            mode="NORMAL",
            pred_latency_s=proposal.pred_latency_s,
            replan_cost_us=proposal.replan_cost_us,
            reason=proposal.switch_reason,
            timeout_s=timeout_s,
        )

    def observe_outcome(
        self,
        feedback: StepFeedback,
        obs: LinkObservation,
        cost_model: CostModel,
        deadline_ms: Optional[float],
    ) -> bool:
        """Update FSM state after executing step `t`.

        Returns `True` if the estimator should activate fast-adaptation (`boost_mode`),
        e.g., right after a successful Forced Sampling probe indicates link recovery.
        """
        if not self.cfg.enable_fallback:
            return False

        # Hard timeout immediately locks controller into FALLBACK (outage guard).
        if feedback.timed_out:
            if self._last_was_probe:
                self.probe_interval = min(self.probe_interval * 2, int(self.cfg.probe_k_max))
                self.steps_in_fallback = 0
                self.state = "FALLBACK"
                self.fallback_reason = "probe_timeout"
            else:
                self._enter_fallback(reason="hard_timeout", is_outage=True)
            return False

        # Handle result of a Forced Sampling probe.
        if self.state == "PROBE":
            if not obs.valid or obs.bw_obs_mbps is None:
                self.probe_interval = min(self.probe_interval * 2, int(self.cfg.probe_k_max))
                self.steps_in_fallback = 0
                self.state = "FALLBACK"
                self.fallback_reason = "probe_invalid"
                return False

            rtt_eval = obs.rtt_obs_ms if obs.rtt_obs_ms is not None else 20.0
            best_sp, best_lat_s = cost_model.optimal_split(obs.bw_obs_mbps, rtt_eval)
            local_lat_s = cost_model.all_local_latency_s()
            crossover_bw = cost_model.crossover_bw_mbps(rtt_eval)
            bw_ok = (crossover_bw is not None) and (
                obs.bw_obs_mbps >= crossover_bw * float(self.cfg.recover_margin)
            )
            recovered = (best_sp != "all_local") and (best_lat_s < local_lat_s) and bw_ok

            if recovered:
                self.state = "NORMAL"
                self.fallback_reason = ""
                self.steps_in_fallback = 0
                self.probe_interval = max(1, int(self.cfg.probe_k_min))
                self.consecutive_misses = 0
                self.recoveries += 1
                return True  # Signal estimator to boost adaptation to recovered regime

            # Link is still degraded: stay in FALLBACK and apply exponential backoff.
            self.probe_interval = min(self.probe_interval * 2, int(self.cfg.probe_k_max))
            self.steps_in_fallback = 0
            self.state = "FALLBACK"
            self.fallback_reason = "probe_still_degraded"
            return False

        # In NORMAL offloading mode, monitor consecutive material SLA deadline violations
        # (exceeding deadline by > 5% margin so minor boundary jitter does not trigger outage).
        if feedback.split_point != "all_local" and deadline_ms is not None:
            soft_outage_ms = deadline_ms * 1.05
            if feedback.t_e2e_s * 1000.0 > soft_outage_ms:
                self.consecutive_misses += 1
                if self.consecutive_misses >= int(self.cfg.m_miss):
                    self._enter_fallback(reason="soft_sla_outage", is_outage=True)
            else:
                self.consecutive_misses = 0

        return False
