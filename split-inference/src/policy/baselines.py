"""Static baselines and ablation variants built on the unified `BaseSplitPolicy` interface.

Ablation matrix matches Section 5.3(b) of `docs/ARCHITECTURE_EXTENSION_A.md`:
  - `FixedSplitPolicy`: static cut point (used for AlwaysLocal, AlwaysInput, and BestFixed)
  - `make_reactive_policy`: Ablation 1 (raw 1-step BW, no EMA, no BOCPD, no hysteresis)
  - `make_ema_only_policy`: Ablation 2 (steady EMA only, no BOCPD, no hysteresis)
  - `make_ema_hysteresis_policy`: Ablation 3 (EMA + Hysteresis, no BOCPD)
  - `make_no_probe_policy`: Ablation 4 (Full policy WITHOUT Forced Sampling — proves `all_local` trap)
"""

from __future__ import annotations

import copy
from typing import Any, Optional

from .adaptive_policy import AdaptivePolicy
from .base import AdaptiveConfig, BaseSplitPolicy, PolicyDecision, StepFeedback
from .cost_model import CostModel


class FixedSplitPolicy(BaseSplitPolicy):
    """Static baseline that always selects a single predetermined split point."""

    def __init__(self, split_point: str, name: Optional[str] = None) -> None:
        self.split_point = split_point
        self.name = name or f"fix:{split_point}"
        self._cost_model: Optional[CostModel] = None

    def reset(self, cost_model: CostModel, trace_meta: Optional[dict[str, Any]] = None) -> None:
        if self.split_point not in cost_model.entries:
            raise ValueError(
                f"Split point '{self.split_point}' not valid for model '{cost_model.model_name}'. "
                f"Available: {cost_model.split_order}"
            )
        self._cost_model = cost_model

    def decide(self, step_idx: int) -> PolicyDecision:
        if self._cost_model is None:
            raise RuntimeError("FixedSplitPolicy requires reset(cost_model) before decide().")
        pred_s = self._cost_model.predict(self.split_point, bw_mbps=25.0, rtt_ms=20.0)
        return PolicyDecision(
            split_point=self.split_point,
            mode="FIXED",
            pred_latency_s=pred_s,
            replan_cost_us=0.0,
            reason=f"fixed_{self.split_point}",
            timeout_s=None,
        )

    def observe(self, feedback: StepFeedback) -> dict[str, Any]:
        return {
            "bw_obs_mbps": 0.0,
            "rtt_obs_ms": 0.0,
            "obs_valid": False,
            "obs_reason": "fixed_baseline",
            "bw_hat_mbps": 0.0,
            "rtt_hat_ms": 0.0,
            "cp_prob": 0.0,
            "map_run_length": 0,
            "cp_triggered": False,
            "in_boost_mode": False,
            "fallback_state": "FIXED",
            "probe_interval": 0,
            "observe_overhead_us": 0.0,
            "bocpd_backend": "none",
        }


def make_reactive_policy(base_cfg: Optional[AdaptiveConfig] = None) -> AdaptivePolicy:
    """Ablation 1: Raw 1-step reactive baseline (no EMA, no BOCPD, no hysteresis)."""
    cfg = copy.deepcopy(base_cfg or AdaptiveConfig())
    cfg.estimator.enable_ema = False
    cfg.estimator.enable_bocpd = False
    cfg.decision.enable_hysteresis = False
    cfg.decision.enable_sla_filter = False
    # Keep forced probing so reactive policy can escape `all_local` fairly during comparison.
    cfg.fallback.enable_fallback = True
    cfg.fallback.enable_forced_probe = True
    cfg.fallback.m_miss = 999999  # Do not trigger soft SLA outage; purely reactive to BW
    return AdaptivePolicy(cfg, name="ablation_reactive")


def make_ema_only_policy(base_cfg: Optional[AdaptiveConfig] = None) -> AdaptivePolicy:
    """Ablation 2: Steady EMA smoothing only (no BOCPD boost, no hysteresis)."""
    cfg = copy.deepcopy(base_cfg or AdaptiveConfig())
    cfg.estimator.enable_ema = True
    cfg.estimator.enable_bocpd = False
    cfg.decision.enable_hysteresis = False
    cfg.fallback.enable_fallback = True
    cfg.fallback.enable_forced_probe = True
    return AdaptivePolicy(cfg, name="ablation_ema_only")


def make_ema_hysteresis_policy(base_cfg: Optional[AdaptiveConfig] = None) -> AdaptivePolicy:
    """Ablation 3: Steady EMA + Hysteresis (no BOCPD changepoint boost)."""
    cfg = copy.deepcopy(base_cfg or AdaptiveConfig())
    cfg.estimator.enable_ema = True
    cfg.estimator.enable_bocpd = False
    cfg.decision.enable_hysteresis = True
    cfg.fallback.enable_fallback = True
    cfg.fallback.enable_forced_probe = True
    return AdaptivePolicy(cfg, name="ablation_ema_hysteresis")


def make_no_probe_policy(base_cfg: Optional[AdaptiveConfig] = None) -> AdaptivePolicy:
    """Ablation 4: Full adaptive policy WITHOUT Forced Sampling (proves `all_local` blind spot)."""
    cfg = copy.deepcopy(base_cfg or AdaptiveConfig())
    cfg.fallback.enable_fallback = True
    cfg.fallback.enable_forced_probe = False
    return AdaptivePolicy(cfg, name="ablation_no_probe")
