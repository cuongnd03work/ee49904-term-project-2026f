"""Shared data schemas, configuration objects, and policy interfaces for Extension A.

All policy implementations (Priority-1 Model-Based Adaptive Policy, ablation variants,
static baselines, Oracle adapter, and optional future RL/Bandit policies) inherit from
`BaseSplitPolicy` so they execute identically across both ScenarioModelEnv and
LiveSocketEnv without data leakage.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from .cost_model import CostModel


@dataclass
class StepFeedback:
    """Measured or simulated execution feedback returned by SplitEnv after step `t`.

    All timing fields are in seconds (`_s`), matching `starter/split_serve.py`.
    Note that `StepFeedback` intentionally excludes ground-truth trace bandwidth
    so causal policies can only infer link speed from `nbytes_sent` and measured wire timings.
    """

    step_idx: int
    split_point: str
    nbytes_sent: int
    t_dev_s: float
    t_ser_s: float
    t_wire_s: float
    t_deser_s: float
    t_remote_s: float
    t_rtt_s: float
    t_e2e_s: float
    timed_out: bool = False
    reconnected: bool = False


@dataclass
class LinkObservation:
    """Strictly causal passive link observation extracted by Block 2 (`LinkMonitor`)."""

    valid: bool
    bw_obs_mbps: Optional[float]
    rtt_obs_ms: Optional[float]
    transfer_s: float
    reason: str  # "ok" | "all_local_skip" | "timeout" | "degenerate_transfer"


@dataclass
class LinkEstimate:
    """Current link state estimate emitted by Block 3 (`HybridLinkEstimator`)."""

    bw_hat_mbps: float
    rtt_hat_ms: float
    cp_prob: float = 0.0
    map_run_length: int = 0
    cp_triggered: bool = False
    in_boost_mode: bool = False
    valid_samples_seen: int = 0


@dataclass
class DecisionProposal:
    """Candidate split decision produced by Block 4 (`SplitDecisionEngine`)."""

    split_point: str
    pred_latency_s: float
    curr_pred_latency_s: float
    switched: bool
    switch_reason: str  # "stay_optimal" | "stay_hysteresis" | "switch_gain" | "switch_sla_rescue" | "switch_cp_boost"
    replan_cost_us: float


@dataclass
class PolicyDecision:
    """Final action chosen by a policy at step `t` before observing step `t`'s link."""

    split_point: str
    mode: str  # "NORMAL" | "FALLBACK" | "PROBE" | "ORACLE" | "FIXED"
    pred_latency_s: float
    replan_cost_us: float
    reason: str = ""
    timeout_s: Optional[float] = None


@dataclass
class EstimatorConfig:
    """Hyperparameters for Block 3 (Log-Space BOCPD + Dual-Speed EMA)."""

    bocpd_backend: str = "auto"  # "library" | "numpy" | "auto"
    hazard_lam: float = 50.0
    hazard_type: str = "constant"  # "constant" | "negative_binomial"
    negbin_k: int = 3
    negbin_p: float = 0.06
    student_t_alpha: float = 0.5
    student_t_beta: float = 0.05
    student_t_kappa: float = 0.5
    student_t_mu: float = 3.0
    max_run_length: int = 50
    cp_lag: int = 2
    cp_threshold: float = 0.5
    map_drop_min: int = 5
    cp_cooldown_steps: int = 2
    alpha_low: float = 0.25
    alpha_high: float = 0.85
    alpha_rtt: float = 0.30
    rtt_spike_ratio: float = 2.0
    boost_window: int = 3
    bw_init_mbps: float = 25.0
    rtt_init_ms: float = 20.0
    enable_bocpd: bool = True
    enable_ema: bool = True


@dataclass
class DecisionConfig:
    """Hyperparameters for Block 4 (SLA Filter + Hysteresis)."""

    hysteresis_theta: float = 0.08
    cp_bypass_gain: float = 0.02
    deadline_ratio: Optional[float] = 1.0  # Relative to T_all_local (Decision 2)
    deadline_ms: Optional[float] = None  # Explicit fixed ms override if set
    enable_hysteresis: bool = True
    enable_sla_filter: bool = True


@dataclass
class FallbackConfig:
    """Hyperparameters for Block 5 (Clause 5 Outage Fallback + Forced Sampling Probe)."""

    probe_k_min: int = 6
    probe_k_max: int = 12
    m_miss: int = 2
    recover_margin: float = 1.05
    hard_timeout_mult: float = 2.5
    hard_timeout_min_s: float = 0.25
    enable_fallback: bool = True
    enable_forced_probe: bool = True


@dataclass
class CostModelConfig:
    """Flags for Block 1 (`CostModel`)."""

    include_q2_overhead: bool = True
    enable_runtime_sf: bool = False
    sf_beta: float = 0.10
    enable_server_sf: bool = False
    server_sf_beta: float = 0.50


@dataclass
class AdaptiveConfig:
    """Complete serializable configuration for Priority-1 AdaptivePolicy."""

    config_version: str = "adaptive_v1_default"
    description: str = ""
    estimator: EstimatorConfig = field(default_factory=EstimatorConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    fallback: FallbackConfig = field(default_factory=FallbackConfig)
    cost_model: CostModelConfig = field(default_factory=CostModelConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AdaptiveConfig":
        """Construct an `AdaptiveConfig` from a JSON-compatible dictionary."""
        return cls(
            config_version=data.get("config_version", "adaptive_v1_custom"),
            description=data.get("description", ""),
            estimator=EstimatorConfig(**data.get("estimator", {})),
            decision=DecisionConfig(**data.get("decision", {})),
            fallback=FallbackConfig(**data.get("fallback", {})),
            cost_model=CostModelConfig(**data.get("cost_model", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "AdaptiveConfig":
        """Load an `AdaptiveConfig` from a JSON file."""
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        """Save configuration cleanly as formatted JSON."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


class BaseSplitPolicy(ABC):
    """Abstract base class for all split-inference policies.

    Execution contract per trace:
      1. `reset(cost_model, trace_meta)` is called once before step 0.
      2. For each step `t = 0 .. T-1`:
         a. `decision = policy.decide(t)` selects `split_point` using ONLY history <= t-1
            (except for the non-causal `OraclePolicy` upper bound).
         b. `feedback = env.step(t, decision.split_point, timeout_s=decision.timeout_s)`.
         c. `telemetry = policy.observe(feedback)` updates internal state and returns
            diagnostic fields for per-step CSV logging.
    """

    name: str = "base"

    @abstractmethod
    def reset(self, cost_model: "CostModel", trace_meta: Optional[dict[str, Any]] = None) -> None:
        """Reset all internal state before starting a new trace."""

    @abstractmethod
    def decide(self, step_idx: int) -> PolicyDecision:
        """Select split point for `step_idx` strictly using causal state up to `step_idx - 1`."""

    @abstractmethod
    def observe(self, feedback: StepFeedback) -> dict[str, Any]:
        """Consume execution feedback from step `step_idx` and return telemetry metrics."""
