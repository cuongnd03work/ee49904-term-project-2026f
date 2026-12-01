"""Policy package for EE49904 Extension A (Priority-1 Model-Based Adaptive Control)."""

from .adaptive_policy import AdaptivePolicy
from .bandit_estimator import (
    BanditObservation,
    DiscountedLinearEstimator,
    OffloadDelayObserver,
    ResidualDriftEvent,
    ResidualDriftGuard,
)
from .bandit_features import BanditContextTable, build_bandit_context, inspect_model_stage_stats
from .bandit_policy import (
    ANSConfig,
    NonStationaryANSPolicy,
    make_ans_ns_policy,
    make_p2_compact_stat_policy,
    make_p2_discounted_only_policy,
    make_vanilla_ans_policy,
)
from .base import (
    AdaptiveConfig,
    BaseSplitPolicy,
    CostModelConfig,
    DecisionConfig,
    DecisionProposal,
    EstimatorConfig,
    FallbackConfig,
    LinkEstimate,
    LinkObservation,
    PolicyDecision,
    StepFeedback,
)
from .baselines import (
    FixedSplitPolicy,
    make_ema_hysteresis_policy,
    make_ema_only_policy,
    make_no_probe_policy,
    make_reactive_policy,
)
from .bocpd_estimator import (
    BaseChangePointDetector,
    HybridLinkEstimator,
    LibraryBOCPDDetector,
    NumpyBOCPDDetector,
    build_bocpd_detector,
)
from .cost_model import CostModel, SplitProfileEntry
from .decision_engine import SplitDecisionEngine
from .fallback_controller import FallbackController
from .link_monitor import LinkMonitor
from .oracle_adapter import OraclePolicy, find_best_fixed_split

__all__ = [
    "ANSConfig",
    "AdaptiveConfig",
    "AdaptivePolicy",
    "BanditContextTable",
    "BanditObservation",
    "BaseChangePointDetector",
    "BaseSplitPolicy",
    "CostModel",
    "CostModelConfig",
    "DecisionConfig",
    "DecisionProposal",
    "DiscountedLinearEstimator",
    "EstimatorConfig",
    "FallbackConfig",
    "FallbackController",
    "FixedSplitPolicy",
    "HybridLinkEstimator",
    "LibraryBOCPDDetector",
    "LinkEstimate",
    "LinkMonitor",
    "LinkObservation",
    "NonStationaryANSPolicy",
    "NumpyBOCPDDetector",
    "OffloadDelayObserver",
    "OraclePolicy",
    "PolicyDecision",
    "ResidualDriftEvent",
    "ResidualDriftGuard",
    "SplitDecisionEngine",
    "SplitProfileEntry",
    "StepFeedback",
    "build_bandit_context",
    "build_bocpd_detector",
    "find_best_fixed_split",
    "inspect_model_stage_stats",
    "make_ans_ns_policy",
    "make_ema_hysteresis_policy",
    "make_ema_only_policy",
    "make_no_probe_policy",
    "make_p2_compact_stat_policy",
    "make_p2_discounted_only_policy",
    "make_reactive_policy",
    "make_vanilla_ans_policy",
]
