"""Blocks 5-6 of Priority 2: Vanilla ANS (2A) & Non-Stationary ANS-NS (2B) Policies.

Implements `BaseSplitPolicy` so both Priority-2 variants plug directly into the existing
`ScenarioModelEnv`, `LiveSocketEnv`, `run_episode()`, and Acceptance Clauses 1-5 suite.

Provenance:
  - `VanillaANSPolicy` (Variant 2A): Faithful reproduction of Zhang et al. (2021) Alg. 1
    and `external_ref/ANS/muLinUCB.py` (`gamma=1.0`, normalized 7-D context, LCB rule,
    and Doubling-Trick Forced Sampling `ceil(T_i^0.25)`).
  - `NonStationaryANSPolicy` (Variant 2B — `ANS-NS`): Team-proposed Priority-2 architecture
    combining 4-D normalized physical features (with RTT intercept), Stabilized Discounted
    Ridge (`D-LinUCB`), Residual-Space BOCPD Soft-Reset (Clause 4), SLA-Safety LCB weight +
    relative Hysteresis (Clause 2), and Outage-Safe Min-Payload Forced Sampling (Clause 5).
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .bandit_estimator import DiscountedLinearEstimator, OffloadDelayObserver, ResidualDriftGuard
from .bandit_features import BanditContextTable, build_bandit_context
from .base import BaseSplitPolicy, PolicyDecision, StepFeedback
from .cost_model import CostModel


@dataclass
class ANSFeatureConfig:
    feature_mode: str = "compact_3d"  # "compact_3d" | "compact_4d" | "ans_7d_norm"
    tail_proxy: str = "device_stage_ratio"  # "flops" | "device_stage_ratio"
    include_intercept: bool = True


@dataclass
class ANSRegressorConfig:
    discount_gamma: float = 0.85
    ridge_lambda: float = 0.02
    gamma_reset: float = 0.25


@dataclass
class ANSDriftConfig:
    enable_residual_bocpd: bool = True
    bocpd_backend: str = "auto"
    hazard_lam: float = 60.0
    cp_lag: int = 2
    cp_threshold: float = 0.50
    min_abs_log_residual: float = 0.25
    max_run_length: int = 50
    cp_cooldown_steps: int = 3


@dataclass
class ANSDecisionConfig:
    alpha_ucb: float = 0.005
    l_safe: float = 0.80
    l_explore: float = 0.0
    sla_warn_ratio: float = 0.85
    hysteresis_theta: float = 0.08
    cp_bypass_gain: float = 0.02
    deadline_ratio: Optional[float] = 1.0
    deadline_ms: Optional[float] = None
    enable_hysteresis: bool = True
    enable_sla_filter: bool = True


@dataclass
class ANSFallbackConfig:
    mode: str = "min_payload_safe"  # "min_payload_safe" | "doubling_trick"
    probe_k_min: int = 6
    probe_k_max: int = 12
    m_miss: int = 2
    hard_timeout_mult: float = 2.5
    hard_timeout_min_s: float = 0.25
    doubling_t0: int = 200
    doubling_mu: float = 0.25
    enable_fallback: bool = True
    enable_forced_probe: bool = True


@dataclass
class ANSConfig:
    """Complete serializable configuration for Priority-2 ANS policies."""

    config_version: str = "ans_v2_default"
    description: str = ""
    features: ANSFeatureConfig = field(default_factory=ANSFeatureConfig)
    regressor: ANSRegressorConfig = field(default_factory=ANSRegressorConfig)
    drift: ANSDriftConfig = field(default_factory=ANSDriftConfig)
    decision: ANSDecisionConfig = field(default_factory=ANSDecisionConfig)
    fallback: ANSFallbackConfig = field(default_factory=ANSFallbackConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ANSConfig":
        return cls(
            config_version=data.get("config_version", "ans_v2_custom"),
            description=data.get("description", ""),
            features=ANSFeatureConfig(**data.get("features", {})),
            regressor=ANSRegressorConfig(**data.get("regressor", {})),
            drift=ANSDriftConfig(**data.get("drift", {})),
            decision=ANSDecisionConfig(**data.get("decision", {})),
            fallback=ANSFallbackConfig(**data.get("fallback", {})),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ANSConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


class NonStationaryANSPolicy(BaseSplitPolicy):
    """Priority-2 Contextual Bandit Controller (`ANS-NS` and parameterized ablations)."""

    def __init__(self, config: Optional[ANSConfig] = None, name: str = "ans_ns") -> None:
        self.config = config or ANSConfig()
        self.name = name
        self.observer = OffloadDelayObserver()

        self._ctx: Optional[BanditContextTable] = None
        self._cost_model: Optional[CostModel] = None
        self._reg: Optional[DiscountedLinearEstimator] = None
        self._drift: Optional[ResidualDriftGuard] = None

        # Online controller state
        self._curr_split: Optional[str] = None
        self._last_decision: Optional[PolicyDecision] = None
        self._last_pred_offload_s: float = 0.0
        self._last_cp_triggered: bool = False
        self._prev_sla_stressed: bool = False
        self._last_e2e_s: float = 0.0
        self._last_observe_overhead_us: float = 0.0

        # Block 6 FSM & Doubling-Trick state
        self._fb_state: str = "NORMAL"
        self._fb_reason: str = ""
        self._steps_in_fb: int = 0
        self._probe_interval: int = int(self.config.fallback.probe_k_min)
        self._consecutive_misses: int = 0
        self._doubling_phase_len: int = int(self.config.fallback.doubling_t0)
        self._doubling_frame_in_phase: int = 0
        self._doubling_force_period: int = 4

    def reset(self, cost_model: CostModel, trace_meta: Optional[dict[str, Any]] = None) -> None:
        """Build zero-edge-profiling feature table and reset online bandit state."""
        self._cost_model = cost_model
        self._ctx = build_bandit_context(
            cost_model,
            feature_mode=self.config.features.feature_mode,
            tail_proxy=self.config.features.tail_proxy,
            include_intercept=self.config.features.include_intercept,
        )
        self._reg = DiscountedLinearEstimator(
            dim=self._ctx.dim,
            discount_gamma=self.config.regressor.discount_gamma,
            ridge_lambda=self.config.regressor.ridge_lambda,
        )
        self._drift = ResidualDriftGuard(
            enable=self.config.drift.enable_residual_bocpd,
            bocpd_backend=self.config.drift.bocpd_backend,
            hazard_lam=self.config.drift.hazard_lam,
            cp_lag=self.config.drift.cp_lag,
            cp_threshold=self.config.drift.cp_threshold,
            min_abs_log_residual=self.config.drift.min_abs_log_residual,
            max_run_length=self.config.drift.max_run_length,
            cp_cooldown_steps=self.config.drift.cp_cooldown_steps,
            base_gamma=self.config.regressor.discount_gamma,
            gamma_reset=self.config.regressor.gamma_reset,
            warmup_updates=max(2, self._ctx.dim),
        )
        self._curr_split = None
        self._last_decision = None
        self._last_pred_offload_s = 0.0
        self._last_cp_triggered = False
        self._prev_sla_stressed = False
        self._last_e2e_s = 0.0
        self._last_observe_overhead_us = 0.0

        self._fb_state = "NORMAL"
        self._fb_reason = ""
        self._steps_in_fb = 0
        self._probe_interval = max(1, int(self.config.fallback.probe_k_min))
        self._consecutive_misses = 0
        self._doubling_phase_len = max(10, int(self.config.fallback.doubling_t0))
        self._doubling_frame_in_phase = 0
        self._doubling_force_period = max(
            1, int(math.ceil(self._doubling_phase_len ** float(self.config.fallback.doubling_mu)))
        )

    def _hard_timeout_s(self) -> float:
        assert self._ctx is not None
        d_local = self._ctx.front_delay_s["all_local"]
        return max(
            d_local * float(self.config.fallback.hard_timeout_mult),
            float(self.config.fallback.hard_timeout_min_s),
        )

    def _resolve_deadline_ms(self) -> Optional[float]:
        assert self._ctx is not None
        if not self.config.decision.enable_sla_filter:
            return None
        if self.config.decision.deadline_ms is not None:
            return float(self.config.decision.deadline_ms)
        if self.config.decision.deadline_ratio is not None:
            return float(self.config.decision.deadline_ratio) * (self._ctx.front_delay_s["all_local"] * 1000.0)
        return None

    def _enter_fallback(self, reason: str, is_outage: bool) -> None:
        if self._fb_state != "FALLBACK":
            self._steps_in_fb = 0
            self._probe_interval = max(1, int(self.config.fallback.probe_k_min))
        self._fb_state = "FALLBACK"
        self._fb_reason = reason
        if is_outage:
            self._consecutive_misses = 0

    def decide(self, step_idx: int) -> PolicyDecision:
        """Select split point via SLA-aware LCB + Hysteresis + Forced Sampling Guard."""
        if self._ctx is None or self._reg is None:
            raise RuntimeError("Policy must be reset(cost_model) before decide().")

        t0 = time.perf_counter()
        deadline_ms = self._resolve_deadline_ms()
        timeout_s = self._hard_timeout_s()

        # Block 5: Compute mean and LCB delay predictions for every split point.
        l_weight = (
            float(self.config.decision.l_safe)
            if self._prev_sla_stressed
            else float(self.config.decision.l_explore)
        )
        sqrt_one_minus_l = math.sqrt(max(0.0, 1.0 - l_weight))
        alpha = float(self.config.decision.alpha_ucb)

        mean_map: dict[str, float] = {}
        lcb_map: dict[str, float] = {}
        offload_pred_map: dict[str, float] = {}

        for sp in self._ctx.split_order:
            df = self._ctx.front_delay_s[sp]
            if sp == "all_local":
                mean_map[sp] = df
                lcb_map[sp] = df
                offload_pred_map[sp] = 0.0
            else:
                x = self._ctx.features[sp]
                d_e_hat = self._reg.predict_offload_s(x)
                u = alpha * sqrt_one_minus_l * self._reg.uncertainty(x)
                mean_map[sp] = df + d_e_hat
                lcb_map[sp] = max(df, df + d_e_hat - u)
                offload_pred_map[sp] = d_e_hat

        # Warm-start: before the first valid offload sample (and only when not already in
        # FALLBACK from a step-0 timeout), start on the lightest non-local cut (`probe_split`).
        if (
            self._reg.n_updates == 0
            and self._fb_state == "NORMAL"
            and self.config.fallback.mode == "min_payload_safe"
        ):
            sp_init = self._ctx.probe_split
            replan_us = (time.perf_counter() - t0) * 1e6 + self._last_observe_overhead_us
            dec = PolicyDecision(
                split_point=sp_init,
                mode="NORMAL",
                pred_latency_s=mean_map[sp_init],
                replan_cost_us=replan_us,
                reason="bandit_cold_start_probe",
                timeout_s=timeout_s,
            )
            self._last_decision = dec
            self._last_pred_offload_s = offload_pred_map[sp_init]
            return dec

        # Step 5a: SLA feasibility filter (after bandit has warmed up enough to estimate mean).
        if deadline_ms is not None and self._reg.n_updates >= self._ctx.dim:
            feasible = [sp for sp, lat_s in mean_map.items() if lat_s * 1000.0 <= deadline_ms]
            candidates = feasible if feasible else list(self._ctx.split_order)
        else:
            candidates = list(self._ctx.split_order)

        sp_best = min(candidates, key=lambda sp: lcb_map[sp])

        # Step 5b: Relative Hysteresis with SLA-margin & BOCPD urgency bypass.
        reason = "stay_optimal"
        if self._curr_split is None or self._curr_split not in lcb_map or sp_best == self._curr_split:
            sp_cand = sp_best
        else:
            curr = self._curr_split
            rel_gain = (lcb_map[curr] - lcb_map[sp_best]) / max(lcb_map[curr], 1e-9)
            sla_thresh = (
                deadline_ms * (1.0 + float(self.config.decision.hysteresis_theta))
                if deadline_ms is not None
                else None
            )
            curr_violates_sla = (
                sla_thresh is not None
                and self._reg.n_updates >= self._ctx.dim
                and (mean_map[curr] * 1000.0 > sla_thresh)
                and (mean_map[sp_best] * 1000.0 <= deadline_ms)
            )
            if not self.config.decision.enable_hysteresis:
                sp_cand, reason = sp_best, "switch_gain"
            elif curr_violates_sla:
                sp_cand, reason = sp_best, "switch_sla_rescue"
            elif self._last_cp_triggered and rel_gain > float(self.config.decision.cp_bypass_gain):
                sp_cand, reason = sp_best, "switch_cp_boost"
            elif rel_gain >= float(self.config.decision.hysteresis_theta):
                sp_cand, reason = sp_best, "switch_gain"
            else:
                sp_cand, reason = curr, "stay_hysteresis"

        # Block 6: Forced Sampling & Outage Guard arbitration.
        if self.config.fallback.mode == "doubling_trick":
            # Faithful Zhang et al. (2021) Mitigation #2 + Doubling Trick (`muLinUCB.py` lines 52-84).
            self._doubling_frame_in_phase += 1
            if self._doubling_frame_in_phase > self._doubling_phase_len:
                self._doubling_phase_len *= 2
                self._doubling_frame_in_phase = 1
                self._doubling_force_period = max(
                    1, int(math.ceil(self._doubling_phase_len ** float(self.config.fallback.doubling_mu)))
                )
            if (
                self.config.fallback.enable_forced_probe
                and (self._doubling_frame_in_phase % self._doubling_force_period == 0)
                and sp_cand == "all_local"
            ):
                non_local = [sp for sp in self._ctx.split_order if sp != "all_local"]
                sp_final = min(non_local, key=lambda sp: lcb_map[sp])
                mode = "PROBE"
                reason = f"ans_doubling_probe_k{self._doubling_force_period}"
            else:
                sp_final = sp_cand
                mode = "FALLBACK" if sp_final == "all_local" else "NORMAL"
            req_timeout = None if sp_final == "all_local" else timeout_s
        else:
            # Team-proposed Outage-Safe Min-Payload Forced Sampling (`ANS-NS`).
            if self.config.fallback.enable_fallback and self._fb_state == "NORMAL" and sp_cand == "all_local":
                self._enter_fallback("model_local_regime", is_outage=False)

            if self.config.fallback.enable_fallback and self._fb_state == "FALLBACK":
                self._steps_in_fb += 1
                if self.config.fallback.enable_forced_probe and self._steps_in_fb >= self._probe_interval:
                    self._fb_state = "PROBE"
                    # Under hard socket timeouts, strictly probe minimum-payload cut; otherwise
                    # pick lowest-LCB cut within the compact safe-payload set (<= 50% max_bytes)
                    # so black-box ANS-NS can discover intermediate bottleneck cuts without risking `input`.
                    if self._fb_reason in ("hard_timeout", "probe_timeout"):
                        sp_final = self._ctx.probe_split
                    else:
                        sp_final = min(self._ctx.safe_probe_splits, key=lambda sp: lcb_map[sp])
                    mode = "PROBE"
                    reason = f"forced_probe_k{self._probe_interval}"
                    req_timeout = timeout_s
                else:
                    sp_final = "all_local"
                    mode = "FALLBACK"
                    reason = self._fb_reason or "fallback_local"
                    req_timeout = None
            else:
                sp_final = sp_cand
                mode = "NORMAL"
                req_timeout = None if sp_final == "all_local" else timeout_s

        replan_us = (time.perf_counter() - t0) * 1e6 + self._last_observe_overhead_us
        dec = PolicyDecision(
            split_point=sp_final,
            mode=mode,
            pred_latency_s=mean_map[sp_final],
            replan_cost_us=replan_us,
            reason=reason,
            timeout_s=req_timeout,
        )
        self._last_decision = dec
        self._last_pred_offload_s = offload_pred_map[sp_final]
        return dec

    def observe(self, feedback: StepFeedback) -> dict[str, Any]:
        """Update Residual-BOCPD, Discounted Ridge Regressor, and Fallback FSM from scalar `d_e`."""
        if self._ctx is None or self._reg is None or self._drift is None:
            raise RuntimeError("Policy must be reset(cost_model) before observe().")

        t0 = time.perf_counter()
        obs = self.observer.extract(feedback)
        self._last_e2e_s = obs.e2e_delay_s
        deadline_ms = self._resolve_deadline_ms()
        local_s = self._ctx.front_delay_s["all_local"]

        cp_prob = 0.0
        cp_triggered = False
        map_rl = 0
        log_res = 0.0
        gamma_eff = self.config.regressor.discount_gamma

        # Track SLA stress for next step's safety exploration weight L_t.
        if deadline_ms is not None:
            self._prev_sla_stressed = (
                feedback.timed_out
                or (feedback.t_e2e_s * 1000.0 > deadline_ms * float(self.config.decision.sla_warn_ratio))
            )
        else:
            self._prev_sla_stressed = feedback.timed_out

        # Handle hard timeout immediately (Clause 5 + Clause 4 outage drift).
        if obs.timed_out:
            cp_triggered = self._fb_state == "NORMAL"
            cp_prob = 1.0 if cp_triggered else 0.0
            if self.config.fallback.mode == "min_payload_safe" and self.config.fallback.enable_fallback:
                if self._fb_state == "PROBE":
                    self._probe_interval = min(self._probe_interval * 2, int(self.config.fallback.probe_k_max))
                    self._steps_in_fb = 0
                    self._fb_state = "FALLBACK"
                    self._fb_reason = "probe_timeout"
                else:
                    self._enter_fallback("hard_timeout", is_outage=True)
            self._last_cp_triggered = cp_triggered
            self._last_observe_overhead_us = (time.perf_counter() - t0) * 1e6
            return self._build_telem(obs, cp_prob, map_rl, cp_triggered, log_res, gamma_eff)

        # Skip regression update on `all_local` (x = 0 -> zero information about edge/network).
        if not obs.valid:
            self._curr_split = "all_local"
            self._last_cp_triggered = False
            self._last_observe_overhead_us = (time.perf_counter() - t0) * 1e6
            return self._build_telem(obs, 0.0, 0, False, 0.0, gamma_eff)

        # Valid offload feedback: check Residual-BOCPD drift and update Discounted Ridge.
        x = self._ctx.features[obs.split_point]
        drift_ev = self._drift.observe(obs.offload_delay_s, self._last_pred_offload_s, self._reg.n_updates)
        log_res = drift_ev.log_residual
        cp_prob = drift_ev.cp_prob
        map_rl = drift_ev.map_run_length
        cp_triggered = drift_ev.cp_triggered
        gamma_eff = drift_ev.gamma_eff

        # Handle PROBE outcome in `min_payload_safe` mode.
        if self.config.fallback.mode == "min_payload_safe" and self._fb_state == "PROBE":
            # Only apply soft covariance reset if the probe genuinely improved relative to the
            # degraded prediction or beat `all_local`; resetting blindly on a still-degraded probe
            # would collapse unprobed feature weights toward zero and cause false recovery.
            pred_probe_s = max(self._last_pred_offload_s, 1e-3)
            probe_improved = (obs.e2e_delay_s < local_s) or (obs.offload_delay_s < 0.75 * pred_probe_s)
            if probe_improved:
                probe_gamma = min(gamma_eff, float(self.config.regressor.gamma_reset))
                # Rescale accumulated target vector proportionally when delay drops sharply so
                # relative feature slopes across all cuts track the recovered regime immediately.
                scale = max(0.05, min(1.0, obs.offload_delay_s / pred_probe_s))
                self._reg.b = self._reg.b * scale
                self._reg.update(x, obs.offload_delay_s, gamma_override=probe_gamma)
            else:
                probe_gamma = float(self.config.regressor.discount_gamma)
                self._reg.update(x, obs.offload_delay_s, gamma_override=probe_gamma)

            best_offload_s = min(
                self._ctx.front_delay_s[sp] + self._reg.predict_offload_s(self._ctx.features[sp])
                for sp in self._ctx.split_order
                if sp != "all_local"
            )
            recovered = (obs.e2e_delay_s < local_s) or (best_offload_s < local_s * 0.98)
            if recovered:
                self._fb_state = "NORMAL"
                self._fb_reason = ""
                self._steps_in_fb = 0
                self._probe_interval = max(1, int(self.config.fallback.probe_k_min))
                self._consecutive_misses = 0
                self._curr_split = None
                cp_triggered = True
                cp_prob = 1.0
            else:
                self._probe_interval = min(self._probe_interval * 2, int(self.config.fallback.probe_k_max))
                self._steps_in_fb = 0
                self._fb_state = "FALLBACK"
                self._fb_reason = "probe_still_degraded"
            self._last_cp_triggered = cp_triggered
            self._last_observe_overhead_us = (time.perf_counter() - t0) * 1e6
            return self._build_telem(obs, cp_prob, map_rl, cp_triggered, log_res, probe_gamma)

        # Standard NORMAL (or doubling_trick) update.
        self._reg.update(x, obs.offload_delay_s, gamma_override=gamma_eff)
        self._curr_split = obs.split_point

        if (
            self.config.fallback.mode == "min_payload_safe"
            and self.config.fallback.enable_fallback
            and deadline_ms is not None
            and self._reg.n_updates >= 3
        ):
            soft_outage_ms = deadline_ms * (1.0 + float(self.config.decision.hysteresis_theta))
            if obs.e2e_delay_s * 1000.0 > soft_outage_ms:
                self._consecutive_misses += 1
                if self._consecutive_misses >= int(self.config.fallback.m_miss):
                    self._enter_fallback("soft_sla_outage", is_outage=True)
            else:
                self._consecutive_misses = 0

        self._last_cp_triggered = cp_triggered
        self._last_observe_overhead_us = (time.perf_counter() - t0) * 1e6
        return self._build_telem(obs, cp_prob, map_rl, cp_triggered, log_res, gamma_eff)

    def _build_telem(
        self,
        obs,
        cp_prob: float,
        map_rl: int,
        cp_triggered: bool,
        log_res: float,
        gamma_eff: float,
    ) -> dict[str, Any]:
        # Note: ANS never extracts bandwidth directly, so bw_obs/bw_hat are recorded as 0.0
        # while residual drift & fallback telemetry populate the standard episode schema.
        return {
            "bw_obs_mbps": 0.0,
            "rtt_obs_ms": 0.0,
            "obs_valid": obs.valid,
            "obs_reason": obs.reason,
            "bw_hat_mbps": 0.0,
            "rtt_hat_ms": 0.0,
            "cp_prob": cp_prob,
            "map_run_length": map_rl,
            "cp_triggered": cp_triggered,
            "in_boost_mode": gamma_eff < self.config.regressor.discount_gamma,
            "fallback_state": self._fb_state,
            "probe_interval": self._probe_interval,
            "observe_overhead_us": self._last_observe_overhead_us,
            "bocpd_backend": self._drift.active_backend if self._drift else "disabled",
            "log_residual": log_res,
            "theta_hat_ms": (
                [round(float(v) * 1000.0, 3) for v in self._reg.theta_hat[:4]]
                if self._reg is not None
                else []
            ),
        }


def make_vanilla_ans_policy(
    base_cfg: Optional[ANSConfig] = None,
    name: str = "vanilla_ans",
) -> NonStationaryANSPolicy:
    """Variant 2A: Faithful Zhang et al. (2021) mu-LinUCB + Doubling Trick baseline."""
    cfg = copy.deepcopy(base_cfg or ANSConfig())
    cfg.features.feature_mode = "ans_7d_norm"
    cfg.features.include_intercept = True  # Keep numerical stability; disable via flag for raw 7D check
    cfg.regressor.discount_gamma = 1.0  # Stationary accumulation as in original paper
    cfg.drift.enable_residual_bocpd = False
    cfg.decision.enable_hysteresis = False
    cfg.decision.enable_sla_filter = False
    cfg.decision.l_safe = 0.2
    cfg.decision.l_explore = 0.2
    cfg.fallback.mode = "doubling_trick"
    cfg.fallback.enable_fallback = False
    cfg.fallback.enable_forced_probe = True
    return NonStationaryANSPolicy(cfg, name=name)


def make_p2_compact_stat_policy(base_cfg: Optional[ANSConfig] = None) -> NonStationaryANSPolicy:
    """P2 Ablation 2B-1: Compact 3-D physical features + Min-Payload Guard, stationary (gamma=1.0, no BOCPD)."""
    cfg = copy.deepcopy(base_cfg or ANSConfig())
    cfg.features.feature_mode = "compact_3d"
    cfg.regressor.discount_gamma = 1.0
    cfg.drift.enable_residual_bocpd = False
    return NonStationaryANSPolicy(cfg, name="p2_compact_stat")


def make_p2_discounted_only_policy(base_cfg: Optional[ANSConfig] = None) -> NonStationaryANSPolicy:
    """P2 Ablation 2B-2: Compact 3-D + Discounted Ridge (gamma<1), without Residual-BOCPD reset."""
    cfg = copy.deepcopy(base_cfg or ANSConfig())
    cfg.features.feature_mode = "compact_3d"
    cfg.drift.enable_residual_bocpd = False
    return NonStationaryANSPolicy(cfg, name="p2_discounted_only")


def make_ans_ns_policy(
    base_cfg: Optional[ANSConfig] = None,
    name: str = "ans_ns",
) -> NonStationaryANSPolicy:
    """Variant 2B: Full Non-Stationary ANS-NS (4-D + Discounted Ridge + Residual-BOCPD + Clause 5)."""
    return NonStationaryANSPolicy(copy.deepcopy(base_cfg or ANSConfig()), name=name)
