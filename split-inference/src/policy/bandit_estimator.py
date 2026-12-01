"""Blocks 2-4 of Priority 2 (ANS-NS): Limited Delay Observer, Discounted Ridge, Residual BOCPD.

Provenance:
  - Block 2 (`OffloadDelayObserver`): Follows ANS (Zhang et al., 2021, Sec. 2.2 &
    `client_camera_main.py::getActualDelay`) — observes ONLY scalar end-to-end offload
    delay `d_e = t_ser + t_wire` without server compute/RTT decomposition.
  - Block 3 (`DiscountedLinearEstimator`): Upgrades ANS's stationary Ridge regression
    (`muLinUCB.py` lines 44-45, 86-89) with Stabilized Discounted LinUCB
    (Russac et al., NeurIPS 2019) and deterministic prior initialization `lambda_0 * I`.
  - Block 4 (`ResidualDriftGuard`): Team proposal applying streaming BOCPD
    (`BaseChangePointDetector` from Priority 1) to the log-ratio prediction residual
    `e_t = ln(d_e_obs / d_e_pred)` so both network shifts AND unexpected edge-server
    contention trigger a rapid soft covariance reset (`gamma_reset`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .base import EstimatorConfig, StepFeedback
from .bocpd_estimator import BaseChangePointDetector, build_bocpd_detector


@dataclass
class BanditObservation:
    """Strictly limited passive delay observation extracted by Block 2."""

    valid: bool
    split_point: str
    offload_delay_s: float  # d_e = t_ser_s + t_wire_s (seconds)
    e2e_delay_s: float
    timed_out: bool
    reason: str  # "ok" | "all_local_skip" | "timeout"


class OffloadDelayObserver:
    """Block 2: Extracts scalar offload delay `d_e` without reading server-side internals."""

    def extract(self, feedback: StepFeedback) -> BanditObservation:
        if feedback.split_point == "all_local" or feedback.nbytes_sent <= 0:
            return BanditObservation(
                valid=False,
                split_point=feedback.split_point,
                offload_delay_s=0.0,
                e2e_delay_s=feedback.t_e2e_s,
                timed_out=False,
                reason="all_local_skip",
            )
        if feedback.timed_out:
            return BanditObservation(
                valid=False,
                split_point=feedback.split_point,
                offload_delay_s=max(0.0, feedback.t_ser_s + feedback.t_wire_s),
                e2e_delay_s=feedback.t_e2e_s,
                timed_out=True,
                reason="timeout",
            )
        d_e = max(0.0, feedback.t_ser_s + feedback.t_wire_s)
        return BanditObservation(
            valid=True,
            split_point=feedback.split_point,
            offload_delay_s=d_e,
            e2e_delay_s=feedback.t_e2e_s,
            timed_out=False,
            reason="ok",
        )


class DiscountedLinearEstimator:
    """Block 3: Stabilized Discounted Ridge Regressor for online `d_e = theta^T x` estimation."""

    def __init__(
        self,
        dim: int,
        discount_gamma: float = 0.85,
        ridge_lambda: float = 0.25,
    ) -> None:
        self.dim = int(dim)
        self.discount_gamma = max(0.05, min(1.0, float(discount_gamma)))
        self.ridge_lambda = max(1e-4, float(ridge_lambda))
        self._eye = np.eye(self.dim, dtype=np.float64)
        self.A = self.ridge_lambda * self._eye.copy()
        self.b = np.zeros(self.dim, dtype=np.float64)
        self.A_inv = (1.0 / self.ridge_lambda) * self._eye.copy()
        self.theta_hat = np.zeros(self.dim, dtype=np.float64)
        self.n_updates: int = 0

    def reset(self) -> None:
        """Reset regression state deterministically to Ridge prior `lambda_0 * I`."""
        self.A = self.ridge_lambda * self._eye.copy()
        self.b = np.zeros(self.dim, dtype=np.float64)
        self.A_inv = (1.0 / self.ridge_lambda) * self._eye.copy()
        self.theta_hat = np.zeros(self.dim, dtype=np.float64)
        self.n_updates = 0

    def predict_offload_s(self, x: np.ndarray) -> float:
        """Return non-negative predicted edge offloading delay `max(theta^T x, 0)`."""
        return max(0.0, float(np.dot(self.theta_hat, x)))

    def uncertainty(self, x: np.ndarray) -> float:
        """Return Mahalanobis confidence width `sqrt(x^T A^{-1} x)`."""
        quad = float(x @ self.A_inv @ x)
        return math.sqrt(max(quad, 0.0))

    def update(self, x: np.ndarray, y_delay_s: float, gamma_override: Optional[float] = None) -> None:
        """Perform stabilized discounted Ridge update and refresh `A_inv` & `theta_hat`."""
        g = self.discount_gamma if gamma_override is None else max(0.01, min(1.0, float(gamma_override)))
        # Stabilized prior decay maintains a lower bound >= ridge_lambda * I on eigenvalues.
        self.A = g * self.A + (1.0 - g) * self.ridge_lambda * self._eye + np.outer(x, x)
        self.b = g * self.b + x * float(y_delay_s)
        try:
            self.A_inv = np.linalg.inv(self.A)
            self.theta_hat = self.A_inv @ self.b
        except np.linalg.LinAlgError:
            self.A = self.A + 1e-4 * self._eye
            self.A_inv = np.linalg.inv(self.A)
            self.theta_hat = self.A_inv @ self.b
        self.n_updates += 1


@dataclass
class ResidualDriftEvent:
    """Output emitted by Block 4 (`ResidualDriftGuard`) after each valid offload step."""

    log_residual: float
    cp_prob: float
    map_run_length: int
    cp_triggered: bool
    gamma_eff: float


class ResidualDriftGuard:
    """Block 4: Streaming BOCPD over log-ratio delay residuals triggering soft covariance reset."""

    def __init__(
        self,
        enable: bool = True,
        bocpd_backend: str = "auto",
        hazard_lam: float = 60.0,
        cp_lag: int = 2,
        cp_threshold: float = 0.50,
        min_abs_log_residual: float = 0.25,
        max_run_length: int = 50,
        cp_cooldown_steps: int = 3,
        base_gamma: float = 0.85,
        gamma_reset: float = 0.25,
        warmup_updates: int = 4,
    ) -> None:
        self.enable = bool(enable)
        self.bocpd_backend = bocpd_backend
        self.hazard_lam = float(hazard_lam)
        self.cp_lag = max(1, int(cp_lag))
        self.cp_threshold = float(cp_threshold)
        self.min_abs_log_residual = float(min_abs_log_residual)
        self.max_run_length = int(max_run_length)
        self.cp_cooldown_steps = int(cp_cooldown_steps)
        self.base_gamma = float(base_gamma)
        self.gamma_reset = float(gamma_reset)
        self.warmup_updates = int(warmup_updates)

        self._detector: Optional[BaseChangePointDetector] = None
        self.active_backend: str = "disabled"
        self._steps_since_cp: int = 999
        self._prev_map_rl: int = 0
        self.reset()

    def reset(self) -> None:
        """Reset residual BOCPD detector state."""
        self._steps_since_cp = 999
        self._prev_map_rl = 0
        if self.enable:
            est_cfg = EstimatorConfig(
                bocpd_backend=self.bocpd_backend,
                hazard_lam=self.hazard_lam,
                student_t_alpha=0.5,
                student_t_beta=0.05,
                student_t_kappa=0.5,
                student_t_mu=0.0,  # Zero-mean residual prior under stationary model
                max_run_length=self.max_run_length,
                cp_lag=self.cp_lag,
                cp_threshold=self.cp_threshold,
                enable_bocpd=True,
            )
            self._detector, self.active_backend = build_bocpd_detector(est_cfg)
        else:
            self._detector = None
            self.active_backend = "disabled"

    def observe(self, y_obs_s: float, y_pred_s: float, n_updates: int) -> ResidualDriftEvent:
        """Evaluate prediction residual and decide whether to trigger soft covariance reset."""
        if not self.enable or self._detector is None or n_updates < self.warmup_updates:
            return ResidualDriftEvent(
                log_residual=0.0,
                cp_prob=0.0,
                map_run_length=0,
                cp_triggered=False,
                gamma_eff=self.base_gamma,
            )

        log_res = math.log(max(y_obs_s, 1e-3) / max(y_pred_s, 1e-3))
        log_res = max(-4.0, min(4.0, log_res))

        self._steps_since_cp += 1
        self._detector.update(log_res)
        map_rl = self._detector.map_run_length
        lag = self.cp_lag
        cp_prob = self._detector.changepoint_probability(lag)
        if lag >= 2:
            cp_prob = max(cp_prob, self._detector.changepoint_probability(lag + 1))

        # Trigger soft reset on strong Bayesian posterior OR sudden >2x residual shock.
        large_shock = abs(log_res) >= 0.70  # >2x unexpected jump/drop in offload delay
        raw_trigger = (
            (cp_prob > self.cp_threshold and abs(log_res) >= self.min_abs_log_residual)
            or large_shock
        )
        cp_triggered = raw_trigger and (self._steps_since_cp >= self.cp_cooldown_steps)

        if cp_triggered:
            self._steps_since_cp = 0
            self._detector.reset()
            self._prev_map_rl = 0
            return ResidualDriftEvent(
                log_residual=log_res,
                cp_prob=max(cp_prob, 1.0 if large_shock else cp_prob),
                map_run_length=0,
                cp_triggered=True,
                gamma_eff=self.gamma_reset,
            )

        self._prev_map_rl = map_rl
        return ResidualDriftEvent(
            log_residual=log_res,
            cp_prob=cp_prob,
            map_run_length=map_rl,
            cp_triggered=False,
            gamma_eff=self.base_gamma,
        )
