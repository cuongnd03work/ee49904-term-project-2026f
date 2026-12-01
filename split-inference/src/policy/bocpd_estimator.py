"""Block 3: Hybrid Link Estimator — Log-Space Streaming BOCPD + Dual-Speed EMA.

Provenance:
  - Online Bayesian Changepoint Detection (Adams & MacKay 2007) applied to wireless
    bandwidth segmentation is adapted from Edgent (Li et al., IEEE TWC 2020, Sec. IV-B)
    and implemented via the `bayesian-changepoint` library (`OnlineChangepointDetector`,
    `StudentT`, `constant_hazard` / `negative_binomial_hazard`).
  - Dual-timescale tracking is inspired by SPINN (Laskaridis et al., MobiCom 2020, Sec. 3.4).
  - Team refinements:
      1. Log-space bandwidth transform (`ln(bw_obs)`) so multiplicative drops (e.g. 4x drop
         at 80->20 Mbps vs 20->5 Mbps) produce identical shift magnitudes under Normal-Gamma.
      2. Coupling BOCPD posterior (`lag >= 1`) directly into Dual-Speed Log-EMA (`alpha_low`
         in steady state vs `alpha_high` during a `boost_window` after changepoint detection),
         replacing Edgent's discrete 0-6 Mbps Oboe configuration map.
      3. Clean `BaseChangePointDetector` abstraction supporting both the PyTorch library
         backend (`library`, default per Decision 3) and a verified pure-NumPy Student-T
         backend (`numpy`) for zero-extra-dependency portability and ultra-low Clause 3 cost.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from functools import partial
from typing import Optional

import numpy as np

from .base import EstimatorConfig, LinkEstimate, LinkObservation


class BaseChangePointDetector(ABC):
    """Minimal streaming interface wrapping online BOCPD backends."""

    @abstractmethod
    def reset(self) -> None:
        """Reset run-length posterior and sufficient statistics."""

    @abstractmethod
    def update(self, x: float) -> None:
        """Ingest one scalar observation `x`."""

    @abstractmethod
    def changepoint_probability(self, lag: int) -> float:
        """Return P(a new segment started `lag` observations ago | data so far), lag >= 1."""

    @property
    @abstractmethod
    def map_run_length(self) -> int:
        """Return the MAP run length after the latest observation."""

    @property
    @abstractmethod
    def t(self) -> int:
        """Return number of observations processed so far."""


class LibraryBOCPDDetector(BaseChangePointDetector):
    """Streaming BOCPD backed by `bayesian_changepoint_detection.OnlineChangepointDetector`."""

    def __init__(self, cfg: EstimatorConfig) -> None:
        self.cfg = cfg
        import bayesian_changepoint_detection.hazard_functions as hf
        from bayesian_changepoint_detection.online_likelihoods import StudentT
        from bayesian_changepoint_detection.streaming import OnlineChangepointDetector

        self._hf = hf
        self._StudentT = StudentT
        self._DetectorCls = OnlineChangepointDetector
        self._detector = None
        self.reset()

    def reset(self) -> None:
        if self.cfg.hazard_type == "negative_binomial":
            hazard = partial(
                self._hf.negative_binomial_hazard,
                int(self.cfg.negbin_k),
                float(self.cfg.negbin_p),
            )
        else:
            hazard = partial(self._hf.constant_hazard, float(self.cfg.hazard_lam))

        likelihood = self._StudentT(
            alpha=float(self.cfg.student_t_alpha),
            beta=float(self.cfg.student_t_beta),
            kappa=float(self.cfg.student_t_kappa),
            mu=float(self.cfg.student_t_mu),
            device="cpu",
        )
        self._detector = self._DetectorCls(
            hazard_function=hazard,
            likelihood_model=likelihood,
            max_run_length=int(self.cfg.max_run_length),
        )

    def update(self, x: float) -> None:
        self._detector.update(float(x))

    def changepoint_probability(self, lag: int) -> float:
        if lag < 1 or self._detector.t < lag:
            return 0.0
        return float(self._detector.changepoint_probability(lag=lag))

    @property
    def map_run_length(self) -> int:
        return int(self._detector.map_run_length)

    @property
    def t(self) -> int:
        return int(self._detector.t)


class NumpyBOCPDDetector(BaseChangePointDetector):
    """Pure-NumPy exact Adams & MacKay (2007) Student-T streaming BOCPD.

    Matches `bayesian_changepoint_detection.OnlineChangepointDetector` (with `constant_hazard`
    and `StudentT`) numerically while avoiding PyTorch per-step tensor dispatch overhead.
    """

    def __init__(self, cfg: EstimatorConfig) -> None:
        self.cfg = cfg
        self._t: int = 0
        self._R: np.ndarray = np.array([1.0], dtype=np.float64)
        self._alpha: np.ndarray = np.array([cfg.student_t_alpha], dtype=np.float64)
        self._beta: np.ndarray = np.array([cfg.student_t_beta], dtype=np.float64)
        self._kappa: np.ndarray = np.array([cfg.student_t_kappa], dtype=np.float64)
        self._mu_c: np.ndarray = np.array([cfg.student_t_mu], dtype=np.float64)
        self._shift: float = 0.0
        self._shift_set: bool = False
        self._mu0_c: float = float(cfg.student_t_mu)
        self.reset()

    def reset(self) -> None:
        self._t = 0
        self._R = np.array([1.0], dtype=np.float64)
        self._alpha = np.array([float(self.cfg.student_t_alpha)], dtype=np.float64)
        self._beta = np.array([float(self.cfg.student_t_beta)], dtype=np.float64)
        self._kappa = np.array([float(self.cfg.student_t_kappa)], dtype=np.float64)
        self._shift = 0.0
        self._shift_set = False
        self._mu0_c = float(self.cfg.student_t_mu)
        self._mu_c = np.array([self._mu0_c], dtype=np.float64)

    @staticmethod
    def _gammaln_vec(z: np.ndarray) -> np.ndarray:
        """Vectorized log-gamma using math.lgamma (avoids hard SciPy dependency)."""
        return np.fromiter((math.lgamma(float(v)) for v in z), dtype=np.float64, count=z.size)

    def _student_t_logpdf(self, x_c: float) -> np.ndarray:
        df = 2.0 * self._alpha
        scale = np.sqrt(self._beta * (self._kappa + 1.0) / (self._alpha * self._kappa))
        z = (x_c - self._mu_c) / scale
        return (
            self._gammaln_vec(0.5 * (df + 1.0))
            - self._gammaln_vec(0.5 * df)
            - 0.5 * np.log(df * math.pi)
            - np.log(scale)
            - 0.5 * (df + 1.0) * np.log1p((z * z) / df)
        )

    def update(self, x: float) -> None:
        if not self._shift_set:
            self._shift = float(x)
            self._shift_set = True
            self._mu0_c = float(self.cfg.student_t_mu) - self._shift
            self._mu_c = np.array([self._mu0_c], dtype=np.float64)

        x_c = float(x) - self._shift

        # Step 1: Evaluate predictive densities in log space, shift by max for stability.
        log_pred = self._student_t_logpdf(x_c)
        max_lp = float(np.max(log_pred))
        pred = np.exp(log_pred - max_lp)

        # Step 2: Apply constant hazard H = 1 / lam.
        h = 1.0 / max(float(self.cfg.hazard_lam), 1.0)
        weighted = self._R * pred
        growth = weighted * (1.0 - h)
        cp = float(np.sum(weighted) * h)

        R_next = np.empty(growth.size + 1, dtype=np.float64)
        R_next[0] = cp
        R_next[1:] = growth

        # Step 3: Conjugate Normal-Gamma posterior update for next timestep.
        kappa_new = self._kappa + 1.0
        mu_new = (self._kappa * self._mu_c + x_c) / kappa_new
        alpha_new = self._alpha + 0.5
        beta_new = self._beta + (self._kappa * (x_c - self._mu_c) ** 2) / (2.0 * kappa_new)

        self._mu_c = np.concatenate(([self._mu0_c], mu_new))
        self._kappa = np.concatenate(([float(self.cfg.student_t_kappa)], kappa_new))
        self._alpha = np.concatenate(([float(self.cfg.student_t_alpha)], alpha_new))
        self._beta = np.concatenate(([float(self.cfg.student_t_beta)], beta_new))

        # Step 4: Prune run lengths > max_run_length and renormalize.
        max_rl = int(self.cfg.max_run_length)
        if R_next.size > max_rl + 1:
            keep = max_rl + 1
            R_next = R_next[:keep]
            self._mu_c = self._mu_c[:keep]
            self._kappa = self._kappa[:keep]
            self._alpha = self._alpha[:keep]
            self._beta = self._beta[:keep]

        total = float(np.sum(R_next))
        if total > 0.0 and math.isfinite(total):
            self._R = R_next / total
        else:
            # Numerical safeguard: reset posterior mass to changepoint.
            self._R = np.zeros_like(R_next)
            self._R[0] = 1.0

        self._t += 1

    def changepoint_probability(self, lag: int) -> float:
        if lag < 1 or self._t < lag or lag >= self._R.size:
            return 0.0
        return float(self._R[lag])

    @property
    def map_run_length(self) -> int:
        return int(np.argmax(self._R))

    @property
    def t(self) -> int:
        return self._t


def build_bocpd_detector(cfg: EstimatorConfig) -> tuple[BaseChangePointDetector, str]:
    """Instantiate the requested BOCPD backend according to Decision 3."""
    backend = cfg.bocpd_backend.lower()
    if backend == "library":
        return LibraryBOCPDDetector(cfg), "library"
    if backend == "numpy":
        return NumpyBOCPDDetector(cfg), "numpy"
    if backend == "auto":
        try:
            return LibraryBOCPDDetector(cfg), "library"
        except ImportError:
            return NumpyBOCPDDetector(cfg), "numpy"
    raise ValueError(f"Unknown bocpd_backend '{cfg.bocpd_backend}'. Expected 'library', 'numpy', or 'auto'.")


class HybridLinkEstimator:
    """Block 3 estimator combining Log-Space BOCPD with Dual-Speed Log-EMA.

    Maintains causal bandwidth/RTT estimates `(bw_hat, rtt_hat)` and emits explicit
    Clause 4 drift detection events (`cp_triggered`) for logging detection delay.
    """

    def __init__(self, cfg: EstimatorConfig) -> None:
        self.cfg = cfg
        self._detector: Optional[BaseChangePointDetector] = None
        self.active_backend: str = "disabled"
        self.reset()

    def reset(self) -> None:
        """Reset all estimator state for a new trace."""
        self._initialized = False
        self._valid_samples = 0
        self._log_bw_hat = math.log(max(self.cfg.bw_init_mbps, 0.05))
        self._rtt_hat_ms = float(self.cfg.rtt_init_ms)
        self._boost_rem = 0
        self._prev_map_rl = 0
        self._steps_since_cp = 999
        self._last_estimate = LinkEstimate(
            bw_hat_mbps=float(self.cfg.bw_init_mbps),
            rtt_hat_ms=float(self.cfg.rtt_init_ms),
            cp_prob=0.0,
            map_run_length=0,
            cp_triggered=False,
            in_boost_mode=False,
            valid_samples_seen=0,
        )
        if self.cfg.enable_bocpd:
            self._detector, self.active_backend = build_bocpd_detector(self.cfg)
        else:
            self._detector = None
            self.active_backend = "disabled"

    @property
    def current_estimate(self) -> LinkEstimate:
        """Return latest causal link estimate without mutating state."""
        return self._last_estimate

    def trigger_external_boost(self, window: Optional[int] = None) -> None:
        """Force fast-adaptation mode (e.g., after returning from a long `all_local` fallback)."""
        self._boost_rem = max(self._boost_rem, int(window or self.cfg.boost_window))

    def snap_to_observation(self, obs: LinkObservation) -> LinkEstimate:
        """Directly re-anchor `(bw_hat, rtt_hat)` to a fresh post-outage probe observation.

        Prevents stale outage estimates (e.g., 0.8 Mbps, 250 ms RTT from many steps ago)
        from dragging the recovered estimate back below the offload crossover threshold.
        """
        if not obs.valid or obs.bw_obs_mbps is None:
            return self._last_estimate
        bw_obs = max(float(obs.bw_obs_mbps), 0.05)
        rtt_obs = float(obs.rtt_obs_ms if obs.rtt_obs_ms is not None else self._rtt_hat_ms)
        log_x = math.log(bw_obs)
        self._initialized = True
        self._valid_samples += 1
        self._log_bw_hat = log_x
        self._rtt_hat_ms = rtt_obs
        self._boost_rem = max(self._boost_rem, int(self.cfg.boost_window))
        if self._detector is not None:
            self._detector.reset()
            self._detector.update(log_x)
            self._prev_map_rl = self._detector.map_run_length
        self._last_estimate = LinkEstimate(
            bw_hat_mbps=bw_obs,
            rtt_hat_ms=rtt_obs,
            cp_prob=1.0,
            map_run_length=self._prev_map_rl,
            cp_triggered=True,
            in_boost_mode=True,
            valid_samples_seen=self._valid_samples,
        )
        return self._last_estimate

    def update(self, obs: LinkObservation) -> LinkEstimate:
        """Update estimator from a passive `LinkObservation`.

        If `obs.valid` is False (e.g., `all_local` step), state is preserved untouched
        except clearing the single-step `cp_triggered` flag.
        """
        if not obs.valid or obs.bw_obs_mbps is None:
            self._last_estimate = LinkEstimate(
                bw_hat_mbps=math.exp(self._log_bw_hat),
                rtt_hat_ms=self._rtt_hat_ms,
                cp_prob=0.0,
                map_run_length=self._prev_map_rl,
                cp_triggered=False,
                in_boost_mode=self._boost_rem > 0,
                valid_samples_seen=self._valid_samples,
            )
            return self._last_estimate

        bw_obs = max(float(obs.bw_obs_mbps), 0.05)
        rtt_obs = float(obs.rtt_obs_ms if obs.rtt_obs_ms is not None else self._rtt_hat_ms)
        log_x = math.log(bw_obs)
        self._valid_samples += 1

        # First valid observation anchors both log-EMA and BOCPD.
        if not self._initialized:
            self._initialized = True
            self._log_bw_hat = log_x
            self._rtt_hat_ms = rtt_obs
            if self._detector is not None:
                self._detector.update(log_x)
                self._prev_map_rl = self._detector.map_run_length
            self._last_estimate = LinkEstimate(
                bw_hat_mbps=bw_obs,
                rtt_hat_ms=rtt_obs,
                cp_prob=0.0,
                map_run_length=self._prev_map_rl,
                cp_triggered=False,
                in_boost_mode=False,
                valid_samples_seen=self._valid_samples,
            )
            return self._last_estimate

        # 1. Online BOCPD changepoint check (Clause 4).
        cp_prob = 0.0
        cp_triggered = False
        map_rl = self._prev_map_rl
        self._steps_since_cp += 1

        if self._detector is not None:
            self._detector.update(log_x)
            map_rl = self._detector.map_run_length
            lag = max(1, int(self.cfg.cp_lag))
            # Evaluate posterior strictly at `lag` (and `lag + 1` to catch off-by-one boundary
            # ambiguity) so a 1-step impulse glitch (S3d) does not trigger when `lag >= 2`.
            cp_prob = self._detector.changepoint_probability(lag)
            if lag >= 2:
                cp_prob = max(cp_prob, self._detector.changepoint_probability(lag + 1))

            # Only treat MAP run-length collapse as a confirmed shift once the new run has
            # persisted for at least `lag` steps (prevents 1-step glitch false alarms).
            map_dropped = (
                (self._prev_map_rl - map_rl) >= int(self.cfg.map_drop_min)
                and (map_rl >= lag)
            )
            raw_trigger = (cp_prob > float(self.cfg.cp_threshold)) or map_dropped
            if raw_trigger and self._steps_since_cp >= int(self.cfg.cp_cooldown_steps):
                cp_triggered = True
                self._steps_since_cp = 0
                self._boost_rem = max(self._boost_rem, int(self.cfg.boost_window))
            self._prev_map_rl = map_rl

        # 2. Dual-speed Log-EMA update for bandwidth.
        if not self.cfg.enable_ema:
            self._log_bw_hat = log_x
            alpha_rtt_eff = 1.0
        else:
            alpha_bw = float(self.cfg.alpha_high) if self._boost_rem > 0 else float(self.cfg.alpha_low)
            self._log_bw_hat = (1.0 - alpha_bw) * self._log_bw_hat + alpha_bw * log_x

            rtt_spike = (rtt_obs / max(self._rtt_hat_ms, 1.0)) > float(self.cfg.rtt_spike_ratio)
            rtt_drop = (self._rtt_hat_ms / max(rtt_obs, 1.0)) > float(self.cfg.rtt_spike_ratio)
            if cp_triggered or rtt_spike or rtt_drop or self._boost_rem > 0:
                alpha_rtt_eff = float(self.cfg.alpha_high)
            else:
                alpha_rtt_eff = float(self.cfg.alpha_rtt)

        self._rtt_hat_ms = (1.0 - alpha_rtt_eff) * self._rtt_hat_ms + alpha_rtt_eff * rtt_obs

        in_boost = self._boost_rem > 0
        if self._boost_rem > 0:
            self._boost_rem -= 1

        self._last_estimate = LinkEstimate(
            bw_hat_mbps=math.exp(self._log_bw_hat),
            rtt_hat_ms=self._rtt_hat_ms,
            cp_prob=cp_prob,
            map_run_length=map_rl,
            cp_triggered=cp_triggered,
            in_boost_mode=in_boost,
            valid_samples_seen=self._valid_samples,
        )
        return self._last_estimate
