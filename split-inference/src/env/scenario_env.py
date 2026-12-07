"""Backend A: Q2-Calibrated Scenario Model Execution Environment (`ScenarioModelEnv`).

Simulates split inference under arbitrary device slowdown / tail speedup scenarios
(e.g., 8x/20x, 20x/20x, 25x/40x) and arbitrary trace bandwidths including > 100 Mbps
(`S6b`, `Lumos5G`) where the userspace TCP pacer saturates.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

from ..policy.base import StepFeedback
from ..policy.cost_model import CostModel
from .base_env import SplitEnv, TraceData


class ScenarioModelEnv(SplitEnv):
    """Fast analytical + Q2-calibrated split inference environment."""

    env_name = "scenario"

    def __init__(
        self,
        cost_model: CostModel,
        noise_cv: float = 0.0,
        seed: int = 42,
        enable_simulated_timeouts: bool = True,
        edge_speedup_series: Optional[Sequence[float]] = None,
    ) -> None:
        """Initialize ScenarioModelEnv.

        Args:
            cost_model: Reference hardware + Q2 profile used as ground-truth physics.
            noise_cv: Optional multiplicative Gaussian measurement jitter std/mean
                (e.g., 0.0 for exact deterministic sweeps, 0.03 for noisy multi-seed runs).
            seed: Random seed when `noise_cv > 0`.
            enable_simulated_timeouts: If True and an offloaded step's wire time exceeds
                `timeout_s`, simulates a hard socket timeout abort at `timeout_s`.
            edge_speedup_series: Optional per-step `tail_speedup` schedule for the Extended
                Dynamic Edge Contention track (`S7_edge_contention`). When `None` (default),
                uses static `cost_model.tail_speedup` with zero behavior change.
        """
        self.cost_model = cost_model
        self.noise_cv = max(0.0, float(noise_cv))
        self.seed = int(seed)
        self.enable_simulated_timeouts = bool(enable_simulated_timeouts)
        self.edge_speedup_series = list(edge_speedup_series) if edge_speedup_series is not None else None
        self._rng = random.Random(self.seed)
        self._trace: Optional[TraceData] = None

    def reset(self, trace: TraceData) -> None:
        self._trace = trace
        self._rng = random.Random(self.seed)

    def _jitter(self, value: float) -> float:
        if self.noise_cv <= 0.0 or value <= 0.0:
            return value
        factor = max(0.5, 1.0 + self._rng.gauss(0.0, self.noise_cv))
        return value * factor

    def step(
        self,
        step_idx: int,
        split_point: str,
        timeout_s: Optional[float] = None,
    ) -> StepFeedback:
        if self._trace is None:
            raise RuntimeError("ScenarioModelEnv must be reset(trace) before step().")

        tr = self._trace.steps[step_idx]
        ts_override = (
            float(self.edge_speedup_series[step_idx])
            if self.edge_speedup_series is not None and step_idx < len(self.edge_speedup_series)
            else None
        )
        bd = self.cost_model.breakdown_s(
            split_point, tr.bw_mbps, tr.rtt_ms, tail_speedup_override=ts_override
        )
        nb = self.cost_model.wire_bytes(split_point)

        if split_point == "all_local":
            t_dev = self._jitter(bd["dev_s"])
            return StepFeedback(
                step_idx=step_idx,
                split_point=split_point,
                nbytes_sent=0,
                t_dev_s=t_dev,
                t_ser_s=0.0,
                t_wire_s=0.0,
                t_deser_s=0.0,
                t_remote_s=0.0,
                t_rtt_s=0.0,
                t_e2e_s=t_dev,
                timed_out=False,
                reconnected=False,
            )

        t_dev = self._jitter(bd["dev_s"])
        t_ser = self._jitter(bd["ser_s"])
        t_transfer = self._jitter(bd["transfer_s"])
        t_rtt = self._jitter(bd["rtt_s"])
        t_deser = self._jitter(bd["deser_s"])
        t_remote = self._jitter(bd["remote_s"])
        t_wire = t_transfer + t_rtt + t_deser + t_remote

        if (
            self.enable_simulated_timeouts
            and timeout_s is not None
            and timeout_s > 0.0
            and t_wire > timeout_s
        ):
            # Simulate client-side hard timeout abort during an outage stall.
            return StepFeedback(
                step_idx=step_idx,
                split_point=split_point,
                nbytes_sent=nb,
                t_dev_s=t_dev,
                t_ser_s=t_ser,
                t_wire_s=timeout_s,
                t_deser_s=0.0,
                t_remote_s=0.0,
                t_rtt_s=0.0,
                t_e2e_s=t_dev + t_ser + timeout_s,
                timed_out=True,
                reconnected=False,
            )

        return StepFeedback(
            step_idx=step_idx,
            split_point=split_point,
            nbytes_sent=nb,
            t_dev_s=t_dev,
            t_ser_s=t_ser,
            t_wire_s=t_wire,
            t_deser_s=t_deser,
            t_remote_s=t_remote,
            t_rtt_s=t_rtt,
            t_e2e_s=t_dev + t_ser + t_wire,
            timed_out=False,
            reconnected=False,
        )
