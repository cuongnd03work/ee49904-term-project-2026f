"""Abstract execution environment (`SplitEnv`), standardized trace loader, and episode runner.

Supports both the standardized 8-column CSV schema produced by `generate_synthetic_traces.py`
and `prepare_real_traces.py` (`step_idx, elapsed_s, bw_mbps, rtt_ms, dataset, scenario,
mobility_mode, source_file`) as well as the teammate's 2-column `(elapsed_s, bw_mbps)` CSVs.
"""

from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ..policy.base import BaseSplitPolicy, StepFeedback
from ..policy.cost_model import CostModel


@dataclass
class TraceStep:
    """Single time-indexed link state entry from a network trace."""

    step_idx: int
    elapsed_s: float
    bw_mbps: float
    rtt_ms: float
    dataset: str = "custom"
    scenario: str = "eval_test"
    mobility_mode: str = "unknown"
    source_file: str = ""


@dataclass
class TraceData:
    """In-memory representation of a bandwidth/RTT trace."""

    trace_id: str
    path: Path
    steps: list[TraceStep]

    @property
    def bw_series(self) -> list[float]:
        return [s.bw_mbps for s in self.steps]

    @property
    def rtt_series(self) -> list[float]:
        return [s.rtt_ms for s in self.steps]

    @property
    def max_bw_mbps(self) -> float:
        return max((s.bw_mbps for s in self.steps), default=0.0)

    @property
    def scenario(self) -> str:
        return self.steps[0].scenario if self.steps else "eval_test"

    @property
    def dataset(self) -> str:
        return self.steps[0].dataset if self.steps else "custom"

    @property
    def mobility_mode(self) -> str:
        return self.steps[0].mobility_mode if self.steps else "unknown"

    @property
    def live_ok(self) -> bool:
        """True if trace peak bandwidth stays within the lab userspace pacer ceiling (<= 100 Mbps)."""
        if self.scenario == "eval_test_model_only":
            return False
        return self.max_bw_mbps <= 105.0

    def to_oracle_meta(self) -> dict[str, Any]:
        """Build trace metadata passed to `OraclePolicy.reset()` (ignored by causal policies)."""
        return {
            "trace_id": self.trace_id,
            "scenario": self.scenario,
            "bw_mbps": self.bw_series,
            "rtt_ms": self.rtt_series,
        }


def load_trace_csv(
    path: str | Path,
    default_rtt_ms: float = 20.0,
    max_steps: Optional[int] = None,
    override_rtt_ms: Optional[float] = None,
) -> TraceData:
    """Load a standardized or teammate 2-column bandwidth trace CSV.

    If `override_rtt_ms` is specified, it replaces per-row RTT (useful for Q1/RTT sweeps).
    Otherwise, per-row `rtt_ms` is used when present in the CSV, falling back to `default_rtt_ms`.
    """
    p = Path(path)
    steps: list[TraceStep] = []
    with p.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if max_steps is not None and i >= max_steps:
                break
            bw = float(row["bw_mbps"])
            if override_rtt_ms is not None:
                rtt = float(override_rtt_ms)
            elif "rtt_ms" in row and row["rtt_ms"] not in ("", None):
                rtt = float(row["rtt_ms"])
            else:
                rtt = float(default_rtt_ms)
            elapsed = float(row.get("elapsed_s", i))
            step_idx = int(row["step_idx"]) if row.get("step_idx") not in ("", None) else i
            steps.append(
                TraceStep(
                    step_idx=step_idx,
                    elapsed_s=elapsed,
                    bw_mbps=bw,
                    rtt_ms=rtt,
                    dataset=row.get("dataset") or "custom",
                    scenario=row.get("scenario") or "eval_test",
                    mobility_mode=row.get("mobility_mode") or "unknown",
                    source_file=row.get("source_file") or p.name,
                )
            )
    if not steps:
        raise ValueError(f"Trace CSV '{p}' contains zero rows.")
    return TraceData(trace_id=p.stem, path=p, steps=steps)


class SplitEnv(ABC):
    """Abstract execution backend shared by ScenarioModelEnv and LiveSocketEnv."""

    env_name: str = "base"

    @abstractmethod
    def reset(self, trace: TraceData) -> None:
        """Bind a new trace to the environment before step 0."""

    @abstractmethod
    def step(
        self,
        step_idx: int,
        split_point: str,
        timeout_s: Optional[float] = None,
    ) -> StepFeedback:
        """Execute one split inference request at `step_idx` and return measured `StepFeedback`."""

    def close(self) -> None:
        """Release any held OS resources (sockets, child processes)."""


def run_episode(
    env: SplitEnv,
    policy: BaseSplitPolicy,
    cost_model: CostModel,
    trace: TraceData,
    deadline_ms: Optional[float] = None,
    oracle_latencies_ms: Optional[list[float]] = None,
) -> list[dict[str, Any]]:
    """Run one complete strictly-causal episode of `policy` over `trace` inside `env`.

    Returns a list of per-step record dictionaries ready for CSV serialization and
    Clauses 1-5 metric aggregation.
    """
    env.reset(trace)
    # Only OraclePolicy consumes `bw_mbps`/`rtt_ms`/`edge_speedup` from `trace_meta`.
    edge_sp = getattr(env, "edge_speedup_series", None)
    if policy.name.startswith("oracle"):
        meta = trace.to_oracle_meta()
        if edge_sp is not None:
            meta["edge_speedup"] = list(edge_sp)
    else:
        meta = {"trace_id": trace.trace_id}
    policy.reset(cost_model, trace_meta=meta)

    records: list[dict[str, Any]] = []
    prev_split: Optional[str] = None

    for idx, tr_step in enumerate(trace.steps):
        decision = policy.decide(idx)
        fb = env.step(idx, decision.split_point, timeout_s=decision.timeout_s)
        telem = policy.observe(fb)

        t_e2e_ms = fb.t_e2e_s * 1000.0
        switched = (prev_split is not None) and (decision.split_point != prev_split)
        prev_split = decision.split_point

        dl_miss = (deadline_ms is not None) and (t_e2e_ms > deadline_ms or fb.timed_out)
        ts_ov = (
            float(edge_sp[idx])
            if edge_sp is not None and idx < len(edge_sp)
            else None
        )
        oracle_ms = (
            oracle_latencies_ms[idx]
            if oracle_latencies_ms is not None
            else cost_model.optimal_split(
                tr_step.bw_mbps, tr_step.rtt_ms, tail_speedup_override=ts_ov
            )[1] * 1000.0
        )

        records.append(
            {
                "trace_id": trace.trace_id,
                "dataset": trace.dataset,
                "scenario": trace.scenario,
                "env": env.env_name,
                "policy": policy.name,
                "step_idx": idx,
                "elapsed_s": tr_step.elapsed_s,
                "bw_true_mbps": tr_step.bw_mbps,
                "rtt_true_ms": tr_step.rtt_ms,
                "split_point": decision.split_point,
                "mode": decision.mode,
                "decision_reason": decision.reason,
                "switched": switched,
                "nbytes_sent": fb.nbytes_sent,
                "t_dev_ms": fb.t_dev_s * 1000.0,
                "t_ser_ms": fb.t_ser_s * 1000.0,
                "t_wire_ms": fb.t_wire_s * 1000.0,
                "t_deser_ms": fb.t_deser_s * 1000.0,
                "t_remote_ms": fb.t_remote_s * 1000.0,
                "t_rtt_ms": fb.t_rtt_s * 1000.0,
                "t_e2e_ms": t_e2e_ms,
                "t_pred_ms": decision.pred_latency_s * 1000.0,
                "t_oracle_ms": oracle_ms,
                "regret_ms": t_e2e_ms - oracle_ms,
                "timed_out": fb.timed_out,
                "reconnected": fb.reconnected,
                "deadline_ms": deadline_ms if deadline_ms is not None else -1.0,
                "deadline_miss": dl_miss,
                "replan_cost_us": decision.replan_cost_us,
                "bw_obs_mbps": telem.get("bw_obs_mbps", 0.0),
                "rtt_obs_ms": telem.get("rtt_obs_ms", 0.0),
                "bw_hat_mbps": telem.get("bw_hat_mbps", 0.0),
                "rtt_hat_ms": telem.get("rtt_hat_ms", 0.0),
                "cp_prob": telem.get("cp_prob", 0.0),
                "map_run_length": telem.get("map_run_length", 0),
                "cp_triggered": telem.get("cp_triggered", False),
                "in_boost_mode": telem.get("in_boost_mode", False),
                "fallback_state": telem.get("fallback_state", ""),
                "probe_interval": telem.get("probe_interval", 0),
                "bocpd_backend": telem.get("bocpd_backend", ""),
            }
        )

    return records
