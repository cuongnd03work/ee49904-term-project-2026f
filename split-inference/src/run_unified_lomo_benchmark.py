#!/usr/bin/env python3
"""Unified 6-Fold LOMO Benchmark Runner (`run_unified_lomo_benchmark.py`).

Implements the team-aligned benchmark specified in
`docs/UNIFIED_6FOLD_LOMO_BENCHMARK_PLAN.md`:
  - Dataset: All 40 full-route Belgian 4G/LTE traces across 6 mobility modes
    (`bicycle`, `bus`, `car`, `foot`, `train`, `tram`), evaluated under both
    `no_row0` (primary, TCP slow-start stripped) and `keep_row0` (ablation).
  - Split: Strict 6-Fold Leave-One-Mobility-Mode-Out (LOMO) cross-validation.
    Every trace is tested exactly once on a mobility mode completely unseen
    during tuning (Clause 1 strict OOD, zero split-ratio/seed variance).
  - Hardware & Network: Monotonic ROSE Q2-calibrated profiles (`resnet18`,
    `mobilenet_v3_large`, NCHW) at `device_slowdown=25x`, `tail_speedup=40x`
    across `RTT in {5, 20, 50} ms`, under both `hard_timeout=True` (primary)
    and `hard_timeout=False` (ablation matching teammate simulator).
  - Policies compared on the exact same environment and profile:
      * Reference: `oracle`, `best_fixed(hindsight)`, `best_fixed(train)`,
        `fix:all_local`, `fix:input`
      * Kyuhee (unmodified via adapter): `last`, `ema`, `hm`, `robust_hm`,
        `last+probe0`
      * Cuong (unmodified via adapter): `exp_lat`, `exp_lat_cvar`
      * Ours: `adaptive_p1` (White-Box), `ans_ns` (Black-Box, 0% Edge),
        `vanilla_ans`
  - Tuning Scopes (extracted from a Single-Pass Stage-1 cache for ~4x speedup):
      * `M1`: `per_model + pooled_rtt`
      * `M2`: `per_model + per_rtt` (full 3x3 Cross-RTT matrix)
      * `M3`: `shared_model + pooled_rtt` (P1 & P2)
      * `M4`: `shared_model + per_rtt` (P1 & P2, full 3x3 Cross-RTT matrix)

Example (full run on ROSE):
    EE_SPLIT_THREADS=4 taskset -c 0-15 python -m src.run_unified_lomo_benchmark \
        --row0-modes no_row0,keep_row0 --timeout-modes true,false \
        --workers 16 --eval-bocpd-backend auto

Example (fast local smoke test):
    python -m src.run_unified_lomo_benchmark \
        --row0-modes no_row0 --timeout-modes true \
        --folds car --rtts 5,20 --fast-grid --workers 4 \
        --out-dir results/_smoke_unified_lomo
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime
import itertools
import json
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from .env.base_env import TraceData, TraceStep, load_trace_csv, run_episode
from .env.scenario_env import ScenarioModelEnv
from .policy.adaptive_policy import AdaptivePolicy
from .policy.bandit_policy import ANSConfig, NonStationaryANSPolicy, make_vanilla_ans_policy
from .policy.base import AdaptiveConfig, BaseSplitPolicy
from .policy.baselines import FixedSplitPolicy
from .policy.cost_model import CostModel
from .policy.oracle_adapter import OraclePolicy, find_best_fixed_split
from .teammate_policies import (
    ALL_LOCAL,
    TEAMMATE_FAMILIES,
    TEAMMATE_PROBE_MAX,
    ExpectedLatencyPolicy,
    cost_model_to_teammate_scenario,
    make_raw_teammate_policy,
    make_teammate_adapter,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
ALL_MODES: tuple[str, ...] = ("bicycle", "bus", "car", "foot", "train", "tram")
ALL_MODELS: tuple[str, ...] = ("resnet18", "mobilenet_v3_large")
OUR_FAMILIES: tuple[str, ...] = ("p1", "p2")
TEAMMATE_FAMILY_NAMES: tuple[str, ...] = tuple(TEAMMATE_FAMILIES.keys())


def _git_short_hash() -> str:
    """Return the short git commit hash for report metadata, or 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Data Loading & 6-Fold LOMO Partitioning
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LomoFold:
    """One Leave-One-Mobility-Mode-Out fold over the 40 Belgian 4G traces."""

    test_mode: str
    train_paths: tuple[Path, ...]
    test_paths: tuple[Path, ...]


def load_belgian_paths(row0_mode: str) -> list[Path]:
    """Return all 40 Belgian 4G trace CSV paths for `no_row0` or `keep_row0`."""
    if row0_mode == "no_row0":
        trace_dir = REPO_ROOT / "data" / "traces" / "real_v2"
    elif row0_mode == "keep_row0":
        trace_dir = REPO_ROOT / "data" / "traces" / "real_v2_with_row0"
    else:
        raise ValueError(f"Unsupported row0_mode '{row0_mode}'. Expected 'no_row0' or 'keep_row0'.")

    paths = sorted(trace_dir.glob("belgian_*.csv"))
    if len(paths) != 40:
        raise RuntimeError(f"Expected 40 Belgian traces in {trace_dir}, found {len(paths)}.")
    return paths


def mode_from_belgian_path(path: Path) -> str:
    """Parse mobility mode from `belgian_<mode>_<idx>.csv`."""
    parts = path.stem.split("_")
    if len(parts) < 3 or parts[0] != "belgian":
        raise ValueError(f"Unexpected Belgian trace filename: {path.name}")
    return parts[1]


def build_lomo_folds(
    belgian_paths: Sequence[Path],
    selected_modes: Optional[Sequence[str]] = None,
) -> list[LomoFold]:
    """Construct strict zero-leakage LOMO folds across Belgian mobility modes."""
    all_modes = sorted({mode_from_belgian_path(p) for p in belgian_paths})
    target_modes = list(selected_modes) if selected_modes else all_modes
    folds: list[LomoFold] = []
    for mode in target_modes:
        if mode not in all_modes:
            raise ValueError(f"Unknown mobility mode '{mode}'. Available: {all_modes}")
        test_paths = tuple(p for p in belgian_paths if mode_from_belgian_path(p) == mode)
        train_paths = tuple(p for p in belgian_paths if mode_from_belgian_path(p) != mode)
        assert test_paths and train_paths
        assert set(train_paths).isdisjoint(set(test_paths))
        folds.append(LomoFold(test_mode=mode, train_paths=train_paths, test_paths=test_paths))
    return folds


def clone_trace_with_rtt(trace: TraceData, rtt_ms: float) -> TraceData:
    """Return a copy of `trace` with every step's `rtt_ms` set to `rtt_ms`."""
    r = float(rtt_ms)
    steps = [
        TraceStep(
            step_idx=s.step_idx,
            elapsed_s=s.elapsed_s,
            bw_mbps=s.bw_mbps,
            rtt_ms=r,
            dataset=s.dataset,
            scenario=s.scenario,
            mobility_mode=s.mobility_mode,
            source_file=s.source_file,
        )
        for s in trace.steps
    ]
    return TraceData(trace_id=trace.trace_id, path=trace.path, steps=steps)


# ---------------------------------------------------------------------------
# Unified Metrics (Union of Teammate & LENS Metrics)
# ---------------------------------------------------------------------------

def percentile_nearest_rank(sorted_vals: Sequence[float], p: float) -> float:
    """Nearest-rank percentile matching both `src/metrics.py` and teammate scripts."""
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def compute_oracle_change_detection(
    policy_cuts: Sequence[str],
    oracle_cuts: Sequence[str],
) -> tuple[int, list[int]]:
    """Compute teammate-defined oracle regime change detection count and step delays.

    Whenever `oracle_cuts[t] != oracle_cuts[t - 1]`, checks whether `policy_cuts`
    matches `oracle_cuts[t]` before the oracle regime ends; if so, records the
    first matching offset `d >= 0`.
    """
    events = 0
    delays: list[int] = []
    n = len(oracle_cuts)
    t = 1
    while t < n:
        if oracle_cuts[t] != oracle_cuts[t - 1]:
            events += 1
            target_cut = oracle_cuts[t]
            end = t
            while end < n and oracle_cuts[end] == target_cut:
                end += 1
            d = next((off for off in range(end - t) if policy_cuts[t + off] == target_cut), None)
            if d is not None:
                delays.append(d)
            t = end
        else:
            t += 1
    return events, delays


def summarize_step_bundle(
    lat_ms: Sequence[float],
    oracle_lat_ms: Sequence[float],
    hindsight_lat_ms: Sequence[float],
    train_fixed_lat_ms: Sequence[float],
    cuts: Sequence[str],
    modes: Sequence[str],
    dl_misses: Sequence[bool],
    replan_us: Sequence[float],
    cut_pairs: Sequence[tuple[Sequence[str], Sequence[str]]],
) -> dict[str, Any]:
    """Compute full unified metric dictionary over either a single trace or pooled steps."""
    n = len(lat_ms)
    if n == 0:
        raise ValueError("Cannot summarize an empty latency sequence.")

    s_lat = sorted(lat_ms)
    s_rep = sorted(replan_us)
    mean_ms = sum(lat_ms) / n
    orc_mean = sum(oracle_lat_ms) / n
    hind_mean = sum(hindsight_lat_ms) / n
    train_mean = sum(train_fixed_lat_ms) / n

    dyn_reg_ms = mean_ms - orc_mean
    dyn_reg_pct = (100.0 * dyn_reg_ms / orc_mean) if orc_mean > 0.0 else 0.0
    stat_hind_ms = mean_ms - hind_mean
    gain_hind_pct = (100.0 * (hind_mean - mean_ms) / hind_mean) if hind_mean > 0.0 else 0.0
    stat_train_ms = mean_ms - train_mean
    gain_train_pct = (100.0 * (train_mean - mean_ms) / train_mean) if train_mean > 0.0 else 0.0

    # Compute switches within each episode boundary to avoid false switches across concatenated traces.
    sw_total = 0
    dec_sw_total = 0
    dec_steps = 0
    offset = 0
    for ep_cuts, _ in cut_pairs:
        ep_len = len(ep_cuts)
        ep_modes = modes[offset : offset + ep_len]
        for i in range(1, ep_len):
            if ep_cuts[i] != ep_cuts[i - 1]:
                sw_total += 1
        non_probe = [c for c, m in zip(ep_cuts, ep_modes) if m != "PROBE"]
        for i in range(1, len(non_probe)):
            if non_probe[i] != non_probe[i - 1]:
                dec_sw_total += 1
        dec_steps += max(0, len(non_probe) - 1)
        offset += ep_len

    probes = sum(1 for m in modes if m == "PROBE")
    miss_pct = 100.0 * sum(1 for x in dl_misses if x) / n

    ev_total = 0
    delays_all: list[int] = []
    for ep_cuts, ep_ocuts in cut_pairs:
        ev, dl = compute_oracle_change_detection(ep_cuts, ep_ocuts)
        ev_total += ev
        delays_all.extend(dl)
    delays_all.sort()

    cut_counts = Counter(cuts)
    top_splits = ", ".join(f"{k}:{100.0 * v / n:.1f}%" for k, v in cut_counts.most_common(4))

    return {
        "steps": n,
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(percentile_nearest_rank(s_lat, 50.0), 3),
        "p95_ms": round(percentile_nearest_rank(s_lat, 95.0), 3),
        "p99_ms": round(percentile_nearest_rank(s_lat, 99.0), 3),
        "dyn_regret_ms": round(dyn_reg_ms, 3),
        "dyn_regret_pct": round(dyn_reg_pct, 2),
        "stat_regret_hindsight_ms": round(stat_hind_ms, 3),
        "gain_vs_hindsight_pct": round(gain_hind_pct, 2),
        "stat_regret_train_ms": round(stat_train_ms, 3),
        "gain_vs_train_pct": round(gain_train_pct, 2),
        "deadline_miss_pct": round(miss_pct, 2),
        "switch_per_100": round(100.0 * sw_total / n, 2),
        "dec_switch_per_100": round(100.0 * dec_sw_total / max(1, dec_steps), 2),
        "probes": probes,
        "oracle_changes": ev_total,
        "oracle_det_pct": round(100.0 * len(delays_all) / ev_total, 1) if ev_total else 0.0,
        "oracle_delay_median": percentile_nearest_rank(delays_all, 50.0) if delays_all else -1.0,
        "replan_mean_us": round(sum(replan_us) / n, 2),
        "replan_p99_us": round(percentile_nearest_rank(s_rep, 99.0), 2),
        "splits_used": top_splits,
    }


def extract_episode_arrays(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Extract compact per-step arrays from `run_episode()` records."""
    return {
        "lat_ms": [float(r["t_e2e_ms"]) for r in records],
        "cuts": [str(r["split_point"]) for r in records],
        "modes": [str(r["mode"]) for r in records],
        "dl_misses": [bool(r["deadline_miss"]) for r in records],
        "replan_us": [float(r["replan_cost_us"]) for r in records],
    }


# ---------------------------------------------------------------------------
# Multiprocessing Worker Pool for Single-Pass Stage-1 & Stage-2 Tuning
# ---------------------------------------------------------------------------

_WORKER_STATE: dict[str, Any] = {}


def _build_teammate_fast_constants(
    cm: CostModel,
    rtt_ms: float,
) -> tuple[float, dict[str, tuple[int, float, float, float, float]], float]:
    """Precompute per-split deterministic physics constants bit-exact with `ScenarioModelEnv`."""
    all_local_ms = cm.breakdown_s(ALL_LOCAL, 1.0, rtt_ms)["dev_s"] * 1000.0
    sp_consts: dict[str, tuple[int, float, float, float, float]] = {}
    for sp in cm.split_order:
        if sp == ALL_LOCAL:
            continue
        bd = cm.breakdown_s(sp, 10.0, rtt_ms)
        sp_consts[sp] = (
            cm.wire_bytes(sp),
            bd["dev_s"] + bd["ser_s"],
            bd["rtt_s"],
            bd["deser_s"],
            bd["remote_s"],
        )
    return all_local_ms, sp_consts, float(cm.bw_floor_mbps)


def _run_our_tuning_episode_fast(
    env: ScenarioModelEnv,
    policy: BaseSplitPolicy,
    cost_model: CostModel,
    trace: TraceData,
    deadline_ms: Optional[float],
    oracle_sum_ms: float,
) -> tuple[float, float, float, float, int]:
    """Dict-free episode loop bit-exact with `run_episode()` for fast P1/P2 tuning."""
    env.reset(trace)
    policy.reset(cost_model, trace_meta={"trace_id": trace.trace_id})
    n_ep = len(trace.steps)
    ep_lat = 0.0
    n_miss = 0
    n_sw = 0
    prev_split: Optional[str] = None
    for idx in range(n_ep):
        dec = policy.decide(idx)
        sp = dec.split_point
        fb = env.step(idx, sp, timeout_s=dec.timeout_s)
        policy.observe(fb)
        t_ms = fb.t_e2e_s * 1000.0
        ep_lat += t_ms
        if prev_split is not None and sp != prev_split:
            n_sw += 1
        prev_split = sp
        if deadline_ms is not None and (t_ms > deadline_ms or fb.timed_out):
            n_miss += 1
    ep_reg = (ep_lat - oracle_sum_ms) / oracle_sum_ms if oracle_sum_ms > 0.0 else 0.0
    ep_miss = n_miss / n_ep if n_ep > 0 else 0.0
    ep_sw = n_sw / max(1, n_ep - 1)
    return ep_reg, ep_miss, ep_sw, ep_lat, n_ep


def _run_teammate_tuning_episode_fast(
    raw_pol: Any,
    scenario: Any,
    all_local_ms: float,
    sp_consts: dict[str, tuple[int, float, float, float, float]],
    bw_floor: float,
    bws: Sequence[float],
    enable_timeouts: bool,
    timeout_s: Optional[float],
) -> tuple[float, int]:
    """Allocation-free episode loop bit-exact with `TeammatePolicyAdapter` + `ScenarioModelEnv`."""
    raw_pol.reset(scenario)
    tot_ms = 0.0
    use_tmo = enable_timeouts and (timeout_s is not None) and (timeout_s > 0.0)
    tmo_val = float(timeout_s) if use_tmo else 0.0
    for bw in bws:
        sp = raw_pol.decide(0.0)
        if sp == ALL_LOCAL:
            tot_ms += all_local_ms
            raw_pol.observe(ALL_LOCAL, None)
            continue
        nb, dev_ser_s, t_rtt_s, t_deser_s, t_remote_s = sp_consts[sp]
        bw_eff = bw if bw > bw_floor else bw_floor
        t_transfer_s = (nb * 8.0) / (bw_eff * 1e6)
        t_wire_s = t_transfer_s + t_rtt_s + t_deser_s + t_remote_s
        if use_tmo and t_wire_s > tmo_val:
            tot_ms += (dev_ser_s + tmo_val) * 1000.0
            denom_s = tmo_val if tmo_val > 1e-6 else 1e-6
            bw_obs = (nb * 8.0) / denom_s / 1e6
            if bw_obs < 1e-4:
                bw_obs = 1e-4
            raw_pol.observe(sp, bw_obs)
        else:
            tot_ms += (dev_ser_s + t_wire_s) * 1000.0
            transfer_s = t_wire_s - t_rtt_s - t_deser_s - t_remote_s
            if transfer_s <= 1e-9:
                raw_pol.observe(sp, None)
            else:
                bw_obs = (nb * 8.0) / transfer_s / 1e6
                if bw_obs < 1e-4:
                    bw_obs = 1e-4
                raw_pol.observe(sp, bw_obs)
    return tot_ms, len(bws)


def _init_fold_worker(
    profile_paths: dict[str, str],
    train_paths: list[str],
    rtts: list[float],
    ds: float,
    ts: float,
    deadline_ratio: float,
    enable_timeouts: bool,
) -> None:
    """Initialize per-worker CostModels, RTT-cloned train traces, and physics caches once."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass

    cost_models: dict[str, CostModel] = {
        m: CostModel.load_json(p, device_slowdown=ds, tail_speedup=ts)
        for m, p in profile_paths.items()
    }
    base_traces = [load_trace_csv(p) for p in train_paths]
    traces_by_rtt: dict[float, list[TraceData]] = {
        float(r): [clone_trace_with_rtt(tr, r) for tr in base_traces] for r in rtts
    }
    # Pre-extracted raw bandwidth arrays shared across all RTTs for fast teammate tuning.
    base_bw_arrays: list[list[float]] = [
        [float(st.bw_mbps) for st in tr.steps] for tr in base_traces
    ]
    deadlines_ms: dict[str, Optional[float]] = {
        m: cm.resolve_deadline_ms(deadline_ratio=deadline_ratio, deadline_ms=None)
        for m, cm in cost_models.items()
    }
    # Precompute oracle episode latency sums once per (model, rtt, trace).
    oracle_sum_cache: dict[tuple[str, float, str], float] = {}
    tm_scenarios: dict[tuple[str, float], Any] = {}
    tm_fast_consts: dict[tuple[str, float], tuple[float, dict[str, tuple[int, float, float, float, float]], float]] = {}
    tm_timeouts: dict[str, Optional[float]] = {}
    for m, cm in cost_models.items():
        dl_ms = deadlines_ms[m]
        tm_timeouts[m] = (
            max(0.25, 2.5 * (dl_ms / 1000.0)) if (dl_ms is not None and dl_ms > 0.0) else None
        )
        for r in rtts:
            r_f = float(r)
            tm_scenarios[(m, r_f)] = cost_model_to_teammate_scenario(cm, rtt_ms=r_f)
            tm_fast_consts[(m, r_f)] = _build_teammate_fast_constants(cm, rtt_ms=r_f)
            for tr in traces_by_rtt[r_f]:
                oracle_sum_cache[(m, r_f, tr.trace_id)] = sum(
                    cm.optimal_split(st.bw_mbps, st.rtt_ms)[1] * 1000.0 for st in tr.steps
                )

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "cost_models": cost_models,
            "traces_by_rtt": traces_by_rtt,
            "base_bw_arrays": base_bw_arrays,
            "deadlines_ms": deadlines_ms,
            "oracle_sum_cache": oracle_sum_cache,
            "tm_scenarios": tm_scenarios,
            "tm_fast_consts": tm_fast_consts,
            "tm_timeouts": tm_timeouts,
            "rtts": [float(r) for r in rtts],
            "enable_timeouts": bool(enable_timeouts),
            "deadline_ratio": float(deadline_ratio),
        }
    )


def _eval_our_candidate_worker(
    task: tuple[str, int, Any, list[str], list[float]],
) -> tuple[int, dict[tuple[str, float], dict[str, float]]]:
    """Evaluate one P1 or P2 candidate across requested `(model, rtt)` pairs in one pass."""
    kind, cand_idx, cfg, models, rtts = task
    cms: dict[str, CostModel] = _WORKER_STATE["cost_models"]
    traces_by_rtt: dict[float, list[TraceData]] = _WORKER_STATE["traces_by_rtt"]
    deadlines_ms: dict[str, Optional[float]] = _WORKER_STATE["deadlines_ms"]
    oracle_sum_cache: dict[tuple[str, float, str], float] = _WORKER_STATE["oracle_sum_cache"]
    enable_timeouts: bool = _WORKER_STATE["enable_timeouts"]

    per_mr: dict[tuple[str, float], dict[str, float]] = {}
    for m in models:
        cm = cms[m]
        dl_ms = deadlines_ms[m]
        for r in rtts:
            r_f = float(r)
            env = ScenarioModelEnv(
                cm, noise_cv=0.0, seed=42, enable_simulated_timeouts=enable_timeouts
            )
            regs: list[float] = []
            misses: list[float] = []
            sws: list[float] = []
            tot_ms = 0.0
            tot_steps = 0
            for tr in traces_by_rtt[r_f]:
                pol: BaseSplitPolicy = (
                    AdaptivePolicy(copy.deepcopy(cfg), name="p1_cand")
                    if kind == "p1"
                    else NonStationaryANSPolicy(copy.deepcopy(cfg), name="p2_cand")
                )
                ep_reg, ep_miss, ep_sw, ep_lat, n_ep = _run_our_tuning_episode_fast(
                    env,
                    pol,
                    cm,
                    tr,
                    deadline_ms=dl_ms,
                    oracle_sum_ms=oracle_sum_cache[(m, r_f, tr.trace_id)],
                )
                regs.append(ep_reg)
                misses.append(ep_miss)
                sws.append(ep_sw)
                tot_ms += ep_lat
                tot_steps += n_ep

            mean_reg = sum(regs) / len(regs)
            mean_miss = sum(misses) / len(misses)
            mean_sw = sum(sws) / len(sws)
            obj = mean_reg + 0.5 * mean_miss + 0.1 * mean_sw
            per_mr[(m, r_f)] = {
                "obj": obj,
                "reg": mean_reg,
                "miss": mean_miss,
                "sw": mean_sw,
                "step_mean_ms": tot_ms / max(1, tot_steps),
            }
    return cand_idx, per_mr


def _eval_teammate_candidate_worker(
    task: tuple[int, str, dict[str, Any], int, Optional[dict[str, Any]], list[str], list[float]],
) -> tuple[int, dict[tuple[str, float], float]]:
    """Evaluate one teammate candidate across `(model, rtt)` returning step-weighted mean_ms."""
    cand_idx, family, params, probe_every, model_state, models, rtts = task
    base_bw_arrays: list[list[float]] = _WORKER_STATE["base_bw_arrays"]
    tm_scenarios: dict[tuple[str, float], Any] = _WORKER_STATE["tm_scenarios"]
    tm_fast_consts: dict[tuple[str, float], tuple[float, dict[str, tuple[int, float, float, float, float]], float]] = (
        _WORKER_STATE["tm_fast_consts"]
    )
    tm_timeouts: dict[str, Optional[float]] = _WORKER_STATE["tm_timeouts"]
    enable_timeouts: bool = _WORKER_STATE["enable_timeouts"]

    per_mr_mean: dict[tuple[str, float], float] = {}
    extra = {"model_state": model_state} if model_state is not None else {}
    for m in models:
        tmo_s = tm_timeouts[m]
        for r in rtts:
            r_f = float(r)
            sc = tm_scenarios[(m, r_f)]
            all_local_ms, sp_consts, bw_floor = tm_fast_consts[(m, r_f)]
            tot_ms = 0.0
            tot_steps = 0
            for bws in base_bw_arrays:
                raw_pol = make_raw_teammate_policy(family, probe_every, **params, **extra)
                ep_ms, n_ep = _run_teammate_tuning_episode_fast(
                    raw_pol=raw_pol,
                    scenario=sc,
                    all_local_ms=all_local_ms,
                    sp_consts=sp_consts,
                    bw_floor=bw_floor,
                    bws=bws,
                    enable_timeouts=enable_timeouts,
                    timeout_s=tmo_s,
                )
                tot_ms += ep_ms
                tot_steps += n_ep
            per_mr_mean[(m, r_f)] = tot_ms / max(1, tot_steps)
    return cand_idx, per_mr_mean


def _parallel_map(
    pool: Optional[ProcessPoolExecutor],
    fn: Any,
    tasks: Sequence[Any],
    workers: int,
) -> list[Any]:
    if pool is None or len(tasks) <= 2:
        return [fn(t) for t in tasks]
    chunk = max(1, len(tasks) // max(1, workers * 3))
    return list(pool.map(fn, tasks, chunksize=chunk))


# ---------------------------------------------------------------------------
# Single-Pass Multi-Scope Tuners (M1..M4)
# ---------------------------------------------------------------------------

def _build_p1_stage1_configs(
    base_cfg: AdaptiveConfig,
    fast_grid: bool,
) -> list[AdaptiveConfig]:
    if fast_grid:
        grid = list(itertools.product([0.25, 0.35], [0.85], [50.0, 80.0], [0.50], [0.05]))
    else:
        grid = list(
            itertools.product(
                [0.15, 0.25, 0.35],  # alpha_low
                [0.75, 0.85, 0.95],  # alpha_high
                [30.0, 50.0, 80.0],  # hazard_lam
                [0.40, 0.50, 0.65],  # cp_threshold
                [0.05, 0.08, 0.12],  # hysteresis_theta
            )
        )
    out: list[AdaptiveConfig] = []
    for a_lo, a_hi, lam, cp_th, theta in grid:
        c = copy.deepcopy(base_cfg)
        c.estimator.alpha_low = a_lo
        c.estimator.alpha_high = a_hi
        c.estimator.hazard_lam = lam
        c.estimator.cp_threshold = cp_th
        c.decision.hysteresis_theta = theta
        out.append(c)
    return out


def _build_p2_stage1_configs(
    base_cfg: ANSConfig,
    fast_grid: bool,
) -> list[ANSConfig]:
    if fast_grid:
        grid = list(
            itertools.product(
                ["device_stage_ratio"],
                [0.85, 0.92],
                [0.005, 0.015],
                [0.15],
                [0.05],
            )
        )
    else:
        grid = list(
            itertools.product(
                ["flops", "device_stage_ratio"],
                [0.75, 0.85, 0.92],
                [0.002, 0.005, 0.015],
                [0.05, 0.15, 0.25],
                [0.05, 0.08, 0.12],
            )
        )
    out: list[ANSConfig] = []
    for proxy, gamma, ucb, lam, theta in grid:
        c = copy.deepcopy(base_cfg)
        c.features.tail_proxy = proxy
        c.regressor.discount_gamma = gamma
        c.decision.alpha_ucb = ucb
        c.regressor.ridge_lambda = lam
        c.decision.hysteresis_theta = theta
        out.append(c)
    return out


def _p1_sig(cfg: AdaptiveConfig) -> tuple[Any, ...]:
    return (
        cfg.estimator.alpha_low,
        cfg.estimator.alpha_high,
        cfg.estimator.hazard_lam,
        cfg.estimator.cp_threshold,
        cfg.estimator.cp_lag,
        cfg.decision.hysteresis_theta,
        cfg.fallback.probe_k_min,
    )


def _p2_sig(cfg: ANSConfig) -> tuple[Any, ...]:
    return (
        cfg.features.tail_proxy,
        cfg.regressor.discount_gamma,
        cfg.decision.alpha_ucb,
        cfg.regressor.ridge_lambda,
        cfg.decision.hysteresis_theta,
        cfg.regressor.gamma_reset,
        cfg.drift.cp_threshold,
        cfg.fallback.probe_k_min,
    )


def _format_p1_params(cfg: AdaptiveConfig) -> str:
    return (
        f"a_lo={cfg.estimator.alpha_low}, a_hi={cfg.estimator.alpha_high}, "
        f"lam={cfg.estimator.hazard_lam}, cp_th={cfg.estimator.cp_threshold}, "
        f"lag={cfg.estimator.cp_lag}, theta={cfg.decision.hysteresis_theta}, "
        f"k_min={cfg.fallback.probe_k_min}"
    )


def _format_p2_params(cfg: ANSConfig) -> str:
    return (
        f"proxy={cfg.features.tail_proxy}, gamma={cfg.regressor.discount_gamma}, "
        f"ucb={cfg.decision.alpha_ucb}, lam={cfg.regressor.ridge_lambda}, "
        f"theta={cfg.decision.hysteresis_theta}, g_rst={cfg.regressor.gamma_reset}, "
        f"cp_th={cfg.drift.cp_threshold}, k_min={cfg.fallback.probe_k_min}"
    )


def _agg_scope_obj(
    per_mr: dict[tuple[str, float], dict[str, float]],
    models: Sequence[str],
    rtts: Sequence[float],
) -> float:
    vals = [per_mr[(m, float(r))]["obj"] for m in models for r in rtts]
    return sum(vals) / len(vals)


def tune_our_policy_all_scopes(
    kind: str,
    pool: Optional[ProcessPoolExecutor],
    workers: int,
    models: Sequence[str],
    rtts: Sequence[float],
    deadline_ratio: float,
    tune_bocpd_backend: str,
    fast_grid: bool,
) -> dict[tuple[str, str, str], tuple[Any, float]]:
    """Run Single-Pass Stage-1 + Deduplicated Stage-2 tuning for all 4 scopes (M1..M4).

    Returns a mapping `(tuning_mode, model_key, tune_rtt_key) -> (best_cfg, best_obj)`:
      - `("per_model__pooled_rtt", model, "pooled")`
      - `("per_model__per_rtt", model, f"rtt{r:g}")`
      - `("shared_model__pooled_rtt", "shared", "pooled")`
      - `("shared_model__per_rtt", "shared", f"rtt{r:g}")`
    """
    if kind == "p1":
        base = AdaptiveConfig.from_json(REPO_ROOT / "configs" / "adaptive_v1_default.json")
        base.estimator.bocpd_backend = tune_bocpd_backend
        base.decision.deadline_ratio = deadline_ratio
        s1_cfgs = _build_p1_stage1_configs(base, fast_grid)
    else:
        base = ANSConfig.from_json(REPO_ROOT / "configs" / "ans_v2_default.json")
        base.drift.bocpd_backend = tune_bocpd_backend
        base.decision.deadline_ratio = deadline_ratio
        s1_cfgs = _build_p2_stage1_configs(base, fast_grid)

    # Single-pass Stage-1 evaluation over all (model, rtt) combinations.
    s1_tasks = [(kind, i, cfg, list(models), [float(r) for r in rtts]) for i, cfg in enumerate(s1_cfgs)]
    s1_raw = _parallel_map(pool, _eval_our_candidate_worker, s1_tasks, workers)
    s1_scores: dict[int, dict[tuple[str, float], dict[str, float]]] = dict(s1_raw)

    # Define the 4 tuning scopes (M1..M4).
    scope_specs: list[tuple[str, str, str, list[str], list[float]]] = []
    for m in models:
        scope_specs.append(("per_model__pooled_rtt", m, "pooled", [m], [float(r) for r in rtts]))
        for r in rtts:
            scope_specs.append(("per_model__per_rtt", m, f"rtt{r:g}", [m], [float(r)]))
    if len(models) > 1:
        scope_specs.append(("shared_model__pooled_rtt", "shared", "pooled", list(models), [float(r) for r in rtts]))
        for r in rtts:
            scope_specs.append(("shared_model__per_rtt", "shared", f"rtt{r:g}", list(models), [float(r)]))

    # Extract Stage-1 winner per scope from the single-pass cache.
    s1_winner_idx: dict[tuple[str, str, str], int] = {}
    unique_bases: dict[int, Any] = {}
    for tmode, mkey, rkey, m_list, r_list in scope_specs:
        best_i = min(range(len(s1_cfgs)), key=lambda i: _agg_scope_obj(s1_scores[i], m_list, r_list))
        s1_winner_idx[(tmode, mkey, rkey)] = best_i
        unique_bases[best_i] = s1_cfgs[best_i]

    # Build deduplicated Stage-2 candidates around every unique Stage-1 winner.
    s2_cfgs: list[Any] = []
    s2_sig_to_idx: dict[tuple[Any, ...], int] = {}
    base_to_s2_indices: dict[int, list[int]] = {}

    for b_idx, b_cfg in unique_bases.items():
        idxs: list[int] = []
        if kind == "p1":
            s2_grid = (
                list(itertools.product([1], [4, 6]))
                if fast_grid
                else list(itertools.product([1, 2], [4, 6, 8]))
            )
            for cp_lag, k_min in s2_grid:
                cand = copy.deepcopy(b_cfg)
                cand.estimator.cp_lag = cp_lag
                cand.fallback.probe_k_min = k_min
                cand.fallback.probe_k_max = max(10, k_min * 2)
                sig = _p1_sig(cand)
                if sig not in s2_sig_to_idx:
                    s2_sig_to_idx[sig] = len(s2_cfgs)
                    s2_cfgs.append(cand)
                idxs.append(s2_sig_to_idx[sig])
        else:
            s2_grid = (
                list(itertools.product([0.15, 0.40], [0.50], [4]))
                if fast_grid
                else list(itertools.product([0.15, 0.25, 0.40], [0.40, 0.50, 0.65], [4, 6, 8]))
            )
            for g_rst, cp_th, k_min in s2_grid:
                cand = copy.deepcopy(b_cfg)
                cand.regressor.gamma_reset = g_rst
                cand.drift.cp_threshold = cp_th
                cand.fallback.probe_k_min = k_min
                cand.fallback.probe_k_max = max(10, k_min * 2)
                sig = _p2_sig(cand)
                if sig not in s2_sig_to_idx:
                    s2_sig_to_idx[sig] = len(s2_cfgs)
                    s2_cfgs.append(cand)
                idxs.append(s2_sig_to_idx[sig])
        base_to_s2_indices[b_idx] = idxs

    s2_tasks = [(kind, i, cfg, list(models), [float(r) for r in rtts]) for i, cfg in enumerate(s2_cfgs)]
    s2_raw = _parallel_map(pool, _eval_our_candidate_worker, s2_tasks, workers)
    s2_scores: dict[int, dict[tuple[str, float], dict[str, float]]] = dict(s2_raw)

    # Select final Stage-2 winner per scope and reset backend to `auto` for evaluation.
    winners: dict[tuple[str, str, str], tuple[Any, float]] = {}
    for tmode, mkey, rkey, m_list, r_list in scope_specs:
        b_idx = s1_winner_idx[(tmode, mkey, rkey)]
        cand_indices = base_to_s2_indices[b_idx]
        best_s2 = min(cand_indices, key=lambda i: _agg_scope_obj(s2_scores[i], m_list, r_list))
        best_obj = _agg_scope_obj(s2_scores[best_s2], m_list, r_list)
        win_cfg = copy.deepcopy(s2_cfgs[best_s2])
        if kind == "p1":
            win_cfg.estimator.bocpd_backend = "auto"
        else:
            win_cfg.drift.bocpd_backend = "auto"
        winners[(tmode, mkey, rkey)] = (win_cfg, best_obj)
    return winners


def tune_teammate_policies_all_scopes(
    families: Sequence[str],
    pool: Optional[ProcessPoolExecutor],
    workers: int,
    train_bw_by_name: dict[str, list[float]],
    models: Sequence[str],
    rtts: Sequence[float],
    fast_grid: bool,
) -> tuple[
    dict[tuple[str, str, str, str], dict[str, Any]],
    dict[tuple[str, int, float], dict[str, Any]],
]:
    """Tune all requested teammate families for both `pooled_rtt` and `per_rtt` in one pass.

    Preserves teammate objective (minimum step-weighted `mean_ms` on train traces) and
    teammate parameter grids (`probe_every` in `0..30` / `1..30`, widening up to 60 if needed).
    """
    fitted_states: dict[tuple[str, int, float], dict[str, Any]] = {}
    for fam in families:
        if fam in ("exp_lat", "exp_lat_cvar"):
            for p in TEAMMATE_FAMILIES[fam]:
                key = (fam, int(p["n_bins"]), float(p["tail_weight"]))
                fitted_states[key] = ExpectedLatencyPolicy.fit_state(
                    train_bw_by_name, n_bins=int(p["n_bins"]), tail_weight=float(p["tail_weight"])
                )

    probe_grid_fast_prob = [0, 1, 2, 4, 8, 16]
    probe_grid_fast_est = [1, 2, 4, 8, 16, 28]
    probe_max = 16 if fast_grid else TEAMMATE_PROBE_MAX

    # Build all candidate tasks once.
    cands: list[tuple[str, dict[str, Any], int, Optional[dict[str, Any]]]] = []
    for fam in families:
        is_prob = fam in ("exp_lat", "exp_lat_cvar")
        p_vals = (
            (probe_grid_fast_prob if is_prob else probe_grid_fast_est)
            if fast_grid
            else list(range(0 if is_prob else 1, probe_max + 1))
        )
        for params in TEAMMATE_FAMILIES[fam]:
            st = (
                fitted_states[(fam, int(params["n_bins"]), float(params["tail_weight"]))]
                if is_prob
                else None
            )
            for pe in p_vals:
                cands.append((fam, params, pe, st))

    tasks = [
        (i, fam, params, pe, st, list(models), [float(r) for r in rtts])
        for i, (fam, params, pe, st) in enumerate(cands)
    ]
    raw_res = _parallel_map(pool, _eval_teammate_candidate_worker, tasks, workers)
    scores: dict[int, dict[tuple[str, float], float]] = dict(raw_res)

    def _pick_winners() -> dict[tuple[str, str, str, str], dict[str, Any]]:
        out: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for fam in families:
            fam_idxs = [i for i, c in enumerate(cands) if c[0] == fam]
            for m in models:
                # M1: per_model__pooled_rtt
                best_i = min(
                    fam_idxs,
                    key=lambda i: sum(scores[i][(m, float(r))] for r in rtts) / len(rtts),
                )
                mean_tr = sum(scores[best_i][(m, float(r))] for r in rtts) / len(rtts)
                out[(fam, "per_model__pooled_rtt", m, "pooled")] = {
                    "params": dict(cands[best_i][1]),
                    "probe_every": int(cands[best_i][2]),
                    "train_mean_ms": round(mean_tr, 3),
                }
                # M2: per_model__per_rtt
                for r in rtts:
                    r_f = float(r)
                    bi = min(fam_idxs, key=lambda i: scores[i][(m, r_f)])
                    out[(fam, "per_model__per_rtt", m, f"rtt{r:g}")] = {
                        "params": dict(cands[bi][1]),
                        "probe_every": int(cands[bi][2]),
                        "train_mean_ms": round(scores[bi][(m, r_f)], 3),
                    }
        return out

    winners = _pick_winners()

    # Exact teammate upper-edge widening check (up to 2*PROBE_MAX = 60) on full grid.
    if not fast_grid:
        edge_fams = sorted({k[0] for k, v in winners.items() if v["probe_every"] == probe_max})
        if edge_fams:
            extra_cands: list[tuple[str, dict[str, Any], int, Optional[dict[str, Any]]]] = []
            for fam in edge_fams:
                is_prob = fam in ("exp_lat", "exp_lat_cvar")
                for params in TEAMMATE_FAMILIES[fam]:
                    st = (
                        fitted_states[(fam, int(params["n_bins"]), float(params["tail_weight"]))]
                        if is_prob
                        else None
                    )
                    for pe in range(probe_max + 1, probe_max * 2 + 1):
                        extra_cands.append((fam, params, pe, st))
            base_n = len(cands)
            cands.extend(extra_cands)
            extra_tasks = [
                (base_n + j, fam, params, pe, st, list(models), [float(r) for r in rtts])
                for j, (fam, params, pe, st) in enumerate(extra_cands)
            ]
            for idx, sc_map in _parallel_map(pool, _eval_teammate_candidate_worker, extra_tasks, workers):
                scores[idx] = sc_map
            winners = _pick_winners()

    return winners, fitted_states


def compute_best_fixed_train(
    cost_models: dict[str, CostModel],
    train_traces: Sequence[TraceData],
    rtts: Sequence[float],
    enable_timeouts: bool,
) -> dict[tuple[str, float], str]:
    """Select the single fixed split with lowest train mean latency per `(model, rtt)`."""
    fixed_train: dict[tuple[str, float], str] = {}
    for m, cm in cost_models.items():
        for r in rtts:
            r_f = float(r)
            env = ScenarioModelEnv(
                cm, noise_cv=0.0, seed=42, enable_simulated_timeouts=enable_timeouts
            )
            tr_rtts = [clone_trace_with_rtt(tr, r_f) for tr in train_traces]
            best_sp = cm.split_order[0]
            best_tot = float("inf")
            for sp in cm.split_order:
                tot = 0.0
                for tr in tr_rtts:
                    recs = run_episode(env, FixedSplitPolicy(sp, name=f"fix:{sp}"), cm, tr)
                    tot += sum(float(x["t_e2e_ms"]) for x in recs)
                if tot < best_tot:
                    best_tot = tot
                    best_sp = sp
            fixed_train[(m, r_f)] = best_sp
    return fixed_train


# ---------------------------------------------------------------------------
# Single-Variant Runner (One `(row0_mode, hard_timeout)` Configuration)
# ---------------------------------------------------------------------------

def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_variant(
    variant_name: str,
    row0_mode: str,
    enable_timeouts: bool,
    folds_filter: Optional[Sequence[str]],
    models: Sequence[str],
    rtts: Sequence[float],
    families: set[str],
    profile_paths: dict[str, str],
    ds: float,
    ts: float,
    deadline_ratio: float,
    tune_bocpd_backend: str,
    eval_bocpd_backend: str,
    workers: int,
    fast_grid: bool,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute full 6-Fold LOMO tuning & evaluation for one `(row0_mode, hard_timeout)` variant."""
    t_var = time.perf_counter()
    belgian_paths = load_belgian_paths(row0_mode)
    folds = build_lomo_folds(belgian_paths, selected_modes=folds_filter)

    cost_models: dict[str, CostModel] = {
        m: CostModel.load_json(profile_paths[m], device_slowdown=ds, tail_speedup=ts)
        for m in models
    }
    deadlines_ms: dict[str, Optional[float]] = {
        m: cm.resolve_deadline_ms(deadline_ratio=deadline_ratio, deadline_ms=None)
        for m, cm in cost_models.items()
    }
    teammate_fams = [f for f in TEAMMATE_FAMILY_NAMES if f in families]
    run_p1 = "p1" in families
    run_p2 = "p2" in families

    print("\n" + "=" * 92)
    print(
        f"VARIANT: {variant_name} | row0={row0_mode} | hard_timeout={enable_timeouts} | "
        f"folds={[f.test_mode for f in folds]} | models={list(models)} | rtts={list(rtts)}"
    )
    print(f"ds={ds:g}x | ts={ts:g}x | families={sorted(families)} | workers={workers} | fast_grid={fast_grid}")
    print("=" * 92)

    winner_rows: list[dict[str, Any]] = []
    per_trace_rows: list[dict[str, Any]] = []
    # Step bundles keyed by (model, rtt_eval, tuning_mode, tune_rtt, policy) for exact pooled metrics.
    pooled_bundles: dict[tuple[str, float, str, str, str], dict[str, Any]] = {}

    cfg_dir = out_dir / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    for fold in folds:
        t_fold = time.perf_counter()
        print(
            f"\n>>> [Fold test={fold.test_mode:<7}] "
            f"Train: {len(fold.train_paths)} traces | Test: {len(fold.test_paths)} traces"
        )
        train_traces = [load_trace_csv(p) for p in fold.train_paths]
        test_traces = [load_trace_csv(p) for p in fold.test_paths]
        train_bw_by_name = {tr.trace_id: list(tr.bw_series) for tr in train_traces}

        # Step 1: Compute Best Fixed (train) for every (model, rtt).
        fixed_train = compute_best_fixed_train(cost_models, train_traces, rtts, enable_timeouts)

        # Step 2: Parallel Single-Pass Tuning inside one ProcessPool per fold.
        use_pool = workers > 1
        pool: Optional[ProcessPoolExecutor] = None
        if use_pool:
            pool = ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_fold_worker,
                initargs=(
                    profile_paths,
                    [str(p) for p in fold.train_paths],
                    [float(r) for r in rtts],
                    ds,
                    ts,
                    deadline_ratio,
                    enable_timeouts,
                ),
            )
        else:
            _init_fold_worker(
                profile_paths,
                [str(p) for p in fold.train_paths],
                [float(r) for r in rtts],
                ds,
                ts,
                deadline_ratio,
                enable_timeouts,
            )

        try:
            p1_winners: dict[tuple[str, str, str], tuple[AdaptiveConfig, float]] = {}
            p2_winners: dict[tuple[str, str, str], tuple[ANSConfig, float]] = {}
            tm_winners: dict[tuple[str, str, str, str], dict[str, Any]] = {}
            tm_fitted: dict[tuple[str, int, float], dict[str, Any]] = {}

            if run_p1:
                t0 = time.perf_counter()
                p1_winners = tune_our_policy_all_scopes(
                    "p1", pool, workers, models, rtts, deadline_ratio, tune_bocpd_backend, fast_grid
                )
                print(f"  [P1 Tune | fold={fold.test_mode}] Done in {time.perf_counter() - t0:.1f}s ({len(p1_winners)} scopes)")

            if run_p2:
                t0 = time.perf_counter()
                p2_winners = tune_our_policy_all_scopes(
                    "p2", pool, workers, models, rtts, deadline_ratio, tune_bocpd_backend, fast_grid
                )
                print(f"  [P2 Tune | fold={fold.test_mode}] Done in {time.perf_counter() - t0:.1f}s ({len(p2_winners)} scopes)")

            if teammate_fams:
                t0 = time.perf_counter()
                tm_winners, tm_fitted = tune_teammate_policies_all_scopes(
                    teammate_fams, pool, workers, train_bw_by_name, models, rtts, fast_grid
                )
                print(f"  [Teammate Tune | fold={fold.test_mode}] Done in {time.perf_counter() - t0:.1f}s ({len(tm_winners)} scopes)")
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

        # Save frozen JSON configs & record tuning winners.
        for (tmode, mkey, rkey), (cfg, obj) in sorted(p1_winners.items()):
            cpath = cfg_dir / f"fold_{fold.test_mode}__{tmode}__{mkey}__{rkey}__p1.json"
            cfg.config_version = cpath.stem
            cfg.description = (
                f"Unified LOMO {variant_name} | fold={fold.test_mode} | {tmode} | "
                f"model={mkey} | tune_rtt={rkey} | obj={obj:.5f} | git={_git_short_hash()}"
            )
            cfg.to_json(cpath)
            winner_rows.append(
                {
                    "variant": variant_name,
                    "fold_mode": fold.test_mode,
                    "policy": "adaptive_p1",
                    "tuning_mode": tmode,
                    "model_scope": mkey,
                    "tune_rtt": rkey,
                    "objective": round(obj, 5),
                    "params": _format_p1_params(cfg),
                    "config_file": cpath.name,
                }
            )

        for (tmode, mkey, rkey), (cfg, obj) in sorted(p2_winners.items()):
            cpath = cfg_dir / f"fold_{fold.test_mode}__{tmode}__{mkey}__{rkey}__p2.json"
            cfg.config_version = cpath.stem
            cfg.description = (
                f"Unified LOMO {variant_name} | fold={fold.test_mode} | {tmode} | "
                f"model={mkey} | tune_rtt={rkey} | obj={obj:.5f} | git={_git_short_hash()}"
            )
            cfg.to_json(cpath)
            winner_rows.append(
                {
                    "variant": variant_name,
                    "fold_mode": fold.test_mode,
                    "policy": "ans_ns",
                    "tuning_mode": tmode,
                    "model_scope": mkey,
                    "tune_rtt": rkey,
                    "objective": round(obj, 5),
                    "params": _format_p2_params(cfg),
                    "config_file": cpath.name,
                }
            )

        for (fam, tmode, mkey, rkey), info in sorted(tm_winners.items()):
            winner_rows.append(
                {
                    "variant": variant_name,
                    "fold_mode": fold.test_mode,
                    "policy": fam,
                    "tuning_mode": tmode,
                    "model_scope": mkey,
                    "tune_rtt": rkey,
                    "objective": info["train_mean_ms"],
                    "params": f"{info['params']} probe={info['probe_every']}",
                    "config_file": "",
                }
            )

        # Step 3: Strict Evaluation on held-out fold traces across all RTTs & tuning scopes.
        # Cache episode runs by `(model, rtt_eval, trace_id, cache_key)` to avoid redundant work
        # when different tuning scopes converge to the exact same frozen hyperparameters.
        for m in models:
            cm = cost_models[m]
            dl_ms = deadlines_ms[m]
            for r_eval in rtts:
                r_f = float(r_eval)
                bf_train_cut = fixed_train[(m, r_f)]
                env = ScenarioModelEnv(
                    cm, noise_cv=0.0, seed=42, enable_simulated_timeouts=enable_timeouts
                )

                for base_tr in test_traces:
                    tr = clone_trace_with_rtt(base_tr, r_f)
                    ep_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

                    def _run_cached(cache_key: tuple[Any, ...], pol: BaseSplitPolicy) -> dict[str, Any]:
                        if cache_key not in ep_cache:
                            recs = run_episode(env, pol, copy.deepcopy(cm), tr, deadline_ms=dl_ms)
                            ep_cache[cache_key] = extract_episode_arrays(recs)
                        return ep_cache[cache_key]

                    # 3a. Reference baselines (`oracle`, all fixed cuts, `best_fixed(hindsight)`, `best_fixed(train)`).
                    orc_ep = _run_cached(("oracle",), OraclePolicy(name="oracle"))
                    fixed_eps = {
                        sp: _run_cached(("fix", sp), FixedSplitPolicy(sp, name=f"fix:{sp}"))
                        for sp in cm.split_order
                    }
                    bf_hind_cut = min(cm.split_order, key=lambda sp: sum(fixed_eps[sp]["lat_ms"]))
                    bf_hind_ep = fixed_eps[bf_hind_cut]
                    bf_train_ep = fixed_eps[bf_train_cut]

                    def _record(
                        tuning_mode: str,
                        tune_rtt: str,
                        policy_label: str,
                        ep: dict[str, Any],
                        extra_meta: str = "",
                    ) -> None:
                        st = summarize_step_bundle(
                            lat_ms=ep["lat_ms"],
                            oracle_lat_ms=orc_ep["lat_ms"],
                            hindsight_lat_ms=bf_hind_ep["lat_ms"],
                            train_fixed_lat_ms=bf_train_ep["lat_ms"],
                            cuts=ep["cuts"],
                            modes=ep["modes"],
                            dl_misses=ep["dl_misses"],
                            replan_us=ep["replan_us"],
                            cut_pairs=[(ep["cuts"], orc_ep["cuts"])],
                        )
                        per_trace_rows.append(
                            {
                                "variant": variant_name,
                                "model": m,
                                "rtt_eval_ms": r_f,
                                "fold_mode": fold.test_mode,
                                "trace_id": tr.trace_id,
                                "tuning_mode": tuning_mode,
                                "tune_rtt": tune_rtt,
                                "policy": policy_label,
                                "meta": extra_meta,
                                **st,
                            }
                        )
                        bkey = (m, r_f, tuning_mode, tune_rtt, policy_label)
                        b = pooled_bundles.setdefault(
                            bkey,
                            {
                                "lat_ms": [],
                                "oracle_lat_ms": [],
                                "hindsight_lat_ms": [],
                                "train_fixed_lat_ms": [],
                                "cuts": [],
                                "modes": [],
                                "dl_misses": [],
                                "replan_us": [],
                                "cut_pairs": [],
                            },
                        )
                        b["lat_ms"].extend(ep["lat_ms"])
                        b["oracle_lat_ms"].extend(orc_ep["lat_ms"])
                        b["hindsight_lat_ms"].extend(bf_hind_ep["lat_ms"])
                        b["train_fixed_lat_ms"].extend(bf_train_ep["lat_ms"])
                        b["cuts"].extend(ep["cuts"])
                        b["modes"].extend(ep["modes"])
                        b["dl_misses"].extend(ep["dl_misses"])
                        b["replan_us"].extend(ep["replan_us"])
                        b["cut_pairs"].append((ep["cuts"], orc_ep["cuts"]))

                    # Record reference baselines under `reference / na`.
                    _record("reference", "na", "oracle", orc_ep)
                    _record("reference", "na", "best_fixed(hindsight)", bf_hind_ep, bf_hind_cut)
                    _record("reference", "na", "best_fixed(train)", bf_train_ep, bf_train_cut)
                    _record("reference", "na", "fix:all_local", fixed_eps["all_local"])
                    _record("reference", "na", "fix:input", fixed_eps["input"])

                    # Record no-probe & Vanilla-ANS static ablations.
                    if teammate_fams:
                        np_pol = make_teammate_adapter(
                            "last", probe_every=0, rtt_ms=r_f, name="last+probe0", deadline_ratio=deadline_ratio
                        )
                        _record("reference", "na", "last+probe0", _run_cached(("last_p0",), np_pol))
                    if run_p2:
                        base_p2 = ANSConfig.from_json(REPO_ROOT / "configs" / "ans_v2_default.json")
                        base_p2.decision.deadline_ratio = deadline_ratio
                        van_pol = make_vanilla_ans_policy(base_p2, name="vanilla_ans")
                        _record("reference", "na", "vanilla_ans", _run_cached(("vanilla_ans",), van_pol))

                    # 3b. Evaluate P1 across all 4 tuning scopes (M1..M4, including full Cross-RTT!).
                    for (tmode, mkey, rkey), (cfg, _) in p1_winners.items():
                        if mkey not in (m, "shared"):
                            continue
                        run_cfg = copy.deepcopy(cfg)
                        run_cfg.estimator.bocpd_backend = eval_bocpd_backend
                        ep = _run_cached(("p1", _p1_sig(run_cfg)), AdaptivePolicy(run_cfg, name="adaptive_p1"))
                        _record(tmode, rkey, "adaptive_p1", ep, _format_p1_params(run_cfg))

                    # 3c. Evaluate P2 across all 4 tuning scopes (M1..M4, including full Cross-RTT!).
                    for (tmode, mkey, rkey), (cfg, _) in p2_winners.items():
                        if mkey not in (m, "shared"):
                            continue
                        run_cfg = copy.deepcopy(cfg)
                        run_cfg.drift.bocpd_backend = eval_bocpd_backend
                        ep = _run_cached(
                            ("p2", _p2_sig(run_cfg)), NonStationaryANSPolicy(run_cfg, name="ans_ns")
                        )
                        _record(tmode, rkey, "ans_ns", ep, _format_p2_params(run_cfg))

                    # 3d. Evaluate all teammate policies across M1 (`pooled_rtt`) and M2 (`per_rtt`, Cross-RTT).
                    for (fam, tmode, mkey, rkey), info in tm_winners.items():
                        if mkey != m:
                            continue
                        params = info["params"]
                        pe = int(info["probe_every"])
                        extra: dict[str, Any] = {}
                        if fam in ("exp_lat", "exp_lat_cvar"):
                            extra["model_state"] = tm_fitted[
                                (fam, int(params["n_bins"]), float(params["tail_weight"]))
                            ]
                        ckey = (fam, tuple(sorted(params.items())), pe)
                        pol = make_teammate_adapter(
                            fam,
                            probe_every=pe,
                            rtt_ms=r_f,
                            name=fam,
                            deadline_ratio=deadline_ratio,
                            **params,
                            **extra,
                        )
                        ep = _run_cached(ckey, pol)
                        _record(tmode, rkey, fam, ep, f"{params} probe={pe}")

        print(f"  [Fold test={fold.test_mode:<7}] Complete in {time.perf_counter() - t_fold:.1f}s")

    # -----------------------------------------------------------------------
    # Build Summary Tables (Pooled, Macro, Per-Mode, Cross-RTT)
    # -----------------------------------------------------------------------
    pooled_rows: list[dict[str, Any]] = []
    for (m, r_f, tmode, rkey, pol), b in sorted(pooled_bundles.items()):
        st = summarize_step_bundle(
            lat_ms=b["lat_ms"],
            oracle_lat_ms=b["oracle_lat_ms"],
            hindsight_lat_ms=b["hindsight_lat_ms"],
            train_fixed_lat_ms=b["train_fixed_lat_ms"],
            cuts=b["cuts"],
            modes=b["modes"],
            dl_misses=b["dl_misses"],
            replan_us=b["replan_us"],
            cut_pairs=b["cut_pairs"],
        )
        pooled_rows.append(
            {
                "variant": variant_name,
                "model": m,
                "rtt_eval_ms": r_f,
                "tuning_mode": tmode,
                "tune_rtt": rkey,
                "policy": pol,
                **st,
            }
        )

    def _macro_aggregate(
        rows: Sequence[dict[str, Any]],
        group_keys: Sequence[str],
    ) -> list[dict[str, Any]]:
        buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for row in rows:
            k = tuple(row[g] for g in group_keys)
            buckets.setdefault(k, []).append(row)
        out: list[dict[str, Any]] = []
        for k, grp in sorted(buckets.items()):
            n = len(grp)
            wins_h = sum(1 for x in grp if float(x["gain_vs_hindsight_pct"]) > 0.0)
            wins_t = sum(1 for x in grp if float(x["gain_vs_train_pct"]) > 0.0)
            rec = {g: v for g, v in zip(group_keys, k)}
            rec.update(
                {
                    "n_traces": n,
                    "mean_ms": round(sum(float(x["mean_ms"]) for x in grp) / n, 3),
                    "p50_ms": round(sum(float(x["p50_ms"]) for x in grp) / n, 3),
                    "p95_ms": round(sum(float(x["p95_ms"]) for x in grp) / n, 3),
                    "p99_ms": round(sum(float(x["p99_ms"]) for x in grp) / n, 3),
                    "dyn_regret_ms": round(sum(float(x["dyn_regret_ms"]) for x in grp) / n, 3),
                    "dyn_regret_pct": round(sum(float(x["dyn_regret_pct"]) for x in grp) / n, 2),
                    "gain_vs_hindsight_pct": round(
                        sum(float(x["gain_vs_hindsight_pct"]) for x in grp) / n, 2
                    ),
                    "wins_vs_hindsight": f"{wins_h}/{n}",
                    "gain_vs_train_pct": round(
                        sum(float(x["gain_vs_train_pct"]) for x in grp) / n, 2
                    ),
                    "wins_vs_train": f"{wins_t}/{n}",
                    "deadline_miss_pct": round(
                        sum(float(x["deadline_miss_pct"]) for x in grp) / n, 2
                    ),
                    "switch_per_100": round(sum(float(x["switch_per_100"]) for x in grp) / n, 2),
                    "dec_switch_per_100": round(
                        sum(float(x["dec_switch_per_100"]) for x in grp) / n, 2
                    ),
                    "probes_total": sum(int(x["probes"]) for x in grp),
                    "oracle_det_pct": round(sum(float(x["oracle_det_pct"]) for x in grp) / n, 1),
                    "replan_mean_us": round(sum(float(x["replan_mean_us"]) for x in grp) / n, 2),
                    "replan_p99_us": round(max(float(x["replan_p99_us"]) for x in grp), 2),
                }
            )
            out.append(rec)
        return out

    macro_rows = _macro_aggregate(
        per_trace_rows, ["variant", "model", "rtt_eval_ms", "tuning_mode", "tune_rtt", "policy"]
    )
    by_mode_rows = _macro_aggregate(
        per_trace_rows,
        ["variant", "model", "rtt_eval_ms", "fold_mode", "tuning_mode", "tune_rtt", "policy"],
    )

    # Cross-RTT matrix CSV (pivoted cleanly for pooled_rtt vs tune@r_train across eval@r_eval).
    cross_rtt_rows = [
        r
        for r in pooled_rows
        if r["tuning_mode"] != "reference"
    ]

    _write_csv(out_dir / "tuned_winners.csv", winner_rows)
    _write_csv(out_dir / "per_trace.csv", per_trace_rows)
    _write_csv(out_dir / "summary_pooled.csv", pooled_rows)
    _write_csv(out_dir / "summary_macro.csv", macro_rows)
    _write_csv(out_dir / "summary_by_mode.csv", by_mode_rows)
    _write_csv(out_dir / "cross_rtt_matrix.csv", cross_rtt_rows)

    write_variant_markdown_report(
        out_dir / "UNIFIED_LOMO_REPORT.md",
        variant_name=variant_name,
        row0_mode=row0_mode,
        enable_timeouts=enable_timeouts,
        models=models,
        rtts=rtts,
        ds=ds,
        ts=ts,
        pooled_rows=pooled_rows,
        macro_rows=macro_rows,
        by_mode_rows=by_mode_rows,
    )

    print(
        f"\n[VARIANT {variant_name}] Done in {time.perf_counter() - t_var:.1f}s -> {out_dir}"
    )
    return pooled_rows, macro_rows


# ---------------------------------------------------------------------------
# Markdown Report Generators
# ---------------------------------------------------------------------------

def write_variant_markdown_report(
    out_md: Path,
    variant_name: str,
    row0_mode: str,
    enable_timeouts: bool,
    models: Sequence[str],
    rtts: Sequence[float],
    ds: float,
    ts: float,
    pooled_rows: Sequence[dict[str, Any]],
    macro_rows: Sequence[dict[str, Any]],
    by_mode_rows: Sequence[dict[str, Any]],
) -> None:
    """Write a complete self-contained Markdown report for one `(row0, timeout)` variant."""
    macro_idx = {
        (r["model"], float(r["rtt_eval_ms"]), r["tuning_mode"], r["tune_rtt"], r["policy"]): r
        for r in macro_rows
    }
    policy_order = [
        "oracle",
        "best_fixed(hindsight)",
        "best_fixed(train)",
        "adaptive_p1",
        "ans_ns",
        "exp_lat",
        "exp_lat_cvar",
        "last",
        "ema",
        "hm",
        "robust_hm",
        "vanilla_ans",
        "last+probe0",
    ]

    lines: list[str] = [
        f"# UNIFIED 6-FOLD LOMO REPORT — `{variant_name}`",
        "",
        f"**Generated:** `{datetime.datetime.now().isoformat(timespec='seconds')}` | **Git:** `{_git_short_hash()}`  ",
        f"**Setup:** Belgian 4G/LTE 40 traces (`{row0_mode}`) · ROSE Q2 profiles · `{ds:g}x/{ts:g}x` · `hard_timeout={enable_timeouts}` · `RTT={list(rtts)} ms`",
        "",
        "---",
        "",
        "## 1. Head-to-Head Comparison (`M1: per_model + pooled_rtt`, All Policies on Same ROSE Profile)",
        "",
    ]

    for m in models:
        lines.append(f"### Model: `{m}`")
        lines.append("")
        for r in rtts:
            r_f = float(r)
            lines.append(f"#### RTT = `{r_f:g} ms`")
            lines.append("")
            lines.append(
                "| Policy | Pooled Mean (ms) | p95 / p99 (ms) | Dyn Regret | Gain vs BF(train) | Gain vs BF(hind) | Wins (vs hind) | Miss% | Sw/100 | Det% (Delay) | Replan p99 (us) |"
            )
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
            sub = [
                x
                for x in pooled_rows
                if x["model"] == m
                and float(x["rtt_eval_ms"]) == r_f
                and x["tuning_mode"] in ("reference", "per_model__pooled_rtt")
            ]
            by_pol = {x["policy"]: x for x in sub}
            for pname in policy_order:
                if pname not in by_pol:
                    continue
                x = by_pol[pname]
                mc = macro_idx.get((m, r_f, x["tuning_mode"], x["tune_rtt"], pname), {})
                wins_h = mc.get("wins_vs_hindsight", "-")
                d_med = "-" if float(x["oracle_delay_median"]) < 0 else f"{float(x['oracle_delay_median']):g}"
                lines.append(
                    f"| `{pname}` | **{x['mean_ms']:.2f}** | {x['p95_ms']:.1f} / {x['p99_ms']:.1f} | "
                    f"{x['dyn_regret_ms']:+.1f} ({x['dyn_regret_pct']:+.1f}%) | "
                    f"{x['gain_vs_train_pct']:+.2f}% | {x['gain_vs_hindsight_pct']:+.2f}% | "
                    f"{wins_h} | {x['deadline_miss_pct']:.2f}% | {x['switch_per_100']:.2f} | "
                    f"{x['oracle_det_pct']:.1f}% ({d_med}) | {x['replan_p99_us']:.1f} |"
                )
            lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 2. Tuning Scope Comparison (`M1` vs `M2` vs `M3` vs `M4` — Model Scope x RTT Scope)",
            "",
        ]
    )
    for m in models:
        lines.append(f"### Model: `{m}` — Cross-RTT Matrix (Pooled Mean ms / Dyn Regret %)")
        lines.append("")
        header = "| Policy | Tuning Mode | Tune RTT | " + " | ".join(f"Eval RTT={r:g}ms" for r in rtts) + " |"
        sep = "| :--- | :--- | :---: | " + " | ".join(":---:" for _ in rtts) + " |"
        lines.extend([header, sep])

        combos = sorted(
            {
                (x["policy"], x["tuning_mode"], x["tune_rtt"])
                for x in pooled_rows
                if x["model"] == m and x["tuning_mode"] != "reference"
            },
            key=lambda t: (
                policy_order.index(t[0]) if t[0] in policy_order else 99,
                t[1],
                t[2],
            ),
        )
        p_lookup = {
            (x["policy"], x["tuning_mode"], x["tune_rtt"], float(x["rtt_eval_ms"])): x
            for x in pooled_rows
            if x["model"] == m
        }
        for pol, tmode, rkey in combos:
            cells = []
            for r in rtts:
                x = p_lookup.get((pol, tmode, rkey, float(r)))
                if x is None:
                    cells.append("-")
                else:
                    cells.append(f"{x['mean_ms']:.2f} ({x['dyn_regret_pct']:+.1f}%, sw={x['switch_per_100']:.1f})")
            lines.append(f"| `{pol}` | `{tmode}` | `{rkey}` | " + " | ".join(cells) + " |")
        lines.append("")

    # Section 3: Per-Mobility-Mode Breakdown at RTT=20ms (or first available RTT).
    ref_rtt = 20.0 if 20.0 in [float(r) for r in rtts] else float(rtts[0])
    lines.extend(
        [
            "---",
            "",
            f"## 3. Per-Mobility-Mode Breakdown (`RTT = {ref_rtt:g} ms`, `M1: per_model + pooled_rtt`)",
            "",
        ]
    )
    for m in models:
        lines.append(f"### Model: `{m}`")
        lines.append("")
        lines.append(
            "| Mode (`N`) | Oracle | BF(train) | BF(hind) | `adaptive_p1` (Gain/Sw) | `ans_ns` (Gain/Sw) | `exp_lat` (Gain/Sw) | `last` (Gain/Sw) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        modes_present = sorted({r["fold_mode"] for r in by_mode_rows if r["model"] == m})
        bm_idx = {
            (r["fold_mode"], r["policy"]): r
            for r in by_mode_rows
            if r["model"] == m
            and float(r["rtt_eval_ms"]) == ref_rtt
            and r["tuning_mode"] in ("reference", "per_model__pooled_rtt")
        }
        for fm in modes_present:
            orc = bm_idx.get((fm, "oracle"))
            if orc is None:
                continue
            bft = bm_idx.get((fm, "best_fixed(train)"))
            bfh = bm_idx.get((fm, "best_fixed(hindsight)"))

            def _fmt(pol_name: str) -> str:
                r_ = bm_idx.get((fm, pol_name))
                if r_ is None:
                    return "-"
                return f"{r_['mean_ms']:.1f} ({r_['gain_vs_hindsight_pct']:+.1f}% / sw={r_['switch_per_100']:.1f})"

            lines.append(
                f"| `{fm}` ({orc['n_traces']}) | {orc['mean_ms']:.1f} | "
                f"{bft['mean_ms']:.1f} | {bfh['mean_ms']:.1f} | "
                f"{_fmt('adaptive_p1')} | {_fmt('ans_ns')} | {_fmt('exp_lat')} | {_fmt('last')} |"
            )
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def write_cross_variant_summary(
    out_md: Path,
    all_pooled: Sequence[dict[str, Any]],
    models: Sequence[str],
    rtts: Sequence[float],
) -> None:
    """Write top-level comparison across all executed `(row0, hard_timeout)` variants."""
    ref_rtt = 20.0 if 20.0 in [float(r) for r in rtts] else float(rtts[0])
    variants = sorted({r["variant"] for r in all_pooled})
    lines: list[str] = [
        "# CROSS-VARIANT SUMMARY — UNIFIED 6-FOLD LOMO BENCHMARK",
        "",
        f"**Generated:** `{datetime.datetime.now().isoformat(timespec='seconds')}` | **Git:** `{_git_short_hash()}`  ",
        f"**Variants:** `{variants}` | **Reference RTT shown below:** `{ref_rtt:g} ms` (`M1: per_model + pooled_rtt`)",
        "",
    ]
    for m in models:
        lines.append(f"## Model: `{m}` (`RTT = {ref_rtt:g} ms`)")
        lines.append("")
        lines.append(
            "| Variant | Policy | Pooled Mean (ms) | p99 (ms) | Dyn Regret% | Gain vs BF(train) | Gain vs BF(hind) | Miss% | Sw/100 | Replan p99 (us) |"
        )
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        policy_order = [
            "oracle",
            "best_fixed(hindsight)",
            "best_fixed(train)",
            "adaptive_p1",
            "ans_ns",
            "exp_lat",
            "exp_lat_cvar",
            "last",
            "ema",
            "hm",
            "robust_hm",
            "vanilla_ans",
            "last+probe0",
        ]
        order_map = {p: i for i, p in enumerate(policy_order)}
        for var in variants:
            sub = [
                r
                for r in all_pooled
                if r["variant"] == var
                and r["model"] == m
                and float(r["rtt_eval_ms"]) == ref_rtt
                and r["tuning_mode"] in ("reference", "per_model__pooled_rtt")
                and r["policy"] in order_map
            ]
            sub.sort(key=lambda r: order_map[r["policy"]])
            for r in sub:
                lines.append(
                    f"| `{var}` | `{r['policy']}` | {r['mean_ms']:.2f} | {r['p99_ms']:.1f} | "
                    f"{r['dyn_regret_pct']:+.2f}% | {r['gain_vs_train_pct']:+.2f}% | "
                    f"{r['gain_vs_hindsight_pct']:+.2f}% | {r['deadline_miss_pct']:.2f}% | "
                    f"{r['switch_per_100']:.2f} | {r['replan_p99_us']:.1f} |"
                )
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _parse_bool_list(spec: str) -> list[bool]:
    out: list[bool] = []
    for tok in spec.split(","):
        t = tok.strip().lower()
        if not t:
            continue
        if t in ("true", "1", "on", "yes"):
            out.append(True)
        elif t in ("false", "0", "off", "no"):
            out.append(False)
        else:
            raise ValueError(f"Invalid boolean token '{tok}'.")
    return out


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row0-modes", default="no_row0,keep_row0", help="Comma-separated from {no_row0,keep_row0}.")
    ap.add_argument("--timeout-modes", default="true,false", help="Comma-separated booleans from {true,false}.")
    ap.add_argument("--models", default="resnet18,mobilenet_v3_large", help="Comma-separated model names.")
    ap.add_argument("--rtts", default="5,20,50", help="Comma-separated RTT values in ms.")
    ap.add_argument("--folds", default="", help="Optional comma-separated subset of modes (default: all 6).")
    ap.add_argument(
        "--families",
        default="all",
        help="Policy families to run: 'all' or comma-separated subset of {p1,p2,last,ema,hm,robust_hm,exp_lat,exp_lat_cvar}.",
    )
    ap.add_argument("--device-slowdown", type=float, default=25.0)
    ap.add_argument("--tail-speedup", type=float, default=40.0)
    ap.add_argument("--deadline-ratio", type=float, default=1.0)
    ap.add_argument("--profile-dir", type=Path, default=REPO_ROOT / "results" / "profiles")
    ap.add_argument("--tune-bocpd-backend", choices=["auto", "library", "numpy"], default="numpy")
    ap.add_argument("--eval-bocpd-backend", choices=["auto", "library", "numpy"], default="auto")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--fast-grid", action="store_true", help="Reduced grid for quick local verification.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "unified_lomo_ds25_ts40",
        help="Root output directory; each variant writes to `<out-dir>/<variant>/`.",
    )
    args = ap.parse_args()

    row0_modes = [x.strip().lower() for x in args.row0_modes.split(",") if x.strip()]
    timeout_modes = _parse_bool_list(args.timeout_modes)
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    rtts = [float(x) for x in args.rtts.split(",") if x.strip()]
    folds_filter = [x.strip().lower() for x in args.folds.split(",") if x.strip()] or None

    if args.families.strip().lower() == "all":
        families = set(OUR_FAMILIES) | set(TEAMMATE_FAMILY_NAMES)
    else:
        families = {x.strip().lower() for x in args.families.split(",") if x.strip()}
        valid = set(OUR_FAMILIES) | set(TEAMMATE_FAMILY_NAMES)
        unknown = families - valid
        if unknown:
            raise ValueError(f"Unknown families: {unknown}. Valid: {sorted(valid)}")

    profile_paths: dict[str, str] = {}
    for m in models:
        p = args.profile_dir / f"{m}_nchw_profile.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing ROSE Q2 profile JSON: {p}")
        profile_paths[m] = str(p)

    t_all = time.perf_counter()
    all_pooled: list[dict[str, Any]] = []
    for r0 in row0_modes:
        for tmo in timeout_modes:
            vname = f"{r0}__tmo_{'on' if tmo else 'off'}"
            pooled_v, _ = run_variant(
                variant_name=vname,
                row0_mode=r0,
                enable_timeouts=tmo,
                folds_filter=folds_filter,
                models=models,
                rtts=rtts,
                families=families,
                profile_paths=profile_paths,
                ds=args.device_slowdown,
                ts=args.tail_speedup,
                deadline_ratio=args.deadline_ratio,
                tune_bocpd_backend=args.tune_bocpd_backend,
                eval_bocpd_backend=args.eval_bocpd_backend,
                workers=args.workers,
                fast_grid=args.fast_grid,
                out_dir=args.out_dir / vname,
            )
            all_pooled.extend(pooled_v)

    write_cross_variant_summary(
        args.out_dir / "CROSS_VARIANT_SUMMARY.md", all_pooled, models=models, rtts=rtts
    )
    print("\n" + "=" * 92)
    print(f"UNIFIED 6-FOLD LOMO BENCHMARK COMPLETE in {time.perf_counter() - t_all:.1f}s!")
    print(f"  Root output -> {args.out_dir}")
    print(f"  Summary     -> {args.out_dir / 'CROSS_VARIANT_SUMMARY.md'}")
    print("=" * 92)


if __name__ == "__main__":
    main()
