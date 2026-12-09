"""Backend runner service powering the offline Split-Inference Workshop UI.

Features:
  * Discovers all 40 Belgian 4G/LTE traces in `data/traces/` plus accepts custom CSV uploads.
  * Loads frozen monotonic profiles from `profiles/{nchw,nhwc}/`.
  * Uses frozen `model_states.json` from `results/main_lomo7030_<layout>/` when available
    (selecting a fold where the chosen trace is held out as test -> zero test leakage),
    or fits strictly on the remaining non-test traces on the fly if results are not present yet.
  * Executes all policies (`oracle`, `best_fixed(train)`, `best_fixed(hindsight)`, `exp_lat`,
    `exp_lat_cvar`, `exp_tmo`) and returns step-level breakdowns, KPI scorecards, cut-point
    selection counts/shares, Latency CDF points, and exact Q1 regime boundaries.
"""
from __future__ import annotations

import csv
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import summarize_group  # noqa: E402
from src.evaluation.run_q1_regimes import solve_regimes  # noqa: E402
from src.policies.cost_model import (  # noqa: E402
    ALL_LOCAL,
    Scenario,
    TraceData,
    load_belgian_traces,
    load_profile,
)
from src.policies.cuong_policies import (  # noqa: E402
    ExpectedLatencyPolicy,
    FixedPolicy,
    OraclePolicy,
    TimeoutAwareExpectedLatencyPolicy,
    make_cuong_policy,
)

# Simple in-memory caches so repeated UI clicks execute in < 20 ms
_FROZEN_MODEL_CACHE: dict[tuple[str, str], dict[str, Any] | None] = {}
_ONTHEFLY_FIT_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def parse_custom_csv(csv_text: str, name: str = "custom_trace.csv", drop_row0: bool = True) -> TraceData:
    """Parse an uploaded or pasted CSV string into a TraceData object."""
    bws: list[float] = []
    rtts: list[float] = []
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if reader.fieldnames is None or "bw_mbps" not in reader.fieldnames:
        raise ValueError("Custom CSV must contain a 'bw_mbps' header column.")
    has_rtt = "rtt_ms" in reader.fieldnames
    for row in reader:
        if not row or not row.get("bw_mbps"):
            continue
        bws.append(float(row["bw_mbps"]))
        if has_rtt and row.get("rtt_ms"):
            rtts.append(float(row["rtt_ms"]))
    if drop_row0 and len(bws) > 1:
        bws = bws[1:]
        if has_rtt:
            rtts = rtts[1:]
    if not bws:
        raise ValueError("Custom CSV contains no valid bandwidth rows.")
    return TraceData(name=name, mode="custom", bws=bws, rtts=rtts if has_rtt and len(rtts) == len(bws) else None)


def list_catalog() -> dict[str, Any]:
    """Return available models, layouts, traces, and saved result bundles."""
    traces = load_belgian_traces(ROOT / "data" / "traces", drop_row0=True)
    trace_items = []
    for name, tr in traces.items():
        bws_sorted = sorted(tr.bws)
        med = bws_sorted[len(bws_sorted) // 2]
        trace_items.append(
            {
                "name": name,
                "mode": tr.mode,
                "steps": len(tr.bws),
                "bw_min": round(bws_sorted[0], 2),
                "bw_med": round(med, 2),
                "bw_max": round(bws_sorted[-1], 2),
            }
        )

    layouts = []
    for lay in ("nchw", "nhwc"):
        if (ROOT / "profiles" / lay / "mobilenet_v3_large.json").exists():
            layouts.append(lay)

    saved_results = {}
    for lay in ("nchw", "nhwc"):
        p = ROOT / "results" / f"main_lomo7030_{lay}" / "summary_overall.csv"
        saved_results[lay] = p.exists()

    return {
        "models": ["mobilenet_v3_large", "resnet18"],
        "layouts": layouts,
        "traces": trace_items,
        "saved_results": saved_results,
    }


def _load_frozen_states(layout: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Load saved `model_states.json` and `tuned.json` if official main results exist."""
    key = ("states", layout)
    if key not in _FROZEN_MODEL_CACHE:
        base = ROOT / "results" / f"main_lomo7030_{layout}"
        sp = base / "model_states.json"
        tp = base / "tuned.json"
        if sp.exists() and tp.exists():
            _FROZEN_MODEL_CACHE[key] = json.loads(sp.read_text(encoding="utf-8"))
            _FROZEN_MODEL_CACHE[("tuned", layout)] = json.loads(tp.read_text(encoding="utf-8"))
        else:
            return None, None
    return _FROZEN_MODEL_CACHE[key], _FROZEN_MODEL_CACHE.get(("tuned", layout))


def _resolve_states_for_trace(
    model: str,
    layout: str,
    trace: TraceData,
    drop_row0: bool,
    exp_tmo_w: float,
    sc: Scenario,
) -> tuple[dict[str, dict[str, Any]], str, str]:
    """Return `(policy_states_map, best_fixed_train_cut, source_label)` with zero test leakage."""
    states_doc, tuned_doc = _load_frozen_states(layout)
    is_default_sc = (
        abs(sc.ds - 25.0) < 1e-9
        and abs(sc.ts - 40.0) < 1e-9
        and sc.timeout_on
        and sc.timeout_local_finish
    )
    if (
        states_doc is not None
        and tuned_doc is not None
        and model in states_doc
        and abs(exp_tmo_w - 0.05) < 1e-9
        and drop_row0
        and is_default_sc
    ):
        # Prefer a fold where this exact trace was held out in test (unseen_mode preferred)
        chosen_fold = None
        for fold_name, finfo in tuned_doc[model].items():
            if trace.name in finfo.get("test_parts", {}).get("unseen_mode", []):
                chosen_fold = fold_name
                break
        if chosen_fold is None:
            for fold_name, finfo in tuned_doc[model].items():
                if trace.name in finfo.get("test_traces", []):
                    chosen_fold = fold_name
                    break
        if chosen_fold is None:
            chosen_fold = next(iter(states_doc[model]))

        f_entry = states_doc[model][chosen_fold]
        bf_map = f_entry.get("best_fixed_train", {})
        # Closest RTT key
        r_key = str(float(sc.rtt_ms))
        if r_key not in bf_map and bf_map:
            r_key = min(bf_map.keys(), key=lambda k: abs(float(k) - sc.rtt_ms))
        bf_cut = bf_map.get(r_key, "features2_4" if model == "mobilenet_v3_large" else ALL_LOCAL)
        return f_entry["policies"], bf_cut, f"frozen:{chosen_fold}"

    # On-the-fly leak-free fit on all Belgian traces excluding the selected trace (and its mode if Belgian)
    cache_key = (
        model,
        layout,
        trace.mode if trace.mode != "custom" else trace.name,
        round(exp_tmo_w, 4),
        drop_row0,
        round(sc.ds, 2),
        round(sc.ts, 2),
        round(sc.rtt_ms, 2),
        sc.timeout_on,
        sc.timeout_local_finish,
    )
    if cache_key not in _ONTHEFLY_FIT_CACHE:
        all_traces = load_belgian_traces(ROOT / "data" / "traces", drop_row0=drop_row0)
        if trace.mode not in ("custom", "bicycle"):
            train_map = {k: v for k, v in all_traces.items() if v.mode != trace.mode}
        else:
            train_map = {k: v for k, v in all_traces.items() if k != trace.name}
        train_bws = {k: v.bws for k, v in train_map.items()}

        st_lat = ExpectedLatencyPolicy.fit_state(train_bws, n_bins=20, tail_weight=0.0)
        st_lat["probe_every"] = 1
        st_cvar = ExpectedLatencyPolicy.fit_state(train_bws, n_bins=15, tail_weight=0.10)
        st_cvar["probe_every"] = 1
        st_tmo = TimeoutAwareExpectedLatencyPolicy.fit_state(train_bws, n_bins=20)
        st_tmo["probe_every"] = 1
        st_tmo["tail_weight"] = exp_tmo_w

        # Causal best_fixed(train) on these training traces at current scenario
        totals: dict[str, float] = {}
        for sp in sc.splits:
            tot = 0.0
            for tr in train_map.values():
                for bw in tr.bws:
                    tot += sc.realized_parts(sp, bw)["total"]
            totals[sp] = tot
        bf_cut = min(totals, key=totals.get)  # type: ignore[arg-type]
        _ONTHEFLY_FIT_CACHE[cache_key] = {
            "policies": {"exp_lat": st_lat, "exp_lat_cvar": st_cvar, "exp_tmo": st_tmo},
            "bf_cut": bf_cut,
            "train_count": len(train_map),
        }

    cached = _ONTHEFLY_FIT_CACHE[cache_key]
    return cached["policies"], cached["bf_cut"], f"live_fit({cached['train_count']} train traces)"


def _run_detailed(policy: Any, sc: Scenario, trace: TraceData, switch_cost_ms: float) -> dict[str, Any]:
    """Run one policy and collect full per-step telemetry for interactive playback."""
    policy.reset(sc)
    steps: list[dict[str, Any]] = []
    lat: list[float] = []
    cuts: list[str] = []
    dns: list[int] = []
    timeouts: list[bool] = []
    prev: str | None = None
    prev_probes = 0

    for i, bw in enumerate(trace.bws):
        rtt_i = trace.rtts[i] if trace.rtts is not None else sc.rtt_ms
        t0 = time.perf_counter_ns()
        cut = policy.decide(bw, rtt_ms=rtt_i)
        dt_ns = time.perf_counter_ns() - t0
        cur_probes = int(getattr(policy, "probes", 0))
        is_probe = cur_probes > prev_probes
        prev_probes = cur_probes

        parts = sc.realized_parts(cut, bw, rtt_ms=rtt_i)
        sw = switch_cost_ms if (prev is not None and cut != prev) else 0.0
        total_ms = parts["total"] + sw

        lat.append(total_ms)
        cuts.append(cut)
        dns.append(dt_ns)
        timeouts.append(bool(parts["timed_out"]))
        prev = cut
        policy.observe(cut, parts["obs_bw"], timed_out=bool(parts["timed_out"]))

        steps.append(
            {
                "t": i,
                "bw": round(bw, 3),
                "rtt": round(rtt_i, 2),
                "cut": cut,
                "lat": round(total_ms, 2),
                "dev": round(parts["dev"], 2),
                "ser": round(parts["ser"], 2),
                "transfer": round(parts["transfer"], 2),
                "rtt_part": round(parts["rtt"], 2),
                "deser": round(parts["deser"], 2),
                "remote": round(parts["remote"], 2),
                "local_finish": round(parts["local_finish"], 2),
                "sw_cost": round(sw, 2),
                "timed_out": bool(parts["timed_out"]),
                "is_probe": is_probe,
            }
        )

    return {
        "steps": steps,
        "lat": lat,
        "cuts": cuts,
        "decide_ns": dns,
        "probes": int(getattr(policy, "probes", 0)),
        "timeouts": timeouts,
    }


def _build_cdf(lat: list[float], n_pts: int = 80) -> list[list[float]]:
    s = sorted(lat)
    n = len(s)
    if n == 0:
        return []
    pts = []
    for k in range(n_pts):
        q = k / (n_pts - 1)
        idx = min(n - 1, int(round(q * (n - 1))))
        pts.append([round(s[idx], 2), round(q * 100.0, 2)])
    return pts


def run_ui_experiment(payload: dict[str, Any]) -> dict[str, Any]:
    """Run all policies on a chosen (or uploaded) trace and return JSON for the UI."""
    model = str(payload.get("model", "mobilenet_v3_large"))
    layout = str(payload.get("layout", "nchw")).lower()
    rtt_ms = float(payload.get("rtt_ms", 20.0))
    ds = float(payload.get("ds", 25.0))
    ts = float(payload.get("ts", 40.0))
    timeout_on = bool(payload.get("timeout_on", True))
    timeout_local_finish = bool(payload.get("timeout_local_finish", True)) if timeout_on else False
    switch_cost_ms = float(payload.get("switch_cost_ms", 0.0))
    drop_row0 = bool(payload.get("drop_row0", True))
    exp_tmo_w = float(payload.get("exp_tmo_w", 0.05))
    custom_csv = payload.get("custom_csv")

    prof_doc = load_profile(ROOT / "profiles", layout, model)
    profile = prof_doc["splits"]
    split_order = list(profile.keys())

    if custom_csv:
        trace = parse_custom_csv(str(custom_csv), name=str(payload.get("custom_name", "custom.csv")), drop_row0=drop_row0)
    else:
        trace_name = str(payload.get("trace_name", "report_car_0008.csv"))
        traces = load_belgian_traces(ROOT / "data" / "traces", drop_row0=drop_row0)
        if trace_name not in traces:
            raise ValueError(f"Trace '{trace_name}' not found.")
        trace = traces[trace_name]

    sc = Scenario(
        profile=profile,
        rtt_ms=rtt_ms,
        device_slowdown=ds,
        tail_speedup=ts,
        timeout_on=timeout_on,
        timeout_local_finish=timeout_local_finish,
    )

    pol_states, bf_train_cut, state_source = _resolve_states_for_trace(
        model=model,
        layout=layout,
        trace=trace,
        drop_row0=drop_row0,
        exp_tmo_w=exp_tmo_w,
        sc=sc,
    )

    # Run references
    orc = _run_detailed(OraclePolicy(), sc, trace, switch_cost_ms=switch_cost_ms)
    fixed_runs = {sp: _run_detailed(FixedPolicy(sp), sc, trace, switch_cost_ms=0.0) for sp in split_order}
    bf_hind_cut = min(fixed_runs, key=lambda c: sum(fixed_runs[c]["lat"]))
    bf_train_run = fixed_runs[bf_train_cut]
    bf_hind_run = fixed_runs[bf_hind_cut]

    runs: dict[str, dict[str, Any]] = {
        "oracle": orc,
        "best_fixed(train)": bf_train_run,
        "best_fixed(hindsight)": bf_hind_run,
    }

    for spec in ("exp_lat", "exp_lat_cvar", "exp_tmo"):
        st = pol_states[spec]
        n_bins = int(st.get("n_bins", 20))
        probe_every = int(st.get("probe_every", 1))
        actual_spec = f"exp_tmo:{exp_tmo_w:g}" if spec == "exp_tmo" else spec
        pol = make_cuong_policy(actual_spec, n_bins=n_bins, probe_every=probe_every, model_state=st)
        runs[spec] = _run_detailed(pol, sc, trace, switch_cost_ms=switch_cost_ms)

    scorecard: dict[str, Any] = {}
    timelines: dict[str, Any] = {}
    cdfs: dict[str, Any] = {}

    for pname, rdata in runs.items():
        st_sum = summarize_group(
            lat=rdata["lat"],
            oracle_lat=orc["lat"],
            bf_train_lat=bf_train_run["lat"],
            bf_hind_lat=bf_hind_run["lat"],
            cuts=rdata["cuts"],
            oracle_cuts_pairs=[(rdata["cuts"], orc["cuts"])],
            decide_ns=rdata["decide_ns"],
            probes=rdata["probes"],
            timeouts=rdata["timeouts"],
            t_local_ms=sc.all_local_ms,
            split_order=split_order,
        )
        scorecard[pname] = st_sum
        timelines[pname] = rdata["steps"]
        cdfs[pname] = _build_cdf(rdata["lat"])

    sc_notmo = Scenario(profile, rtt_ms=rtt_ms, device_slowdown=ds, tail_speedup=ts, timeout_on=False)
    regimes = solve_regimes(sc_notmo)

    return {
        "meta": {
            "model": model,
            "layout": layout,
            "trace_name": trace.name,
            "trace_mode": trace.mode,
            "steps": len(trace.bws),
            "rtt_ms": rtt_ms,
            "has_rtt_column": trace.has_rtt_column,
            "ds": ds,
            "ts": ts,
            "timeout_on": timeout_on,
            "timeout_local_finish": timeout_local_finish,
            "switch_cost_ms": switch_cost_ms,
            "exp_tmo_w": exp_tmo_w,
            "all_local_ms": round(sc.all_local_ms, 2),
            "timeout_ms": round(sc.timeout_ms, 2),
            "probe_cut": sc.probe_cut,
            "best_fixed_train_cut": bf_train_cut,
            "best_fixed_hindsight_cut": bf_hind_cut,
            "state_source": state_source,
            "split_order": split_order,
            "stage_names": [s for s in split_order if s not in ("input", ALL_LOCAL)] + ["head"],
            "splits_bytes": {k: int(v["tx_bytes"]) for k, v in profile.items()},
        },
        "regimes": regimes,
        "scorecard": scorecard,
        "timelines": timelines,
        "cdfs": cdfs,
    }


def load_official_results(layout: str) -> dict[str, Any]:
    """Load saved official main results and Q1 boundaries for Tab 3."""
    base = ROOT / "results" / f"main_lomo7030_{layout}"
    overall: list[dict[str, Any]] = []
    by_fold: list[dict[str, Any]] = []

    ov_path = base / "summary_overall.csv"
    if ov_path.exists():
        with ov_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["rtt_ms"] == "pooled" and row["scope"] in ("all_folds", "unseen_mode", "seen_mode_30") or (
                    row["rtt_ms"] == "pooled" and row["scope"].startswith("mode:")
                ):
                    overall.append(row)

    bf_path = base / "summary_by_fold.csv"
    if bf_path.exists():
        with bf_path.open("r", encoding="utf-8", newline="") as f:
            by_fold = list(csv.DictReader(f))

    q1_path = ROOT / "results" / "q1_q2" / "q1_boundaries_frozen.json"
    q1 = json.loads(q1_path.read_text(encoding="utf-8")) if q1_path.exists() else {}

    return {
        "layout": layout,
        "available": ov_path.exists(),
        "overall": overall,
        "by_fold": by_fold,
        "q1": q1,
    }
