#!/usr/bin/env python3
"""Unified Extension A evaluation runner (LOMO + 70/30 and plain LOMO).

Official defaults (matching team protocol):
  * Frozen profiles: profiles/<layout>/<model>.json (default layout=nchw, models=mobilenet_v3_large,resnet18)
  * Scenario: 25x device slowdown / 40x tail speedup
  * Traces: 40 Belgian 4G/LTE traces, row 0 dropped by default (--keep-row0 to disable)
  * RTT: read per-step `rtt_ms` directly from trace CSV if present; otherwise sweep --rtts 5,20,50
  * Timeout: ON with local finish by default (max(250 ms, 2.5 * T_all_local))
  * Split: LOMO + 70/30 across 5 seeds (0..4) x 5 non-bicycle modes (bus, car, foot, train, tram)
           = 25 folds. `bicycle` (2 traces) stays 1 train / 1 test in the 70/30 seen-mode pool
           and is excluded as an unseen-mode test fold (use --include-bicycle-fold for all 6 modes).
  * Tuning: separated model, separated layout, pooled RTT, minimizing pooled mean latency (ms).
  * Policies: Cuong's family (`exp_lat`, `exp_lat_cvar`, `exp_tmo`) + references
              (`oracle`, `best_fixed(train)`, `best_fixed(hindsight)`).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import cut_distribution, summarize_group  # noqa: E402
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
    parse_policy_spec,
)

DEFAULT_MODES = ("bus", "car", "foot", "train", "tram")
ALL_MODES = ("bicycle", "bus", "car", "foot", "train", "tram")
N_BINS_GRID = (10, 15, 20, 30)
PROBE_MAX = 30

# Worker globals for ProcessPoolExecutor
_G: dict[str, Any] = {}


def _worker_init(state: dict[str, Any]) -> None:
    _G.clear()
    _G.update(state)


def run_trace(
    policy: Any,
    sc: Scenario,
    trace: TraceData,
    switch_cost_ms: float = 0.0,
) -> dict[str, Any]:
    """Execute one policy sequentially on one trace under Scenario `sc`."""
    policy.reset(sc)
    lat: list[float] = []
    cuts: list[str] = []
    dns: list[int] = []
    timeouts: list[bool] = []
    prev: str | None = None

    bws = trace.bws
    rtts = trace.rtts
    for i, bw in enumerate(bws):
        rtt_i = rtts[i] if rtts is not None else sc.rtt_ms
        t0 = time.perf_counter_ns()
        cut = policy.decide(bw, rtt_ms=rtt_i)
        dns.append(time.perf_counter_ns() - t0)
        parts = sc.realized_parts(cut, bw, rtt_ms=rtt_i)
        sw = switch_cost_ms if (prev is not None and cut != prev) else 0.0
        lat.append(parts["total"] + sw)
        cuts.append(cut)
        timeouts.append(bool(parts["timed_out"]))
        prev = cut
        policy.observe(cut, parts["obs_bw"], timed_out=bool(parts["timed_out"]))

    return {
        "lat": lat,
        "cuts": cuts,
        "decide_ns": dns,
        "probes": int(getattr(policy, "probes", 0)),
        "timeouts": timeouts,
    }


def _train_mean_ms(policy_spec: str, n_bins: int, probe_every: int) -> float:
    """Pooled training mean latency (ms) across all training traces and pooled RTTs."""
    fam, w = parse_policy_spec(policy_spec)
    st_kind = "exp_tmo" if fam == "exp_tmo" else "exp_lat"
    st = _G["states"][(st_kind, n_bins, 0.0 if st_kind == "exp_tmo" else w)]
    sw = _G["switch_cost_ms"]
    tot = 0.0
    cnt = 0
    for sc in _G["scs"].values():
        for tr in _G["train"].values():
            pol = make_cuong_policy(policy_spec, n_bins=n_bins, probe_every=probe_every, model_state=st)
            out = run_trace(pol, sc, tr, switch_cost_ms=sw)
            tot += sum(out["lat"])
            cnt += len(out["lat"])
    return tot / max(cnt, 1)


def _tune_task(payload: tuple[str, int, int]) -> tuple[tuple[int, int], float]:
    spec, n_bins, probe_every = payload
    return (n_bins, probe_every), _train_mean_ms(spec, n_bins, probe_every)


def tune_fold(
    profile: dict[str, dict[str, float]],
    train_traces: dict[str, TraceData],
    rtts: list[float],
    policy_specs: list[str],
    ds: float,
    ts: float,
    timeout_on: bool,
    timeout_local_finish: bool,
    switch_cost_ms: float,
    disable_probe: bool,
    workers: int,
) -> tuple[dict[float, Scenario], dict[tuple[str, int, float], dict[str, Any]], dict[str, dict[str, Any]], dict[float, str]]:
    """Tune all requested Cuong policies and `best_fixed(train)` strictly on `train_traces`."""
    scs = {
        r: Scenario(
            profile=profile,
            rtt_ms=r,
            device_slowdown=ds,
            tail_speedup=ts,
            timeout_on=timeout_on,
            timeout_local_finish=timeout_local_finish,
        )
        for r in rtts
    }
    train_bws = {name: tr.bws for name, tr in train_traces.items()}
    states: dict[tuple[str, int, float], dict[str, Any]] = {}
    for spec in policy_specs:
        fam, w = parse_policy_spec(spec)
        st_kind = "exp_tmo" if fam == "exp_tmo" else "exp_lat"
        for nb in N_BINS_GRID:
            key = (st_kind, nb, 0.0 if st_kind == "exp_tmo" else w)
            if key not in states:
                if st_kind == "exp_tmo":
                    states[key] = TimeoutAwareExpectedLatencyPolicy.fit_state(train_bws, n_bins=nb)
                else:
                    states[key] = ExpectedLatencyPolicy.fit_state(train_bws, n_bins=nb, tail_weight=w)

    worker_state = {
        "scs": scs,
        "train": train_traces,
        "states": states,
        "switch_cost_ms": switch_cost_ms,
    }

    tuned: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(worker_state,)) as ex:
        for spec in policy_specs:
            fam, w = parse_policy_spec(spec)
            if disable_probe:
                tasks = [(spec, nb, 0) for nb in N_BINS_GRID]
                res = dict(ex.map(_tune_task, tasks, chunksize=1))
                (best_nb, best_p), best_m = min(res.items(), key=lambda kv: kv[1])
            else:
                lo, hi = 0, PROBE_MAX
                best_nb, best_p, best_m = N_BINS_GRID[0], 0, float("inf")
                while True:
                    tasks = [(spec, nb, p) for nb in N_BINS_GRID for p in range(lo, hi + 1)]
                    res = dict(ex.map(_tune_task, tasks, chunksize=1))
                    for (nb, p), m in res.items():
                        if m < best_m:
                            best_nb, best_p, best_m = nb, p, m
                    if best_p < hi:
                        break
                    lo, hi = hi + 1, hi * 2
            tuned[spec] = {
                "family": fam,
                "n_bins": best_nb,
                "tail_weight": w,
                "probe_every": best_p,
                "train_mean_ms": round(best_m, 3),
            }

    # Causal static baseline: best_fixed(train) per RTT minimizing training mean latency.
    fixed_train: dict[float, str] = {}
    for r, sc in scs.items():
        totals: dict[str, float] = {}
        for split in sc.splits:
            tot = 0.0
            for tr in train_traces.values():
                tot += sum(run_trace(FixedPolicy(split), sc, tr, switch_cost_ms=0.0)["lat"])
            totals[split] = tot
        fixed_train[r] = min(totals, key=totals.get)  # type: ignore[arg-type]

    return scs, states, tuned, fixed_train


def build_folds(
    traces: dict[str, TraceData],
    split_mode: str,
    seeds: list[int],
    target_modes: list[str],
) -> tuple[list[str], dict[str, list[str]], dict[str, dict[str, list[str]]]]:
    """Construct fold definitions for `lomo7030` or plain `lomo`."""
    all_modes = sorted({tr.mode for tr in traces.values()})
    split_test: dict[str, list[str]] = {}
    lomo_parts: dict[str, dict[str, list[str]]] = {}

    if split_mode == "lomo":
        fold_names = list(target_modes)
        for m in fold_names:
            unseen = sorted(name for name, tr in traces.items() if tr.mode == m)
            split_test[m] = unseen
            lomo_parts[m] = {"unseen_mode": unseen, "seen_mode_30": []}
        return fold_names, split_test, lomo_parts

    # Official LOMO + 70/30 split:
    # For each seed, hold out round(0.3 * n) (at least 1) traces per mode (bicycle -> 1 train / 1 test).
    # For each target unseen mode f in target_modes:
    #   test  = all traces of mode f (unseen_mode) + held-out 30% of all other modes (seen_mode_30)
    #   train = remaining 70% of all other modes.
    fold_names = []
    for seed in seeds:
        rng = random.Random(int(seed))
        held_out: list[str] = []
        for m in all_modes:
            names = sorted(name for name, tr in traces.items() if tr.mode == m)
            rng.shuffle(names)
            k_test = max(1, round(0.3 * len(names)))
            held_out.extend(names[:k_test])
        held_out_set = set(held_out)

        for m in target_modes:
            fname = f"seed{seed}_{m}"
            unseen = sorted(name for name, tr in traces.items() if tr.mode == m)
            seen30 = sorted(name for name in held_out_set if traces[name].mode != m)
            fold_names.append(fname)
            split_test[fname] = sorted(unseen + seen30)
            lomo_parts[fname] = {"unseen_mode": unseen, "seen_mode_30": seen30}

    return fold_names, split_test, lomo_parts


def _new_bucket() -> dict[str, Any]:
    return {
        "lat": [],
        "olat": [],
        "btlat": [],
        "bhlat": [],
        "cuts": [],
        "pairs": [],
        "dns": [],
        "probes": 0,
        "timeouts": [],
    }


def _merge_bucket(dst: dict[str, Any], src: dict[str, Any]) -> None:
    dst["lat"].extend(src["lat"])
    dst["olat"].extend(src["olat"])
    dst["btlat"].extend(src["btlat"])
    dst["bhlat"].extend(src["bhlat"])
    dst["cuts"].extend(src["cuts"])
    dst["pairs"].extend(src["pairs"])
    dst["dns"].extend(src["dns"])
    dst["probes"] += src["probes"]
    dst["timeouts"].extend(src["timeouts"])


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def write_report_md(
    out_path: Path,
    cfg: dict[str, Any],
    overall_rows: list[dict[str, Any]],
    per_trace_rows: list[dict[str, Any]],
    split_orders: dict[str, list[str]],
    policy_specs: list[str],
) -> None:
    """Write a clean, human-readable Markdown report summarizing all results."""
    lines: list[str] = [
        "# Adaptive Split Inference — Evaluation Report",
        "",
        "## 1. Experiment Configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Layout | `{cfg['layout']}` |",
        f"| Models | `{', '.join(cfg['models'])}` |",
        f"| Scenario (`ds / ts`) | `{cfg['ds']:g}x / {cfg['ts']:g}x` |",
        f"| RTTs (ms) | `{cfg['rtts']}` (reads per-step `rtt_ms` from CSV when present) |",
        f"| Row 0 dropped (`no_row0`) | `{cfg['drop_row0']}` |",
        f"| Timeout / Local finish | `timeout={cfg['timeout_on']}`, `local_finish={cfg['timeout_local_finish']}` (`max(250 ms, 2.5 x T_local)`) |",
        f"| Switch cost | `{cfg['switch_cost_ms']:g} ms` |",
        f"| Probing disabled | `{cfg['disable_probe']}` |",
        f"| Split mode | `{cfg['split_mode']}` · modes `{', '.join(cfg['modes'])}` · seeds `{cfg['seeds']}` ({cfg['n_folds']} folds) |",
        f"| Policies evaluated | `{', '.join(policy_specs)}` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |",
        f"| Git commit | `{cfg['git_commit']}` |",
        "",
    ]

    for model in cfg["models"]:
        lines.append(f"---")
        lines.append(f"")
        lines.append(f"## 2. Results — `{model}` (`{cfg['layout']}`)")
        lines.append("")

        # 2.1 Overall pooled table
        all_rows = [
            r for r in overall_rows
            if r["model"] == model and r["scope"] == "all_folds" and r["rtt_ms"] == "pooled"
        ]
        lines.append("### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)")
        lines.append("")
        lines.append(
            "| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | "
            "Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in all_rows:
            lines.append(
                f"| `{r['policy']}` | {r['mean_ms']:.2f} | {r['gain_vs_bf_train_pct']:+.2f}% | "
                f"{r['p50_ms']:.1f} | {r['p95_ms']:.1f} | {r['p99_ms']:.1f} | "
                f"{r['deadline_miss_pct']:.2f}% | {r['timeout_pct']:.2f}% | "
                f"{r['switch_per_100']:.2f} | {r['probes']} | {r['detected_pct']:.1f}% | "
                f"{r['decide_us_mean']:.2f} |"
            )
        lines.append("")

        # 2.2 Unseen vs Seen-30% breakdown (for lomo7030)
        unseen_rows = {
            r["policy"]: r
            for r in overall_rows
            if r["model"] == model and r["scope"] == "unseen_mode" and r["rtt_ms"] == "pooled"
        }
        seen_rows = {
            r["policy"]: r
            for r in overall_rows
            if r["model"] == model and r["scope"] == "seen_mode_30" and r["rtt_ms"] == "pooled"
        }
        if unseen_rows and seen_rows:
            lines.append("### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)")
            lines.append("")
            lines.append("| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |")
            lines.append("|---|---|---|")
            for r in all_rows:
                p = r["policy"]
                u = unseen_rows.get(p)
                s = seen_rows.get(p)
                if u and s:
                    lines.append(
                        f"| `{p}` | {u['mean_ms']:.1f} / {u['p99_ms']:.1f} / {u['deadline_miss_pct']:.2f}% | "
                        f"{s['mean_ms']:.1f} / {s['p99_ms']:.1f} / {s['deadline_miss_pct']:.2f}% |"
                    )
            lines.append("")

        # 2.3 Per-mode comparison & best non-bicycle mode spotlight
        mode_scopes = [
            r for r in overall_rows
            if r["model"] == model and r["scope"].startswith("mode:") and r["rtt_ms"] == "pooled"
        ]
        if mode_scopes:
            modes_present = sorted({r["scope"].split(":", 1)[1] for r in mode_scopes})
            lines.append("### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)")
            lines.append("")
            header = "| Mode | `oracle` | `best_fixed(train)` | " + " | ".join(f"`{p}` (gain)" for p in policy_specs) + " |"
            sep = "|---|---:|---:|" + "|".join(["---:" for _ in policy_specs]) + "|"
            lines.append(header)
            lines.append(sep)
            by_mp = {(r["scope"].split(":", 1)[1], r["policy"]): r for r in mode_scopes}
            best_mode_info: dict[str, tuple[str, float, float]] = {}
            for m in modes_present:
                o_r = by_mp.get((m, "oracle"))
                bf_r = by_mp.get((m, "best_fixed(train)"))
                cells = [f"`{m}`", f"{o_r['mean_ms']:.1f}" if o_r else "-", f"{bf_r['mean_ms']:.1f}" if bf_r else "-"]
                for p in policy_specs:
                    pr = by_mp.get((m, p))
                    if pr:
                        cells.append(f"{pr['mean_ms']:.1f} ({pr['gain_vs_bf_train_pct']:+.2f}%)")
                        if m != "bicycle":
                            prev = best_mode_info.get(p)
                            if prev is None or pr["gain_vs_bf_train_pct"] > prev[1]:
                                best_mode_info[p] = (m, pr["gain_vs_bf_train_pct"], pr["mean_ms"])
                    else:
                        cells.append("-")
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
            if best_mode_info:
                lines.append("**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**")
                for p, (bm, bg, bmean) in best_mode_info.items():
                    lines.append(f"- `{p}`: mode **`{bm}`** — mean `{bmean:.1f} ms` (**`{bg:+.2f}%`** vs `best_fixed(train)`).")
                lines.append("")

        # 2.4 Cut-Point Selection Counts & Percentages across Entire Test Set
        sp_order = split_orders[model]
        lines.append("### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)")
        lines.append("")
        lines.append("| Policy | Total Req | Sw/100 | " + " | ".join(f"`{s}`" for s in sp_order) + " |")
        lines.append("|---|---:|---:|" + "|".join(["---:" for _ in sp_order]) + "|")
        for r in all_rows:
            cc = json.loads(r["cuts_count_json"])
            cp = json.loads(r["cuts_pct_json"])
            cells = [f"`{r['policy']}`", str(r["steps"]), f"{r['switch_per_100']:.2f}"]
            for s in sp_order:
                cells.append(f"{cc.get(s, 0)} ({cp.get(s, 0.0):.1f}%)")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

        # 2.5 Best-Fixed Cut Distribution across Test Traces
        bf_train_counts = Counter()
        bf_hind_counts = Counter()
        seen_keys = set()
        for tr_r in per_trace_rows:
            if tr_r["model"] != model:
                continue
            k = (tr_r["fold"], tr_r["trace_name"], tr_r["rtt_ms"])
            if k in seen_keys:
                continue
            seen_keys.add(k)
            bf_train_counts[tr_r["best_fixed_train_cut"]] += 1
            bf_hind_counts[tr_r["best_fixed_hindsight_cut"]] += 1
        lines.append("### 2.5 `best_fixed(train)` vs `best_fixed(hindsight)` Cut Distribution Across (Fold, Trace, RTT) Runs")
        lines.append("")
        lines.append("| Split Cut | Selected by `best_fixed(train)` | Selected by `best_fixed(hindsight)` |")
        lines.append("|---|---:|---:|")
        n_tr_runs = max(len(seen_keys), 1)
        for s in sp_order:
            tc = bf_train_counts.get(s, 0)
            hc = bf_hind_counts.get(s, 0)
            lines.append(
                f"| `{s}` | {tc} ({100.0 * tc / n_tr_runs:.1f}%) | {hc} ({100.0 * hc / n_tr_runs:.1f}%) |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_evaluation(args: argparse.Namespace) -> Path:
    """Run full tuning + evaluation pipeline and return the output directory."""
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    policy_specs = [p.strip() for p in args.policies.split(",") if p.strip()]
    rtts = [float(x.strip()) for x in args.rtts.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    drop_row0 = not args.keep_row0
    timeout_on = not args.no_timeout
    timeout_local_finish = timeout_on and (not args.no_local_finish)

    traces = load_belgian_traces(args.trace_dir, drop_row0=drop_row0)
    if args.modes == "all":
        target_modes = list(ALL_MODES if args.include_bicycle_fold else DEFAULT_MODES)
    else:
        target_modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        if "bicycle" in target_modes and not args.include_bicycle_fold:
            target_modes = [m for m in target_modes if m != "bicycle"]

    fold_names, split_test, lomo_parts = build_folds(
        traces=traces,
        split_mode=args.split_mode,
        seeds=seeds,
        target_modes=target_modes,
    )

    if args.out is not None:
        out_dir = args.out
    else:
        tag = f"{args.split_mode}_{args.layout}_{args.ds:g}x{args.ts:g}"
        if args.disable_probe:
            tag += "_noprobe"
        if not timeout_on:
            tag += "_notimeout"
        elif not timeout_local_finish:
            tag += "_nolocalfinish"
        if args.switch_cost > 0:
            tag += f"_sw{args.switch_cost:g}"
        out_dir = ROOT / "results" / f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    profile_hashes: dict[str, str] = {}
    for m in models:
        pfile = args.profile_dir / args.layout / f"{m}.json"
        if pfile.exists():
            profile_hashes[m] = _file_sha256(pfile)

    run_cfg = {
        "models": models,
        "layout": args.layout,
        "ds": args.ds,
        "ts": args.ts,
        "rtts": rtts,
        "drop_row0": drop_row0,
        "timeout_on": timeout_on,
        "timeout_local_finish": timeout_local_finish,
        "switch_cost_ms": args.switch_cost,
        "disable_probe": args.disable_probe,
        "split_mode": args.split_mode,
        "modes": target_modes,
        "include_bicycle_fold": args.include_bicycle_fold,
        "seeds": seeds,
        "n_folds": len(fold_names),
        "policies": policy_specs,
        "profile_sha256": profile_hashes,
        "git_commit": _git_commit(),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

    log(
        f"=== EE49904 Split Inference Eval | layout={args.layout} | {args.ds:g}x/{args.ts:g}x | "
        f"rtts={rtts} | drop_row0={drop_row0} | timeout={timeout_on} | local_finish={timeout_local_finish} | "
        f"sw={args.switch_cost:g}ms | disable_probe={args.disable_probe} | "
        f"split={args.split_mode} ({len(fold_names)} folds) | policies={policy_specs} ==="
    )

    tuned_log: dict[str, Any] = {}
    model_states_export: dict[str, Any] = {}
    per_trace_rows: list[dict[str, Any]] = []
    fold_summary_rows: list[dict[str, Any]] = []
    overall_rows: list[dict[str, Any]] = []
    split_orders: dict[str, list[str]] = {}

    ref_order = ["oracle", "best_fixed(train)", "best_fixed(hindsight)"]
    eval_order = ref_order + policy_specs

    for model in models:
        prof_doc = load_profile(args.profile_dir, args.layout, model)
        profile = prof_doc["splits"]
        sp_order = list(profile.keys())
        split_orders[model] = sp_order

        all_agg: dict[tuple[float, str], dict[str, Any]] = {}
        part_agg: dict[str, dict[tuple[float, str], dict[str, Any]]] = {
            "unseen_mode": {},
            "seen_mode_30": {},
        }
        mode_agg: dict[str, dict[tuple[float, str], dict[str, Any]]] = {}
        seed_agg: dict[str, dict[tuple[float, str], dict[str, Any]]] = {}

        t_local_ms = float(profile[ALL_LOCAL]["dev_ms"]) * args.ds

        for fold in fold_names:
            t0 = time.time()
            test_names = split_test[fold]
            test_set = set(test_names)
            test_traces = {k: traces[k] for k in test_names}
            train_traces = {k: v for k, v in traces.items() if k not in test_set}
            unseen_set = set(lomo_parts[fold]["unseen_mode"])

            # Parse seed and mode from fold name
            if args.split_mode == "lomo7030":
                seed_tag, mode_tag = fold.split("_", 1)
            else:
                seed_tag, mode_tag = "all", fold

            log(f"\n[{model} | {fold}] train={len(train_traces)} traces, test={len(test_traces)} traces "
                f"(unseen={len(unseen_set)}, seen30={len(test_traces) - len(unseen_set)})")

            scs, states, tuned, fixed_train = tune_fold(
                profile=profile,
                train_traces=train_traces,
                rtts=rtts,
                policy_specs=policy_specs,
                ds=args.ds,
                ts=args.ts,
                timeout_on=timeout_on,
                timeout_local_finish=timeout_local_finish,
                switch_cost_ms=args.switch_cost,
                disable_probe=args.disable_probe,
                workers=args.workers,
            )

            tuned_log.setdefault(model, {})[fold] = {
                "tuned": tuned,
                "best_fixed_train": {str(r): c for r, c in fixed_train.items()},
                "train_traces": sorted(train_traces),
                "test_traces": sorted(test_traces),
                "test_parts": lomo_parts[fold],
            }

            # Persist fitted model states for zero-refit reload (eval & UI)
            fold_states: dict[str, Any] = {}
            for spec in policy_specs:
                t_info = tuned[spec]
                st_kind = "exp_tmo" if t_info["family"] == "exp_tmo" else "exp_lat"
                raw_st = states[(st_kind, t_info["n_bins"], 0.0 if st_kind == "exp_tmo" else t_info["tail_weight"])]
                pol_tmp = make_cuong_policy(
                    spec,
                    n_bins=t_info["n_bins"],
                    probe_every=t_info["probe_every"],
                    model_state=raw_st,
                )
                fold_states[spec] = pol_tmp.export_state()
            model_states_export.setdefault(model, {})[fold] = {
                "best_fixed_train": {str(r): c for r, c in fixed_train.items()},
                "policies": fold_states,
            }

            fold_agg: dict[tuple[float, str], dict[str, Any]] = {}

            for r in rtts:
                sc = scs[r]
                bf_train_cut = fixed_train[r]
                for tr_name in test_names:
                    tr = test_traces[tr_name]
                    part_label = "unseen_mode" if tr_name in unseen_set else "seen_mode_30"

                    orc = run_trace(OraclePolicy(), sc, tr, switch_cost_ms=args.switch_cost)
                    fixed_outs = {c: run_trace(FixedPolicy(c), sc, tr, switch_cost_ms=0.0) for c in sp_order}
                    bf_hind_cut = min(fixed_outs, key=lambda c: sum(fixed_outs[c]["lat"]))
                    bf_train_out = fixed_outs[bf_train_cut]
                    bf_hind_out = fixed_outs[bf_hind_cut]

                    outs: dict[str, dict[str, Any]] = {
                        "oracle": orc,
                        "best_fixed(train)": bf_train_out,
                        "best_fixed(hindsight)": bf_hind_out,
                    }
                    for spec in policy_specs:
                        t_info = tuned[spec]
                        st_kind = "exp_tmo" if t_info["family"] == "exp_tmo" else "exp_lat"
                        raw_st = states[(st_kind, t_info["n_bins"], 0.0 if st_kind == "exp_tmo" else t_info["tail_weight"])]
                        pol = make_cuong_policy(
                            spec,
                            n_bins=t_info["n_bins"],
                            probe_every=t_info["probe_every"],
                            model_state=raw_st,
                        )
                        outs[spec] = run_trace(pol, sc, tr, switch_cost_ms=args.switch_cost)

                    for pol_name in eval_order:
                        x = outs[pol_name]
                        st = summarize_group(
                            lat=x["lat"],
                            oracle_lat=orc["lat"],
                            bf_train_lat=bf_train_out["lat"],
                            bf_hind_lat=bf_hind_out["lat"],
                            cuts=x["cuts"],
                            oracle_cuts_pairs=[(x["cuts"], orc["cuts"])],
                            decide_ns=x["decide_ns"],
                            probes=x["probes"],
                            timeouts=x["timeouts"],
                            t_local_ms=t_local_ms,
                            split_order=sp_order,
                        )
                        per_trace_rows.append(
                            {
                                "model": model,
                                "layout": args.layout,
                                "fold": fold,
                                "seed": seed_tag,
                                "unseen_mode_fold": mode_tag,
                                "part": part_label,
                                "trace_name": tr_name,
                                "trace_mode": tr.mode,
                                "rtt_ms": r,
                                "policy": pol_name,
                                "best_fixed_train_cut": bf_train_cut,
                                "best_fixed_hindsight_cut": bf_hind_cut,
                                **{k: v for k, v in st.items() if k not in ("cuts_count", "cuts_pct")},
                                "cuts_count_json": json.dumps(st["cuts_count"]),
                                "cuts_pct_json": json.dumps(st["cuts_pct"]),
                            }
                        )

                        item = {
                            "lat": x["lat"],
                            "olat": orc["lat"],
                            "btlat": bf_train_out["lat"],
                            "bhlat": bf_hind_out["lat"],
                            "cuts": x["cuts"],
                            "pairs": [(x["cuts"], orc["cuts"])],
                            "dns": x["decide_ns"],
                            "probes": x["probes"],
                            "timeouts": x["timeouts"],
                        }
                        for dst_map in (
                            fold_agg,
                            all_agg,
                            part_agg[part_label],
                            mode_agg.setdefault(mode_tag, {}),
                            seed_agg.setdefault(seed_tag, {}),
                        ):
                            _merge_bucket(dst_map.setdefault((r, pol_name), _new_bucket()), item)

            # Emit per-fold pooled rows
            for pol_name in eval_order:
                pooled = _new_bucket()
                for r in rtts:
                    _merge_bucket(pooled, fold_agg[(r, pol_name)])
                st = summarize_group(
                    lat=pooled["lat"],
                    oracle_lat=pooled["olat"],
                    bf_train_lat=pooled["btlat"],
                    bf_hind_lat=pooled["bhlat"],
                    cuts=pooled["cuts"],
                    oracle_cuts_pairs=pooled["pairs"],
                    decide_ns=pooled["dns"],
                    probes=pooled["probes"],
                    timeouts=pooled["timeouts"],
                    t_local_ms=t_local_ms,
                    split_order=sp_order,
                )
                fold_summary_rows.append(
                    {
                        "model": model,
                        "layout": args.layout,
                        "fold": fold,
                        "seed": seed_tag,
                        "unseen_mode_fold": mode_tag,
                        "rtt_ms": "pooled",
                        "policy": pol_name,
                        "tuned_params": json.dumps(tuned.get(pol_name, {})),
                        **{k: v for k, v in st.items() if k not in ("cuts_count", "cuts_pct")},
                        "cuts_count_json": json.dumps(st["cuts_count"]),
                        "cuts_pct_json": json.dumps(st["cuts_pct"]),
                    }
                )
            brief_line = " | ".join(
                f"{p}: {next(r['mean_ms'] for r in fold_summary_rows[-len(eval_order):] if r['policy'] == p):.1f}ms "
                f"({next(r['gain_vs_bf_train_pct'] for r in fold_summary_rows[-len(eval_order):] if r['policy'] == p):+.1f}%)"
                for p in policy_specs
            )
            log(f"  done in {time.time() - t0:.1f}s | {brief_line}")

        # Emit overall summary scopes (all_folds, unseen_mode, seen_mode_30, mode:<m>, seed:<s>)
        def _emit_scope(scope_name: str, agg_map: dict[tuple[float, str], dict[str, Any]]) -> None:
            if not agg_map:
                return
            for r in rtts:
                for pol_name in eval_order:
                    b = agg_map[(r, pol_name)]
                    st = summarize_group(
                        lat=b["lat"],
                        oracle_lat=b["olat"],
                        bf_train_lat=b["btlat"],
                        bf_hind_lat=b["bhlat"],
                        cuts=b["cuts"],
                        oracle_cuts_pairs=b["pairs"],
                        decide_ns=b["dns"],
                        probes=b["probes"],
                        timeouts=b["timeouts"],
                        t_local_ms=t_local_ms,
                        split_order=sp_order,
                    )
                    overall_rows.append(
                        {
                            "model": model,
                            "layout": args.layout,
                            "scope": scope_name,
                            "rtt_ms": r,
                            "policy": pol_name,
                            **{k: v for k, v in st.items() if k not in ("cuts_count", "cuts_pct")},
                            "cuts_count_json": json.dumps(st["cuts_count"]),
                            "cuts_pct_json": json.dumps(st["cuts_pct"]),
                        }
                    )
            for pol_name in eval_order:
                pooled = _new_bucket()
                for r in rtts:
                    _merge_bucket(pooled, agg_map[(r, pol_name)])
                st = summarize_group(
                    lat=pooled["lat"],
                    oracle_lat=pooled["olat"],
                    bf_train_lat=pooled["btlat"],
                    bf_hind_lat=pooled["bhlat"],
                    cuts=pooled["cuts"],
                    oracle_cuts_pairs=pooled["pairs"],
                    decide_ns=pooled["dns"],
                    probes=pooled["probes"],
                    timeouts=pooled["timeouts"],
                    t_local_ms=t_local_ms,
                    split_order=sp_order,
                )
                overall_rows.append(
                    {
                        "model": model,
                        "layout": args.layout,
                        "scope": scope_name,
                        "rtt_ms": "pooled",
                        "policy": pol_name,
                        **{k: v for k, v in st.items() if k not in ("cuts_count", "cuts_pct")},
                        "cuts_count_json": json.dumps(st["cuts_count"]),
                        "cuts_pct_json": json.dumps(st["cuts_pct"]),
                    }
                )

        _emit_scope("all_folds", all_agg)
        if args.split_mode == "lomo7030":
            _emit_scope("unseen_mode", part_agg["unseen_mode"])
            _emit_scope("seen_mode_30", part_agg["seen_mode_30"])
            for s_tag in sorted(seed_agg):
                _emit_scope(f"seed:{s_tag}", seed_agg[s_tag])
        for m_tag in sorted(mode_agg):
            _emit_scope(f"mode:{m_tag}", mode_agg[m_tag])

    # Write all artifacts cleanly
    (out_dir / "tuned.json").write_text(json.dumps(tuned_log, indent=2), encoding="utf-8")
    (out_dir / "model_states.json").write_text(json.dumps(model_states_export, indent=1), encoding="utf-8")

    def _write_csv(path: Path, data: list[dict[str, Any]]) -> None:
        if not data:
            return
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)

    _write_csv(out_dir / "per_trace_results.csv", per_trace_rows)
    _write_csv(out_dir / "summary_by_fold.csv", fold_summary_rows)
    _write_csv(out_dir / "summary_overall.csv", overall_rows)

    write_report_md(
        out_path=out_dir / "report.md",
        cfg=run_cfg,
        overall_rows=overall_rows,
        per_trace_rows=per_trace_rows,
        split_orders=split_orders,
        policy_specs=policy_specs,
    )
    (out_dir / "run.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"\nSaved complete evaluation bundle to: {out_dir}")
    return out_dir


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Unified Extension A adaptive split-inference evaluation.")
    ap.add_argument("--models", default="mobilenet_v3_large,resnet18")
    ap.add_argument("--layout", choices=["nchw", "nhwc"], default="nchw")
    ap.add_argument("--profile-dir", type=Path, default=ROOT / "profiles")
    ap.add_argument("--trace-dir", type=Path, default=ROOT / "data" / "traces")
    ap.add_argument("--ds", type=float, default=25.0, help="Device slowdown factor (default: 25.0)")
    ap.add_argument("--ts", type=float, default=40.0, help="Server tail speedup factor (default: 40.0)")
    ap.add_argument("--rtts", default="5,20,50", help="Fallback RTT sweep in ms when CSV has no rtt_ms column")
    ap.add_argument("--keep-row0", action="store_true", help="Keep trace row 0 (default drops row 0)")
    ap.add_argument("--no-timeout", action="store_true", help="Disable wire timeout (Exp 2 ablation)")
    ap.add_argument("--no-local-finish", action="store_true", help="Abort on timeout without local finish")
    ap.add_argument("--switch-cost", type=float, default=0.0, help="Per-switch latency penalty in ms (default: 0)")
    ap.add_argument("--disable-probe", action="store_true", help="Force probe_every=0 (no-probe ablation)")
    ap.add_argument("--policies", default="exp_lat,exp_lat_cvar,exp_tmo", help="Comma-separated policy specs")
    ap.add_argument("--split-mode", choices=["lomo7030", "lomo"], default="lomo7030")
    ap.add_argument("--seeds", default="0,1,2,3,4", help="Seeds for lomo7030 split")
    ap.add_argument(
        "--modes",
        default="all",
        help="Comma-separated unseen test modes, or 'all' (excludes bicycle unless --include-bicycle-fold)",
    )
    ap.add_argument(
        "--include-bicycle-fold",
        action="store_true",
        help="Also include bicycle as an unseen-mode test fold (excluded by default because n=2)",
    )
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=None)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
