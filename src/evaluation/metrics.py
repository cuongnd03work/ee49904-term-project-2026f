"""Evaluation metrics matching docs/METRICS_GUIDE.md.

Includes latency quantiles, dynamic/static regret, gain vs best_fixed, deadline miss%,
timeout%, switch frequency, probing count, regime detection delay, decision overhead,
and full cut-point selection counts and percentages.
"""
from __future__ import annotations

from collections import Counter
from typing import Any


def percentile(sorted_vals: list[float], p: float) -> float:
    """Nearest-rank percentile matching the team evaluation convention."""
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


def detection(cuts: list[str], oracle_cuts: list[str]) -> tuple[int, list[int]]:
    """Count oracle regime transitions and detection delays (in requests) for caught transitions."""
    events = 0
    delays: list[int] = []
    n = len(oracle_cuts)
    t = 1
    while t < n:
        if oracle_cuts[t] != oracle_cuts[t - 1]:
            events += 1
            target = oracle_cuts[t]
            end = t
            while end < n and oracle_cuts[end] == target:
                end += 1
            d = next((step for step in range(end - t) if cuts[t + step] == target), None)
            if d is not None:
                delays.append(d)
            t = end
        else:
            t += 1
    return events, delays


def cut_distribution(cuts: list[str], split_order: list[str]) -> tuple[dict[str, int], dict[str, float]]:
    """Return ordered cut selection counts and percentages across all candidate splits."""
    n = len(cuts)
    counts_raw = Counter(cuts)
    counts = {s: int(counts_raw.get(s, 0)) for s in split_order}
    pcts = {s: round(100.0 * counts[s] / n, 2) if n > 0 else 0.0 for s in split_order}
    return counts, pcts


def summarize_group(
    lat: list[float],
    oracle_lat: list[float],
    bf_train_lat: list[float],
    bf_hind_lat: list[float],
    cuts: list[str],
    oracle_cuts_pairs: list[tuple[list[str], list[str]]],
    decide_ns: list[int],
    probes: int,
    timeouts: list[bool],
    t_local_ms: float,
    split_order: list[str],
) -> dict[str, Any]:
    """Compute the complete metric dictionary for a trace, fold, or aggregate group."""
    n = len(lat)
    if n == 0:
        raise ValueError("Cannot summarize an empty request sequence")

    s_lat = sorted(lat)
    mean_ms = sum(lat) / n
    oracle_mean = sum(oracle_lat) / n
    bf_train_mean = sum(bf_train_lat) / n
    bf_hind_mean = sum(bf_hind_lat) / n

    regret_dyn_ms = mean_ms - oracle_mean
    regret_dyn_pct = 100.0 * regret_dyn_ms / max(oracle_mean, 1e-9)
    regret_static_ms = mean_ms - bf_hind_mean
    regret_static_pct = 100.0 * regret_static_ms / max(bf_hind_mean, 1e-9)
    vs_bf_train_pct = 100.0 * (mean_ms - bf_train_mean) / max(bf_train_mean, 1e-9)
    gain_vs_bf_train_pct = -vs_bf_train_pct
    gain_vs_bf_hind_pct = -regret_static_pct

    miss_count = sum(1 for x in lat if x > t_local_ms + 1e-9)
    miss_pct = 100.0 * miss_count / n
    timeout_count = sum(1 for flag in timeouts if flag)
    timeout_pct = 100.0 * timeout_count / n

    # Count transitions strictly within each trace (avoid artificial switches across trace boundaries).
    sw_count = 0
    sw_pairs = 0
    for cs, _ in oracle_cuts_pairs:
        if len(cs) > 1:
            sw_count += sum(1 for i in range(1, len(cs)) if cs[i] != cs[i - 1])
            sw_pairs += len(cs) - 1
    sw_per_100 = 100.0 * sw_count / max(sw_pairs, 1)

    events = 0
    delays: list[int] = []
    for cs, ocs in oracle_cuts_pairs:
        e, d = detection(cs, ocs)
        events += e
        delays.extend(d)
    delays.sort()
    detected_pct = 100.0 * len(delays) / events if events > 0 else 100.0
    delay_median = percentile([float(d) for d in delays], 50) if delays else None
    delay_mean = round(sum(delays) / len(delays), 2) if delays else None

    s_dns = sorted(decide_ns)
    dec_us_mean = (sum(decide_ns) / n) / 1000.0
    dec_us_p99 = percentile([float(x) for x in s_dns], 99) / 1000.0

    cuts_count, cuts_pct = cut_distribution(cuts, split_order)

    return {
        "steps": n,
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(percentile(s_lat, 50), 3),
        "p95_ms": round(percentile(s_lat, 95), 3),
        "p99_ms": round(percentile(s_lat, 99), 3),
        "max_ms": round(s_lat[-1], 3),
        "regret_dyn_ms": round(regret_dyn_ms, 3),
        "regret_dyn_pct": round(regret_dyn_pct, 2),
        "regret_static_ms": round(regret_static_ms, 3),
        "regret_static_pct": round(regret_static_pct, 2),
        "vs_bf_train_pct": round(vs_bf_train_pct, 2),
        "gain_vs_bf_train_pct": round(gain_vs_bf_train_pct, 2),
        "gain_vs_bf_hind_pct": round(gain_vs_bf_hind_pct, 2),
        "deadline_miss_count": miss_count,
        "deadline_miss_pct": round(miss_pct, 2),
        "timeout_count": timeout_count,
        "timeout_pct": round(timeout_pct, 2),
        "switch_count": sw_count,
        "switch_per_100": round(sw_per_100, 2),
        "probes": int(probes),
        "probe_pct": round(100.0 * probes / n, 2),
        "oracle_changes": events,
        "detected_pct": round(detected_pct, 2),
        "delay_median": None if delay_median is None else round(delay_median, 2),
        "delay_mean": delay_mean,
        "decide_us_mean": round(dec_us_mean, 2),
        "decide_us_p99": round(dec_us_p99, 2),
        "cuts_count": cuts_count,
        "cuts_pct": cuts_pct,
    }
