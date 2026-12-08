#!/usr/bin/env python3
"""
Measure the cost of changing the cut point between consecutive requests (live harness, 1x/1x).

For every cut A: latency of A when the previous request also used A ("same"), versus latency of A
right after a request at a different cut B ("switched", B cycles over all other cuts).
Settings follow run_trace_eval.LiveClientSession.profile_all_splits: bandwidth 50 Mb/s, RTT 0,
median of 15 samples, first request discarded as warm-up.

    $SPLIT_VENV/bin/python measure_switch_cost.py --model mobilenet_v3_large
Output: ../results/switch_cost_<model>.csv (raw samples) and a printed summary.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from run_trace_eval import LiveClientSession

HERE = Path(__file__).resolve().parent
BW, RTT, N = 50.0, 0.0, 15            # = profile_all_splits(repeats=15) settings in run_trace_eval.py


def med(xs):
    s = sorted(xs)
    return s[len(s) // 2]


def iqr(xs):
    s = sorted(xs)
    return s[(3 * len(s)) // 4] - s[len(s) // 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mobilenet_v3_large")
    ap.add_argument("--port", type=int, default=8474)
    a = ap.parse_args()

    threads = max(1, min(4, (os.cpu_count() or 4) // 2))   # same rule as run_trace_eval.py
    s = LiveClientSession(a.model, False, False, a.port, threads)
    s.start()
    rows = []
    try:
        pts = s.points
        for A in pts:
            others = [p for p in pts if p != A]
            s.run_step(A, BW, RTT)                                   # warm-up
            for i in range(N):                                       # A after A
                r = s.run_step(A, BW, RTT)
                rows.append({"cut": A, "cond": "same", "prev": A, **r})
            for i in range(N):                                       # A after B
                B = others[i % len(others)]
                s.run_step(B, BW, RTT)
                r = s.run_step(A, BW, RTT)
                rows.append({"cut": A, "cond": "switched", "prev": B, **r})
    finally:
        s.close()

    out = HERE.parent / "results" / f"switch_cost_{a.model}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    print(f"\n{a.model} · {BW:g} Mb/s · RTT {RTT:g} · median of {N} (IQR in brackets), ms")
    print(f"  {'cut':<16}{'same total':>16}{'switched total':>18}{'diff':>8}"
          f"{'same dev':>10}{'sw dev':>8}{'same rem':>10}{'sw rem':>8}")
    for A in dict.fromkeys(r["cut"] for r in rows):
        sa = [r for r in rows if r["cut"] == A and r["cond"] == "same"]
        sw = [r for r in rows if r["cut"] == A and r["cond"] == "switched"]
        ts, tw = [r["total_ms"] for r in sa], [r["total_ms"] for r in sw]
        print(f"  {A:<16}{med(ts):>9.2f} [{iqr(ts):4.2f}]{med(tw):>11.2f} [{iqr(tw):4.2f}]"
              f"{med(tw) - med(ts):>+8.2f}"
              f"{med([r['dev_ms'] for r in sa]):>10.2f}{med([r['dev_ms'] for r in sw]):>8.2f}"
              f"{med([r['remote_ms'] for r in sa]):>10.2f}{med([r['remote_ms'] for r in sw]):>8.2f}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
