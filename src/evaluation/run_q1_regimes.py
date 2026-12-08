#!/usr/bin/env python3
"""Exact analytical Q1 bandwidth regime boundary solver on frozen profiles.

For each available layout (`nchw`, and `nhwc` once present) and model (`mobilenet_v3_large`,
`resnet18`), computes the exact bandwidth crossover thresholds where the optimal split point
transitions under 25x device slowdown / 40x tail speedup across RTT in {5, 20, 50} ms.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.policies.cost_model import ALL_LOCAL, Scenario, load_profile  # noqa: E402


def solve_regimes(sc: Scenario) -> list[dict[str, Any]]:
    """Compute exact lower-envelope bandwidth intervals (Mb/s) in slowness s = 1 / B."""
    # L(c, s) = a_c + k_c * s, where s = 1 / B (1 / Mb/s)
    lines: list[tuple[float, float, str]] = []
    for c in sc.splits:
        e = sc.profile[c]
        dev = e["dev_ms"] * sc.ds
        if c == ALL_LOCAL:
            a_c, k_c = dev, 0.0
        else:
            a_c = dev + e["ser_ms"] + sc.rtt_ms + e["deser_ms"] + e["remote_ms"] / max(sc.ts, 1e-6)
            k_c = (e["tx_bytes"] * 8.0) / 1e3  # ms * Mb/s
        lines.append((k_c, a_c, c))

    # Candidate s values: 0, +inf, and every pairwise intersection s > 0
    cand_s = {0.0}
    n = len(lines)
    for i in range(n):
        ki, ai, _ = lines[i]
        for j in range(i + 1, n):
            kj, aj, _ = lines[j]
            if abs(ki - kj) > 1e-12:
                s_ij = (aj - ai) / (ki - kj)
                if s_ij > 0.0:
                    cand_s.add(s_ij)
    pts = sorted(cand_s) + [float("inf")]

    raw_intervals: list[tuple[float, float, str]] = []
    for i in range(len(pts) - 1):
        s_lo, s_hi = pts[i], pts[i + 1]
        if s_hi - s_lo < 1e-12:
            continue
        s_mid = (s_lo + s_hi) / 2.0 if s_hi < float("inf") else max(s_lo * 2.0, 1.0)
        best_c = min(lines, key=lambda item: item[1] + item[0] * s_mid)[2]
        if raw_intervals and raw_intervals[-1][2] == best_c:
            raw_intervals[-1] = (raw_intervals[-1][0], s_hi, best_c)
        else:
            raw_intervals.append((s_lo, s_hi, best_c))

    # Convert slowness intervals [s_lo, s_hi] back to bandwidth intervals [bw_lo, bw_hi] ascending in BW
    regimes: list[dict[str, Any]] = []
    for s_lo, s_hi, c in reversed(raw_intervals):
        bw_lo = 0.0 if s_hi == float("inf") else round(1.0 / s_hi, 3)
        bw_hi = None if s_lo == 0.0 else round(1.0 / s_lo, 3)
        regimes.append({"cut": c, "bw_lo_mbps": bw_lo, "bw_hi_mbps": bw_hi})
    return regimes


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute exact Q1 regime boundaries from frozen profiles.")
    ap.add_argument("--models", default="mobilenet_v3_large,resnet18")
    ap.add_argument("--layouts", default="nchw,nhwc")
    ap.add_argument("--rtts", default="5,20,50")
    ap.add_argument("--ds", type=float, default=25.0)
    ap.add_argument("--ts", type=float, default=40.0)
    ap.add_argument("--profile-dir", type=Path, default=ROOT / "profiles")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "q1_q2")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    layouts = [x.strip() for x in args.layouts.split(",") if x.strip()]
    rtts = [float(x.strip()) for x in args.rtts.split(",") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {"ds": args.ds, "ts": args.ts, "rtts": rtts, "regimes": {}}
    md: list[str] = [
        f"# Q1 Exact Bandwidth Regime Boundaries (`{args.ds:g}x / {args.ts:g}x`)",
        "",
        "Computed analytically from the frozen monotonic profiles in `profiles/<layout>/`.",
        "",
    ]

    for layout in layouts:
        avail = [m for m in models if (args.profile_dir / layout / f"{m}.json").exists()]
        if not avail:
            md.append(f"## Layout: `{layout}` — *(no frozen profile files found yet)*")
            md.append("")
            continue
        md.append(f"## Layout: `{layout}`")
        md.append("")
        result["regimes"][layout] = {}
        for model in avail:
            doc = load_profile(args.profile_dir, layout, model)
            prof = doc["splits"]
            result["regimes"][layout][model] = {}
            md.append(f"### `{model}` (`all_local 1x = {prof[ALL_LOCAL]['dev_ms']:.3f} ms`, `25x = {prof[ALL_LOCAL]['dev_ms'] * args.ds:.1f} ms`)")
            md.append("")
            md.append("| RTT (ms) | Boundaries (Mb/s) | Regime Progression (low → high BW) |")
            md.append("|---:|---|---|")
            for r in rtts:
                sc = Scenario(prof, rtt_ms=r, device_slowdown=args.ds, tail_speedup=args.ts, timeout_on=False)
                regs = solve_regimes(sc)
                result["regimes"][layout][model][str(r)] = regs
                bounds = [f"{reg['bw_hi_mbps']:.2f}" for reg in regs if reg["bw_hi_mbps"] is not None]
                prog = " → ".join(f"`{reg['cut']}`" for reg in regs)
                md.append(f"| {r:g} | {', '.join(bounds) if bounds else 'none'} | {prog} |")
            md.append("")

    (args.out_dir / "q1_boundaries_frozen.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out_dir / "q1_boundaries_frozen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_dir / 'q1_boundaries_frozen.md'}")


if __name__ == "__main__":
    main()
