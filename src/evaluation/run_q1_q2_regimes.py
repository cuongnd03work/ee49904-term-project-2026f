#!/usr/bin/env python3
"""Exact Q1 regime boundaries and Q2 item 4 corrections on the frozen profiles.

Scenario: 25x device slowdown / 40x tail speedup, RTT in {5, 20, 50} ms (ser/deser unscaled).
Every latency is a line in slowness s = 1/B:  L(c, s) = a_c + k_c * s, and the boundaries are
the exact breakpoints of the lower envelope of these lines.

Two outputs:

1. `q1_boundaries_frozen.{md,json}`: boundaries of the frozen profile as the policy evaluation
   uses it (tx_bytes = real torch.save payload, ser/deser included).  Both layouts.

2. `q1_q2_item4.{md,json}`: Q2 item 4 ("put the measured terms back into the scenario model and
   recompute the boundaries").  Starts from the pure Q1 paper model (numel x 4 bytes, no
   ser/deser, no header) and adds one measured term at a time:
     - payload header        frozen profile tx_bytes instead of numel x 4
     - ser/deser             frozen profile ser_ms + deser_ms
     - transfer overhead     median fixed cost per transfer in the Q2 live runs
     - RTT overshoot         median (measured RTT - target RTT) in the Q2 live runs
     - NHWC                  same terms on the NHWC frozen profile
     - compute sensitivity   offloading cuts' dev/remote scaled by the live/profile ratio (x) or
                             shifted by the live-profile difference (+ms); all_local unchanged
   The live terms are read from `results/q1_q2/q2_live_runs/*.jsonl` (records of the kit's
   `split_serve.py --selftest`, 1x/1x, RTT 20 ms: the primary sweep of 2026-12-03 and the 5-repeat parity sweep of 2026-12-07).

    python src/evaluation/run_q1_q2_regimes.py          # both outputs, < 1 s, stdlib only
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.policies.cost_model import ALL_LOCAL, load_profile  # noqa: E402

# fp32 activation size at each cut (numel), i.e. the bytes the kit's paper model sends / 4.
# Architecture facts for a 1x3x224x224 input; they match `bytes_predicted` in the live records.
NUMEL = {
    "mobilenet_v3_large": {"input": 150528, "features0_2": 200704, "features2_4": 75264,
                           "features4_7": 31360, "features7_13": 21952, "features13_17": 47040},
    "resnet18": {"input": 150528, "stem": 200704, "layer1": 200704, "layer2": 100352,
                 "layer3": 50176, "layer4": 25088},
}

PROFILE_TERMS = frozenset({"payload", "serdes"})        # what the frozen profile already carries
ALL_TERMS = PROFILE_TERMS | {"transfer", "rtt"}
VARIANTS: list[tuple[str, str, frozenset[str]]] = [
    ("Q1 paper model", "nchw", frozenset()),
    ("+ payload header", "nchw", frozenset({"payload"})),
    ("+ ser/deser", "nchw", frozenset({"serdes"})),
    ("frozen profile", "nchw", PROFILE_TERMS),
    ("+ transfer overhead", "nchw", PROFILE_TERMS | {"transfer"}),
    ("+ RTT overshoot", "nchw", PROFILE_TERMS | {"rtt"}),
    ("all measured terms", "nchw", ALL_TERMS),
    ("NHWC frozen profile", "nhwc", PROFILE_TERMS),
    ("NHWC + all", "nhwc", ALL_TERMS),
    ("sens.: compute x ratio", "nchw", ALL_TERMS | {"compute_x"}),
    ("sens.: compute + ms", "nchw", ALL_TERMS | {"compute_add"}),
]
REF = "Q1 paper model"


# ------------------------------------------------------------------ exact envelope
def solve_lines(lines: list[tuple[float, float, str]]) -> list[dict[str, Any]]:
    """Exact lower envelope of L = a + k * s (s = 1 / B in 1/(Mb/s)); returns regimes low -> high BW."""
    cand_s = {0.0}
    for i in range(len(lines)):
        ki, ai, _ = lines[i]
        for j in range(i + 1, len(lines)):
            kj, aj, _ = lines[j]
            if abs(ki - kj) > 1e-12:
                s_ij = (aj - ai) / (ki - kj)
                if s_ij > 0.0:
                    cand_s.add(s_ij)
    pts = sorted(cand_s) + [float("inf")]

    raw: list[tuple[float, float, str]] = []
    for i in range(len(pts) - 1):
        s_lo, s_hi = pts[i], pts[i + 1]
        if s_hi - s_lo < 1e-12:
            continue
        s_mid = (s_lo + s_hi) / 2.0 if s_hi < float("inf") else max(s_lo * 2.0, 1.0)
        best_c = min(lines, key=lambda item: item[1] + item[0] * s_mid)[2]
        if raw and raw[-1][2] == best_c:
            raw[-1] = (raw[-1][0], s_hi, best_c)
        else:
            raw.append((s_lo, s_hi, best_c))

    regimes: list[dict[str, Any]] = []
    for s_lo, s_hi, c in reversed(raw):
        bw_lo = 0.0 if s_hi == float("inf") else round(1.0 / s_hi, 3)
        bw_hi = None if s_lo == 0.0 else round(1.0 / s_lo, 3)
        regimes.append({"cut": c, "bw_lo_mbps": bw_lo, "bw_hi_mbps": bw_hi})
    return regimes


# ------------------------------------------------------------------ measured live terms
def measured_terms(run_dir: Path) -> dict[str, Any]:
    """Unmodelled terms from the Q2 live records (offloading requests only)."""
    rs = [json.loads(line) for p in sorted(run_dir.rglob("*.jsonl")) for line in p.open(encoding="utf-8")]
    off = [r for r in rs if r["bytes_predicted"]]
    if not off:
        raise FileNotFoundError(f"No Q2 live records (*.jsonl) with offloading requests in {run_dir}")
    fixed = [r["m_transfer_ms"] - r["bytes_measured"] * 8 / (r["bw_target"] * 1e3) for r in off]
    m: dict[str, Any] = {
        "n_requests_records": len(off),
        "hdr_bytes_live": st.median(r["bytes_measured"] - r["bytes_predicted"] for r in off),
        "tr_fixed_ms": st.median(fixed),
        "rtt_over_ms": st.median(r["m_rtt_ms"] - r["p_rtt_ms"] for r in off),
        "ratio": {}, "delta": {},
    }
    for model in NUMEL:
        g = [r for r in off if r["model"] == model and r["layout"] == "NCHW"]
        m["ratio"][model] = {
            "dev": st.median(r["m_dev_ms"] / r["p_dev_ms"] for r in g if r["p_dev_ms"] > 0),
            "rem": st.median(r["m_remote_ms"] / r["p_remote_ms"] for r in g if r["p_remote_ms"] > 0)}
        m["delta"][model] = {
            "dev": st.median(r["m_dev_ms"] - r["p_dev_ms"] for r in g if r["p_dev_ms"] > 0),
            "rem": st.median(r["m_remote_ms"] - r["p_remote_ms"] for r in g if r["p_remote_ms"] > 0)}
    return m


# ------------------------------------------------------------------ line construction
def build_lines(prof: dict[str, dict[str, float]], model: str, rtt: float, ds: float, ts: float,
                terms: frozenset[str], m: dict[str, Any] | None) -> list[tuple[float, float, str]]:
    """Lines (k, a, cut) for one profile under a set of correction terms."""
    lines: list[tuple[float, float, str]] = []
    for c, e in prof.items():
        dev, rem = e["dev_ms"] * ds, e["remote_ms"] / max(ts, 1e-6)
        if c == ALL_LOCAL:
            lines.append((0.0, dev, c))
            continue
        if "compute_x" in terms:
            r = m["ratio"][model]
            dev, rem = dev * r["dev"], rem * r["rem"]
        if "compute_add" in terms:
            d = m["delta"][model]
            dev += d["dev"] if dev > 0 else 0.0
            rem += d["rem"] if rem > 0 else 0.0
        nbytes = e["tx_bytes"] if "payload" in terms else NUMEL[model][c] * 4
        a = dev + rem + rtt
        if "serdes" in terms:
            a += e["ser_ms"] + e["deser_ms"]
        if "transfer" in terms:
            a += m["tr_fixed_ms"]
        if "rtt" in terms:
            a += m["rtt_over_ms"]
        lines.append((nbytes * 8.0 / 1e3, a, c))
    return lines


def boundaries(regs: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    return {(regs[i]["cut"], regs[i + 1]["cut"]): regs[i]["bw_hi_mbps"] for i in range(len(regs) - 1)}


# ------------------------------------------------------------------ outputs
def write_frozen(args, models, layouts, rtts) -> None:
    result: dict[str, Any] = {"ds": args.ds, "ts": args.ts, "rtts": rtts, "regimes": {}}
    md = [f"# Q1 Exact Bandwidth Regime Boundaries (`{args.ds:g}x / {args.ts:g}x`)", "",
          "Computed analytically from the frozen monotonic profiles in `profiles/<layout>/`.", ""]
    for layout in layouts:
        avail = [mo for mo in models if (args.profile_dir / layout / f"{mo}.json").exists()]
        if not avail:
            md += [f"## Layout: `{layout}` — *(no frozen profile files found yet)*", ""]
            continue
        md += [f"## Layout: `{layout}`", ""]
        result["regimes"][layout] = {}
        for model in avail:
            prof = load_profile(args.profile_dir, layout, model)["splits"]
            result["regimes"][layout][model] = {}
            md += [f"### `{model}` (`all_local 1x = {prof[ALL_LOCAL]['dev_ms']:.3f} ms`, "
                   f"`25x = {prof[ALL_LOCAL]['dev_ms'] * args.ds:.1f} ms`)", "",
                   "| RTT (ms) | Boundaries (Mb/s) | Regime Progression (low → high BW) |", "|---:|---|---|"]
            for r in rtts:
                regs = solve_lines(build_lines(prof, model, r, args.ds, args.ts, PROFILE_TERMS, None))
                result["regimes"][layout][model][str(r)] = regs
                bounds = [f"{reg['bw_hi_mbps']:.2f}" for reg in regs if reg["bw_hi_mbps"] is not None]
                prog = " → ".join(f"`{reg['cut']}`" for reg in regs)
                md.append(f"| {r:g} | {', '.join(bounds) if bounds else 'none'} | {prog} |")
            md.append("")
    (args.out_dir / "q1_boundaries_frozen.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.out_dir / "q1_boundaries_frozen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_dir / 'q1_boundaries_frozen.md'}")


def write_item4(args, models, rtts) -> None:
    m = measured_terms(args.live_dir)
    out: dict[str, Any] = {"ds": args.ds, "ts": args.ts, "measured": m, "variants": {}}
    md = [f"# Q1 paper model and Q2 item 4 corrections (`{args.ds:g}x / {args.ts:g}x`)", "",
          "Boundaries (Mb/s) of the exact lower envelope; shifts are relative to the Q1 paper model "
          "(numel x 4 bytes, no ser/deser, no header). `frozen profile` is what the policy evaluation uses.", "",
          f"Measured terms from `{args.live_dir.relative_to(ROOT) if args.live_dir.is_relative_to(ROOT) else args.live_dir}` "
          f"({m['n_requests_records']} offloading records): header {m['hdr_bytes_live']:.0f} B, "
          f"transfer overhead +{m['tr_fixed_ms']:.2f} ms, RTT overshoot +{m['rtt_over_ms']:.2f} ms; "
          + "; ".join(f"`{mo}` compute x{m['ratio'][mo]['dev']:.2f} / x{m['ratio'][mo]['rem']:.2f}, "
                      f"+{m['delta'][mo]['dev']:.1f} / +{m['delta'][mo]['rem']:.1f} ms (device / remote)"
                      for mo in models), ""]
    for rtt in rtts:
        md += [f"## RTT {rtt:g} ms", ""]
        for model in models:
            res: dict[str, dict[tuple[str, str], float]] = {}
            for label, layout, terms in VARIANTS:
                prof = load_profile(args.profile_dir, layout, model)["splits"]
                regs = solve_lines(build_lines(prof, model, rtt, args.ds, args.ts, terms, m))
                out["variants"].setdefault(model, {}).setdefault(str(rtt), {})[label] = regs
                res[label] = boundaries(regs)
            ref = res[REF]
            keys = list(dict.fromkeys(k for r in res.values() for k in r))
            md += [f"**`{model}`**", "", "| boundary | " + " | ".join(v[0] for v in VARIANTS) + " |",
                   "|---|" + "---:|" * len(VARIANTS)]
            for k in keys:
                cells = []
                for label, _, _ in VARIANTS:
                    b = res[label].get(k)
                    if b is None:
                        cells.append("—")
                    elif k in ref and label != REF:
                        cells.append(f"{b:.2f} ({100 * (b / ref[k] - 1):+.0f}%)")
                    else:
                        cells.append(f"{b:.2f}")
                md.append(f"| `{k[0]}` → `{k[1]}` | " + " | ".join(cells) + " |")
            md.append("")
    (args.out_dir / "q1_q2_item4.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (args.out_dir / "q1_q2_item4.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_dir / 'q1_q2_item4.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact Q1 boundaries and Q2 item 4 corrections on frozen profiles.")
    ap.add_argument("--models", default="mobilenet_v3_large,resnet18")
    ap.add_argument("--layouts", default="nchw,nhwc")
    ap.add_argument("--rtts", default="5,20,50")
    ap.add_argument("--ds", type=float, default=25.0)
    ap.add_argument("--ts", type=float, default=40.0)
    ap.add_argument("--profile-dir", type=Path, default=ROOT / "profiles")
    ap.add_argument("--live-dir", type=Path, default=ROOT / "results" / "q1_q2" / "q2_live_runs")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "q1_q2")
    ap.add_argument("--skip-item4", action="store_true", help="only write the frozen-profile boundaries")
    args = ap.parse_args()

    models = [x.strip() for x in args.models.split(",") if x.strip()]
    layouts = [x.strip() for x in args.layouts.split(",") if x.strip()]
    rtts = [float(x.strip()) for x in args.rtts.split(",") if x.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    write_frozen(args, models, layouts, rtts)
    if not args.skip_item4:
        write_item4(args, models, rtts)


if __name__ == "__main__":
    main()
