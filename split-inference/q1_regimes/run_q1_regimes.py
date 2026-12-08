#!/usr/bin/env python3
"""
Q1 regime boundaries (kit split_bench.py, 25x/40x scenario) and Q2 item 4 (the same boundaries after
putting the live-harness measurements back into the scenario model).

Step 1  runs the kit's split_bench.py, unmodified, twice (NCHW and --channels-last):
        threads 4, --device-slowdown 25 --tail-speedup 40, fp32, RTT 5/20/50 ms,
        bandwidth 0.5 ... 500 Mb/s (three decades).
Step 2  turns each cut into a line in x = 1/bandwidth:  T = C + k·x
           C = device_ms + remote_ms (+ RTT when something is sent),  k = bytes·8/1000
        (split_bench's own columns: remote_ms = total_ms − device_ms − link_ms), takes the lower envelope
        and solves each crossing exactly. A boundary is the bandwidth where the winner changes.
Step 3  re-solves the boundaries with each correction measured in q2_live (see CORRECTIONS below).

    cd split-inference/q1_regimes
    $SPLIT_VENV/bin/python run_q1_regimes.py                  # ~1 min
    $SPLIT_VENV/bin/python run_q1_regimes.py --analyze-only results/<folder>
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DS, TS = 25.0, 40.0
RTTS = [5.0, 20.0, 50.0]
BWS = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500]
MODELS = ["mobilenet_v3_large", "resnet18"]
LIVE = [REPO / "q2_live/results/live_20261203_105201/runs.jsonl",
        REPO / "q2_live/results/extra_20261203_143817/runs.jsonl"]


# ------------------------------------------------------------------ step 1
def bench(out, py):
    for lay, extra in [("NCHW", []), ("NHWC", ["--channels-last"])]:
        cmd = [py, str(REPO / "starter/split_bench.py"), "--models", ",".join(MODELS),
               "--bandwidth", ",".join(f"{b:g}" for b in BWS), "--rtt", ",".join(f"{r:g}" for r in RTTS),
               "--device-slowdown", f"{DS:g}", "--tail-speedup", f"{TS:g}", "--threads", "4",
               "--out", str(out / f"bench_{lay}.csv")] + extra
        p = subprocess.run(cmd, capture_output=True, text=True)
        (out / f"bench_{lay}.txt").write_text("$ " + " ".join(cmd[1:]) + "\n\n" + p.stdout + p.stderr)
        if p.returncode:
            sys.exit(p.stderr)


def lines_from_bench(path, model, rtt):
    """cut -> dict(dev, rem, bytes) at scenario scale, from split_bench's CSV (any bandwidth row)."""
    rows = [r for r in csv.DictReader(open(path)) if r["model"] == model and float(r["rtt_ms"]) == rtt]
    bw0 = float(rows[0]["bandwidth_mbps"])
    out = {}
    for r in rows:
        if float(r["bandwidth_mbps"]) != bw0:
            continue
        dev, link, tot = float(r["device_ms"]), float(r["link_ms"]), float(r["total_ms"])
        out[r["split"]] = {"dev": dev, "rem": tot - dev - link, "bytes": int(r["tx_bytes"])}
    return out


# ------------------------------------------------------------------ measured corrections (q2_live)
def measured():
    rs = [json.loads(l) for p in LIVE for l in open(p)]
    off = [r for r in rs if r["bytes_predicted"]]
    c_tr = [r["m_transfer_ms"] - r["bytes_measured"] * 8 / (r["bw_target"] * 1e3) for r in off]
    m = {"hdr_bytes": st.median(r["bytes_measured"] - r["bytes_predicted"] for r in off),
         "tr_fixed_ms": st.median(c_tr), "tr_fixed_iqr": st.quantiles(c_tr, n=4),
         "rtt_over_ms": st.median(r["m_rtt_ms"] - r["p_rtt_ms"] for r in off),
         "n_runs": len(off), "serdes": {}, "ratio": {}}
    for model in MODELS:
        team = json.loads((REPO / f"profiles/{model}.json").read_text())["splits"]
        sd = {}
        for c, v in team.items():
            g = [r for r in off if r["model"] == model and r["split"] == c and r["layout"] == "NCHW"]
            if g:
                sd[c] = (st.median(r["m_ser_ms"] for r in g), st.median(r["m_deser_ms"] for r in g), f"live median, n={len(g)}")
            else:
                sd[c] = (v["ser_ms"], v["deser_ms"], "team profile (live harness)")
        m["serdes"][model] = sd
        nchw = [r for r in off if r["model"] == model and r["layout"] == "NCHW"]
        m["ratio"][model] = {
            "dev": st.median(r["m_dev_ms"] / r["p_dev_ms"] for r in nchw if r["p_dev_ms"] > 0),
            "rem": st.median(r["m_remote_ms"] / r["p_remote_ms"] for r in nchw if r["p_remote_ms"] > 0)}
        m.setdefault("delta", {})[model] = {
            "dev": st.median(r["m_dev_ms"] - r["p_dev_ms"] for r in nchw if r["p_dev_ms"] > 0),
            "rem": st.median(r["m_remote_ms"] - r["p_remote_ms"] for r in nchw if r["p_remote_ms"] > 0)}
    return m


# ------------------------------------------------------------------ envelope
def envelope(cuts, rtt, lo=0.1, hi=1000.0, n=20000):
    """cuts: name -> (C, k). Returns [(bw_boundary, winner_below, winner_above)], winners at lo and hi."""
    def best(bw):
        return min(cuts, key=lambda c: cuts[c][0] + cuts[c][1] / bw)
    grid = [lo * (hi / lo) ** (i / n) for i in range(n + 1)]
    out, prev = [], best(grid[0])
    for bw in grid[1:]:
        w = best(bw)
        if w != prev:
            (c1, k1), (c2, k2) = cuts[prev], cuts[w]
            x = (c2 - c1) / (k1 - k2)            # 1/bw where the lines cross
            out.append((1 / x, prev, w))
            prev = w
    return out, best(lo), best(hi)


def make_cuts(L, rtt, corr, m, model):
    """Apply a correction set to the base lines. corr: set of names."""
    cuts = {}
    r = m["ratio"][model]
    for c, v in L.items():
        dev, rem, nb = v["dev"], v["rem"], v["bytes"]
        # live-loop compute gap: measured only on offloading requests (all_local in the live loop ran
        # back to back and matched its profile within +0.7 / +0.9 ms), so all_local is left as is
        if c != "all_local" and "compute_x" in corr:
            dev, rem = dev * r["dev"], rem * r["rem"]
        if c != "all_local" and "compute_add" in corr:
            d = m["delta"][model]
            dev, rem = dev + (d["dev"] if dev > 0 else 0.0), rem + (d["rem"] if rem > 0 else 0.0)
        if c == "all_local":
            cuts[c] = (dev, 0.0); continue
        C = dev + rem + rtt
        if "transfer" in corr:
            nb += m["hdr_bytes"]; C += m["tr_fixed_ms"]
        if "serdes" in corr:
            s, d, _ = m["serdes"][model][c]; C += s + d
        if "rtt" in corr:
            C += m["rtt_over_ms"]
        cuts[c] = (C, nb * 8 / 1e3)
    return cuts


VARIANTS = [  # (label, layout, corrections)
    ("baseline (kit model)", "NCHW", set()),
    ("+ payload & transfer overhead", "NCHW", {"transfer"}),
    ("+ ser / deser", "NCHW", {"serdes"}),
    ("+ RTT overshoot", "NCHW", {"rtt"}),
    ("all three", "NCHW", {"transfer", "serdes", "rtt"}),
    ("NHWC profile", "NHWC", set()),
    ("NHWC + all three", "NHWC", {"transfer", "serdes", "rtt"}),
    ("sens.: compute gap ×ratio", "NCHW", {"transfer", "serdes", "rtt", "compute_x"}),
    ("sens.: compute gap +ms", "NCHW", {"transfer", "serdes", "rtt", "compute_add"}),
]


def fmt_bw(b):
    return f"{b:.2f}" if b < 10 else f"{b:.1f}"


def analyze(out):
    m = measured()
    (out / "corrections.json").write_text(json.dumps(m, indent=1, default=str))
    L = ["# Q1 regime boundaries and Q2 item 4 (boundary correction)\n",
         f"- folder: `{out.relative_to(HERE)}`",
         f"- scenario: device slowdown {DS:g}x, tail speedup {TS:g}x (team assumption), fp32, 4 threads, M5",
         "- step 1: kit `split_bench.py` unmodified, NCHW and `--channels-last`; commands and stage tables in `bench_*.txt`",
         "- boundaries solved exactly from split_bench's per-cut device / remote / bytes "
         "(T = device + bytes/bandwidth + RTT + remote; all_local = device only), searched over 0.1–1000 Mb/s\n"]

    # ---------------- Q1
    L += ["## Q1. Optimal cut per bandwidth (kit model, NCHW)\n"]
    for model in MODELS:
        L += [f"### {model}\n", "| Mb/s | " + " | ".join(f"RTT {r:g} ms" for r in RTTS) + " |",
              "|---|" + "---|" * len(RTTS)]
        rows = list(csv.DictReader(open(out / "bench_NCHW.csv")))
        for bw in BWS:
            cells = []
            for rtt in RTTS:
                g = [r for r in rows if r["model"] == model and float(r["rtt_ms"]) == rtt and float(r["bandwidth_mbps"]) == bw]
                b = min(g, key=lambda r: float(r["total_ms"]))
                cells.append(f"{b['split']} ({float(b['total_ms']):.1f})")
            L.append(f"| {bw:g} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## Q1. Regime boundaries and the dominant term (kit model, NCHW)\n",
          "Below a boundary the lower-bandwidth winner (later cut, fewer bytes) wins. Above it the earlier cut wins. "
          "ΔC = Δdevice − extra remote (− RTT when leaving all_local): what the earlier cut saves before transfer (ms). Δbytes = extra bytes it sends. "
          "Boundary = Δbytes·8 / ΔC. At the boundary the extra transfer time equals ΔC.\n",
          "| model | RTT | boundary Mb/s | below → above | Δdevice (ms) | extra remote (ms) | ΔC (ms) | Δbytes | reading |",
          "|---|---|---|---|---|---|---|---|---|"]
    for model in MODELS:
        for rtt in RTTS:
            Lb = lines_from_bench(out / "bench_NCHW.csv", model, rtt)
            cuts = make_cuts(Lb, rtt, set(), m, model)
            bnds, w_lo, w_hi = envelope(cuts, rtt)
            if not bnds:
                L.append(f"| {model} | {rtt:g} | — | {w_lo} everywhere | | | | | |")
            for bw, a, b in bnds:
                va, vb = Lb[a], Lb[b]
                ddev = va["dev"] - vb["dev"]
                drem = vb["rem"] - va["rem"]
                dC = cuts[a][0] - cuts[b][0]
                dB = vb["bytes"] - va["bytes"]
                if a == "all_local":
                    why = f"offloading starts: device compute saved ({ddev:.0f} ms) outweighs RTT + transfer"
                else:
                    why = f"device time saved ({ddev:.1f} ms) vs {dB / 1e3:.0f} kB more to send"
                L.append(f"| {model} | {rtt:g} | **{fmt_bw(bw)}** | {a} → {b} | {ddev:.1f} | {drem:.1f} | {dC:.1f} | "
                         f"{dB:+,} | {why} |")
    L.append("")

    # ---------------- item 4
    L += ["## Q2 item 4. Corrections measured in q2_live\n",
          "| correction | value | source |", "|---|---|---|",
          f"| payload header | +{m['hdr_bytes']:.0f} bytes per request | bytes sent − numel×4, identical in all {m['n_runs']} offloading runs |",
          f"| transfer overhead | +{m['tr_fixed_ms']:.2f} ms per request (IQR {m['tr_fixed_iqr'][0]:.2f}–{m['tr_fixed_iqr'][2]:.2f}) | "
          f"median of measured transfer − bytes·8/target, {m['n_runs']} runs. With the header it reproduces the effective-bandwidth shortfall |",
          f"| RTT overshoot | +{m['rtt_over_ms']:.2f} ms | median measured RTT − target. **Emulator artifact**: a real link's RTT is whatever it is |",
          "| ser / deser | per cut, 0.1–1.1 ms each | live median where measured, team profile (also live harness) elsewhere; unscaled, as in the policy evaluation |",
          "| NHWC profile | kit `split_bench.py --channels-last` | `bench_NHWC.txt` |",
          "| live-loop compute gap, as a ratio (sensitivity) | " + "; ".join(
              f"{mo}: device ×{m['ratio'][mo]['dev']:.2f}, remote ×{m['ratio'][mo]['rem']:.2f}" for mo in MODELS) +
          " | median measured/predicted over NCHW live runs; scaled with the scenario (×25 / ÷40 applies to the inflated time) |",
          "| live-loop compute gap, as fixed ms (sensitivity) | " + "; ".join(
              f"{mo}: device +{m['delta'][mo]['dev']:.1f} ms, remote +{m['delta'][mo]['rem']:.1f} ms" for mo in MODELS) +
          " | median measured − predicted over NCHW live runs; added unscaled, as if it were a wake-up cost |",
          "",
          "Both compute-gap variants apply to offloading cuts only and are kept out of 'all three': the cause is "
          "unverified, the gap shrinks with idle time (q2_live), and the two readings bracket how it would carry "
          "over to the scenario.",
          ""]

    for rtt in RTTS:
        L += [f"### Boundaries after correction, RTT {rtt:g} ms\n",
              "Cells: boundary in Mb/s (shift vs baseline). — = this boundary does not exist in that variant.\n"]
        for model in MODELS:
            res = {}
            for lab, lay, corr in VARIANTS:
                Lb = lines_from_bench(out / f"bench_{lay}.csv", model, rtt)
                bnds, _, _ = envelope(make_cuts(Lb, rtt, corr, m, model), rtt)
                res[lab] = {(a, b): bw for bw, a, b in bnds}
            keys = []
            for lab, _, _ in VARIANTS:
                for k in res[lab]:
                    if k not in keys:
                        keys.append(k)
            base = res[VARIANTS[0][0]]
            L += [f"**{model}**\n", "| boundary | " + " | ".join(l for l, _, _ in VARIANTS) + " |",
                  "|---|" + "---|" * len(VARIANTS)]
            for k in keys:
                cells = []
                for lab, _, _ in VARIANTS:
                    v = res[lab].get(k)
                    if v is None:
                        cells.append("—")
                    elif lab == VARIANTS[0][0] or k not in base:
                        cells.append(fmt_bw(v))
                    else:
                        cells.append(f"{fmt_bw(v)} ({(v - base[k]) / base[k] * 100:+.0f}%)")
                L.append(f"| {k[0]} → {k[1]} | " + " | ".join(cells) + " |")
            L.append("")

    (out / "tables.md").write_text("\n".join(L))
    print(f"wrote {out / 'tables.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze-only", default=None)
    a = ap.parse_args()
    if a.analyze_only:
        analyze(Path(a.analyze_only).resolve()); return
    out = HERE / "results" / datetime.datetime.now().strftime("q1_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    bench(out, sys.executable)
    analyze(out)


if __name__ == "__main__":
    main()
