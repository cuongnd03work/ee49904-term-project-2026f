#!/usr/bin/env python3
"""
Two follow-ups to run_q2_live.py, same harness and settings (kit split_serve.py --selftest, 1x/1x,
fp32, 20 iterations, 4 threads, RTT 20 ms, NCHW):

  A. high bandwidth: every cut of run_q2_live.CUTS at 50 and 250 Mb/s (the Q1 input boundary
     sits near 36-44 Mb/s under 25x/40x, so the regime above it needs a measurement)
  B. run-to-run spread: mobilenet_v3_large/input and resnet18/layer2 at --rep-bws (default 5, 25, 100 Mb/s),
     --repeats independent runs each (the two configurations behind the largest compute gaps).
     The execution plan (Oct 15) asked for 1, 5, 10, 25, 50, 100 Mb/s x 5 runs:
     --high-bws "" --rep-bws 1,5,10,25,50,100 --repeats 5

    cd split-inference/q2_live
    $SPLIT_VENV/bin/python run_q2_extra.py
    $SPLIT_VENV/bin/python run_q2_extra.py --analyze-only results/<folder>
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import statistics as stats
import sys
from pathlib import Path

from run_q2_live import CUTS, HERE, PY, run

REPEAT_CFG = [("mobilenet_v3_large", "input"), ("resnet18", "layer2")]


def sweep(out, a):
    raw = out / "raw"; raw.mkdir(parents=True, exist_ok=True)
    jobs = [("A", m, c, bw, 1) for m, cs in CUTS.items() for c in cs for bw in a.high_bws]
    jobs += [("B", m, c, bw, k) for m, c in REPEAT_CFG for bw in a.rep_bws for k in range(1, a.repeats + 1)]
    port = 8600
    with open(out / "runs.jsonl", "w") as f:
        for i, (exp, m, c, bw, k) in enumerate(jobs, 1):
            port += 1
            tag = f"{exp}_{m}_{c}_bw{bw:g}_r{k}"
            recs = run([PY, "_live_once.py", "--selftest", "--model", m, "--split", c,
                        "--bandwidth", str(bw), "--rtt", str(a.rtt), "--port", str(port)], raw / f"{tag}.txt")
            for r in recs:
                r.update(exp=exp, rep=k)
                f.write(json.dumps(r) + "\n"); f.flush()
                print(f"[{i}/{len(jobs)}] {tag:<46} meas {r['measured_ms']:8.1f}  pred {r['predicted_ms']:8.1f}  "
                      f"err {r['error_pct']:+7.1f}%  eff {r['eff_bw_mbps']}", flush=True)


def analyze(out):
    rs = [json.loads(l) for l in open(out / "runs.jsonl")]
    meta = json.loads((out / "meta.json").read_text())
    L = ["# Q2 live harness: follow-up runs\n",
         f"- folder: `{out.relative_to(HERE)}`  · created {meta['created']}",
         f"- machine: {meta['machine']}", f"- command: `{meta['command']}`",
         "- harness and settings as `run_q2_live.py`: kit `split_serve.py --selftest`, unmodified; 1x/1x, fp32; "
         "20 iterations (first dropped); stage profile min of 10; 4 threads per process; RTT 20 ms; NCHW\n"]

    A = [r for r in rs if r["exp"] == "A"]
    B = [r for r in rs if r["exp"] == "B"]
    L += [] if not A else ["## A. High bandwidth (50, 250 Mb/s)\n",
          "### Predicted vs measured\n",
          "| model | cut | target Mb/s | effective Mb/s | eff/target | measured | predicted | error |",
          "|---|---|---|---|---|---|---|---|"]
    for r in A:
        L.append(f"| {r['model']} | {r['split']} | {r['bw_target']:g} | {r['eff_bw_mbps']} | "
                 f"{r['eff_bw_mbps'] / r['bw_target'] * 100:.0f}% | {r['measured_ms']:.1f} | {r['predicted_ms']:.1f} | "
                 f"{r['error_pct']:+.1f}% |")
    L += [] if not A else ["", "### Error decomposition (measured − predicted, ms; `ser`/`deser` unmodeled)\n",
          "| model | cut | Mb/s | Δdevice | ser | Δtransfer | ΔRTT | deser | Δremote | total Δ |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in A:
        L.append(f"| {r['model']} | {r['split']} | {r['bw_target']:g} | {r['m_dev_ms'] - r['p_dev_ms']:+.1f} | "
                 f"{r['m_ser_ms']:.1f} | {r['m_transfer_ms'] - r['p_transfer_ms']:+.1f} | {r['m_rtt_ms'] - r['p_rtt_ms']:+.1f} | "
                 f"{r['m_deser_ms']:.1f} | {r['m_remote_ms'] - r['p_remote_ms']:+.1f} | "
                 f"{r['measured_ms'] - r['predicted_ms']:+.1f} |")

    B = [r for r in rs if r["exp"] == "B"]
    L += ["", f"## B. Run-to-run spread ({max(r['rep'] for r in B) if B else 0} independent runs per configuration)\n",
          "Each run is a fresh server + client pair, its own stage profile, and 19 timed requests. "
          "Cells are mean ± sample std over the runs [min – max]; times in ms.\n",
          "| model | cut | Mb/s | runs | measured | predicted | error % | Δdevice | Δremote | ΔRTT | effective Mb/s |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]

    def cell(v):
        sd = stats.stdev(v) if len(v) > 1 else 0.0
        return f"{stats.mean(v):.1f} ± {sd:.1f} [{min(v):.1f} – {max(v):.1f}]"

    for m, c in REPEAT_CFG:
        for bw in sorted({r["bw_target"] for r in B}):
            g = [r for r in B if r["model"] == m and r["split"] == c and r["bw_target"] == bw]
            if not g:
                continue
            L.append(f"| {m} | {c} | {bw:g} | {len(g)} | {cell([r['measured_ms'] for r in g])} | "
                     f"{cell([r['predicted_ms'] for r in g])} | {cell([r['error_pct'] for r in g])} | "
                     f"{cell([r['m_dev_ms'] - r['p_dev_ms'] for r in g])} | "
                     f"{cell([r['m_remote_ms'] - r['p_remote_ms'] for r in g])} | "
                     f"{cell([r['m_rtt_ms'] - r['p_rtt_ms'] for r in g])} | {cell([r['eff_bw_mbps'] for r in g])} |")
    L.append("")
    (out / "tables.md").write_text("\n".join(L))
    print(f"wrote {out / 'tables.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--high-bws", default="50,250")
    ap.add_argument("--rep-bws", default="5,25,100")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--rtt", type=float, default=20.0)
    ap.add_argument("--analyze-only", default=None)
    a = ap.parse_args()
    if a.analyze_only:
        analyze(Path(a.analyze_only).resolve()); return
    a.high_bws = [float(x) for x in a.high_bws.split(",") if x]
    a.rep_bws = [float(x) for x in a.rep_bws.split(",")]
    out = HERE / "results" / datetime.datetime.now().strftime("extra_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    import torch
    (out / "meta.json").write_text(json.dumps({
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "machine": f"{platform.machine()} {platform.platform()}, {os.cpu_count()} cores, torch {torch.__version__}",
        "command": "python run_q2_extra.py " + " ".join(sys.argv[1:])}, indent=1))
    sweep(out, a)
    analyze(out)


if __name__ == "__main__":
    main()
