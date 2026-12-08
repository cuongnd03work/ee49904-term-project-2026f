#!/usr/bin/env python3
"""
Q2 live-harness sweep: predicted (split_bench model) vs measured (split_serve.py) at 1x/1x, fp32.

Each configuration is one run of the kit's split_serve.py --selftest (unmodified), launched through
_live_once.py, which also records the predicted side term by term. The kit's defaults are kept:
20 iterations (first discarded), stage profile = min of 10 repeats, --selftest pins 4 threads
per process on a 10-core M5.

    cd split-inference/q2_live
    $SPLIT_VENV/bin/python run_q2_live.py                 # full sweep (~15 min)
    $SPLIT_VENV/bin/python run_q2_live.py --analyze-only results/<folder>

Output: results/<timestamp>/  raw/*.txt (kit output per run), calibrate.txt, runs.jsonl,
runs.csv, tables.md
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

CUTS = {"mobilenet_v3_large": ["input", "features2_4", "features4_7"],
        "resnet18": ["input", "layer2", "layer3"]}


def run(cmd, log):
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    log.write_text(p.stdout + ("\n[stderr]\n" + p.stderr if p.stderr.strip() else ""))
    if p.returncode:
        print(f"  !! exit {p.returncode}: {log.name}")
    return [json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith("Q2JSON ")]


def sweep(out, a):
    raw = out / "raw"; raw.mkdir(parents=True, exist_ok=True)
    port = 8500
    print("calibrate ...", flush=True)
    run([PY, "../starter/split_serve.py", "--selftest", "--calibrate", "--port", str(port)], out / "calibrate.txt")
    print((out / "calibrate.txt").read_text())
    jobs = []
    for layout in ["NCHW", "NHWC"]:
        for model, cuts in CUTS.items():
            jobs.append((model, "all_local", a.bws[0], layout))
            for c in cuts:
                for bw in a.bws:
                    jobs.append((model, c, bw, layout))
    with open(out / "runs.jsonl", "w") as f:
        for i, (model, c, bw, layout) in enumerate(jobs, 1):
            port += 1
            cmd = [PY, "_live_once.py", "--selftest", "--model", model, "--split", c,
                   "--bandwidth", str(bw), "--rtt", str(a.rtt), "--port", str(port)]
            if layout == "NHWC":
                cmd.append("--channels-last")
            tag = f"{model}_{c}_{layout}" + ("" if c == "all_local" else f"_bw{bw:g}")
            recs = run(cmd, raw / f"{tag}.txt")
            for r in recs:
                f.write(json.dumps(r) + "\n"); f.flush()
                print(f"[{i}/{len(jobs)}] {tag:<44} meas {r['measured_ms']:8.1f}  pred {r['predicted_ms']:8.1f}  "
                      f"err {r['error_pct']:+7.1f}%  eff {r['eff_bw_mbps']}", flush=True)


def analyze(out):
    rs = [json.loads(l) for l in open(out / "runs.jsonl")]
    for r in rs:   # the kit's report() gets device = 0 for all_local; its measured total is all device compute
        if r["split"] == "all_local":
            r["m_dev_ms"] = r["measured_ms"]
    keys = [k for k in rs[0] if not isinstance(rs[0][k], dict)]
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rs)
    meta = json.loads((out / "meta.json").read_text())
    L = [f"# Q2 live harness: predicted vs measured\n",
         f"- folder: `{out.relative_to(HERE)}`  · created {meta['created']}",
         f"- machine: {meta['machine']}",
         f"- command: `{meta['command']}`",
         f"- harness: kit `split_serve.py --selftest`, unmodified; 1x/1x, fp32; 20 iterations (first dropped, mean of 19); "
         f"stage profile = min of 10 repeats; 4 threads per process (kit auto-pin); RTT target {meta['rtt']} ms",
         "- predicted = splitlib.total_latency_s = device stages + bytes/bandwidth + RTT + remote stages "
         "(stage times from the same run's profile_stages)\n"]

    L += ["## 1. Pacer calibration (reference, not a ceiling)\n", "```",
          (out / "calibrate.txt").read_text().strip(), "```\n"]

    for layout in ["NCHW", "NHWC"]:
        L += [f"## 2. Predicted vs measured, {layout}\n",
              "All times in ms. Error = (measured − predicted) / predicted.\n",
              "| model | cut | target Mb/s | effective Mb/s | eff/target | measured | predicted | error |",
              "|---|---|---|---|---|---|---|---|"]
        for r in rs:
            if r["layout"] != layout:
                continue
            eff = r["eff_bw_mbps"]
            ratio = "%.0f%%" % (eff / r["bw_target"] * 100) if eff else "—"
            L.append(f"| {r['model']} | {r['split']} | {r['bw_target'] if r['bytes_predicted'] else '—'} | "
                     f"{eff if eff else '—'} | {ratio} | "
                     f"{r['measured_ms']:.1f} | {r['predicted_ms']:.1f} | {r['error_pct']:+.1f}% |")
        L.append("")

        L += [f"## 3. Error decomposition, {layout}\n",
              "Measured term − predicted term, ms. `ser` and `deser` have no counterpart in the model (predicted 0). "
              "`transfer` is what the kit derives as wire − RTT − remote − deser, so it also holds the response, "
              "pickling and socket time. `bytes Δ` = bytes sent − numel×4.\n",
              "| model | cut | Mb/s | Δdevice | ser | Δtransfer | ΔRTT | deser | Δremote | total Δ | bytes Δ |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            if r["layout"] != layout:
                continue
            d = lambda m, p: r[m] - r[p]
            tot = r["measured_ms"] - r["predicted_ms"]
            L.append(f"| {r['model']} | {r['split']} | {r['bw_target'] if r['bytes_predicted'] else '—'} | "
                     f"{d('m_dev_ms', 'p_dev_ms'):+.1f} | {r['m_ser_ms']:.1f} | {d('m_transfer_ms', 'p_transfer_ms'):+.1f} | "
                     f"{d('m_rtt_ms', 'p_rtt_ms'):+.1f} | {r['m_deser_ms']:.1f} | {d('m_remote_ms', 'p_remote_ms'):+.1f} | "
                     f"{tot:+.1f} | {r['bytes_measured'] - r['bytes_predicted']:+,} |")
        L.append("")

    L += ["## 4. Stage profile, NCHW vs NHWC\n",
          "Per-stage time, ms: minimum over all runs of that model and layout (each run profiles 10 repeats, keeps the min). "
          "This is the profile the kit's prediction uses.\n"]
    for model in CUTS:
        st = {}
        for layout in ["NCHW", "NHWC"]:
            runs = [r for r in rs if r["model"] == model and r["layout"] == layout]
            st[layout] = {n: min(r["stage_ms"][n] for r in runs) for n in runs[0]["stage_ms"]}
        L += [f"### {model}\n", "| stage | NCHW | NHWC | NHWC/NCHW |", "|---|---|---|---|"]
        for n in st["NCHW"]:
            L.append(f"| {n} | {st['NCHW'][n]:.3f} | {st['NHWC'][n]:.3f} | {st['NHWC'][n] / st['NCHW'][n]:.2f} |")
        a, b = sum(st["NCHW"].values()), sum(st["NHWC"].values())
        L += [f"| **sum** | **{a:.3f}** | **{b:.3f}** | **{b / a:.2f}** |", ""]
        dv = {lay: {r["split"]: r["m_dev_ms"] for r in rs if r["model"] == model and r["layout"] == lay}
              for lay in ["NCHW", "NHWC"]}
        L += ["Measured device compute in the live loop (ms, mean of 19 requests; for split cuts, the highest-bandwidth run):\n",
              "| cut | NCHW | NHWC |", "|---|---|---|"]
        for c in ["all_local"] + CUTS[model]:
            L.append(f"| {c} | {dv['NCHW'].get(c, float('nan')):.1f} | {dv['NHWC'].get(c, float('nan')):.1f} |")
        L.append("")

    L += ["## 5. Predicted optimal cut: NCHW vs NHWC stage profile\n",
          "Kit prediction formula with the stage minima of section 4 and fp32 bytes (numel×4), RTT 20 ms. "
          "1x/1x is what the harness runs; 25x/40x is the team scenario (device slowdown / tail speedup, an assumption).\n"]
    for model in CUTS:
        r0 = next(r for r in rs if r["model"] == model)
        names = list(r0["stage_ms"]); numel = r0["numels"]; in_n = r0["in_numel"]
        st = {lay: {n: min(r["stage_ms"][n] for r in rs if r["model"] == model and r["layout"] == lay) for n in names}
              for lay in ["NCHW", "NHWC"]}
        cuts = ["input"] + names[:-1] + ["all_local"]

        def pred(lay, c, bw, ds, ts):
            t = [st[lay][n] for n in names]
            if c == "all_local":
                return sum(t) * ds
            k = -1 if c == "input" else names.index(c)
            nb = (in_n if c == "input" else numel[c]) * 4
            return sum(t[:k + 1]) * ds + nb * 8 / (bw * 1e6) * 1000 + 20.0 + sum(t[k + 1:]) / ts

        L += [f"### {model}\n", "| Mb/s | 1x/1x NCHW | 1x/1x NHWC | 25x/40x NCHW | 25x/40x NHWC |", "|---|---|---|---|---|"]
        for bw in [1, 2, 5, 10, 25, 50, 100, 250]:
            cell = []
            for ds, ts in [(1, 1), (25, 40)]:
                for lay in ["NCHW", "NHWC"]:
                    best = min(cuts, key=lambda c: pred(lay, c, bw, ds, ts))
                    cell.append(f"{best} ({pred(lay, best, bw, ds, ts):.1f})")
            L.append(f"| {bw} | " + " | ".join(cell) + " |")
        L.append("")

    (out / "tables.md").write_text("\n".join(L))
    print(f"wrote {out / 'tables.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bws", default="5,25,100")
    ap.add_argument("--rtt", type=float, default=20.0)
    ap.add_argument("--analyze-only", default=None)
    a = ap.parse_args()
    a.bws = [float(x) for x in a.bws.split(",")]
    if a.analyze_only:
        analyze(Path(a.analyze_only).resolve()); return
    out = HERE / "results" / datetime.datetime.now().strftime("live_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    import torch
    (out / "meta.json").write_text(json.dumps({
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "machine": f"{platform.machine()} {platform.platform()}, {os.cpu_count()} cores, torch {torch.__version__}",
        "command": "python run_q2_live.py " + " ".join(sys.argv[1:]), "rtt": a.rtt, "bws": a.bws}, indent=1))
    sweep(out, a)
    analyze(out)


if __name__ == "__main__":
    main()
