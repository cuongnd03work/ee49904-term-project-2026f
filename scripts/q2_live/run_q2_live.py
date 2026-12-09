#!/usr/bin/env python3
"""Q2 live-harness sweep: predicted (split_bench model) vs measured (split_serve.py) at 1x/1x, fp32.

Each configuration invokes the unmodified `starter/split_serve.py --selftest` via `_live_once.py`.
Requires PyTorch / torchvision (`pip install -r requirements.txt`).

Usage:
    python3 scripts/q2_live/run_q2_live.py
    python3 scripts/q2_live/run_q2_live.py --analyze-only results/q1_q2/q2_live_runs/<folder>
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
ROOT = HERE.parents[1]
PY = sys.executable

CUTS = {
    "mobilenet_v3_large": ["input", "features2_4", "features4_7"],
    "resnet18": ["input", "layer2", "layer3"],
}


def run(cmd: list[str], log: Path) -> list[dict]:
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    log.write_text(p.stdout + ("\n[stderr]\n" + p.stderr if p.stderr.strip() else ""), encoding="utf-8")
    if p.returncode:
        print(f"  !! exit {p.returncode}: {log.name}")
    return [json.loads(line[7:]) for line in p.stdout.splitlines() if line.startswith("Q2JSON ")]


def sweep(out: Path, a: argparse.Namespace) -> None:
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    port = 8500
    print("calibrate ...", flush=True)
    run([PY, str(ROOT / "starter" / "split_serve.py"), "--selftest", "--calibrate", "--port", str(port)], out / "calibrate.txt")
    print((out / "calibrate.txt").read_text(encoding="utf-8"))
    jobs = []
    for layout in ["NCHW", "NHWC"]:
        for model, cuts in CUTS.items():
            jobs.append((model, "all_local", a.bws[0], layout))
            for c in cuts:
                for bw in a.bws:
                    jobs.append((model, c, bw, layout))
    with (out / "runs.jsonl").open("w", encoding="utf-8") as f:
        for i, (model, c, bw, layout) in enumerate(jobs, 1):
            port += 1
            cmd = [
                PY, str(HERE / "_live_once.py"), "--selftest", "--model", model, "--split", c,
                "--bandwidth", str(bw), "--rtt", str(a.rtt), "--port", str(port),
            ]
            if layout == "NHWC":
                cmd.append("--channels-last")
            tag = f"{model}_{c}_{layout}" + ("" if c == "all_local" else f"_bw{bw:g}")
            recs = run(cmd, raw / f"{tag}.txt")
            for r in recs:
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(
                    f"[{i}/{len(jobs)}] {tag:<44} meas {r['measured_ms']:8.1f}  pred {r['predicted_ms']:8.1f}  "
                    f"err {r['error_pct']:+7.1f}%  eff {r['eff_bw_mbps']}",
                    flush=True,
                )


def analyze(out: Path) -> None:
    rs = [json.loads(line) for line in (out / "runs.jsonl").open(encoding="utf-8")]
    for r in rs:
        if r["split"] == "all_local":
            r["m_dev_ms"] = r["measured_ms"]
    keys = [k for k in rs[0] if not isinstance(rs[0][k], dict)]
    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rs)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    lines = [
        "# Q2 Live Harness: Predicted vs Measured\n",
        f"- folder: `{out.name}`  · created {meta['created']}",
        f"- machine: {meta['machine']}",
        f"- command: `{meta['command']}`",
        f"- harness: unmodified `starter/split_serve.py --selftest`; 1x/1x, fp32; 20 iterations (first dropped); RTT target {meta['rtt']} ms\n",
    ]
    if (out / "calibrate.txt").exists():
        lines += ["## 1. Pacer calibration\n", "```", (out / "calibrate.txt").read_text(encoding="utf-8").strip(), "```\n"]

    for layout in ["NCHW", "NHWC"]:
        lines += [
            f"## 2. Predicted vs measured ({layout})\n",
            "| model | cut | target Mb/s | effective Mb/s | eff/target | measured | predicted | error |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in rs:
            if r["layout"] != layout:
                continue
            eff = r["eff_bw_mbps"]
            ratio = f"{eff / r['bw_target'] * 100:.0f}%" if eff else "-"
            lines.append(
                f"| {r['model']} | {r['split']} | {r['bw_target'] if r['bytes_predicted'] else '-'} | "
                f"{eff if eff else '-'} | {ratio} | "
                f"{r['measured_ms']:.1f} | {r['predicted_ms']:.1f} | {r['error_pct']:+.1f}% |"
            )
        lines.append("")

        lines += [
            f"## 3. Error decomposition ({layout})\n",
            "| model | cut | Mb/s | d_device | ser | d_transfer | d_RTT | deser | d_remote | total_d | bytes_d |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in rs:
            if r["layout"] != layout:
                continue
            d = lambda m, p: r[m] - r[p]  # noqa: E731
            tot = r["measured_ms"] - r["predicted_ms"]
            lines.append(
                f"| {r['model']} | {r['split']} | {r['bw_target'] if r['bytes_predicted'] else '-'} | "
                f"{d('m_dev_ms', 'p_dev_ms'):+.1f} | {r['m_ser_ms']:.1f} | {d('m_transfer_ms', 'p_transfer_ms'):+.1f} | "
                f"{d('m_rtt_ms', 'p_rtt_ms'):+.1f} | {r['m_deser_ms']:.1f} | {d('m_remote_ms', 'p_remote_ms'):+.1f} | "
                f"{tot:+.1f} | {r['bytes_measured'] - r['bytes_predicted']:+,} |"
            )
        lines.append("")

    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out / 'tables.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bws", default="5,25,100")
    ap.add_argument("--rtt", type=float, default=20.0)
    ap.add_argument("--analyze-only", default=None)
    a = ap.parse_args()
    a.bws = [float(x) for x in a.bws.split(",")]
    if a.analyze_only:
        analyze(Path(a.analyze_only).resolve())
        return
    out = ROOT / "results" / "q1_q2" / "q2_live_runs" / datetime.datetime.now().strftime("live_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    import torch

    (out / "meta.json").write_text(
        json.dumps(
            {
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "machine": f"{platform.machine()} {platform.platform()}, {os.cpu_count()} cores, torch {torch.__version__}",
                "command": "python3 scripts/q2_live/run_q2_live.py " + " ".join(sys.argv[1:]),
                "rtt": a.rtt,
                "bws": a.bws,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    sweep(out, a)
    analyze(out)


if __name__ == "__main__":
    main()
