#!/usr/bin/env python3
"""Follow-up Q2 live-harness measurements: high bandwidths (A) and multi-run spread (B).

Usage:
    python3 scripts/q2_live/run_q2_extra.py --high-bws "" --rep-bws 1,5,10,25,50,100 --repeats 5
    python3 scripts/q2_live/run_q2_extra.py --analyze-only results/q1_q2/q2_live_runs/<folder>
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_q2_live import CUTS, PY, ROOT, run  # noqa: E402

REPEAT_CFG = [("mobilenet_v3_large", "input"), ("resnet18", "layer2")]


def sweep(out: Path, a: argparse.Namespace) -> None:
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    jobs = [("A", m, c, bw, 1) for m, cs in CUTS.items() for c in cs for bw in a.high_bws]
    jobs += [("B", m, c, bw, k) for m, c in REPEAT_CFG for bw in a.rep_bws for k in range(1, a.repeats + 1)]
    port = 8600
    with (out / "runs.jsonl").open("w", encoding="utf-8") as f:
        for i, (exp, m, c, bw, k) in enumerate(jobs, 1):
            port += 1
            tag = f"{exp}_{m}_{c}_bw{bw:g}_r{k}"
            recs = run(
                [
                    PY, str(HERE / "_live_once.py"), "--selftest", "--model", m, "--split", c,
                    "--bandwidth", str(bw), "--rtt", str(a.rtt), "--port", str(port),
                ],
                raw / f"{tag}.txt",
            )
            for r in recs:
                r.update(exp=exp, rep=k)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(
                    f"[{i}/{len(jobs)}] {tag:<46} meas {r['measured_ms']:8.1f}  pred {r['predicted_ms']:8.1f}  "
                    f"err {r['error_pct']:+7.1f}%  eff {r['eff_bw_mbps']}",
                    flush=True,
                )


def analyze(out: Path) -> None:
    rs = [json.loads(line) for line in (out / "runs.jsonl").open(encoding="utf-8")]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    lines = [
        "# Q2 Live Harness: Follow-up Runs\n",
        f"- folder: `{out.name}`  · created {meta['created']}",
        f"- machine: {meta['machine']}",
        f"- command: `{meta['command']}`\n",
    ]
    A = [r for r in rs if r.get("exp") == "A"]
    B = [r for r in rs if r.get("exp") == "B"]
    if A:
        lines += [
            "## A. High bandwidth\n",
            "| model | cut | target Mb/s | effective Mb/s | eff/target | measured | predicted | error |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in A:
            lines.append(
                f"| {r['model']} | {r['split']} | {r['bw_target']:g} | {r['eff_bw_mbps']} | "
                f"{r['eff_bw_mbps'] / r['bw_target'] * 100:.0f}% | {r['measured_ms']:.1f} | "
                f"{r['predicted_ms']:.1f} | {r['error_pct']:+.1f}% |"
            )

    lines += [
        "",
        f"## B. Run-to-run spread ({max(r['rep'] for r in B) if B else 0} independent runs per configuration)\n",
        "| model | cut | Mb/s | runs | measured | predicted | error % | d_device | d_remote | d_RTT | effective Mb/s |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def cell(v: list[float]) -> str:
        sd = stats.stdev(v) if len(v) > 1 else 0.0
        return f"{stats.mean(v):.1f} +/- {sd:.1f} [{min(v):.1f} - {max(v):.1f}]"

    for m, c in REPEAT_CFG:
        for bw in sorted({r["bw_target"] for r in B}):
            g = [r for r in B if r["model"] == m and r["split"] == c and r["bw_target"] == bw]
            if not g:
                continue
            lines.append(
                f"| {m} | {c} | {bw:g} | {len(g)} | {cell([r['measured_ms'] for r in g])} | "
                f"{cell([r['predicted_ms'] for r in g])} | {cell([r['error_pct'] for r in g])} | "
                f"{cell([r['m_dev_ms'] - r['p_dev_ms'] for r in g])} | "
                f"{cell([r['m_remote_ms'] - r['p_remote_ms'] for r in g])} | "
                f"{cell([r['m_rtt_ms'] - r['p_rtt_ms'] for r in g])} | {cell([r['eff_bw_mbps'] for r in g])} |"
            )
    lines.append("")
    (out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out / 'tables.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--high-bws", default="50,250")
    ap.add_argument("--rep-bws", default="5,25,100")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--rtt", type=float, default=20.0)
    ap.add_argument("--analyze-only", default=None)
    a = ap.parse_args()
    if a.analyze_only:
        analyze(Path(a.analyze_only).resolve())
        return
    a.high_bws = [float(x) for x in a.high_bws.split(",") if x]
    a.rep_bws = [float(x) for x in a.rep_bws.split(",")]
    out = ROOT / "results" / "q1_q2" / "q2_live_runs" / datetime.datetime.now().strftime("extra_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    import torch

    (out / "meta.json").write_text(
        json.dumps(
            {
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "machine": f"{platform.machine()} {platform.platform()}, {os.cpu_count()} cores, torch {torch.__version__}",
                "command": "python3 scripts/q2_live/run_q2_extra.py " + " ".join(sys.argv[1:]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    sweep(out, a)
    analyze(out)


if __name__ == "__main__":
    main()
