#!/usr/bin/env python3
"""
Freeze a per-split profile (tx_bytes, dev_ms, ser_ms, deser_ms, remote_ms) into a JSON file,
so every policy evaluation — on any machine, in any run — prices latency with the same numbers.

Why: run_trace_eval.py re-profiles on every run, so Oracle / Best Fixed numbers move between
runs and machines (bicycle_0002 Oracle: 254.3 ms in the progress report, 270.1 ms re-profiled
on another M5). Comparing policies across runs needs one fixed profile.

Two sources:

  # (a) reconstruct the exact profile a past scenario run used, from its *_steps.csv
  #     (fix:<split> rows carry dev_ms*ds, ser_ms, deser_ms, remote_ms/ts and tx_bytes at full precision)
  $SPLIT_VENV/bin/python freeze_profile.py --from-steps ../logs/eval_mobilenet_v3_large_20261120_180250_steps.csv

  # (b) measure a fresh one on this machine with the live harness (same procedure as run_trace_eval.py)
  $SPLIT_VENV/bin/python freeze_profile.py --measure --model resnet18

Output: ../profiles/<model>.json (override with --out).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import platform
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _scenario_factors_from_log(log_path: Path) -> tuple[float, float]:
    """Read '(25.0x/40.0x)' from the run's .log header."""
    text = log_path.read_text(encoding="utf-8")
    m = re.search(r"scenario \(([\d.]+)x/([\d.]+)x\)", text) or \
        re.search(r"Scenario: ([\d.]+)x / ([\d.]+)x", text)
    if not m:
        raise ValueError(f"cannot find scenario factors in {log_path}")
    return float(m.group(1)), float(m.group(2))


def _model_from_log(log_path: Path) -> str:
    m = re.search(r"Model: (\S+)", log_path.read_text(encoding="utf-8"))
    if not m:
        raise ValueError(f"cannot find model name in {log_path}")
    return m.group(1)


def from_steps(steps_csv: Path) -> dict:
    log_path = Path(str(steps_csv).replace("_steps.csv", ".log"))
    ds, ts = _scenario_factors_from_log(log_path)
    model = _model_from_log(log_path)
    prof: dict[str, dict] = {}
    with steps_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["testbed"] != "scenario" or not row["policy"].startswith("fix:"):
                continue
            sp = row["split"]
            if sp in prof:
                continue
            prof[sp] = {
                "tx_bytes": int(row["tx_bytes"]),
                "dev_ms": float(row["dev_ms"]) / ds,
                "ser_ms": float(row["ser_ms"]),
                "deser_ms": float(row["deser_ms"]),
                "remote_ms": float(row["remote_ms"]) * ts,
            }
    if "all_local" not in prof:
        raise ValueError("no fix:all_local rows found — was this run made with --mode fix/both?")
    return {
        "model": model,
        "layout": "NCHW",
        "source": f"reconstructed from {steps_csv.name} (scenario {ds:g}x/{ts:g}x)",
        "splits": prof,
    }


def measure(model: str, channels_last: bool, port: int, repeats: int) -> dict:
    sys.path.insert(0, str(HERE))
    from run_trace_eval import LiveClientSession
    import torch
    threads = max(1, min(4, (os.cpu_count() or 4) // 2))
    s = LiveClientSession(model, False, channels_last, port, threads)
    s.start()
    try:
        prof = s.profile_all_splits(repeats=repeats)
    finally:
        s.close()
    return {
        "model": model,
        "layout": "NHWC" if channels_last else "NCHW",
        "source": f"measured with LiveClientSession.profile_all_splits(repeats={repeats}), "
                  f"threads={threads}, torch {torch.__version__}",
        "splits": prof,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--from-steps", type=Path, help="a scenario *_steps.csv written by run_trace_eval.py")
    g.add_argument("--measure", action="store_true", help="measure a fresh profile on this machine")
    ap.add_argument("--model", default="mobilenet_v3_large")
    ap.add_argument("--channels-last", action="store_true")
    ap.add_argument("--port", type=int, default=8473)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    if a.from_steps:
        data = from_steps(a.from_steps.resolve())
    else:
        data = measure(a.model, a.channels_last, a.port, a.repeats)
    data["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    data["machine"] = f"{platform.machine()} {platform.platform()}"

    out = a.out or (HERE.parent / "profiles" / f"{data['model']}{'_nhwc' if data['layout'] == 'NHWC' else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out}")
    print(f"  {'split':<16}{'tx_bytes':>10}{'dev_ms':>10}{'ser_ms':>9}{'deser_ms':>10}{'remote_ms':>11}")
    for sp, e in data["splits"].items():
        print(f"  {sp:<16}{e['tx_bytes']:>10,}{e['dev_ms']:>10.3f}{e['ser_ms']:>9.3f}"
              f"{e['deser_ms']:>10.3f}{e['remote_ms']:>11.3f}")


if __name__ == "__main__":
    main()
