#!/usr/bin/env python3
"""Measure partition-switch cost when device and server each hold only their own partition.

Three preparation modes are timed per target cut (device and server separately):
  - preload: every partition already resident in memory (eager)
  - reload:  per-cut module loaded via `torch.load` from disk / page cache
  - script:  weights in memory, compiled via `torch.jit.trace + torch.jit.freeze`

Requires PyTorch / torchvision (`pip install -r requirements.txt`).

Usage:
    python3 scripts/measure_partition_switch.py --models mobilenet_v3_large,resnet18 --n 15
"""
from __future__ import annotations

import argparse
import csv
import gc
import statistics as st
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "starter"))
import splitlib as S  # noqa: E402

N = 15
THREADS = 4
WARM = 5
FIRST_RUNS = 3
METHODS = ("preload", "reload", "script")


def now() -> float:
    return time.perf_counter()


@torch.no_grad()
def steady_ms(mod: nn.Module, x: torch.Tensor, reps: int = 10) -> float:
    for _ in range(WARM):
        mod(x)
    ts = []
    for _ in range(reps):
        t = now()
        mod(x)
        ts.append((now() - t) * 1e3)
    return st.median(ts)


def partition(mods: list[nn.Module], lo: int, hi: int) -> nn.Module:
    return nn.Sequential(*[mods[j] for j in range(lo, hi)]).eval()


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mobilenet_v3_large,resnet18")
    ap.add_argument("--n", type=int, default=N)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    torch.set_num_threads(THREADS)
    out = a.out or (ROOT / "results" / "q1_q2" / f"switch_cost_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="partitions_"))
    rows = []

    for model in a.models.split(","):
        names, mods = S.build_model(model, pretrained=False)
        points = S.split_points(names)
        nst = len(mods)
        idx = {p: i for i, p in enumerate(points)}
        x0 = torch.randn(*S.INPUT_SHAPE)
        inter = [x0]
        for m in mods:
            inter.append(m(inter[-1]))

        parts, files, steady, sizes = {}, {}, {}, {}
        for p in points:
            k = idx[p]
            for side, lo, hi in (("device", 0, k), ("server", k, nst)):
                if lo == hi:
                    continue
                mod = partition(mods, lo, hi)
                parts[(p, side)] = (mod, inter[lo])
                f = tmp / f"{model}_{p}_{side}.pt"
                torch.save(mod, f)
                files[(p, side)] = f
                sizes[(p, side)] = f.stat().st_size
                steady[(p, side)] = steady_ms(mod, inter[lo])
        print(f"{model}: steady times done", flush=True)

        for p in points:
            others = [q for q in points if q != p]
            for side in ("device", "server"):
                if (p, side) not in parts:
                    continue
                mod_p, xin = parts[(p, side)]
                base = steady[(p, side)]
                for r in range(a.n):
                    prev = others[r % len(others)]
                    if (prev, side) in parts:
                        pm, px = parts[(prev, side)]
                        for _ in range(3):
                            pm(px)
                    for method in METHODS:
                        gc.collect()
                        if method == "preload":
                            t = now()
                            mod_p(xin)
                            infer = (now() - t) * 1e3
                            prep, first = 0.0, infer
                            cost = infer - base
                        elif method == "reload":
                            t = now()
                            m = torch.load(files[(p, side)], weights_only=False).eval()
                            prep = (now() - t) * 1e3
                            t = now()
                            m(xin)
                            first = (now() - t) * 1e3
                            cost = prep + first - base
                            del m
                        else:
                            t = now()
                            m = torch.jit.freeze(torch.jit.trace(mod_p, xin, check_trace=False).eval())
                            prep = (now() - t) * 1e3
                            t = now()
                            for _ in range(FIRST_RUNS):
                                m(xin)
                            first = (now() - t) * 1e3
                            cost = prep + first - FIRST_RUNS * base
                            del m
                        rows.append(
                            dict(
                                model=model, cut=p, side=side, prev=prev, method=method,
                                rep=r, prep_ms=round(prep, 4), first_ms=round(first, 4),
                                steady_ms=round(base, 4), cost_ms=round(cost, 4),
                                file_bytes=sizes[(p, side)],
                            )
                        )
                print(f"  {model} {p} {side} done", flush=True)

    with (out / "samples.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def q(xs: list[float], f: float) -> float:
        s = sorted(xs)
        return s[min(len(s) - 1, int(f * len(s)))]

    summ = []
    keys = dict.fromkeys((r["model"], r["cut"], r["method"]) for r in rows)
    for model, cut, method in keys:
        rec = dict(model=model, cut=cut, method=method)
        for side in ("device", "server"):
            c = [r["cost_ms"] for r in rows if (r["model"], r["cut"], r["method"], r["side"]) == (model, cut, method, side)]
            rec[f"{side}_med"] = round(st.median(c), 2) if c else 0.0
            rec[f"{side}_iqr"] = round(q(c, 0.75) - q(c, 0.25), 2) if c else 0.0
            b = [r["file_bytes"] for r in rows if (r["model"], r["cut"], r["side"]) == (model, cut, side)]
            rec[f"{side}_MB"] = round(b[0] / 1e6, 2) if b else 0.0
        rec["serial_med"] = round(rec["device_med"] + rec["server_med"], 2)
        rec["parallel_med"] = round(max(rec["device_med"], rec["server_med"]), 2)
        summ.append(rec)

    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    lines = [
        f"# Partition switch cost, torch {torch.__version__}, {THREADS} threads, fp32, N={a.n}",
        "",
        "Median extra ms on the request after a switch to this cut (IQR in brackets).",
        "serial = device + server; parallel = max(device, server).",
        "",
    ]
    for method in METHODS:
        lines += [
            f"## {method}",
            "",
            "| model | cut | device MB | device | server MB | server | serial | parallel |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in summ:
            if r["method"] != method:
                continue
            lines.append(
                f"| {r['model']} | {r['cut']} | {r['device_MB']} | {r['device_med']} ({r['device_iqr']}) | "
                f"{r['server_MB']} | {r['server_med']} ({r['server_iqr']}) | {r['serial_med']} | {r['parallel_med']} |"
            )
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
