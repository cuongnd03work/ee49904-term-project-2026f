#!/usr/bin/env python3
"""Optional hardware re-profiling script for building monotonic split profiles.

By default, all official project evaluations use the frozen Apple M5 monotonic profiles
in `profiles/nchw/` (and `profiles/nhwc/` when available) so results are bit-for-bit
reproducible on any machine. Run this script only when measuring a new hardware target.

Usage:
    python src/profiling/build_monotonic_profile.py --layout nchw
    python src/profiling/build_monotonic_profile.py --layout nhwc
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "starter"))

import torch  # noqa: E402
import splitlib as S  # noqa: E402


def _measure_ser_deser(tensor: torch.Tensor, repeats: int = 15) -> tuple[int, float, float]:
    """Measure torch.save wire payload bytes plus median serialization/deserialization ms."""
    ser_times: list[float] = []
    deser_times: list[float] = []
    tx_bytes = 0
    for _ in range(repeats):
        buf = io.BytesIO()
        t0 = time.perf_counter()
        torch.save(tensor, buf)
        ser_times.append((time.perf_counter() - t0) * 1000.0)
        raw = buf.getvalue()
        tx_bytes = len(raw)
        t1 = time.perf_counter()
        _ = torch.load(io.BytesIO(raw), weights_only=True)
        deser_times.append((time.perf_counter() - t1) * 1000.0)
    ser_times.sort()
    deser_times.sort()
    mid = repeats // 2
    return tx_bytes, ser_times[mid], deser_times[mid]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build monotonic per-stage split profiles on this machine.")
    ap.add_argument("--models", default="mobilenet_v3_large,resnet18")
    ap.add_argument("--layout", choices=["nchw", "nhwc"], default="nchw")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "profiles")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    channels_last = args.layout == "nhwc"
    out_dir = args.out_dir / args.layout
    out_dir.mkdir(parents=True, exist_ok=True)

    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        names, mods = S.build_model(model)
        if channels_last:
            mods = [m.to(memory_format=torch.channels_last) for m in mods]
        S.set_split_index(names)

        # Profile each stage independently using starter/splitlib.
        x = torch.randn(S.INPUT_SHAPE)
        if channels_last:
            x = x.to(memory_format=torch.channels_last)

        stage_ms_min: dict[str, float] = {}
        spread_ms: dict[str, list[float]] = {}
        stage_outputs: dict[str, torch.Tensor] = {"input": x}
        cur = x
        with torch.inference_mode():
            for name, mod in zip(names, mods):
                for _ in range(args.warmup):
                    _ = mod(cur)
                times: list[float] = []
                out = cur
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    out = mod(cur)
                    times.append((time.perf_counter() - t0) * 1000.0)
                times.sort()
                stage_ms_min[name] = times[0]
                spread_ms[name] = [round(times[0], 4), round(times[len(times) // 2], 4), round(times[-1], 4)]
                cur = out
                stage_outputs[name] = out

        # Reference NCHW tx_bytes/ser/deser if present, else measure directly.
        ref_path = ROOT / "profiles" / "nchw" / f"{model}.json"
        ref_splits = json.loads(ref_path.read_text(encoding="utf-8"))["splits"] if ref_path.exists() else {}

        st = [stage_ms_min[n] for n in names]
        total = sum(st)
        cuts = S.split_points(names)
        splits = {}
        for c in cuts:
            if c == "input":
                dev, rem = 0.0, total
            elif c == "all_local":
                dev, rem = total, 0.0
            else:
                k = S.SPLIT_INDEX[c]
                dev, rem = sum(st[: k + 1]), sum(st[k + 1 :])

            if c == "all_local":
                tx_bytes, ser_ms, deser_ms = 0, 0.0, 0.0
            elif c in ref_splits:
                tx_bytes = int(ref_splits[c]["tx_bytes"])
                ser_ms = float(ref_splits[c]["ser_ms"])
                deser_ms = float(ref_splits[c]["deser_ms"])
            else:
                tx_bytes, ser_ms, deser_ms = _measure_ser_deser(stage_outputs[c].contiguous())

            splits[c] = {
                "tx_bytes": tx_bytes,
                "dev_ms": dev,
                "remote_ms": rem,
                "ser_ms": ser_ms,
                "deser_ms": deser_ms,
            }

        payload = {
            "model": model,
            "layout": args.layout,
            "source": (
                f"per-stage min of {args.repeats} (warmup {args.warmup}, threads {args.threads}, "
                f"layout {args.layout})"
            ),
            "stage_ms_min": {n: round(stage_ms_min[n], 4) for n in names},
            "stage_spread_ms_min_med_max": spread_ms,
            "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "machine": f"{platform.machine()} {platform.platform()}, torch {torch.__version__}",
            "splits": splits,
        }
        out_path = out_dir / f"{model}.json"
        out_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"Wrote {out_path}  (all_local 1x = {total:.3f} ms, 25x = {total * 25:.1f} ms)")


if __name__ == "__main__":
    main()
