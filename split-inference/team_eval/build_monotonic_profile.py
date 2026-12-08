#!/usr/bin/env python3
"""
Monotonic M5 profile, built the way the kit's split_bench.py does it.

Each stage is timed on its own with starter/splitlib.profile_stages (minimum over `repeats` runs,
kit default 20 repeats / 5 warm-up). Then:

    device(cut k) = sum of stages 1..k
    remote(cut k) = sum of stages k+1..n

Because both are sums of the same stage times, device time can never decrease as the cut moves
later, and device(all_local) is always the largest. That rules out the artifact in the team profile,
where layer4's 8.135 ms is above all_local's 6.287 ms. The team profile timed each cut separately,
taking the median of 15 live-harness runs.

tx_bytes, ser_ms and deser_ms are copied from the team profile (live-harness measurements).
Threads: 4, the team decision and the kit's --selftest rule.

    $SPLIT_VENV/bin/python build_monotonic_profile.py
Writes profiles_monotonic/<model>.json (team layout) and profiles_monotonic_nghia/<model>_nchw_profile.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "starter"))

import torch  # noqa: E402
import splitlib as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="mobilenet_v3_large,resnet18")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=20)      # kit default (split_bench.py / splitlib)
    ap.add_argument("--warmup", type=int, default=5)        # kit default
    ap.add_argument("--layout", choices=["nchw", "nhwc"], default="nchw",
                    help="memory layout: nchw (default) or nhwc (channels_last)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cl = (a.layout == "nhwc")
    suf = "_nhwc" if cl else ""
    out_t, out_n = HERE / f"profiles_monotonic{suf}", HERE / f"profiles_monotonic{suf}_nghia"
    out_t.mkdir(exist_ok=True)
    out_n.mkdir(exist_ok=True)

    for model in a.models.split(","):
        team = json.loads((REPO / "profiles" / f"{model}.json").read_text())
        names, mods = S.build_model(model, channels_last=cl)
        S.set_split_index(names)
        stage_s, _shapes, numels, in_numel, spread = S.profile_stages(
            mods, repeats=a.repeats, warmup=a.warmup, channels_last=cl)
        st = [x * 1000.0 for x in stage_s]
        total = sum(st)
        cuts = S.split_points(names)
        assert cuts == list(team["splits"]), (cuts, list(team["splits"]))
        splits = {}
        for c in cuts:
            if c == "input":
                dev, rem = 0.0, total
            elif c == "all_local":
                dev, rem = total, 0.0
            else:
                k = S.SPLIT_INDEX[c]
                dev, rem = sum(st[:k + 1]), sum(st[k + 1:])
            t = team["splits"][c]
            splits[c] = {"tx_bytes": t["tx_bytes"], "dev_ms": dev, "remote_ms": rem,
                         "ser_ms": t["ser_ms"], "deser_ms": t["deser_ms"]}
        meta = {"model": model, "layout": a.layout,
                "source": f"splitlib.profile_stages (min of {a.repeats}, warmup {a.warmup}, threads {a.threads}, layout {a.layout}); "
                          f"tx_bytes/ser/deser from profiles/{model}.json",
                "stage_ms_min": dict(zip(names, [round(x, 4) for x in st])),
                "stage_spread_ms_min_med_max": {n: [round(v * 1000, 4) for v in s] for n, s in zip(names, spread)},
                "created": datetime.datetime.now().isoformat(timespec="seconds"),
                "machine": f"{platform.machine()} {platform.platform()}, torch {torch.__version__}"}
        (out_t / f"{model}.json").write_text(json.dumps({**meta, "splits": splits}, indent=1))

        nghia = json.loads((HERE / "profiles_nghia_format" / f"{model}_nchw_profile.json").read_text())
        for c in cuts:
            e = nghia["entries"][c]
            e.update({"dev_ms_1x": splits[c]["dev_ms"], "remote_ms_1x": splits[c]["remote_ms"],
                      "ser_ms": splits[c]["ser_ms"], "deser_ms": splits[c]["deser_ms"]})
        nghia["metadata"] = {"source": meta["source"], "created": meta["created"]}
        (out_n / f"{model}_nchw_profile.json").write_text(json.dumps(nghia, indent=1))

        print(f"\n{model}  (x1, ms; team profile in brackets)")
        for c in cuts:
            t = team["splits"][c]
            print(f"  {c:<14} dev {splits[c]['dev_ms']:8.3f} [{t['dev_ms']:8.3f}]   "
                  f"remote {splits[c]['remote_ms']:8.3f} [{t['remote_ms']:8.3f}]")
        print("  stage spread max/min:", {n: round(s[2] / max(s[0], 1e-12), 2) for n, s in zip(names, spread)})


if __name__ == "__main__":
    main()
