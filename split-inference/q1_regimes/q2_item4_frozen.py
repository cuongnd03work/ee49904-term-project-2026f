#!/usr/bin/env python3
"""
Q2 item 4 on the frozen monotonic profiles: which Q1 regime boundaries survive the measured terms.

Base lines come from the frozen profiles (team_eval/profiles_monotonic{,_nhwc}/, identical to
profiles/{nchw,nhwc}/ on the Nghia branch) under the 25x/40x scenario: device x25, remote /40,
ser/deser unscaled, as in the policy evaluation. The frozen profile already carries two measured
terms (the real torch.save payload size and ser/deser from the live harness), so the variants start
from the kit's paper model (numel x 4 bytes, no ser/deser) and add one measured term at a time.
Measured corrections (q2_live) are taken from run_q1_regimes.measured().

    ~/split-inference-venv/bin/python q2_item4_frozen.py      -> prints a Markdown report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
from run_q1_regimes import envelope, measured  # noqa: E402

DS, TS = 25.0, 40.0
RTTS = [5.0, 20.0, 50.0]
MODELS = ["mobilenet_v3_large", "resnet18"]
PROF = {"NCHW": REPO / "team_eval/profiles_monotonic", "NHWC": REPO / "team_eval/profiles_monotonic_nhwc"}
# fp32 tensor sizes at each cut (numel x 4), as split_bench counts them
NUMEL = {"mobilenet_v3_large": {"input": 150528, "features0_2": 200704, "features2_4": 75264,
                                "features4_7": 31360, "features7_13": 21952, "features13_17": 47040},
         "resnet18": {"input": 150528, "stem": 200704, "layer1": 200704, "layer2": 100352,
                      "layer3": 50176, "layer4": 25088}}


def lines(model, layout, rtt, corr, m):
    sp = json.loads((PROF[layout] / f"{model}.json").read_text())["splits"]
    cuts = {}
    for c, v in sp.items():
        dev, rem = v["dev_ms"] * DS, v["remote_ms"] / TS
        if c == "all_local":
            cuts[c] = (dev, 0.0)
            continue
        if "compute_x" in corr:
            r = m["ratio"][model]; dev, rem = dev * r["dev"], rem * r["rem"]
        if "compute_add" in corr:
            d = m["delta"][model]; dev, rem = dev + (d["dev"] if dev > 0 else 0.0), rem + (d["rem"] if rem > 0 else 0.0)
        nb = v["tx_bytes"] if "payload" in corr else NUMEL[model][c] * 4
        C = dev + rem + rtt
        if "serdes" in corr:
            C += v["ser_ms"] + v["deser_ms"]
        if "transfer" in corr:
            C += m["tr_fixed_ms"]
        if "rtt" in corr:
            C += m["rtt_over_ms"]
        cuts[c] = (C, nb * 8 / 1e3)
    return cuts


PROFILE_TERMS = {"payload", "serdes"}            # what the frozen profile (policy evaluation) carries
ALL = PROFILE_TERMS | {"transfer", "rtt"}
VARIANTS = [
    ("paper model", "NCHW", set()),
    ("+ payload header", "NCHW", {"payload"}),
    ("+ ser/deser", "NCHW", {"serdes"}),
    ("frozen profile (= Q1)", "NCHW", PROFILE_TERMS),
    ("+ transfer overhead", "NCHW", PROFILE_TERMS | {"transfer"}),
    ("+ RTT overshoot", "NCHW", PROFILE_TERMS | {"rtt"}),
    ("all measured terms", "NCHW", ALL),
    ("NHWC frozen profile", "NHWC", PROFILE_TERMS),
    ("NHWC + all", "NHWC", ALL),
    ("sens.: compute ×ratio", "NCHW", ALL | {"compute_x"}),
    ("sens.: compute +ms", "NCHW", ALL | {"compute_add"}),
]


def main():
    m = measured()
    print(f"# Q2 item 4 on the frozen profiles (25x/40x)\n\nmeasured: header {m['hdr_bytes']:.0f} B (q2_live), "
          f"transfer overhead +{m['tr_fixed_ms']:.2f} ms, RTT overshoot +{m['rtt_over_ms']:.2f} ms; "
          + "; ".join(f"{mo} compute ×{m['ratio'][mo]['dev']:.2f}/×{m['ratio'][mo]['rem']:.2f}, "
                      f"+{m['delta'][mo]['dev']:.1f}/+{m['delta'][mo]['rem']:.1f} ms" for mo in MODELS) + "\n")
    for rtt in RTTS:
        print(f"\n## RTT {rtt:g} ms\n")
        for model in MODELS:
            res = {}
            for lab, lay, corr in VARIANTS:
                env, _, _ = envelope(lines(model, lay, rtt, corr, m), rtt)
                res[lab] = {(a, b): bw for bw, a, b in env}
            ref = res["frozen profile (= Q1)"]
            keys = list(dict.fromkeys(k for r in res.values() for k in r))
            print(f"**{model}** (cells: Mb/s, shift vs frozen profile)\n")
            print("| boundary | " + " | ".join(l for l, _, _ in VARIANTS) + " |")
            print("|---|" + "---|" * len(VARIANTS))
            for k in keys:
                cells = []
                for lab, _, _ in VARIANTS:
                    b = res[lab].get(k)
                    if b is None:
                        cells.append("—")
                    elif k in ref and lab != "frozen profile (= Q1)":
                        cells.append(f"{b:.2f} ({100 * (b / ref[k] - 1):+.0f}%)")
                    else:
                        cells.append(f"{b:.2f}")
                print(f"| {k[0]} → {k[1]} | " + " | ".join(cells) + " |")
            print()


if __name__ == "__main__":
    main()
