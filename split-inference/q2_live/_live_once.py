#!/usr/bin/env python3
"""
Run the kit's split_serve.py once, unmodified, and also print one machine-readable JSON line.

The kit prints only the predicted *total*. This wrapper keeps the stage times that
split_serve.py measured for its own prediction (it wraps splitlib.profile_stages) and the
measured breakdown passed to report(), so the predicted side can be split into the same terms.
split_serve.py itself, its server process and its prediction are not changed.

    $SPLIT_VENV/bin/python _live_once.py --selftest --model resnet18 --split layer2 --bandwidth 10 --rtt 20
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

STARTER = Path(__file__).resolve().parent.parent / "starter"
sys.path.insert(0, str(STARTER))

import splitlib as S  # noqa: E402
import split_serve as SS  # noqa: E402

CAP = {}
_orig_profile = S.profile_stages
_orig_report = SS.report


def _profile(*args, **kw):
    out = _orig_profile(*args, **kw)
    CAP["stage_s"], _, CAP["numels"], CAP["in_numel"], CAP["spread"] = out
    return out


def _report(a, nbytes, measured, predicted, dev, ser, wire, remote=0.0, deser=0.0, rtt_s=None):
    _orig_report(a, nbytes, measured, predicted, dev, ser, wire, remote, deser, rtt_s)
    st = CAP["stage_s"]
    names = sorted(S.SPLIT_INDEX, key=S.SPLIT_INDEX.get)
    if a.split == "input":
        k, nb_pred = -1, S.payload_bytes(CAP["in_numel"], "fp32")
    elif a.split == "all_local":
        k, nb_pred = len(st) - 1, 0
    else:
        k = S.SPLIT_INDEX[a.split]
        nb_pred = S.payload_bytes(CAP["numels"][k], "fp32")
    p_dev, p_rem = sum(st[:k + 1]), sum(st[k + 1:])
    p_tr = nb_pred * 8 / (a.bandwidth * 1e6) if nb_pred else 0.0
    p_rtt = a.rtt / 1000.0 if nb_pred else 0.0
    rtt_m = (a.rtt / 1000.0 if rtt_s is None else rtt_s) if nbytes else 0.0
    tr_m = (wire - rtt_m - remote - deser) if nbytes else 0.0
    eff = nbytes * 8 / tr_m / 1e6 if (nbytes and tr_m > 0) else None
    ms = lambda v: round(v * 1000, 4)
    rec = {
        "model": a.model, "split": a.split, "layout": "NHWC" if a.channels_last else "NCHW",
        "bw_target": a.bandwidth, "rtt_target_ms": a.rtt, "threads": a.threads, "iters": a.iters,
        "bytes_measured": nbytes, "bytes_predicted": nb_pred,
        "measured_ms": ms(measured), "predicted_ms": ms(predicted),
        "error_pct": round((measured - predicted) / predicted * 100, 3) if predicted else None,
        "m_dev_ms": ms(dev), "m_ser_ms": ms(ser), "m_transfer_ms": ms(tr_m), "m_rtt_ms": ms(rtt_m),
        "m_deser_ms": ms(deser), "m_remote_ms": ms(remote), "m_wire_ms": ms(wire),
        "eff_bw_mbps": round(eff, 3) if eff else None,
        "p_dev_ms": ms(p_dev), "p_transfer_ms": ms(p_tr), "p_rtt_ms": ms(p_rtt), "p_remote_ms": ms(p_rem),
        "stage_ms": {n: ms(t) for n, t in zip(names, st)},
        "stage_spread_ms": {n: [ms(x) for x in s] for n, s in zip(names, CAP["spread"])},
        "numels": dict(zip(names, CAP["numels"])), "in_numel": CAP["in_numel"],
    }
    print("Q2JSON " + json.dumps(rec), flush=True)


S.profile_stages = _profile
SS.report = _report

if __name__ == "__main__":
    SS.main()
