# q2_live: Q2 live harness, predicted vs measured

Runs the kit's `split_serve.py --selftest` (unmodified) over a grid of configurations and compares each
measurement with the kit's prediction, term by term. This covers BRIEF Q2 items 1–3. Item 4 (carry
the measured terms back into the 25x/40x scenario and recompute the Q1 boundaries) is not done yet.

```bash
cd split-inference/q2_live
$SPLIT_VENV/bin/python run_q2_live.py                                   # ~15 min on M5
$SPLIT_VENV/bin/python run_q2_live.py --analyze-only results/<folder>   # rebuild tables only
```

| file | what |
|---|---|
| `_live_once.py` | runs `split_serve.main()` once and prints one `Q2JSON` line. It wraps `splitlib.profile_stages` and `split_serve.report` to keep the stage times behind the prediction, so the predicted side can be split into device / transfer / RTT / remote. The kit code, its server and its prediction are unchanged. |
| `run_q2_live.py` | calibration, then the sweep, then `tables.md` |
| `run_q2_extra.py` | follow-up: 50 / 250 Mb/s for every cut, and repeated runs of two configurations (3 runs; then the plan's 1–100 Mb/s × 5 runs) |

## Run `results/live_20261203_105201/`

| setting | value | source |
|---|---|---|
| machine | Apple M5, 10 cores, torch 2.8.0 | `meta.json` |
| scale | 1x/1x, fp32 | the harness cannot run anything else (BRIEF Q2) |
| threads | 4 per process | `--selftest` auto-pin: min(4, cores/2) |
| iterations | 20, first dropped, mean of 19 | kit default |
| stage profile | min of 10 repeats | kit default in `split_serve.py` |
| models / cuts | mobilenet_v3_large: input, features2_4, features4_7; resnet18: input, layer2, layer3; plus all_local | chosen by us: 3 cuts per model, BRIEF asks for ≥ 3 |
| bandwidth / RTT | 5, 25, 100 Mb/s / 20 ms | chosen by us |
| layouts | NCHW, and NHWC (`--channels-last`) for every configuration | BRIEF Q2 item 3 |

All tables are in [`tables.md`](results/live_20261203_105201/tables.md). Raw kit output per run is in `raw/`.

### What it shows

1. **The pacer tracks the target.** Calibration: 100% at 5–50 Mb/s, 98% at 100, 95% at 250 Mb/s.
   In the sweep, effective bandwidth was 93–100% of target in every run, so no result is invalidated by
   the link running slower than asked.
2. **Measured is always above predicted.** NCHW error: mobilenet +2.2% to +14.6%; resnet18 +3.2% to
   +37.3%. The absolute gap is 7–38 ms, so the relative error grows as the predicted total shrinks
   (resnet18 at 100 Mb/s: +32% to +37%).
3. **Unmodeled terms (no counterpart in the prediction)**, from the decomposition tables:
   - serialization (`torch.save`): 0.1–0.9 ms
   - remote deserialization: 0.2–1.4 ms
   - RTT overshoot: measured RTT is 3.6–5.0 ms above the 20 ms target in every run
   - bytes: every payload is 1,577 bytes larger than numel × 4 (`torch.save` container); 2.5 ms at 5 Mb/s
   - transfer: +0.7 to +7.2 ms beyond bytes/bandwidth. The kit derives this term as a remainder, so it
     also holds the response, pickling and socket time.
4. **Compute in the live loop is slower than the stage profile.** This is the largest part of the gap.
   - remote compute: up to +25 ms (mobilenet input, 5 Mb/s). It shrinks as bandwidth rises:
     mobilenet input +25.1 / +25.3 / +5.5 ms at 5 / 25 / 100 Mb/s.
   - device compute, resnet18 layer2: measured 12.5 / 13.4 / 10.8 ms vs 3.0 ms predicted at 5 / 25 / 100 Mb/s.
   - The profile times each stage back to back with warm-up and keeps the minimum. In the live loop
     each request follows an idle wait for the transfer. That the gap is largest when the wait is
     longest fits CPU frequency or cache state after idling, but **this cause is not verified**.
5. **Channels-last (`--channels-last`) changes the profile and the optimal cut.**
   - mobilenet: the stage sum goes from 40.8 to 88.8 ms (×2.18); features7_13 is ×7.9.
   - resnet18: ×0.94, almost unchanged.
   - Under the 25x/40x scenario with these profiles, mobilenet's predicted optimal cut changes at 1, 2,
     10 and 25 Mb/s. Example: 10 Mb/s gives features4_7 with NCHW and input with NHWC. resnet18's does
     not change. So "device compute time" depends on the memory layout and this PyTorch build, not
     only on the model.
   - At 1x/1x, all_local is optimal at every bandwidth for both models and layouts, as the kit README
     says.

## Follow-up run `results/extra_20261203_143817/` (`run_q2_extra.py`)

Same harness and settings, NCHW. Tables: [`tables.md`](results/extra_20261203_143817/tables.md).

| experiment | configurations | why |
|---|---|---|
| A. high bandwidth | all 6 cuts above at 50 and 250 Mb/s, one run each | under 25x/40x the input boundary is near 36–44 Mb/s, so the regime above it needed a measurement |
| B. run-to-run spread | mobilenet input and resnet18 layer2 at 5 / 25 / 100 Mb/s, 3 independent runs each | the two configurations with the largest compute gaps |

### What it shows

1. **Above 100 Mb/s the pacer falls short.**
   - 50 Mb/s: effective is 93–99% of target.
   - 250 Mb/s: 82–94% (features2_4 206 Mb/s, layer3 207 Mb/s).
   - The kit warns below 80%, so no run triggered it, but claims at 250 Mb/s should quote the
     effective rate.
2. **The error stays positive at high bandwidth.** mobilenet +10.0% to +12.7%; resnet18 +19.5% to +38.4%.
3. **The compute gap falls steadily as bandwidth rises**, now over five bandwidths:

   | config (NCHW) | 5 | 25 | 50 | 100 | 250 Mb/s |
   |---|---|---|---|---|---|
   | mobilenet input, Δremote (ms) | +25.1 | +25.3 | +12.1 | +5.5 | +2.3 |
   | resnet18 layer2, Δdevice (ms) | +9.5 | +10.4 | +8.5 | +7.8 | +3.6 |

   5 / 25 / 100 come from the first run, 50 / 250 from this one. A shorter wait between requests means
   a smaller gap, which fits the idle-slowdown hypothesis. The cause is still not verified.
4. **The gap repeats across runs.** Mean ± std over 3 independent runs:
   - measured total: std ≤ 1.1 ms, except resnet18 layer2 at 100 Mb/s (76.8 ± 2.8 ms; error 27.8–37.5%).
   - mobilenet input Δremote: +24.3 ± 0.1 / +24.6 ± 0.3 / +5.3 ± 0.5 ms at 5 / 25 / 100 Mb/s.
   - resnet18 layer2 Δdevice: +11.0 ± 0.6 / +10.5 ± 0.5 / +6.8 ± 1.1 ms.
   - RTT overshoot: +3.4 to +4.7 ms.

   So the compute gap is a systematic effect, not one noisy run.

## Plan sweep `results/extra_20261207_112759/` (`run_q2_extra.py --high-bws "" --rep-bws 1,5,10,25,50,100 --repeats 5`)

Our Oct 15 plan asked for steady links at 1, 5, 10, 25, 50 and 100 Mb/s with 5 runs each. This run
does that for the two configurations of experiment B: mobilenet input and resnet18 layer2. That makes
60 independent runs, each with its own server, client and stage profile. Same harness and settings, NCHW.
Tables: [`tables.md`](results/extra_20261207_112759/tables.md).

Mean over 5 runs [min – max]:

| Mb/s | mobilenet input: error | Δremote (ms) | resnet18 layer2: error | Δdevice (ms) |
|---|---|---|---|---|
| 1 | +1.0% [1.0 – 1.0] | +24.3 | +1.4% [1.3 – 1.5] | +10.9 |
| 5 | +3.3% [3.1 – 3.5] | +22.2 | +4.5% [4.4 – 4.7] | +8.9 |
| 10 | +6.0% [5.7 – 6.3] | +24.0 | +8.6% [8.3 – 9.0] | +10.9 |
| 25 | +11.3% [11.0 – 11.6] | +22.3 | +15.8% [13.2 – 17.9] | +8.2 |
| 50 | +10.4% [9.8 – 10.7] | +10.9 | +25.4% [17.3 – 31.1] | +8.7 |
| 100 | +11.8% [10.4 – 13.2] | +7.1 | +26.1% [21.4 – 28.9] | +4.9 |

- **Effective bandwidth** is 99.8–100% of target up to 50 Mb/s and 97.5–98.5% at 100 Mb/s in every run.
- **Spread between runs is small.** The measured total varies by at most ±4.7 ms (std). The largest
  spread is resnet18 at 50 Mb/s (105.4–118.1 ms).
- **The relative error grows with bandwidth, but the absolute gap does not.** At 1 Mb/s, transfer is
  4.9 s, so a ~25 ms compute gap is only 1%. At 100 Mb/s the same kind of gap is 12–26% of a much
  smaller total.
- **Same compute-gap pattern as before.** It is about +22–24 ms of remote compute for mobilenet up to
  25 Mb/s, then falls at 50 and 100 Mb/s. resnet18's device gap is +8 to +11 ms and falls at 100 Mb/s.
- **RTT overshoot** is +3.2 to +4.9 ms in all 60 runs.

### Not verified

- The harness runs both halves on one machine at 1x/1x. It tests the structure of the cost model, not
  the 25x/40x scenario.
- Nothing above 250 Mb/s was run. At 250 Mb/s the pacer reached only 82–94% of target.
- The live-loop compute gap repeats and shrinks with shorter idle waits, but its cause (CPU frequency,
  cache, thread wake-up) was not isolated.
- Run-to-run spread was measured for 2 configurations only (3 runs at 5/25/100 Mb/s, then 5 runs at
  1–100 Mb/s). The other configurations had one run each.
