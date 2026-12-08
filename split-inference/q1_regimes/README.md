# q1_regimes: Q1 regime boundaries and Q2 item 4

```bash
cd split-inference/q1_regimes
$SPLIT_VENV/bin/python run_q1_regimes.py                                  # ~1 min
$SPLIT_VENV/bin/python run_q1_regimes.py --analyze-only results/<folder>  # rebuild tables only
```

1. Runs the kit's `split_bench.py` (unmodified) twice: NCHW and `--channels-last`.
   - 25x / 40x, fp32, 4 threads
   - RTT 5 / 20 / 50 ms
   - bandwidth 0.5–500 Mb/s (three decades; BRIEF asks for at least two)
2. Solves every regime boundary exactly from split_bench's per-cut device / remote / bytes columns.
   - Each cut is a line T = C + bytes·8 / bandwidth.
   - A boundary is where the lowest line changes.
3. Re-solves the boundaries after putting each `q2_live` measurement back into the model (BRIEF Q2 item 4).

Run: `results/q1_20261203_153149/`. Tables are in [`tables.md`](results/q1_20261203_153149/tables.md); the kit's
own output is in `bench_*.txt` / `bench_*.csv`; the correction values are in `corrections.json`.

## Q1: optimal cut and regime boundaries (kit model, NCHW, 25x/40x)

| model | boundaries (Mb/s), RTT 20 ms | regimes |
|---|---|---|
| mobilenet_v3_large | 0.95 · 3.10 · 11.3 · 46.8 | all_local → features7_13 → features4_7 → features2_4 → input |
| resnet18 | 40.7 | all_local → input |

- **RTT has almost no effect on boundaries between offloading cuts.** Every offloading cut pays the
  same RTT, so it cancels. RTT only moves the boundary out of all_local:
  - mobilenet 0.93 / 0.95 / 0.99 Mb/s at RTT 5 / 20 / 50 ms
  - resnet18 36.1 / 40.7 / 54.5 Mb/s
- **Dominant term at each mobilenet boundary.** Below each one, transfer time dominates; above it,
  the device time saved by cutting earlier dominates.
  - 0.95: offloading at features7_13 saves 761 ms of device compute against sending 88 kB.
  - 3.10: features4_7 saves 97 ms of device time for 38 kB more.
  - 11.3: features2_4 saves 124 ms for 176 kB more.
  - 46.8: input saves 51 ms for 301 kB more.
- **resnet18 has no intermediate regime.** Its whole device time is only 139 ms at 25x.
  - stem and layer1 send more bytes than the raw input (803 kB vs 602 kB).
  - Later cuts send fewer bytes but have already spent most of the device time.
  - Each intermediate cut would beat all_local only above 71–96 Mb/s (layer4 never does). By then
    input has been the winner since 40.7 Mb/s.
  - So resnet18 jumps from all_local straight to input.

## Q2 item 4: which boundaries survive the measurement

Corrections are taken from `q2_live` (66 offloading runs). "All three" combines the first three rows.

| correction | value |
|---|---|
| payload header + transfer overhead | +1,577 bytes and +1.05 ms per request (median; IQR 0.66–2.54 ms) |
| ser / deser | 0.1–1.1 ms each, per cut |
| RTT overshoot | +4.58 ms (an emulator artifact, not a property of a real link) |
| NHWC profile | kit `split_bench.py --channels-last` |
| live-loop compute gap (sensitivity only) | as a ratio: mobilenet ×1.30 / ×1.23, resnet18 ×3.82 / ×4.34 (device / remote); or as fixed ms: mobilenet +1.1 / +9.1, resnet18 +10.0 / +9.6 |

RTT 20 ms. Each cell is the boundary in Mb/s, with its shift from the baseline in brackets.

| boundary | baseline | all three | NHWC | NHWC + all three | compute gap ×ratio | compute gap +ms |
|---|---|---|---|---|---|---|
| mbv3 all_local → features7_13 | 0.95 | 0.97 (+3%) | — | — | 1.10 (+16%) | 0.99 (+4%) |
| mbv3 features7_13 → features4_7 | 3.10 | 3.11 (+0%) | — | — | 2.39 (−23%) | 3.11 (+0%) |
| mbv3 features4_7 → features2_4 | 11.3 | 11.3 (+0%) | 5.77 (−49%) | 5.77 (−49%) | 8.72 (−23%) | 11.3 (+0%) |
| mbv3 features2_4 → input | 46.8 | 47.8 (+2%) | 9.53 (−80%) | 9.57 (−80%) | 36.6 (−22%) | 46.8 (−0%) |
| mbv3 all_local → features4_7 | — | — | 0.57 | 0.58 | — | — |
| resnet18 all_local → input | 40.7 | 43.4 (+7%) | 43.2 (+6%) | 46.4 (+14%) | 43.6 (+7%) | 47.6 (+17%) |

**Survive both the model and the measurement**

- All four mobilenet NCHW boundaries move by 3% or less with the measured unmodeled terms. Those
  terms are a few ms per request, small next to device times of hundreds of ms at 25x.
- resnet18's single boundary moves by +7% (40.7 → 43.4). More than half of that is the RTT overshoot,
  which is an emulator artifact. The regime structure itself (all_local, then input) does not change
  in any variant.
- mobilenet starts offloading at about 1 Mb/s in every variant (0.57–1.10).

**Artifacts of one side**

- **The upper mobilenet boundaries depend on the stage profile, not only on the model.**
  - With the NHWC profile, features4_7 → features2_4 falls from 11.3 to 5.77 Mb/s, and
    features2_4 → input from 46.8 to 9.53.
  - The features7_13 regime disappears.
  - On this PyTorch build (torch 2.8, M5) channels-last makes mobilenet's device time 2.2x slower.
    So these boundaries are artifacts of the layout and the build.
- **The live-loop compute gap could move the mobilenet boundaries by about ±20%** if it scales with
  the scenario, and by 0–4% if it is a fixed wake-up cost. Its cause is not verified, so it is kept
  out of "all three".

RTT 5 and 50 ms give the same picture. See `tables.md`.

## Not covered

- The scenario factors (25x / 40x) are an assumption. The corrections above do not test them.
- ser / deser are added unscaled, the same as in the policy evaluation. On a real phone,
  serialization would be slower too.
- The Q1 control question (how often to revisit the split, and what the device must measure) is
  for the report text. The Extension A results answer it with data.
