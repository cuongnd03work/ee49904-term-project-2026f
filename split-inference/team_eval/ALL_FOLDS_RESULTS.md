# All-fold results (6-fold leave-one-mobility-mode-out, 40 Belgian traces)

Each experiment is reported on its own; there is no cross-experiment comparison here.

**Common setup**

| | |
|---|---|
| script | `team_eval/run_all_policies.py --folds all` (13 policies in one loop) |
| folds | 6 modes (bicycle 2, bus 11, car 8, foot 8, train 3, tram 8 traces). For each mode: tune on the other 5, test on it. Every trace is tested once |
| profile | M5 monotonic profile (`profiles_monotonic/`): per-stage minima from kit `splitlib.profile_stages`, 20 repeats, 4 threads. tx_bytes/ser/deser from the team live profile |
| scenario | 25x device slowdown / 40x tail speedup (an assumption; see open items), RTT 5/20/50 ms |
| link model | `rate`: one rate per request, as in `run_trace_eval.py` and the kit's `send_msg()` |
| trace row 0 | dropped |
| tuning | every policy tuned on mean latency over its fold's training traces, all RTTs pooled, using each author's own grid |
| pooled tables | all 40 test traces × 3 RTTs = 53,988 requests per policy |

**Column meanings**
- Gain vs BF = (BF mean − policy mean) / BF mean, so positive means the policy is better.
- Miss% = share of requests slower than all_local.
- Replan p99 = 99th percentile of `decide()` wall time.

---

## Experiment 1: monotonic profile + timeout with local finish

**Timeout rule (applies to every policy, including fixed and oracle).** A request is aborted when transfer + RTT + deser + remote exceeds max(0.25 s, 2.5 × all_local), using Nghia's values. The 2.5× factor has no cited source. An aborted request costs device + ser + timeout + (all_local − device time already spent): the device finishes the remaining layers, so every request still yields a result.

```bash
$SPLIT_VENV/bin/python run_all_policies.py --folds all --profile-set monotonic --drop-row0 --timeout-local-finish
```

Output: `results/all_rate_M5mono_25x40_norow0_timeout_localfinish_20261202_141739/`

### mobilenet_v3_large: all folds, pooled RTT

| Policy | Author | Pooled Mean (ms) | p99 (ms) | Dyn Regret% | Gain vs BF(train) | Gain vs BF(hind) | Miss% | Sw/100 | Replan p99 (µs) |
|---|---|---|---|---|---|---|---|---|---|
| oracle | Ref | 205.32 | 1053.3 | 0.00% | +24.33% | +23.05% | 0.00% | 24.84 | 2.8 |
| best_fixed(hindsight) | Ref | 266.82 | 3686.8 | +29.95% | +1.67% | 0.00% | 2.38% | 0.03 | 0.0 |
| best_fixed(train) | Ref | 271.35 | 3686.8 | +32.16% | 0.00% | −1.70% | 2.61% | 0.00 | 0.0 |
| ema | Kyuhee | **250.37** | 3686.8 | +21.94% | **+7.73%** | +6.16% | 1.63% | 19.79 | 2.6 |
| last | Kyuhee | 250.51 | 3686.8 | +22.01% | +7.68% | +6.11% | 1.54% | 26.32 | 2.6 |
| adaptive_p1 | Nghia | 255.14 | 1435.0 | +24.27% | +5.97% | +4.38% | 1.21% | 7.27 | 7.9 |
| exp_lat | Cuong | 255.23 | 1406.7 | +24.31% | +5.94% | +4.34% | 1.19% | 26.54 | 2.8 |
| hm | Kyuhee | 257.75 | 3686.8 | +25.53% | +5.01% | +3.40% | 1.68% | 9.46 | 2.9 |
| exp_lat_cvar | Cuong | 272.39 | **1053.3** | +32.66% | −0.38% | −2.09% | 0.99% | 29.81 | 2.6 |
| ans_ns | Nghia | 283.38 | 2211.0 | +38.02% | −4.43% | −6.20% | 1.60% | 11.74 | 15.0 |
| robust_hm | Kyuhee | 284.09 | 2701.2 | +38.37% | −4.70% | −6.47% | 1.28% | 17.10 | 3.0 |
| vanilla_ans | Nghia (baseline) | 300.06 | 3686.8 | +46.14% | −10.58% | −12.46% | 2.77% | 1.40 | 14.3 |
| last+probe0 | Kyuhee (ablation) | 677.77 | 1053.3 | +230.10% | −149.78% | −154.02% | 0.22% | 10.63 | 2.5 |

Per fold, pooled RTT: top 3 by mean (mean / p99, ms)

| test fold | 1st | 2nd | 3rd | best_fixed(train) |
|---|---|---|---|---|
| bicycle | adaptive_p1 236.8 / 1053 | ema 242.1 / 1158 | last 245.8 / 1754 | 267.3 / 3687 |
| bus | ema 216.9 / 1143 | last 220.1 / 1053 | hm 220.4 / 1194 | 220.6 / 1737 |
| car | adaptive_p1 202.1 / 1053 | last 203.4 / 1053 | ema 205.8 / 1053 | 211.2 / 1629 |
| foot | last 251.0 / 2817 | ema 251.9 / 3687 | exp_lat 256.2 / 1053 | 269.7 / 3687 |
| train | adaptive_p1 371.2 / 3687 | exp_lat 375.4 / 3687 | last 375.7 / 3687 | 462.2 / 3687 |
| tram | last 286.5 / 3687 | ema 287.5 / 3687 | exp_lat 291.8 / 3687 | 322.7 / 3687 |

All folds, per RTT: top 4 adaptive by mean (mean / p99, ms)

| RTT | oracle | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|---|
| 5 | 185.7 / 1053 | ema 230.7 / 3687 | last 231.2 / 3687 | exp_lat 235.9 / 1392 | adaptive_p1 236.1 / 1420 |
| 20 | 200.4 / 1053 | ema 245.4 / 3687 | last 245.7 / 3687 | adaptive_p1 250.3 / 1435 | exp_lat 250.4 / 1407 |
| 50 | 229.8 / 1053 | last 274.6 / 3687 | ema 275.0 / 3687 | adaptive_p1 279.0 / 1455 | exp_lat 279.4 / 1437 |

- best_fixed(train) = features2_4 in every fold and at every RTT.
- Tuned values: last probe_every 1. ema α 0.7–0.8, probe 2–4. exp_lat n_bins 30, probe 1.

### resnet18: all folds, pooled RTT

| Policy | Author | Pooled Mean (ms) | p99 (ms) | Dyn Regret% | Gain vs BF(train) | Gain vs BF(hind) | Miss% | Sw/100 | Replan p99 (µs) |
|---|---|---|---|---|---|---|---|---|---|
| oracle | Ref | 133.31 | 138.9 | 0.00% | +4.00% | +3.79% | 0.00% | 15.93 | 3.1 |
| best_fixed(hindsight) | Ref | 138.55 | 138.9 | +3.94% | +0.22% | 0.00% | 0.53% | 0.01 | 0.0 |
| best_fixed(train) | Ref | 138.86 | 138.9 | +4.17% | 0.00% | −0.22% | 0.00% | 0.00 | 0.0 |
| exp_lat | Cuong | **138.86** | **138.9** | +4.17% | 0.00% | −0.22% | 0.00% | 0.00 | 2.6 |
| exp_lat_cvar | Cuong | **138.86** | **138.9** | +4.17% | 0.00% | −0.22% | 0.00% | 0.00 | 2.6 |
| last+probe0 | Kyuhee (ablation) | 139.02 | 138.9 | +4.29% | −0.11% | −0.34% | 0.24% | 0.46 | 2.6 |
| hm | Kyuhee | 139.19 | 138.9 | +4.42% | −0.24% | −0.46% | 0.79% | 1.12 | 3.2 |
| robust_hm | Kyuhee | 139.31 | 138.9 | +4.50% | −0.32% | −0.55% | 0.64% | 1.27 | 3.0 |
| last | Kyuhee | 139.69 | 184.1 | +4.79% | −0.59% | −0.82% | 1.80% | 3.28 | 2.9 |
| ema | Kyuhee | 140.04 | 201.6 | +5.05% | −0.85% | −1.07% | 2.25% | 3.75 | 2.7 |
| adaptive_p1 | Nghia | 142.94 | 242.6 | +7.23% | −2.94% | −3.17% | 8.81% | 14.45 | 7.6 |
| ans_ns | Nghia | 144.00 | 297.9 | +8.02% | −3.70% | −3.93% | 9.92% | 14.51 | 14.5 |
| vanilla_ans | Nghia (baseline) | 158.07 | 486.4 | +18.58% | −13.83% | −14.09% | 22.27% | 42.20 | 14.0 |

- In every fold and at every RTT, the top three are best_fixed(train) = exp_lat = exp_lat_cvar (138.9 / 139). best_fixed(train) is all_local everywhere.
- exp_lat tunes to probe_every 0, i.e. it never offloads. last and ema tune to probe_every 52–93.

### Experiment 1: what it shows

- **mobilenet mean:** ema and last are best, +7.7% vs the best fixed cut. adaptive_p1 and exp_lat follow at about +6%.
- **mobilenet p99:** ema, last and hm share the fixed cut's p99 (3686.8 ms = one timed-out features2_4 request finished locally). adaptive_p1 (1435 ms), exp_lat (1407 ms) and exp_lat_cvar (1053 ms) keep the tail much lower.
  - The best mean is not the best tail. adaptive_p1 and exp_lat give the best balance.
- **resnet18:** offloading never pays. Cuong's exp_lat learns this and matches all_local exactly. Every policy that probes or offloads loses a little on the mean and more on p99.

---

## Experiment 2: monotonic profile, no timeout

The kit latency model as is: no timeout, and slow transfers are paid in full.

```bash
$SPLIT_VENV/bin/python run_all_policies.py --folds all --profile-set monotonic --drop-row0
```

Output: `results/all_rate_M5mono_25x40_norow0_20261202_144732/`

### mobilenet_v3_large: all folds, pooled RTT

| Policy | Author | Pooled Mean (ms) | p99 (ms) | Dyn Regret% | Gain vs BF(train) | Gain vs BF(hind) | Miss% | Sw/100 | Replan p99 (µs) |
|---|---|---|---|---|---|---|---|---|---|
| oracle | Ref | 205.32 | 1053.3 | 0.00% | +50.02% | +44.96% | 0.00% | 24.84 | 2.6 |
| best_fixed(hindsight) | Ref | 373.05 | 7461.3 | +81.69% | +9.18% | 0.00% | 1.97% | 0.14 | 0.0 |
| best_fixed(train) | Ref | 410.77 | 10358.2 | +100.06% | 0.00% | −10.11% | 1.96% | 0.00 | 0.0 |
| exp_lat | Cuong | **299.34** | 1338.4 | +45.79% | **+27.13%** | +19.76% | 1.14% | 26.14 | 2.6 |
| exp_lat_cvar | Cuong | 302.31 | **1053.3** | +47.24% | +26.41% | +18.96% | 0.97% | 29.26 | 2.6 |
| ema | Kyuhee | 311.87 | 1803.3 | +51.89% | +24.08% | +16.40% | 1.25% | 22.47 | 2.5 |
| last | Kyuhee | 312.01 | 1517.3 | +51.96% | +24.04% | +16.36% | 1.19% | 24.93 | 2.5 |
| robust_hm | Kyuhee | 330.32 | 2701.2 | +60.88% | +19.59% | +11.45% | 1.28% | 17.11 | 3.0 |
| adaptive_p1 | Nghia | 330.50 | 1549.7 | +60.97% | +19.54% | +11.41% | 1.24% | 6.82 | 8.0 |
| hm | Kyuhee | 349.49 | 2949.1 | +70.21% | +14.92% | +6.32% | 1.42% | 12.94 | 2.9 |
| ans_ns | Nghia | 420.87 | 1793.1 | +104.98% | −2.46% | −12.82% | 1.82% | 8.43 | 14.5 |
| vanilla_ans | Nghia (baseline) | 551.38 | 7461.3 | +168.54% | −34.23% | −47.80% | 2.06% | 7.18 | 13.1 |
| last+probe0 | Kyuhee (ablation) | 687.17 | 1053.3 | +234.68% | −67.29% | −84.20% | 0.22% | 10.63 | 2.5 |

Per fold, pooled RTT: top 3 by mean (mean / p99, ms)

| test fold | 1st | 2nd | 3rd | best_fixed(train) |
|---|---|---|---|---|
| bicycle | last 263.0 / 1053 | adaptive_p1 263.1 / 1053 | ema 269.2 / 1053 | 394.1 / 10358 |
| bus | exp_lat_cvar 254.9 / 1053 | exp_lat 260.4 / 1053 | ema 272.6 / 1053 | 330.6 / 900 |
| car | last 229.8 / 1053 | exp_lat 233.0 / 1053 | exp_lat_cvar 237.3 / 1053 | 324.2 / 859 |
| foot | exp_lat 296.6 / 1053 | last 309.1 / 1320 | exp_lat_cvar 310.5 / 1053 | 399.1 / 10358 |
| train | ema 474.7 / 7461 | exp_lat 482.8 / 7461 | exp_lat_cvar 488.0 / 7461 | 763.4 / 10403 |
| tram | exp_lat_cvar 343.9 / 2096 | exp_lat 348.1 / 7446 | ema 374.1 / 4479 | 473.5 / 10373 |

All folds, per RTT: top 4 adaptive by mean (mean / p99, ms)

| RTT | oracle | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|---|
| 5 | 185.7 / 1053 | exp_lat 280.0 / 1323 | exp_lat_cvar 283.2 / 1053 | last 292.5 / 1516 | ema 292.8 / 1882 |
| 20 | 200.4 / 1053 | exp_lat 294.5 / 1338 | exp_lat_cvar 297.5 / 1053 | last 307.6 / 1531 | ema 307.6 / 1897 |
| 50 | 229.8 / 1053 | exp_lat 323.5 / 1368 | exp_lat_cvar 326.2 / 1053 | ema 335.2 / 1633 | last 335.9 / 1489 |

- best_fixed(train) = features4_7 in every fold and at every RTT.
- Tuned values: last probe 2–5. ema α 0.9, probe 4–5. exp_lat n_bins 20–30, probe 1–3.

### resnet18: all folds, pooled RTT

| Policy | Author | Pooled Mean (ms) | p99 (ms) | Dyn Regret% | Gain vs BF(train) | Gain vs BF(hind) | Miss% | Sw/100 | Replan p99 (µs) |
|---|---|---|---|---|---|---|---|---|---|
| oracle | Ref | 133.31 | 138.9 | 0.00% | +4.00% | +3.83% | 0.00% | 15.93 | 2.7 |
| best_fixed(hindsight) | Ref | 138.62 | 138.9 | +3.98% | +0.18% | 0.00% | 0.31% | 0.01 | 0.0 |
| best_fixed(train) | Ref | 138.86 | 138.9 | +4.17% | 0.00% | −0.18% | 0.00% | 0.00 | 0.0 |
| exp_lat | Cuong | **138.86** | **138.9** | +4.17% | 0.00% | −0.18% | 0.00% | 0.00 | 2.5 |
| exp_lat_cvar | Cuong | **138.86** | **138.9** | +4.17% | 0.00% | −0.18% | 0.00% | 0.00 | 2.5 |
| last+probe0 | Kyuhee (ablation) | 139.46 | 138.9 | +4.61% | −0.43% | −0.61% | 0.24% | 0.46 | 2.5 |
| ema | Kyuhee | 145.54 | 213.3 | +9.18% | −4.81% | −5.00% | 3.54% | 5.66 | 2.6 |
| robust_hm | Kyuhee | 146.45 | 213.9 | +9.86% | −5.46% | −5.65% | 3.33% | 6.64 | 3.1 |
| hm | Kyuhee | 146.59 | 215.3 | +9.97% | −5.56% | −5.75% | 3.67% | 6.68 | 3.0 |
| last | Kyuhee | 146.82 | 219.5 | +10.14% | −5.73% | −5.92% | 4.29% | 7.86 | 2.6 |
| adaptive_p1 | Nghia | 151.09 | 242.9 | +13.34% | −8.80% | −9.00% | 9.06% | 14.18 | 7.5 |
| ans_ns | Nghia | 166.26 | 317.9 | +24.72% | −19.73% | −19.95% | 13.18% | 16.43 | 14.4 |
| vanilla_ans | Nghia (baseline) | 232.46 | 564.5 | +74.38% | −67.40% | −67.70% | 22.57% | 43.32 | 14.6 |

- In every fold and at every RTT, the top three are best_fixed(train) = exp_lat = exp_lat_cvar (138.9 / 139). best_fixed(train) is all_local everywhere.

### Experiment 2: what it shows

- **mobilenet:** Cuong's exp_lat has the best mean, +27.1% vs the best fixed cut. exp_lat_cvar has the best tail (p99 1053 ms = all_local) at +26.4%.
  - Kyuhee's last and ema follow at about +24%. Nghia's adaptive_p1 is at +19.5%.
- **mobilenet tail:** every adaptive policy except ans_ns and vanilla_ans has a far lower p99 than the fixed cut (1–3 s vs 10.4 s).
  - The fixed cut's 10.4 s p99 comes from transfers at the 0.1 Mb/s trace floor (outage seconds). That value is set by the floor, not measured.
- **resnet18:** same as experiment 1. all_local is optimal, and exp_lat reproduces it.

---

## Open items (apply to both experiments)

- 25x / 40x is an assumption. Sourced alternatives found so far: Raspberry Pi 4 ≈ 16x (PyTorch tutorial) and NVIDIA L4 ≈ 37x (MLPerf v3.1, INT8).
- 4 threads makes mobilenet ~3.3x slower than 1 thread on this torch build (no oneDNN). It inflates all_local (1053 ms) and so every adaptive p99 that falls back to it.
- Scenario model only. The live harness runs at 1x/1x, where all_local wins at every bandwidth, so it cannot test cut switching.
