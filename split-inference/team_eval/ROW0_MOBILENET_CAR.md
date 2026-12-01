# mobilenet_v3_large, car fold: first trace row kept vs dropped

**Summary.** The profile, scenario, code and tuning are identical in both runs. The only difference is whether each trace's first row is kept. Dropping it (8 rows, one per car trace) moves best_fixed(train) p99 from 1261.0 to 873.7 ms. The adaptive policies stay at 1065.2 ms, so the p99 winner flips: adaptive wins with the row kept, fixed wins with it dropped. The mean ranking barely changes.

## Setup (same in both runs)

| | |
|---|---|
| script | `team_eval/run_all_policies.py` (all 13 policies, one loop) |
| profile | team M5 profile `profiles/mobilenet_v3_large.json`, 4 threads |
| scenario | 25x device slowdown / 40x tail speedup, RTT 5/20/50 ms, pooled |
| link model | `rate`: one rate per request, as in `run_trace_eval.py` |
| timeout | none |
| fold | test = car (8 traces), train = the other 32 traces |
| tuning | every policy tuned on mean latency over the training traces |
| **only difference** | first row of every trace **kept** vs **dropped** (`--drop-row0`) |

Reproduce:

```bash
cd split-inference/team_eval
$SPLIT_VENV/bin/python run_all_policies.py --models mobilenet_v3_large                # row 0 kept
$SPLIT_VENV/bin/python run_all_policies.py --models mobilenet_v3_large --drop-row0    # row 0 dropped
```

## Results

Mean, p99 and regret are in ms or %. "Gain vs BF" is positive when the policy beats the fixed cut.

### Row 0 kept (`results/car_rate_M5_25x40/`)

| Policy | Author | Pooled Mean | p99 | Dyn Regret% | Gain vs BF(train) | Gain vs BF(hind) | Miss% | Sw/100 | Replan p99 (µs) |
|---|---|---|---|---|---|---|---|---|---|
| oracle | Ref | 182.33 | 1047.6 | +0.00% | +46.92% | +41.07% | 0.00% | 23.95 | 3.1 |
| best_fixed(hindsight) | Ref | 309.41 | 1469.1 | +69.70% | +9.93% | 0.00% | 1.20% | 0.12 | 0.0 |
| best_fixed(train) | Ref | 343.52 | **1261.0** | +88.41% | 0.00% | −11.02% | 1.02% | 0.00 | 0.0 |
| last | Kyuhee | 239.50 | 1065.2 | +31.36% | +30.28% | +22.60% | 0.63% | 23.92 | 3.0 |
| exp_lat | Cuong | 243.34 | 1065.2 | +33.46% | +29.16% | +21.35% | 0.71% | 19.33 | 3.2 |
| exp_lat_cvar | Cuong | 247.34 | 1065.2 | +35.66% | +28.00% | +20.06% | 0.64% | 28.81 | 3.1 |
| adaptive_p1 | Nghia | 249.47 | 1065.2 | +36.82% | +27.38% | +19.37% | 0.67% | 7.50 | 10.4 |
| ema | Kyuhee | 251.31 | 1065.2 | +37.83% | +26.84% | +18.78% | 0.74% | 22.48 | 3.1 |
| robust_hm | Kyuhee | 261.75 | 1065.2 | +43.56% | +23.80% | +15.40% | 0.71% | 11.49 | 3.7 |
| hm | Kyuhee | 262.89 | 1065.2 | +44.19% | +23.47% | +15.03% | 0.80% | 11.81 | 3.5 |
| ans_ns | Nghia | 319.79 | 1160.1 | +75.39% | +6.91% | −3.35% | 1.14% | 5.75 | 18.8 |
| vanilla_ans | Nghia (baseline) | 580.61 | 1727.8 | +218.45% | −69.02% | −87.65% | 6.02% | 11.58 | 16.7 |
| last+probe0 | Kyuhee (ablation) | 695.72 | 1065.2 | +281.58% | −102.53% | −124.85% | 0.24% | 11.47 | 2.8 |

### Row 0 dropped (`results/car_rate_M5_25x40_norow0_mobilenet/`)

| Policy | Author | Pooled Mean | p99 | Dyn Regret% | Gain vs BF(train) | Gain vs BF(hind) | Miss% | Sw/100 | Replan p99 (µs) |
|---|---|---|---|---|---|---|---|---|---|
| oracle | Ref | 181.54 | 788.3 | 0.00% | +46.49% | +39.32% | 0.00% | 23.76 | 3.1 |
| best_fixed(hindsight) | Ref | 299.19 | 1306.0 | +64.81% | +11.81% | 0.00% | 1.14% | 0.12 | 0.0 |
| best_fixed(train) | Ref | 339.23 | **873.7** | +86.87% | 0.00% | −13.39% | 0.96% | 0.00 | 0.0 |
| last | Kyuhee | 234.07 | 1065.2 | +28.94% | +31.00% | +21.77% | 0.57% | 23.82 | 3.0 |
| exp_lat | Cuong | 240.25 | 1065.2 | +32.34% | +29.18% | +19.70% | 0.65% | 19.41 | 3.0 |
| exp_lat_cvar | Cuong | 243.84 | 1065.2 | +34.32% | +28.12% | +18.50% | 0.58% | 28.82 | 3.1 |
| ema | Kyuhee | 245.90 | 1065.2 | +35.46% | +27.51% | +17.81% | 0.68% | 22.39 | 2.8 |
| robust_hm | Kyuhee | 255.22 | 1065.2 | +40.59% | +24.76% | +14.69% | 0.65% | 11.01 | 3.1 |
| hm | Kyuhee | 256.80 | 1065.2 | +41.46% | +24.30% | +14.17% | 0.74% | 11.35 | 3.4 |
| adaptive_p1 | Nghia | 263.95 | 1065.2 | +45.40% | +22.19% | +11.78% | 0.70% | 6.88 | 9.3 |
| ans_ns | Nghia | 301.49 | 1107.5 | +66.08% | +11.13% | −0.77% | 1.05% | 5.61 | 17.5 |
| vanilla_ans | Nghia (baseline) | 539.49 | 1582.9 | +197.18% | −59.03% | −80.32% | 2.46% | 6.28 | 15.3 |
| last+probe0 | Kyuhee (ablation) | 594.68 | 1065.2 | +227.58% | −75.30% | −98.77% | 0.23% | 14.40 | 3.0 |

## What changes

| | row 0 kept | row 0 dropped |
|---|---|---|
| best_fixed(train) cut | features4_7 | features4_7 |
| best_fixed(train) p99 | 1261.0 | **873.7** |
| adaptive p99 (all top policies) | 1065.2 | 1065.2 |
| **p99 winner** | **adaptive** | **fixed** |
| mean ranking (top 3) | last, exp_lat, exp_lat_cvar | last, exp_lat, exp_lat_cvar |

The tuned parameters are almost the same in both runs: last/ema probe 4, exp_lat n_bins 20.

## Why one row flips p99

Fixed `features4_7` latencies near the 99th percentile, sorted (pooled RTTs):

| | just below p99 | p99 | just above |
|---|---|---|---|
| row 0 kept | 1005, 1035 | **1261** | 1275, 1285 |
| row 0 dropped | 854, 855, 870 | **874** | 900, 990, 1005 |

- The fixed cut's latency distribution has a jump between normal requests (under ~1 s) and requests hit by a low-bandwidth second (over ~1.2 s).
- In the car fold that jump sits right at the top 1% (about 33 of 3,300 values). Adding or removing a few low-bandwidth first rows moves the p99 across it.
- The adaptive policies' p99 is pinned at 1065.2 ms, the all_local latency (42.6 ms × 25). They fall back to all_local in slightly more than 1% of requests, so 1065.2 is their p99 either way.

## About the first row

- In 29 of the 40 Belgian traces, row 0 is below half of that trace's median bandwidth. The median of row 0 is 5.5 Mb/s; the rest of the trace has a median of 31.2 Mb/s.
- Nghia attributes this to TCP slow start. We have not verified that cause.

## Takeaways

- With the same profile and code, the car-fold p99 comparison depends on one preprocessing choice. A single-fold p99 is too fragile to rank policies.
- The team should pick one row-0 rule for all runs. Dropping row 0 has data support.
- For tail claims, use p99 over all 40 traces, or report both row-0 variants side by side.
