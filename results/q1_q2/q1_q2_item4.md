# Q1 paper model and Q2 item 4 corrections (`25x / 40x`)

Boundaries (Mb/s) of the exact lower envelope; shifts are relative to the Q1 paper model (numel x 4 bytes, no ser/deser, no header). `frozen profile` is what the policy evaluation uses.

Measured terms from `results/q1_q2/q2_live_runs` (96 offloading records): header 1577 B, transfer overhead +1.01 ms, RTT overshoot +4.23 ms; `mobilenet_v3_large` compute x1.39 / x1.54, +1.1 / +22.4 ms (device / remote); `resnet18` compute x3.93 / x4.87, +9.2 / +10.2 ms (device / remote)

## RTT 5 ms

**`mobilenet_v3_large`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `features7_13` | 0.95 | 0.97 (+2%) | 0.95 (+0%) | 0.97 (+2%) | 0.97 (+2%) | 0.98 (+3%) | 0.98 (+3%) | — | — | 1.15 (+20%) | 1.01 (+6%) |
| `features7_13` → `features4_7` | 2.99 | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | — | — | 2.16 (-28%) | 2.99 (+0%) |
| `features4_7` → `features2_4` | 11.18 | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 5.39 (-52%) | 5.39 (-52%) | 8.06 (-28%) | 11.18 (+0%) |
| `features2_4` → `input` | 47.97 | 47.97 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 9.26 (-81%) | 9.26 (-81%) | 34.70 (-28%) | 47.13 (-2%) |
| `all_local` → `features4_7` | — | — | — | — | — | — | — | 0.59 | 0.59 | — | — |

**`resnet18`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `input` | 36.18 | 36.28 (+0%) | 36.54 (+1%) | 36.65 (+1%) | 36.93 (+2%) | 37.86 (+5%) | 38.16 (+5%) | 38.39 (+6%) | 40.05 (+11%) | 38.33 (+6%) | 41.50 (+15%) |

## RTT 20 ms

**`mobilenet_v3_large`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `features7_13` | 0.97 | 0.99 (+2%) | 0.97 (+0%) | 0.99 (+2%) | 0.99 (+2%) | 1.00 (+3%) | 1.00 (+3%) | — | — | 1.18 (+21%) | 1.03 (+6%) |
| `features7_13` → `features4_7` | 2.99 | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | — | — | 2.16 (-28%) | 2.99 (+0%) |
| `features4_7` → `features2_4` | 11.18 | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 5.39 (-52%) | 5.39 (-52%) | 8.06 (-28%) | 11.18 (+0%) |
| `features2_4` → `input` | 47.97 | 47.97 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 9.26 (-81%) | 9.26 (-81%) | 34.70 (-28%) | 47.13 (-2%) |
| `all_local` → `features4_7` | — | — | — | — | — | — | — | 0.60 | 0.60 | — | — |

**`resnet18`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `input` | 40.77 | 40.89 (+0%) | 41.23 (+1%) | 41.35 (+1%) | 41.71 (+2%) | 42.90 (+5%) | 43.29 (+6%) | 43.58 (+7%) | 45.74 (+12%) | 43.50 (+7%) | 47.64 (+17%) |

## RTT 50 ms

**`mobilenet_v3_large`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `features7_13` | 1.02 | 1.04 (+2%) | 1.02 (+0%) | 1.04 (+2%) | 1.04 (+2%) | 1.04 (+3%) | 1.04 (+3%) | — | — | 1.24 (+22%) | 1.08 (+6%) |
| `features7_13` → `features4_7` | 2.99 | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | — | — | 2.16 (-28%) | 2.99 (+0%) |
| `features4_7` → `features2_4` | 11.18 | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 5.39 (-52%) | 5.39 (-52%) | 8.06 (-28%) | 11.18 (+0%) |
| `features2_4` → `input` | 47.97 | 47.97 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 9.26 (-81%) | 9.26 (-81%) | 34.70 (-28%) | 47.13 (-2%) |
| `all_local` → `features4_7` | — | — | — | — | — | — | — | 0.61 | 0.61 | — | — |

**`resnet18`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `input` | 54.66 | 54.81 (+0%) | 55.48 (+2%) | 55.64 (+2%) | 56.30 (+3%) | 58.49 (+7%) | 59.21 (+8%) | 59.75 (+9%) | 63.90 (+17%) | 59.60 (+9%) | 67.66 (+24%) |

