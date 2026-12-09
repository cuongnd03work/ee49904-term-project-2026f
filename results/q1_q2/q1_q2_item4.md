# Q1 paper model and Q2 item 4 corrections (`25x / 40x`)

Boundaries (Mb/s) of the exact lower envelope; shifts are relative to the Q1 paper model (numel x 4 bytes, no ser/deser, no header). `frozen profile` is what the policy evaluation uses.

Measured terms from `results/q1_q2/q2_live_runs` (66 offloading records): header 1577 B, transfer overhead +1.05 ms, RTT overshoot +4.58 ms; `mobilenet_v3_large` compute x1.30 / x1.23, +1.1 / +9.1 ms (device / remote); `resnet18` compute x3.82 / x4.34, +10.0 / +9.6 ms (device / remote)

## RTT 5 ms

**`mobilenet_v3_large`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `features7_13` | 0.95 | 0.97 (+2%) | 0.95 (+0%) | 0.97 (+2%) | 0.97 (+2%) | 0.98 (+3%) | 0.98 (+3%) | — | — | 1.11 (+16%) | 0.99 (+4%) |
| `features7_13` → `features4_7` | 2.99 | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | — | — | 2.30 (-23%) | 2.99 (+0%) |
| `features4_7` → `features2_4` | 11.18 | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 5.39 (-52%) | 5.39 (-52%) | 8.60 (-23%) | 11.18 (+0%) |
| `features2_4` → `input` | 47.97 | 47.97 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 9.26 (-81%) | 9.26 (-81%) | 37.02 (-23%) | 47.17 (-2%) |
| `all_local` → `features4_7` | — | — | — | — | — | — | — | 0.59 | 0.59 | — | — |

**`resnet18`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `input` | 36.18 | 36.28 (+0%) | 36.54 (+1%) | 36.65 (+1%) | 36.94 (+2%) | 37.96 (+5%) | 38.28 (+6%) | 38.39 (+6%) | 40.18 (+11%) | 38.42 (+6%) | 41.45 (+15%) |

## RTT 20 ms

**`mobilenet_v3_large`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `features7_13` | 0.97 | 0.99 (+2%) | 0.97 (+0%) | 0.99 (+2%) | 0.99 (+2%) | 1.00 (+3%) | 1.00 (+3%) | — | — | 1.13 (+16%) | 1.02 (+4%) |
| `features7_13` → `features4_7` | 2.99 | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | — | — | 2.30 (-23%) | 2.99 (+0%) |
| `features4_7` → `features2_4` | 11.18 | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 5.39 (-52%) | 5.39 (-52%) | 8.60 (-23%) | 11.18 (+0%) |
| `features2_4` → `input` | 47.97 | 47.97 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 9.26 (-81%) | 9.26 (-81%) | 37.02 (-23%) | 47.17 (-2%) |
| `all_local` → `features4_7` | — | — | — | — | — | — | — | 0.60 | 0.60 | — | — |

**`resnet18`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `input` | 40.77 | 40.89 (+0%) | 41.23 (+1%) | 41.35 (+1%) | 41.72 (+2%) | 43.04 (+6%) | 43.44 (+7%) | 43.58 (+7%) | 45.91 (+13%) | 43.62 (+7%) | 47.57 (+17%) |

## RTT 50 ms

**`mobilenet_v3_large`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `features7_13` | 1.02 | 1.04 (+2%) | 1.02 (+0%) | 1.04 (+2%) | 1.04 (+2%) | 1.04 (+3%) | 1.04 (+3%) | — | — | 1.19 (+17%) | 1.06 (+4%) |
| `features7_13` → `features4_7` | 2.99 | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | 2.99 (+0%) | — | — | 2.30 (-23%) | 2.99 (+0%) |
| `features4_7` → `features2_4` | 11.18 | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 11.18 (+0%) | 5.39 (-52%) | 5.39 (-52%) | 8.60 (-23%) | 11.18 (+0%) |
| `features2_4` → `input` | 47.97 | 47.97 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 48.17 (+0%) | 9.26 (-81%) | 9.26 (-81%) | 37.02 (-23%) | 47.17 (-2%) |
| `all_local` → `features4_7` | — | — | — | — | — | — | — | 0.61 | 0.61 | — | — |

**`resnet18`**

| boundary | Q1 paper model | + payload header | + ser/deser | frozen profile | + transfer overhead | + RTT overshoot | all measured terms | NHWC frozen profile | NHWC + all | sens.: compute x ratio | sens.: compute + ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_local` → `input` | 54.66 | 54.81 (+0%) | 55.48 (+2%) | 55.64 (+2%) | 56.32 (+3%) | 58.73 (+7%) | 59.49 (+9%) | 59.75 (+9%) | 64.22 (+18%) | 59.83 (+9%) | 67.52 (+24%) |

