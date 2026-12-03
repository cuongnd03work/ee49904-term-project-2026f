# Q1 regime boundaries and Q2 item 4 (boundary correction)

- folder: `results/q1_20261203_153149`
- scenario: device slowdown 25x, tail speedup 40x (team assumption), fp32, 4 threads, M5
- step 1: kit `split_bench.py` unmodified, NCHW and `--channels-last`; commands and stage tables in `bench_*.txt`
- boundaries solved exactly from split_bench's per-cut device / remote / bytes (T = device + bytes/bandwidth + RTT + remote; all_local = device only), searched over 0.1–1000 Mb/s

## Q1. Optimal cut per bandwidth (kit model, NCHW)

### mobilenet_v3_large

| Mb/s | RTT 5 ms | RTT 20 ms | RTT 50 ms |
|---|---|---|---|
| 0.5 | all_local (1033.4) | all_local (1033.4) | all_local (1033.4) |
| 1 | features7_13 (981.0) | features7_13 (996.0) | features7_13 (1026.0) |
| 2 | features7_13 (629.7) | features7_13 (644.7) | features7_13 (674.7) |
| 5 | features4_7 (382.1) | features4_7 (397.1) | features4_7 (427.1) |
| 10 | features4_7 (281.8) | features4_7 (296.8) | features4_7 (326.8) |
| 20 | features2_4 (177.9) | features2_4 (192.9) | features2_4 (222.9) |
| 50 | input (102.4) | input (117.4) | input (147.4) |
| 100 | input (54.2) | input (69.2) | input (99.2) |
| 200 | input (30.1) | input (45.1) | input (75.1) |
| 500 | input (15.7) | input (30.7) | input (60.7) |

### resnet18

| Mb/s | RTT 5 ms | RTT 20 ms | RTT 50 ms |
|---|---|---|---|
| 0.5 | all_local (138.6) | all_local (138.6) | all_local (138.6) |
| 1 | all_local (138.6) | all_local (138.6) | all_local (138.6) |
| 2 | all_local (138.6) | all_local (138.6) | all_local (138.6) |
| 5 | all_local (138.6) | all_local (138.6) | all_local (138.6) |
| 10 | all_local (138.6) | all_local (138.6) | all_local (138.6) |
| 20 | all_local (138.6) | all_local (138.6) | all_local (138.6) |
| 50 | input (101.5) | input (116.5) | all_local (138.6) |
| 100 | input (53.3) | input (68.3) | input (98.3) |
| 200 | input (29.2) | input (44.2) | input (74.2) |
| 500 | input (14.8) | input (29.8) | input (59.8) |

## Q1. Regime boundaries and the dominant term (kit model, NCHW)

Below a boundary the lower-bandwidth winner (later cut, fewer bytes) wins. Above it the earlier cut wins. ΔC = Δdevice − extra remote (− RTT when leaving all_local): what the earlier cut saves before transfer (ms). Δbytes = extra bytes it sends. Boundary = Δbytes·8 / ΔC. At the boundary the extra transfer time equals ΔC.

| model | RTT | boundary Mb/s | below → above | Δdevice (ms) | extra remote (ms) | ΔC (ms) | Δbytes | reading |
|---|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | 5 | **0.93** | all_local → features7_13 | 760.7 | 0.8 | 755.0 | +87,808 | offloading starts: device compute saved (761 ms) outweighs RTT + transfer |
| mobilenet_v3_large | 5 | **3.10** | features7_13 → features4_7 | 97.1 | 0.1 | 97.0 | +37,632 | device time saved (97.1 ms) vs 38 kB more to send |
| mobilenet_v3_large | 5 | **11.3** | features4_7 → features2_4 | 124.1 | 0.1 | 124.0 | +175,616 | device time saved (124.1 ms) vs 176 kB more to send |
| mobilenet_v3_large | 5 | **46.8** | features2_4 → input | 51.5 | 0.1 | 51.4 | +301,056 | device time saved (51.5 ms) vs 301 kB more to send |
| mobilenet_v3_large | 20 | **0.95** | all_local → features7_13 | 760.7 | 0.8 | 740.0 | +87,808 | offloading starts: device compute saved (761 ms) outweighs RTT + transfer |
| mobilenet_v3_large | 20 | **3.10** | features7_13 → features4_7 | 97.1 | 0.1 | 97.0 | +37,632 | device time saved (97.1 ms) vs 38 kB more to send |
| mobilenet_v3_large | 20 | **11.3** | features4_7 → features2_4 | 124.1 | 0.1 | 124.0 | +175,616 | device time saved (124.1 ms) vs 176 kB more to send |
| mobilenet_v3_large | 20 | **46.8** | features2_4 → input | 51.5 | 0.1 | 51.4 | +301,056 | device time saved (51.5 ms) vs 301 kB more to send |
| mobilenet_v3_large | 50 | **0.99** | all_local → features7_13 | 760.7 | 0.8 | 710.0 | +87,808 | offloading starts: device compute saved (761 ms) outweighs RTT + transfer |
| mobilenet_v3_large | 50 | **3.10** | features7_13 → features4_7 | 97.1 | 0.1 | 97.0 | +37,632 | device time saved (97.1 ms) vs 38 kB more to send |
| mobilenet_v3_large | 50 | **11.3** | features4_7 → features2_4 | 124.1 | 0.1 | 124.0 | +175,616 | device time saved (124.1 ms) vs 176 kB more to send |
| mobilenet_v3_large | 50 | **46.8** | features2_4 → input | 51.5 | 0.1 | 51.4 | +301,056 | device time saved (51.5 ms) vs 301 kB more to send |
| resnet18 | 5 | **36.1** | all_local → input | 138.6 | 0.1 | 133.4 | +602,112 | offloading starts: device compute saved (139 ms) outweighs RTT + transfer |
| resnet18 | 20 | **40.7** | all_local → input | 138.6 | 0.1 | 118.4 | +602,112 | offloading starts: device compute saved (139 ms) outweighs RTT + transfer |
| resnet18 | 50 | **54.5** | all_local → input | 138.6 | 0.1 | 88.4 | +602,112 | offloading starts: device compute saved (139 ms) outweighs RTT + transfer |

## Q2 item 4. Corrections measured in q2_live

| correction | value | source |
|---|---|---|
| payload header | +1577 bytes per request | bytes sent − numel×4, identical in all 66 offloading runs |
| transfer overhead | +1.05 ms per request (IQR 0.66–2.54) | median of measured transfer − bytes·8/target, 66 runs. With the header it reproduces the effective-bandwidth shortfall |
| RTT overshoot | +4.58 ms | median measured RTT − target. **Emulator artifact**: a real link's RTT is whatever it is |
| ser / deser | per cut, 0.1–1.1 ms each | live median where measured, team profile (also live harness) elsewhere; unscaled, as in the policy evaluation |
| NHWC profile | kit `split_bench.py --channels-last` | `bench_NHWC.txt` |
| live-loop compute gap, as a ratio (sensitivity) | mobilenet_v3_large: device ×1.30, remote ×1.23; resnet18: device ×3.82, remote ×4.34 | median measured/predicted over NCHW live runs; scaled with the scenario (×25 / ÷40 applies to the inflated time) |
| live-loop compute gap, as fixed ms (sensitivity) | mobilenet_v3_large: device +1.1 ms, remote +9.1 ms; resnet18: device +10.0 ms, remote +9.6 ms | median measured − predicted over NCHW live runs; added unscaled, as if it were a wake-up cost |

Both compute-gap variants apply to offloading cuts only and are kept out of 'all three': the cause is unverified, the gap shrinks with idle time (q2_live), and the two readings bracket how it would carry over to the scenario.

### Boundaries after correction, RTT 5 ms

Cells: boundary in Mb/s (shift vs baseline). — = this boundary does not exist in that variant.

**mobilenet_v3_large**

| boundary | baseline (kit model) | + payload & transfer overhead | + ser / deser | + RTT overshoot | all three | NHWC profile | NHWC + all three | sens.: compute gap ×ratio | sens.: compute gap +ms |
|---|---|---|---|---|---|---|---|---|---|
| all_local → features7_13 | 0.93 | 0.95 (+2%) | 0.93 (+0%) | 0.94 (+1%) | 0.95 (+3%) | — | — | 1.07 (+15%) | 0.97 (+4%) |
| features7_13 → features4_7 | 3.10 | 3.10 (+0%) | 3.11 (+0%) | 3.10 (-0%) | 3.11 (+0%) | — | — | 2.39 (-23%) | 3.11 (+0%) |
| features4_7 → features2_4 | 11.3 | 11.3 (-0%) | 11.3 (+0%) | 11.3 (+0%) | 11.3 (+0%) | 5.77 (-49%) | 5.77 (-49%) | 8.72 (-23%) | 11.3 (+0%) |
| features2_4 → input | 46.8 | 46.8 (+0%) | 47.8 (+2%) | 46.8 (+0%) | 47.8 (+2%) | 9.53 (-80%) | 9.57 (-80%) | 36.6 (-22%) | 46.8 (-0%) |
| all_local → features4_7 | — | — | — | — | — | 0.57 | 0.57 | — | — |

**resnet18**

| boundary | baseline (kit model) | + payload & transfer overhead | + ser / deser | + RTT overshoot | all three | NHWC profile | NHWC + all three | sens.: compute gap ×ratio | sens.: compute gap +ms |
|---|---|---|---|---|---|---|---|---|---|
| all_local → input | 36.1 | 36.5 (+1%) | 36.5 (+1%) | 37.4 (+4%) | 38.3 (+6%) | 38.1 (+6%) | 40.5 (+12%) | 38.4 (+6%) | 41.4 (+15%) |

### Boundaries after correction, RTT 20 ms

Cells: boundary in Mb/s (shift vs baseline). — = this boundary does not exist in that variant.

**mobilenet_v3_large**

| boundary | baseline (kit model) | + payload & transfer overhead | + ser / deser | + RTT overshoot | all three | NHWC profile | NHWC + all three | sens.: compute gap ×ratio | sens.: compute gap +ms |
|---|---|---|---|---|---|---|---|---|---|
| all_local → features7_13 | 0.95 | 0.97 (+2%) | 0.95 (+0%) | 0.96 (+1%) | 0.97 (+3%) | — | — | 1.10 (+16%) | 0.99 (+4%) |
| features7_13 → features4_7 | 3.10 | 3.10 (+0%) | 3.11 (+0%) | 3.10 (-0%) | 3.11 (+0%) | — | — | 2.39 (-23%) | 3.11 (+0%) |
| features4_7 → features2_4 | 11.3 | 11.3 (+0%) | 11.3 (+0%) | 11.3 (+0%) | 11.3 (+0%) | 5.77 (-49%) | 5.77 (-49%) | 8.72 (-23%) | 11.3 (+0%) |
| features2_4 → input | 46.8 | 46.8 (-0%) | 47.8 (+2%) | 46.8 (+0%) | 47.8 (+2%) | 9.53 (-80%) | 9.57 (-80%) | 36.6 (-22%) | 46.8 (-0%) |
| all_local → features4_7 | — | — | — | — | — | 0.57 | 0.58 | — | — |

**resnet18**

| boundary | baseline (kit model) | + payload & transfer overhead | + ser / deser | + RTT overshoot | all three | NHWC profile | NHWC + all three | sens.: compute gap ×ratio | sens.: compute gap +ms |
|---|---|---|---|---|---|---|---|---|---|
| all_local → input | 40.7 | 41.1 (+1%) | 41.2 (+1%) | 42.3 (+4%) | 43.4 (+7%) | 43.2 (+6%) | 46.4 (+14%) | 43.6 (+7%) | 47.6 (+17%) |

### Boundaries after correction, RTT 50 ms

Cells: boundary in Mb/s (shift vs baseline). — = this boundary does not exist in that variant.

**mobilenet_v3_large**

| boundary | baseline (kit model) | + payload & transfer overhead | + ser / deser | + RTT overshoot | all three | NHWC profile | NHWC + all three | sens.: compute gap ×ratio | sens.: compute gap +ms |
|---|---|---|---|---|---|---|---|---|---|
| all_local → features7_13 | 0.99 | 1.01 (+2%) | 0.99 (+0%) | 1.00 (+1%) | 1.02 (+3%) | — | — | 1.15 (+16%) | 1.03 (+4%) |
| features7_13 → features4_7 | 3.10 | 3.10 (+0%) | 3.11 (+0%) | 3.10 (-0%) | 3.11 (+0%) | — | — | 2.39 (-23%) | 3.11 (+0%) |
| features4_7 → features2_4 | 11.3 | 11.3 (+0%) | 11.3 (+0%) | 11.3 (+0%) | 11.3 (+0%) | 5.77 (-49%) | 5.77 (-49%) | 8.72 (-23%) | 11.3 (+0%) |
| features2_4 → input | 46.8 | 46.8 (-0%) | 47.8 (+2%) | 46.8 (+0%) | 47.8 (+2%) | 9.53 (-80%) | 9.57 (-80%) | 36.6 (-22%) | 46.8 (-0%) |
| all_local → features4_7 | — | — | — | — | — | 0.58 | 0.59 | — | — |

**resnet18**

| boundary | baseline (kit model) | + payload & transfer overhead | + ser / deser | + RTT overshoot | all three | NHWC profile | NHWC + all three | sens.: compute gap ×ratio | sens.: compute gap +ms |
|---|---|---|---|---|---|---|---|---|---|
| all_local → input | 54.5 | 55.3 (+1%) | 55.5 (+2%) | 57.4 (+5%) | 59.5 (+9%) | 59.2 (+9%) | 65.1 (+20%) | 59.8 (+10%) | 67.5 (+24%) |
