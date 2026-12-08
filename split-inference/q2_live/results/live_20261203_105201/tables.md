# Q2 live harness: predicted vs measured

- folder: `results/live_20261203_105201`  · created 2026-12-03T10:52:01
- machine: arm64 macOS-26.6-arm64-arm-64bit, 10 cores, torch 2.8.0
- command: `python run_q2_live.py `
- harness: kit `split_serve.py --selftest`, unmodified; 1x/1x, fp32; 20 iterations (first dropped, mean of 19); stage profile = min of 10 repeats; 4 threads per process (kit auto-pin); RTT target 20.0 ms
- predicted = splitlib.total_latency_s = device stages + bytes/bandwidth + RTT + remote stages (stage times from the same run's profile_stages)

## 1. Pacer calibration (reference, not a ceiling)

```
[selftest] Pinning server and client to 4 threads each (cores 10). If the two processes fight over the same cores, a cost the prediction model lacks shows up as error.

  Pacer calibration — effective bandwidth measured per target bandwidth
      target   effective achieved
           5         5.0     100%
          10        10.0     100%
          25        24.9     100%
          50        49.8     100%
         100        97.8      98%
         250       236.3      95%

  → reference value: the highest target the pacer tracked in this calibration is about 250 Mb/s.
     This is a **reference value, not a guaranteed ceiling**. Calibration measures one payload
     size with nothing else running; a real run shares the machine with whatever else is open.
     The effective bandwidth is printed in the report of each run, so base your claims on that.
```

## 2. Predicted vs measured, NCHW

All times in ms. Error = (measured − predicted) / predicted.

| model | cut | target Mb/s | effective Mb/s | eff/target | measured | predicted | error |
|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | all_local | — | — | — | 42.5 | 41.6 | +2.2% |
| mobilenet_v3_large | input | 5.0 | 4.983 | 100% | 1061.3 | 1024.5 | +3.6% |
| mobilenet_v3_large | input | 25.0 | 24.924 | 100% | 286.5 | 254.2 | +12.7% |
| mobilenet_v3_large | input | 100.0 | 98.758 | 99% | 121.1 | 109.7 | +10.4% |
| mobilenet_v3_large | features2_4 | 5.0 | 4.97 | 99% | 579.5 | 543.0 | +6.7% |
| mobilenet_v3_large | features2_4 | 25.0 | 24.443 | 98% | 180.7 | 158.0 | +14.4% |
| mobilenet_v3_large | features2_4 | 100.0 | 96.1 | 96% | 94.4 | 85.1 | +10.9% |
| mobilenet_v3_large | features4_7 | 5.0 | 4.92 | 98% | 300.2 | 262.0 | +14.6% |
| mobilenet_v3_large | features4_7 | 25.0 | 23.306 | 93% | 116.3 | 101.7 | +14.4% |
| mobilenet_v3_large | features4_7 | 100.0 | 93.776 | 94% | 79.1 | 72.5 | +9.1% |
| resnet18 | all_local | — | — | — | 6.3 | 5.6 | +12.9% |
| resnet18 | input | 5.0 | 4.98 | 100% | 1020.4 | 988.9 | +3.2% |
| resnet18 | input | 25.0 | 24.926 | 100% | 242.8 | 218.2 | +11.3% |
| resnet18 | input | 100.0 | 97.876 | 98% | 97.3 | 73.7 | +32.1% |
| resnet18 | layer2 | 5.0 | 4.976 | 100% | 699.4 | 667.8 | +4.7% |
| resnet18 | layer2 | 25.0 | 24.808 | 99% | 181.1 | 154.0 | +17.6% |
| resnet18 | layer2 | 100.0 | 98.1 | 98% | 79.3 | 57.7 | +37.3% |
| resnet18 | layer3 | 5.0 | 4.98 | 100% | 377.5 | 346.7 | +8.9% |
| resnet18 | layer3 | 25.0 | 24.152 | 97% | 117.8 | 90.6 | +30.0% |
| resnet18 | layer3 | 100.0 | 94.37 | 94% | 55.3 | 41.6 | +32.9% |

## 3. Error decomposition, NCHW

Measured term − predicted term, ms. `ser` and `deser` have no counterpart in the model (predicted 0). `transfer` is what the kit derives as wire − RTT − remote − deser, so it also holds the response, pickling and socket time. `bytes Δ` = bytes sent − numel×4.

| model | cut | Mb/s | Δdevice | ser | Δtransfer | ΔRTT | deser | Δremote | total Δ | bytes Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | all_local | — | +0.9 | 0.0 | +0.0 | +0.0 | 0.0 | +0.0 | +0.9 | +0 |
| mobilenet_v3_large | input | 5.0 | +0.0 | 0.3 | +5.9 | +4.2 | 1.2 | +25.1 | +36.8 | +1,577 |
| mobilenet_v3_large | input | 25.0 | +0.0 | 0.3 | +1.1 | +4.4 | 1.1 | +25.3 | +32.3 | +1,577 |
| mobilenet_v3_large | input | 100.0 | +0.0 | 0.3 | +0.7 | +4.5 | 0.3 | +5.5 | +11.4 | +1,577 |
| mobilenet_v3_large | features2_4 | 5.0 | +1.1 | 0.2 | +5.4 | +4.2 | 1.1 | +24.5 | +36.5 | +1,577 |
| mobilenet_v3_large | features2_4 | 25.0 | +0.9 | 0.2 | +2.7 | +4.9 | 0.3 | +13.6 | +22.7 | +1,577 |
| mobilenet_v3_large | features2_4 | 100.0 | +0.7 | 0.2 | +1.1 | +4.4 | 0.2 | +2.6 | +9.2 | +1,577 |
| mobilenet_v3_large | features4_7 | 5.0 | +3.5 | 0.2 | +5.8 | +4.5 | 1.0 | +23.2 | +38.2 | +1,577 |
| mobilenet_v3_large | features4_7 | 25.0 | +1.9 | 0.2 | +3.5 | +4.8 | 0.2 | +4.1 | +14.6 | +1,577 |
| mobilenet_v3_large | features4_7 | 100.0 | +1.1 | 0.2 | +0.8 | +4.5 | 0.2 | -0.2 | +6.6 | +1,577 |
| resnet18 | all_local | — | +0.7 | 0.0 | +0.0 | +0.0 | 0.0 | +0.0 | +0.7 | +0 |
| resnet18 | input | 5.0 | +0.1 | 0.6 | +6.4 | +4.8 | 1.0 | +18.6 | +31.5 | +1,577 |
| resnet18 | input | 25.0 | +0.0 | 0.7 | +1.1 | +4.7 | 1.1 | +16.9 | +24.6 | +1,577 |
| resnet18 | input | 100.0 | +0.0 | 0.7 | +1.2 | +4.8 | 0.9 | +16.0 | +23.7 | +1,577 |
| resnet18 | layer2 | 5.0 | +9.5 | 0.4 | +5.6 | +4.2 | 1.1 | +10.8 | +31.6 | +1,577 |
| resnet18 | layer2 | 25.0 | +10.4 | 0.4 | +1.5 | +3.6 | 1.0 | +10.1 | +27.1 | +1,577 |
| resnet18 | layer2 | 100.0 | +7.8 | 0.4 | +0.8 | +4.9 | 0.6 | +7.1 | +21.5 | +1,577 |
| resnet18 | layer3 | 5.0 | +13.8 | 0.3 | +3.8 | +4.0 | 1.1 | +7.8 | +30.8 | +1,577 |
| resnet18 | layer3 | 25.0 | +11.6 | 0.3 | +2.8 | +4.5 | 0.9 | +7.1 | +27.2 | +1,577 |
| resnet18 | layer3 | 100.0 | +5.4 | 0.3 | +1.1 | +4.7 | 0.3 | +1.9 | +13.7 | +1,577 |

## 2. Predicted vs measured, NHWC

All times in ms. Error = (measured − predicted) / predicted.

| model | cut | target Mb/s | effective Mb/s | eff/target | measured | predicted | error |
|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | all_local | — | — | — | 92.7 | 90.2 | +2.8% |
| mobilenet_v3_large | input | 5.0 | 4.978 | 100% | 1107.6 | 1075.2 | +3.0% |
| mobilenet_v3_large | input | 25.0 | 24.922 | 100% | 331.8 | 304.2 | +9.1% |
| mobilenet_v3_large | input | 100.0 | 98.077 | 98% | 169.1 | 159.2 | +6.2% |
| mobilenet_v3_large | features2_4 | 5.0 | 4.96 | 99% | 624.6 | 591.9 | +5.5% |
| mobilenet_v3_large | features2_4 | 25.0 | 24.444 | 98% | 221.8 | 208.1 | +6.6% |
| mobilenet_v3_large | features2_4 | 100.0 | 95.996 | 96% | 143.0 | 136.0 | +5.1% |
| mobilenet_v3_large | features4_7 | 5.0 | 4.889 | 98% | 342.9 | 312.6 | +9.7% |
| mobilenet_v3_large | features4_7 | 25.0 | 23.159 | 93% | 159.5 | 149.7 | +6.6% |
| mobilenet_v3_large | features4_7 | 100.0 | 94.312 | 94% | 128.6 | 122.1 | +5.3% |
| resnet18 | all_local | — | — | — | 6.0 | 5.3 | +14.4% |
| resnet18 | input | 5.0 | 4.976 | 100% | 1017.4 | 988.6 | +2.9% |
| resnet18 | input | 25.0 | 24.917 | 100% | 243.1 | 217.9 | +11.5% |
| resnet18 | input | 100.0 | 97.981 | 98% | 96.8 | 73.4 | +31.8% |
| resnet18 | layer2 | 5.0 | 4.978 | 100% | 699.0 | 667.4 | +4.7% |
| resnet18 | layer2 | 25.0 | 24.798 | 99% | 182.4 | 153.6 | +18.7% |
| resnet18 | layer2 | 100.0 | 97.707 | 98% | 77.8 | 57.3 | +35.8% |
| resnet18 | layer3 | 5.0 | 4.98 | 100% | 376.3 | 346.3 | +8.7% |
| resnet18 | layer3 | 25.0 | 24.256 | 97% | 117.5 | 89.5 | +31.3% |
| resnet18 | layer3 | 100.0 | 94.725 | 95% | 54.9 | 41.3 | +33.0% |

## 3. Error decomposition, NHWC

Measured term − predicted term, ms. `ser` and `deser` have no counterpart in the model (predicted 0). `transfer` is what the kit derives as wire − RTT − remote − deser, so it also holds the response, pickling and socket time. `bytes Δ` = bytes sent − numel×4.

| model | cut | Mb/s | Δdevice | ser | Δtransfer | ΔRTT | deser | Δremote | total Δ | bytes Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | all_local | — | +2.5 | 0.0 | +0.0 | +0.0 | 0.0 | +0.0 | +2.5 | +0 |
| mobilenet_v3_large | input | 5.0 | +0.0 | 0.4 | +6.7 | +4.5 | 1.4 | +19.4 | +32.4 | +1,577 |
| mobilenet_v3_large | input | 25.0 | +0.0 | 0.4 | +1.1 | +4.8 | 1.3 | +20.1 | +27.6 | +1,577 |
| mobilenet_v3_large | input | 100.0 | +0.0 | 0.3 | +1.1 | +4.9 | 0.3 | +3.3 | +9.9 | +1,577 |
| mobilenet_v3_large | features2_4 | 5.0 | +0.5 | 0.2 | +6.4 | +5.0 | 1.2 | +19.3 | +32.7 | +1,577 |
| mobilenet_v3_large | features2_4 | 25.0 | +0.4 | 0.2 | +2.7 | +4.8 | 0.4 | +5.3 | +13.8 | +1,577 |
| mobilenet_v3_large | features2_4 | 100.0 | -0.1 | 0.2 | +1.1 | +4.8 | 0.2 | +0.6 | +6.9 | +1,577 |
| mobilenet_v3_large | features4_7 | 5.0 | +1.1 | 0.2 | +7.1 | +4.9 | 1.1 | +15.9 | +30.3 | +1,577 |
| mobilenet_v3_large | features4_7 | 25.0 | +1.1 | 0.1 | +3.7 | +4.5 | 0.2 | +0.1 | +9.8 | +1,577 |
| mobilenet_v3_large | features4_7 | 100.0 | +0.7 | 0.1 | +0.7 | +4.5 | 0.2 | +0.2 | +6.5 | +1,577 |
| resnet18 | all_local | — | +0.8 | 0.0 | +0.0 | +0.0 | 0.0 | +0.0 | +0.8 | +0 |
| resnet18 | input | 5.0 | +0.0 | 0.7 | +7.2 | +5.0 | 1.3 | +14.6 | +28.9 | +1,577 |
| resnet18 | input | 25.0 | +0.1 | 0.9 | +1.1 | +5.0 | 1.3 | +16.7 | +25.2 | +1,577 |
| resnet18 | input | 100.0 | +0.1 | 0.8 | +1.1 | +5.0 | 1.1 | +15.2 | +23.4 | +1,577 |
| resnet18 | layer2 | 5.0 | +9.4 | 0.6 | +5.4 | +4.7 | 1.3 | +10.2 | +31.6 | +1,577 |
| resnet18 | layer2 | 25.0 | +10.1 | 0.5 | +1.6 | +4.2 | 1.2 | +11.2 | +28.8 | +1,577 |
| resnet18 | layer2 | 100.0 | +6.7 | 0.5 | +0.9 | +4.9 | 0.7 | +6.9 | +20.5 | +1,577 |
| resnet18 | layer3 | 5.0 | +12.2 | 0.3 | +3.8 | +4.1 | 1.3 | +8.2 | +30.0 | +1,577 |
| resnet18 | layer3 | 25.0 | +12.4 | 0.4 | +2.5 | +4.2 | 1.1 | +7.4 | +28.0 | +1,577 |
| resnet18 | layer3 | 100.0 | +5.0 | 0.4 | +1.0 | +4.8 | 0.4 | +2.0 | +13.6 | +1,577 |

## 4. Stage profile, NCHW vs NHWC

Per-stage time, ms: minimum over all runs of that model and layout (each run profiles 10 repeats, keeps the min). This is the profile the kit's prediction uses.

### mobilenet_v3_large

| stage | NCHW | NHWC | NHWC/NCHW |
|---|---|---|---|
| features0_2 | 0.332 | 2.323 | 7.00 |
| features2_4 | 1.722 | 7.688 | 4.46 |
| features4_7 | 4.913 | 9.545 | 1.94 |
| features7_13 | 3.871 | 30.550 | 7.89 |
| features13_17 | 29.938 | 38.643 | 1.29 |
| head | 0.045 | 0.050 | 1.10 |
| **sum** | **40.821** | **88.798** | **2.18** |

Measured device compute in the live loop (ms, mean of 19 requests; for split cuts, the highest-bandwidth run):

| cut | NCHW | NHWC |
|---|---|---|
| all_local | 42.5 | 92.7 |
| input | 0.0 | 0.0 |
| features2_4 | 2.8 | 10.7 |
| features4_7 | 8.2 | 21.3 |

### resnet18

| stage | NCHW | NHWC | NHWC/NCHW |
|---|---|---|---|
| stem | 1.099 | 0.884 | 0.80 |
| layer1 | 0.953 | 1.066 | 1.12 |
| layer2 | 0.930 | 0.918 | 0.99 |
| layer3 | 1.042 | 0.927 | 0.89 |
| layer4 | 1.442 | 1.345 | 0.93 |
| head | 0.015 | 0.015 | 1.03 |
| **sum** | **5.481** | **5.155** | **0.94** |

Measured device compute in the live loop (ms, mean of 19 requests; for split cuts, the highest-bandwidth run):

| cut | NCHW | NHWC |
|---|---|---|
| all_local | 6.3 | 6.0 |
| input | 0.0 | 0.1 |
| layer2 | 10.8 | 9.6 |
| layer3 | 9.5 | 8.9 |

## 5. Predicted optimal cut: NCHW vs NHWC stage profile

Kit prediction formula with the stage minima of section 4 and fp32 bytes (numel×4), RTT 20 ms. 1x/1x is what the harness runs; 25x/40x is the team scenario (device slowdown / tail speedup, an assumption).

### mobilenet_v3_large

| Mb/s | 1x/1x NCHW | 1x/1x NHWC | 25x/40x NCHW | 25x/40x NHWC |
|---|---|---|---|---|
| 1 | all_local (40.8) | all_local (88.8) | features7_13 (994.2) | features4_7 (1514.2) |
| 2 | all_local (40.8) | all_local (88.8) | features7_13 (642.9) | features4_7 (1012.4) |
| 5 | all_local (40.8) | all_local (88.8) | features4_7 (395.7) | features4_7 (711.3) |
| 10 | all_local (40.8) | all_local (88.8) | features4_7 (295.4) | input (503.9) |
| 25 | all_local (40.8) | all_local (88.8) | features2_4 (168.7) | input (214.9) |
| 50 | all_local (40.8) | all_local (88.8) | input (117.4) | input (118.6) |
| 100 | all_local (40.8) | all_local (88.8) | input (69.2) | input (70.4) |
| 250 | all_local (40.8) | all_local (88.8) | input (40.3) | input (41.5) |

### resnet18

| Mb/s | 1x/1x NCHW | 1x/1x NHWC | 25x/40x NCHW | 25x/40x NHWC |
|---|---|---|---|---|
| 1 | all_local (5.5) | all_local (5.2) | all_local (137.0) | all_local (128.9) |
| 2 | all_local (5.5) | all_local (5.2) | all_local (137.0) | all_local (128.9) |
| 5 | all_local (5.5) | all_local (5.2) | all_local (137.0) | all_local (128.9) |
| 10 | all_local (5.5) | all_local (5.2) | all_local (137.0) | all_local (128.9) |
| 25 | all_local (5.5) | all_local (5.2) | all_local (137.0) | all_local (128.9) |
| 50 | all_local (5.5) | all_local (5.2) | input (116.5) | input (116.5) |
| 100 | all_local (5.5) | all_local (5.2) | input (68.3) | input (68.3) |
| 250 | all_local (5.5) | all_local (5.2) | input (39.4) | input (39.4) |
