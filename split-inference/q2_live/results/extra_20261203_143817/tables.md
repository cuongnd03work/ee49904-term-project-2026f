# Q2 live harness: follow-up runs

- folder: `results/extra_20261203_143817`  · created 2026-12-03T14:38:17
- machine: arm64 macOS-26.6-arm64-arm-64bit, 10 cores, torch 2.8.0
- command: `python run_q2_extra.py `
- harness and settings as `run_q2_live.py`: kit `split_serve.py --selftest`, unmodified; 1x/1x, fp32; 20 iterations (first dropped); stage profile min of 10; 4 threads per process; RTT 20 ms; NCHW

## A. High bandwidth (50, 250 Mb/s)

### Predicted vs measured

| model | cut | target Mb/s | effective Mb/s | eff/target | measured | predicted | error |
|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | input | 50 | 49.676 | 99% | 175.5 | 157.5 | +11.5% |
| mobilenet_v3_large | input | 250 | 235.757 | 94% | 89.0 | 80.1 | +11.1% |
| mobilenet_v3_large | features2_4 | 50 | 49.448 | 99% | 121.7 | 109.0 | +11.6% |
| mobilenet_v3_large | features2_4 | 250 | 205.961 | 82% | 79.0 | 70.1 | +12.7% |
| mobilenet_v3_large | features4_7 | 50 | 46.406 | 93% | 89.1 | 81.0 | +10.0% |
| mobilenet_v3_large | features4_7 | 250 | 214.919 | 86% | 71.8 | 65.0 | +10.5% |
| resnet18 | input | 50 | 49.74 | 99% | 145.7 | 121.9 | +19.5% |
| resnet18 | input | 250 | 236.23 | 94% | 59.7 | 44.8 | +33.1% |
| resnet18 | layer2 | 50 | 49.578 | 99% | 113.8 | 89.7 | +26.8% |
| resnet18 | layer2 | 250 | 230.198 | 92% | 50.5 | 38.4 | +31.3% |
| resnet18 | layer3 | 50 | 48.424 | 97% | 79.8 | 57.7 | +38.4% |
| resnet18 | layer3 | 250 | 207.014 | 83% | 42.2 | 31.9 | +32.0% |

### Error decomposition (measured − predicted, ms; `ser`/`deser` unmodeled)

| model | cut | Mb/s | Δdevice | ser | Δtransfer | ΔRTT | deser | Δremote | total Δ |
|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | input | 50 | +0.0 | 0.3 | +0.9 | +4.3 | 0.4 | +12.1 | +18.0 |
| mobilenet_v3_large | input | 250 | +0.0 | 0.3 | +1.2 | +4.8 | 0.2 | +2.3 | +8.9 |
| mobilenet_v3_large | features2_4 | 50 | +0.8 | 0.2 | +0.8 | +4.6 | 0.3 | +6.1 | +12.7 |
| mobilenet_v3_large | features2_4 | 250 | +0.4 | 0.2 | +2.1 | +4.6 | 0.2 | +1.4 | +8.9 |
| mobilenet_v3_large | features4_7 | 50 | +1.3 | 0.1 | +1.8 | +3.6 | 0.2 | +1.0 | +8.1 |
| mobilenet_v3_large | features4_7 | 250 | +1.0 | 0.1 | +0.7 | +4.6 | 0.2 | +0.1 | +6.8 |
| resnet18 | input | 50 | +0.0 | 0.7 | +0.8 | +4.8 | 1.0 | +16.6 | +23.8 |
| resnet18 | input | 250 | +0.0 | 0.4 | +1.2 | +4.8 | 0.5 | +8.0 | +14.8 |
| resnet18 | layer2 | 50 | +8.5 | 0.5 | +0.8 | +4.2 | 0.9 | +9.3 | +24.0 |
| resnet18 | layer2 | 250 | +3.6 | 0.3 | +1.2 | +4.4 | 0.3 | +2.2 | +12.0 |
| resnet18 | layer3 | 50 | +10.0 | 0.3 | +1.3 | +5.0 | 0.6 | +4.8 | +22.1 |
| resnet18 | layer3 | 250 | +2.8 | 0.2 | +1.4 | +4.6 | 0.2 | +1.0 | +10.2 |

## B. Run-to-run spread (3 independent runs per configuration)

Each run is a fresh server + client pair, its own stage profile, and 19 timed requests. Cells are mean ± sample std over the runs [min – max]; times in ms.

| model | cut | Mb/s | runs | measured | predicted | error % | Δdevice | Δremote | ΔRTT | effective Mb/s |
|---|---|---|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | input | 5 | 3 | 1061.5 ± 0.1 [1061.4 – 1061.6] | 1024.8 ± 0.2 [1024.7 – 1025.0] | 3.6 ± 0.0 [3.6 – 3.6] | 0.0 ± 0.0 [0.0 – 0.0] | 24.3 ± 0.1 [24.2 – 24.5] | 4.6 ± 0.1 [4.5 – 4.6] | 5.0 ± 0.0 [5.0 – 5.0] |
| mobilenet_v3_large | input | 25 | 3 | 285.4 ± 0.1 [285.3 – 285.5] | 253.5 ± 0.3 [253.2 – 253.8] | 12.6 ± 0.1 [12.5 – 12.7] | 0.0 ± 0.0 [0.0 – 0.0] | 24.6 ± 0.3 [24.4 – 25.0] | 4.7 ± 0.1 [4.6 – 4.8] | 24.9 ± 0.0 [24.9 – 24.9] |
| mobilenet_v3_large | input | 100 | 3 | 121.0 ± 0.4 [120.6 – 121.4] | 109.8 ± 0.3 [109.5 – 110.1] | 10.2 ± 0.4 [9.7 – 10.5] | 0.0 ± 0.0 [0.0 – 0.0] | 5.3 ± 0.5 [5.0 – 6.0] | 4.2 ± 0.3 [4.0 – 4.6] | 98.2 ± 0.2 [98.0 – 98.3] |
| resnet18 | layer2 | 5 | 3 | 700.5 ± 1.0 [699.4 – 701.1] | 667.8 ± 0.0 [667.8 – 667.8] | 4.9 ± 0.1 [4.7 – 5.0] | 11.0 ± 0.6 [10.4 – 11.7] | 11.8 ± 0.2 [11.6 – 12.0] | 3.4 ± 0.3 [3.0 – 3.6] | 5.0 ± 0.0 [5.0 – 5.0] |
| resnet18 | layer2 | 25 | 3 | 182.4 ± 1.1 [181.2 – 183.2] | 154.0 ± 0.1 [154.0 – 154.1] | 18.4 ± 0.7 [17.6 – 19.0] | 10.5 ± 0.5 [10.1 – 11.0] | 10.8 ± 0.6 [10.0 – 11.2] | 4.1 ± 0.3 [3.9 – 4.4] | 24.8 ± 0.0 [24.8 – 24.8] |
| resnet18 | layer2 | 100 | 3 | 76.8 ± 2.8 [73.7 – 79.3] | 57.7 ± 0.0 [57.6 – 57.7] | 33.2 ± 4.9 [27.8 – 37.5] | 6.8 ± 1.1 [5.5 – 7.7] | 6.1 ± 1.4 [4.5 – 7.1] | 4.6 ± 0.4 [4.2 – 5.0] | 98.0 ± 0.3 [97.6 – 98.3] |
