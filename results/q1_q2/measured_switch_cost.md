# Partition switch cost, 1x Apple M5, torch 2.8.0, 4 threads, fp32, N=15

Median extra ms on the request after a switch to this cut (IQR in brackets).
serial = device + server (server learns the cut when the request arrives);
parallel = max(device, server) (both sides told before the request).

## preload

| model | cut | device MB | device | server MB | server | serial | parallel |
|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | input | 0.0 | 0.0 (0.0) | 22.18 | -0.49 (0.58) | -0.49 | 0.0 |
| mobilenet_v3_large | features0_2 | 0.02 | 0.09 (0.04) | 22.17 | -0.34 (0.29) | -0.25 | 0.09 |
| mobilenet_v3_large | features2_4 | 0.07 | 0.33 (0.1) | 22.12 | -0.38 (0.49) | -0.05 | 0.33 |
| mobilenet_v3_large | features4_7 | 0.31 | 0.18 (0.43) | 21.88 | -0.3 (0.31) | -0.12 | 0.18 |
| mobilenet_v3_large | features7_13 | 3.33 | 0.14 (0.87) | 18.86 | -0.08 (0.32) | 0.06 | 0.14 |
| mobilenet_v3_large | features13_17 | 12.15 | -0.31 (0.4) | 10.05 | 0.17 (0.01) | -0.14 | 0.17 |
| mobilenet_v3_large | all_local | 22.19 | -2.27 (0.98) | 0.0 | 0.0 (0.0) | -2.27 | 0.0 |
| resnet18 | input | 0.0 | 0.0 (0.0) | 46.85 | 0.31 (0.36) | 0.31 | 0.31 |
| resnet18 | stem | 0.04 | 0.35 (0.2) | 46.81 | 0.35 (0.13) | 0.7 | 0.35 |
| resnet18 | layer1 | 0.65 | 0.38 (0.15) | 46.21 | 0.18 (0.19) | 0.56 | 0.38 |
| resnet18 | layer2 | 2.77 | 0.33 (0.21) | 44.09 | 0.18 (0.12) | 0.51 | 0.33 |
| resnet18 | layer3 | 11.19 | 0.32 (0.17) | 35.66 | 0.11 (0.09) | 0.43 | 0.32 |
| resnet18 | layer4 | 44.8 | 0.1 (0.22) | 2.06 | 0.07 (0.01) | 0.17 | 0.1 |
| resnet18 | all_local | 46.85 | 0.21 (0.22) | 0.0 | 0.0 (0.0) | 0.21 | 0.21 |

## reload

| model | cut | device MB | device | server MB | server | serial | parallel |
|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | input | 0.0 | 0.0 (0.0) | 22.18 | 7.08 (0.44) | 7.08 | 7.08 |
| mobilenet_v3_large | features0_2 | 0.02 | 0.68 (0.05) | 22.17 | 7.14 (0.87) | 7.82 | 7.14 |
| mobilenet_v3_large | features2_4 | 0.07 | 1.48 (0.19) | 22.12 | 6.51 (0.87) | 7.99 | 6.51 |
| mobilenet_v3_large | features4_7 | 0.31 | 2.64 (0.37) | 21.88 | 5.44 (1.11) | 8.08 | 5.44 |
| mobilenet_v3_large | features7_13 | 3.33 | 5.07 (0.68) | 18.86 | 3.23 (0.56) | 8.3 | 5.07 |
| mobilenet_v3_large | features13_17 | 12.15 | 7.34 (0.59) | 10.05 | 1.28 (0.24) | 8.62 | 7.34 |
| mobilenet_v3_large | all_local | 22.19 | 5.84 (0.7) | 0.0 | 0.0 (0.0) | 5.84 | 5.84 |
| resnet18 | input | 0.0 | 0.0 (0.0) | 46.85 | 12.34 (1.13) | 12.34 | 12.34 |
| resnet18 | stem | 0.04 | 0.77 (0.36) | 46.81 | 11.5 (3.86) | 12.27 | 11.5 |
| resnet18 | layer1 | 0.65 | 1.26 (0.11) | 46.21 | 12.61 (2.28) | 13.87 | 12.61 |
| resnet18 | layer2 | 2.77 | 2.04 (0.22) | 44.09 | 10.88 (2.28) | 12.92 | 10.88 |
| resnet18 | layer3 | 11.19 | 4.06 (0.78) | 35.66 | 9.88 (2.08) | 13.94 | 9.88 |
| resnet18 | layer4 | 44.8 | 12.23 (3.0) | 2.06 | 0.53 (0.11) | 12.76 | 12.23 |
| resnet18 | all_local | 46.85 | 11.69 (0.66) | 0.0 | 0.0 (0.0) | 11.69 | 11.69 |

## script

| model | cut | device MB | device | server MB | server | serial | parallel |
|---|---|---|---|---|---|---|---|
| mobilenet_v3_large | input | 0.0 | 0.0 (0.0) | 22.18 | 202.44 (3.09) | 202.44 | 202.44 |
| mobilenet_v3_large | features0_2 | 0.02 | 9.06 (0.36) | 22.17 | 196.05 (2.08) | 205.11 | 196.05 |
| mobilenet_v3_large | features2_4 | 0.07 | 26.58 (0.52) | 22.12 | 180.87 (2.93) | 207.45 | 180.87 |
| mobilenet_v3_large | features4_7 | 0.31 | 67.66 (0.56) | 21.88 | 139.87 (1.94) | 207.53 | 139.87 |
| mobilenet_v3_large | features7_13 | 3.33 | 125.87 (0.94) | 18.86 | 81.43 (1.02) | 207.3 | 125.87 |
| mobilenet_v3_large | features13_17 | 12.15 | 204.43 (4.64) | 10.05 | 5.04 (0.17) | 209.47 | 204.43 |
| mobilenet_v3_large | all_local | 22.19 | 202.01 (2.85) | 0.0 | 0.0 (0.0) | 202.01 | 202.01 |
| resnet18 | input | 0.0 | 0.0 (0.0) | 46.85 | 53.33 (1.61) | 53.33 | 53.33 |
| resnet18 | stem | 0.04 | 5.8 (0.6) | 46.81 | 50.24 (1.75) | 56.04 | 50.24 |
| resnet18 | layer1 | 0.65 | 15.27 (0.36) | 46.21 | 38.89 (0.78) | 54.16 | 38.89 |
| resnet18 | layer2 | 2.77 | 27.19 (0.71) | 44.09 | 27.75 (0.38) | 54.94 | 27.75 |
| resnet18 | layer3 | 11.19 | 38.54 (0.75) | 35.66 | 15.87 (0.38) | 54.41 | 38.54 |
| resnet18 | layer4 | 44.8 | 50.62 (1.18) | 2.06 | 2.98 (0.11) | 53.6 | 50.62 |
| resnet18 | all_local | 46.85 | 52.98 (1.1) | 0.0 | 0.0 (0.0) | 52.98 | 52.98 |
