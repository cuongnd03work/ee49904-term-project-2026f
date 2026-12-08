# Q1 Exact Bandwidth Regime Boundaries (`25x / 40x`)

Computed analytically from the frozen monotonic profiles in `profiles/<layout>/`.

## Layout: `nchw`

### `mobilenet_v3_large` (`all_local 1x = 40.753 ms`, `25x = 1018.8 ms`)

| RTT (ms) | Boundaries (Mb/s) | Regime Progression (low → high BW) |
|---:|---|---|
| 5 | 0.97, 2.99, 11.18, 48.17 | `all_local` → `features7_13` → `features4_7` → `features2_4` → `input` |
| 20 | 0.99, 2.99, 11.18, 48.17 | `all_local` → `features7_13` → `features4_7` → `features2_4` → `input` |
| 50 | 1.04, 2.99, 11.18, 48.17 | `all_local` → `features7_13` → `features4_7` → `features2_4` → `input` |

### `resnet18` (`all_local 1x = 5.531 ms`, `25x = 138.3 ms`)

| RTT (ms) | Boundaries (Mb/s) | Regime Progression (low → high BW) |
|---:|---|---|
| 5 | 36.65 | `all_local` → `input` |
| 20 | 41.35 | `all_local` → `input` |
| 50 | 55.64 | `all_local` → `input` |

## Layout: `nhwc`

### `mobilenet_v3_large` (`all_local 1x = 89.943 ms`, `25x = 2248.6 ms`)

| RTT (ms) | Boundaries (Mb/s) | Regime Progression (low → high BW) |
|---:|---|---|
| 5 | 0.59, 5.39, 9.26 | `all_local` → `features4_7` → `features2_4` → `input` |
| 20 | 0.60, 5.39, 9.26 | `all_local` → `features4_7` → `features2_4` → `input` |
| 50 | 0.61, 5.39, 9.26 | `all_local` → `features4_7` → `features2_4` → `input` |

### `resnet18` (`all_local 1x = 5.291 ms`, `25x = 132.3 ms`)

| RTT (ms) | Boundaries (Mb/s) | Regime Progression (low → high BW) |
|---:|---|---|
| 5 | 38.39 | `all_local` → `input` |
| 20 | 43.58 | `all_local` → `input` |
| 50 | 59.75 | `all_local` → `input` |

