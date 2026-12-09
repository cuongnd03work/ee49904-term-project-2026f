# Adaptive Split Inference — Evaluation Report

## 1. Experiment Configuration

| Parameter | Value |
|---|---|
| Layout | `nchw` |
| Models | `mobilenet_v3_large, resnet18` |
| Scenario (`ds / ts`) | `25x / 40x` |
| RTTs (ms) | `[5.0, 20.0, 50.0]` (reads per-step `rtt_ms` from CSV when present) |
| Row 0 dropped (`no_row0`) | `True` |
| Timeout / Local finish | `timeout=True`, `local_finish=True` (`max(250 ms, 2.5 x T_local)`) |
| Switch cost | `0 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `car` · seeds `[0, 1, 2, 3, 4]` (5 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `737b803` |

---

## 2. Results — `mobilenet_v3_large` (`nchw`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 196.85 | +21.88% | 162.1 | 377.3 | 1018.8 | 0.00% | 0.00% | 22.65 | 0 | 100.0% | 4.17 |
| `best_fixed(train)` | 251.98 | -0.00% | 162.1 | 487.5 | 3566.1 | 2.35% | 1.55% | 0.00 | 0 | 45.9% | 0.10 |
| `best_fixed(hindsight)` | 249.55 | +0.97% | 164.9 | 433.9 | 3566.1 | 2.19% | 1.44% | 0.00 | 0 | 45.6% | 0.10 |
| `exp_lat` | 243.14 | +3.51% | 167.5 | 466.4 | 1067.6 | 1.05% | 0.73% | 26.22 | 2724 | 57.8% | 2.88 |
| `exp_lat_cvar` | 256.86 | -1.94% | 173.2 | 590.7 | 1018.8 | 0.90% | 0.63% | 29.82 | 4074 | 48.1% | 2.73 |
| `exp_tmo` | 233.78 | +7.22% | 164.0 | 437.5 | 1143.9 | 1.11% | 0.78% | 15.27 | 2139 | 53.1% | 0.24 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 176.1 / 769.7 / 0.00% | 213.2 / 1018.8 / 0.00% |
| `best_fixed(train)` | 209.0 / 1627.7 / 1.49% | 285.8 / 3566.1 / 3.03% |
| `best_fixed(hindsight)` | 209.0 / 1627.7 / 1.49% | 281.5 / 3566.1 / 2.74% |
| `exp_lat` | 209.2 / 1018.8 / 0.70% | 269.9 / 1614.4 / 1.33% |
| `exp_lat_cvar` | 219.3 / 1018.8 / 0.63% | 286.4 / 1131.0 / 1.12% |
| `exp_tmo` | 202.3 / 1018.8 / 0.71% | 258.6 / 2195.5 / 1.42% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `car` | 196.9 | 252.0 | 243.1 (+3.51%) | 256.9 (-1.94%) | 233.8 (+7.22%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`car`** — mean `243.1 ms` (**`+3.51%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`car`** — mean `256.9 ms` (**`-1.94%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`car`** — mean `233.8 ms` (**`+7.22%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 113658 | 22.65 | 18369 (16.2%) | 0 (0.0%) | 82473 (72.6%) | 9834 (8.7%) | 1169 (1.0%) | 0 (0.0%) | 1813 (1.6%) |
| `best_fixed(train)` | 113658 | 0.00 | 0 (0.0%) | 0 (0.0%) | 113658 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 113658 | 0.00 | 0 (0.0%) | 0 (0.0%) | 103296 (90.9%) | 10362 (9.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 113658 | 26.22 | 4656 (4.1%) | 0 (0.0%) | 76206 (67.0%) | 22614 (19.9%) | 7452 (6.6%) | 0 (0.0%) | 2730 (2.4%) |
| `exp_lat_cvar` | 113658 | 29.82 | 519 (0.5%) | 0 (0.0%) | 71535 (62.9%) | 23124 (20.4%) | 14400 (12.7%) | 0 (0.0%) | 4080 (3.6%) |
| `exp_tmo` | 113658 | 15.27 | 1890 (1.7%) | 0 (0.0%) | 93147 (82.0%) | 14337 (12.6%) | 2139 (1.9%) | 0 (0.0%) | 2145 (1.9%) |

### 2.5 `best_fixed(train)` vs `best_fixed(hindsight)` Cut Distribution Across (Fold, Trace, RTT) Runs

| Split Cut | Selected by `best_fixed(train)` | Selected by `best_fixed(hindsight)` |
|---|---:|---:|
| `input` | 0 (0.0%) | 0 (0.0%) |
| `features0_2` | 0 (0.0%) | 0 (0.0%) |
| `features2_4` | 255 (100.0%) | 237 (92.9%) |
| `features4_7` | 0 (0.0%) | 18 (7.1%) |
| `features7_13` | 0 (0.0%) | 0 (0.0%) |
| `features13_17` | 0 (0.0%) | 0 (0.0%) |
| `all_local` | 0 (0.0%) | 0 (0.0%) |

---

## 2. Results — `resnet18` (`nchw`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 132.62 | +4.09% | 138.3 | 138.3 | 138.3 | 0.00% | 0.00% | 15.16 | 0 | 100.0% | 4.27 |
| `best_fixed(train)` | 138.27 | -0.00% | 138.3 | 138.3 | 138.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 0.09 |
| `best_fixed(hindsight)` | 137.99 | +0.21% | 138.3 | 138.3 | 138.3 | 0.51% | 0.02% | 0.00 | 0 | 49.9% | 0.09 |
| `exp_lat` | 138.27 | -0.00% | 138.3 | 138.3 | 138.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 2.82 |
| `exp_lat_cvar` | 138.27 | -0.00% | 138.3 | 138.3 | 138.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 2.64 |
| `exp_tmo` | 138.27 | -0.00% | 138.3 | 138.3 | 138.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 0.17 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 131.4 / 138.3 / 0.00% | 133.6 / 138.3 / 0.00% |
| `best_fixed(train)` | 138.3 / 138.3 / 0.00% | 138.3 / 138.3 / 0.00% |
| `best_fixed(hindsight)` | 138.3 / 138.3 / 0.00% | 137.8 / 138.3 / 0.92% |
| `exp_lat` | 138.3 / 138.3 / 0.00% | 138.3 / 138.3 / 0.00% |
| `exp_lat_cvar` | 138.3 / 138.3 / 0.00% | 138.3 / 138.3 / 0.00% |
| `exp_tmo` | 138.3 / 138.3 / 0.00% | 138.3 / 138.3 / 0.00% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `car` | 132.6 | 138.3 | 138.3 (-0.00%) | 138.3 (-0.00%) | 138.3 (-0.00%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`car`** — mean `138.3 ms` (**`-0.00%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`car`** — mean `138.3 ms` (**`-0.00%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`car`** — mean `138.3 ms` (**`-0.00%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `stem` | `layer1` | `layer2` | `layer3` | `layer4` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 113658 | 15.16 | 25290 (22.2%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 88368 (77.8%) |
| `best_fixed(train)` | 113658 | 0.00 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 113658 (100.0%) |
| `best_fixed(hindsight)` | 113658 | 0.00 | 1848 (1.6%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 111810 (98.4%) |
| `exp_lat` | 113658 | 0.00 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 113658 (100.0%) |
| `exp_lat_cvar` | 113658 | 0.00 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 113658 (100.0%) |
| `exp_tmo` | 113658 | 0.00 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 113658 (100.0%) |

### 2.5 `best_fixed(train)` vs `best_fixed(hindsight)` Cut Distribution Across (Fold, Trace, RTT) Runs

| Split Cut | Selected by `best_fixed(train)` | Selected by `best_fixed(hindsight)` |
|---|---:|---:|
| `input` | 0 (0.0%) | 6 (2.4%) |
| `stem` | 0 (0.0%) | 0 (0.0%) |
| `layer1` | 0 (0.0%) | 0 (0.0%) |
| `layer2` | 0 (0.0%) | 0 (0.0%) |
| `layer3` | 0 (0.0%) | 0 (0.0%) |
| `layer4` | 0 (0.0%) | 0 (0.0%) |
| `all_local` | 255 (100.0%) | 249 (97.6%) |

