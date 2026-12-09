# Adaptive Split Inference — Evaluation Report

## 1. Experiment Configuration

| Parameter | Value |
|---|---|
| Layout | `nchw` |
| Models | `mobilenet_v3_large` |
| Scenario (`ds / ts`) | `25x / 40x` |
| RTTs (ms) | `[5.0, 20.0, 50.0]` (reads per-step `rtt_ms` from CSV when present) |
| Row 0 dropped (`no_row0`) | `True` |
| Timeout / Local finish | `timeout=True`, `local_finish=True` (`max(250 ms, 2.5 x T_local)`) |
| Switch cost | `0 ms` |
| Probing disabled | `True` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nchw`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 205.65 | +24.32% | 165.4 | 409.9 | 1018.8 | 0.00% | 0.00% | 23.17 | 0 | 100.0% | 13.94 |
| `best_fixed(train)` | 271.74 | -0.00% | 165.4 | 566.8 | 3566.1 | 2.74% | 1.90% | 0.00 | 0 | 45.2% | 0.30 |
| `best_fixed(hindsight)` | 267.63 | +1.51% | 171.0 | 472.5 | 3566.1 | 2.48% | 1.73% | 0.00 | 0 | 44.7% | 0.30 |
| `exp_lat` | 736.90 | -171.18% | 1018.8 | 1018.8 | 1018.8 | 0.35% | 0.25% | 7.02 | 0 | 23.4% | 8.63 |
| `exp_lat_cvar` | 852.36 | -213.67% | 1018.8 | 1018.8 | 1018.8 | 0.04% | 0.02% | 5.20 | 0 | 14.4% | 8.55 |
| `exp_tmo` | 491.33 | -80.81% | 214.1 | 1018.8 | 3566.0 | 1.40% | 1.06% | 7.82 | 0 | 36.6% | 0.70 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 202.8 / 1018.8 / 0.00% | 208.0 / 1018.8 / 0.00% |
| `best_fixed(train)` | 268.2 / 3566.1 / 2.69% | 274.6 / 3566.1 / 2.78% |
| `best_fixed(hindsight)` | 263.4 / 3566.1 / 2.39% | 271.1 / 3566.1 / 2.55% |
| `exp_lat` | 750.5 / 1018.8 / 0.30% | 725.9 / 1018.8 / 0.39% |
| `exp_lat_cvar` | 845.4 / 1018.8 / 0.04% | 858.0 / 1018.8 / 0.03% |
| `exp_tmo` | 507.1 / 3566.0 / 1.44% | 478.6 / 3566.0 / 1.37% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 196.6 | 247.8 | 758.6 (-206.16%) | 848.0 (-242.25%) | 593.7 (-139.60%) |
| `car` | 196.9 | 252.0 | 759.2 (-201.31%) | 833.2 (-230.66%) | 598.5 (-137.53%) |
| `foot` | 208.4 | 274.8 | 645.5 (-134.89%) | 838.2 (-205.01%) | 557.3 (-102.81%) |
| `train` | 217.9 | 305.3 | 690.7 (-126.25%) | 872.8 (-185.93%) | 288.2 (+5.60%) |
| `tram` | 212.2 | 288.9 | 819.7 (-183.69%) | 874.5 (-202.66%) | 362.9 (-25.59%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`train`** — mean `690.7 ms` (**`-126.25%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`train`** — mean `872.8 ms` (**`-185.93%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `288.2 ms` (**`+5.60%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 23.17 | 81483 (14.4%) | 0 (0.0%) | 407073 (72.1%) | 58764 (10.4%) | 6332 (1.1%) | 0 (0.0%) | 10909 (1.9%) |
| `best_fixed(train)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 484918 (85.9%) | 79643 (14.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 7.02 | 9342 (1.6%) | 0 (0.0%) | 146298 (25.9%) | 30435 (5.4%) | 10364 (1.8%) | 0 (0.0%) | 368122 (65.2%) |
| `exp_lat_cvar` | 564561 | 5.20 | 2203 (0.4%) | 0 (0.0%) | 83704 (14.8%) | 20477 (3.6%) | 5711 (1.0%) | 0 (0.0%) | 452466 (80.1%) |
| `exp_tmo` | 564561 | 7.82 | 4677 (0.8%) | 0 (0.0%) | 320439 (56.8%) | 61397 (10.9%) | 0 (0.0%) | 0 (0.0%) | 178048 (31.5%) |

### 2.5 `best_fixed(train)` vs `best_fixed(hindsight)` Cut Distribution Across (Fold, Trace, RTT) Runs

| Split Cut | Selected by `best_fixed(train)` | Selected by `best_fixed(hindsight)` |
|---|---:|---:|
| `input` | 0 (0.0%) | 0 (0.0%) |
| `features0_2` | 0 (0.0%) | 0 (0.0%) |
| `features2_4` | 1245 (100.0%) | 1108 (89.0%) |
| `features4_7` | 0 (0.0%) | 137 (11.0%) |
| `features7_13` | 0 (0.0%) | 0 (0.0%) |
| `features13_17` | 0 (0.0%) | 0 (0.0%) |
| `all_local` | 0 (0.0%) | 0 (0.0%) |

