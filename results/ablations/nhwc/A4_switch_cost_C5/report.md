# Adaptive Split Inference — Evaluation Report

## 1. Experiment Configuration

| Parameter | Value |
|---|---|
| Layout | `nhwc` |
| Models | `mobilenet_v3_large` |
| Scenario (`ds / ts`) | `25x / 40x` |
| RTTs (ms) | `[5.0, 20.0, 50.0]` (reads per-step `rtt_ms` from CSV when present) |
| Row 0 dropped (`no_row0`) | `True` |
| Timeout / Local finish | `timeout=True`, `local_finish=True` (`max(250 ms, 2.5 x T_local)`) |
| Switch cost | `5 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nhwc`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 296.35 | +31.38% | 200.3 | 758.2 | 2248.6 | 0.88% | 0.00% | 9.72 | 0 | 100.0% | 13.76 |
| `best_fixed(train)` | 431.88 | -0.00% | 200.1 | 1006.7 | 7870.3 | 2.44% | 1.82% | 0.00 | 0 | 36.6% | 0.31 |
| `best_fixed(hindsight)` | 428.45 | +0.79% | 202.6 | 915.4 | 7870.3 | 2.36% | 1.75% | 0.00 | 0 | 36.8% | 0.31 |
| `exp_lat` | 421.81 | +2.33% | 207.9 | 830.0 | 7870.2 | 2.43% | 1.23% | 20.12 | 4920 | 45.4% | 8.45 |
| `exp_lat_cvar` | 474.94 | -9.97% | 220.6 | 1507.6 | 2253.6 | 4.19% | 0.77% | 28.70 | 18099 | 39.3% | 8.49 |
| `exp_tmo` | 409.08 | +5.28% | 203.3 | 927.6 | 7870.2 | 2.71% | 1.24% | 12.83 | 6156 | 47.3% | 0.70 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 290.7 / 2248.6 / 0.94% | 300.9 / 2248.6 / 0.83% |
| `best_fixed(train)` | 424.8 / 7870.3 / 2.44% | 437.6 / 7870.3 / 2.45% |
| `best_fixed(hindsight)` | 420.5 / 7870.3 / 2.34% | 434.8 / 7870.3 / 2.38% |
| `exp_lat` | 416.9 / 7870.2 / 2.47% | 425.8 / 7870.2 / 2.39% |
| `exp_lat_cvar` | 466.1 / 2324.9 / 4.08% | 482.1 / 2253.6 / 4.28% |
| `exp_tmo` | 405.2 / 7870.2 / 2.78% | 412.2 / 7870.2 / 2.66% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 276.9 | 380.5 | 389.8 (-2.45%) | 438.3 (-15.19%) | 367.2 (+3.50%) |
| `car` | 277.2 | 389.6 | 385.7 (+1.01%) | 438.2 (-12.47%) | 372.3 (+4.44%) |
| `foot` | 301.7 | 437.3 | 428.9 (+1.93%) | 490.2 (-12.09%) | 414.0 (+5.34%) |
| `train` | 323.1 | 504.9 | 476.9 (+5.54%) | 534.8 (-5.94%) | 470.6 (+6.79%) |
| `tram` | 311.0 | 468.8 | 443.1 (+5.48%) | 490.0 (-4.52%) | 439.4 (+6.27%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`train`** — mean `476.9 ms` (**`+5.54%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`tram`** — mean `490.0 ms` (**`-4.52%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `470.6 ms` (**`+6.79%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 9.72 | 505887 (89.6%) | 0 (0.0%) | 27630 (4.9%) | 21597 (3.8%) | 0 (0.0%) | 0 (0.0%) | 9447 (1.7%) |
| `best_fixed(train)` | 564561 | 0.00 | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 530109 (93.9%) | 0 (0.0%) | 34452 (6.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 20.12 | 415047 (73.5%) | 0 (0.0%) | 61413 (10.9%) | 78237 (13.9%) | 4920 (0.9%) | 0 (0.0%) | 4944 (0.9%) |
| `exp_lat_cvar` | 564561 | 28.70 | 349542 (61.9%) | 0 (0.0%) | 43635 (7.7%) | 135144 (23.9%) | 18099 (3.2%) | 0 (0.0%) | 18141 (3.2%) |
| `exp_tmo` | 564561 | 12.83 | 479331 (84.9%) | 0 (0.0%) | 41853 (7.4%) | 31038 (5.5%) | 6156 (1.1%) | 0 (0.0%) | 6183 (1.1%) |

### 2.5 `best_fixed(train)` vs `best_fixed(hindsight)` Cut Distribution Across (Fold, Trace, RTT) Runs

| Split Cut | Selected by `best_fixed(train)` | Selected by `best_fixed(hindsight)` |
|---|---:|---:|
| `input` | 1245 (100.0%) | 1191 (95.7%) |
| `features0_2` | 0 (0.0%) | 0 (0.0%) |
| `features2_4` | 0 (0.0%) | 54 (4.3%) |
| `features4_7` | 0 (0.0%) | 0 (0.0%) |
| `features7_13` | 0 (0.0%) | 0 (0.0%) |
| `features13_17` | 0 (0.0%) | 0 (0.0%) |
| `all_local` | 0 (0.0%) | 0 (0.0%) |

