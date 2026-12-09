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
| Switch cost | `20 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nchw`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 210.28 | +22.62% | 169.1 | 416.0 | 1018.8 | 0.98% | 0.00% | 23.17 | 0 | 100.0% | 14.17 |
| `best_fixed(train)` | 271.74 | -0.00% | 165.4 | 566.8 | 3566.1 | 2.74% | 1.90% | 0.00 | 0 | 45.2% | 0.32 |
| `best_fixed(hindsight)` | 267.63 | +1.51% | 171.0 | 472.5 | 3566.1 | 2.48% | 1.73% | 0.00 | 0 | 44.7% | 0.32 |
| `exp_lat` | 263.37 | +3.08% | 175.1 | 533.1 | 1528.8 | 3.96% | 0.90% | 26.57 | 15136 | 56.2% | 8.85 |
| `exp_lat_cvar` | 282.43 | -3.93% | 185.4 | 1038.8 | 1111.1 | 5.76% | 0.77% | 32.50 | 26433 | 48.6% | 8.72 |
| `exp_tmo` | 254.85 | +6.22% | 169.7 | 494.9 | 3566.0 | 3.43% | 1.05% | 17.55 | 11055 | 53.1% | 0.71 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 207.5 / 1038.8 / 1.03% | 212.5 / 1018.8 / 0.94% |
| `best_fixed(train)` | 268.2 / 3566.1 / 2.69% | 274.6 / 3566.1 / 2.78% |
| `best_fixed(hindsight)` | 263.4 / 3566.1 / 2.39% | 271.1 / 3566.1 / 2.55% |
| `exp_lat` | 260.0 / 1753.1 / 3.86% | 266.1 / 1405.5 / 4.03% |
| `exp_lat_cvar` | 277.7 / 1093.4 / 5.55% | 286.2 / 1122.8 / 5.93% |
| `exp_tmo` | 251.9 / 3566.0 / 3.39% | 257.3 / 3566.0 / 3.47% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 201.1 | 247.8 | 246.0 (+0.70%) | 264.0 (-6.54%) | 237.3 (+4.24%) |
| `car` | 201.4 | 252.0 | 248.4 (+1.43%) | 262.8 (-4.30%) | 236.8 (+6.01%) |
| `foot` | 213.1 | 274.8 | 267.5 (+2.65%) | 288.9 (-5.13%) | 258.5 (+5.92%) |
| `train` | 222.5 | 305.3 | 289.4 (+5.20%) | 303.8 (+0.48%) | 279.1 (+8.56%) |
| `tram` | 217.0 | 288.9 | 273.1 (+5.48%) | 299.4 (-3.64%) | 269.8 (+6.63%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`tram`** — mean `273.1 ms` (**`+5.48%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`train`** — mean `303.8 ms` (**`+0.48%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `279.1 ms` (**`+8.56%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 23.17 | 81483 (14.4%) | 0 (0.0%) | 407073 (72.1%) | 58764 (10.4%) | 6332 (1.1%) | 0 (0.0%) | 10909 (1.9%) |
| `best_fixed(train)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 484918 (85.9%) | 79643 (14.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 26.57 | 19425 (3.4%) | 0 (0.0%) | 367963 (65.2%) | 115522 (20.5%) | 46477 (8.2%) | 0 (0.0%) | 15174 (2.7%) |
| `exp_lat_cvar` | 564561 | 32.50 | 3273 (0.6%) | 0 (0.0%) | 335337 (59.4%) | 124323 (22.0%) | 75150 (13.3%) | 0 (0.0%) | 26478 (4.7%) |
| `exp_tmo` | 564561 | 17.55 | 11394 (2.0%) | 0 (0.0%) | 442684 (78.4%) | 88337 (15.7%) | 11055 (2.0%) | 0 (0.0%) | 11091 (2.0%) |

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

