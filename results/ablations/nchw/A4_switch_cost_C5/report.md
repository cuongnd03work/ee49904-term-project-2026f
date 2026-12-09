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
| Switch cost | `5 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nchw`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 206.81 | +23.90% | 166.2 | 410.7 | 1018.8 | 0.98% | 0.00% | 23.17 | 0 | 100.0% | 14.05 |
| `best_fixed(train)` | 271.74 | -0.00% | 165.4 | 566.8 | 3566.1 | 2.74% | 1.90% | 0.00 | 0 | 45.2% | 0.29 |
| `best_fixed(hindsight)` | 267.63 | +1.51% | 171.0 | 472.5 | 3566.1 | 2.48% | 1.73% | 0.00 | 0 | 44.7% | 0.30 |
| `exp_lat` | 259.39 | +4.55% | 172.7 | 524.8 | 1517.8 | 3.95% | 0.90% | 26.57 | 15136 | 56.2% | 8.62 |
| `exp_lat_cvar` | 277.25 | -2.03% | 182.0 | 1023.8 | 1107.8 | 5.66% | 0.77% | 33.02 | 25848 | 48.5% | 8.67 |
| `exp_tmo` | 251.78 | +7.35% | 168.7 | 494.8 | 3566.0 | 3.53% | 1.01% | 18.09 | 11901 | 53.3% | 0.72 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 203.9 / 1023.8 / 1.03% | 209.1 / 1018.8 / 0.93% |
| `best_fixed(train)` | 268.2 / 3566.1 / 2.69% | 274.6 / 3566.1 / 2.78% |
| `best_fixed(hindsight)` | 263.4 / 3566.1 / 2.39% | 271.1 / 3566.1 / 2.55% |
| `exp_lat` | 256.2 / 1746.0 / 3.86% | 262.0 / 1400.2 / 4.03% |
| `exp_lat_cvar` | 272.6 / 1072.6 / 5.44% | 281.0 / 1126.1 / 5.83% |
| `exp_tmo` | 249.1 / 3566.0 / 3.50% | 254.0 / 2674.3 / 3.55% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 197.7 | 247.8 | 242.2 (+2.24%) | 259.3 (-4.65%) | 234.5 (+5.35%) |
| `car` | 198.0 | 252.0 | 244.4 (+2.99%) | 258.4 (-2.53%) | 234.5 (+6.92%) |
| `foot` | 209.6 | 274.8 | 263.3 (+4.19%) | 284.0 (-3.35%) | 256.1 (+6.82%) |
| `train` | 219.1 | 305.3 | 285.1 (+6.60%) | 298.7 (+2.14%) | 276.4 (+9.47%) |
| `tram` | 213.4 | 288.9 | 269.4 (+6.77%) | 292.6 (-1.27%) | 264.7 (+8.39%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`tram`** — mean `269.4 ms` (**`+6.77%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`train`** — mean `298.7 ms` (**`+2.14%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `276.4 ms` (**`+9.47%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 23.17 | 81483 (14.4%) | 0 (0.0%) | 407073 (72.1%) | 58764 (10.4%) | 6332 (1.1%) | 0 (0.0%) | 10909 (1.9%) |
| `best_fixed(train)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 484918 (85.9%) | 79643 (14.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 26.57 | 19425 (3.4%) | 0 (0.0%) | 367963 (65.2%) | 115522 (20.5%) | 46477 (8.2%) | 0 (0.0%) | 15174 (2.7%) |
| `exp_lat_cvar` | 564561 | 33.02 | 3273 (0.6%) | 0 (0.0%) | 334881 (59.3%) | 123861 (21.9%) | 76653 (13.6%) | 0 (0.0%) | 25893 (4.6%) |
| `exp_tmo` | 564561 | 18.09 | 12171 (2.2%) | 0 (0.0%) | 440470 (78.0%) | 88079 (15.6%) | 11901 (2.1%) | 0 (0.0%) | 11940 (2.1%) |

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

