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
| Switch cost | `10 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nchw`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 207.96 | +23.47% | 167.2 | 412.5 | 1018.8 | 0.98% | 0.00% | 23.17 | 0 | 100.0% | 14.04 |
| `best_fixed(train)` | 271.74 | -0.00% | 165.4 | 566.8 | 3566.1 | 2.74% | 1.90% | 0.00 | 0 | 45.2% | 0.30 |
| `best_fixed(hindsight)` | 267.63 | +1.51% | 171.0 | 472.5 | 3566.1 | 2.48% | 1.73% | 0.00 | 0 | 44.7% | 0.30 |
| `exp_lat` | 260.71 | +4.06% | 173.4 | 527.1 | 1522.8 | 3.95% | 0.90% | 26.57 | 15136 | 56.2% | 8.68 |
| `exp_lat_cvar` | 278.90 | -2.63% | 183.3 | 1028.8 | 1111.1 | 5.66% | 0.77% | 33.02 | 25848 | 48.5% | 8.63 |
| `exp_tmo` | 252.68 | +7.01% | 169.1 | 496.7 | 3566.0 | 3.53% | 1.01% | 18.09 | 11901 | 53.3% | 0.75 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 205.1 / 1028.8 / 1.03% | 210.3 / 1018.8 / 0.93% |
| `best_fixed(train)` | 268.2 / 3566.1 / 2.69% | 274.6 / 3566.1 / 2.78% |
| `best_fixed(hindsight)` | 263.4 / 3566.1 / 2.39% | 271.1 / 3566.1 / 2.55% |
| `exp_lat` | 257.4 / 1751.0 / 3.86% | 263.4 / 1400.2 / 4.03% |
| `exp_lat_cvar` | 274.2 / 1076.5 / 5.44% | 282.7 / 1126.1 / 5.83% |
| `exp_tmo` | 250.0 / 3566.0 / 3.50% | 254.9 / 2679.3 / 3.55% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 198.8 | 247.8 | 243.5 (+1.73%) | 260.8 (-5.24%) | 235.4 (+4.98%) |
| `car` | 199.1 | 252.0 | 245.8 (+2.47%) | 259.8 (-3.12%) | 235.3 (+6.62%) |
| `foot` | 210.8 | 274.8 | 264.7 (+3.68%) | 285.6 (-3.94%) | 256.9 (+6.52%) |
| `train` | 220.2 | 305.3 | 286.5 (+6.14%) | 300.4 (+1.59%) | 277.3 (+9.17%) |
| `tram` | 214.6 | 288.9 | 270.6 (+6.34%) | 294.6 (-1.96%) | 265.8 (+8.01%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`tram`** — mean `270.6 ms` (**`+6.34%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`train`** — mean `300.4 ms` (**`+1.59%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `277.3 ms` (**`+9.17%`** vs `best_fixed(train)`).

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

