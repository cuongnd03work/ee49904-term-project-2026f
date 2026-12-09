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
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_tmo:0.0, exp_tmo:0.05, exp_tmo:0.10, exp_tmo:0.15, exp_tmo:0.20` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nchw`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 205.65 | +24.32% | 165.4 | 409.9 | 1018.8 | 0.00% | 0.00% | 23.17 | 0 | 100.0% | 13.79 |
| `best_fixed(train)` | 271.74 | -0.00% | 165.4 | 566.8 | 3566.1 | 2.74% | 1.90% | 0.00 | 0 | 45.2% | 0.29 |
| `best_fixed(hindsight)` | 267.63 | +1.51% | 171.0 | 472.5 | 3566.1 | 2.48% | 1.73% | 0.00 | 0 | 44.7% | 0.29 |
| `exp_tmo:0.0` | 250.29 | +7.90% | 167.9 | 497.1 | 3566.0 | 1.43% | 1.01% | 17.21 | 11901 | 54.2% | 0.70 |
| `exp_tmo:0.05` | 250.88 | +7.68% | 168.4 | 492.8 | 3566.0 | 1.41% | 1.01% | 18.09 | 11901 | 53.3% | 0.69 |
| `exp_tmo:0.10` | 257.42 | +5.27% | 174.8 | 526.1 | 2485.2 | 1.36% | 0.97% | 26.24 | 14511 | 52.0% | 0.71 |
| `exp_tmo:0.15` | 259.29 | +4.58% | 175.7 | 670.2 | 1347.4 | 1.18% | 0.83% | 27.75 | 19526 | 51.5% | 0.70 |
| `exp_tmo:0.20` | 263.82 | +2.92% | 178.1 | 1018.8 | 1180.2 | 1.13% | 0.79% | 30.92 | 23324 | 51.7% | 0.69 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 202.8 / 1018.8 / 0.00% | 208.0 / 1018.8 / 0.00% |
| `best_fixed(train)` | 268.2 / 3566.1 / 2.69% | 274.6 / 3566.1 / 2.78% |
| `best_fixed(hindsight)` | 263.4 / 3566.1 / 2.39% | 271.1 / 3566.1 / 2.55% |
| `exp_tmo:0.0` | 247.6 / 3566.0 / 1.41% | 252.5 / 2711.9 / 1.44% |
| `exp_tmo:0.05` | 248.2 / 3566.0 / 1.39% | 253.0 / 2669.3 / 1.43% |
| `exp_tmo:0.10` | 253.8 / 2498.7 / 1.32% | 260.4 / 2485.2 / 1.39% |
| `exp_tmo:0.15` | 256.5 / 1366.6 / 1.18% | 261.6 / 1335.9 / 1.19% |
| `exp_tmo:0.20` | 260.0 / 1176.2 / 1.11% | 266.9 / 1188.8 / 1.14% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_tmo:0.0` (gain) | `exp_tmo:0.05` (gain) | `exp_tmo:0.10` (gain) | `exp_tmo:0.15` (gain) | `exp_tmo:0.20` (gain) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bus` | 196.6 | 247.8 | 232.7 (+6.06%) | 233.6 (+5.72%) | 243.9 (+1.57%) | 246.0 (+0.73%) | 250.7 (-1.17%) |
| `car` | 196.9 | 252.0 | 233.6 (+7.30%) | 233.8 (+7.22%) | 238.8 (+5.23%) | 241.6 (+4.13%) | 247.4 (+1.83%) |
| `foot` | 208.4 | 274.8 | 254.8 (+7.29%) | 255.3 (+7.12%) | 261.9 (+4.69%) | 263.1 (+4.27%) | 267.3 (+2.72%) |
| `train` | 217.9 | 305.3 | 275.1 (+9.89%) | 275.4 (+9.77%) | 278.5 (+8.77%) | 282.0 (+7.61%) | 284.3 (+6.88%) |
| `tram` | 212.2 | 288.9 | 262.6 (+9.12%) | 263.6 (+8.77%) | 270.0 (+6.54%) | 270.2 (+6.48%) | 275.4 (+4.69%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_tmo:0.0`: mode **`train`** — mean `275.1 ms` (**`+9.89%`** vs `best_fixed(train)`).
- `exp_tmo:0.05`: mode **`train`** — mean `275.4 ms` (**`+9.77%`** vs `best_fixed(train)`).
- `exp_tmo:0.10`: mode **`train`** — mean `278.5 ms` (**`+8.77%`** vs `best_fixed(train)`).
- `exp_tmo:0.15`: mode **`train`** — mean `282.0 ms` (**`+7.61%`** vs `best_fixed(train)`).
- `exp_tmo:0.20`: mode **`train`** — mean `284.3 ms` (**`+6.88%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 23.17 | 81483 (14.4%) | 0 (0.0%) | 407073 (72.1%) | 58764 (10.4%) | 6332 (1.1%) | 0 (0.0%) | 10909 (1.9%) |
| `best_fixed(train)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 484918 (85.9%) | 79643 (14.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_tmo:0.0` | 564561 | 17.21 | 18234 (3.2%) | 0 (0.0%) | 451416 (80.0%) | 71070 (12.6%) | 11901 (2.1%) | 0 (0.0%) | 11940 (2.1%) |
| `exp_tmo:0.05` | 564561 | 18.09 | 12171 (2.2%) | 0 (0.0%) | 440470 (78.0%) | 88079 (15.6%) | 11901 (2.1%) | 0 (0.0%) | 11940 (2.1%) |
| `exp_tmo:0.10` | 564561 | 26.24 | 4344 (0.8%) | 0 (0.0%) | 410395 (72.7%) | 119553 (21.2%) | 15720 (2.8%) | 0 (0.0%) | 14549 (2.6%) |
| `exp_tmo:0.15` | 564561 | 27.75 | 192 (0.0%) | 0 (0.0%) | 403817 (71.5%) | 119613 (21.2%) | 21371 (3.8%) | 0 (0.0%) | 19568 (3.5%) |
| `exp_tmo:0.20` | 564561 | 30.92 | 144 (0.0%) | 0 (0.0%) | 391603 (69.4%) | 125965 (22.3%) | 23477 (4.2%) | 0 (0.0%) | 23372 (4.1%) |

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

