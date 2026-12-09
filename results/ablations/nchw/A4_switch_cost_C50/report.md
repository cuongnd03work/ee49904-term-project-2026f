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
| Switch cost | `50 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nchw`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 217.21 | +20.07% | 175.6 | 426.7 | 1018.8 | 0.99% | 0.00% | 23.17 | 0 | 100.0% | 13.73 |
| `best_fixed(train)` | 271.74 | -0.00% | 165.4 | 566.8 | 3566.1 | 2.74% | 1.90% | 0.00 | 0 | 45.2% | 0.30 |
| `best_fixed(hindsight)` | 267.63 | +1.51% | 171.0 | 472.5 | 3566.1 | 2.48% | 1.73% | 0.00 | 0 | 44.7% | 0.30 |
| `exp_lat` | 271.32 | +0.16% | 180.4 | 553.3 | 1536.2 | 3.96% | 0.90% | 26.57 | 15136 | 56.2% | 8.43 |
| `exp_lat_cvar` | 292.28 | -7.56% | 194.2 | 1068.8 | 1124.1 | 5.84% | 0.76% | 31.98 | 26871 | 48.4% | 8.44 |
| `exp_tmo` | 260.81 | +4.02% | 171.4 | 496.7 | 3566.0 | 3.26% | 1.16% | 16.14 | 9336 | 52.4% | 0.69 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 214.5 / 1068.8 / 1.04% | 219.4 / 1018.8 / 0.95% |
| `best_fixed(train)` | 268.2 / 3566.1 / 2.69% | 274.6 / 3566.1 / 2.78% |
| `best_fixed(hindsight)` | 263.4 / 3566.1 / 2.39% | 271.1 / 3566.1 / 2.55% |
| `exp_lat` | 267.7 / 1753.1 / 3.87% | 274.3 / 1430.9 / 4.04% |
| `exp_lat_cvar` | 287.3 / 1124.1 / 5.66% | 296.3 / 1124.1 / 5.99% |
| `exp_tmo` | 258.1 / 3566.0 / 3.25% | 263.0 / 3566.0 / 3.26% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 207.8 | 247.8 | 253.7 (-2.38%) | 272.4 (-9.95%) | 242.7 (+2.04%) |
| `car` | 208.2 | 252.0 | 256.2 (-1.68%) | 271.5 (-7.74%) | 241.4 (+4.20%) |
| `foot` | 220.2 | 274.8 | 276.0 (-0.42%) | 298.7 (-8.69%) | 263.5 (+4.13%) |
| `train` | 229.5 | 305.3 | 297.9 (+2.40%) | 314.0 (-2.85%) | 289.1 (+5.29%) |
| `tram` | 224.2 | 288.9 | 280.5 (+2.90%) | 311.9 (-7.95%) | 275.5 (+4.64%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`tram`** — mean `280.5 ms` (**`+2.90%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`train`** — mean `314.0 ms` (**`-2.85%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `289.1 ms` (**`+5.29%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 23.17 | 81483 (14.4%) | 0 (0.0%) | 407073 (72.1%) | 58764 (10.4%) | 6332 (1.1%) | 0 (0.0%) | 10909 (1.9%) |
| `best_fixed(train)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 484918 (85.9%) | 79643 (14.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 26.57 | 19425 (3.4%) | 0 (0.0%) | 367963 (65.2%) | 115522 (20.5%) | 46477 (8.2%) | 0 (0.0%) | 15174 (2.7%) |
| `exp_lat_cvar` | 564561 | 31.98 | 2061 (0.4%) | 0 (0.0%) | 335376 (59.4%) | 126069 (22.3%) | 74142 (13.1%) | 0 (0.0%) | 26913 (4.8%) |
| `exp_tmo` | 564561 | 16.14 | 8832 (1.6%) | 0 (0.0%) | 446575 (79.1%) | 90449 (16.0%) | 9336 (1.6%) | 0 (0.0%) | 9369 (1.7%) |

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

