# Adaptive Split Inference — Evaluation Report

## 1. Experiment Configuration

| Parameter | Value |
|---|---|
| Layout | `nchw` |
| Models | `mobilenet_v3_large` |
| Scenario (`ds / ts`) | `25x / 40x` |
| RTTs (ms) | `[5.0, 20.0, 50.0]` (reads per-step `rtt_ms` from CSV when present) |
| Row 0 dropped (`no_row0`) | `True` |
| Timeout / Local finish | `timeout=True`, `local_finish=False` (`max(250 ms, 2.5 x T_local)`) |
| Switch cost | `0 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nchw`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 205.65 | +18.83% | 165.4 | 409.9 | 1018.8 | 0.00% | 0.00% | 23.17 | 0 | 100.0% | 13.41 |
| `best_fixed(train)` | 253.37 | -0.00% | 165.4 | 566.8 | 2597.5 | 2.74% | 1.90% | 0.00 | 0 | 45.2% | 0.29 |
| `best_fixed(hindsight)` | 250.89 | +0.98% | 169.2 | 481.1 | 2597.5 | 2.56% | 1.78% | 0.00 | 0 | 45.3% | 0.29 |
| `exp_lat` | 251.12 | +0.89% | 172.0 | 523.2 | 1515.6 | 1.26% | 0.90% | 26.57 | 15136 | 56.2% | 8.36 |
| `exp_lat_cvar` | 269.73 | -6.46% | 181.0 | 1018.8 | 1106.9 | 1.07% | 0.77% | 33.24 | 25848 | 48.8% | 8.25 |
| `exp_tmo` | 242.87 | +4.14% | 168.0 | 468.1 | 2723.3 | 1.69% | 1.25% | 15.36 | 7776 | 52.9% | 0.68 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 202.8 / 1018.8 / 0.00% | 208.0 / 1018.8 / 0.00% |
| `best_fixed(train)` | 249.6 / 2597.5 / 2.69% | 256.4 / 2597.5 / 2.78% |
| `best_fixed(hindsight)` | 246.7 / 2597.5 / 2.48% | 254.3 / 2597.5 / 2.63% |
| `exp_lat` | 247.8 / 1741.0 / 1.27% | 253.8 / 1399.0 / 1.26% |
| `exp_lat_cvar` | 265.2 / 1067.6 / 1.04% | 273.4 / 1126.1 / 1.09% |
| `exp_tmo` | 240.6 / 2723.3 / 1.67% | 244.7 / 2723.3 / 1.71% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 196.6 | 233.8 | 235.5 (-0.71%) | 253.2 (-8.29%) | 226.9 (+2.93%) |
| `car` | 196.9 | 236.9 | 237.4 (-0.19%) | 252.0 (-6.36%) | 227.8 (+3.88%) |
| `foot` | 208.4 | 257.0 | 255.5 (+0.61%) | 276.3 (-7.50%) | 245.1 (+4.66%) |
| `train` | 217.9 | 279.6 | 273.2 (+2.32%) | 289.0 (-3.33%) | 266.8 (+4.61%) |
| `tram` | 212.2 | 267.4 | 260.7 (+2.51%) | 284.2 (-6.30%) | 254.8 (+4.69%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`tram`** — mean `260.7 ms` (**`+2.51%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`train`** — mean `289.0 ms` (**`-3.33%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`tram`** — mean `254.8 ms` (**`+4.69%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 23.17 | 81483 (14.4%) | 0 (0.0%) | 407073 (72.1%) | 58764 (10.4%) | 6332 (1.1%) | 0 (0.0%) | 10909 (1.9%) |
| `best_fixed(train)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 507840 (90.0%) | 56721 (10.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 26.57 | 19425 (3.4%) | 0 (0.0%) | 367963 (65.2%) | 115522 (20.5%) | 46477 (8.2%) | 0 (0.0%) | 15174 (2.7%) |
| `exp_lat_cvar` | 564561 | 33.24 | 4566 (0.8%) | 0 (0.0%) | 333588 (59.1%) | 123861 (21.9%) | 76653 (13.6%) | 0 (0.0%) | 25893 (4.6%) |
| `exp_tmo` | 564561 | 15.36 | 12081 (2.1%) | 0 (0.0%) | 449189 (79.6%) | 87706 (15.5%) | 7776 (1.4%) | 0 (0.0%) | 7809 (1.4%) |

### 2.5 `best_fixed(train)` vs `best_fixed(hindsight)` Cut Distribution Across (Fold, Trace, RTT) Runs

| Split Cut | Selected by `best_fixed(train)` | Selected by `best_fixed(hindsight)` |
|---|---:|---:|
| `input` | 0 (0.0%) | 0 (0.0%) |
| `features0_2` | 0 (0.0%) | 0 (0.0%) |
| `features2_4` | 1245 (100.0%) | 1152 (92.5%) |
| `features4_7` | 0 (0.0%) | 93 (7.5%) |
| `features7_13` | 0 (0.0%) | 0 (0.0%) |
| `features13_17` | 0 (0.0%) | 0 (0.0%) |
| `all_local` | 0 (0.0%) | 0 (0.0%) |

