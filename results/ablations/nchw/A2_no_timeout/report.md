# Adaptive Split Inference — Evaluation Report

## 1. Experiment Configuration

| Parameter | Value |
|---|---|
| Layout | `nchw` |
| Models | `mobilenet_v3_large` |
| Scenario (`ds / ts`) | `25x / 40x` |
| RTTs (ms) | `[5.0, 20.0, 50.0]` (reads per-step `rtt_ms` from CSV when present) |
| Row 0 dropped (`no_row0`) | `True` |
| Timeout / Local finish | `timeout=False`, `local_finish=False` (`max(250 ms, 2.5 x T_local)`) |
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
| `oracle` | 205.65 | +49.73% | 165.4 | 409.9 | 1018.8 | 0.00% | 0.00% | 23.17 | 0 | 100.0% | 13.94 |
| `best_fixed(train)` | 409.07 | -0.00% | 244.9 | 409.9 | 10354.3 | 2.01% | 0.00% | 0.00 | 0 | 18.8% | 0.30 |
| `best_fixed(hindsight)` | 375.45 | +8.22% | 231.5 | 437.9 | 7459.4 | 2.02% | 0.00% | 0.00 | 0 | 28.6% | 0.30 |
| `exp_lat` | 298.79 | +26.96% | 172.5 | 1018.8 | 1142.1 | 1.09% | 0.00% | 26.65 | 16110 | 56.0% | 8.52 |
| `exp_lat_cvar` | 307.69 | +24.78% | 180.7 | 1018.8 | 1018.8 | 0.98% | 0.00% | 32.41 | 24312 | 48.5% | 8.57 |
| `exp_tmo` | 327.19 | +20.02% | 194.0 | 1018.8 | 1018.8 | 0.98% | 0.00% | 35.10 | 23383 | 42.6% | 0.71 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 202.8 / 1018.8 / 0.00% | 208.0 / 1018.8 / 0.00% |
| `best_fixed(train)` | 408.1 / 10354.3 / 2.02% | 409.9 / 10354.3 / 2.01% |
| `best_fixed(hindsight)` | 371.3 / 7459.4 / 2.04% | 378.8 / 7459.4 / 2.01% |
| `exp_lat` | 297.1 / 1143.9 / 1.09% | 300.2 / 1135.2 / 1.09% |
| `exp_lat_cvar` | 304.0 / 1018.8 / 0.97% | 310.7 / 1018.8 / 0.99% |
| `exp_tmo` | 323.0 / 1018.8 / 0.99% | 330.5 / 1018.8 / 0.98% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 196.6 | 370.9 | 276.8 (+25.37%) | 283.5 (+23.56%) | 303.2 (+18.25%) |
| `car` | 196.9 | 378.2 | 276.5 (+26.87%) | 284.9 (+24.67%) | 303.3 (+19.79%) |
| `foot` | 208.4 | 411.1 | 306.3 (+25.49%) | 317.5 (+22.78%) | 337.7 (+17.86%) |
| `train` | 217.9 | 471.1 | 327.4 (+30.50%) | 337.5 (+28.36%) | 358.2 (+23.97%) |
| `tram` | 212.2 | 431.8 | 315.5 (+26.93%) | 324.3 (+24.90%) | 342.9 (+20.59%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`train`** — mean `327.4 ms` (**`+30.50%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`train`** — mean `337.5 ms` (**`+28.36%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `358.2 ms` (**`+23.97%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 23.17 | 81483 (14.4%) | 0 (0.0%) | 407073 (72.1%) | 58764 (10.4%) | 6332 (1.1%) | 0 (0.0%) | 10909 (1.9%) |
| `best_fixed(train)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 213783 (37.9%) | 229689 (40.7%) | 121089 (21.4%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 26.65 | 21453 (3.8%) | 0 (0.0%) | 360531 (63.9%) | 115839 (20.5%) | 42411 (7.5%) | 0 (0.0%) | 24327 (4.3%) |
| `exp_lat_cvar` | 564561 | 32.41 | 4539 (0.8%) | 0 (0.0%) | 335142 (59.4%) | 119271 (21.1%) | 73596 (13.0%) | 0 (0.0%) | 32013 (5.7%) |
| `exp_tmo` | 564561 | 35.10 | 11877 (2.1%) | 0 (0.0%) | 302702 (53.6%) | 21377 (3.8%) | 197726 (35.0%) | 0 (0.0%) | 30879 (5.5%) |

### 2.5 `best_fixed(train)` vs `best_fixed(hindsight)` Cut Distribution Across (Fold, Trace, RTT) Runs

| Split Cut | Selected by `best_fixed(train)` | Selected by `best_fixed(hindsight)` |
|---|---:|---:|
| `input` | 0 (0.0%) | 0 (0.0%) |
| `features0_2` | 0 (0.0%) | 0 (0.0%) |
| `features2_4` | 0 (0.0%) | 534 (42.9%) |
| `features4_7` | 1245 (100.0%) | 486 (39.0%) |
| `features7_13` | 0 (0.0%) | 225 (18.1%) |
| `features13_17` | 0 (0.0%) | 0 (0.0%) |
| `all_local` | 0 (0.0%) | 0 (0.0%) |

