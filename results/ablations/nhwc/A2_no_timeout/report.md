# Adaptive Split Inference — Evaluation Report

## 1. Experiment Configuration

| Parameter | Value |
|---|---|
| Layout | `nhwc` |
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

## 2. Results — `mobilenet_v3_large` (`nhwc`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 295.87 | +62.85% | 200.1 | 755.2 | 2248.6 | 0.00% | 0.00% | 9.72 | 0 | 100.0% | 13.48 |
| `best_fixed(train)` | 796.36 | -0.00% | 567.6 | 762.6 | 10715.8 | 1.83% | 0.00% | 0.00 | 0 | 25.8% | 0.30 |
| `best_fixed(hindsight)` | 603.33 | +24.24% | 375.0 | 767.8 | 10700.8 | 1.80% | 0.00% | 0.00 | 0 | 29.4% | 0.31 |
| `exp_lat` | 462.50 | +41.92% | 208.0 | 1378.4 | 2949.8 | 1.12% | 0.00% | 23.57 | 13077 | 45.2% | 8.61 |
| `exp_lat_cvar` | 490.81 | +38.37% | 218.6 | 1514.7 | 2248.6 | 0.97% | 0.00% | 28.37 | 18489 | 39.1% | 8.53 |
| `exp_tmo` | 507.22 | +36.31% | 241.0 | 1400.8 | 2248.6 | 0.99% | 0.00% | 30.52 | 14903 | 38.7% | 0.71 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 290.3 / 2248.6 / 0.00% | 300.4 / 2248.6 / 0.00% |
| `best_fixed(train)` | 795.9 / 10715.8 / 1.85% | 796.7 / 10715.8 / 1.82% |
| `best_fixed(hindsight)` | 592.8 / 10700.8 / 1.82% | 611.9 / 10700.8 / 1.78% |
| `exp_lat` | 463.4 / 3386.8 / 1.16% | 461.8 / 2585.0 / 1.09% |
| `exp_lat_cvar` | 486.1 / 2248.6 / 1.00% | 494.6 / 2248.6 / 0.95% |
| `exp_tmo` | 500.9 / 2401.0 / 1.03% | 512.3 / 2248.6 / 0.97% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 276.4 | 730.4 | 418.7 (+42.68%) | 447.7 (+38.70%) | 464.2 (+36.46%) |
| `car` | 276.7 | 745.4 | 417.6 (+43.98%) | 452.3 (+39.31%) | 470.7 (+36.86%) |
| `foot` | 301.2 | 788.3 | 474.1 (+39.86%) | 503.8 (+36.10%) | 519.5 (+34.10%) |
| `train` | 322.5 | 926.4 | 526.2 (+43.20%) | 551.4 (+40.48%) | 562.7 (+39.26%) |
| `tram` | 310.4 | 826.7 | 494.6 (+40.17%) | 516.8 (+37.48%) | 536.0 (+35.16%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`car`** — mean `417.6 ms` (**`+43.98%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`train`** — mean `551.4 ms` (**`+40.48%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `562.7 ms` (**`+39.26%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 9.72 | 505887 (89.6%) | 0 (0.0%) | 27630 (4.9%) | 21597 (3.8%) | 0 (0.0%) | 0 (0.0%) | 9447 (1.7%) |
| `best_fixed(train)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 213375 (37.8%) | 351186 (62.2%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 257877 (45.7%) | 0 (0.0%) | 89796 (15.9%) | 216888 (38.4%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 23.57 | 411462 (72.9%) | 0 (0.0%) | 58965 (10.4%) | 67728 (12.0%) | 13077 (2.3%) | 0 (0.0%) | 13329 (2.4%) |
| `exp_lat_cvar` | 564561 | 28.37 | 351717 (62.3%) | 0 (0.0%) | 40476 (7.2%) | 135345 (24.0%) | 18489 (3.3%) | 0 (0.0%) | 18534 (3.3%) |
| `exp_tmo` | 564561 | 30.52 | 324305 (57.4%) | 0 (0.0%) | 12799 (2.3%) | 197612 (35.0%) | 14903 (2.6%) | 0 (0.0%) | 14942 (2.6%) |

### 2.5 `best_fixed(train)` vs `best_fixed(hindsight)` Cut Distribution Across (Fold, Trace, RTT) Runs

| Split Cut | Selected by `best_fixed(train)` | Selected by `best_fixed(hindsight)` |
|---|---:|---:|
| `input` | 0 (0.0%) | 642 (51.6%) |
| `features0_2` | 0 (0.0%) | 0 (0.0%) |
| `features2_4` | 468 (37.6%) | 171 (13.7%) |
| `features4_7` | 777 (62.4%) | 432 (34.7%) |
| `features7_13` | 0 (0.0%) | 0 (0.0%) |
| `features13_17` | 0 (0.0%) | 0 (0.0%) |
| `all_local` | 0 (0.0%) | 0 (0.0%) |

