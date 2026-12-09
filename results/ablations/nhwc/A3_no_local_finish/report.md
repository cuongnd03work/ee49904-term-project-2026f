# Adaptive Split Inference — Evaluation Report

## 1. Experiment Configuration

| Parameter | Value |
|---|---|
| Layout | `nhwc` |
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

## 2. Results — `mobilenet_v3_large` (`nhwc`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 295.87 | +24.31% | 200.1 | 755.2 | 2248.6 | 0.00% | 0.00% | 9.72 | 0 | 100.0% | 13.61 |
| `best_fixed(train)` | 390.88 | -0.00% | 200.1 | 1006.7 | 5621.7 | 2.44% | 1.82% | 0.00 | 0 | 36.6% | 0.30 |
| `best_fixed(hindsight)` | 389.59 | +0.33% | 201.0 | 966.1 | 5621.7 | 2.39% | 1.76% | 0.00 | 0 | 36.5% | 0.30 |
| `exp_lat` | 398.77 | -2.02% | 207.4 | 807.7 | 6143.2 | 1.63% | 1.30% | 19.44 | 3531 | 45.1% | 8.19 |
| `exp_lat_cvar` | 463.15 | -18.49% | 219.7 | 1502.7 | 2248.6 | 0.97% | 0.77% | 28.70 | 18099 | 39.3% | 8.33 |
| `exp_tmo` | 378.69 | +3.12% | 202.8 | 798.5 | 5882.2 | 1.97% | 1.53% | 10.50 | 348 | 46.0% | 0.68 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 290.3 / 2248.6 / 0.00% | 300.4 / 2248.6 / 0.00% |
| `best_fixed(train)` | 383.6 / 5621.7 / 2.44% | 396.8 / 5621.7 / 2.45% |
| `best_fixed(hindsight)` | 381.9 / 5621.7 / 2.37% | 395.8 / 5621.7 / 2.40% |
| `exp_lat` | 394.4 / 6143.2 / 1.67% | 402.3 / 6143.2 / 1.60% |
| `exp_lat_cvar` | 453.9 / 2319.9 / 1.00% | 470.6 / 2248.6 / 0.95% |
| `exp_tmo` | 372.4 / 5882.2 / 1.98% | 383.8 / 5882.2 / 1.97% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 276.4 | 349.3 | 374.7 (-7.26%) | 428.3 (-22.61%) | 345.1 (+1.21%) |
| `car` | 276.7 | 356.2 | 370.3 (-3.97%) | 427.7 (-20.07%) | 347.4 (+2.46%) |
| `foot` | 301.2 | 397.8 | 401.0 (-0.80%) | 478.7 (-20.33%) | 383.7 (+3.56%) |
| `train` | 322.5 | 447.4 | 445.5 (+0.44%) | 521.0 (-16.44%) | 429.8 (+3.95%) |
| `tram` | 310.4 | 420.7 | 415.1 (+1.34%) | 476.3 (-13.21%) | 402.4 (+4.36%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`tram`** — mean `415.1 ms` (**`+1.34%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`tram`** — mean `476.3 ms` (**`-13.21%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`tram`** — mean `402.4 ms` (**`+4.36%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 9.72 | 505887 (89.6%) | 0 (0.0%) | 27630 (4.9%) | 21597 (3.8%) | 0 (0.0%) | 0 (0.0%) | 9447 (1.7%) |
| `best_fixed(train)` | 564561 | 0.00 | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 546795 (96.8%) | 0 (0.0%) | 17766 (3.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 19.44 | 414939 (73.5%) | 0 (0.0%) | 60963 (10.8%) | 81579 (14.4%) | 3531 (0.6%) | 0 (0.0%) | 3549 (0.6%) |
| `exp_lat_cvar` | 564561 | 28.70 | 349542 (61.9%) | 0 (0.0%) | 43635 (7.7%) | 135144 (23.9%) | 18099 (3.2%) | 0 (0.0%) | 18141 (3.2%) |
| `exp_tmo` | 564561 | 10.50 | 485979 (86.1%) | 0 (0.0%) | 50304 (8.9%) | 27582 (4.9%) | 348 (0.1%) | 0 (0.0%) | 348 (0.1%) |

### 2.5 `best_fixed(train)` vs `best_fixed(hindsight)` Cut Distribution Across (Fold, Trace, RTT) Runs

| Split Cut | Selected by `best_fixed(train)` | Selected by `best_fixed(hindsight)` |
|---|---:|---:|
| `input` | 1245 (100.0%) | 1218 (97.8%) |
| `features0_2` | 0 (0.0%) | 0 (0.0%) |
| `features2_4` | 0 (0.0%) | 27 (2.2%) |
| `features4_7` | 0 (0.0%) | 0 (0.0%) |
| `features7_13` | 0 (0.0%) | 0 (0.0%) |
| `features13_17` | 0 (0.0%) | 0 (0.0%) |
| `all_local` | 0 (0.0%) | 0 (0.0%) |

