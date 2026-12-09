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
| Switch cost | `20 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nhwc`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 297.81 | +31.04% | 200.7 | 766.9 | 2248.6 | 0.88% | 0.00% | 9.72 | 0 | 100.0% | 13.92 |
| `best_fixed(train)` | 431.88 | -0.00% | 200.1 | 1006.7 | 7870.3 | 2.44% | 1.82% | 0.00 | 0 | 36.6% | 0.30 |
| `best_fixed(hindsight)` | 428.45 | +0.79% | 202.6 | 915.4 | 7870.3 | 2.36% | 1.75% | 0.00 | 0 | 36.8% | 0.30 |
| `exp_lat` | 424.67 | +1.67% | 209.0 | 826.5 | 7870.2 | 2.37% | 1.25% | 19.70 | 4425 | 45.3% | 8.47 |
| `exp_lat_cvar` | 480.77 | -11.32% | 221.7 | 1542.9 | 2268.6 | 4.30% | 0.77% | 28.02 | 18765 | 38.8% | 8.43 |
| `exp_tmo` | 411.66 | +4.68% | 203.6 | 939.6 | 7870.2 | 2.73% | 1.25% | 12.40 | 6156 | 46.7% | 0.71 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 292.1 / 2248.6 / 0.94% | 302.4 / 2248.6 / 0.83% |
| `best_fixed(train)` | 424.8 / 7870.3 / 2.44% | 437.6 / 7870.3 / 2.45% |
| `best_fixed(hindsight)` | 420.5 / 7870.3 / 2.34% | 434.8 / 7870.3 / 2.38% |
| `exp_lat` | 419.8 / 7870.2 / 2.41% | 428.6 / 7870.2 / 2.33% |
| `exp_lat_cvar` | 471.6 / 2268.6 / 4.20% | 488.2 / 2268.6 / 4.38% |
| `exp_tmo` | 407.6 / 7870.2 / 2.79% | 414.9 / 7870.2 / 2.67% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 278.2 | 380.5 | 393.4 (-3.39%) | 442.0 (-16.15%) | 369.3 (+2.96%) |
| `car` | 278.4 | 389.6 | 388.5 (+0.28%) | 442.2 (-13.50%) | 374.1 (+3.99%) |
| `foot` | 303.1 | 437.3 | 431.0 (+1.44%) | 497.9 (-13.87%) | 416.4 (+4.78%) |
| `train` | 324.8 | 504.9 | 480.1 (+4.91%) | 539.7 (-6.90%) | 472.4 (+6.44%) |
| `tram` | 312.6 | 468.8 | 445.7 (+4.93%) | 499.0 (-6.44%) | 444.3 (+5.24%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`tram`** — mean `445.7 ms` (**`+4.93%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`tram`** — mean `499.0 ms` (**`-6.44%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `472.4 ms` (**`+6.44%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 9.72 | 505887 (89.6%) | 0 (0.0%) | 27630 (4.9%) | 21597 (3.8%) | 0 (0.0%) | 0 (0.0%) | 9447 (1.7%) |
| `best_fixed(train)` | 564561 | 0.00 | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 530109 (93.9%) | 0 (0.0%) | 34452 (6.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 19.70 | 415893 (73.7%) | 0 (0.0%) | 59808 (10.6%) | 79989 (14.2%) | 4425 (0.8%) | 0 (0.0%) | 4446 (0.8%) |
| `exp_lat_cvar` | 564561 | 28.02 | 352818 (62.5%) | 0 (0.0%) | 39714 (7.0%) | 134451 (23.8%) | 18765 (3.3%) | 0 (0.0%) | 18813 (3.3%) |
| `exp_tmo` | 564561 | 12.40 | 481575 (85.3%) | 0 (0.0%) | 41673 (7.4%) | 28974 (5.1%) | 6156 (1.1%) | 0 (0.0%) | 6183 (1.1%) |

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

