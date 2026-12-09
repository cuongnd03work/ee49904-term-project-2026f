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
| Switch cost | `10 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nhwc`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 296.84 | +31.27% | 200.4 | 761.3 | 2248.6 | 0.88% | 0.00% | 9.72 | 0 | 100.0% | 14.22 |
| `best_fixed(train)` | 431.88 | -0.00% | 200.1 | 1006.7 | 7870.3 | 2.44% | 1.82% | 0.00 | 0 | 36.6% | 0.32 |
| `best_fixed(hindsight)` | 428.45 | +0.79% | 202.6 | 915.4 | 7870.3 | 2.36% | 1.75% | 0.00 | 0 | 36.8% | 0.32 |
| `exp_lat` | 422.70 | +2.12% | 208.2 | 824.1 | 7870.2 | 2.36% | 1.25% | 19.70 | 4425 | 45.3% | 9.03 |
| `exp_lat_cvar` | 476.37 | -10.30% | 221.7 | 1512.6 | 2258.6 | 4.19% | 0.77% | 28.70 | 18099 | 39.3% | 8.86 |
| `exp_tmo` | 409.83 | +5.11% | 203.5 | 929.5 | 7870.2 | 2.71% | 1.24% | 12.62 | 6156 | 47.0% | 0.73 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 291.2 / 2248.6 / 0.94% | 301.4 / 2248.6 / 0.83% |
| `best_fixed(train)` | 424.8 / 7870.3 / 2.44% | 437.6 / 7870.3 / 2.45% |
| `best_fixed(hindsight)` | 420.5 / 7870.3 / 2.34% | 434.8 / 7870.3 / 2.38% |
| `exp_lat` | 417.8 / 7870.2 / 2.41% | 426.6 / 7870.2 / 2.33% |
| `exp_lat_cvar` | 467.4 / 2329.9 / 4.08% | 483.6 / 2258.6 / 4.28% |
| `exp_tmo` | 405.9 / 7870.2 / 2.78% | 413.0 / 7870.2 / 2.66% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 277.3 | 380.5 | 391.0 (-2.76%) | 439.5 (-15.51%) | 367.9 (+3.32%) |
| `car` | 277.6 | 389.6 | 386.6 (+0.76%) | 439.5 (-12.81%) | 372.9 (+4.29%) |
| `foot` | 302.2 | 437.3 | 429.3 (+1.83%) | 491.7 (-12.44%) | 415.2 (+5.06%) |
| `train` | 323.6 | 504.9 | 478.0 (+5.33%) | 536.5 (-6.26%) | 471.2 (+6.67%) |
| `tram` | 311.5 | 468.8 | 444.0 (+5.30%) | 491.6 (-4.85%) | 440.1 (+6.13%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`train`** — mean `478.0 ms` (**`+5.33%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`tram`** — mean `491.6 ms` (**`-4.85%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `471.2 ms` (**`+6.67%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 9.72 | 505887 (89.6%) | 0 (0.0%) | 27630 (4.9%) | 21597 (3.8%) | 0 (0.0%) | 0 (0.0%) | 9447 (1.7%) |
| `best_fixed(train)` | 564561 | 0.00 | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 530109 (93.9%) | 0 (0.0%) | 34452 (6.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 19.70 | 415893 (73.7%) | 0 (0.0%) | 59808 (10.6%) | 79989 (14.2%) | 4425 (0.8%) | 0 (0.0%) | 4446 (0.8%) |
| `exp_lat_cvar` | 564561 | 28.70 | 349542 (61.9%) | 0 (0.0%) | 43635 (7.7%) | 135144 (23.9%) | 18099 (3.2%) | 0 (0.0%) | 18141 (3.2%) |
| `exp_tmo` | 564561 | 12.62 | 480606 (85.1%) | 0 (0.0%) | 39924 (7.1%) | 31692 (5.6%) | 6156 (1.1%) | 0 (0.0%) | 6183 (1.1%) |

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

