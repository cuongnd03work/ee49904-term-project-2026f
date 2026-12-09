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
| Switch cost | `0 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_tmo:0.0, exp_tmo:0.05, exp_tmo:0.10, exp_tmo:0.15, exp_tmo:0.20` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `30c4d00` |

---

## 2. Results — `mobilenet_v3_large` (`nhwc`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 295.87 | +31.49% | 200.1 | 755.2 | 2248.6 | 0.00% | 0.00% | 9.72 | 0 | 100.0% | 13.78 |
| `best_fixed(train)` | 431.88 | -0.00% | 200.1 | 1006.7 | 7870.3 | 2.44% | 1.82% | 0.00 | 0 | 36.6% | 0.31 |
| `best_fixed(hindsight)` | 428.45 | +0.79% | 202.6 | 915.4 | 7870.3 | 2.36% | 1.75% | 0.00 | 0 | 36.8% | 0.31 |
| `exp_tmo:0.0` | 405.68 | +6.07% | 202.6 | 902.9 | 7870.2 | 1.66% | 1.26% | 11.21 | 5379 | 45.8% | 0.71 |
| `exp_tmo:0.05` | 408.44 | +5.43% | 203.1 | 925.9 | 7870.2 | 1.62% | 1.24% | 12.83 | 6156 | 47.3% | 0.69 |
| `exp_tmo:0.10` | 419.70 | +2.82% | 215.1 | 999.2 | 7870.2 | 1.51% | 1.17% | 22.46 | 7827 | 47.7% | 0.69 |
| `exp_tmo:0.15` | 434.62 | -0.63% | 217.9 | 1491.8 | 3013.3 | 1.14% | 0.85% | 27.89 | 16792 | 46.0% | 0.70 |
| `exp_tmo:0.20` | 463.59 | -7.34% | 226.7 | 2166.0 | 2319.9 | 1.01% | 0.75% | 34.03 | 22335 | 44.2% | 0.70 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 290.3 / 2248.6 / 0.00% | 300.4 / 2248.6 / 0.00% |
| `best_fixed(train)` | 424.8 / 7870.3 / 2.44% | 437.6 / 7870.3 / 2.45% |
| `best_fixed(hindsight)` | 420.5 / 7870.3 / 2.34% | 434.8 / 7870.3 / 2.38% |
| `exp_tmo:0.0` | 402.0 / 7870.2 / 1.70% | 408.6 / 7870.2 / 1.62% |
| `exp_tmo:0.05` | 404.6 / 7870.2 / 1.65% | 411.6 / 7870.2 / 1.59% |
| `exp_tmo:0.10` | 416.5 / 7870.2 / 1.57% | 422.3 / 7870.2 / 1.47% |
| `exp_tmo:0.15` | 428.2 / 3194.0 / 1.17% | 439.8 / 2842.9 / 1.11% |
| `exp_tmo:0.20` | 455.0 / 2319.9 / 1.01% | 470.5 / 2326.5 / 1.01% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_tmo:0.0` (gain) | `exp_tmo:0.05` (gain) | `exp_tmo:0.10` (gain) | `exp_tmo:0.15` (gain) | `exp_tmo:0.20` (gain) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bus` | 276.4 | 380.5 | 365.8 (+3.88%) | 366.5 (+3.68%) | 382.0 (-0.39%) | 398.6 (-4.74%) | 442.3 (-16.23%) |
| `car` | 276.7 | 389.6 | 367.6 (+5.64%) | 371.7 (+4.59%) | 376.6 (+3.35%) | 390.9 (-0.33%) | 420.4 (-7.91%) |
| `foot` | 301.2 | 437.3 | 411.5 (+5.90%) | 413.3 (+5.49%) | 425.8 (+2.64%) | 450.9 (-3.11%) | 466.1 (-6.58%) |
| `train` | 322.5 | 504.9 | 464.2 (+8.06%) | 470.0 (+6.90%) | 484.3 (+4.08%) | 489.8 (+2.99%) | 514.2 (-1.85%) |
| `tram` | 310.4 | 468.8 | 436.5 (+6.89%) | 438.8 (+6.41%) | 448.0 (+4.44%) | 458.8 (+2.14%) | 488.0 (-4.08%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_tmo:0.0`: mode **`train`** — mean `464.2 ms` (**`+8.06%`** vs `best_fixed(train)`).
- `exp_tmo:0.05`: mode **`train`** — mean `470.0 ms` (**`+6.90%`** vs `best_fixed(train)`).
- `exp_tmo:0.10`: mode **`tram`** — mean `448.0 ms` (**`+4.44%`** vs `best_fixed(train)`).
- `exp_tmo:0.15`: mode **`train`** — mean `489.8 ms` (**`+2.99%`** vs `best_fixed(train)`).
- `exp_tmo:0.20`: mode **`train`** — mean `514.2 ms` (**`-1.85%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 9.72 | 505887 (89.6%) | 0 (0.0%) | 27630 (4.9%) | 21597 (3.8%) | 0 (0.0%) | 0 (0.0%) | 9447 (1.7%) |
| `best_fixed(train)` | 564561 | 0.00 | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 530109 (93.9%) | 0 (0.0%) | 34452 (6.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_tmo:0.0` | 564561 | 11.21 | 494826 (87.7%) | 0 (0.0%) | 28554 (5.1%) | 30399 (5.4%) | 5379 (0.9%) | 0 (0.0%) | 5403 (1.0%) |
| `exp_tmo:0.05` | 564561 | 12.83 | 479331 (84.9%) | 0 (0.0%) | 41853 (7.4%) | 31038 (5.5%) | 6156 (1.1%) | 0 (0.0%) | 6183 (1.1%) |
| `exp_tmo:0.10` | 564561 | 22.46 | 440394 (78.0%) | 0 (0.0%) | 77016 (13.6%) | 31467 (5.6%) | 7827 (1.4%) | 0 (0.0%) | 7857 (1.4%) |
| `exp_tmo:0.15` | 564561 | 27.89 | 417786 (74.0%) | 0 (0.0%) | 89020 (15.8%) | 24128 (4.3%) | 16792 (3.0%) | 0 (0.0%) | 16835 (3.0%) |
| `exp_tmo:0.20` | 564561 | 34.03 | 391179 (69.3%) | 0 (0.0%) | 82839 (14.7%) | 45822 (8.1%) | 22335 (4.0%) | 0 (0.0%) | 22386 (4.0%) |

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

