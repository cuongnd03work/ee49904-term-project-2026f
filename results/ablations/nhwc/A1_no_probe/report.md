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
| Probing disabled | `True` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nhwc`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 295.87 | +31.49% | 200.1 | 755.2 | 2248.6 | 0.00% | 0.00% | 9.72 | 0 | 100.0% | 13.47 |
| `best_fixed(train)` | 431.88 | -0.00% | 200.1 | 1006.7 | 7870.3 | 2.44% | 1.82% | 0.00 | 0 | 36.6% | 0.30 |
| `best_fixed(hindsight)` | 428.45 | +0.79% | 202.6 | 915.4 | 7870.3 | 2.36% | 1.75% | 0.00 | 0 | 36.8% | 0.30 |
| `exp_lat` | 775.65 | -79.60% | 253.3 | 2248.6 | 7870.2 | 1.45% | 1.15% | 14.07 | 0 | 36.6% | 8.27 |
| `exp_lat_cvar` | 1715.48 | -297.21% | 2248.6 | 2248.6 | 2248.6 | 0.06% | 0.05% | 5.32 | 0 | 12.6% | 8.12 |
| `exp_tmo` | 652.33 | -51.05% | 224.9 | 2248.6 | 7870.2 | 1.67% | 1.30% | 8.96 | 0 | 39.5% | 0.67 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 290.3 / 2248.6 / 0.00% | 300.4 / 2248.6 / 0.00% |
| `best_fixed(train)` | 424.8 / 7870.3 / 2.44% | 437.6 / 7870.3 / 2.45% |
| `best_fixed(hindsight)` | 420.5 / 7870.3 / 2.34% | 434.8 / 7870.3 / 2.38% |
| `exp_lat` | 813.8 / 7870.2 / 1.49% | 744.9 / 7870.2 / 1.42% |
| `exp_lat_cvar` | 1717.7 / 2248.6 / 0.08% | 1713.7 / 2248.6 / 0.05% |
| `exp_tmo` | 687.2 / 7870.2 / 1.66% | 624.2 / 7870.2 / 1.67% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 276.4 | 380.5 | 1235.9 (-224.79%) | 1693.5 (-345.05%) | 1090.2 (-186.50%) |
| `car` | 276.7 | 389.6 | 984.2 (-152.62%) | 1670.6 (-328.79%) | 568.6 (-45.94%) |
| `foot` | 301.2 | 437.3 | 612.6 (-40.09%) | 1643.1 (-275.74%) | 600.7 (-37.36%) |
| `train` | 322.5 | 504.9 | 480.3 (+4.86%) | 1806.7 (-257.85%) | 470.0 (+6.90%) |
| `tram` | 310.4 | 468.8 | 443.3 (+5.44%) | 1785.9 (-280.91%) | 433.8 (+7.48%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`tram`** — mean `443.3 ms` (**`+5.44%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`train`** — mean `1806.7 ms` (**`-257.85%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`tram`** — mean `433.8 ms` (**`+7.48%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 9.72 | 505887 (89.6%) | 0 (0.0%) | 27630 (4.9%) | 21597 (3.8%) | 0 (0.0%) | 0 (0.0%) | 9447 (1.7%) |
| `best_fixed(train)` | 564561 | 0.00 | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 530109 (93.9%) | 0 (0.0%) | 34452 (6.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 14.07 | 337383 (59.8%) | 0 (0.0%) | 49797 (8.8%) | 65586 (11.6%) | 0 (0.0%) | 0 (0.0%) | 111795 (19.8%) |
| `exp_lat_cvar` | 564561 | 5.32 | 121056 (21.4%) | 0 (0.0%) | 9039 (1.6%) | 21315 (3.8%) | 0 (0.0%) | 0 (0.0%) | 413151 (73.2%) |
| `exp_tmo` | 564561 | 8.96 | 418783 (74.2%) | 0 (0.0%) | 27042 (4.8%) | 42526 (7.5%) | 0 (0.0%) | 0 (0.0%) | 76210 (13.5%) |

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

