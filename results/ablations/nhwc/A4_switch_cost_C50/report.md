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
| Switch cost | `50 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `2fff467` |

---

## 2. Results — `mobilenet_v3_large` (`nhwc`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 300.72 | +30.37% | 201.4 | 783.9 | 2248.6 | 0.88% | 0.00% | 9.72 | 0 | 100.0% | 14.30 |
| `best_fixed(train)` | 431.88 | -0.00% | 200.1 | 1006.7 | 7870.3 | 2.44% | 1.82% | 0.00 | 0 | 36.6% | 0.32 |
| `best_fixed(hindsight)` | 428.45 | +0.79% | 202.6 | 915.4 | 7870.3 | 2.36% | 1.75% | 0.00 | 0 | 36.8% | 0.32 |
| `exp_lat` | 430.82 | +0.25% | 211.3 | 820.4 | 7870.2 | 2.27% | 1.30% | 19.44 | 3531 | 45.1% | 8.78 |
| `exp_lat_cvar` | 489.16 | -13.26% | 227.7 | 1572.7 | 2298.6 | 4.31% | 0.77% | 28.02 | 18765 | 38.8% | 8.68 |
| `exp_tmo` | 414.25 | +4.08% | 204.3 | 874.6 | 7870.2 | 2.49% | 1.33% | 11.49 | 4317 | 45.8% | 0.71 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 295.0 / 2248.6 / 0.94% | 305.4 / 2248.6 / 0.83% |
| `best_fixed(train)` | 424.8 / 7870.3 / 2.44% | 437.6 / 7870.3 / 2.45% |
| `best_fixed(hindsight)` | 420.5 / 7870.3 / 2.34% | 434.8 / 7870.3 / 2.38% |
| `exp_lat` | 426.8 / 7870.2 / 2.30% | 434.1 / 7870.2 / 2.24% |
| `exp_lat_cvar` | 479.7 / 2298.6 / 4.21% | 496.8 / 2298.6 / 4.39% |
| `exp_tmo` | 409.8 / 7870.2 / 2.54% | 417.9 / 7870.2 / 2.45% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 280.7 | 380.5 | 400.6 (-5.26%) | 449.2 (-18.06%) | 373.4 (+1.89%) |
| `car` | 280.8 | 389.6 | 394.1 (-1.16%) | 450.2 (-15.56%) | 377.6 (+3.09%) |
| `foot` | 306.1 | 437.3 | 434.3 (+0.68%) | 506.6 (-15.85%) | 417.4 (+4.56%) |
| `train` | 328.2 | 504.9 | 490.3 (+2.89%) | 549.5 (-8.83%) | 475.9 (+5.74%) |
| `tram` | 315.9 | 468.8 | 450.9 (+3.83%) | 507.7 (-8.28%) | 445.1 (+5.06%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`tram`** — mean `450.9 ms` (**`+3.83%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`tram`** — mean `507.7 ms` (**`-8.28%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `475.9 ms` (**`+5.74%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 9.72 | 505887 (89.6%) | 0 (0.0%) | 27630 (4.9%) | 21597 (3.8%) | 0 (0.0%) | 0 (0.0%) | 9447 (1.7%) |
| `best_fixed(train)` | 564561 | 0.00 | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 530109 (93.9%) | 0 (0.0%) | 34452 (6.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 19.44 | 414939 (73.5%) | 0 (0.0%) | 60963 (10.8%) | 81579 (14.4%) | 3531 (0.6%) | 0 (0.0%) | 3549 (0.6%) |
| `exp_lat_cvar` | 564561 | 28.02 | 352818 (62.5%) | 0 (0.0%) | 39714 (7.0%) | 134451 (23.8%) | 18765 (3.3%) | 0 (0.0%) | 18813 (3.3%) |
| `exp_tmo` | 564561 | 11.49 | 483966 (85.7%) | 0 (0.0%) | 36426 (6.5%) | 35514 (6.3%) | 4317 (0.8%) | 0 (0.0%) | 4338 (0.8%) |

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

