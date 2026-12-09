# Adaptive Split Inference — Evaluation Report

## 1. Experiment Configuration

| Parameter | Value |
|---|---|
| Layout | `nhwc` |
| Models | `mobilenet_v3_large, resnet18` |
| Scenario (`ds / ts`) | `25x / 40x` |
| RTTs (ms) | `[5.0, 20.0, 50.0]` (reads per-step `rtt_ms` from CSV when present) |
| Row 0 dropped (`no_row0`) | `True` |
| Timeout / Local finish | `timeout=True`, `local_finish=True` (`max(250 ms, 2.5 x T_local)`) |
| Switch cost | `0 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `c0a4d1a` |

---

## 2. Results — `mobilenet_v3_large` (`nhwc`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 295.87 | +31.49% | 200.1 | 755.2 | 2248.6 | 0.00% | 0.00% | 9.72 | 0 | 100.0% | 13.73 |
| `best_fixed(train)` | 431.88 | -0.00% | 200.1 | 1006.7 | 7870.3 | 2.44% | 1.82% | 0.00 | 0 | 36.6% | 0.33 |
| `best_fixed(hindsight)` | 428.45 | +0.79% | 202.6 | 915.4 | 7870.3 | 2.36% | 1.75% | 0.00 | 0 | 36.8% | 0.31 |
| `exp_lat` | 420.81 | +2.56% | 207.5 | 829.4 | 7870.2 | 1.55% | 1.23% | 20.12 | 4920 | 45.4% | 8.72 |
| `exp_lat_cvar` | 473.50 | -9.64% | 219.7 | 1502.7 | 2248.6 | 0.97% | 0.77% | 28.70 | 18099 | 39.3% | 8.80 |
| `exp_tmo` | 408.44 | +5.43% | 203.1 | 925.9 | 7870.2 | 1.62% | 1.24% | 12.83 | 6156 | 47.3% | 0.70 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 290.3 / 2248.6 / 0.00% | 300.4 / 2248.6 / 0.00% |
| `best_fixed(train)` | 424.8 / 7870.3 / 2.44% | 437.6 / 7870.3 / 2.45% |
| `best_fixed(hindsight)` | 420.5 / 7870.3 / 2.34% | 434.8 / 7870.3 / 2.38% |
| `exp_lat` | 415.9 / 7870.2 / 1.57% | 424.8 / 7870.2 / 1.54% |
| `exp_lat_cvar` | 464.7 / 2319.9 / 1.00% | 480.6 / 2248.6 / 0.95% |
| `exp_tmo` | 404.6 / 7870.2 / 1.65% | 411.6 / 7870.2 / 1.59% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 276.4 | 380.5 | 388.7 (-2.14%) | 437.1 (-14.87%) | 366.5 (+3.68%) |
| `car` | 276.7 | 389.6 | 384.8 (+1.25%) | 436.9 (-12.12%) | 371.7 (+4.59%) |
| `foot` | 301.2 | 437.3 | 427.9 (+2.15%) | 488.7 (-11.74%) | 413.3 (+5.49%) |
| `train` | 322.5 | 504.9 | 475.8 (+5.75%) | 533.2 (-5.61%) | 470.0 (+6.90%) |
| `tram` | 310.4 | 468.8 | 442.3 (+5.66%) | 488.5 (-4.20%) | 438.8 (+6.41%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`train`** — mean `475.8 ms` (**`+5.75%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`tram`** — mean `488.5 ms` (**`-4.20%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `470.0 ms` (**`+6.90%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 9.72 | 505887 (89.6%) | 0 (0.0%) | 27630 (4.9%) | 21597 (3.8%) | 0 (0.0%) | 0 (0.0%) | 9447 (1.7%) |
| `best_fixed(train)` | 564561 | 0.00 | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 530109 (93.9%) | 0 (0.0%) | 34452 (6.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 20.12 | 415047 (73.5%) | 0 (0.0%) | 61413 (10.9%) | 78237 (13.9%) | 4920 (0.9%) | 0 (0.0%) | 4944 (0.9%) |
| `exp_lat_cvar` | 564561 | 28.70 | 349542 (61.9%) | 0 (0.0%) | 43635 (7.7%) | 135144 (23.9%) | 18099 (3.2%) | 0 (0.0%) | 18141 (3.2%) |
| `exp_tmo` | 564561 | 12.83 | 479331 (84.9%) | 0 (0.0%) | 41853 (7.4%) | 31038 (5.5%) | 6156 (1.1%) | 0 (0.0%) | 6183 (1.1%) |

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

---

## 2. Results — `resnet18` (`nhwc`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 128.23 | +3.06% | 132.3 | 132.3 | 132.3 | 0.00% | 0.00% | 13.16 | 0 | 100.0% | 14.67 |
| `best_fixed(train)` | 132.28 | -0.00% | 132.3 | 132.3 | 132.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 0.30 |
| `best_fixed(hindsight)` | 132.03 | +0.19% | 132.3 | 132.3 | 132.3 | 0.78% | 0.02% | 0.00 | 0 | 49.9% | 0.30 |
| `exp_lat` | 132.28 | -0.00% | 132.3 | 132.3 | 132.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 8.49 |
| `exp_lat_cvar` | 132.28 | -0.00% | 132.3 | 132.3 | 132.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 8.49 |
| `exp_tmo` | 132.28 | -0.00% | 132.3 | 132.3 | 132.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 0.56 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 128.0 / 132.3 / 0.00% | 128.4 / 132.3 / 0.00% |
| `best_fixed(train)` | 132.3 / 132.3 / 0.00% | 132.3 / 132.3 / 0.00% |
| `best_fixed(hindsight)` | 132.1 / 132.3 / 0.67% | 132.0 / 132.3 / 0.87% |
| `exp_lat` | 132.3 / 132.3 / 0.00% | 132.3 / 132.3 / 0.00% |
| `exp_lat_cvar` | 132.3 / 132.3 / 0.00% | 132.3 / 132.3 / 0.00% |
| `exp_tmo` | 132.3 / 132.3 / 0.00% | 132.3 / 132.3 / 0.00% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 127.9 | 132.3 | 132.3 (-0.00%) | 132.3 (-0.00%) | 132.3 (-0.00%) |
| `car` | 127.9 | 132.3 | 132.3 (-0.00%) | 132.3 (-0.00%) | 132.3 (-0.00%) |
| `foot` | 128.5 | 132.3 | 132.3 (-0.00%) | 132.3 (-0.00%) | 132.3 (-0.00%) |
| `train` | 128.8 | 132.3 | 132.3 (-0.00%) | 132.3 (-0.00%) | 132.3 (-0.00%) |
| `tram` | 128.3 | 132.3 | 132.3 (-0.00%) | 132.3 (-0.00%) | 132.3 (-0.00%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`bus`** — mean `132.3 ms` (**`-0.00%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`bus`** — mean `132.3 ms` (**`-0.00%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`bus`** — mean `132.3 ms` (**`-0.00%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `stem` | `layer1` | `layer2` | `layer3` | `layer4` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 13.16 | 99283 (17.6%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 465278 (82.4%) |
| `best_fixed(train)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 12012 (2.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 552549 (97.9%) |
| `exp_lat` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) |
| `exp_lat_cvar` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) |
| `exp_tmo` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) |

### 2.5 `best_fixed(train)` vs `best_fixed(hindsight)` Cut Distribution Across (Fold, Trace, RTT) Runs

| Split Cut | Selected by `best_fixed(train)` | Selected by `best_fixed(hindsight)` |
|---|---:|---:|
| `input` | 0 (0.0%) | 39 (3.1%) |
| `stem` | 0 (0.0%) | 0 (0.0%) |
| `layer1` | 0 (0.0%) | 0 (0.0%) |
| `layer2` | 0 (0.0%) | 0 (0.0%) |
| `layer3` | 0 (0.0%) | 0 (0.0%) |
| `layer4` | 0 (0.0%) | 0 (0.0%) |
| `all_local` | 1245 (100.0%) | 1206 (96.9%) |

