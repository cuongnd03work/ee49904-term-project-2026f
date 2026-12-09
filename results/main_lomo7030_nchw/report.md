# Adaptive Split Inference — Evaluation Report

## 1. Experiment Configuration

| Parameter | Value |
|---|---|
| Layout | `nchw` |
| Models | `mobilenet_v3_large, resnet18` |
| Scenario (`ds / ts`) | `25x / 40x` |
| RTTs (ms) | `[5.0, 20.0, 50.0]` (reads per-step `rtt_ms` from CSV when present) |
| Row 0 dropped (`no_row0`) | `True` |
| Timeout / Local finish | `timeout=True`, `local_finish=True` (`max(250 ms, 2.5 x T_local)`) |
| Switch cost | `0 ms` |
| Probing disabled | `False` |
| Split mode | `lomo7030` · modes `bus, car, foot, train, tram` · seeds `[0, 1, 2, 3, 4]` (25 folds) |
| Policies evaluated | `exp_lat, exp_lat_cvar, exp_tmo` (+ `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`) |
| Git commit | `39a4087` |

---

## 2. Results — `mobilenet_v3_large` (`nchw`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 205.65 | +24.32% | 165.4 | 409.9 | 1018.8 | 0.00% | 0.00% | 23.17 | 0 | 100.0% | 15.42 |
| `best_fixed(train)` | 271.74 | -0.00% | 165.4 | 566.8 | 3566.1 | 2.74% | 1.90% | 0.00 | 0 | 45.2% | 0.35 |
| `best_fixed(hindsight)` | 267.63 | +1.51% | 171.0 | 472.5 | 3566.1 | 2.48% | 1.73% | 0.00 | 0 | 44.7% | 0.36 |
| `exp_lat` | 258.06 | +5.03% | 172.0 | 523.2 | 1515.6 | 1.26% | 0.90% | 26.57 | 15136 | 56.2% | 9.63 |
| `exp_lat_cvar` | 275.59 | -1.42% | 181.0 | 1018.8 | 1106.9 | 1.07% | 0.77% | 33.24 | 25848 | 48.8% | 9.64 |
| `exp_tmo` | 250.88 | +7.68% | 168.4 | 492.8 | 3566.0 | 1.41% | 1.01% | 18.09 | 11901 | 53.3% | 0.81 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 202.8 / 1018.8 / 0.00% | 208.0 / 1018.8 / 0.00% |
| `best_fixed(train)` | 268.2 / 3566.1 / 2.69% | 274.6 / 3566.1 / 2.78% |
| `best_fixed(hindsight)` | 263.4 / 3566.1 / 2.39% | 271.1 / 3566.1 / 2.55% |
| `exp_lat` | 254.9 / 1741.0 / 1.27% | 260.6 / 1399.0 / 1.26% |
| `exp_lat_cvar` | 271.0 / 1067.6 / 1.04% | 279.3 / 1126.1 / 1.09% |
| `exp_tmo` | 248.2 / 3566.0 / 1.39% | 253.0 / 2669.3 / 1.43% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 196.6 | 247.8 | 240.9 (+2.75%) | 257.8 (-4.03%) | 233.6 (+5.72%) |
| `car` | 196.9 | 252.0 | 243.1 (+3.51%) | 256.9 (-1.94%) | 233.8 (+7.22%) |
| `foot` | 208.4 | 274.8 | 261.9 (+4.70%) | 282.4 (-2.76%) | 255.3 (+7.12%) |
| `train` | 217.9 | 305.3 | 283.7 (+7.07%) | 297.0 (+2.70%) | 275.4 (+9.77%) |
| `tram` | 212.2 | 288.9 | 268.1 (+7.19%) | 290.6 (-0.59%) | 263.6 (+8.77%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`tram`** — mean `268.1 ms` (**`+7.19%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`train`** — mean `297.0 ms` (**`+2.70%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`train`** — mean `275.4 ms` (**`+9.77%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `features0_2` | `features2_4` | `features4_7` | `features7_13` | `features13_17` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 23.17 | 81483 (14.4%) | 0 (0.0%) | 407073 (72.1%) | 58764 (10.4%) | 6332 (1.1%) | 0 (0.0%) | 10909 (1.9%) |
| `best_fixed(train)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 564561 (100.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `best_fixed(hindsight)` | 564561 | 0.00 | 0 (0.0%) | 0 (0.0%) | 484918 (85.9%) | 79643 (14.1%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| `exp_lat` | 564561 | 26.57 | 19425 (3.4%) | 0 (0.0%) | 367963 (65.2%) | 115522 (20.5%) | 46477 (8.2%) | 0 (0.0%) | 15174 (2.7%) |
| `exp_lat_cvar` | 564561 | 33.24 | 4566 (0.8%) | 0 (0.0%) | 333588 (59.1%) | 123861 (21.9%) | 76653 (13.6%) | 0 (0.0%) | 25893 (4.6%) |
| `exp_tmo` | 564561 | 18.09 | 12171 (2.2%) | 0 (0.0%) | 440470 (78.0%) | 88079 (15.6%) | 11901 (2.1%) | 0 (0.0%) | 11940 (2.1%) |

### 2.5 `best_fixed(train)` vs `best_fixed(hindsight)` Cut Distribution Across (Fold, Trace, RTT) Runs

| Split Cut | Selected by `best_fixed(train)` | Selected by `best_fixed(hindsight)` |
|---|---:|---:|
| `input` | 0 (0.0%) | 0 (0.0%) |
| `features0_2` | 0 (0.0%) | 0 (0.0%) |
| `features2_4` | 1245 (100.0%) | 1108 (89.0%) |
| `features4_7` | 0 (0.0%) | 137 (11.0%) |
| `features7_13` | 0 (0.0%) | 0 (0.0%) |
| `features13_17` | 0 (0.0%) | 0 (0.0%) |
| `all_local` | 0 (0.0%) | 0 (0.0%) |

---

## 2. Results — `resnet18` (`nchw`)

### 2.1 Overall Pooled Summary (All Evaluated Folds, RTTs Pooled)

| Policy | Mean (ms) | Gain vs BF(train) | p50 (ms) | p95 (ms) | p99 (ms) | Miss% | Timeout% | Sw/100 | Probes | Det% | Decide (µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 133.07 | +3.76% | 138.3 | 138.3 | 138.3 | 0.00% | 0.00% | 14.95 | 0 | 100.0% | 14.77 |
| `best_fixed(train)` | 138.27 | -0.00% | 138.3 | 138.3 | 138.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 0.31 |
| `best_fixed(hindsight)` | 137.90 | +0.27% | 138.3 | 138.3 | 138.3 | 0.67% | 0.02% | 0.00 | 0 | 49.8% | 0.31 |
| `exp_lat` | 138.27 | -0.00% | 138.3 | 138.3 | 138.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 9.02 |
| `exp_lat_cvar` | 138.27 | -0.00% | 138.3 | 138.3 | 138.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 8.85 |
| `exp_tmo` | 138.27 | -0.00% | 138.3 | 138.3 | 138.3 | 0.00% | 0.00% | 0.00 | 0 | 49.8% | 0.59 |

### 2.2 Unseen-Mode vs Seen-Mode 30% Breakdown (Pooled RTT)

| Policy | Unseen Mean / p99 / Miss% | Seen-30% Mean / p99 / Miss% |
|---|---|---|
| `oracle` | 132.8 / 138.3 / 0.00% | 133.3 / 138.3 / 0.00% |
| `best_fixed(train)` | 138.3 / 138.3 / 0.00% | 138.3 / 138.3 / 0.00% |
| `best_fixed(hindsight)` | 137.9 / 138.3 / 0.58% | 137.9 / 138.3 / 0.75% |
| `exp_lat` | 138.3 / 138.3 / 0.00% | 138.3 / 138.3 / 0.00% |
| `exp_lat_cvar` | 138.3 / 138.3 / 0.00% | 138.3 / 138.3 / 0.00% |
| `exp_tmo` | 138.3 / 138.3 / 0.00% | 138.3 / 138.3 / 0.00% |

### 2.3 Per-Unseen-Mode Comparison (Pooled RTT)

| Mode | `oracle` | `best_fixed(train)` | `exp_lat` (gain) | `exp_lat_cvar` (gain) | `exp_tmo` (gain) |
|---|---:|---:|---:|---:|---:|
| `bus` | 132.7 | 138.3 | 138.3 (-0.00%) | 138.3 (-0.00%) | 138.3 (-0.00%) |
| `car` | 132.6 | 138.3 | 138.3 (-0.00%) | 138.3 (-0.00%) | 138.3 (-0.00%) |
| `foot` | 133.3 | 138.3 | 138.3 (-0.00%) | 138.3 (-0.00%) | 138.3 (-0.00%) |
| `train` | 133.8 | 138.3 | 138.3 (-0.00%) | 138.3 (-0.00%) | 138.3 (-0.00%) |
| `tram` | 133.1 | 138.3 | 138.3 (-0.00%) | 138.3 (-0.00%) | 138.3 (-0.00%) |

**Best-performing non-bicycle fold (by Gain vs `best_fixed(train)`):**
- `exp_lat`: mode **`bus`** — mean `138.3 ms` (**`-0.00%`** vs `best_fixed(train)`).
- `exp_lat_cvar`: mode **`bus`** — mean `138.3 ms` (**`-0.00%`** vs `best_fixed(train)`).
- `exp_tmo`: mode **`bus`** — mean `138.3 ms` (**`-0.00%`** vs `best_fixed(train)`).

### 2.4 Cut-Point Selection Counts & Percentages (All Test Requests, Pooled RTT)

| Policy | Total Req | Sw/100 | `input` | `stem` | `layer1` | `layer2` | `layer3` | `layer4` | `all_local` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle` | 564561 | 14.95 | 117649 (20.8%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 446912 (79.2%) |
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

