# Cuong: progress summary (as of 2026-12-08)

This is the entry point to my Extension A adaptive split policy work (`exp_lat`, `exp_lat_cvar`,
and the timeout-aware update `exp_tmo(w=0.05)`), aligned with the team's common setup in
[`KYUHEE_PROGRESS.md`](KYUHEE_PROGRESS.md) and
[`team_eval/ACCEPTANCE_CLAUSES.md`](team_eval/ACCEPTANCE_CLAUSES.md). Every number below comes from
verified runs on the same monotonic Apple M5 profile and exact same fold splits.

| topic | file / source |
|---|---|
| Probabilistic policies (`exp_lat`, `exp_lat_cvar`, `exp_tmo`) | [`team_eval/cuong_policies.py`](team_eval/cuong_policies.py) (wired into [`team_eval/run_all_policies.py`](team_eval/run_all_policies.py)) |
| 6-fold LOMO Exp 1 results (Kyuhee + Cuong) | [`team_eval/results/all_rate_M5mono_25x40_norow0_timeout_localfinish_kyuhee-cuong_20261208_161017/`](team_eval/results/all_rate_M5mono_25x40_norow0_timeout_localfinish_kyuhee-cuong_20261208_161017/) |
| 6-fold LOMO Exp 2 results (no timeout, Kyuhee + Cuong) | [`team_eval/results/all_rate_M5mono_25x40_norow0_kyuhee-cuong_20261208_161814/`](team_eval/results/all_rate_M5mono_25x40_norow0_kyuhee-cuong_20261208_161814/) |
| 30-fold LOMO+70/30 Exp 1 results (Kyuhee + Cuong) | [`team_eval/results/lomo7030_01234_rate_M5mono_25x40_norow0_timeout_localfinish_kyuhee-cuong_20261208_163021/`](team_eval/results/lomo7030_01234_rate_M5mono_25x40_norow0_timeout_localfinish_kyuhee-cuong_20261208_163021/) |
| Monotonic M5 profile (re-measured 2026-12-07) | [`team_eval/profiles_monotonic/`](team_eval/profiles_monotonic/) |
| Team unified evaluation & acceptance clauses | [`KYUHEE_PROGRESS.md`](KYUHEE_PROGRESS.md), [`team_eval/ACCEPTANCE_CLAUSES.md`](team_eval/ACCEPTANCE_CLAUSES.md) |
| Interactive 4 Hz 5-row cut visualizer | [`split_inference_4hz_visualizer.html`](split_inference_4hz_visualizer.html) |

---

## 1. Common setup

| setting | value | notes |
|---|---|---|
| machine | Apple M5, torch 2.8.0, fp32, NCHW, 4 threads | matches `split_serve.py --selftest` and team decision |
| profile | monotonic M5 profile (`team_eval/profiles_monotonic/`) | `mobilenet_v3_large` `all_local = 40.753 ms` (`1018.8 ms` at 25x); `resnet18` `all_local = 5.531 ms` (`138.3 ms` at 25x) |
| scenario | 25x device slowdown / 40x tail speedup | team scenario |
| RTT & link | `RTT ∈ {5, 20, 50} ms`, `link = rate` | same link model as `split_serve.py` and `run_trace_eval.py` |
| traces | 40 Belgian 4G/LTE traces, row 0 dropped (`--drop-row0`) | strips TCP slow-start artifacts at `t = 0` |
| Exp 1 (primary) | `--timeout-local-finish` | abort wire transfer at `max(0.25 s, 2.5 × all_local)` and finish remaining layers on device |
| Exp 2 (ablation) | no timeout | unbounded transfer latency on deep outages |
| tuning rule | mean latency on each fold's training traces, RTTs pooled | strictly zero test leakage |

**A deadline miss** is any request slower than `all_local` (`1018.8 ms` for `mobilenet_v3_large`,
`138.3 ms` for `resnet18`).

---

## 2. Policy design & timeout-aware update (`exp_tmo(w=0.05)`)

### 2.1 Original Fugu-style policy (`exp_lat` / `exp_lat_cvar`)

Because raw transfer latency $L(c, B) = A(c) + K(c)/B$ is affine in slowness $1/B$ (and strictly
convex in bandwidth $B$), point-estimate policies (`last`, `ema`, `hm`) underestimate expected
latency under sudden 4G drops (Jensen's inequality). `ExpectedLatencyPolicy` learns the empirical
conditional distribution $P(B_t \mid B_{t-1})$ strictly on each fold's training traces using
quantile bins of $B_{t-1}$ and minimizes:

$$\min_{c} \Big[(1 - w)\,\mathbb{E}[L(c, B_t) \mid B_{t-1}] + w\,\text{CVaR}_{95}[L(c, B_t) \mid B_{t-1}]\Big]$$

- `exp_lat` (`w = 0.0`): minimizes expected latency.
- `exp_lat_cvar` (`w = 0.10`): blends mean with 95% CVaR tail risk to cap `p99`.

### 2.2 Why `exp_lat_cvar` lost on mean in Exp 1, and the fix

In `ACCEPTANCE_CLAUSES.md`, `exp_lat_cvar` (`w = 0.10`) beat `best_fixed(train)` in **6/6** folds on
mean without timeout (Exp 2, `−22%` to `−36%`), and held the best `p99` in **30/30** folds with
timeout (Exp 1), but lost on mean in 4/6 LOMO folds (`+1.5%` overall across 30 LOMO+70/30 folds).

**Root cause:** `fit_state()` priced every training sample using uncapped $1/B$ (assuming a `0.1 Mb/s`
outage costs ~10 s). Under Exp 1 (`--timeout-local-finish`), wire transfers are capped at
$T_{\text{tmo}} = \max(250\text{ ms}, 2.5 \times t_{\text{all\_local}})$, which protects `best_fixed`
(`features2_4`) from 10 s spikes while causing uncapped `exp_lat_cvar` to over-defend.

**Fix (`exp_tmo(w=0.05)`):**
1. Store compressed empirical quantiles of $B_t$ per training bin of $B_{t-1}$ (still strictly fitted
   on training traces only).
2. In `reset(sc)`, evaluate the **true piecewise-capped cost** $L_{\text{tmo}}(c, B_t)$ (with
   timeout + local finish when enabled, or uncapped $L(c, B_t)$ when disabled) and precompute the
   optimal cut `bin_cuts[b]` for each bin using $w = 0.05$.
3. `decide()` becomes an $O(\log n_{\text{bins}})$ table lookup taking **`0.18 µs`** mean
   (~15× faster than before).

---

## 3. Extension A: 6-fold LOMO results (all 40 traces, pooled RTT `5 / 20 / 50 ms`)

### 3.1 Exp 1 (`--timeout-local-finish`, `--drop-row0`)

Source: [`all_rate_M5mono_25x40_norow0_timeout_localfinish_kyuhee-cuong_20261208_161017/summary.csv`](team_eval/results/all_rate_M5mono_25x40_norow0_timeout_localfinish_kyuhee-cuong_20261208_161017/summary.csv)
(`adaptive_p1` reference row from [`all_rate_M5mono_25x40_norow0_timeout_localfinish_20261208_011346/summary.csv`](team_eval/results/all_rate_M5mono_25x40_norow0_timeout_localfinish_20261208_011346/summary.csv) on the identical 2026-12-07 monotonic profile).

| `mobilenet_v3_large` (6-fold LOMO, Exp 1) | Author | Mean (ms) | vs `best_fixed` | p95 (ms) | p99 (ms) | Miss% | Sw/100 | Wins vs BF (mean / p99 / miss) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `oracle` | Ref | 203.1 | −24.2% | 404.0 | 1018.8 | 0.00% | 23.6 | — |
| `best_fixed(train)` | Ref | 267.9 | 0.0% | 552.8 | 3566.1 | 2.67% | 0.0 | — |
| `ema` | Kyuhee | **245.5** | **−8.4%** | **449.3** | 3566.0 | 1.64% | 18.2 | 6/6 · 6/6 · 6/6 |
| **`exp_tmo` (`w=0.05`)** | **Cuong** | **246.0** | **−8.2%** | 480.4 | 1720.2 | 1.26% | 17.9 | **6/6 · 6/6 · 6/6** |
| `last` | Kyuhee | 246.7 | −7.9% | 466.3 | 3566.0 | 1.57% | 25.1 | 6/6 · 6/6 · 6/6 |
| `exp_lat` | Cuong | 251.5 | −6.1% | 484.7 | 1404.8 | 1.22% | 25.9 | 5/6 · 6/6 · 6/6 |
| `adaptive_p1` | Nghia | 251.7 | −6.1% | 741.7 | 1455.7 | 1.25% | **7.3** | 5/6 · 6/6 · 6/6 |
| `hm` | Kyuhee | 253.2 | −5.5% | 476.1 | 3566.0 | 1.69% | 8.3 | 6/6 · 6/6 · 6/6 |
| `exp_lat_cvar` (`w=0.10`) | Cuong | 267.8 | −0.1% | 725.9 | **1044.1** | **1.02%** | 29.7 | 2/6 · 6/6 · 6/6 |
| `robust_hm` | Kyuhee | 279.4 | +4.3% | 1018.8 | 2699.3 | 1.29% | 17.1 | 1/6 · 6/6 · 6/6 |

- `ema` (`245.5 ms`) and `exp_tmo` (`246.0 ms`) are effectively tied on mean (`0.5 ms` apart), while `exp_tmo` cuts `p99` in half (`1720.2` vs `3566.0 ms`), lowers miss rate (`1.26%` vs `1.64%`), and stays `0.00%` miss on `resnet18`.

Per-fold breakdown for `exp_tmo(w=0.05)` vs `best_fixed(train)` (`mobilenet_v3_large`, Exp 1):

| fold | `exp_tmo(w=0.05)` mean | `best_fixed` mean | mean delta | `exp_tmo` p99 | `best_fixed` p99 | `exp_tmo` miss | `best_fixed` miss |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bicycle` | 246.1 | 263.9 | **−6.8%** | 1018.8 | 3566.1 | 1.01% | 2.47% |
| `bus` | 214.5 | 218.3 | **−1.7%** | 1018.8 | 1735.4 | 0.77% | 1.38% |
| `car` | 201.7 | 209.0 | **−3.5%** | 1018.8 | 1627.7 | 0.72% | 1.49% |
| `foot` | 248.0 | 266.8 | **−7.0%** | 1061.8 | 3566.1 | 1.10% | 2.37% |
| `train` | 362.0 | 454.6 | **−20.4%** | 3566.0 | 3566.1 | 3.37% | 7.86% |
| `tram` | 281.7 | 317.8 | **−11.3%** | 3566.0 | 3566.1 | 1.80% | 3.79% |

- **`resnet18` (6-fold LOMO, Exp 1):** `exp_tmo`, `exp_lat`, and `exp_lat_cvar` all stay on `all_local` (`probe = 0`) in 6/6 folds — **`138.27 ms` mean, `138.3 ms` p99, `0.00%` miss, `0.0` switches**, tying `best_fixed(train)` (while `last` incurs `1.79%` miss, `ema` `2.18%` miss, and `adaptive_p1` `8.88%` miss).

### 3.2 Exp 2 (no timeout, `--drop-row0`)

Source: [`all_rate_M5mono_25x40_norow0_kyuhee-cuong_20261208_161814/summary.csv`](team_eval/results/all_rate_M5mono_25x40_norow0_kyuhee-cuong_20261208_161814/summary.csv).

| `mobilenet_v3_large` (6-fold LOMO, Exp 2) | Author | Mean (ms) | vs `best_fixed` | p99 (ms) | Miss% | Wins vs BF (mean / p99 / miss) |
|---|---|---:|---:|---:|---:|---|
| `oracle` | Ref | 203.1 | −50.1% | 1018.8 | 0.00% | — |
| `best_fixed(train)` | Ref | 406.9 | 0.0% | 10354.3 | 1.99% | — |
| `exp_lat` | Cuong | **296.4** | **−27.2%** | 1336.6 | 1.17% | 6/6 · 6/6 · 6/6 |
| `exp_lat_cvar` (`w=0.10`) | Cuong | 298.3 | −26.7% | **1018.8** | 1.00% | 6/6 · 6/6 · 6/6 |
| `last` | Kyuhee | 303.2 | −25.5% | 1304.1 | 1.14% | 6/6 · 4/6 · 6/6 |
| `ema` | Kyuhee | 308.9 | −24.1% | 1625.3 | 1.26% | 6/6 · 4/6 · 6/6 |
| **`exp_tmo` (`w=0.05`)** | **Cuong** | 324.3 | −20.3% | **1018.8** | **0.97%** | **6/6 · 6/6 · 6/6** |
| `robust_hm` | Kyuhee | 325.7 | −20.0% | 2654.3 | 1.29% | 6/6 · 6/6 · 6/6 |
| `hm` | Kyuhee | 345.9 | −15.0% | 3095.1 | 1.43% | 6/6 · 6/6 · 6/6 |

- **`resnet18` (6-fold LOMO, Exp 2):** `exp_lat`, `exp_lat_cvar`, and `exp_tmo` all tie `best_fixed(train)` at **`138.27 ms` / `138.3 ms` p99 / `0.00%` miss** (vs `ema` `144.7 ms` / `3.62%` miss, `last` `146.1 ms` / `4.26%` miss).

---

## 4. LOMO + 70/30 generalization (30 folds: 5 seeds × 6 modes, Exp 1)

Source: [`lomo7030_01234_rate_M5mono_25x40_norow0_timeout_localfinish_kyuhee-cuong_20261208_163021/summary.csv`](team_eval/results/lomo7030_01234_rate_M5mono_25x40_norow0_timeout_localfinish_kyuhee-cuong_20261208_163021/summary.csv)
(`adaptive_p1` reference row from [`lomo7030_01234_rate_M5mono_25x40_norow0_timeout_localfinish_20261208_014936/summary.csv`](team_eval/results/lomo7030_01234_rate_M5mono_25x40_norow0_timeout_localfinish_20261208_014936/summary.csv)). Each cell shows `mean / p95 / p99 (ms) / miss %` pooled across RTTs.

| `mobilenet_v3_large` | Author | all 30 folds | vs `best_fixed` | unseen mode (mean / p99) | seen-mode 30% (mean / p99) | wins vs BF (mean / p99 / miss) |
|---|---|---|---|---|---|---|
| `oracle` | Ref | 205.6 / 409.4 / 1018.8 / 0.00% | −24.2% | 203.1 / 1018.8 | 207.4 / 1018.8 | — |
| `best_fixed(train)` | Ref | 271.2 / 564.7 / 3566.1 / 2.72% | 0.0% | 267.9 / 3566.1 | 273.5 / 3566.1 | — |
| `ema` | Kyuhee | **248.0 / 461.4** / 3566.0 / 1.62% | **−8.6%** | **245.1** / 3566.0 | **250.1** / 3566.0 | 30/30 · 30/30 · 30/30 |
| `last` | Kyuhee | 249.0 / 474.1 / 3566.0 / 1.57% | −8.2% | 246.7 / 3566.0 | 250.6 / 3566.0 | 30/30 · 30/30 · 30/30 |
| **`exp_tmo` (`w=0.05`)** | **Cuong** | 250.5 / 495.1 / 2588.1 / 1.38% | −7.6% | 248.0 / 3566.0 | 252.2 / 2360.8 | **30/30 · 30/30 · 30/30** |
| `adaptive_p1` | Nghia | 253.1 / 721.2 / 1392.4 / 1.22% | −6.7% | 251.7 / 1454.9 | 254.1 / 1356.3 | 29/30 · 30/30 · 30/30 |
| `hm` | Kyuhee | 256.4 / 496.3 / 3566.0 / 1.66% | −5.5% | 253.8 / 3566.0 | 258.3 / 3566.0 | 30/30 · 30/30 · 30/30 |
| `exp_lat` | Cuong | 257.8 / 522.7 / 1418.4 / 1.24% | −4.9% | 254.9 / 1578.4 | 259.9 / 1380.9 | 30/30 · 30/30 · 30/30 |
| `exp_lat_cvar` (`w=0.10`) | Cuong | 275.2 / 1018.8 / **1082.2** / **1.06%** | +1.5% | 271.3 / 1062.6 | 278.0 / 1097.2 | 10/30 · 30/30 · 30/30 |
| `robust_hm` | Kyuhee | 282.2 / 1018.8 / 2618.1 / 1.30% | +4.1% | 279.4 / 2770.4 | 284.3 / 2573.1 | 1/30 · 30/30 · 30/30 |

- **`resnet18` (30 folds):** `exp_tmo`, `exp_lat`, and `exp_lat_cvar` all achieve **`138.27 ms` mean, `138.3 ms` p99, `0.00%` miss** across all 30/30 folds (tying `best_fixed`), while `last` has `1.93%` miss, `ema` `2.20%` miss, and `adaptive_p1` `8.78%` miss.
- **No overfitting under 70% training data:** `exp_tmo` beats `best_fixed(train)` in **30/30 folds** on mean, `p99`, and miss, outperforming both `adaptive_p1` (`253.1 ms`) and old `exp_lat` (`257.8 ms`) on mean while staying much safer on tail (`2588.1` vs `3566.0 ms` p99) and `resnet18` (`0.00%` vs `1.9–2.2%` miss) than `ema`/`last`.

---

## 5. Switch-cost sensitivity (`C = 0 / 5 / 20 / 50 ms`, 6-fold LOMO Exp 1)

`mobilenet_v3_large`, pooled over RTTs. Each cell is `mean / p99 (ms)`. Reference rows from
`KYUHEE_PROGRESS.md §4.2`.

| policy | `C = 0` | `C = 5` | `C = 20` | `C = 50` | switches / 100 (`C=0..50`) |
|---|---|---|---|---|---|
| **`exp_tmo(w=0.05)` *(new)*** | **246.0** / 1720.2 | **246.9** / 1720.2 | **249.6** / 1720.2 | 259.9 / 3566.0 | 17.9 → 16.9 |
| `adaptive_p1` *(Nghia)* | 255.1 / 1435.0 | 255.6 / 1449.4 | 256.7 / 1465.0 | **258.2** / 1454.9 | 7.3 → 5.7 |
| `exp_lat` *(old)* | 255.2 / 1406.7 | 256.6 / 1411.7 | 260.5 / 1426.7 | 268.4 / 1441.7 | 26.5 |
| `exp_lat_cvar` *(old)* | 272.4 / **1053.3** | 273.9 / **1058.3** | 278.3 / **1073.3** | 287.2 / **1103.3** | 29.8 |
| `best_fixed(train)` | 267.9 / 3566.1 | 267.9 / 3566.1 | 267.9 / 3566.1 | 267.9 / 3566.1 | 0.0 |

- Because `exp_tmo(w=0.05)` reduces switching by ~32–40% (`17.9` vs `26.5–29.8` switches/100) without
  needing a separate hysteresis knob, it holds the **lowest mean across `C = 0, 5, and 20 ms`**
  (covering both the measured `preload` `~0 ms` and `reload` `6–14 ms` regimes).

---

## 6. Summary of trade-offs for final policy selection

| priority | recommended variant | key evidence | trade-off |
|---|---|---|---|
| **Balanced Mean + Tail + 100% fold win rate + ResNet18 safety** | **`exp_tmo(w=0.05)`** | Nearly ties `ema` on mean (`246.0` vs `245.5 ms` in 6-fold; `250.5` vs `248.0 ms` in 30-fold) while cutting Exp 1 `p99` (`1720` / `2588` vs `3566 ms`) and miss (`1.26–1.38%` vs `1.62–1.64%`); wins **6/6** and **30/30** folds vs `best_fixed` on mean, `p99`, and miss; `0%` miss on `resnet18`; `0.2–0.3 µs` decision time. | Higher Exp 1 `p99` (`1720` / `2588 ms`) on extreme outage folds (`train`, `tram`) compared to old `exp_lat_cvar`. |
| **Strictest p99 tail cap (p99-first)** | **`exp_lat_cvar` *(old, `w=0.10`)*** | Only policy holding Exp 1 `p99` near `all_local` (`1044–1082 ms`) and lowest miss (`1.02–1.06%`); `0%` miss on `resnet18`. | Pays `+1.5%` mean vs `best_fixed` in Exp 1 (wins 10/30 folds on mean) and switches more often (`29.8/100`). |

---

## 7. Reproduce

- Re-measure monotonic M5 profiles:
  ```bash
  cd split-inference/team_eval
  $SPLIT_VENV/bin/python build_monotonic_profile.py
  ```
- Run team unified evaluation (`exp_tmo` is integrated in `team_eval/cuong_policies.py` and runs automatically alongside `exp_lat`, `exp_lat_cvar`, Kyuhee's, and Nghia's policies; add `--owners kyuhee,cuong` to reproduce the 3 folders above without re-running Nghia's grids):
  ```bash
  cd split-inference/team_eval
  # Quick single-fold check (car, all team policies)
  $SPLIT_VENV/bin/python run_all_policies.py --folds car --profile-set monotonic --timeout-local-finish --drop-row0
  # 6-fold LOMO (Exp 1 & Exp 2, Kyuhee + Cuong)
  $SPLIT_VENV/bin/python run_all_policies.py --folds all --profile-set monotonic --timeout-local-finish --drop-row0 --owners kyuhee,cuong
  $SPLIT_VENV/bin/python run_all_policies.py --folds all --profile-set monotonic --drop-row0 --owners kyuhee,cuong
  # 30-fold LOMO + 70/30 (5 seeds x 6 modes, Exp 1, Kyuhee + Cuong)
  $SPLIT_VENV/bin/python run_all_policies.py --lomo-7030 0,1,2,3,4 --profile-set monotonic --timeout-local-finish --drop-row0 --owners kyuhee,cuong
  ```
- Open the 4 Hz 5-row live cut visualizer:
  `split-inference/split_inference_4hz_visualizer.html`
