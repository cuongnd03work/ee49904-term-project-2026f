# Brief 2 (Split Inference) — Extension A: Adaptive Split Policy (Nghia's Branch)

**Author:** Dai Nghia Tran (`20268235`)  
**Team:** Dai Nghia Tran, Duc Cuong Nguyen, Kyuhee Bak — KAIST EE49904 (Fall 2026)  
**Branch:** `Nghia`

---

## 1. What Is Included in This Branch

This branch provides a clean, self-contained implementation of our **two adaptive split inference controllers** alongside a **Unified 6-Fold LOMO Benchmark** comparing **all team policies** (Kyuhee, Cuong, and Nghia) side-by-side on identical monotonic `ROSE` Q2 hardware profiles (`25x/40x`, `RTT ∈ {5, 20, 50} ms`, all 40 Belgian 4G/LTE traces):

1. **Priority 1 — `AdaptivePolicy` (`adaptive_p1`, White-Box):**
   - Log-space Online Bayesian Changepoint Detection (`BOCPD`, via `bayesian-changepoint 1.2.2` with verified pure-NumPy fallback) + Dual-Speed Log-EMA + Monotonic Q2 `CostModel` + Relative Hysteresis + SLA Filter + Safe Fallback with exponential-backoff min-payload probing.
   - Code: `src/policy/{cost_model,link_monitor,bocpd_estimator,decision_engine,fallback_controller,adaptive_policy}.py`
2. **Priority 2 — `NonStationaryANSPolicy` (`ans_ns`, Black-Box — 0% Edge Profile Required!):**
   - Discounted Ridge-LinUCB over 3D client-only features (`[1, payload_bytes, tail_proxy]`) + Residual-BOCPD drift reset + Safe Fallback. Requires zero edge-server profiling and adapts online even when edge latency is unknown or non-stationary.
   - Code: `src/policy/{bandit_features,bandit_estimator,bandit_policy}.py`
3. **Unmodified Teammate Policies via Thin Causal Adapter:**
   - `src/teammate_policies/adaptive_policies.py`: verbatim unmodified copy of Kyuhee's (`last`, `ema`, `hm`, `robust_hm`) and Cuong's (`exp_lat`, `exp_lat_cvar`) policies.
   - `src/teammate_policies/adapter.py`: `TeammatePolicyAdapter(BaseSplitPolicy)` running all teammate policies inside the exact same `ScenarioModelEnv` and `ROSE` Q2 `CostModel` with strict causality and full support for both `hard_timeout=True` and `hard_timeout=False`.
4. **Unified 6-Fold LOMO Benchmark Runner & Verified `ROSE` Results:**
   - Runner: `src/run_unified_lomo_benchmark.py` (Single-Pass Stage-1 cache extracting all 4 tuning scopes `M1..M4`: `{per_model, shared_model} × {pooled_rtt, per_rtt}` + full `3×3` Cross-RTT matrix).
   - Verified `ROSE` Q2 profiles: `results/profiles/{resnet18,mobilenet_v3_large}_nchw_profile.json`.
   - Verified `ROSE` Primary (`no_row0__tmo_on`) outputs: `results/unified_lomo_ds25_ts40/no_row0__tmo_on/`.
   - Team Results & Deployment Ranking Report: `docs/UNIFIED_6FOLD_LOMO_TEAM_RESULTS_AND_RANKING.md`.

---

## 2. Exact Verification, Primary Run & Ablation Commands

Run all commands from inside `split-inference/` (with `torch`, `numpy`, and `bayesian-changepoint` installed in the active Python environment):

```bash
cd split-inference
```

### 2.1 Unit & Integration Tests (All 20 Tests)
```bash
python -m unittest discover -s tests -t . -v
```

### 2.2 Fast Local Smoke Test (1 Fold `car`, 2 RTTs, Reduced Grid, ~2 min)
```bash
python -m src.run_unified_lomo_benchmark \
    --row0-modes no_row0 --timeout-modes true \
    --folds car --rtts 5,20 --fast-grid --workers 4 \
    --out-dir results/_smoke_unified_lomo
```

### 2.3 Primary Experiment Command (Exact Command Executed on `ROSE`, ~90 min on 16 cores)
Evaluates **all 13 policies** across **all 6 LOMO folds (40 Belgian 4G traces)**, **2 models**, **3 RTTs (`5, 20, 50 ms`)**, and **all 4 tuning scopes (`M1..M4`)** under the Primary setting (`no_row0` + `hard_timeout=True`), writing to `results/unified_lomo_ds25_ts40/no_row0__tmo_on/`:
```bash
mkdir -p results/logs
EE_SPLIT_THREADS=4 taskset -c 0-15 python -m src.run_unified_lomo_benchmark \
    --row0-modes no_row0 --timeout-modes true \
    --models resnet18,mobilenet_v3_large \
    --rtts 5,20,50 \
    --device-slowdown 25.0 --tail-speedup 40.0 \
    --workers 16 \
    --tune-bocpd-backend numpy \
    --eval-bocpd-backend auto \
    --out-dir results/unified_lomo_ds25_ts40 \
    2>&1 | tee results/logs/run_rose_unified_lomo_primary.log
```

### 2.4 Full 4-Variant Matrix Command (Primary + All 3 Ablations in One Run)
Runs all 4 `(row0_mode, hard_timeout)` combinations (`no_row0__tmo_on`, `no_row0__tmo_off`, `keep_row0__tmo_on`, `keep_row0__tmo_off`) and automatically generates `results/unified_lomo_ds25_ts40/CROSS_VARIANT_SUMMARY.md`:
```bash
mkdir -p results/logs
EE_SPLIT_THREADS=4 taskset -c 0-15 python -m src.run_unified_lomo_benchmark \
    --row0-modes no_row0,keep_row0 \
    --timeout-modes true,false \
    --models resnet18,mobilenet_v3_large \
    --rtts 5,20,50 \
    --device-slowdown 25.0 --tail-speedup 40.0 \
    --workers 16 \
    --tune-bocpd-backend numpy \
    --eval-bocpd-backend auto \
    --out-dir results/unified_lomo_ds25_ts40 \
    2>&1 | tee results/logs/run_rose_unified_lomo_ds25_ts40_all4.log
```

### 2.5 Individual Ablation Study Commands
Each variant writes to its own isolated subfolder under `results/unified_lomo_ds25_ts40/` without overwriting `no_row0__tmo_on`:

- **Ablation A — Hard-Timeout Disabled (`hard_timeout=False`, matching the original no-timeout simulator):**
```bash
EE_SPLIT_THREADS=4 taskset -c 0-15 python -m src.run_unified_lomo_benchmark \
    --row0-modes no_row0 --timeout-modes false \
    --models resnet18,mobilenet_v3_large \
    --rtts 5,20,50 \
    --device-slowdown 25.0 --tail-speedup 40.0 \
    --workers 16 \
    --tune-bocpd-backend numpy \
    --eval-bocpd-backend auto \
    --out-dir results/unified_lomo_ds25_ts40 \
    2>&1 | tee results/logs/run_rose_unified_lomo_tmo_off.log
```

- **Ablation B — Startup Artifact Sensitivity (`keep_row0`, preserving raw `t = 0` TCP slow-start ticks):**
```bash
EE_SPLIT_THREADS=4 taskset -c 0-15 python -m src.run_unified_lomo_benchmark \
    --row0-modes keep_row0 --timeout-modes true,false \
    --models resnet18,mobilenet_v3_large \
    --rtts 5,20,50 \
    --device-slowdown 25.0 --tail-speedup 40.0 \
    --workers 16 \
    --tune-bocpd-backend numpy \
    --eval-bocpd-backend auto \
    --out-dir results/unified_lomo_ds25_ts40 \
    2>&1 | tee results/logs/run_rose_unified_lomo_keep_row0.log
```

---

## 3. Headline Results (`ROSE`, 6-Fold LOMO, 40 Belgian 4G Traces, `no_row0__tmo_on`, 3-RTT Average)

Full per-RTT, per-mode, `M1..M4`, `3×3` Cross-RTT tables, and deployment rankings are in [`docs/UNIFIED_6FOLD_LOMO_TEAM_RESULTS_AND_RANKING.md`](docs/UNIFIED_6FOLD_LOMO_TEAM_RESULTS_AND_RANKING.md):

| Policy | Model | 3-RTT Mean (ms) | **p95 / p99 (ms)** | **Miss%** | **Sw/100** | Replan p99 (us) | Wins vs BF(train) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`adaptive_p1` (Ours, White-Box)** | `resnet18` | 283.12 | **605.0 / 1308.8** | **4.82%** | 5.36 | 655.8 | **40/40** |
| **`ans_ns` (Ours, Black-Box 0% Edge)** | `resnet18` | 283.04 | 620.1 / 1453.4 | 5.22% | 5.65 | 832.2 | **40/40** |
| `ema` (Kyuhee) | `resnet18` | **280.54** | 635.4 / 1514.0 | 5.34% | **3.65** | **7.5** | **40/40** |
| `exp_lat` (Cuong) | `resnet18` | 320.15 | 715.3 / 1514.0 | 12.57% | 27.41 | 9.0 | 39–40/40 |
| **`adaptive_p1` (Ours, White-Box)** | `mobilenet_v3_large` | 232.32 | **396.8 / 816.2** | **4.15%** | 10.06 | 589.2 | **40/40** |
| **`ans_ns` (Ours, Black-Box 0% Edge)** | `mobilenet_v3_large` | 243.99 | 432.6 / 993.6 | 6.38% | **8.66** | 720.6 | **40/40** |
| `ema` (Kyuhee) | `mobilenet_v3_large` | **231.39** | **396.8** / 959.6 | 4.16% | 16.22 | **7.4** | **40/40** |
| `exp_lat` (Cuong) | `mobilenet_v3_large` | 246.46 | 410.0 / 995.3 | 6.11% | 48.17 | 7.6 | 39–40/40 |
