# Experiment Protocol & Design Decisions

This document records the exact, frozen experimental protocol used across all official runs in this repository.

---

## 1. Frozen Profiles & Hardware Assumptions

- **Frozen profiles (both layouts included by default):**
  - `profiles/nchw/{mobilenet_v3_large,resnet18}.json` (monotonic per-stage minima measured on Apple M5, PyTorch 2.8.0, fp32, NCHW, 4 threads, timestamp `2026-12-07T21:36:17`):
    - `mobilenet_v3_large`: `all_local = 40.753 ms` (`1018.8 ms` at 25x device slowdown).
    - `resnet18`: `all_local = 5.531 ms` (`138.3 ms` at 25x device slowdown).
  - `profiles/nhwc/{mobilenet_v3_large,resnet18}.json` (monotonic per-stage minima measured on Apple M5, PyTorch 2.8.0, fp32, NHWC `channels_last`, 4 threads, timestamp `2026-12-08T19:21:45`):
    - `mobilenet_v3_large`: `all_local = 89.943 ms` (`2248.6 ms` at 25x device slowdown).
    - `resnet18`: `all_local = 5.291 ms` (`132.3 ms` at 25x device slowdown).
- **Layout selection:** Pass `--layout nchw` (default) or `--layout nhwc`.
- **Re-profiling on new hardware:** Optional via `src/profiling/build_monotonic_profile.py`; never invoked by default so evaluation results are bit-for-bit reproducible on any CPU/OS.
- **Scenario scaling (default):** `--ds 25.0 --ts 40.0` (25x slower edge device, 40x faster server).

---

## 2. Dataset & `LOMO + 70/30` Split Protocol

- **Dataset:** 40 Belgian 4G/LTE traces (`data/traces/report_*.csv`). Synthetic traces, 5G datasets, and white-noise stress traces are excluded from the main report and deferred to Future Work.
- **Row 0 stripping (`no_row0`):** Enabled by default (`drop_row0=True`) because 29/40 Belgian traces exhibit TCP slow-start throughput drops at `t = 0`.
- **Per-mode file counts and 70/30 stratification (`k_test = max(1, round(0.3 * n))`):**

| Mobility Mode | Total Traces | Train (70%) | Test (30%) | Eligible as Unseen-Mode Fold? |
|---|---:|---:|---:|---|
| `bicycle` | 2 | 1 (50.0%) | 1 (50.0%) | **No** (excluded by default: only 2 traces) |
| `bus` | 11 | 8 (72.7%) | 3 (27.3%) | Yes |
| `car` | 8 | 6 (75.0%) | 2 (25.0%) | Yes |
| `foot` | 8 | 6 (75.0%) | 2 (25.0%) | Yes |
| `train` | 3 | 2 (66.7%) | 1 (33.3%) | Yes |
| `tram` | 8 | 6 (75.0%) | 2 (25.0%) | Yes |
| **Total** | **40** | **29** | **11** | **5 unseen modes x 5 seeds = 25 folds** |

- **Fold construction (`--split-mode lomo7030 --seeds 0,1,2,3,4`):**
  - For each seed `s in {0..4}`, hold out the stratified 30% subset across all 6 modes (`bicycle` stays 1 train / 1 test in the seen-mode pool).
  - For each target unseen mode `f in {bus, car, foot, train, tram}`:
    - **Test set** = 100% of traces in mode `f` (**unseen mode**) + held-out 30% of all other 5 modes (**seen-mode 30%**).
    - **Training set** = remaining 70% of the other 5 modes (**zero overlap with test**).
- **Reporting:** Both the full pooled aggregate across all 25 folds and per-mode breakdowns (highlighting the best-performing non-bicycle mode) are exported in `summary_overall.csv` and `report.md`.

---

## 3. Unified Runtime Mechanisms & Baselines

- **RTT handling:** Clear known input per request. If a trace CSV includes an `rtt_ms` column, per-step RTT is read directly from the file; otherwise, `--rtts 5,20,50` ms is swept externally.
- **Timeout + local finish (Clause 5):** Enabled by default (`timeout_on=True`, `timeout_local_finish=True`). Wire transfer exceeding `max(250 ms, 2.5 * T_all_local)` aborts and completes the remaining device work `max(0, T_all_local - T_dev)` locally.
- **Probing:** Real-inference probe at `sc.probe_cut` (minimum wire bytes: `features7_13` = 89.5 KB for MobileNetV3, `layer4` = 102.1 KB for ResNet-18), fully priced in latency metrics.
- **Tuning rule:** Separated by model and by memory layout, pooled across all RTTs (`5, 20, 50 ms`), minimizing pooled training mean latency (`mean_ms`).
- **Static baselines:**
  - `best_fixed(train)`: single fixed cut minimizing training mean latency on that fold for each RTT (causal, zero test leakage).
  - `best_fixed(hindsight)`: single fixed cut minimizing total latency on each individual test trace for each RTT (non-causal static upper benchmark).
- **Parameter & model state persistence:** Every evaluation writes both `tuned.json` (selected hyperparameters) and `model_states.json` (fitted quantile edges and conditional bandwidth/slowness tables) so frozen policies can be reloaded directly without re-tuning.

---

## 4. Official Ablation Suite (`src/evaluation/run_ablations.py`)

| ID | Ablation | Setting Delta vs Official | Purpose |
|---|---|---|---|
| **A1** | `A1_no_probe` | `--disable-probe` (`probe_every = 0`) | Demonstrates `all_local` blindness without probing. |
| **A2** | `A2_no_timeout` | `--no-timeout` | Demonstrates unbounded outage tail latency without timeout protection. |
| **A3** | `A3_no_local_finish` | `--no-local-finish` | Compares aborted/dropped requests vs guaranteed local completion (Clause 5). |
| **A4** | `A4_switch_cost` | `--switch-cost C`, `C in {0, 5, 10, 20, 50}` ms | Tests robustness under realistic partition reload costs (measured 6–14 ms) on the exact same 2026-12-07 profile. |
| **A5** | `A5_w_sweep` | `exp_tmo` with fixed `w in {0.0, 0.05, 0.10, 0.15, 0.20}` | Design-sensitivity Pareto curve (Mean vs p99). `w` is a fixed risk-aversion preference, **not** tuned on the test set. |
