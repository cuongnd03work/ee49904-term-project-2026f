# EE49904 Brief 2 — Adaptive Split Inference (Extension A)

**Team Station `S1-2` (Fall 2026):** Duc Cuong Nguyen, Dai Nghia Tran, Kyuhee Bak

Reproducible codebase for **Brief 2 (Split Inference)** covering **Q1** (analytical regime boundaries and layout sensitivity), **Q2** (model vs live harness parity and switch cost), **Extension A** (timeout-aware probabilistic adaptive split policies evaluated under `LOMO + 70/30` on 40 Belgian 4G/LTE traces), and **Q3** (AI-native system co-design proposal).

---

## 1. Repository Structure

```text
.
├── README.md                              # Setup, reproduction guide, and output overview
├── AI_USE_DISCLOSURE.md                   # Required generative-AI disclosure
├── NOTICE.md
├── requirements.txt                       # Optional PyTorch dependencies (starter kit & re-profiling)
├── run_reproduce.py                       # One-command reproduction entrypoint
├── starter/                               # Unmodified course starter kit (see starter/README.md)
├── data/traces/                           # 40 Belgian 4G/LTE traces (report_*.csv)
├── profiles/
│   ├── nchw/                              # Frozen monotonic Apple M5 NCHW profiles (2026-12-07)
│   └── nhwc/                              # Frozen monotonic Apple M5 NHWC profiles (2026-12-08)
├── src/
│   ├── profiling/
│   │   └── build_monotonic_profile.py     # Optional per-stage re-profiling on a new device
│   ├── policies/
│   │   ├── cost_model.py                  # Unified latency, timeout+local-finish, per-step RTT
│   │   └── cuong_policies.py              # exp_lat, exp_lat_cvar, exp_tmo (+ state serialization)
│   ├── evaluation/
│   │   ├── metrics.py                     # All evaluation metrics (see docs/METRICS_GUIDE.md)
│   │   ├── run_eval.py                    # Main LOMO+70/30 & LOMO evaluator
│   │   ├── run_ablations.py               # Ablation suite A1–A5
│   │   └── run_q1_q2_regimes.py           # Exact Q1 boundaries (paper model + frozen profile) and Q2 item 4 corrections
│   └── ui/
│       ├── server.py                      # Zero-dependency offline HTTP server
│       ├── runner.py                      # Single-trace & custom-CSV simulation backend
│       └── static/                        # Offline HTML/CSS/JS Workshop workbench
├── scripts/
│   ├── prepare_belgian_traces.py          # Converts raw Belgian 4G/LTE logs into CSV traces
│   ├── report_numbers.py                  # Computes auxiliary statistics cited in the final report
│   ├── measure_partition_switch.py        # Measures preload/reload/script partition switch costs
│   └── q2_live/                           # Unmodified split_serve.py live-harness sweep scripts
├── figures/
│   └── make_figures.py                    # Reproduces Fig. 1 (fig1_q1_envelope.pdf/png) from frozen NCHW profiles
├── results/
│   ├── q1_q2/                             # Exact Q1 boundaries, Q2 item 4 corrections, Q2 live records (q2_live_runs/), live parity, switch-cost measurements
│   ├── main_lomo7030_nchw/                # Official 25-fold LOMO+70/30 results (NCHW)
│   └── main_lomo7030_nhwc/                # Official 25-fold LOMO+70/30 results (NHWC)
├── docs/
│   ├── METRICS_GUIDE.md                   # Exact formulas & definitions of every metric
│   ├── EXPERIMENT_PROTOCOL.md             # Frozen protocol, 70/30 counts, clauses, ablations
│   ├── Q1_Q2_Q3_NOTES.md                  # Q1/Q2/Q3 synthesis & 7-slide workshop outline
│   └── UI_DESIGN_PLAN.md                  # Offline Workshop UI architecture & feature guide
└── tests/
    └── test_sanity.py                     # Unit tests (monotonicity, leakage, timeout, state parity, UI)
```

---

## 2. Environment Setup

> **Default Frozen Profiles:** Every evaluation and ablation command loads the frozen monotonic profiles in `profiles/nchw/` and `profiles/nhwc/` by default, so all simulator results are bit-for-bit reproducible on any machine (Linux, macOS, or Windows) regardless of host CPU speed.

### Option A — Reproducing Official Evaluations, Ablations, Q1, & Tests (Python Stdlib Only)
The entire evaluation, ablation, Q1 regime solver, and unit-test suite requires **Python 3.10+ standard library only** (no GPU or PyTorch installation needed):

```bash
git clone https://github.com/cuongnd03work/ee49904-term-project-2026f.git
cd ee49904-term-project-2026f

# Create and activate a clean virtual environment (optional but recommended)
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\Activate.ps1     # Windows PowerShell

python3 --version                # Confirm Python 3.10+
```

### Option B — Running the Original Course Starter Kit (`starter/`) or Hardware Re-Profiling
If you want to run the unmodified course starter kit (`split_bench.py`, `split_serve.py`, `smoke_test.sh`) or measure new profiles on a different machine, install PyTorch and torchvision:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

To run the original course starter kit directly (benchmarking, live loopback harness, and starter smoke test), follow the official instructions in [`starter/README.md`](starter/README.md).

---

## 3. Quick Verification

```bash
# 1. Run all sanity & reproducibility unit tests (~1 s)
python3 -m unittest discover -s tests -v

# 2. Fast end-to-end smoke check (1 fold: car, seed 0, MobileNetV3, ~15–30 s)
python3 run_reproduce.py --stage smoke
```

---

## 4. Reproducing All Official Experiments

All commands default to the frozen team protocol:
- **Profiles:** Frozen monotonic Apple M5 profiles for both `nchw` (`profiles/nchw/`, measured `2026-12-07`) and `nhwc` (`profiles/nhwc/`, measured `2026-12-08`)
- **Scenario:** `--ds 25.0 --ts 40.0` (25x device slowdown / 40x server tail speedup)
- **Traces:** 40 Belgian 4G/LTE traces with **row 0 dropped by default** (`no_row0`)
- **RTT:** Reads per-step `rtt_ms` directly from trace CSV when present; otherwise sweeps `5, 20, 50 ms`
- **Timeout:** Enabled with local finish by default (`max(250 ms, 2.5 * T_all_local)`)
- **Split:** `LOMO + 70/30` across 5 seeds (`0..4`) × 5 non-bicycle modes (`bus, car, foot, train, tram`) = **25 folds** (`bicycle` remains 1 train / 1 test in the 70/30 seen-mode pool)
- **Policies:** `exp_lat`, `exp_lat_cvar`, `exp_tmo` alongside `oracle`, `best_fixed(train)`, and `best_fixed(hindsight)`

### Full reproduction commands (adjust `--workers` to your CPU core count)
```bash
# 1. Exact Q1 regime boundaries for both NCHW and NHWC, plus Q2 item 4 (< 1 s)
#    -> results/q1_q2/q1_boundaries_frozen.md  (frozen profile, as used by the policy evaluation)
#    -> results/q1_q2/q1_q2_item4.md           (Q1 paper model without ser/deser/header, then each measured
#                                               Q2 term added: header, ser/deser, transfer overhead, RTT
#                                               overshoot, NHWC, compute-gap sensitivity)
python3 run_reproduce.py --stage q1

# 2. Official Main Evaluation (25 folds, both models)
#    -> results/main_lomo7030_nchw/ and results/main_lomo7030_nhwc/
#    results/main_lomo7030_nchw/ was run on the Apple M5 used in the report, so its decision
#    times (decide_us_*) are the ones the report cites; all other metrics are deterministic
#    and identical on any machine.
python3 run_reproduce.py --stage main --layout nchw --workers 8
python3 run_reproduce.py --stage main --layout nhwc --workers 8

# 3. Official Ablation Suite (A1 no-probe, A2 no-timeout, A3 no-local-finish,
#    A4 switch-cost C=0/5/10/20/50, A5 w-sweep)
#    -> results/ablations/nchw/ and results/ablations/nhwc/
python3 run_reproduce.py --stage ablations --layout nchw --workers 8
python3 run_reproduce.py --stage ablations --layout nhwc --workers 8

# Or run Q1 + Main + Ablations for a layout in one command:
python3 run_reproduce.py --stage all --layout nchw --workers 8
python3 run_reproduce.py --stage all --layout nhwc --workers 8
```

### Targeted commands
```bash
# Run a single unseen mode (e.g., car or train) across all 5 seeds.
# The report's car-held-out columns (Table IV, R5) come from this run:
#    -> results/main_lomo7030_nchw_car/
python3 src/evaluation/run_eval.py --layout nchw --modes car --seeds 0,1,2,3,4 --workers 8 --out results/main_lomo7030_nchw_car

# Run specific ablations only (e.g., A4 switch-cost and A5 w-sweep):
python3 src/evaluation/run_ablations.py --layout nchw --which A4,A5 --workers 8
python3 src/evaluation/run_ablations.py --layout nhwc --which A4,A5 --workers 8
```

---

## 5. Output Files

Every evaluation writes a self-contained output directory:

| File | Description |
|---|---|
| `report.md` | Markdown evaluation summary: overall pooled table, unseen vs seen-30% breakdown, per-mode comparison + best non-bicycle mode spotlight, cut-point selection counts/percentages, and `best_fixed` cut distribution. |
| `summary_overall.csv` | Aggregated metrics across `all_folds`, `unseen_mode`, `seen_mode_30`, `mode:<m>`, and `seed:<s>` (both pooled and per-RTT), including JSON cut counts and shares. |
| `summary_by_fold.csv` | Per-fold pooled metrics and tuned hyperparameters. |
| `per_trace_results.csv` | Per-trace metrics for every `(model, layout, fold, trace, rtt, policy)` including `best_fixed_train_cut`, `best_fixed_hindsight_cut`, `cuts_count_json`, and `cuts_pct_json`. |
| `tuned.json` | Selected hyperparameters (`n_bins`, `tail_weight`, `probe_every`), `best_fixed_train`, and exact train/test trace lists per fold. |
| `model_states.json` | Fitted quantile bin edges and conditional distributions per fold/policy for instant zero-refit reloading. |
| `run_config.json` & `run.log` | Exact CLI flags, profile SHA-256 checksums, git commit hash, and full execution log. |

See [`docs/METRICS_GUIDE.md`](docs/METRICS_GUIDE.md) for exact mathematical definitions of every metric and [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md) for the complete protocol.

---

## 6. Interactive Offline Workshop UI

Launch the self-contained, 100% offline web workbench (Python standard library only, no external CDNs) to test any of the 40 Belgian 4G/LTE traces or upload a custom CSV trace, animate DNN split decisions step by step, inspect cut-point usage distributions and latency CDFs, and browse official saved results:

```bash
python3 -m src.ui.server --host 127.0.0.1 --port 8080
# Open http://127.0.0.1:8080 in your browser
```

When official main results (`results/main_lomo7030_<layout>/model_states.json`) are present, the UI automatically loads a frozen fold in which the selected trace was held out as test (zero leakage); otherwise it performs an on-the-fly leak-free fit on the remaining traces. See [`docs/UI_DESIGN_PLAN.md`](docs/UI_DESIGN_PLAN.md) for full UI architecture details.

---

## 7. Report Figures & Auxiliary Statistics

```bash
# 1. Print all auxiliary statistics cited in the report (Python stdlib only, < 1 s)
python3 scripts/report_numbers.py

# 2. Regenerate Figure 1 (`figures/fig1_q1_envelope.{pdf,png}`, requires matplotlib)
python3 figures/make_figures.py
```

---

## 8. Optional: Re-Profiling, Q2 Live Sweeps, & Switch-Cost Measurement on a New Device

Only needed if you wish to re-measure hardware timings on a different machine (requires Option B environment with PyTorch):

```bash
python3 src/profiling/build_monotonic_profile.py --layout nchw --threads 4 --repeats 20
python3 src/profiling/build_monotonic_profile.py --layout nhwc --threads 4 --repeats 20
python3 scripts/q2_live/run_q2_live.py
python3 scripts/q2_live/run_q2_extra.py --high-bws "" --rep-bws 1,5,10,25,50,100 --repeats 5
python3 scripts/measure_partition_switch.py --models mobilenet_v3_large,resnet18 --n 15
```
