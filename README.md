# EE49904 Brief 2 — Adaptive Split Inference (Extension A)

**Team Station `S1-2` (Fall 2026):** Duc Cuong Nguyen, Dai Nghia Tran, Kyuhee Bak

Reproducible codebase for **Brief 2 (Split Inference)** covering **Q1** (analytical regime boundaries and layout sensitivity), **Q2** (model vs live harness parity and switch cost), **Extension A** (timeout-aware probabilistic adaptive split policies evaluated under `LOMO + 70/30` on 40 Belgian 4G/LTE traces), and **Q3** (AI-native system co-design proposal).

---

## 1. Repository Structure

```text
.
├── README.md                              # Reproduction & server execution guide
├── AI_USE_DISCLOSURE.md                   # Required generative-AI disclosure
├── NOTICE.md
├── requirements.txt
├── run_reproduce.py                       # One-command reproduction entrypoint
├── starter/                               # Unmodified course starter kit
├── data/traces/                           # 40 Belgian 4G/LTE traces (report_*.csv)
├── profiles/
│   ├── nchw/                              # Frozen monotonic Apple M5 NCHW profiles (2026-12-07)
│   └── nhwc/                              # Ready for frozen NHWC profiles (--layout nhwc)
├── src/
│   ├── profiling/build_monotonic_profile.py   # Optional re-profiling on a new machine
│   ├── policies/
│   │   ├── cost_model.py                  # Unified latency, timeout+local-finish, per-step RTT
│   │   └── cuong_policies.py              # exp_lat, exp_lat_cvar, exp_tmo (+ state serialization)
│   └── evaluation/
│       ├── metrics.py                     # All metrics matching docs/METRICS_GUIDE.md
│       ├── run_eval.py                    # Main LOMO+70/30 & LOMO evaluator
│       ├── run_ablations.py               # Ablation suite A1–A5
│       └── run_q1_regimes.py              # Exact Q1 regime boundary solver
├── results/
│   └── q1_q2/                             # Preserved Q1/Q2 live parity & switch-cost evidence
├── docs/
│   ├── METRICS_GUIDE.md                   # Exact formulas & definitions of every metric
│   ├── EXPERIMENT_PROTOCOL.md             # Frozen protocol, 70/30 counts, clauses, ablations
│   └── Q1_Q2_Q3_NOTES.md                  # Q1/Q2/Q3 synthesis & 7-slide workshop outline
└── tests/
    └── test_sanity.py                     # Unit tests (leakage, monotonicity, timeout, state reload)
```

---

## 2. Quickstart on Any New Machine (Frozen Profiles by Default)

> **Important:** By default, **every evaluation command uses the frozen profiles stored in `profiles/<layout>/`** so results are identical across laptops and Linux servers regardless of host CPU speed. Simulator evaluation and unit tests require **Python 3.10+ stdlib only** (no GPU or PyTorch required unless you explicitly re-profile hardware).

### Step 1 — Clone & verify environment
```bash
git clone https://github.com/cuongnd03work/ee49904-term-project-2026f.git
cd ee49904-term-project-2026f
python3 --version   # Python 3.10+
```

### Step 2 — Run sanity tests (~1 second)
```bash
python3 -m unittest discover -s tests -v
```

### Step 3 — Fast smoke test (~10 seconds, 1 fold `car`, seed 0)
```bash
python3 run_reproduce.py --stage smoke
```
Outputs are written to `results/smoke_check/` (`report.md`, `summary_overall.csv`, `summary_by_fold.csv`, `per_trace_results.csv`, `tuned.json`, `model_states.json`, `run_config.json`, `run.log`).

---

## 3. Running Official Experiments on a Server (Linux / `ROSE`)

All defaults match the frozen team protocol:
- **Profiles:** `profiles/nchw/` (frozen 2026-12-07 Apple M5 monotonic profiles; pass `--layout nhwc` once NHWC profiles are placed in `profiles/nhwc/`)
- **Scenario:** `--ds 25.0 --ts 40.0`
- **Traces:** 40 Belgian 4G/LTE traces with **row 0 dropped by default** (`no_row0`)
- **RTT:** reads per-step `rtt_ms` directly from trace CSV if present; otherwise sweeps `5, 20, 50 ms`
- **Timeout:** ON with local finish by default (`max(250 ms, 2.5 * T_all_local)`)
- **Split:** `LOMO + 70/30` across 5 seeds (`0..4`) × 5 non-bicycle modes (`bus, car, foot, train, tram`) = **25 folds** (`bicycle` stays 1 train / 1 test in the 70/30 seen-mode pool)
- **Policies:** `exp_lat`, `exp_lat_cvar`, `exp_tmo` + `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`

### Recommended server execution commands
```bash
# 1. Exact Q1 regime boundaries (< 1 s) -> results/q1_q2/q1_boundaries_frozen.md
python3 run_reproduce.py --stage q1

# 2. Official Main Evaluation (25 folds, both models, NCHW) -> results/main_lomo7030_nchw/
python3 run_reproduce.py --stage main --layout nchw --workers 8

# 3. Official Ablation Suite (A1 no-probe, A2 no-timeout, A3 no-local-finish,
#    A4 switch-cost C=0/5/10/20/50, A5 w-sweep) -> results/ablations/nchw/
python3 run_reproduce.py --stage ablations --layout nchw --workers 8

# Or run the entire suite in one command:
python3 run_reproduce.py --stage all --layout nchw --workers 8
```

### Useful targeted commands
```bash
# Run a single best-performing mode (e.g., car or train) across all 5 seeds:
python3 src/evaluation/run_eval.py --layout nchw --modes car --seeds 0,1,2,3,4 --workers 8

# Run specific ablations only (e.g., A4 switch-cost and A5 w-sweep):
python3 src/evaluation/run_ablations.py --layout nchw --which A4,A5 --workers 8

# Run NHWC once profiles/nhwc/{mobilenet_v3_large,resnet18}.json are added:
python3 run_reproduce.py --stage all --layout nhwc --workers 8
```

---

## 4. Understanding Output Files

Every run writes a self-contained directory containing:

| File | Description |
|---|---|
| `report.md` | Human-readable Markdown summary: overall pooled table, unseen vs seen-30% breakdown, per-mode comparison + best non-bicycle mode spotlight, complete cut-point selection counts/percentages, and `best_fixed` cut distribution. |
| `summary_overall.csv` | Aggregated metrics across `all_folds`, `unseen_mode`, `seen_mode_30`, `mode:<m>`, and `seed:<s>` (both pooled and per-RTT), including JSON cut counts and shares. |
| `summary_by_fold.csv` | Per-fold pooled metrics and selected hyperparameters. |
| `per_trace_results.csv` | Per-trace metrics for every `(model, layout, fold, trace, rtt, policy)` including `best_fixed_train_cut`, `best_fixed_hindsight_cut`, `cuts_count_json`, and `cuts_pct_json`. |
| `tuned.json` | Selected hyperparameters (`n_bins`, `tail_weight`, `probe_every`), `best_fixed_train`, and exact train/test trace lists per fold. |
| `model_states.json` | Fitted quantile bin edges and conditional distributions per fold/policy for instant zero-refit reloading. |
| `run_config.json` & `run.log` | Exact CLI flags, profile SHA-256 checksums, git commit hash, and full console log. |

See [`docs/METRICS_GUIDE.md`](docs/METRICS_GUIDE.md) for exact mathematical definitions of every metric and [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md) for full protocol details.

---

## 5. Optional: Re-Profiling on a New Device

Only needed if you want to measure new stage latencies on different hardware (requires PyTorch & torchvision; see `requirements.txt`):

```bash
python3 src/profiling/build_monotonic_profile.py --layout nchw --threads 4 --repeats 20
python3 src/profiling/build_monotonic_profile.py --layout nhwc --threads 4 --repeats 20
```
