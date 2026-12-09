# Final Submission Master Plan & Handbook (EE49904 Brief 2 — Split Inference)

> **Purpose:** Team-aligned master plan covering all 14 technical requirements and the 7-step execution workflow (`a → g`) to standardize our codebase, re-run all official experiments on the server, evaluate targeted mechanism upgrades on Cuong's policy family, build the offline interactive demo UI, and deliver a clean, **100% English** repository for the **Final Report (due 2026-12-09 23:59)** and **Workshop (2026-12-10 10:30, Station `S1-2`)**.

---

## Overview of the 7-Step Workflow (`a → g`)

| Step | Scope | Status | Key Deliverable |
|---|---|---|---|
| **`a`** | Draft master plan handbook, audit existing codebase, and lock all experimental settings | **Done** | This document (`FINAL_SUBMISSION_MASTER_PLAN_EN.md`) |
| **`b`** | Sync branch `Nghia` with latest `origin/Experiment` (`a96c928`), restructure repository cleanly to root, standardize flags/outputs/metrics/docs (100% English), verify bit-for-bit policy parity | **Done** (`a45aa2c`, 7/7 tests + 720-run parity PASS) | Clean root-level repository on branch `Nghia` |
| **`c`** | Finalize `README.md` (frozen profiles by default on any new machine) and server execution commands (Q1, Main, Ablations) | **Ready** *(waiting for NHWC monotonic profiles before launching full server run)* | `README.md` + `run_reproduce.py` |
| **`d`** | Run full experiments on server and compile complete, unabridged results into a structured Markdown report | Pending server run | `RESULTS_COMPLETE_REPORT.md` |
| **`e`** | Review server results and select promising mechanisms (probing, explicit fallback FSM, hysteresis, risk weight $w$) from Nghia & Kyuhee's baselines to improve Cuong's policy family | Pending Step `d` | Concrete upgrade proposal (`exp_tmo+` / `exp_lat+`) |
| **`f`** | Re-run and benchmark upgraded policies against the baseline versions: **keep only upgrades that measurably improve performance; otherwise revert to original** | Pending Step `e` | Before-vs-After comparison table |
| **`g`** | Draft detailed UI feature plan and implement a 100% offline interactive single-trace tester & Workshop demo UI | Pending Step `f` | `UI_DESIGN_PLAN.md` + `src/ui/` |

---

## Detailed Specification of All 14 Requirements

### 1. Frozen Profile Files (Default on All Machines, Re-Profiling Preserved)
- **Default behavior on any machine (laptop, Linux server `ROSE`, or instructor grading machine):** Always load pre-measured frozen monotonic Apple M5 profiles (`torch 2.8.0`, fp32, 4 threads) from `profiles/`:
  - `profiles/nchw/`: Cuong's latest monotonic profile measured on `2026-12-07T21:36:17` (`mobilenet_v3_large.json`: `all_local = 40.753 ms` → `1,018.8 ms` at 25x; `resnet18.json`: `all_local = 5.531 ms` → `138.3 ms` at 25x). Verified strictly monotonic and additive (`dev_ms + remote_ms == all_local`).
  - `profiles/nhwc/`: Directory and CLI (`--layout nhwc`) already wired so Cuong's NHWC monotonic profiles can be dropped in directly with zero code changes.
- **Optional hardware re-profiling preserved:** `src/profiling/build_monotonic_profile.py` (supporting both `--layout nchw` and `--layout nhwc` via `starter/splitlib.py`) remains in the repository so anyone can re-profile on a new device if desired.

---

### 2. Dataset & Fold-Splitting Protocol (Finalized)
- **Official dataset:** **40 Belgian 4G/LTE traces** (`data/traces/report_*.csv`) across 6 mobility modes (exact file counts verified on disk):

| Mobility Mode | Total Files | In 70/30 Pool: **Train (70%)** | In 70/30 Pool: **Test (30%)** | Eligible as Unseen-Mode Test Fold? |
|---|---:|---:|---:|---|
| `bicycle` | **2** | 1 (50.0%) | 1 (50.0%) | **Excluded** (only 2 files — too few samples) |
| `bus` | **11** | 8 (72.7%) | 3 (27.3%) | Yes |
| `car` | **8** | 6 (75.0%) | 2 (25.0%) | Yes |
| `foot` | **8** | 6 (75.0%) | 2 (25.0%) | Yes |
| `train` | **3** | 2 (66.7%) | 1 (33.3%) | Yes |
| `tram` | **8** | 6 (75.0%) | 2 (25.0%) | Yes |
| **Total** | **40** | **29** | **11** | Stratification rule: `k_test = max(1, round(0.3 * n))` |

- **Excluded from final report & repository:**
  - Synthetic traces, Lumos5G, Beyond5G, and other external sources → moved to **Future Work**.
  - White-noise stress trace (`random_0_100_10k.csv`) → removed from official evaluation and ablation suite.
- **Official split (`LOMO + 70/30`, 5 unseen modes `{bus, car, foot, train, tram}` × 5 seeds `0..4` = 25 folds):**
  - For each seed `s ∈ {0..4}`, hold out the stratified 30% subset across all 6 modes (`bicycle` stays **1 train / 1 test** in the seen-mode 70/30 pool).
  - For each target unseen mode `f ∈ {bus, car, foot, train, tram}`:
    - **Train:** remaining 70% of the other 5 modes (strictly zero overlap with test).
    - **Test:** 100% of traces in mode `f` (**unseen mode**) + held-out 30% of the other 5 modes (**seen-mode 30%**).
- **Reporting & final reproduction rule:**
  - During server evaluation (Steps `c–f`), rotate through all 5 eligible unseen-mode folds (`bus, car, foot, train, tram`) to identify the **best-performing fold configuration**, while **retaining the full pooled 25-fold aggregate option** so the team can decide how to present both in the final report.
  - Once finalized for submission, the default reproduction command can target the chosen fold configuration directly while keeping `--modes all` available to reproduce the full pooled evaluation.
  - **Policy focus:** Due to time constraints and prior team comparisons, we focus execution on **Cuong's policy family (`exp_lat`, `exp_lat_cvar`, `exp_tmo`) + 3 references (`oracle`, `best_fixed(train)`, `best_fixed(hindsight)`)**, then explore integrating strong mechanisms (timeout handling, probing, fallback, hysteresis) from Nghia and Kyuhee's baselines in Steps `e–f`.

#### How `best_fixed(train)` vs `best_fixed(hindsight)` Are Selected
- **`best_fixed(train)` (Causal static baseline — per fold, per RTT, zero test leakage):**
  - On the fold's **training traces**, evaluate every candidate static cut $c \in \mathcal{C}$ at RTT $r \in \{5, 20, 50\}$ ms and select the single cut minimizing total (mean) training latency:
    $$c^{\star}_{\text{train}}(r) = \arg\min_{c \in \mathcal{C}} \sum_{u \in \mathcal{D}_{\text{train}}} \sum_{t} L(c, B_{u,t}, r)$$
  - Apply that fixed cut $c^{\star}_{\text{train}}(r)$ across every test trace of the fold at RTT $r$. This is the primary causal baseline for **Gain vs `best_fixed(train)`**.
- **`best_fixed(hindsight)` (Non-causal static upper benchmark — per test trace, per RTT):**
  - On each individual **test trace** $u \in \mathcal{D}_{\text{test}}$ at RTT $r$, evaluate all fixed cuts in hindsight and pick the cut minimizing total latency on that specific trace:
    $$c^{\star}_{\text{hind}}(u, r) = \arg\min_{c \in \mathcal{C}} \sum_{t} L(c, B_{u,t}, r)$$
  - Because each trace can pick its own optimal static cut, this is a strong non-causal static benchmark used to compute **Static Regret**. Both `best_fixed_train_cut` and `best_fixed_hindsight_cut` are logged for every trace in `per_trace_results.csv`.

---

### 3. Complete Baseline Inventory (Verified from Code)

| Group | Policy Name | Author / Role | Summary Mechanism | Status in Step `c` |
|---|---|---|---|---|
| **Reference (3)** | `oracle` | Ref (Non-causal) | Clairvoyant lower bound knowing $B_t$ before deciding | **RUN** |
| | `best_fixed(train)` | Ref (Primary static) | Single best fixed cut on the fold's training traces | **RUN** |
| | `best_fixed(hindsight)` | Ref (Hindsight static) | Single best fixed cut per test trace in hindsight | **RUN** |
| | `fix:<split>` | Ref (Internal) | Individual static cuts (`input`, `features0_2`, ..., `all_local`) | Computed internally |
| **Cuong (3 — SELECTED)** | `exp_lat` | Cuong | Fugu-style conditional expected latency over $P(B_t \mid B_{t-1})$ ($w = 0.0$) | **RUN** |
| | `exp_lat_cvar` | Cuong | Risk-averse Mean + $\text{CVaR}_{95}$ on uncapped $1/B$ ($w = 0.10$) | **RUN** |
| | `exp_tmo` | Cuong | Timeout-aware piecewise $L_{\text{tmo}}$ + $\text{CVaR}_{95}$ ($w = 0.05$), $O(\log B)$ lookup (~0.2 µs) | **RUN** |
| **Kyuhee (4 + 1 Abl)** | `last` | Kyuhee | Last observed effective bandwidth $B_{t-1}$ | Reference only *(already benchmarked)* |
| | `ema` | Kyuhee | Exponential moving average ($\alpha \in \{0.1 \dots 0.9\}$) | Reference only |
| | `hm` | Kyuhee | Harmonic mean ($k \in \{5, 20\}$, FastMPC/FESTIVE) | Reference only |
| | `robust_hm` | Kyuhee | RobustMPC ($k = 5$) | Reference only |
| | `last+probe0` | Kyuhee (Ablation) | Zero-probing ablation showing `all_local` blindness | Replaced by `A1_no_probe` on Cuong's family |
| **Nghia (2 + 1 BL)** | `adaptive_p1` | Nghia | BOCPD + Dual-Speed EMA + Hysteresis + 3-State Fallback FSM | Reference only *(mechanisms studied in Steps `e–f`)* |
| | `ans_ns` | Nghia | Non-stationary Discounted LinUCB + Residual-BOCPD + Fallback FSM | Reference only |
| | `vanilla_ans` | Nghia (Baseline) | Stationary LinUCB without drift detection or fallback | Reference only |

---

### 4. Default `no_row0` Rule
- 29/40 Belgian 4G/LTE traces show TCP slow-start drops at row `t = 0`.
- `drop_row0 = True` is now the **default** (`--keep-row0` exists only as an explicit override).

---

### 5. Unified Runtime Mechanisms (`probing`, `timeout`, `RTT`, `fallback`)

| Mechanism | Unified Default Rule (Steps `b–c`) | Upgrade Candidates for Steps `e–f` |
|---|---|---|
| **Timeout + Local Finish** | Abort wire transfer if `wire > max(250 ms, 2.5 × T_all_local)`, then complete remaining layers `max(0, T_all_local - T_dev)` locally so **100% of requests return a result** (Clause 5). Enabled by default (`timeout=True`, `local_finish=True`). Observed BW on timeout: `tx_bytes * 8 / timeout_s`. | Test explicit timeout-triggered fallback + discarding biased timeout BW observations (from `adaptive_p1`). |
| **Probing** | Real-inference lightweight probe at `sc.probe_cut` (minimum wire bytes: `features7_13` = 89.5 KB for MobileNetV3, `layer4` = 102.1 KB for ResNet-18), fully charged to realized latency. Fixed tuned `probe_every` (`0..30`). | Test **Exponential Backoff Probing** (`k_min → min(2k, k_max)`) to avoid repeated probing during long outages. |
| **Fallback** | Implicit bin-based fallback to `all_local` + environment-level `timeout + local_finish`. | Test explicit **3-State Fallback FSM (`NORMAL ↔ FALLBACK ↔ PROBE`)** decoupled from the learned lookup table (Clause 5). |
| **RTT** | **Clear known input** per step. Loader reads per-row `rtt_ms` directly from the trace CSV whenever an `rtt_ms` column exists; for the 40 raw Belgian CSVs (which only have `elapsed_s,bw_mbps`), falls back cleanly to the `--rtts 5,20,50` ms sweep. | Already fully unified and per-step RTT ready. |

---

### 6. Scenario Scaling Factors (`device_slowdown`, `tail_speedup`)
- CLI flags `--ds` and `--ts` are preserved with fixed defaults **`--ds 25.0 --ts 40.0`**.
- All official report experiments run strictly at **`25× / 40×`** (documented transparently as the team's assumed scenario; cross-checked in discussion against sourced 16×/37× hardware ratios).

---

### 7. Tuning Protocol & Parameter / Model State Persistence
- **Fixed tuning axes:**
  - **Separated Model:** `mobilenet_v3_large` and `resnet18` tuned independently.
  - **Separated Memory Layout:** `NCHW` and `NHWC` tuned independently.
  - **Pooled RTT:** All RTTs (`5, 20, 50 ms`) pooled during training-set hyperparameter selection.
- **Persistence upgrade (fixed gap from legacy code):**
  - Legacy `run_all_policies.py` only saved hyperparameters (`tuned.json`), omitting fitted bin arrays (`edges`, `bin_eff_bw` / `buckets`, `all_b`).
  - Our updated pipeline saves **both `tuned.json` AND `model_states.json`** for every `(model, layout, fold, policy)` — verified bit-for-bit identical upon JSON reload — enabling instant zero-refit single-trace evaluation and UI playback.

---

### 8. Unified Tuning Objective Function
- **Verified in code:** Cuong and Kyuhee already share the **exact same tuning objective** (`--objective mean`): minimizing **pooled mean latency (ms)** over all training requests and pooled RTTs:
  $$J_{\text{tune}}(\theta) = \frac{1}{\sum_{r \in \mathcal{R}} \sum_{u \in \mathcal{D}_{\text{train}}} |u|} \sum_{r \in \mathcal{R}} \sum_{u \in \mathcal{D}_{\text{train}}} \sum_{t=1}^{|u|} L_{\text{realized}}(c_t(\theta), B_{u,t}, r)$$
- *Distinction between the two levels:*
  1. **Tuning objective (hyperparameter search over `n_bins`, `probe_every`):** Pooled `mean_ms` across all baselines.
  2. **Internal decision objective (choosing cut $c$ per bin in Cuong's family):** $(1 - w)\,\mathbb{E}[L] + w\,\text{CVaR}_{95}[L]$ with fixed $w = 0.0$ (`exp_lat`), $w = 0.10$ (`exp_lat_cvar`), $w = 0.05$ (`exp_tmo`).

---

### 9. Evaluation Outputs, Metrics Guide, & Cut-Point Statistics
- **Clean output bundle per run (8 files):**
  1. `run_config.json` — exact CLI flags, profile SHA-256 checksums, git commit hash, timestamp.
  2. `tuned.json` & `model_states.json` — tuned hyperparameters + serialized fitted bin tables.
  3. `per_trace_results.csv` — per-trace metrics for every `(model, layout, fold, trace, rtt, policy)` including **`best_fixed_train_cut`**, **`best_fixed_hindsight_cut`**, **`cuts_count_json`**, **`cuts_pct_json`**, `timeout_pct`, and `deadline_miss_pct`.
  4. `summary_by_fold.csv` — per-fold pooled breakdown.
  5. `summary_overall.csv` — aggregated scopes (`all_folds`, `unseen_mode`, `seen_mode_30`, `mode:<m>`, `seed:<s>`) both pooled and per-RTT, including total cut-point counts and shares.
  6. `report.md` — clean human-readable Markdown report ready to inspect immediately (overall summary, unseen vs seen-30%, per-mode table + best non-bicycle fold spotlight, full cut-point selection count & percentage table, and `best_fixed(train)` vs `best_fixed(hindsight)` cut distribution).
  7. `run.log` — full console execution log.
- **`docs/METRICS_GUIDE.md` (100% English):** Exact mathematical formulas, units, and meanings of every metric.

---

### 10. Official Ablation Study Suite (`A1–A5`)
All ablations run on the exact same frozen profile, split, and defaults (`no_row0`, `25×/40×`, Cuong's family + references):

| ID | Ablation | Setting Delta vs Official | Purpose |
|---|---|---|---|
| **A1** | `A1_no_probe` | `--disable-probe` (`probe_every = 0`) | Quantifies `all_local` blindness when probing is removed. |
| **A2** | `A2_no_timeout` | `--no-timeout` (Exp 2) | Quantifies unbounded outage tail latency and timeout-aware modeling value. |
| **A3** | `A3_no_local_finish` | `--no-local-finish` | Contrasts aborted/incomplete requests vs guaranteed local completion (Clause 5). |
| **A4** | `A4_switch_cost` | `--switch-cost C`, `C ∈ {0, 5, 10, 20, 50}` ms | Evaluates switch-cost robustness on the **exact same 2026-12-07 profile** (fixing the cross-profile mismatch in earlier notes). |
| **A5** | `A5_w_sweep` | `exp_tmo` with fixed $w \in \{0.0, 0.05, 0.10, 0.15, 0.20\}$ | **Design-sensitivity Pareto curve (Mean vs p99).** Each $w$ is fixed for both training and testing (not tuned on the test set). |

---

### 11. Live Harness Clarification (`1×/1×` vs `25×/1×` — On Hold Pending Team Alignment)
- At physical **`1× / 1×`** on a single machine, `all_local` is faster than offloading at nearly every bandwidth (RTT + serialization + wire time exceed remote savings), so an adaptive policy stays on `all_local` and never switches.
- Therefore, live execution has two distinct roles:
  1. **`1× / 1×` (`q2_live/`, already completed):** Fixed-cut **Predicted vs Measured Latency Parity** for Q2 (`1–100 Mb/s × 5 repeats`), exposing unmodeled overheads and the `1.45×–1.62×` live-loop compute slowdown.
  2. **`25×` sleep-padded device / `1×` real server (`live_policy/`, previously run by Kyuhee for `exp_lat`/`exp_lat_cvar` on `car` fold):** Sleep-pads the device 25× while keeping the real M5 server at 1× (since hardware cannot be accelerated 40×) over real loopback TCP + `split_serve.py`.
- **Current decision:** Pause any new live runs until the team aligns on how live evaluation will be presented in the final report and demo.

---

### 12. Q1, Q2, & Q3 Synthesis + 7-Slide Workshop Outline (`>= 24pt`, Station `S1-2`)

#### Proposed 7-Slide Deck Structure
1. **Slide 1 — Title & Problem:** Brief 2 Split Inference + Extension A Adaptive Split Policy (`S1-2`: Duc Cuong Nguyen, Dai Nghia Tran, Kyuhee Bak).
2. **Slide 2 — Q1 (Regime Boundaries & Layout Sensitivity):** Exact NCHW boundaries on frozen 2026-12-07 profiles (`mobilenet_v3_large`: `0.99 / 2.99 / 11.18 / 48.17 Mb/s` at RTT 20 ms; `resnet18`: `41.35 Mb/s`) vs NHWC layout shift (`−49%` to `−80%`).
3. **Slide 3 — Q2 (Model vs Real System Gap):** Predicted vs measured parity (`+1% → +12%` MobileNet, `+1% → +26%` ResNet), live-loop compute gap (`1.45×–1.62×`), and measured switch costs (`preload ≈ 0 ms`, `reload 6–14 ms`, `script 53–209 ms`).
4. **Slide 4 — Extension A Method (`exp_lat` → `exp_lat_cvar` → `exp_tmo`):** Jensen's inequality, why uncapped CVaR loses on mean under timeouts, piecewise timeout-aware $L_{\text{tmo}}$ design, `0.2 µs` lookup (+ Step `f` upgrades if validated).
5. **Slide 5 — Main Results (`LOMO + 70/30`) & Acceptance Clauses 1–5:** Headline MobileNetV3 & ResNet-18 results, cut-point selection counts/shares, best non-bicycle mode breakdown, and honest Clause 1–5 verdicts.
6. **Slide 6 — Ablation Study (A1–A5):** No-probe, no-timeout, no-local-finish, switch-cost sensitivity (`C = 0..50 ms`), and Mean–p99 Pareto frontier across $w$.
7. **Slide 7 — Q3 (AI-Native System Co-Design — Gap 4) & Live Demo / Backup Video (`<= 2 min`):** Architectural co-design proposal for bounded, verifiable autonomy grounded in our Q1/Q2/Extension A failure modes.

#### Remaining Experiments for Q1 / Q2 / Q3
- **Q1:** Exact solver (`src/evaluation/run_q1_q2_regimes.py`) already ran for NCHW (< 1 s); re-run once Cuong delivers the NHWC monotonic profiles.
- **Q2:** Already complete (`results/q1_q2/q2_live_parity_sweep.md` & `measured_switch_cost.md`).
- **Q3:** Pure architectural analysis & co-design proposal (no additional simulator runs required).

---

### 13. UI Design Direction (Detailed Plan in Step `g`)
Combine the best elements of both prototypes:
- **From Cuong's `split_inference_4hz_visualizer.html`:** Clean visual DNN pipeline bar ("highlight the active split cut in real time"), Play/Pause/Step ±1/Scrubber, 1/2/4/8 Hz playback controls, modern dark theme.
- **From Nghia's `src/ui/`:**
  - **100% offline local Python web server** (no external CDN dependency that could fail during the Workshop in N1-102).
  - Run **any selected trace CSV** on the fly via the real Python backend using frozen `model_states.json`.
  - Synchronized multi-policy comparison (`oracle`, `best_fixed`, `exp_lat`, `exp_lat_cvar`, `exp_tmo`, and upgraded Step `f` variants), KPI scorecard, cut-point usage bars, and Clause 1–5 badges.

---

### 14. Clean Final Submission Repository Structure (Root-Level, 100% English — Implemented on Branch `Nghia`)

Unrelated course projects (`astra-sim-collectives`, `llm-netops-verifier`, `ric-closed-loop`, `twin-trained-control`), draft PDFs/DOCX, personal progress notes, and old intermediate result dumps have been removed. The clean root structure on branch `Nghia` (`a45aa2c`) is:

```text
ee49904-term-project-2026f/
├── README.md                              # 1-command reproduction guide (frozen profiles default) & server commands
├── AI_USE_DISCLOSURE.md                   # Required generative-AI disclosure
├── NOTICE.md
├── requirements.txt
├── run_reproduce.py                       # 1-command entrypoint: smoke / q1 / main / ablations / all
├── starter/                               # Unmodified course starter kit (13 files)
├── data/traces/                           # 40 Belgian 4G/LTE CSVs (report_*.csv)
├── profiles/
│   ├── nchw/                              # Frozen monotonic Apple M5 NCHW profiles (2026-12-07)
│   └── nhwc/                              # Ready for Cuong's NHWC monotonic profiles
├── src/
│   ├── profiling/build_monotonic_profile.py   # Optional re-profiling on any new hardware (NCHW & NHWC)
│   ├── policies/
│   │   ├── cost_model.py                  # Unified latency, timeout+local-finish, per-step RTT loader
│   │   └── cuong_policies.py              # exp_lat, exp_lat_cvar, exp_tmo (+ JSON state export/reload)
│   └── evaluation/
│       ├── metrics.py                     # All metrics matching docs/METRICS_GUIDE.md
│       ├── run_eval.py                    # Unified LOMO+70/30 & LOMO evaluator
│       ├── run_ablations.py               # Official A1–A5 ablation runner
│       └── run_q1_q2_regimes.py           # Exact Q1 boundaries + Q2 item 4 corrections
├── results/
│   └── q1_q2/                             # Exact Q1 boundaries + preserved Q2 live parity & switch-cost evidence
├── docs/
│   ├── METRICS_GUIDE.md                   # Exact formulas & definitions of every metric
│   ├── EXPERIMENT_PROTOCOL.md             # Frozen protocol, 70/30 counts, best_fixed rules, A1–A5
│   └── Q1_Q2_Q3_NOTES.md                  # Q1, Q2, Q3 synthesis & 7-slide outline
└── tests/
    └── test_sanity.py                     # 7 automated unit tests (monotonicity, zero leakage, timeout, state parity)
```

---

## Current Verification & Next Immediate Action

- ✅ **Bit-for-bit parity verified:** 720 parallel runs (`2 models × 3 timeout modes × 3 RTTs × 5 policy configs × 8 traces`) plus full end-to-end `seed0_car` cross-check against `origin/Experiment` (`a96c928` / `5c9c0b8`) confirmed **0 cut mismatches, 0 probe mismatches, and max latency difference `4.55 × 10⁻¹³ ms`**.
- ✅ **Both layouts ready (`NCHW` + `NHWC`):** Frozen monotonic M5 profiles for both `nchw` (`2026-12-07`) and `nhwc` (`2026-12-08`) are integrated in `profiles/{nchw,nhwc}/`, Q1 exact boundaries are generated for both layouts (`results/q1_q2/q1_boundaries_frozen.md`), and `7/7` unit tests PASS (`0.38 s`).
- ⏳ **Next action:** Push branch `Nghia`, run `python3 run_reproduce.py --stage all --layout nchw --workers 8` and `python3 run_reproduce.py --stage all --layout nhwc --workers 8` on the server, then proceed to **Steps `d → g`** (and remove this temporary planning file before final repo freeze).
