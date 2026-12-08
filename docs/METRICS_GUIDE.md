# Evaluation Metrics Guide

Every evaluation run (`src/evaluation/run_eval.py`) computes the metrics below identically across
`per_trace_results.csv`, `summary_by_fold.csv`, `summary_overall.csv`, and `report.md`.
All implementations live in `src/evaluation/metrics.py`.

---

## 1. Latency Distribution Metrics

Let $L_1, \dots, L_N$ denote the realized end-to-end latencies (in milliseconds, including any
per-switch penalty $C$) over $N$ evaluated requests, sorted as $L_{(1)} \le \dots \le L_{(N)}$.

| Metric | Column Name | Formula | Unit | Interpretation |
|---|---|---|---|---|
| **Mean Latency** | `mean_ms` | $\frac{1}{N} \sum_{t=1}^{N} L_t$ | ms | Primary average-case performance indicator (lower is better). |
| **Median Latency (p50)** | `p50_ms` | $L_{(i)},\; i = \text{round}(0.50 \cdot (N-1))$ | ms | Typical request latency (nearest-rank quantile matching `starter/run_trace_eval.py`). |
| **95th Percentile (p95)** | `p95_ms` | $L_{(i)},\; i = \text{round}(0.95 \cdot (N-1))$ | ms | Near-tail latency; exposes how often conservative fallback stays on `all_local`. |
| **99th Percentile (p99)** | `p99_ms` | $L_{(i)},\; i = \text{round}(0.99 \cdot (N-1))$ | ms | Extreme-tail latency (Acceptance Clause 2 target; lower is better). |
| **Worst-Case Latency (Max)** | `max_ms` | $L_{(N)}$ | ms | Worst single request observed across the evaluated sequence. Under `timeout + local_finish`, bounded by $T_{\text{dev}} + T_{\text{ser}} + T_{\text{tmo}} + (T_{\text{local}} - T_{\text{dev}})$. |

---

## 2. Regret & Relative Gain Metrics

Let $\bar{L}$ be the policy mean latency, $\bar{L}_{\text{oracle}}$ the non-causal oracle mean,
$\bar{L}_{\text{BF,train}}$ the causal `best_fixed(train)` mean, and $\bar{L}_{\text{BF,hind}}$
the per-trace `best_fixed(hindsight)` mean.

| Metric | Column Name | Formula | Unit | Interpretation |
|---|---|---|---|---|
| **Dynamic Regret (ms)** | `regret_dyn_ms` | $\bar{L} - \bar{L}_{\text{oracle}}$ | ms | Average excess latency above the clairvoyant lower bound. |
| **Dynamic Regret (%)** | `regret_dyn_pct` | $100 \times \frac{\bar{L} - \bar{L}_{\text{oracle}}}{\bar{L}_{\text{oracle}}}$ | % | Scale-free gap to oracle (comparable across models). |
| **Static Regret (ms)** | `regret_static_ms` | $\bar{L} - \bar{L}_{\text{BF,hind}}$ | ms | Excess latency relative to the best single fixed cut in hindsight; negative means the adaptive policy beats hindsight static splitting. |
| **Static Regret (%)** | `regret_static_pct` | $100 \times \frac{\bar{L} - \bar{L}_{\text{BF,hind}}}{\bar{L}_{\text{BF,hind}}}$ | % | Relative static regret vs per-trace hindsight static cut. |
| **Delta vs `best_fixed(train)`** | `vs_bf_train_pct` | $100 \times \frac{\bar{L} - \bar{L}_{\text{BF,train}}}{\bar{L}_{\text{BF,train}}}$ | % | Negative values indicate latency reduction over the causal static baseline. |
| **Gain vs `best_fixed(train)`** | `gain_vs_bf_train_pct` | $-\text{vs\_bf\_train\_pct}$ | % | Positive percentage speedup over `best_fixed(train)` (primary headline gain). |
| **Gain vs `best_fixed(hindsight)`** | `gain_vs_bf_hind_pct` | $-\text{regret\_static\_pct}$ | % | Positive percentage speedup over per-trace hindsight static baseline. |

---

## 3. Reliability, SLA, & Safety Metrics

Let $T_{\text{local}} = T_{\text{dev}}(\text{all\_local}) \times \text{ds}$ be the all-local execution
deadline (`1018.8 ms` for MobileNetV3-Large and `138.3 ms` for ResNet-18 on the frozen 2026-12-07
Apple M5 NCHW profile at 25x).

| Metric | Column Name | Formula | Unit | Interpretation |
|---|---|---|---|---|
| **Deadline Miss Count / Rate** | `deadline_miss_count`, `deadline_miss_pct` | $100 \times \frac{1}{N}\sum_{t=1}^{N} \mathbb{1}[L_t > T_{\text{local}} + 10^{-9}]$ | count / % | Fraction of requests slower than running the full model locally (Acceptance Clause 2). |
| **Timeout Count / Rate** | `timeout_count`, `timeout_pct` | $100 \times \frac{1}{N}\sum_{t=1}^{N} \mathbb{1}[\text{timed\_out}_t]$ | count / % | Fraction of requests whose wire transfer exceeded $\max(250\text{ ms}, 2.5 \times T_{\text{local}})$ and triggered abort (+ local finish when enabled). |

---

## 4. Stability, Probing, & Responsiveness Metrics

| Metric | Column Name | Formula | Unit | Interpretation |
|---|---|---|---|---|
| **Switch Count / Rate** | `switch_count`, `switch_per_100` | $100 \times \frac{\sum_{\text{trace}} \sum_{t=2}^{n} \mathbb{1}[c_t \ne c_{t-1}]}{\sum_{\text{trace}} (n - 1)}$ | count / per 100 req | How frequently the policy changes split points strictly within traces (no artificial switches counted across trace boundaries). |
| **Probe Count / Rate** | `probes`, `probe_pct` | Total probe requests and $100 \times \text{probes} / N$ | count / % | Lightweight real-inference requests sent at `sc.probe_cut` (`features7_13` or `layer4`) while blind on `all_local`. |
| **Oracle Regime Changes** | `oracle_changes` | Count of $t \ge 1$ where $c^{\star}_t \ne c^{\star}_{t-1}$ | count | Total number of true optimal split transitions across the test traces. |
| **Detection Rate** | `detected_pct` | $100 \times \frac{\text{caught transitions}}{\text{oracle\_changes}}$ | % | Fraction of oracle regime transitions where the policy adopts $c^{\star}_t$ before that regime ends (Acceptance Clause 4). |
| **Detection Delay** | `delay_median`, `delay_mean` | Median / mean steps $d \ge 0$ until $c_{t+d} = c^{\star}_t$ (among caught transitions) | requests | How quickly the policy adapts once an optimal split transition occurs. |
| **Decision Overhead** | `decide_us_mean`, `decide_us_p99` | Mean / p99 wall-clock duration of `policy.decide()` | µs | Per-request control-plane overhead (Acceptance Clause 3). |

---

## 5. Cut-Point Usage & Static Baseline Diagnostics

| Metric | Column Name | Format | Interpretation |
|---|---|---|---|
| **Cut Selection Counts** | `cuts_count_json` | JSON dict `{split: count}` | Exact number of requests assigned to every candidate split point (`input`, ..., `all_local`) per trace and across the entire test set. |
| **Cut Selection Shares** | `cuts_pct_json` | JSON dict `{split: pct}` | Percentage of requests assigned to each split point; reveals policy aggressiveness and switching profile. |
| **Causal Best Fixed Cut** | `best_fixed_train_cut` | Split name (in `per_trace_results.csv`) | Exact single fixed cut selected on the fold's training traces at that RTT. |
| **Hindsight Best Fixed Cut** | `best_fixed_hindsight_cut` | Split name (in `per_trace_results.csv`) | Exact single fixed cut minimizing total latency on that specific test trace at that RTT. |
