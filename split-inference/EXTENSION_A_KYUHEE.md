# Extension A — adaptive split policy (Kyuhee)

Branch `kyuhee/adaptive-policy`. All numbers below come from the files listed; nothing is hand-tuned.

## What I did

1. **Froze the profiles** (`starter/freeze_profile.py` → `profiles/*.json`). Re-profiling on every run makes Oracle and Best Fixed move between runs (bicycle_0002 Oracle: 254.3 ms in the progress report vs 270.1 ms re-profiled on my M5). So I rebuilt the exact profiles Cuong's M5 runs used from his `*_steps.csv`:
   - mobilenet_v3_large: `logs/eval_mobilenet_v3_large_20261120_180250_steps.csv`
   - resnet18: `logs/eval_resnet18_20261120_150127_steps.csv`

   Both reproduce the report numbers to 0.001 ms.
2. **Measured the switch cost** (`starter/measure_switch_cost.py` → `results/switch_cost_*.csv`). This uses the live harness at 50 Mb/s, RTT 0 and 15 samples, the same settings as `profile_all_splits`. For each cut, I compared its latency after the same cut with its latency right after a different cut.
   - mobilenet: −2.2 to +1.0 ms, i.e. about 0
   - resnet18: +2 to +3 ms on layer3, layer4 and all_local, all of it in device time
   - Conclusion: **no hysteresis**. When switching is free, hysteresis can only delay a better choice.
3. **Implemented the policies** (`starter/adaptive_policies.py`).
4. **Evaluated them** with leave-one-mobility-mode-out cross-validation (`starter/run_policy_eval.py` → `results/policy_eval_20261126_134837/`).

## Dataset

- **Belgian 4G/LTE**: the 40 logs from https://users.ugent.be/~jvdrhoof/dataset-4g/ (van der Hooft et al., IEEE Comm. Letters 2016).
- They are converted to 1 s `(elapsed_s, bw_mbps)` traces with the team scripts, and values below 0.1 Mb/s are raised to 0.1 → `traces/report_*.csv`. These are identical to Cuong's Drive copy.
- 18,036 steps in total, 166–758 steps per trace, whole traces used (no `MAX_STEPS` cap).

| mode | bus | car | foot | tram | train | bicycle |
|---|---|---|---|---|---|---|
| traces | 11 | 8 | 8 | 8 | 3 | 2 |

- **Split: leave-one-mobility-mode-out.** For each mode, tune on the other 5 modes and test on the held-out one. That gives 6 folds × 2 models = 12 folds. Every trace is tested exactly once, always on a mode the policy was not tuned on (acceptance clause 1). There is no split ratio and no seed.
- bicycle (2 traces) and train (3 traces) give small test sets.
- **Excluded:**
  - `random_0_100_10k`: its samples are independent from step to step (lag-1 autocorrelation 0.00; Belgian 0.67), so no policy can predict the next value from past ones.
  - BeyondThroughput, Lumos5G and the synthetic S1–S6 traces: not used yet.

## Scenario

- Cost model identical to `run_trace_eval.estimate_split_ms`: frozen profile, 25x device slowdown, 40x tail speedup (team scenario), RTT 5 / 20 / 50 ms.
- **What the policy knows (BRIEF §4 A):**
  - The cut for request t is chosen from observations up to request t−1.
  - After a request that sent data, the policy sees that transfer's bandwidth.
  - all_local sends nothing, so it observes nothing.
  - The oracle is told the current bandwidth before it decides.

## Policies

Every policy works the same way: estimate the bandwidth, then pick the cut with the lowest predicted latency under that estimate.

**Probe.** When the policy is choosing all_local, it observes nothing. After `probe_every` requests in a row without an observation, the next request is offloaded at the smallest-payload cut (mobilenet `features7_13`, 89,519 B; resnet18 `layer4`, 102,053 B). The probe is a real request and is priced like any other. On cold start the policy probes once.

| estimator | settings searched | source |
|---|---|---|
| last | last observed bandwidth | BRIEF §4 A |
| ema(α) | α = 0.1 … 0.9, step 0.1 | team plan (`dataset/DATASET_PLAN.md`); no published value, so α is tuned |
| hm(k) | harmonic mean of the last k; k = 5, 20 | k=5: MPC §7.1 [1]; k=20: FESTIVE §3.4 [2] |
| robust_hm(k) | hm(5) / (1 + max abs. % prediction error of the past 5) | RobustMPC, MPC §4.3 Thm 1, §7.1 [1] |

- **Tuning:** each of the 13 settings is combined with `probe_every` 1–30. The range is widened if the best value sits on the upper edge. Each estimator family keeps the setting with the lowest mean latency on the training traces, all RTTs pooled.
- **Baselines:**
  - every fixed cut
  - best_fixed(train): the fixed cut chosen on the fold's training traces
  - best_fixed(hindsight): the best fixed cut for each test trace, chosen after the fact
  - oracle
  - ablation `last+probe0`: no probing

## Metrics

- **Latency:** mean / p50 / p95 / p99. Parameters are tuned on the mean; p99 is reported.
- **Regret per request:**
  - dynamic = policy − oracle
  - static = policy − best_fixed(hindsight)
- **Detection:** when the oracle's cut changes, the number of steps until the policy picks the same cut, measured while the oracle stays on that cut; otherwise counted as missed.
- **Re-planning cost (clause 3):** wall-clock time per `decide()` call.

## Results (RTT 20 ms, all 40 traces; full tables in `report.txt`)

| mobilenet_v3_large | mean | p99 | dyn. regret | static regret |
|---|---|---|---|---|
| oracle | 206.0 | 1065.2 | 0 | −185.2 |
| best_fixed(train) = features4_7 | 428.2 | 10388.2 | 222.2 | 37.1 |
| best_fixed(hindsight) | 391.1 | 7478.0 | 185.2 | 0 |
| **last** (probe 2–4) | **323.6** | **2137.8** | 117.6 | −67.6 |
| ema (α=0.9, probe 2–4) | 328.0 | 2863.9 | 122.0 | −63.2 |
| robust_hm (k=5, probe 1) | 343.0 | 4463.3 | 137.1 | −48.1 |
| hm (k=5, probe 1–2) | 364.3 | 6890.6 | 158.3 | −26.8 |
| last+probe0 | 820.5 | 1065.2 | 614.5 | 429.4 |

| resnet18 | mean | p99 |
|---|---|---|
| oracle | 146.2 | 157.2 |
| best_fixed(train) = all_local | 157.2 | 157.2 |
| robust_hm | 168.7 | 269.0 |
| last | 169.5 | 265.7 |

- **mobilenet:** adaptive beats the best fixed cut. With `last`, the mean is 24% lower than best_fixed(train) and p99 is about 5× lower. It is still 57% above the oracle.
- **resnet18:** adaptive loses to all_local. all_local is already within 11 ms of the oracle, and each probe or wrong offload costs far more than that.
- Without the probe, mobilenet gets stuck in all_local (820 ms).
- RTT 5 and 50 show the same ranking.
- Decision time is about 3 µs.

## Open items

- 25x/40x has no cited source yet (BRIEF §2).
- No live-harness check of the tuned policy yet.
- Other datasets and the synthetic traces are not used yet.

## Reproduce

```bash
cd split-inference/starter
$SPLIT_VENV/bin/python run_policy_eval.py                      # both models, RTT 5/20/50
$SPLIT_VENV/bin/python measure_switch_cost.py --model resnet18
```

## References

1. Yin et al., "A Control-Theoretic Approach for Dynamic Adaptive Video Streaming over HTTP", SIGCOMM 2015. https://dl.acm.org/doi/10.1145/2785956.2787486
2. Jiang et al., "Improving Fairness, Efficiency, and Stability in HTTP-based Adaptive Video Streaming with FESTIVE", CoNEXT 2012. https://conferences.sigcomm.org/co-next/2012/eproceedings/conext/p97.pdf
