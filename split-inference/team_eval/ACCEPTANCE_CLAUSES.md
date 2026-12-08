# Acceptance clauses 1–5 for the final policy (exp_lat_cvar)

The five clauses are from our Oct 15 execution plan. The policy is Cuong's `exp_lat_cvar`. It is
compared with `best_fixed(train)`: the fixed cut with the lowest mean on the training traces of the
same fold.

## Setup

| | |
|---|---|
| scenario | 25x device / 40x server, monotonic M5 profile, NCHW |
| evaluation | 6-fold leave-one-mode-out over the 40 Belgian traces, row 0 dropped, RTT 5/20/50 ms |
| scale | 53,988 requests per policy and model |
| Exp 1 (primary) | timeout max(0.25 s, 2.5 × all_local), and the aborted request finishes on the device |
| Exp 2 | no timeout |
| tuning | mean latency on the train traces (decision D8) |

**Sources.**

- Exp 1: `results/all_rate_M5mono_25x40_norow0_timeout_localfinish_20261202_141739/summary.csv`
- Exp 2: `results/all_rate_M5mono_25x40_norow0_20261202_144732/summary.csv`
- The per-fold numbers below are the pooled-RTT rows of these files.

**A miss** is a request slower than all_local (1053.3 ms for mobilenet at 25x).

## Verdicts

| clause | verdict | evidence |
|---|---|---|
| 1 · holds on conditions not seen before | **sim tail: passes. mean: only without timeout. live tail: fails** | details below and "Updated verdict" |
| 2 · improves the tail, not only the average | **passes for mobilenet; resnet18 ties** | details below |
| 3 · still positive after the cost of inference | **passes (tail)** | details below |
| 4 · drift detectable from data already collected | **partial** | details below |
| 5 · fallback that does not fail with the model | **passes** | details below |

### Clause 1: holds on conditions not seen before

Every fold tests a mobility mode that was not used for tuning.

- **mobilenet, Exp 1, tail.** p99 is at or below best_fixed in 6/6 folds, and the miss rate is lower
  in 6/6.
- **mobilenet, Exp 1, mean.** Better in 2/6 folds and worse in 4/6:

  | fold | mean vs best_fixed |
  |---|---|
  | train | −13.4% |
  | tram | −5.5% |
  | foot | +2.1% |
  | bicycle | +4.7% |
  | car | +4.7% |
  | bus | +9.6% |

- **mobilenet, Exp 2.** Mean is better in 6/6 folds (−22% to −36%). p99 is worse in 2/6 (bus 1053 vs
  900, car 1053 vs 859).
- **resnet18.** Identical to best_fixed (all_local) in every fold.

### Clause 2: improves the tail, not only the average

| mobilenet, all folds | exp_lat_cvar | best_fixed(train) |
|---|---|---|
| p99, Exp 1 | **1053.3** | 3686.8 |
| p99, Exp 2 | **1053.3** | 10358.2 |
| miss, Exp 1 | **0.99%** | 2.61% |
| miss, Exp 2 | **0.97%** | 1.96% |

- resnet18 has no tail to improve: all_local is optimal at every bandwidth (Q1).

### Clause 3: still positive after the cost of inference

- ser and deser come from the live harness and are included in every request.
- Decision time is 2.4 µs mean and 2.6 µs p99, against a mean request of about 272 ms.
- Switch cost:
  - Measured at 0.7 ms or less when every partition is kept in memory (`../switch_cost/`).
  - With 5 / 20 / 50 ms per switch, exp_lat_cvar still has the best p99: 1058 / 1073 / 1103 ms.

### Clause 4: drift detectable from data already collected

- The policy only sees bytes / transfer time of its own past requests.
- It reaches the oracle's new cut within the oracle's regime for 48.6% of the 13,350 oracle cut
  changes. When it reaches it, the median delay is 0 requests and the mean is 0.55.
- The other changes are shorter than the policy's view of them: a one-second dip is over before any
  passive measurement can show it.

### Clause 5: fallback that does not fail with the model

- With timeout + local finish, every request returns a result.
- Worst case = device + serialization + timeout + local finish = 3686.8 ms for mobilenet.
- `probe_every` = 1, so the policy probes the link on the next request after a local one and can route
  back.
- Without a timeout (Exp 2), the worst case is unbounded. It reaches 7461 ms p99 on the train fold.

## Further tests (2026-12-07)

### Stress trace `random_0_100_10k` (clause 1)

- **Setup.** Tuned on all 40 Belgian traces, tested on `../traces/random_0_100_10k.csv` (`--test-trace`).
  - 10,000 samples, uniform 0.1–100 Mb/s, mean 50.1.
  - Lag-1 autocorrelation is 0.004, so the past says nothing about the next second.
- **Sources.**
  - Exp 1: `results/stress_rate_M5mono_25x40_norow0_timeout_localfinish_20261207_124210/`
  - Exp 2: `results/stress_rate_M5mono_25x40_norow0_20261207_124949/`

| mobilenet, pooled RTT | mean | p99 | miss |
|---|---|---|---|
| oracle | 166.0 | 970.9 | 0.00% |
| best_fixed(train), Exp 1 (features2_4) | **217.8** | 2334.1 | 2.15% |
| exp_lat_cvar, Exp 1 | 286.9 (+31.7%) | **2007.9** | **1.73%** |
| exp_lat, Exp 1 | 282.8 (+29.8%) | 3686.8 | 2.56% |
| adaptive_p1, Exp 1 | 270.7 (+24.3%) | 3686.8 | 2.85% |
| best_fixed(train), Exp 2 (features4_7) | **276.2** | **1154.4** | **1.13%** |
| exp_lat_cvar, Exp 2 | 309.8 (+12.2%) | 2007.9 | 1.73% |

- Every history-based policy loses to best_fixed on the mean in both experiments.
- With timeout (Exp 1), exp_lat_cvar still has a lower p99 and miss rate than best_fixed. Without
  timeout (Exp 2), it loses on all three.
- resnet18: exp_lat and exp_lat_cvar stay on all_local and tie best_fixed (138.9 ms).
- **Reading.** An adaptive policy needs bandwidth that is correlated over time. On white-noise
  bandwidth, the best choice is a fixed cut.

### 70/30 trace-level split (clause 1)

- **Setup** (`--split-7030 0,1,2,3,4`).
  - For each seed, 30% of the traces of each mobility mode are the test set (bicycle 1, bus 3, car 2,
    foot 2, train 1, tram 2 = 11 traces). Tuning uses the other 29.
  - 5 seeds. A trace can be in the test set of several seeds.
  - Exp 1 setting (timeout + local finish).
- **Source:** `results/7030_01234_rate_M5mono_25x40_norow0_timeout_localfinish_20261207_140501/`

| mobilenet, mean vs best_fixed(train) | seed 0 | 1 | 2 | 3 | 4 | pooled |
|---|---|---|---|---|---|---|
| exp_lat_cvar | +5.5% | +4.2% | +7.8% | +0.4% | −5.3% | +2.0% |
| exp_lat | −1.7% | −2.7% | −5.5% | −4.7% | −10.7% | −5.5% |
| adaptive_p1 | −3.9% | −0.7% | −9.0% | −8.9% | −11.0% | −6.9% |

| mobilenet, pooled | mean | p99 | miss |
|---|---|---|---|
| best_fixed(train) | 276.9 | 3686.8 | 2.69% |
| exp_lat_cvar | 282.6 | **1083.8** | **1.03%** |
| exp_lat | 261.8 | 1352.8 | 1.15% |
| adaptive_p1 | 257.9 | 1351.4 | 1.20% |

- Same pattern as leave-one-mode-out Exp 1 (mean vs best_fixed: exp_lat_cvar +0.4%, exp_lat −5.9%, adaptive_p1 −6.0%)
  - exp_lat_cvar has the best tail and pays about 2% on the mean.
  - exp_lat and adaptive_p1 win the mean.
- p99 of exp_lat_cvar is 1053.3 in seeds 0–3. In seed 4 every policy has p99 3686.8.
- resnet18: exp_lat and exp_lat_cvar tie best_fixed (all_local) in every seed.

### Live harness (clause 1)

- **Setup.** Device sleep-padded to 25x, server 1x (M5), RTT 20 ms, car fold, first 100 requests per
  trace (800). Details are in `../live_policy/README.md`.

| policy | mean live | p99 live |
|---|---|---|
| exp_lat | 324.1 | 1166.2 |
| exp_lat_cvar | 348.4 | 1199.0 |
| best_fixed(train) | 429.9 | **638.9** |

- The mean advantage holds live: −19% vs best_fixed.
- The tail advantage does not. Live, all_local costs 1688 ms instead of the 1053 ms in the model, so
  each fallback costs more than the policy expects.

### Leave-one-mode-out + 70/30 (clause 1, 2026-12-08)

- **Setup** (`--lomo-7030 0,1,2,3,4`). This is the split the team uses from now on.
  - Per seed, hold out the same 30% of each mode as `--split-7030` (bicycle 1, bus 3, car 2, foot 2,
    train 1, tram 2).
  - Fold (seed, f): test = every trace of mode f + the held-out 30% of the other 5 modes; train =
    the other 70% of those 5 modes.
  - Fold sizes (test / train): bicycle 12/28, bus 19/21, car 17/23, foot 17/23, train 13/27, tram 17/23.
  - 5 seeds × 6 modes = 30 folds. Exp 1 setting (timeout + local finish), row 0 dropped.
  - Reported in two parts: **unseen mode** (the held-out mode f) and **seen-mode 30%** (held-out
    traces of modes that were in training).
- **Profile.** The monotonic profile from the `Experiment` merge (Cuong, created
  2026-12-07T21:36:17). mobilenet all_local at 25x is 1018.8 ms (1053.3 ms in the 12/2 profile used in
  the sections above). Plain leave-one-mode-out was re-run with this profile for comparison.
- **Sources:**
  - `results/lomo7030_01234_rate_M5mono_25x40_norow0_timeout_localfinish_20261208_014936/`
  - `results/all_rate_M5mono_25x40_norow0_timeout_localfinish_20261208_011346/` (leave-one-mode-out)

**mobilenet, pooled RTT.** Each cell: mean / p95 / p99 (ms) / miss %.

| policy | leave-one-mode-out (6 folds) | LOMO+70/30, all 30 folds | unseen mode | seen-mode 30% |
|---|---|---|---|---|
| oracle | 203.1 / 404.0 / 1018.8 / 0 | 205.6 / 409.4 / 1018.8 / 0 | 203.1 / 404.0 / 1018.8 / 0 | 207.4 / 413.6 / 1018.8 / 0 |
| exp_lat | 251.5 / **484.7** / 1404.8 / 1.22 | 257.8 / **522.7** / 1418.4 / 1.24 | 254.9 / 506.3 / 1578.4 / 1.25 | 259.8 / 533.3 / 1380.9 / 1.24 |
| exp_lat_cvar | 267.8 / 725.9 / **1044.1** / **1.02** | 275.2 / 1018.8 / **1082.2** / **1.06** | 271.3 / 1018.8 / 1062.6 / 1.03 | 278.0 / 1018.8 / 1097.2 / 1.07 |
| adaptive_p1 | 251.7 / 741.7 / 1455.7 / 1.25 | **253.1** / 721.2 / 1392.4 / 1.22 | 251.7 / 740.4 / 1454.9 / 1.25 | 254.1 / 704.9 / 1356.3 / 1.21 |
| ans_ns | 276.9 / 1018.8 / 2393.5 / 1.64 | 278.9 / 1018.8 / 2239.5 / 1.67 | 276.5 / 1018.8 / 2362.8 / 1.65 | 280.7 / 1018.8 / 2209.5 / 1.69 |
| ema | 245.5 / 449.3 / 3566.0 / 1.64 | 248.0 / 461.4 / 3566.0 / 1.62 | 245.1 / 450.8 / 3566.0 / 1.60 | 250.1 / 467.8 / 3566.0 / 1.64 |
| best_fixed(train) | 267.9 / 552.8 / 3566.1 / 2.67 | 271.2 / 564.7 / 3566.1 / 2.72 | 267.9 / 552.8 / 3566.1 / 2.67 | 273.5 / 574.6 / 3566.1 / 2.76 |

| mobilenet, mean vs best_fixed(train) | seed 0 | 1 | 2 | 3 | 4 | all 30 folds | leave-one-mode-out |
|---|---|---|---|---|---|---|---|
| exp_lat_cvar | +3.7% | +3.1% | +4.0% | −0.2% | −2.4% | +1.5% | −0.1% |
| exp_lat | −3.2% | −3.7% | −3.8% | −5.1% | −8.3% | −4.9% | −6.1% |
| adaptive_p1 | −5.0% | −2.9% | −7.9% | −7.8% | −9.4% | −6.7% | −6.1% |

**Per-fold wins, mobilenet, pooled RTT** (W = lower value, T = tie):

| | 30 folds: mean | p95 | p99 | miss | leave-one-mode-out, 6 folds: mean | p99 | miss |
|---|---|---|---|---|---|---|---|
| exp_lat_cvar vs best_fixed | 10W | 1W | 30W | 30W | 2W | 6W | 6W |
| exp_lat vs best_fixed | 30W | 19W | 30W | 30W | 5W | 6W | 6W |
| adaptive_p1 vs best_fixed | 29W | 8W | 30W | 30W | 5W | 6W | 6W |
| exp_lat vs adaptive_p1 | 7W | 20W 5T | 11W 13T | 12W 4T | 3W | 2W 4T | 3W |

- **Sanity check.** The oracle on the unseen-mode part equals plain leave-one-mode-out exactly (same
  test traces, same profile).
- **Clause 1 under the new split.**
  - Tail holds: exp_lat_cvar has a lower p99 and miss rate than best_fixed in 30/30 folds.
  - Mean is not won: exp_lat_cvar is +1.5% overall and wins the mean in 10/30 folds.
- **Having trained on the mode does not help.**
  - Gap to the oracle mean on the unseen part vs the seen-mode 30% part: exp_lat 51.8 vs 52.4 ms,
    adaptive_p1 48.6 vs 46.7 ms, exp_lat_cvar 68.2 vs 70.6 ms.
  - The seen-mode 30% traces are harder overall: oracle 207.4 vs 203.1 ms.
- **Change vs leave-one-mode-out.**
  - exp_lat gets worse (mean +6.3 ms, p95 +38 ms). With 70% of the training traces, exp_lat tuned to
    n_bins 20 in 9/30 folds and to n_bins 10 with probe_every 0 in seed4_train. In leave-one-mode-out
    it tuned to n_bins 30 in 6/6 folds (`tuned.json`).
  - adaptive_p1 barely moves (251.7 → 253.1). It now has the lowest mean on mobilenet (4.7 ms below
    exp_lat); exp_lat keeps the better p95 (522.7 vs 721.2).
- **Seed spread is larger than the policy gaps.**
  - The standard deviation of the mean across seeds is about 22 ms for every policy.
  - In seed 4 every policy, including the oracle, is worst. The seed's 30% set has harder traces.
  - Compare policies within a fold (table above), not across seeds.
- **resnet18.**
  - exp_lat, exp_lat_cvar and best_fixed all stay at all_local in every fold: 138.3 ms, miss 0,
    0 switches.
  - adaptive_p1: miss 8.78% (8.88% in leave-one-mode-out). ans_ns: miss 9.69%.

## Updated verdict for clause 1

- **Mean.** Passes when bandwidth is correlated over time:
  - live: exp_lat_cvar is better than best_fixed
  - leave-one-mode-out Exp 2: better in 6/6 folds
- **Mean.** Fails or is borderline in these cases:
  - with timeout: Exp 1 is better in 2/6 folds; 70/30 is +2.0%; LOMO+70/30 is +1.5% (better in
    10/30 folds)
  - on white-noise bandwidth: +31.7%
- **Tail.** Holds in the simulator: leave-one-mode-out, 70/30, LOMO+70/30 (30/30 folds), and stress
  with timeout.
- **Tail.** Fails on the live harness, because the device-compute gap makes fallbacks more expensive
  than modeled.
