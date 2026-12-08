# Kyuhee: progress summary (as of 2026-12-08)

This is the entry point to what I ran on `kyuhee/adaptive-policy`. Every number below comes from a
results folder in this branch. The detailed docs it links to have the full tables and exact commands.

| topic | doc | results |
|---|---|---|
| Extension A, all 13 team policies, all 6 folds | [`team_eval/ALL_FOLDS_RESULTS.md`](team_eval/ALL_FOLDS_RESULTS.md) | `team_eval/results/all_*` |
| Extension A, car-fold checks: row 0, timeout | [`team_eval/ROW0_MOBILENET_CAR.md`](team_eval/ROW0_MOBILENET_CAR.md), [`team_eval/TIMEOUT_CAR.md`](team_eval/TIMEOUT_CAR.md) | `team_eval/results/car_*` |
| How to run the unified policy script | [`team_eval/README.md`](team_eval/README.md) | |
| Q2 live harness (items 1–3) | [`q2_live/README.md`](q2_live/README.md) | `q2_live/results/` |
| Partition switch cost (measured) | section 4.1 below | `switch_cost/results/` |
| Hysteresis variants of Cuong's policies | section 4.3 below | `team_eval/results/all_*_hyst_*` |
| Policies on the live harness (plan item, workshop demo) | [`live_policy/README.md`](live_policy/README.md) | `live_policy/results/` |
| Acceptance clauses 1–5, stress trace, 70/30 split | [`team_eval/ACCEPTANCE_CLAUSES.md`](team_eval/ACCEPTANCE_CLAUSES.md) | `team_eval/results/{stress,7030}_*` |
| Leave-one-mode-out + 70/30 split (team split from 12/8) | [`team_eval/ACCEPTANCE_CLAUSES.md`](team_eval/ACCEPTANCE_CLAUSES.md), "Leave-one-mode-out + 70/30" | `team_eval/results/lomo7030_*`, `team_eval/results/all_*_20261208_011346` |
| Reproducibility check of Cuong's and Nghia's runs | [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | |
| Q1 regime boundaries + Q2 item 4 | [`q1_regimes/README.md`](q1_regimes/README.md) | `q1_regimes/results/` |
| My first Extension A write-up (my 4 estimators only) | [`EXTENSION_A_KYUHEE.md`](EXTENSION_A_KYUHEE.md) | `results/policy_eval_*` |

## 1. Common setup

| setting | value | why |
|---|---|---|
| machine | Apple M5, torch 2.8.0, 4 threads | team decision. The kit's `--selftest` also pins min(4, cores/2) |
| scenario | device 25x slower, server 40x faster | **an assumption**. Sourced alternatives against our M5 numbers: 16x (PyTorch Raspberry Pi 4 tutorial, ResNet18) and 37x (MLPerf Inference v3.1, NVIDIA L4, ResNet50). Not settled |
| RTT | 5 / 20 / 50 ms | |
| link model | `rate`: one rate per request | same as the kit's `send_msg()` and `run_trace_eval.py`. `trace` is only an auxiliary analysis |
| traces | 40 Belgian 4G traces, first row dropped | in 29 of 40 traces row 0 is below half the trace median (see `ROW0_MOBILENET_CAR.md`) |
| evaluation | 6-fold leave-one-mobility-mode-out; each policy tuned on mean latency over its training traces with its author's own grid | |
| profile | **monotonic M5 profile** (section 2) | |

## 2. Monotonic profile (`team_eval/profiles_monotonic/`)

**Problem.** The team profile (`profiles/*.json`) times each cut separately, as the median of 15
live-harness requests. So device time does not always grow as the cut moves later:

- resnet18 `layer4` device time is 8.135 ms, but `all_local` is 6.287 ms.
- A policy then thinks offloading at `layer4` costs more device time than running everything.
- With timeout + local finish, a `layer4` request that times out would get a negative remaining time.

**Fix.** [`team_eval/build_monotonic_profile.py`](team_eval/build_monotonic_profile.py) builds the profile the way the kit's `split_bench.py` does.

1. Time each stage with the kit's `splitlib.profile_stages`: the minimum of 20 repeats after 5
   warm-ups, 4 threads.
2. Sum the stage times: device(cut k) = stages 1..k, and remote(cut k) = stages k+1..n.

Because both sides are sums of the same stage times, device time can only grow as the cut moves
later, and all_local is the largest. `tx_bytes`, `ser_ms` and `deser_ms` are copied unchanged from
the team profile. Use it with `run_all_policies.py --profile-set monotonic`.

| cut (ms, 1x) | team device | team remote | monotonic device | monotonic remote |
|---|---|---|---|---|
| mobilenet `features4_7` | 7.799 | 33.847 | 7.197 | 34.936 |
| mobilenet `all_local` | 42.608 | 0 | 42.133 | 0 |
| resnet18 `input` | 0.013 | **22.066** | 0 | **5.554** |
| resnet18 `layer4` | **8.135** | 0.084 | **5.539** | 0.015 |
| resnet18 `all_local` | 6.287 | 0 | 5.554 | 0 |

- mobilenet barely changes. Its all_local cost at 25x goes from 1065 to 1053 ms.
- resnet18 changes a lot. The team profile's remote times are about 4x the stage minima (22.1 vs
  5.6 ms for `input`). Q2 found the same pattern: compute inside the live request loop runs slower
  than the back-to-back stage profile (section 5).
- **Profile files replaced on 12/8.** The `Experiment` merge brought Cuong's rebuild of this profile
  (same script, created 2026-12-07T21:36:17). mobilenet `all_local` is now 40.753 ms (1018.8 ms at
  25x), `features4_7` 7.043 / 33.711; resnet18 `all_local` 5.531, `input` remote 5.531, `layer4`
  5.515 / 0.015. The table above and every run before 12/8 used the 12/2 version. Only the
  leave-one-mode-out + 70/30 runs of 12/8 use the new files.

## 3. Extension A: results (all 6 folds, 40 traces, 53,988 requests per policy)

Full tables: [`team_eval/ALL_FOLDS_RESULTS.md`](team_eval/ALL_FOLDS_RESULTS.md). Pooled over RTTs.
Each cell is mean / p99 in ms.

| policy (author) | Exp 1: timeout + local finish, mobilenet | Exp 2: no timeout, mobilenet | resnet18, Exp 1 · Exp 2 |
|---|---|---|---|
| best_fixed(train) | 271.4 / 3686.8 | 410.8 / 10358.2 | 138.9 / 138.9 |
| ema (Kyuhee) | **250.4** / 3686.8 | 311.9 / 1803.3 | 140.0 / 201.6 · 145.5 / 213.3 |
| last (Kyuhee) | 250.5 / 3686.8 | 312.0 / 1517.3 | 139.7 / 184.1 · 146.8 / 219.5 |
| adaptive_p1 (Nghia) | 255.1 / 1435.0 | 330.5 / 1549.7 | 142.9 / 242.6 · 151.1 / 242.9 |
| exp_lat (Cuong) | 255.2 / 1406.7 | **299.3** / 1338.4 | **138.9 / 138.9** |
| exp_lat_cvar (Cuong) | 272.4 / **1053.3** | 302.3 / **1053.3** | **138.9 / 138.9** |

The timeout is Nghia's rule: abort when the wire time exceeds max(0.25 s, 2.5 × all_local). The 2.5
factor has no cited source. With local finish, the aborted request still pays the rest of the model
on the device, so every request produces a result.

**Choosing the final policy (p99 matters most for us).** Timeout setting, mobilenet:

| | exp_lat (Cuong) | adaptive_p1 (Nghia) | exp_lat_cvar (Cuong) |
|---|---|---|---|
| mean | 255.2 | **255.1** | 272.4 |
| p95 | **486.7** | 726.7 | 727.4 |
| p99 | 1406.7 | 1435.0 | **1053.3** |
| deadline miss | 1.19% | 1.21% | **0.99%** |
| switches / 100 requests | 26.5 | **7.3** | 29.8 |
| resnet18 mean / p99 / miss | **138.9 / 138.9 / 0%** | 142.9 / 242.6 / 8.81% | **138.9 / 138.9 / 0%** |

- **exp_lat vs adaptive_p1.** The means are tied: each wins 3 of 6 folds, and they differ by less
  than 1 ms per RTT. exp_lat has a slightly better p99, a much better p95, and stays safe on
  resnet18.
- **exp_lat_cvar.** It is the only policy that holds p99 at the all_local cost (1053 ms). It gives up
  about 17 ms of mean and has a worse p95.
- **Train fold.** No policy avoids p99 = 3687 ms on the train fold (3 traces with long outages).
- **Switch cost.** The table above assumes switching cuts is free. That holds when every partition
  is kept in memory: the measured cost is 0.7 ms or less (section 4.1). Section 4.2 adds a cost per
  switch. p99 still favours exp_lat_cvar, but on mean adaptive_p1 overtakes exp_lat from C = 5 ms.

## 4. Switch cost: measured, then sensitivity

`measure_switch_cost.py` found almost no switching cost in the kit harness. Changing cuts there
costs nothing, because both processes keep the whole model in memory and the cut is sent with
every request. resnet18's later cuts still showed +2 to +3 ms at 1x. A real deployment that loads
partitions or swaps compiled graphs would pay more.

### 4.1 Measured switch cost when each side holds only its own partition

[`switch_cost/measure_partition_switch.py`](switch_cost/measure_partition_switch.py) times the extra
latency of the first request after a switch, for three ways of making the new partition ready.

| setting | value | why |
|---|---|---|
| machine | Apple M5, 1x, torch 2.8.0, fp32, 4 threads | team setting |
| stages and cuts | kit `splitlib` | same cuts as `split_bench` / `split_serve` |
| repeats | 15 per cut; the previous cut cycles over the other cuts | same as `measure_switch_cost.py` |
| statistic | median | |

The three methods:

- **preload**: every partition is already in memory.
- **reload**: one partition file per cut, loaded with `torch.load`.
- **script**: the new partition is compiled with `torch.jit.trace` + `torch.jit.freeze`.
  `torch.compile` was the first choice, but its build fails to link on this machine.

Extra ms per switch, device + server, range of the per-cut medians:

| method | mobilenet | resnet18 |
|---|---|---|
| preload | −2.3 to +0.3 (noise) | 0.1 to 0.7 |
| reload | 5.8 to 8.6 | 11.7 to 13.9 |
| script | 202 to 209 | 53 to 56 |

Results: `switch_cost/results/20261204_012305/`. `summary.md` has the per-cut, per-side numbers;
`samples.csv` has the raw samples.

- **reload is a lower bound.** The file was just written, so it is read from the OS page cache. A
  cold flash read was not measured; clearing the cache needs sudo.
- **These are 1x values.** Loading and compiling are not model compute, so the 25x / 40x factors are
  not applied. No source supports scaling them.
- **Our assumption is preload, so C ≈ 0.**
  - All partitions together are just the whole model: 22 MB for mobilenet, 47 MB for resnet18. Each
    side can keep them all in memory, and the kit harness does exactly that.
  - Per-switch recompiling (script) can be avoided: there are only 7–8 cuts, so they can all be
    compiled once at start-up.
  - So the C = 0 results in section 3 rest on a measurement. The runs in 4.2 test what happens if the
    deployment differs.

### 4.2 Sensitivity: policies re-run with a switch cost

`run_all_policies.py --switch-cost C` adds C ms to every request whose cut differs from the previous
one, probes included. Every policy is re-tuned under the same cost. Exp 1 (timeout + local finish,
all 6 folds) was re-run with C = 5 / 20 / 50 ms.

- **These C values are assumptions**, chosen to find where the ranking changes. They were set before
  4.1 was measured.
- The measured reload cost (6–14 ms) falls between C = 5 and C = 20, which give the same ranking.
- Per-switch recompiling (about 200 ms for mobilenet) is outside the tested range. It is not tested
  because it can be avoided (4.1).

Results: `team_eval/results/all_rate_M5mono_25x40_norow0_timeout_localfinish_sw{5,20,50}_*/`
(C = 0 is the original Exp 1 folder). Pooled over RTTs and all folds. Each cell is mean / p99 (ms).

| mobilenet | C = 0 | C = 5 | C = 20 | C = 50 |
|---|---|---|---|---|
| exp_lat (Cuong) | 255.2 / 1406.7 | 256.6 / 1411.7 | 260.5 / 1426.7 | 268.4 / 1441.7 |
| adaptive_p1 (Nghia) | **255.1** / 1435.0 | **255.6** / 1449.4 | **256.7** / 1465.0 | **258.2** / 1454.9 |
| exp_lat_cvar (Cuong) | 272.4 / **1053.3** | 273.9 / **1058.3** | 278.3 / **1073.3** | 287.2 / **1103.3** |
| best_fixed(train) | 271.4 / 3686.8 | 271.4 / 3686.8 | 271.4 / 3686.8 | 271.4 / 3686.8 |
| switches / 100: exp_lat · adaptive_p1 · cvar | 26.5 · 7.3 · 29.8 | 26.5 · 7.0 · 29.8 | 26.5 · 6.1 · 29.8 | 26.5 · 5.7 · 29.8 |
| deadline miss: exp_lat · adaptive_p1 · cvar | 1.19 · 1.21 · 0.99% | 3.45 · 2.12 · 4.75% | 3.46 · 2.15 · 4.76% | 3.47 · 2.14 · 4.77% |

| resnet18 | C = 0 | C = 5 | C = 20 | C = 50 |
|---|---|---|---|---|
| exp_lat, exp_lat_cvar | 138.9 / 138.9 | 138.9 / 138.9 | 138.9 / 138.9 | 138.9 / 138.9 |
| adaptive_p1 | 142.9 / 242.6 | 143.7 / 247.9 | 145.8 / 261.8 | 149.9 / 290.5 |
| adaptive_p1 deadline miss | 8.81% | 15.53% | 15.95% | 16.43% |

- **The p99 ranking does not change.** exp_lat_cvar has the best p99 at every C. Its p99 is
  all_local + C (1053.3 + C), 340–390 ms below the other two.
- **The mean ranking flips at C = 5 ms.** adaptive_p1 is 1 ms ahead of exp_lat at C = 5 and 10 ms
  ahead at C = 50. It switches 4–5x less often, and re-tuning lowers its switch rate further
  (7.3 → 5.7). Cuong's policies have no hysteresis parameter, so re-tuning cannot reduce their
  switching (26.5 and 29.8 at every C). Section 4.3 adds one.
- **exp_lat_cvar's mean cost grows with C:** 17 ms behind the best mean at C = 0, 29 ms at C = 50.
- **resnet18:** Cuong's two policies never switch (always input), so C does not affect them.
  adaptive_p1 gets worse: p99 242.6 → 290.5, miss 8.8% → 16.4%.
- **Deadline miss jumps once C > 0 and then stays flat.** A miss is latency above all_local. A
  request that hits the timeout and finishes locally costs exactly all_local, so if it also switches
  cuts, any C > 0 pushes it over. The flat 3.45 / 3.46 / 3.47% for exp_lat across C = 5 / 20 / 50 is
  consistent with this: the extra misses sit just above the deadline, not far past it. Not verified
  request by request.

### 4.3 Hysteresis for Cuong's policies

Our plan has a hysteresis policy (Dec 1, Kyuhee + Cuong). `run_all_policies.py --hyst` adds
`exp_lat_hyst` and `exp_lat_cvar_hyst`:

- Same decision as Cuong's policy, but it keeps the current cut unless the new best cut is predicted
  to be faster by more than θ (relative).
- θ grid is 0.05 / 0.08 / 0.12, the θ grid of Nghia's adaptive_p1 stage 1. θ is tuned with n_bins and
  probe_every.

Exp 1 setting, all 6 folds. Mean / p99 (ms), pooled over RTTs.

| mobilenet | C = 0 | switches / 100 | C = 10 | switches / 100 |
|---|---|---|---|---|
| exp_lat | 255.2 / 1406.7 | 26.5 | 257.9 / 1416.7 | 26.5 |
| exp_lat_hyst | 254.5 / 1481.1 | 17.7 | 257.0 / 1500.1 | 16.7 |
| exp_lat_cvar | 272.4 / 1053.3 | 29.8 | 275.4 / 1063.3 | 29.8 |
| exp_lat_cvar_hyst | 268.5 / **1053.3** | 20.9 | 270.6 / **1063.3** | 20.9 |
| adaptive_p1 | **255.1** / 1435.0 | 7.3 | **256.0** / 1449.4 | 6.3 |

Results: `team_eval/results/all_rate_M5mono_25x40_norow0_timeout_localfinish_hyst_20261207_125524/`
and `..._sw10_hyst_20261207_132955/`.

- Hysteresis cuts switches by 30–37%.
- exp_lat_cvar_hyst keeps the best p99 and gains about 4–5 ms of mean.
- exp_lat_hyst gains less than 1 ms of mean, and its p99 gets worse by 74–83 ms.
- At C = 10, adaptive_p1 still has the best mean.
- The tuned θ is spread over the whole grid (C = 0, 12 fold × policy cases: θ = 0.05 in 6, 0.08 in 3, 0.12 in 3). Both ends were chosen, so the
  grid may be too narrow.
- resnet18: all four of Cuong's variants stay on all_local and tie best_fixed.
- C = 10 is an assumption inside the measured reload range (6–14 ms, 4.1).

## 5. Q2: live harness (`q2_live/`)

The kit's `split_serve.py --selftest` was run unmodified at 1x/1x and fp32. A wrapper records the
prediction term by term.

| run | configurations |
|---|---|
| main sweep | 2 models × 3 cuts × 5 / 25 / 100 Mb/s × NCHW / NHWC, plus all_local |
| follow-up | 50 and 250 Mb/s, plus 3 repeated runs of two configurations |

- **The pacer tracks the target.** Effective bandwidth is 93–100% of target up to 100 Mb/s and
  82–94% at 250 Mb/s.
- **Measured is always above predicted.** mobilenet +2% to +15%; resnet18 +3% to +38%.
- **Unmodeled terms:**
  - serialization 0.1–0.9 ms
  - deserialization 0.2–1.4 ms
  - RTT overshoot about +4.6 ms
  - +1,577 bytes per payload (`torch.save` header)
  - about +1 ms of transfer overhead per request
- **The largest gap is compute inside the live loop.**
  - remote compute up to +25 ms; resnet18 device compute 10.8–13.4 ms against 3.0 ms predicted.
  - It repeats across runs and shrinks as bandwidth rises (shorter idle waits).
  - The cause is not verified.
- **Plan sweep** (1 / 5 / 10 / 25 / 50 / 100 Mb/s × 5 runs, `q2_live/results/extra_20261207_112759/`):
  - measured minus predicted grows with bandwidth: mobilenet input +1.0% → +11.8%, resnet18
    layer2 +1.4% → +26.1%.
  - Run-to-run spread is ±4.7 ms std or less.
- **Channels-last** makes mobilenet's device time 2.2x slower on this PyTorch build and changes the
  optimal cut at 1, 2, 10 and 25 Mb/s.

## 6. Q1 boundaries and Q2 item 4 (`q1_regimes/`)

The kit's `split_bench.py` was run at 25x/40x, 0.5–500 Mb/s. Boundaries are solved exactly. RTT 20 ms:

| model | boundaries (Mb/s) | regimes |
|---|---|---|
| mobilenet | 0.95 · 3.10 · 11.3 · 46.8 | all_local → features7_13 → features4_7 → features2_4 → input |
| resnet18 | 40.7 | all_local → input |

What happens when the Q2 measurements are put back into the model:

- **mobilenet boundaries hold.** The measured unmodeled terms move them by 3% or less.
- **resnet18 moves +7%,** and more than half of that is the RTT overshoot, an emulator artifact.
- **The upper mobilenet boundaries depend on the profile.** With the NHWC profile they move by −49%
  and −80%, and the features7_13 regime disappears. So they are artifacts of layout and build.

## 7. Decisions the team still needs to make

1. **Timeout.** Use it, and if so, with local finish? It moves the adaptive gain from about 27% to
   about 6–8%.
2. **Scenario factors.** Keep 25x/40x and call it an assumption, or switch to the sourced 16x/37x.
3. **Final policy.** Hysteresis (4.3) helps exp_lat_cvar slightly; it does not change the ranking.
   - p99 first: exp_lat_cvar. It has the best p99 at every switch cost tested (0–50 ms), and it is
     safe on resnet18.
   - Mean first: exp_lat if switching is free; adaptive_p1 if a switch costs 5 ms or more. But
     adaptive_p1 is weak on resnet18 (miss 8.8–16.4%).
4. **Q3 gap.** Gap 4 (bounded, verifiable autonomy) fits Extension A best.
5. **Live harness for the policy.** Done at device 25x (sleep-padded) / server 1x
   ([`live_policy/README.md`](live_policy/README.md)).
   - The mean ranking matches the model.
   - The tail advantage of exp_lat_cvar does not transfer: best_fixed has the lowest live p99.
6. **Generalization** ([`team_eval/ACCEPTANCE_CLAUSES.md`](team_eval/ACCEPTANCE_CLAUSES.md)).
   - The 70/30 split gives the same ranking as leave-one-mode-out.
   - On the white-noise stress trace, every adaptive policy loses to best_fixed on the mean.
   - Leave-one-mode-out + 70/30 (30 folds, Cuong's 12/7 profile): exp_lat_cvar beats best_fixed on
     p99 and miss in 30/30 folds but is +1.5% on the mean. On mobilenet, adaptive_p1 now has the
     lowest mean (253.1 vs exp_lat 257.8 ms) and exp_lat the best p95 (522.7 vs 721.2 ms). Training
     on a mode does not improve results on that mode's held-out traces.

## Reproduce

```bash
cd split-inference/team_eval
$SPLIT_VENV/bin/python build_monotonic_profile.py                       # monotonic profile
$SPLIT_VENV/bin/python run_all_policies.py --folds all --profile-set monotonic --drop-row0 --timeout-local-finish   # Exp 1
$SPLIT_VENV/bin/python run_all_policies.py --folds all --profile-set monotonic --drop-row0                          # Exp 2
for c in 5 20 50; do $SPLIT_VENV/bin/python run_all_policies.py --folds all --profile-set monotonic --drop-row0 --timeout-local-finish --switch-cost $c; done   # section 4.2
cd ../switch_cost && $SPLIT_VENV/bin/python measure_partition_switch.py && cd ../team_eval                                                                       # section 4.1
cd ../q2_live && $SPLIT_VENV/bin/python run_q2_live.py && $SPLIT_VENV/bin/python run_q2_extra.py
cd ../q1_regimes && $SPLIT_VENV/bin/python run_q1_regimes.py && cd ../team_eval
C="--profile-set monotonic --drop-row0"
$SPLIT_VENV/bin/python run_all_policies.py $C --timeout-local-finish --folds all --hyst                    # 4.3, C = 0
$SPLIT_VENV/bin/python run_all_policies.py $C --timeout-local-finish --folds all --hyst --switch-cost 10   # 4.3, C = 10
$SPLIT_VENV/bin/python run_all_policies.py $C --timeout-local-finish --test-trace ../traces/random_0_100_10k.csv   # stress, Exp 1
$SPLIT_VENV/bin/python run_all_policies.py $C --test-trace ../traces/random_0_100_10k.csv                          # stress, Exp 2
$SPLIT_VENV/bin/python run_all_policies.py $C --timeout-local-finish --split-7030 0,1,2,3,4                       # 70/30
$SPLIT_VENV/bin/python run_all_policies.py $C --timeout-local-finish --folds all                                  # leave-one-mode-out, 12/7 profile
$SPLIT_VENV/bin/python run_all_policies.py $C --timeout-local-finish --lomo-7030 0,1,2,3,4                        # leave-one-mode-out + 70/30
$SPLIT_VENV/bin/python run_all_policies.py --folds car $C --ts 1 --rtts 20 --models mobilenet_v3_large   # live tuning (25x/1x)
cd ../live_policy && $SPLIT_VENV/bin/python run_live_policy.py --tuned ../team_eval/results/<that run>/tuned.json
cd ../q2_live && $SPLIT_VENV/bin/python run_q2_extra.py --high-bws "" --rep-bws 1,5,10,25,50,100 --repeats 5   # Q2 plan sweep
```
