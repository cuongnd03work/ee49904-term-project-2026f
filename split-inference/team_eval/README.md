# team_eval — all team policies in one loop

`run_all_policies.py` runs all 13 policies (Kyuhee, Cuong, Nghia + references) in one loop. Every policy gets:

- the same latency model,
- the same tuning rule: mean latency on the fold's training traces, all RTTs pooled, each author's own grid,
- the same metrics.

## Run it

```bash
git fetch origin && git checkout kyuhee/adaptive-policy
cd split-inference/team_eval
$SPLIT_VENV/bin/python run_all_policies.py        # torch 2.8.0 / torchvision 0.23.0 venv, needs numpy
```

The defaults reproduce Kyuhee's run exactly. It takes about 5 min on an Apple M5 with 9 workers.

| setting | value |
|---|---|
| test fold | `car` (train on the other 32 traces, test on the 8 car traces) |
| models | mobilenet_v3_large, resnet18 |
| profile | team M5 profiles `../profiles/*.json`, copied into Nghia's layout in `profiles_nghia_format/` |
| scenario | 25x device slowdown / 40x tail speedup, RTT 5/20/50 ms |
| link model | `rate`: one rate per request, the same as `run_trace_eval.py` and the kit's `send_msg()` |
| trace first row | kept |
| timeout | none |

Results go to `results/<fold>_<link>_M5_<ds>x<ts>[_norow0]_<timestamp>/`:

- `report.txt`: per-RTT tables, plus a pooled table in the team format
- `summary.csv`

## Options

```bash
--drop-row0            # drop each trace's first row (Nghia's no_row0)
--timeout              # Nghia's hard timeout for every policy: abort at max(0.25 s, 2.5 x all_local);
                       #   an aborted request costs device + ser + timeout (no result)
--timeout-local-finish # timeout, and the aborted request also pays the rest of the model on the device
                       #   (all_local - device time already spent), so every request still yields a result
--profile-set monotonic  # per-stage minima summed per cut (build_monotonic_profile.py); see ../KYUHEE_PROGRESS.md §2
--switch-cost 20       # sensitivity: +20 ms on every request whose cut differs from the previous one (default 0)
--link trace           # payload drains through the trace second by second
--folds car,bus        # other held-out modes
--folds all            # 6-fold leave-one-mode-out, plus an ALL FOLDS pooled table; tuned values go to tuned.json
--ds 16 --ts 37        # other scenario factors
--models resnet18
```

## Expected output (mobilenet, car, pooled RTT)

Kyuhee's own run is in `results/car_rate_M5_25x40/`.

| | mean | p99 |
|---|---|---|
| oracle | 182.33 | 1047.6 |
| best_fixed(train) | 343.52 | 1261.0 |
| last | 239.50 | 1065.2 |

Other saved runs (mobilenet + resnet18 unless noted), all car fold:

| folder | row 0 | timeout |
|---|---|---|
| `results/car_rate_M5_25x40/` | kept | none |
| `results/car_rate_M5_25x40_norow0_mobilenet/` | dropped | none (mobilenet only) |
| `results/car_rate_M5_25x40_norow0_timeout/` | dropped | Nghia's (aborted = timeout, no result) |
| `results/car_rate_M5_25x40_norow0_timeout_localfinish/` | dropped | timeout + finish locally |

All-fold runs with the monotonic profile are described in [`ALL_FOLDS_RESULTS.md`](ALL_FOLDS_RESULTS.md):
`results/all_rate_M5mono_25x40_norow0_timeout_localfinish_*` (Exp 1) and `results/all_rate_M5mono_25x40_norow0_*` (Exp 2).

With `--drop-row0`, best_fixed(train) p99 drops to about 874, below the adaptive policies' 1065. Car's fixed-cut latency distribution has a jump right at the top 1%, so removing 8 rows moves the p99 across it.

## Where the code comes from

| file | source |
|---|---|
| `../starter/adaptive_policies.py`, `../starter/run_policy_eval.py` | Kyuhee. `Scenario.realized_parts` gives the per-request breakdown for `--link rate` or `trace`. |
| `cuong_policies.py` | Cuong, `origin/Cuong` ae77dfd `starter/adaptive_policies.py`, unmodified |
| `../src/policy/*`, `../configs/{adaptive_v1,ans_v2}_default.json` | Nghia, `origin/Nghia` c623d72, unmodified |
| `profiles_nghia_format/*.json` | `../profiles/*.json` timings and bytes, plus the `raw_numel` / `raw_fp32_bytes` fields from Nghia's profiles |

Nghia's policies are connected through `NghiaWrap`: each request's latency breakdown is turned into a `StepFeedback`. Nghia's two-stage grids are reproduced from `run_unified_lomo_benchmark.py`. They are tuned on mean latency here, like every other policy.
