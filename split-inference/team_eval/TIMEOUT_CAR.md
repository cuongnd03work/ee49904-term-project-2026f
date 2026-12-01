# Car fold: no timeout vs Nghia's timeout vs timeout + local finish

**Summary.** How an aborted request is priced changes the results more than any other setting we tried. Without a timeout, adaptive beats the best fixed cut by about 31% on mobilenet. With a timeout it beats it by only 2–4%, and the top three policies are within about 3 ms of each other. On resnet18, all_local (= Cuong's exp_lat) has the best p99 in every variant, while hm and ema edge it on the mean once a timeout is on.

## Setup (same in all runs)

| | |
|---|---|
| script | `team_eval/run_all_policies.py` (all 13 policies, one loop, mean-latency tuning) |
| profile | team M5 profiles, 4 threads |
| scenario | 25x / 40x, RTT 5/20/50 ms, pooled |
| link model | `rate` (one rate per request) |
| fold | test = car (8 traces), train = other 32 |
| trace row 0 | dropped (`--drop-row0`) |
| **only difference** | how a slow request is handled |

| variant | flag | aborted request costs |
|---|---|---|
| no timeout | (none) | the full transfer, however long |
| Nghia's timeout | `--timeout` | device + ser + timeout. No result is produced, yet it is counted as done |
| timeout + local finish | `--timeout-local-finish` | device + ser + timeout + (all_local − device time already spent). The request still produces a result |

The timeout is max(0.25 s, 2.5 × all_local): 2663 ms for mobilenet and 393 ms for resnet18. It is Nghia's rule. The 2.5× factor has no cited source.

```bash
cd split-inference/team_eval
$SPLIT_VENV/bin/python run_all_policies.py --models mobilenet_v3_large --drop-row0       # no timeout
$SPLIT_VENV/bin/python run_all_policies.py --drop-row0 --timeout                         # Nghia's
$SPLIT_VENV/bin/python run_all_policies.py --drop-row0 --timeout-local-finish            # local finish
```

## mobilenet_v3_large (pooled RTT)

Each cell is mean / p99 in ms.

| Policy | Author | no timeout | Nghia's timeout | timeout + local finish |
|---|---|---|---|---|
| oracle | Ref | 181.54 / 788.3 | 181.54 / 788.3 | 181.54 / 788.3 |
| best_fixed(train) | Ref | 339.23 / 873.7 (features4_7) | 206.83 / 1633.5 (features2_4) | 215.60 / 1633.5 (features2_4) |
| last | Kyuhee | **234.07** / 1065.2 | 202.67 / 1065.2 | 207.85 / 1065.2 |
| ema | Kyuhee | 245.90 / 1065.2 | **202.30** / 1065.2 | 210.15 / 1065.2 |
| adaptive_p1 | Nghia | 263.95 / 1065.2 | 203.22 / 1065.2 | **206.84** / 1065.2 |
| exp_lat | Cuong | 240.25 / 1065.2 | 208.11 / 1065.2 | 212.57 / 1065.2 |
| hm | Kyuhee | 256.80 / 1065.2 | 207.52 / 1065.2 | 213.42 / 1065.2 |
| exp_lat_cvar | Cuong | 243.84 / 1065.2 | 224.10 / 1065.2 | 227.69 / 1065.2 |
| ans_ns | Nghia | 301.49 / 1107.5 | 222.93 / 1065.2 | 227.97 / 1065.2 |
| robust_hm | Kyuhee | 255.22 / 1065.2 | 225.93 / 1065.2 | 229.64 / 1065.2 |
| vanilla_ans | Nghia (baseline) | 539.49 / 1582.9 | 250.02 / 2663.6 | 262.00 / 3728.3 |

| | no timeout | Nghia's timeout | timeout + local finish |
|---|---|---|---|
| best adaptive gain vs BF(train), mean | +31.0% (last) | +2.2% (ema) | +4.1% (adaptive_p1) |
| p99 winner | fixed (874 vs 1065) | adaptive (1065 vs 1634) | adaptive (1065 vs 1634) |

## resnet18 (pooled RTT)

Each cell is mean / p99 in ms.

| Policy | Author | Nghia's timeout | timeout + local finish |
|---|---|---|---|
| oracle | Ref | 144.38 / 157.2 | 144.38 / 157.2 |
| best_fixed(train) = all_local | Ref | 157.17 / 157.2 | 157.17 / 157.2 |
| hm | Kyuhee | **156.19** / 216.4 | **156.25** / 216.4 |
| ema | Kyuhee | 156.79 / 256.6 | 156.87 / 256.6 |
| exp_lat, exp_lat_cvar | Cuong | 157.17 / **157.2** | 157.17 / **157.2** |
| last | Kyuhee | 157.54 / 247.9 | 157.54 / 247.9 |
| adaptive_p1 | Nghia | 157.98 / 293.7 | 158.14 / 293.7 |
| ans_ns | Nghia | 158.37 / 317.7 | 158.78 / 317.7 |

The resnet18 run without a timeout (row 0 kept, `results/car_rate_M5_25x40/`) has exp_lat = all_local at 157.17 as the best mean. All other adaptive policies are 2–7% worse there.

## Reading it

- **Nghia's timeout favors the fixed cut and other outage-prone choices.** An aborted request produces no result but is counted as finished at the timeout. On mobilenet it makes the fixed cut ~9 ms cheaper than the local-finish version.
- **Local finish is the honest variant if we keep a timeout.** Every request still yields a result. The adaptive gain grows from 2.2% to 4.1%.
- **With a timeout, the mobilenet top three (adaptive_p1, last, ema) are within ~3 ms.** The winner changes between variants, so a single car fold can't separate them.
- **resnet18:** offloading barely helps. all_local (= exp_lat) has the best tail in every variant.
- **Open decision:** whether to use a timeout at all, and with what factor. It moves the adaptive gain from ~31% to ~2–4%, and 2.5× has no source.

## Caveats

- Car fold only (8 test traces). Use all 6 folds before ranking policies.
- In the resnet18 profile, `layer4` device time is larger than `all_local`, which is a profiling artifact. With local finish, a `layer4` request that times out gets 0 ms of remaining work.
