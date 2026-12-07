# live_policy: policies on the live harness

Our Oct 15 plan evaluates the adaptive policy on both testbeds: the scenario model and the live
harness. It also plans a workshop demo of the policy shifting cuts along a bandwidth trace. This
folder does both.

```bash
cd split-inference/team_eval      # 1. tune in the simulator at the live setting (car fold, ~1 min)
~/split-inference-venv/bin/python run_all_policies.py --folds car --profile-set monotonic --drop-row0 \
    --ts 1 --rtts 20 --models mobilenet_v3_large
cd ../live_policy                 # 2. run on the live harness (~40 min)
~/split-inference-venv/bin/python run_live_policy.py --tuned ../team_eval/results/<that run>/tuned.json
# demo: add --verbose --max-steps 60 --policies exp_lat_cvar to print every request
```

## Testbed

| | value | why |
|---|---|---|
| harness | Nghia's `LiveSocketEnv` (`src/env/`, origin/Nghia c623d72, unmodified) driving the kit's unmodified `split_serve.py --role server` | real loopback TCP, the kit's pacer, real `torch.save` / `torch.load` |
| device | the M5's real head compute, padded with sleep up to **25x** (`emulate_device_slowdown`) | at 1x/1x all_local always wins (`../q2_live`), so a policy would never switch. 25x is the team scenario factor |
| server | the M5 itself, **1x** | the harness cannot run the server faster than the machine |
| RTT | 20 ms, slept by the server | middle of our 5/20/50 |
| traces | the 8 car traces (the test fold), first 100 requests each, row 0 dropped: 800 requests per policy | this run took 41 min. The full car fold (3,337 requests) would take about 4x as long, about 2.8 h |
| policies | oracle(model), best_fixed(train), exp_lat, exp_lat_cvar, all_local | final candidates + references |
| parameters | tuned in the simulator at 25x/1x, RTT 20, car fold (`team_eval/results/car_rate_M5mono_25x1_norow0_20261207_115822/`) | same setting as the live run. exp_lat: n_bins 20, probe 1. exp_lat_cvar: n_bins 15, probe 1. best_fixed: features4_7 |

- This is **not** the 25x/40x scenario. It is a slow device with an M5-class edge server.
- The sleep padding is an emulation, not a phone.
- oracle(model) picks the cut with the lowest *predicted* latency at the true bandwidth. A live oracle
  over realized latencies would need every cut run for every request.
- No timeout here (as in Exp 2).

## Result `results/mobilenet_v3_large_car_ds25_rtt20_20261207_115936/`

| policy | mean live (ms) | p95 | p99 | mean predicted | live / predicted | vs oracle(model) | switches / 100 |
|---|---|---|---|---|---|---|---|
| oracle(model) | **261.0** | 433.3 | 668.2 | 206.5 | 1.26 | — | 20.6 |
| exp_lat | 324.1 | 485.9 | 1166.2 | 247.8 | 1.31 | +24% | 21.2 |
| exp_lat_cvar | 348.4 | 568.8 | 1199.0 | 255.3 | 1.36 | +33% | 19.7 |
| best_fixed(train) | 429.9 | 448.0 | **638.9** | 314.7 | 1.37 | +65% | 0 |
| all_local | 1687.6 | 1718.8 | 1743.9 | 1053.3 | 1.60 | +547% | 0 |

**The ranking by mean is the same live and in the model:** oracle < exp_lat < exp_lat_cvar <
best_fixed < all_local. Both adaptive policies beat the best fixed cut by 19–25% on the mean.

**The tail does not transfer.**

- best_fixed has the lowest p99 here: 639 ms, against 1166 / 1199 ms for the adaptive policies.
- The adaptive policies sometimes pick all_local or features7_13. Live, all_local costs 1688 ms, not
  the 1053 ms the model predicts, so every fallback costs 60% more than the policy expects.
- car_0008 has a 0.1 Mb/s outage. It produces the 7.7–10.5 s worst cases for best_fixed, exp_lat and
  exp_lat_cvar.
- With 800 requests, p99 rests on 8 requests.

**Why live is slower than the model** (median per component, steps.csv):

| term | live vs model |
|---|---|
| transfer (pacer) | within 1–3 ms of bytes / bandwidth |
| RTT | +5 ms over the 20 ms target (q2_live: +4.6) |
| ser + deser | 0.7–2.0 ms, not in the model |
| device compute | **×1.45 to ×1.62** over the stage profile; the sleep padding multiplies the gap by 25 |
| server compute | **+10 to +23 ms** (×1.25 to ×1.70) |

This is the same live-loop compute gap as in `../q2_live`. Its cause is still not isolated.
