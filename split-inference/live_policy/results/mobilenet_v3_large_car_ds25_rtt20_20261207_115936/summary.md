# Live-harness policy run: mobilenet_v3_large, car traces, device 25x (sleep-padded), server 1x, RTT 20 ms

- traces: 8 × first 100 requests (row 0 dropped) = 800 requests per policy
- parameters and best_fixed(train) from `../team_eval/results/car_rate_M5mono_25x1_norow0_20261207_115822/tuned.json` (fold car, tuned in the simulator at 25x/1x)
- measured = client end-to-end time on the live harness; predicted = scenario model (monotonic profile, same factors)

| policy | mean meas | p95 | p99 | mean pred | meas/pred | vs oracle(model) | switches/100 | cuts used |
|---|---|---|---|---|---|---|---|---|
| oracle(model) | 261.0 | 433.3 | 668.2 | 206.5 | 1.264 | +0.0% | 20.6 | features2_4:617, input:143, features4_7:33, features7_13:4, all_local:3 |
| best_fixed(train) | 429.9 | 448.0 | 638.9 | 314.7 | 1.366 | +64.7% | 0.0 | features4_7:800 |
| exp_lat | 324.1 | 485.9 | 1166.2 | 247.8 | 1.308 | +24.2% | 21.2 | features2_4:557, features4_7:165, input:48, features7_13:20, all_local:10 |
| exp_lat_cvar | 348.4 | 568.8 | 1199.0 | 255.3 | 1.365 | +33.5% | 19.7 | features2_4:554, features4_7:151, features7_13:83, all_local:12 |
| all_local | 1687.6 | 1718.8 | 1743.9 | 1053.3 | 1.602 | +546.6% | 0.0 | all_local:800 |
