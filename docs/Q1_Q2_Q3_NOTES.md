# Q1, Q2, and Q3 Synthesis Notes (Report & Workshop Slides)

Structured reference aligning our empirical evidence with the 6-page IEEE Final Report and the 7-slide Workshop Deck (Station `S1-2`, `>= 24pt`).

---

## Q1 — Regime Boundaries & Layout Sensitivity

- **Question:** Where does the optimal split point transition as bandwidth changes, and do those boundaries hold across models and memory layouts?
- **Exact frozen-profile boundaries (25x/40x, RTT 20 ms, `src/evaluation/run_q1_q2_regimes.py`):**
  - `mobilenet_v3_large` (NCHW): 4 transitions (`all_local -> features7_13 -> features4_7 -> features2_4 -> input`). Because `features13_17` dominates CPU execution (~73% of local runtime on Apple Silicon PyTorch NCHW), intermediate bottleneck cuts (`features7_13` = 89.5 KB, `features4_7` = 127 KB, `features2_4` = 303 KB) create a rich 5-regime split landscape.
  - `resnet18` (NCHW): 1 transition (`all_local -> input` around ~41 Mb/s). Because `all_local` is already fast (`138.3 ms` at 25x), offloading rarely pays off under typical 4G/LTE bandwidths.
- **Layout sensitivity (`results/q1_q2/q1_measured_nchw_vs_nhwc.md`):**
  - Adding measured Q2 system overheads shifts MobileNetV3 NCHW boundaries by `<= 3%` (ResNet-18 `+7%`, mostly emulator RTT overshoot).
  - Switching layout from `NCHW` to `NHWC` (`channels_last`) slows MobileNetV3 device compute by ~2.2x on this PyTorch build, shifts upper boundaries by `-49%` to `-80%`, and eliminates the `features7_13` regime — proving that split boundaries are runtime/layout artifacts, not purely architectural FLOP properties.

---

## Q2 — Model vs Real System Gap (Live Harness & Switch Cost)

- **Predicted vs measured parity (`results/q1_q2/q2_live_parity_sweep.md`, 1/5/10/25/50/100 Mb/s x 5 runs at 1x/1x):**
  - Measured latency is consistently higher than the analytical model: MobileNetV3 `input` `+1.0% -> +11.8%`, ResNet-18 `layer2` `+1.4% -> +26.1%` as bandwidth increases.
  - Unmodeled terms: serialization `0.1–0.9 ms`, deserialization `0.2–1.4 ms`, `+1.6–1.7 KB` `torch.save` framing, pacer RTT overshoot `+4.6 ms`.
  - **Dominant gap:** Compute inside the live request loop runs `1.45x–1.62x` slower than isolated back-to-back stage profiling (likely CPU frequency ramp / cache coldness between paced requests).
- **Measured partition switch cost (`results/q1_q2/measured_switch_cost.md`):**
  - `preload` (all partitions resident in RAM, 22 MB MobileNet / 47 MB ResNet): `<= 0.7 ms` (`~0 ms`).
  - `reload` (`torch.load` per switch from page cache): `5.8–8.6 ms` (MobileNet), `11.7–13.9 ms` (ResNet).
  - `script` (`torch.jit.trace + freeze` per switch): `202–209 ms` (MobileNet), `53–56 ms` (ResNet) — avoidable by pre-compiling the 7–8 cuts once at startup.

---

## Q3 — AI-Native System Co-Design (Gap Ladder Proposal)

Q3 is an architectural co-design proposal grounded directly in our empirical findings from Q1, Q2, and Extension A, framed around **Gap 4 (Bounded, Verifiable Autonomy)**:

1. **Where today's boundary breaks (empirical evidence):**
   - *Model–runtime drift:* Isolated offline profiling underestimates live-loop compute by `1.45x–1.62x` (Q2) and breaks under layout changes (`NCHW` vs `NHWC`, Q1).
   - *Network–model mismatch:* Uncapped $1/B$ cost modeling over-defends once transport timeouts cap wire latency (`exp_lat_cvar` loses on mean in Exp 1), whereas timeout-aware `exp_tmo` aligns the decision model with transport abort semantics.
   - *Non-stationary / uncorrelated links:* Pure passive bandwidth history cannot predict i.i.d. white-noise links without cross-layer radio telemetry.
2. **Proposed AI-native co-design:**
   - **Joint transport-inference contract:** Expose explicit transport timeout budgets, real-time RTT, and RAN/PHY link-quality indicators (e.g., RSRP/SINR/MCS or cellular bufferbloat signals) across a thin telemetry interface rather than inferring bandwidth only after completed transfers.
   - **Online profile calibration:** Continuously recalibrate `dev_ms` and `remote_ms` using lightweight exponentially weighted residual updates so live-loop slowdown (`1.5x`) and layout differences are absorbed automatically instead of breaking fallback tail guarantees.
   - **Verifiable safety envelope (Clause 1–5 contract):** Decouple the learned probabilistic optimizer (`exp_tmo`) from a deterministic safety supervisor (`timeout + local_finish` + bounded probe schedule + explicit switch-cost budget), guaranteeing hard worst-case latency bounds even when the learned predictor is wrong.

---

## Workshop 7-Slide Outline (`>= 24pt`, Station `S1-2`)

1. **Title & Problem:** Brief 2 Split Inference + Extension A Adaptive Split Policy (`S1-2`).
2. **Q1 — Regime Boundaries & Layout Sensitivity:** NCHW vs NHWC regime map on MobileNetV3 and ResNet-18.
3. **Q2 — Model vs Real System Gap:** Predicted vs measured parity breakdown + measured switch costs (`preload`/`reload`/`script`).
4. **Extension A — Method (`exp_lat` -> `exp_lat_cvar` -> `exp_tmo`):** Jensen's inequality, timeout-aware piecewise cost $L_{\text{tmo}}$, $0.2\,\mu\text{s}$ lookup.
5. **Main Evaluation (`LOMO + 70/30`) & Acceptance Clauses 1–5:** MobileNetV3 + ResNet-18 headline results, cut-point distribution, and best-mode analysis.
6. **Ablations (A1–A5):** No-probe, no-timeout, no-local-finish, switch-cost sensitivity, and Mean–p99 Pareto frontier over $w$.
7. **Q3 Co-Design Proposal (Gap 4) & Live Demo / Backup Video (`<= 2 min`).**
