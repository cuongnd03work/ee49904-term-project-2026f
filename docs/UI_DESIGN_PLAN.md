# Interactive Offline UI Design Plan (`src/ui/`)

## Design Goals
1. **100% Offline & Zero External Dependencies:** Runs via Python 3.10+ standard library (`ThreadingHTTPServer`) with local CSS/JS/Canvas (no external CDN scripts), ensuring reliable live presentation at the Workshop.
2. **Real Backend Execution on Any Trace:** Loads frozen profiles (`profiles/{nchw,nhwc}/`) and frozen `model_states.json` (selecting a fold where the chosen trace is held out as test for zero test leakage) or fits leak-free on the fly, and supports uploading/pasting custom CSV traces.
3. **One-Command Startup:** `python3 -m src.ui.server --port 8080` → open `http://127.0.0.1:8080`.

---

## Feature Checklist

### Control Sidebar
- **Model & Layout Selector:** `mobilenet_v3_large` / `resnet18`, `NCHW` / `NHWC`.
- **Trace Picker + Custom CSV Upload:** All 40 Belgian 4G/LTE traces grouped by mobility mode (with step count & median bandwidth) plus upload/paste of any custom `(elapsed_s, bw_mbps[, rtt_ms])` CSV.
- **Scenario Controls:** RTT (`5 / 20 / 50 ms`), `ds` (`25x`), `ts` (`40x`), per-switch penalty `C` (`0–50 ms`), `exp_tmo` risk weight $w$ (`0.00–0.20`), and toggles for `Timeout` and `Local Finish` (`no_row0` is always enforced by default).
- **Policy Comparison Selectors:** Primary policy (`exp_tmo`, `exp_lat`, `exp_lat_cvar`, `oracle`, `best_fixed(train)`) vs Compare policy.

### Tab 1 — Live Split Studio (Workshop Demo View)
- **Playback Controls:** Play/Pause, `-1`/`+1` step, Reset, speed selector (`1 / 2 / 4 / 8 / 16 Hz`), `Reveal up to t` progressive playback toggle, interactive timeline scrubber, and `Reset Zoom`.
- **Dual-Lane Animated DNN Pipeline Schematic:** Highlights the active split cut in real time (cyan Device stages, glowing amber active cut wire + payload KB, violet Server stages, red `TIMEOUT + LOCAL FINISH` badge, teal `PROBE` badge) comparing Primary vs Compare policy side-by-side.
- **Live KPI Strip:** Mean latency, Gain vs `best_fixed(train)`, p99, Deadline Miss%, Switches/100, Probes, Decision overhead (µs), and active `best_fixed` cut names.
- **3 Synchronized Interactive Charts (aligned X-axes, scroll-wheel zoom, drag-to-pan, click-to-jump, double-click reset):**
  1. Bandwidth Timeline (Mb/s) overlaid with non-overlapping analytical regime boundary pills.
  2. Cut-Point Trajectory (`Primary` vs `Oracle` vs `Compare`) with Probe & Timeout markers.
  3. End-to-End Request Latency (ms) vs `all_local` SLA deadline line.
- **Step-`t` Latency Breakdown Bar:** Exact color-coded decomposition (with inline legend) into `dev`, `ser`, `tx`, `rtt`, `des`, `rem`, `loc_fin`, and `sw`.

### Tab 2 — Scorecard & Cut Distribution
- **Full 6-Policy Comparison Table:** `oracle`, `best_fixed(train)`, `best_fixed(hindsight)`, `exp_lat`, `exp_lat_cvar`, `exp_tmo` (Mean, Gain vs BF, p50, p95, p99, Max, Miss%, Timeout%, Sw/100, Probes, Det%, Decide µs).
- **Cut-Point Usage Distribution:** Visual stacked bars + exact count and percentage table across every split point for every policy.
- **Latency CDF Chart:** Multi-policy cumulative latency distribution with `p95`, `p99`, and `all_local` reference markers.

### Tab 3 — Official Results & Q1 Regimes Explorer
- **Q1 Regime Boundaries Panel:** Exact analytical thresholds for both `NCHW` and `NHWC` across RTT `5 / 20 / 50 ms`.
- **Official `LOMO + 70/30` Results Browser:** Loads saved `results/main_lomo7030_{nchw,nhwc}/` tables (`Overall Pooled`, `Unseen vs Seen-30%`, `Per-Mode`, and sortable `25-Fold` ranking) directly inside the browser.
