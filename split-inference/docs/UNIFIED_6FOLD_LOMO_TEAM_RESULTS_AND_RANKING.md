# Unified 6-Fold LOMO Benchmark — Team Results & Policy Deployment Ranking

**Course:** KAIST EE49904 AI-Native Networking (Fall 2026) — Brief 2 (Split Inference), Extension A  
**Team:** Dai Nghia Tran, Duc Cuong Nguyen, Kyuhee Bak  
**Hardware / Server:** `ROSE` (Dual Intel Xeon Silver 4214R, `EE_SPLIT_THREADS=4`, `bayesian-changepoint 1.2.2`)  
**Variant Reported:** `no_row0__tmo_on` (Primary: TCP slow-start `row 0` stripped, realistic client hard socket timeout enabled)  
**Source Artifacts:** `results/unified_lomo_ds25_ts40/no_row0__tmo_on/` (`UNIFIED_LOMO_REPORT.md`, `summary_pooled.csv`, `summary_macro.csv`, `tuned_winners.csv`)

---

## 1. Apples-to-Apples Experimental Setup

To compare every team policy on **identical physics, zero data leakage, and zero profile artifacts**, all 13 policies were evaluated inside one unified benchmark harness (`src/run_unified_lomo_benchmark.py`):

- **Dataset:** All **40 full-route Belgian 4G/LTE traces** (**17,996 steps** per RTT; **53,988 steps** per model across all 3 RTTs) covering all 6 mobility modes (`bicycle`: 2, `bus`: 11, `car`: 8, `foot`: 8, `train`: 3, `tram`: 8), with the TCP slow-start `row 0` artifact removed (`no_row0`, floor `0.10 Mbps`).
- **Validation Protocol (Strict Clause 1 OOD):** **6-Fold Leave-One-Mobility-Mode-Out (LOMO)**. In each fold, 1 entire mobility mode is held out for testing and the other 5 modes are used for tuning — every trace is tested **exactly once** on an unseen mobility mode with zero random-seed or split-ratio variance.
- **Hardware & Network Setting (Team-Aligned):**
  - Monotonic **`ROSE` Q2-calibrated stage profiles** (`splitlib.profile_stages()` for `dev_ms`/`remote_ms` + live `split_serve.py` for `tx_bytes`/`ser_ms`/`deser_ms`) for `resnet18` and `mobilenet_v3_large` (NCHW).
  - Scenario scaling: **`device_slowdown = 25x`**, **`tail_speedup = 40x`** (`T_local = 605.0 ms` for ResNet-18; `396.8 ms` for MobileNetV3-Large).
  - Network RTTs: **`{5, 20, 50} ms`**, Deadline SLA: `1.0 × T_local`, Hard socket timeout: `max(0.25 s, 2.5 × T_local)` (`1,512.5 ms` for R18; `992.1 ms` for MBv3).
- **Fairness Guarantees:**
  - Teammate policies (**Kyuhee:** `last`, `ema`, `hm`, `robust_hm`, `last+probe0`; **Cuong:** `exp_lat`, `exp_lat_cvar`) run **100% unmodified** through a thin causal adapter (`src/teammate_policies/adapter.py`), keeping their original search grids and minimum `mean_ms` tuning objective.
  - Our policies (**Priority 1:** `adaptive_p1` [White-Box], **Priority 2:** `ans_ns` [Black-Box, 0% Edge Profile], **Baseline:** `vanilla_ans`) optimize their multi-objective score (`rel_regret + 0.5 × miss_rate + 0.1 × switch_rate`).
  - Both **`best_fixed(train)`** (realistic causal static baseline chosen on each fold's training set) and **`best_fixed(hindsight)`** (strict per-trace offline oracle-fixed ceiling) are reported side by side.

> **Note on Ablation Variants:** This document reports the Primary variant (**`no_row0` + `hard_timeout=True`**). The **`hard_timeout=False`** (matching the original no-timeout simulator) and **`keep_row0`** ablations will be run next so the team can inspect both operating modes side by side.

---

## 2. Headline Results — 3-RTT Average Across All 40 Traces (53,988 Steps / Model)

*Tables below average pooled metrics across `RTT ∈ {5, 20, 50} ms` under `M1: per_model + pooled_rtt` (1 tuned config per fold evaluated across all 3 RTTs). **Bold** highlights the best adaptive policy in each column.*

### 2.1 `ResNet-18` (`25x/40x`, `T_local = 605.0 ms`, 2 Optimal Regimes: `all_local` ↔ `input`)

| Policy | Family / Owner | 3-RTT Mean (ms) | **p95 (ms)** | **p99 (ms)** | Dyn Regret | Gain vs BF(train) | Gain vs BF(hind) | **Miss%** | **Sw/100** | Avg Probes | Replan p99 (us) | Wins vs Train |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `oracle` | Reference | 250.46 | 605.0 | 605.0 | +0.0% | +58.60% | +44.91% | 0.00% | 6.19 | 0 | 0.0 | 40/40 |
| `best_fixed(hindsight)` | Reference (Offline) | 454.15 | 605.0 | 765.7 | +81.9% | +24.93% | 0.00% | 1.54% | 0.00 | 0 | 0.0 | 23–25/40 |
| `best_fixed(train)` | Reference (Causal) | 605.01 | 605.0 | 605.0 | +142.7% | 0.00% | -33.29% | 0.00% | 0.00 | 0 | 0.0 | — |
| **`adaptive_p1`** | **Ours (White-Box)** | 283.12 | **605.0** | **1,308.8** | +13.1% | +53.20% | +37.71% | **4.82%** | 5.36 | 368 | 655.8 | **40/40** |
| **`ema`** | **Kyuhee (White-Box)** | **280.54** | 635.4 | 1,514.0 | **+12.1%** | **+53.63%** | **+38.28%** | 5.34% | **3.65** | **302** | **7.5** | **40/40** |
| **`ans_ns`** | **Ours (Black-Box, 0% Edge)** | 283.04 | 620.1 | 1,453.4 | +13.1% | +53.22% | +37.73% | 5.22% | 5.65 | 357 | 832.2 | **40/40** |
| `last` | Kyuhee (White-Box) | 289.90 | 677.1 | 1,407.4 | +15.8% | +52.08% | +36.22% | 6.93% | 11.22 | 817 | 8.3 | 40/40 |
| `hm` | Kyuhee (White-Box) | 298.19 | 719.5 | 1,514.0 | +19.1% | +50.71% | +34.40% | 9.34% | 13.69 | 1,175 | 9.2 | 39–40/40 |
| `exp_lat` | Cuong (White-Box) | 320.15 | 715.3 | 1,514.0 | +27.9% | +47.08% | +29.56% | 12.57% | 27.41 | 2,094 | 9.0 | 39–40/40 |
| `vanilla_ans` | Baseline (Black-Box) | 326.42 | 952.3 | 1,514.0 | +30.4% | +46.05% | +28.18% | 9.57% | 1.41 | 126 | 93.9 | 37–38/40 |
| `robust_hm` | Kyuhee (White-Box) | 354.21 | 716.0 | 1,514.0 | +41.6% | +41.46% | +22.06% | 16.42% | 32.61 | 2,777 | 9.6 | 39/40 |
| `exp_lat_cvar` | Cuong (White-Box) | 363.81 | 714.3 | 1,504.9 | +45.5% | +39.87% | +19.93% | 18.49% | 41.48 | 3,229 | 9.0 | 39/40 |
| `last+probe0` | Ablation (No Probe) | 544.37 | 605.0 | 605.0 | +118.2% | +10.02% | -19.91% | 0.41% | 0.41 | 40 | 7.9 | 33–35/40 |

### 2.2 `MobileNetV3-Large` (`25x/40x`, `T_local = 396.8 ms`, 4 Optimal Regimes: `all_local` ↔ `f4_7` ↔ `f2_4` ↔ `input`)

| Policy | Family / Owner | 3-RTT Mean (ms) | **p95 (ms)** | **p99 (ms)** | Dyn Regret | Gain vs BF(train) | Gain vs BF(hind) | **Miss%** | **Sw/100** | Avg Probes | Replan p99 (us) | Wins vs Hind |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `oracle` | Reference | 209.80 | 394.6 | 396.8 | +0.0% | +49.93% | +32.86% | 0.00% | 26.06 | 0 | 0.0 | 40/40 |
| `best_fixed(hindsight)` | Reference (Offline) | 311.94 | 396.8 | 465.6 | +49.2% | +25.69% | 0.00% | 1.70% | 0.00 | 0 | 0.0 | — |
| `best_fixed(train)` | Reference (Causal) | 421.25 | 396.8 | 747.8 | +102.9% | 0.00% | -35.46% | 1.09% | 0.00 | 0 | 0.0 | 0/40 |
| **`adaptive_p1`** | **Ours (White-Box)** | 232.32 | **396.8** | **816.2** | +10.8% | +44.57% | +25.63% | **4.15%** | 10.06 | 298 | 589.2 | **37–38/40** |
| **`ema`** | **Kyuhee (White-Box)** | **231.39** | **396.8** | 959.6 | **+10.4%** | **+44.79%** | **+25.93%** | 4.16% | 16.22 | **265** | **7.4** | **38/40** |
| `last` | Kyuhee (White-Box) | 233.47 | 398.8 | 944.1 | +11.4% | +44.30% | +25.26% | 4.40% | 27.51 | 527 | 7.6 | 36–37/40 |
| `hm` | Kyuhee (White-Box) | 240.80 | 415.1 | 1,177.9 | +14.9% | +42.56% | +22.91% | 6.01% | 18.48 | 939 | 8.6 | 37–38/40 |
| **`ans_ns`** | **Ours (Black-Box, 0% Edge)** | 243.99 | 432.6 | 993.6 | +16.5% | +41.81% | +21.87% | 6.38% | **8.66** | 434 | 720.6 | 33/40 |
| `exp_lat` | Cuong (White-Box) | 246.46 | 410.0 | 995.3 | +17.5% | +41.18% | +21.12% | 6.11% | 48.17 | 1,528 | 7.6 | 29–31/40 |
| `robust_hm` | Kyuhee (White-Box) | 259.45 | 410.7 | 1,088.7 | +23.8% | +38.11% | +16.93% | 6.04% | 34.69 | 2,020 | 9.4 | 28–29/40 |
| `exp_lat_cvar` | Cuong (White-Box) | 267.24 | 412.4 | 955.1 | +27.6% | +36.27% | +14.40% | 7.09% | 63.66 | 2,821 | 7.7 | 27–28/40 |
| `vanilla_ans` | Baseline (Black-Box) | 275.57 | 794.0 | 993.6 | +31.6% | +34.29% | +11.73% | 13.64% | 2.78 | 243 | 82.0 | 30–32/40 |
| `last+probe0` | Ablation (No Probe) | 344.98 | 396.8 | 396.8 | +65.2% | +17.86% | -10.64% | 0.45% | 5.21 | 40 | 7.0 | 14–15/40 |

---

## 3. Detailed Per-RTT Breakdown (`RTT = 5 / 20 / 50 ms`, `M1`)

### 3.1 `ResNet-18` (Pooled Mean / p99 / Miss% / Sw/100)

| Policy | `RTT = 5 ms` | `RTT = 20 ms` | `RTT = 50 ms` |
| :--- | :---: | :---: | :---: |
| `oracle` | 232.23 ms (`p99=605`) | 245.93 ms (`p99=605`) | 273.22 ms (`p99=605`) |
| `best_fixed(hindsight)` | 443.27 ms (`p99=930`) | 451.55 ms (`p99=669`) | 467.62 ms (`p99=699`) |
| **`adaptive_p1`** | **264.87 ms** (`p99=1330`, `miss=4.72%`, `sw=5.2`) | **278.37 ms** (`p99=1289`, `miss=4.77%`, `sw=5.3`) | **306.10 ms** (`p99=1308`, `miss=4.98%`, `sw=5.6`) |
| **`ema`** | **262.48 ms** (`p99=1514`, `miss=5.21%`, `sw=3.5`) | **275.77 ms** (`p99=1514`, `miss=5.33%`, `sw=3.6`) | **303.36 ms** (`p99=1514`, `miss=5.48%`, `sw=3.9`) |
| **`ans_ns` (Black-Box)** | **264.59 ms** (`p99=1435`, `miss=5.08%`, `sw=5.6`) | **278.68 ms** (`p99=1445`, `miss=5.20%`, `sw=5.7`) | **305.85 ms** (`p99=1480`, `miss=5.37%`, `sw=5.7`) |
| `last` | 271.19 ms (`p99=1428`, `miss=6.68%`, `sw=10.8`) | 285.62 ms (`p99=1429`, `miss=6.91%`, `sw=11.2`) | 312.90 ms (`p99=1366`, `miss=7.19%`, `sw=11.7`) |
| `hm` | 278.32 ms (`p99=1514`, `miss=8.96%`, `sw=13.0`) | 292.54 ms (`p99=1514`, `miss=9.19%`, `sw=13.4`) | 323.72 ms (`p99=1514`, `miss=9.86%`, `sw=14.7`) |
| `exp_lat` | 300.64 ms (`p99=1514`, `miss=12.20%`, `sw=26.7`) | 315.45 ms (`p99=1514`, `miss=12.51%`, `sw=27.4`) | 344.35 ms (`p99=1514`, `miss=13.00%`, `sw=28.2`) |
| `robust_hm` | 334.47 ms (`p99=1514`, `miss=15.95%`, `sw=31.7`) | 349.30 ms (`p99=1514`, `miss=16.30%`, `sw=32.4`) | 378.86 ms (`p99=1514`, `miss=17.02%`, `sw=33.8`) |
| `exp_lat_cvar` | 347.33 ms (`p99=1494`, `miss=18.40%`, `sw=41.4`) | 359.88 ms (`p99=1507`, `miss=18.52%`, `sw=41.5`) | 384.20 ms (`p99=1514`, `miss=18.55%`, `sw=41.5`) |

### 3.2 `MobileNetV3-Large` (Pooled Mean / p99 / Miss% / Sw/100)

| Policy | `RTT = 5 ms` | `RTT = 20 ms` | `RTT = 50 ms` |
| :--- | :---: | :---: | :---: |
| `oracle` | 190.88 ms (`p99=397`) | 205.12 ms (`p99=397`) | 233.39 ms (`p99=397`) |
| `best_fixed(hindsight)` | 299.04 ms (`p99=447`) | 308.81 ms (`p99=460`) | 327.98 ms (`p99=490`) |
| **`adaptive_p1`** | **213.87 ms** (`p99=820`, `miss=3.55%`, `sw=10.0`) | **227.97 ms** (`p99=823`, `miss=3.92%`, `sw=10.1`) | **255.12 ms** (`p99=806`, `miss=4.99%`, `sw=10.1`) |
| **`ema`** | **213.03 ms** (`p99=994`, `miss=3.63%`, `sw=16.0`) | **226.64 ms** (`p99=994`, `miss=3.93%`, `sw=16.2`) | **254.48 ms** (`p99=892`, `miss=4.91%`, `sw=16.5`) |
| `last` | 214.73 ms (`p99=981`, `miss=3.75%`, `sw=27.2`) | 228.86 ms (`p99=953`, `miss=4.17%`, `sw=27.5`) | 256.83 ms (`p99=898`, `miss=5.29%`, `sw=27.9`) |
| `hm` | 221.93 ms (`p99=1178`, `miss=4.88%`, `sw=17.9`) | 236.12 ms (`p99=1178`, `miss=5.56%`, `sw=18.3`) | 264.34 ms (`p99=1178`, `miss=7.58%`, `sw=19.3`) |
| **`ans_ns` (Black-Box)** | **226.32 ms** (`p99=994`, `miss=5.78%`, `sw=8.5`) | **239.75 ms** (`p99=994`, `miss=6.31%`, `sw=8.6`) | **265.92 ms** (`p99=994`, `miss=7.06%`, `sw=8.9`) |
| `exp_lat` | 226.15 ms (`p99=994`, `miss=4.42%`, `sw=46.6`) | 239.82 ms (`p99=999`, `miss=5.17%`, `sw=46.7`) | 273.42 ms (`p99=994`, `miss=8.74%`, `sw=51.2`) |
| `robust_hm` | 239.88 ms (`p99=1089`, `miss=4.42%`, `sw=33.0`) | 254.55 ms (`p99=1089`, `miss=5.27%`, `sw=34.1`) | 283.93 ms (`p99=1089`, `miss=8.44%`, `sw=37.0`) |
| `exp_lat_cvar` | 249.48 ms (`p99=981`, `miss=4.61%`, `sw=63.0`) | 262.88 ms (`p99=937`, `miss=5.71%`, `sw=63.6`) | 289.37 ms (`p99=947`, `miss=10.96%`, `sw=64.3`) |

---

## 4. Per-Mobility-Mode Breakdown (`RTT = 20 ms`, `M1`)

| Mode (`N`) | `ResNet-18`: Oracle / `adaptive_p1` / `ans_ns` / `last` / `exp_lat` | `MobileNetV3`: Oracle / `adaptive_p1` / `ans_ns` / `last` / `exp_lat` |
| :--- | :--- | :--- |
| **`bicycle`** (2) | 252.6 / **282.3** (`sw=4.6`) / **280.2** (`sw=4.3`) / 294.3 (`sw=11.6`) / 327.2 (`sw=30.1`) | 210.4 / **231.4** (`sw=11.2`) / 246.1 (`sw=8.9`) / 232.0 (`sw=30.7`) / 246.6 (`sw=53.2`) |
| **`bus`** (11) | 216.6 / **241.2** (`sw=3.5`) / **239.7** (`sw=3.7`) / 244.7 (`sw=6.9`) / 267.5 (`sw=19.2`) | 189.7 / **208.8** (`sw=8.9`) / 218.1 (`sw=6.2`) / 208.1 (`sw=25.2`) / 215.6 (`sw=38.6`) |
| **`car`** (8) | 204.5 / **223.3** (`sw=2.8`) / **223.9** (`sw=3.0`) / 225.6 (`sw=5.3`) / 244.1 (`sw=14.3`) | 182.9 / **196.8** (`sw=7.1`) / 205.0 (`sw=5.1`) / 197.7 (`sw=21.2`) / 205.7 (`sw=35.5`) |
| **`foot`** (8) | 243.4 / **271.3** (`sw=4.7`) / **271.2** (`sw=4.8`) / 279.9 (`sw=10.1`) / 315.7 (`sw=28.2`) | 205.3 / **225.2** (`sw=8.4`) / 237.7 (`sw=6.9`) / 225.9 (`sw=27.3`) / 238.6 (`sw=50.3`) |
| **`train`** (3, hardest) | 309.9 / **384.0** (`sw=10.5`) / **380.6** (`sw=10.4`) / 393.0 (`sw=21.3`) / 449.2 (`sw=49.2`) | 241.8 / **286.4** (`sw=19.0`) / 306.3 (`sw=16.7`) / 289.2 (`sw=45.0`) / 303.0 (`sw=64.1`) |
| **`tram`** (8) | 251.0 / **283.3** (`sw=6.1`) / **287.4** (`sw=7.1`) / 294.1 (`sw=13.3`) / 316.2 (`sw=28.4`) | 204.3 / **227.4** (`sw=8.8`) / 238.6 (`sw=9.1`) / 228.9 (`sw=23.6`) / 240.5 (`sw=47.5`) |

---

## 5. Tuning Scope & Cross-RTT Generalization (`M1` vs `M2` vs `M3` vs `M4`)

Evaluating all 4 tuning scopes (`{per_model, shared_model} × {pooled_rtt, per_rtt}`) across the full **3×3 Cross-RTT matrix** (`tune@5/20/50 × eval@5/20/50`) reveals two decisive operational insights:

1. **One Shared Config (`M3: shared_model + pooled_rtt`) Works Across BOTH Models and ALL RTTs for `adaptive_p1`:**
   - On `ResNet-18`, `M3 shared` achieves **`264.58 / 278.36 / 305.94 ms`** — slightly **outperforming** `M1 per_model` (`264.87 / 278.37 / 306.10 ms`)!
   - On `MobileNetV3-Large`, `M3 shared` achieves **`213.79 / 227.81 / 255.26 ms`** (`38/40` hindsight wins at every RTT!) — again matching/beating `M1 per_model` (`213.87 / 227.97 / 255.12 ms`)!
   - By contrast, Kyuhee's `ema` requires **model-specific tuning** (`alpha = 0.3` for ResNet-18 vs. `alpha = 0.6` for MobileNetV3).
   - For Black-Box `ans_ns`, `M3 shared` also remains within `< 0.5 ms` of `M1` (`279.23 ms` vs `278.68 ms` on R18; `239.28 ms` vs `239.75 ms` on MBv3).
2. **`pooled_rtt` Strictly Beats `per_rtt` Under Cross-RTT Deployment:**
   - `adaptive_p1` is virtually **RTT-invariant** (`±0.3 ms` across the entire 3×3 Cross-RTT matrix) because its `CostModel(bw_hat, rtt_hat)` explicitly accounts for RTT physics.
   - However, tuning on a single RTT (`per_rtt`) causes noticeable cross-RTT degradation for `ans_ns` (`tune@50 → eval@5` on MBv3 degrades by **`+4.58 ms`**: `226.32 → 230.90 ms`), `exp_lat` (`+4.18 ms`), and `exp_lat_cvar` (`tune@5 → eval@50` degrades by **`+7.82 ms`**: `288.95 → 296.77 ms`).
   - **Takeaway:** Always tune with **`pooled_rtt`** (and `shared_model + pooled_rtt` for P1) for deployment robustness.

---

## 6. Objective Policy Ranking & Deployment Recommendation

### 6.1 Overall Ranking Table

| Rank | Policy | Category | Key Strengths | Key Trade-Offs / Limitations | Recommended Deployment Role |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **#1** | **`adaptive_p1`** *(Ours)* | White-Box (BOCPD + Dual-EMA + Hysteresis + Backoff Probe) | **#1 Tail Latency** (`p95`/`p99`: **-143 to -205 ms** lower `p99` than `ema`), **#1 SLA (`Miss%`)**, **1.6×–6.3× fewer switches** on 4-regime MBv3, **single shared config (`M3`)** works across all models & RTTs, passes Clause 3 (`p99 = 589–656 us < 1 ms`). | Slightly higher mean than `ema` by `0.9–2.6 ms` (`< 1%`) because it explicitly protects SLA & tail; ~`0.6 ms` compute overhead vs `~7 us` for `ema`. | **Primary Production Policy** whenever edge-server compute profiles are known (best all-around balance of latency, tail SLA, stability, and zero per-model retuning). |
| **#2** | **`ema`** *(Kyuhee)* | White-Box (Single-speed EMA + Fixed Probe) | **#1 Pure Mean Latency** (`-0.9 to -2.6 ms` ahead of `adaptive_p1`), ultra-low decision cost (`~7.5 us`), strong `38/40` MBv3 / `32/40` R18 hindsight wins. | Hits hard-timeout ceiling at **`p99 = 1,514 ms`** (R18) / `960 ms` (MBv3), higher `Miss%` on R18 (`5.34%` vs `4.82%`), **60% more switching** on MBv3 (`16.2` vs `10.1`), and **requires per-model `alpha` retuning** (`0.3` vs `0.6`). | **Best Ultra-Lightweight Fallback** for severely compute-constrained edge MCUs (`< 10 us` decision budget) where tail SLA spikes and per-model tuning are acceptable. |
| **#3** | **`ans_ns`** *(Ours)* | **Black-Box (0% Edge Profile!)** (Discounted LinUCB + Residual-BOCPD) | **Needs ZERO edge profiling!** Ties White-Box `adaptive_p1` on ResNet-18 (`283.04 ms`), **beats White-Box `exp_lat`, `robust_hm`, `exp_lat_cvar` on BOTH models**, **lowest switching rate** (`8.66/100`) on MBv3, crushes `vanilla_ans` by `-31 to -43 ms`, passes Clause 3 (`p99 = 721–832 us`). | ~`11.7 ms` behind White-Box P1 on 4-regime MobileNetV3 because it learns edge timings online from scratch without prior profiling. | **Primary Policy for Black-Box / Shared Cloud Edge** (unknown or dynamic edge GPUs where white-box `CostModel` profiles cannot be obtained or go stale under contention). |
| **#4** | **`last`** *(Kyuhee)* | White-Box (1-step reactive + Fixed Probe) | Competitive mean latency (`233.5 ms` MBv3, `289.9 ms` R18), only 1 tunable knob (`probe_every`). | **2.7× more switching** on MBv3 (`27.5/100`) and `2.1×` on R18 (`11.2/100`), higher `Miss%` (`6.93%` R18) and `2.2×` more probes than `adaptive_p1`. | Simple zero-filter baseline for comparison; inferior to `adaptive_p1` and `ema`. |
| **#5** | **`hm`** *(Kyuhee)* | White-Box (Harmonic Mean + Fixed Probe) | Good hindsight win count on MBv3 (`37–38/40`). | Slow recovery after drops pushes **`p99` to `1,178–1,514 ms`**, `Miss%` to `6.0–9.3%`, and `3×` more probes (`939–1,175`). | Dominated by `adaptive_p1` and `ema`. |
| **#6** | **`exp_lat`** *(Cuong)* | White-Box (Fugu Quantile Transition Table) | Highest raw oracle-change detection rate (`~60%` R18, `~53%` MBv3). | Under monotonic ROSE + `hard_timeout=True`, its conservative quantile table forces `probe_every=1`, exploding to **`1,528–2,094` probes**, **`27–48` switches/100**, and **`12.6%` Miss%** on R18 (`+37 ms` slower than P1). *(Will be re-checked under `hard_timeout=False`!)* | Research baseline; needs backoff probing + hysteresis to avoid probe storms under hard timeouts. |
| **#7–8** | **`robust_hm` & `exp_lat_cvar`** | White-Box (Conservative Tail-Averse) | Protects worst-case single steps when timeouts are disabled. | Under `hard_timeout=True`, over-conservatism causes **`33–64` switches/100**, **`2,020–3,229` probes**, and **`+27 to +81 ms`** mean latency penalty. | Not recommended under realistic client timeouts; evaluate under `tmo_off` ablation only. |
| *Ref.* | **`vanilla_ans` & `last+probe0`** | Ablation Baselines | Clearly isolate two critical design principles. | `vanilla_ans` fails non-stationarity (`9.6–13.6%` Miss%); `last+probe0` gets **permanently trapped in `all_local`** (`-10.6% to -19.9%` vs hindsight!). | Diagnostic ablations proving mandatory forced probing (Clause 5) and non-stationary discounting. |

### 6.2 Final Deployment Decision Matrix for the Team

- **Default Production Choice (Known Edge Hardware):** Deploy **`adaptive_p1` (`M3 shared_model + pooled_rtt`)** — achieves the best overall SLA (`Miss%`), lowest tail latency (`p95`/`p99`, saving up to `205 ms` at `p99`), low switching overhead, `< 1 ms` decision latency, and requires only **one single frozen configuration** across models and RTTs.
- **Ultra-Lightweight Hardware Option (`< 10 us` budget):** Deploy **`ema` (Kyuhee)** when mean latency and microsecond overhead dominate over tail SLA (`p99`) and per-model tuning is acceptable.
- **Black-Box / Contended Edge Option (Unknown or Shared Server):** Deploy **`ans_ns` (`Priority 2`)** — the only policy requiring **0% edge-server profiling** while matching white-box performance on ResNet-18 and beating 3 white-box baselines (`exp_lat`, `robust_hm`, `exp_lat_cvar`) on MobileNetV3.

---

## 7. Next Planned Verification Steps

1. Run **`hard_timeout=False`** (`no_row0__tmo_off`) on `ROSE` to compare every policy under the exact no-timeout simulator setting used in Kyuhee & Cuong's earlier runs (and verify whether `exp_lat` / `exp_lat_cvar` recover when 48-second outage stalls are un-aborted).
2. Run **`keep_row0`** ablation (`keep_row0__tmo_on`, `keep_row0__tmo_off`) to complete the 4-variant `CROSS_VARIANT_SUMMARY.md`.
