"""Unit and integration tests for `src/teammate_policies/` and `src/run_unified_lomo_benchmark.py`."""

from __future__ import annotations

import copy
import csv
import tempfile
import unittest
from pathlib import Path

from src.env.base_env import TraceData, TraceStep, load_trace_csv, run_episode
from src.env.scenario_env import ScenarioModelEnv
from src.policy.adaptive_policy import AdaptivePolicy
from src.policy.bandit_policy import ANSConfig, NonStationaryANSPolicy
from src.policy.base import AdaptiveConfig
from src.policy.cost_model import CostModel
from src.run_unified_lomo_benchmark import (
    ALL_MODES,
    REPO_ROOT,
    _build_teammate_fast_constants,
    _run_our_tuning_episode_fast,
    _run_teammate_tuning_episode_fast,
    build_lomo_folds,
    clone_trace_with_rtt,
    compute_oracle_change_detection,
    load_belgian_paths,
    mode_from_belgian_path,
    run_variant,
)
from src.teammate_policies import (
    ALL_LOCAL,
    ExpectedLatencyPolicy,
    cost_model_to_teammate_scenario,
    make_raw_teammate_policy,
    make_teammate_adapter,
)


def _make_trace(bws: list[float], rtt_ms: float = 20.0, trace_id: str = "unit_trace") -> TraceData:
    steps = [
        TraceStep(
            step_idx=i,
            elapsed_s=float(i),
            bw_mbps=float(bw),
            rtt_ms=float(rtt_ms),
            dataset="unit",
            scenario="eval_test",
            mobility_mode="car",
            source_file="unit.csv",
        )
        for i, bw in enumerate(bws)
    ]
    return TraceData(trace_id=trace_id, path=Path(f"{trace_id}.csv"), steps=steps)


class TestUnifiedLomoBenchmark(unittest.TestCase):
    """Comprehensive tests covering partitioning, parity, causality, timeout, and end-to-end runs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.r18_prof = str(REPO_ROOT / "results" / "profiles" / "resnet18_nchw_profile.json")
        cls.mbv3_prof = str(REPO_ROOT / "results" / "profiles" / "mobilenet_v3_large_nchw_profile.json")
        cls.cm_mbv3 = CostModel.load_json(cls.mbv3_prof, device_slowdown=25.0, tail_speedup=40.0)
        cls.cm_r18 = CostModel.load_json(cls.r18_prof, device_slowdown=25.0, tail_speedup=40.0)

    def test_lomo_folds_strict_partition(self) -> None:
        """All 40 Belgian traces must appear in test exactly once with zero mode leakage."""
        for row0_mode in ("no_row0", "keep_row0"):
            paths = load_belgian_paths(row0_mode)
            self.assertEqual(len(paths), 40)
            folds = build_lomo_folds(paths)
            self.assertEqual([f.test_mode for f in folds], list(ALL_MODES))

            seen_test: list[Path] = []
            for f in folds:
                self.assertEqual(len(f.train_paths) + len(f.test_paths), 40)
                self.assertTrue(set(f.train_paths).isdisjoint(set(f.test_paths)))
                self.assertTrue(all(mode_from_belgian_path(p) == f.test_mode for p in f.test_paths))
                self.assertTrue(all(mode_from_belgian_path(p) != f.test_mode for p in f.train_paths))
                seen_test.extend(f.test_paths)
            self.assertEqual(len(seen_test), 40)
            self.assertEqual(len(set(seen_test)), 40)

    def test_teammate_adapter_exact_parity_no_timeout(self) -> None:
        """Adapter inside ScenarioModelEnv(timeouts=False) must match raw teammate simulate() bit-for-bit."""
        bws = [35.0, 28.0, 12.0, 4.0, 0.2, 0.2, 0.2, 18.0, 45.0, 30.0, 8.0, 2.0, 25.0, 50.0]
        tr = _make_trace(bws, rtt_ms=20.0)
        sc = cost_model_to_teammate_scenario(self.cm_mbv3, rtt_ms=20.0)
        env = ScenarioModelEnv(self.cm_mbv3, noise_cv=0.0, seed=42, enable_simulated_timeouts=False)
        dl_ms = self.cm_mbv3.resolve_deadline_ms(deadline_ratio=1.0, deadline_ms=None)

        train_dummy = {"t1": bws * 5}
        fitted = ExpectedLatencyPolicy.fit_state(train_dummy, n_bins=5, tail_weight=0.0)
        fitted_cvar = ExpectedLatencyPolicy.fit_state(train_dummy, n_bins=5, tail_weight=0.1)

        cases = [
            ("last", 3, {}),
            ("ema", 3, {"alpha": 0.6}),
            ("hm", 2, {"k": 5}),
            ("robust_hm", 2, {"k": 5}),
            ("exp_lat", 2, {"n_bins": 5, "tail_weight": 0.0, "model_state": fitted}),
            ("exp_lat_cvar", 2, {"n_bins": 5, "tail_weight": 0.1, "model_state": fitted_cvar}),
        ]
        for fam, pe, kw in cases:
            # Raw teammate simulation loop.
            raw_pol = make_raw_teammate_policy(fam, pe, **kw)
            raw_pol.reset(sc)
            raw_cuts, raw_lats = [], []
            for bw in bws:
                c = raw_pol.decide(bw)
                raw_lats.append(sc.latency(c, bw))
                raw_cuts.append(c)
                raw_pol.observe(c, None if c == ALL_LOCAL else bw)

            # Our adapter running inside ScenarioModelEnv.
            ad_pol = make_teammate_adapter(fam, probe_every=pe, rtt_ms=20.0, **kw)
            recs = run_episode(env, ad_pol, self.cm_mbv3, tr, deadline_ms=dl_ms)
            ad_cuts = [r["split_point"] for r in recs]
            ad_lats = [float(r["t_e2e_ms"]) for r in recs]

            self.assertEqual(ad_cuts, raw_cuts, f"Split mismatch for {fam}")
            for i, (a, b) in enumerate(zip(ad_lats, raw_lats)):
                self.assertAlmostEqual(a, b, places=6, msg=f"Latency mismatch for {fam} at step {i}")

    def test_strict_causality_all_policies(self) -> None:
        """Changing BW[t] must NEVER alter decide(t) for any causal policy."""
        base_bws = [40.0, 35.0, 20.0, 15.0, 8.0, 30.0, 45.0, 10.0]
        pert_bws = list(base_bws)
        pert_bws[5] = 0.1  # Extreme shock at step t=5

        tr_base = _make_trace(base_bws, rtt_ms=20.0)
        tr_pert = _make_trace(pert_bws, rtt_ms=20.0)
        env = ScenarioModelEnv(self.cm_mbv3, noise_cv=0.0, seed=42, enable_simulated_timeouts=True)
        dl_ms = self.cm_mbv3.resolve_deadline_ms(deadline_ratio=1.0, deadline_ms=None)
        fitted = ExpectedLatencyPolicy.fit_state({"t": base_bws * 4}, n_bins=4, tail_weight=0.0)

        p1_cfg = AdaptiveConfig.from_json(REPO_ROOT / "configs" / "adaptive_v1_default.json")
        p1_cfg.estimator.bocpd_backend = "numpy"
        p2_cfg = ANSConfig.from_json(REPO_ROOT / "configs" / "ans_v2_default.json")
        p2_cfg.drift.bocpd_backend = "numpy"

        factories = [
            lambda: AdaptivePolicy(copy.deepcopy(p1_cfg), name="p1"),
            lambda: NonStationaryANSPolicy(copy.deepcopy(p2_cfg), name="p2"),
            lambda: make_teammate_adapter("last", probe_every=4, rtt_ms=20.0),
            lambda: make_teammate_adapter("ema", probe_every=4, rtt_ms=20.0, alpha=0.5),
            lambda: make_teammate_adapter("hm", probe_every=4, rtt_ms=20.0, k=5),
            lambda: make_teammate_adapter("robust_hm", probe_every=4, rtt_ms=20.0, k=5),
            lambda: make_teammate_adapter(
                "exp_lat", probe_every=4, rtt_ms=20.0, n_bins=4, tail_weight=0.0, model_state=fitted
            ),
        ]
        for make_p in factories:
            r1 = run_episode(env, make_p(), copy.deepcopy(self.cm_mbv3), tr_base, deadline_ms=dl_ms)
            r2 = run_episode(env, make_p(), copy.deepcopy(self.cm_mbv3), tr_pert, deadline_ms=dl_ms)
            # Steps 0..5 decisions MUST be identical because perturbation happens at step 5.
            self.assertEqual(
                [x["split_point"] for x in r1[:6]],
                [x["split_point"] for x in r2[:6]],
            )

    def test_teammate_adapter_timeout_handling(self) -> None:
        """On a hard timeout at 0.1 Mbps, latency must be capped and next step must fall back."""
        tr = _make_trace([50.0, 50.0, 0.1, 0.1, 0.1], rtt_ms=20.0)
        env = ScenarioModelEnv(self.cm_r18, noise_cv=0.0, seed=42, enable_simulated_timeouts=True)
        dl_ms = self.cm_r18.resolve_deadline_ms(deadline_ratio=1.0, deadline_ms=None)
        pol = make_teammate_adapter("last", probe_every=4, rtt_ms=20.0)
        recs = run_episode(env, pol, self.cm_r18, tr, deadline_ms=dl_ms)

        # Step 2 executes `input` during 0.1 Mbps outage -> hard-timed out near 1.51s (not 48s!).
        self.assertTrue(recs[2]["timed_out"])
        self.assertLess(recs[2]["t_e2e_ms"], 1700.0)
        # Step 3 immediately falls back to all_local based on conservative timeout BW bound.
        self.assertEqual(recs[3]["split_point"], ALL_LOCAL)

    def test_oracle_change_detection(self) -> None:
        """Verify exact teammate regime-change detection delay accounting."""
        oracle = ["input", "input", "all_local", "all_local", "all_local", "input", "input"]
        policy = ["input", "input", "input", "all_local", "all_local", "all_local", "all_local"]
        ev, delays = compute_oracle_change_detection(policy, oracle)
        # 2 oracle changes: at t=2 (caught with delay=1) and t=5 (missed).
        self.assertEqual(ev, 2)
        self.assertEqual(delays, [1])

    def test_fast_tuning_loops_match_run_episode_exactly(self) -> None:
        """Dict-free fast tuning loops must match full `run_episode()` to 1e-9 precision."""
        bws = [45.0, 32.0, 14.0, 0.01, 0.08, 0.08, 2.5, 19.0, 42.0, 6.0, 0.02, 28.0, 38.0]
        tr = _make_trace(bws, rtt_ms=20.0, trace_id="parity_trace")
        dl_ms = self.cm_r18.resolve_deadline_ms(deadline_ratio=1.0, deadline_ms=None)
        orc_lats = [self.cm_r18.optimal_split(st.bw_mbps, st.rtt_ms)[1] * 1000.0 for st in tr.steps]
        orc_sum = sum(orc_lats)

        p1_cfg = AdaptiveConfig.from_json(REPO_ROOT / "configs" / "adaptive_v1_default.json")
        p1_cfg.estimator.bocpd_backend = "numpy"
        p2_cfg = ANSConfig.from_json(REPO_ROOT / "configs" / "ans_v2_default.json")
        p2_cfg.drift.bocpd_backend = "numpy"

        sc = cost_model_to_teammate_scenario(self.cm_r18, rtt_ms=20.0)
        all_local_ms, sp_consts, bw_floor = _build_teammate_fast_constants(self.cm_r18, rtt_ms=20.0)
        tmo_s = max(0.25, 2.5 * (dl_ms / 1000.0)) if dl_ms is not None else None
        fitted = ExpectedLatencyPolicy.fit_state({"t": bws * 5}, n_bins=5, tail_weight=0.1)

        for enable_tmo in (True, False):
            env = ScenarioModelEnv(
                self.cm_r18, noise_cv=0.0, seed=42, enable_simulated_timeouts=enable_tmo
            )
            # 1) Verify our P1 & P2 fast tuning loop matches run_episode().
            for make_p in (
                lambda: AdaptivePolicy(copy.deepcopy(p1_cfg), name="p1"),
                lambda: NonStationaryANSPolicy(copy.deepcopy(p2_cfg), name="p2"),
            ):
                recs = run_episode(
                    env, make_p(), self.cm_r18, tr, deadline_ms=dl_ms, oracle_latencies_ms=orc_lats
                )
                n_ep = len(recs)
                ref_lat = sum(float(x["t_e2e_ms"]) for x in recs)
                ref_reg = (ref_lat - orc_sum) / orc_sum
                ref_miss = sum(1 for x in recs if x["deadline_miss"]) / n_ep
                ref_sw = sum(1 for x in recs if x["switched"]) / max(1, n_ep - 1)

                f_reg, f_miss, f_sw, f_lat, f_n = _run_our_tuning_episode_fast(
                    env, make_p(), self.cm_r18, tr, deadline_ms=dl_ms, oracle_sum_ms=orc_sum
                )
                self.assertEqual(f_n, n_ep)
                self.assertAlmostEqual(f_lat, ref_lat, places=9)
                self.assertAlmostEqual(f_reg, ref_reg, places=9)
                self.assertAlmostEqual(f_miss, ref_miss, places=9)
                self.assertAlmostEqual(f_sw, ref_sw, places=9)

            # 2) Verify teammate fast tuning loop matches TeammatePolicyAdapter + run_episode().
            tm_cases = [
                ("last", 3, {}),
                ("ema", 3, {"alpha": 0.4}),
                ("robust_hm", 2, {"k": 5}),
                ("exp_lat_cvar", 2, {"n_bins": 5, "tail_weight": 0.1, "model_state": fitted}),
            ]
            for fam, pe, kw in tm_cases:
                ad = make_teammate_adapter(fam, probe_every=pe, rtt_ms=20.0, deadline_ratio=1.0, **kw)
                recs = run_episode(env, ad, self.cm_r18, tr, deadline_ms=dl_ms)
                ref_tot = sum(float(x["t_e2e_ms"]) for x in recs)

                raw_pol = make_raw_teammate_policy(fam, pe, **kw)
                fast_tot, fast_n = _run_teammate_tuning_episode_fast(
                    raw_pol=raw_pol,
                    scenario=sc,
                    all_local_ms=all_local_ms,
                    sp_consts=sp_consts,
                    bw_floor=bw_floor,
                    bws=bws,
                    enable_timeouts=enable_tmo,
                    timeout_s=tmo_s,
                )
                self.assertEqual(fast_n, len(bws))
                self.assertAlmostEqual(
                    fast_tot,
                    ref_tot,
                    places=9,
                    msg=f"Fast loop mismatch for {fam} (enable_tmo={enable_tmo})",
                )

    def test_single_pass_end_to_end_smoke(self) -> None:
        """Smoke test one full fold (`car`) across 2 models, 2 RTTs, all 4 scopes, and all families."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke_out"
            pooled_rows, macro_rows = run_variant(
                variant_name="no_row0__tmo_on",
                row0_mode="no_row0",
                enable_timeouts=True,
                folds_filter=["car"],
                models=["resnet18", "mobilenet_v3_large"],
                rtts=[5.0, 20.0],
                families={"p1", "p2", "last", "ema", "exp_lat"},
                profile_paths={"resnet18": self.r18_prof, "mobilenet_v3_large": self.mbv3_prof},
                ds=25.0,
                ts=40.0,
                deadline_ratio=1.0,
                tune_bocpd_backend="numpy",
                eval_bocpd_backend="numpy",
                workers=4,
                fast_grid=True,
                out_dir=out_dir,
            )
            self.assertTrue(pooled_rows and macro_rows)
            for fname in (
                "tuned_winners.csv",
                "per_trace.csv",
                "summary_pooled.csv",
                "summary_macro.csv",
                "summary_by_mode.csv",
                "cross_rtt_matrix.csv",
                "UNIFIED_LOMO_REPORT.md",
            ):
                p = out_dir / fname
                self.assertTrue(p.exists() and p.stat().st_size > 0, f"Missing artifact {fname}")

            # Verify all 4 tuning scopes (M1..M4) and full Cross-RTT (2x2) are present for P1.
            p1_scopes = {
                (r["tuning_mode"], r["tune_rtt"], float(r["rtt_eval_ms"]))
                for r in pooled_rows
                if r["policy"] == "adaptive_p1" and r["model"] == "mobilenet_v3_large"
            }
            expected_scopes = {
                ("per_model__pooled_rtt", "pooled", 5.0),
                ("per_model__pooled_rtt", "pooled", 20.0),
                ("per_model__per_rtt", "rtt5", 5.0),
                ("per_model__per_rtt", "rtt5", 20.0),
                ("per_model__per_rtt", "rtt20", 5.0),
                ("per_model__per_rtt", "rtt20", 20.0),
                ("shared_model__pooled_rtt", "pooled", 5.0),
                ("shared_model__pooled_rtt", "pooled", 20.0),
                ("shared_model__per_rtt", "rtt5", 5.0),
                ("shared_model__per_rtt", "rtt5", 20.0),
                ("shared_model__per_rtt", "rtt20", 5.0),
                ("shared_model__per_rtt", "rtt20", 20.0),
            }
            self.assertEqual(p1_scopes, expected_scopes)

            # Verify clone_trace_with_rtt preserves trace length and overrides RTT cleanly.
            sample_tr = load_trace_csv(load_belgian_paths("no_row0")[0])
            cloned = clone_trace_with_rtt(sample_tr, 50.0)
            self.assertEqual(len(cloned.steps), len(sample_tr.steps))
            self.assertTrue(all(s.rtt_ms == 50.0 for s in cloned.steps))


if __name__ == "__main__":
    unittest.main()
