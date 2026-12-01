"""Unit and integration tests for Priority 2 (ANS-NS) and Track 2 Edge Contention."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import numpy as np

from src.env.base_env import TraceData, TraceStep, load_trace_csv, run_episode
from src.env.scenario_env import ScenarioModelEnv
from src.metrics import compute_outage_recovery_metrics, summarize_episode
from src.policy.adaptive_policy import AdaptivePolicy
from src.policy.bandit_estimator import (
    DiscountedLinearEstimator,
    OffloadDelayObserver,
    ResidualDriftGuard,
)
from src.policy.bandit_features import build_bandit_context, inspect_model_stage_stats
from src.policy.bandit_policy import (
    ANSConfig,
    make_ans_ns_policy,
    make_vanilla_ans_policy,
)
from src.policy.base import AdaptiveConfig, StepFeedback
from src.policy.cost_model import CostModel, SplitProfileEntry
from src.policy.oracle_adapter import OraclePolicy

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_or_mock_mobilenet_cm() -> CostModel:
    profile = REPO_ROOT / "results" / "profiles" / "mobilenet_v3_large_nchw_profile.json"
    if profile.exists():
        return CostModel.load_json(profile, device_slowdown=8.0, tail_speedup=20.0)
    entries = {
        "input": SplitProfileEntry("input", 0.0, 15.8, 602112, 0.35, 0.25),
        "features0_3": SplitProfileEntry("features0_3", 3.5, 12.3, 188416, 0.20, 0.15),
        "features4_6": SplitProfileEntry("features4_6", 6.2, 9.6, 125440, 0.16, 0.12),
        "features7_13": SplitProfileEntry("features7_13", 12.1, 3.7, 89519, 0.12, 0.10),
        "all_local": SplitProfileEntry("all_local", 15.8, 0.0, 0, 0.0, 0.0),
    }
    return CostModel(
        model_name="mobilenet_v3_large",
        channels_last=False,
        entries=entries,
        device_slowdown=8.0,
        tail_speedup=20.0,
    )


class TestBanditFeatures(unittest.TestCase):
    def test_inspect_model_stage_stats_and_zero_edge_profiling(self) -> None:
        stats_r18 = inspect_model_stage_stats("resnet18")
        stats_mbv3 = inspect_model_stage_stats("mobilenet_v3_large")
        self.assertGreaterEqual(len(stats_r18), 5)
        self.assertGreaterEqual(len(stats_mbv3), 4)
        self.assertGreater(sum(s["mac_conv"] for s in stats_r18), 1e8)
        self.assertGreater(sum(s["mac_conv"] for s in stats_mbv3), 1e7)

        cm = _load_or_mock_mobilenet_cm()
        for mode, proxy, expected_dim in [
            ("compact_3d", "flops", 3),
            ("compact_3d", "device_stage_ratio", 3),
            ("compact_4d", "flops", 4),
            ("compact_4d", "device_stage_ratio", 4),
            ("ans_7d_norm", "flops", 8),
        ]:
            ctx = build_bandit_context(cm, feature_mode=mode, tail_proxy=proxy, include_intercept=True)
            self.assertEqual(ctx.dim, expected_dim)
            self.assertTrue(np.allclose(ctx.features["all_local"], np.zeros(expected_dim)))
            self.assertLess(ctx.c_x, 5.0)
            for sp, vec in ctx.features.items():
                self.assertTrue(np.all(np.isfinite(vec)))
                self.assertTrue(np.all(vec >= -1e-9) and np.all(vec <= 1.0 + 1e-9))
                if sp != "all_local":
                    self.assertAlmostEqual(float(vec[0]), 1.0, places=9)

        # Strict zero-edge-profiling invariant: perturbing remote_ms_1x & tail_speedup
        # must NOT alter any feature vector or front-end delay.
        ctx_before = build_bandit_context(cm, feature_mode="compact_4d", tail_proxy="device_stage_ratio")
        cm_perturbed = copy.deepcopy(cm)
        cm_perturbed.tail_speedup = 1.0
        for ent in cm_perturbed.entries.values():
            ent.remote_ms_1x *= 99.0
        ctx_after = build_bandit_context(cm_perturbed, feature_mode="compact_4d", tail_proxy="device_stage_ratio")
        for sp in cm.split_order:
            self.assertAlmostEqual(ctx_before.front_delay_s[sp], ctx_after.front_delay_s[sp], places=12)
            self.assertTrue(np.allclose(ctx_before.features[sp], ctx_after.features[sp]))


class TestBanditEstimatorAndDrift(unittest.TestCase):
    def test_offload_delay_observer_isolation(self) -> None:
        obs = OffloadDelayObserver()
        fb_local = StepFeedback(0, "all_local", 0, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0, 0.12)
        res_local = obs.extract(fb_local)
        self.assertFalse(res_local.valid)
        self.assertEqual(res_local.reason, "all_local_skip")

        fb_to = StepFeedback(1, "input", 602112, 0.0, 0.001, 0.5, 0.0, 0.0, 0.0, 0.501, timed_out=True)
        res_to = obs.extract(fb_to)
        self.assertFalse(res_to.valid)
        self.assertTrue(res_to.timed_out)

        fb_ok = StepFeedback(2, "features7_13", 89519, 0.09, 0.002, 0.048, 0.001, 0.015, 0.020, 0.140)
        res_ok = obs.extract(fb_ok)
        self.assertTrue(res_ok.valid)
        self.assertAlmostEqual(res_ok.offload_delay_s, 0.050, places=9)

    def test_discounted_linear_estimator_stability_and_adaptation(self) -> None:
        true_theta = np.array([0.025, 0.080, 0.030, 0.005], dtype=np.float64)
        arms = [
            np.array([1.0, 1.0, 1.0, 1.0]),
            np.array([1.0, 0.4, 0.7, 0.75]),
            np.array([1.0, 0.25, 0.5, 0.50]),
            np.array([1.0, 0.15, 0.2, 0.25]),
        ]
        est = DiscountedLinearEstimator(dim=4, discount_gamma=0.90, ridge_lambda=0.05)
        for step in range(40):
            x = arms[step % len(arms)]
            est.update(x, float(np.dot(true_theta, x)))
        for x in arms:
            self.assertAlmostEqual(est.predict_offload_s(x), float(np.dot(true_theta, x)), delta=0.005)

        # Verify stabilized prior decay never becomes singular after 500 single-arm updates.
        est_single = DiscountedLinearEstimator(dim=4, discount_gamma=0.80, ridge_lambda=0.25)
        for _ in range(500):
            est_single.update(arms[0], 0.10)
        eigvals = np.linalg.eigvalsh(est_single.A)
        self.assertGreaterEqual(float(np.min(eigvals)), 0.25 - 1e-6)

        # Verify soft reset adapts faster than stationary ridge after 3x regime jump.
        est_stat = DiscountedLinearEstimator(dim=4, discount_gamma=1.0, ridge_lambda=0.20)
        est_fast = DiscountedLinearEstimator(dim=4, discount_gamma=0.85, ridge_lambda=0.20)
        for step in range(40):
            x = arms[step % len(arms)]
            y = float(np.dot(true_theta, x))
            est_stat.update(x, y)
            est_fast.update(x, y)

        shifted_theta = true_theta * 3.0
        for i in range(4):
            x = arms[i % len(arms)]
            y = float(np.dot(shifted_theta, x))
            est_stat.update(x, y)
            est_fast.update(x, y, gamma_override=0.25 if i == 0 else None)

        err_stat = abs(est_stat.predict_offload_s(arms[0]) - float(np.dot(shifted_theta, arms[0])))
        err_fast = abs(est_fast.predict_offload_s(arms[0]) - float(np.dot(shifted_theta, arms[0])))
        self.assertLess(err_fast, err_stat * 0.5)

    def test_residual_drift_guard_detects_shift(self) -> None:
        guard = ResidualDriftGuard(
            enable=True,
            bocpd_backend="numpy",
            hazard_lam=50.0,
            cp_lag=2,
            cp_threshold=0.45,
            base_gamma=0.85,
            gamma_reset=0.25,
            warmup_updates=4,
        )
        for i in range(20):
            ev = guard.observe(y_obs_s=0.050, y_pred_s=0.050, n_updates=i + 4)
            self.assertFalse(ev.cp_triggered)
            self.assertAlmostEqual(ev.gamma_eff, 0.85)

        ev_jump = guard.observe(y_obs_s=0.160, y_pred_s=0.050, n_updates=25)
        self.assertTrue(ev_jump.cp_triggered)
        self.assertAlmostEqual(ev_jump.gamma_eff, 0.25)


def _make_s4_outage_trace() -> TraceData:
    """Build deterministic 100-step S4 outage + RTT-spike trace in memory."""
    steps = []
    for i in range(100):
        if i < 30:
            bw, rtt = 45.0, 20.0
        elif i < 50:
            bw, rtt = 0.85, 250.0
        else:
            bw, rtt = 55.0, 20.0
        steps.append(TraceStep(i, float(i), bw, rtt, "unit", "eval_test", "outage_fallback", "unit"))
    return TraceData(trace_id="S4_outage_fallback", path=Path("S4_outage_fallback.csv"), steps=steps)


def _make_s7a_edge_contention(
    base_tail_speedup: float = 20.0,
    contended_tail_speedup: float = 0.20,
) -> tuple[TraceData, list[float]]:
    """Build deterministic 150-step Track 2 S7a edge-server contention trace."""
    steps = [
        TraceStep(i, float(i), 60.0, 20.0, "unit", "edge_contention", "edge_load_shock", "unit")
        for i in range(150)
    ]
    speedups = [base_tail_speedup] * 50 + [contended_tail_speedup] * 50 + [base_tail_speedup] * 50
    return TraceData(trace_id="S7a_edge_contention", path=Path("S7a_edge_contention.csv"), steps=steps), speedups


class TestBanditEndToEndAndTrack2(unittest.TestCase):
    def test_main_track_s4_outage_and_regret_invariants(self) -> None:
        cm = _load_or_mock_mobilenet_cm()
        env = ScenarioModelEnv(cm, noise_cv=0.0, seed=42)
        s4_path = REPO_ROOT / "data" / "traces" / "synthetic" / "S4_outage_fallback.csv"
        trace = load_trace_csv(s4_path) if s4_path.exists() else _make_s4_outage_trace()
        dl_ms = cm.resolve_deadline_ms(deadline_ratio=1.0, deadline_ms=None)

        ora_recs = run_episode(env, OraclePolicy(), cm, trace, deadline_ms=dl_ms)
        ora_lats = [float(r["t_e2e_ms"]) for r in ora_recs]

        cfg = ANSConfig.from_json(REPO_ROOT / "configs" / "ans_v2_default.json")
        cfg.drift.bocpd_backend = "numpy"
        p_van = make_vanilla_ans_policy(cfg, name="vanilla_ans")
        p_ns = make_ans_ns_policy(cfg, name="ans_ns")

        recs_van = run_episode(env, p_van, cm, trace, deadline_ms=dl_ms, oracle_latencies_ms=ora_lats)
        recs_ns = run_episode(env, p_ns, cm, trace, deadline_ms=dl_ms, oracle_latencies_ms=ora_lats)

        for r in recs_ns:
            self.assertGreaterEqual(float(r["regret_ms"]), -1e-6)

        st_van = summarize_episode(recs_van)
        st_ns = summarize_episode(recs_ns)
        out_ns = compute_outage_recovery_metrics(recs_ns)

        # ANS-NS must enter fallback quickly, recover after outage, keep p99 overhead < 2ms,
        # and beat Vanilla ANS on outage latency.
        self.assertTrue(out_ns["has_outage"])
        self.assertGreaterEqual(out_ns["fallback_delay_steps"], 0)
        self.assertLessEqual(out_ns["fallback_delay_steps"], 3)
        self.assertTrue(out_ns["recovered_to_offload"])
        self.assertLess(st_ns["replan_p99_us"], 2000.0)
        self.assertLess(st_ns["mean_ms"], st_van["mean_ms"])

    def test_extended_track_edge_contention_s7(self) -> None:
        cm = _load_or_mock_mobilenet_cm()
        tr_s7a, speedups_s7a = _make_s7a_edge_contention(
            base_tail_speedup=20.0,
            contended_tail_speedup=0.20,
        )
        env = ScenarioModelEnv(cm, noise_cv=0.0, seed=42, edge_speedup_series=speedups_s7a)
        dl_ms = cm.resolve_deadline_ms(deadline_ratio=1.0, deadline_ms=None)

        ora_recs = run_episode(env, OraclePolicy(), cm, tr_s7a, deadline_ms=dl_ms)
        ora_lats = [float(r["t_e2e_ms"]) for r in ora_recs]

        p1_cfg = AdaptiveConfig.from_json(REPO_ROOT / "configs" / "adaptive_v1_default.json")
        p1_cfg.estimator.bocpd_backend = "numpy"
        p1_static = AdaptivePolicy(copy.deepcopy(p1_cfg), name="adaptive_p1")

        p1_srv_cfg = copy.deepcopy(p1_cfg)
        p1_srv_cfg.cost_model.enable_server_sf = True
        p1_srv_cfg.cost_model.server_sf_beta = 0.50
        cm_srv = copy.deepcopy(cm)
        cm_srv.enable_server_sf = True
        cm_srv.server_sf_beta = 0.50
        p1_srv = AdaptivePolicy(p1_srv_cfg, name="adaptive_p1_srv_sf")

        p2_cfg = ANSConfig.from_json(REPO_ROOT / "configs" / "ans_v2_default.json")
        p2_cfg.drift.bocpd_backend = "numpy"
        p2_ns = make_ans_ns_policy(p2_cfg, name="ans_ns")

        st_p1 = summarize_episode(
            run_episode(env, p1_static, copy.deepcopy(cm), tr_s7a, deadline_ms=dl_ms, oracle_latencies_ms=ora_lats)
        )
        st_p1_srv = summarize_episode(
            run_episode(env, p1_srv, cm_srv, tr_s7a, deadline_ms=dl_ms, oracle_latencies_ms=ora_lats)
        )
        st_p2 = summarize_episode(
            run_episode(env, p2_ns, copy.deepcopy(cm), tr_s7a, deadline_ms=dl_ms, oracle_latencies_ms=ora_lats)
        )

        # Ground-truth env cost_model must remain completely untouched (2-Track isolation).
        self.assertFalse(env.cost_model.enable_server_sf)
        self.assertAlmostEqual(env.cost_model.server_sf, 1.0)

        # Both white-box SPINN server_sf and black-box ANS-NS must slash SLA misses and
        # switching thrash compared to static Priority-1 during edge-server contention.
        self.assertLess(st_p1_srv["mean_ms"], st_p1["mean_ms"])
        self.assertLess(st_p1_srv["deadline_miss_rate"], st_p1["deadline_miss_rate"])
        self.assertLess(st_p2["deadline_miss_rate"], st_p1["deadline_miss_rate"])
        self.assertLess(st_p2["p95_ms"], st_p1["p95_ms"])

        # Also verify ResNet-18 Track 2 where ANS-NS achieves strictly lower mean latency than P1.
        r18_profile = REPO_ROOT / "results" / "profiles" / "resnet18_nchw_profile.json"
        if r18_profile.exists():
            cm_r18 = CostModel.load_json(r18_profile, device_slowdown=8.0, tail_speedup=20.0)
            env_r18 = ScenarioModelEnv(cm_r18, noise_cv=0.0, seed=42, edge_speedup_series=speedups_s7a)
            dl_r18 = cm_r18.resolve_deadline_ms(deadline_ratio=1.0, deadline_ms=None)
            ora_r18 = [float(r["t_e2e_ms"]) for r in run_episode(env_r18, OraclePolicy(), cm_r18, tr_s7a, deadline_ms=dl_r18)]
            st_r18_p1 = summarize_episode(
                run_episode(env_r18, AdaptivePolicy(copy.deepcopy(p1_cfg), name="adaptive_p1"), copy.deepcopy(cm_r18), tr_s7a, deadline_ms=dl_r18, oracle_latencies_ms=ora_r18)
            )
            st_r18_p2 = summarize_episode(
                run_episode(env_r18, make_ans_ns_policy(p2_cfg, name="ans_ns"), copy.deepcopy(cm_r18), tr_s7a, deadline_ms=dl_r18, oracle_latencies_ms=ora_r18)
            )
            self.assertLess(st_r18_p2["mean_ms"], st_r18_p1["mean_ms"])
            self.assertLess(st_r18_p2["deadline_miss_rate"], st_r18_p1["deadline_miss_rate"])


if __name__ == "__main__":
    unittest.main()
