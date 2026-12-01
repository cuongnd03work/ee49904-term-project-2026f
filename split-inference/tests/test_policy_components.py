"""Unit tests for Blocks 2-5: LinkMonitor, HybridLinkEstimator, DecisionEngine, FallbackController."""

from __future__ import annotations

import unittest

from src.policy.base import (
    DecisionConfig,
    EstimatorConfig,
    FallbackConfig,
    LinkEstimate,
    LinkObservation,
    StepFeedback,
)
from src.policy.bocpd_estimator import HybridLinkEstimator
from src.policy.decision_engine import SplitDecisionEngine
from src.policy.fallback_controller import FallbackController
from src.policy.link_monitor import LinkMonitor
from tests.test_cost_model import make_synthetic_mobilenet_cost_model


class TestPolicyComponents(unittest.TestCase):
    def test_link_monitor_causality_and_all_local_skip(self) -> None:
        mon = LinkMonitor()

        # all_local must strictly skip link updates.
        fb_local = StepFeedback(0, "all_local", 0, 0.30, 0.0, 0.0, 0.0, 0.0, 0.0, 0.30)
        obs_local = mon.extract(fb_local)
        self.assertFalse(obs_local.valid)
        self.assertEqual(obs_local.reason, "all_local_skip")

        # Hard timeout must be flagged invalid.
        fb_to = StepFeedback(1, "input", 603823, 0.0, 0.001, 2.0, 0.0, 0.0, 0.0, 2.001, timed_out=True)
        obs_to = mon.extract(fb_to)
        self.assertFalse(obs_to.valid)
        self.assertEqual(obs_to.reason, "timeout")

        # Valid offload recovers exact effective bandwidth: 500,000 bytes in 0.1 s = 40 Mbps.
        fb_ok = StepFeedback(
            step_idx=2,
            split_point="input",
            nbytes_sent=500_000,
            t_dev_s=0.0,
            t_ser_s=0.001,
            t_wire_s=0.100 + 0.020 + 0.001 + 0.002,
            t_deser_s=0.001,
            t_remote_s=0.002,
            t_rtt_s=0.020,
            t_e2e_s=0.124,
        )
        obs_ok = mon.extract(fb_ok)
        self.assertTrue(obs_ok.valid)
        assert obs_ok.bw_obs_mbps is not None and obs_ok.rtt_obs_ms is not None
        self.assertAlmostEqual(obs_ok.bw_obs_mbps, 40.0, places=5)
        self.assertAlmostEqual(obs_ok.rtt_obs_ms, 20.0, places=5)

    def test_bocpd_detects_step_drop_fast_and_resists_single_glitch(self) -> None:
        cfg = EstimatorConfig(
            bocpd_backend="numpy",
            hazard_lam=50.0,
            cp_lag=2,
            cp_threshold=0.50,
            alpha_low=0.25,
            alpha_high=0.85,
        )
        est = HybridLinkEstimator(cfg)

        # Steady 80 Mbps for 15 steps.
        for _ in range(15):
            est.update(LinkObservation(True, 80.0, 20.0, 0.05, "ok"))
        self.assertAlmostEqual(est.current_estimate.bw_hat_mbps, 80.0, delta=1.0)

        # Single-step impulse glitch down to 5 Mbps then immediately back to 80 Mbps:
        # bw_hat must NOT collapse to 5 Mbps and should recover smoothly.
        est.update(LinkObservation(True, 5.0, 20.0, 0.5, "ok"))
        bw_after_glitch = est.current_estimate.bw_hat_mbps
        self.assertGreater(bw_after_glitch, 30.0)
        est.update(LinkObservation(True, 80.0, 20.0, 0.05, "ok"))
        self.assertGreater(est.current_estimate.bw_hat_mbps, 45.0)

        # Real sustained step drop to 4 Mbps: must detect within <= 3 steps and adapt fast.
        for _ in range(10):
            est.update(LinkObservation(True, 80.0, 20.0, 0.05, "ok"))
        detected_step = None
        for k in range(5):
            out = est.update(LinkObservation(True, 4.0, 20.0, 0.5, "ok"))
            if out.cp_triggered and detected_step is None:
                detected_step = k
        self.assertIsNotNone(detected_step)
        assert detected_step is not None
        self.assertLessEqual(detected_step, 3)
        self.assertLess(est.current_estimate.bw_hat_mbps, 8.0)

    def test_decision_engine_hysteresis_and_sla_rescue(self) -> None:
        cm = make_synthetic_mobilenet_cost_model(device_slowdown=8.0, tail_speedup=20.0)
        eng = SplitDecisionEngine(DecisionConfig(hysteresis_theta=0.10, deadline_ratio=1.0))

        # Around 55 Mbps, features4_7 and features2_4 are close; hysteresis should hold curr_split.
        est_border = LinkEstimate(bw_hat_mbps=55.0, rtt_hat_ms=20.0, cp_triggered=False)
        p_init = eng.decide(est_border, None, cm)
        best_alt = "features4_7" if p_init.split_point == "features2_4" else "features2_4"
        t_init = cm.predict(p_init.split_point, 55.0, 20.0)
        t_alt = cm.predict(best_alt, 55.0, 20.0)
        if abs(t_alt - t_init) / max(t_alt, 1e-9) < 0.10:
            p_hold = eng.decide(est_border, best_alt, cm)
            self.assertEqual(p_hold.split_point, best_alt)
            self.assertEqual(p_hold.switch_reason, "stay_hysteresis")

        # When curr_split (`input`) violates SLA at 5 Mbps, SLA rescue must switch to a feasible cut
        # (`features7_13` beats all_local at 5 Mbps); at 2 Mbps, SLA rescue must select `all_local`.
        est_drop_5 = LinkEstimate(bw_hat_mbps=5.0, rtt_hat_ms=20.0, cp_triggered=False)
        p_rescue_5 = eng.decide(est_drop_5, "input", cm)
        self.assertEqual(p_rescue_5.split_point, "features7_13")
        self.assertEqual(p_rescue_5.switch_reason, "switch_sla_rescue")

        est_drop_2 = LinkEstimate(bw_hat_mbps=2.0, rtt_hat_ms=20.0, cp_triggered=False)
        p_rescue_2 = eng.decide(est_drop_2, "input", cm)
        self.assertEqual(p_rescue_2.split_point, "all_local")
        self.assertEqual(p_rescue_2.switch_reason, "switch_sla_rescue")

    def test_fallback_forced_sampling_backoff_and_recovery(self) -> None:
        cm = make_synthetic_mobilenet_cost_model(device_slowdown=8.0, tail_speedup=20.0)
        fb_ctrl = FallbackController(FallbackConfig(probe_k_min=3, probe_k_max=6, m_miss=2))
        dl_ms = cm.resolve_deadline_ms(1.0, None)
        est = LinkEstimate(bw_hat_mbps=2.0, rtt_hat_ms=20.0)
        eng = SplitDecisionEngine(DecisionConfig())

        # Hard timeout immediately locks into FALLBACK.
        fb_timeout = StepFeedback(0, "input", 603823, 0.0, 0.001, 2.0, 0.0, 0.0, 0.0, 2.001, timed_out=True)
        fb_ctrl.observe_outcome(fb_timeout, LinkObservation(False, None, None, 2.0, "timeout"), cm, dl_ms)
        self.assertEqual(fb_ctrl.state, "FALLBACK")

        # Steps 1 and 2 stay on all_local; step 3 triggers min-payload PROBE (`features7_13`).
        for _ in range(2):
            dec = fb_ctrl.filter_decision(eng.decide(est, "all_local", cm), cm, est)
            self.assertEqual(dec.mode, "FALLBACK")
            self.assertEqual(dec.split_point, "all_local")
        dec_probe = fb_ctrl.filter_decision(eng.decide(est, "all_local", cm), cm, est)
        self.assertEqual(dec_probe.mode, "PROBE")
        self.assertEqual(dec_probe.split_point, "features7_13")

        # Probe fails (link still 1 Mbps) -> returns to FALLBACK and doubles interval 3 -> 6.
        rec1 = fb_ctrl.observe_outcome(
            StepFeedback(3, "features7_13", 89519, 0.1, 0.001, 0.8, 0.001, 0.002, 0.02, 0.901),
            LinkObservation(True, 1.0, 20.0, 0.777, "ok"),
            cm,
            dl_ms,
        )
        self.assertFalse(rec1)
        self.assertEqual(fb_ctrl.state, "FALLBACK")
        self.assertEqual(fb_ctrl.probe_interval, 6)

        # Next 5 steps stay FALLBACK, 6th triggers PROBE; link recovered to 80 Mbps -> returns to NORMAL.
        for _ in range(5):
            dec = fb_ctrl.filter_decision(eng.decide(est, "all_local", cm), cm, est)
            self.assertEqual(dec.mode, "FALLBACK")
        dec_probe2 = fb_ctrl.filter_decision(eng.decide(est, "all_local", cm), cm, est)
        self.assertEqual(dec_probe2.mode, "PROBE")
        rec2 = fb_ctrl.observe_outcome(
            StepFeedback(9, "features7_13", 89519, 0.1, 0.001, 0.03, 0.001, 0.002, 0.02, 0.131),
            LinkObservation(True, 80.0, 20.0, 0.0089, "ok"),
            cm,
            dl_ms,
        )
        self.assertTrue(rec2)
        self.assertEqual(fb_ctrl.state, "NORMAL")
        self.assertEqual(fb_ctrl.probe_interval, 3)


if __name__ == "__main__":
    unittest.main()
