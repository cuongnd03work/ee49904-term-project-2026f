"""Unit tests for Block 1 (`CostModel`): monotonicity, probe selection, Q2 toggle, JSON I/O."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.policy.cost_model import CostModel, SplitProfileEntry


def make_synthetic_mobilenet_cost_model(
    device_slowdown: float = 8.0,
    tail_speedup: float = 20.0,
    include_q2: bool = True,
) -> CostModel:
    """Fast deterministic MobileNetV3-Large profile grounded in lab Q2 measurements."""
    raw_entries = [
        ("input", 150528, 602112, 603823, 0.0, 42.25, 0.31, 0.35),
        ("features0_2", 200704, 802816, 804527, 0.53, 41.72, 0.36, 0.42),
        ("features2_4", 75264, 301056, 302767, 2.71, 39.54, 0.26, 0.29),
        ("features4_7", 31360, 125440, 127151, 8.04, 34.21, 0.14, 0.20),
        ("features7_13", 21952, 87808, 89519, 12.15, 30.10, 0.13, 0.18),
        ("features13_17", 47040, 188160, 189871, 41.94, 0.31, 0.19, 0.24),
        ("all_local", 0, 0, 0, 42.25, 0.0, 0.0, 0.0),
    ]
    entries = {
        sp: SplitProfileEntry(sp, nu, rb, tb, dev, rem, ser, des)
        for sp, nu, rb, tb, dev, rem, ser, des in raw_entries
    }
    return CostModel(
        model_name="mobilenet_v3_large",
        channels_last=False,
        entries=entries,
        split_order=[row[0] for row in raw_entries],
        device_slowdown=device_slowdown,
        tail_speedup=tail_speedup,
        include_q2_overhead=include_q2,
    )


class TestCostModel(unittest.TestCase):
    def test_from_stage_profile_monotonic_and_probe_split(self) -> None:
        for model_name, expected_probe in [
            ("resnet18", "layer4"),
            ("mobilenet_v3_large", "features7_13"),
        ]:
            cm = CostModel.from_stage_profile(
                model_name, repeats=2, warmup=1, threads=2, device_slowdown=8.0, tail_speedup=20.0
            )
            self.assertEqual(cm.probe_split(), expected_probe)

            # Verify strict monotonicity of cumulative device compute and suffix remote compute.
            devs = [cm.entries[sp].dev_ms_1x for sp in cm.split_order]
            rems = [cm.entries[sp].remote_ms_1x for sp in cm.split_order]
            self.assertEqual(devs[0], 0.0)
            self.assertEqual(rems[-1], 0.0)
            for i in range(len(devs) - 1):
                self.assertLessEqual(devs[i], devs[i + 1] + 1e-9)
                self.assertGreaterEqual(rems[i], rems[i + 1] - 1e-9)

    def test_q2_overhead_toggle_and_deadline_resolution(self) -> None:
        cm_q2 = make_synthetic_mobilenet_cost_model(include_q2=True)
        cm_q1 = cm_q2.with_scenario(include_q2_overhead=False)

        # Q2 adds ser + deser + header bytes -> strictly higher predicted latency on offload.
        self.assertGreater(
            cm_q2.predict("input", bw_mbps=25.0, rtt_ms=20.0),
            cm_q1.predict("input", bw_mbps=25.0, rtt_ms=20.0),
        )
        # All-local is unaffected by Q2 wire/ser overheads.
        self.assertAlmostEqual(
            cm_q2.predict("all_local", 25.0, 20.0),
            cm_q1.predict("all_local", 25.0, 20.0),
            places=9,
        )

        # Decision 2 deadline resolution rules.
        t_local_ms = cm_q2.all_local_latency_s() * 1000.0
        self.assertAlmostEqual(cm_q2.resolve_deadline_ms(1.0, None), t_local_ms, places=6)
        self.assertAlmostEqual(cm_q2.resolve_deadline_ms(0.85, None), 0.85 * t_local_ms, places=6)
        self.assertAlmostEqual(cm_q2.resolve_deadline_ms(1.0, 150.0), 150.0, places=6)
        self.assertIsNone(cm_q2.resolve_deadline_ms(None, None))

        # Analytical crossover should exist and match optimal_split transition.
        cx = cm_q2.crossover_bw_mbps(rtt_ms=20.0)
        self.assertIsNotNone(cx)
        assert cx is not None
        self.assertEqual(cm_q2.optimal_split(cx * 0.5, 20.0)[0], "all_local")
        self.assertNotEqual(cm_q2.optimal_split(cx * 1.5, 20.0)[0], "all_local")

    def test_json_roundtrip(self) -> None:
        cm = make_synthetic_mobilenet_cost_model()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "prof.json"
            cm.save_json(p)
            cm2 = CostModel.load_json(p, device_slowdown=8.0, tail_speedup=20.0)
            self.assertEqual(cm.split_order, cm2.split_order)
            self.assertEqual(cm.probe_split(), cm2.probe_split())
            for sp in cm.split_order:
                self.assertAlmostEqual(
                    cm.predict(sp, 35.0, 20.0),
                    cm2.predict(sp, 35.0, 20.0),
                    places=9,
                )


if __name__ == "__main__":
    unittest.main()
