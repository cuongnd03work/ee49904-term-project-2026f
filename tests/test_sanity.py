"""Sanity and reproducibility unit tests for EE49904 Brief 2 (Split Inference)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.metrics import cut_distribution, summarize_group  # noqa: E402
from src.evaluation.run_eval import DEFAULT_MODES, build_folds, run_trace  # noqa: E402
from src.policies.cost_model import (  # noqa: E402
    ALL_LOCAL,
    Scenario,
    TraceData,
    load_belgian_traces,
    load_profile,
    load_trace_csv,
)
from src.policies.cuong_policies import (  # noqa: E402
    ExpectedLatencyPolicy,
    TimeoutAwareExpectedLatencyPolicy,
    make_cuong_policy,
)


class TestProfilesAndData(unittest.TestCase):
    def test_frozen_nchw_and_nhwc_profiles_are_monotonic_and_additive(self) -> None:
        for layout in ("nchw", "nhwc"):
            for model in ("mobilenet_v3_large", "resnet18"):
                doc = load_profile(ROOT / "profiles", layout, model)
                splits = doc["splits"]
                total = splits[ALL_LOCAL]["dev_ms"]
                prev_dev = -1.0
                for name, entry in splits.items():
                    self.assertGreaterEqual(
                        entry["dev_ms"], prev_dev - 1e-9, f"{layout}/{model}:{name} not monotonic"
                    )
                    self.assertAlmostEqual(
                        entry["dev_ms"] + entry["remote_ms"],
                        total,
                        places=5,
                        msg=f"{layout}/{model}:{name} dev+remote != all_local",
                    )
                    prev_dev = entry["dev_ms"]

    def test_belgian_traces_count_and_no_row0(self) -> None:
        raw = load_belgian_traces(ROOT / "data" / "traces", drop_row0=False)
        dropped = load_belgian_traces(ROOT / "data" / "traces", drop_row0=True)
        self.assertEqual(len(raw), 40)
        self.assertEqual(len(dropped), 40)
        for name in raw:
            self.assertEqual(len(dropped[name].bws), len(raw[name].bws) - 1)

    def test_lomo7030_zero_leakage_and_bicycle_rule(self) -> None:
        traces = load_belgian_traces(ROOT / "data" / "traces", drop_row0=True)
        fold_names, split_test, lomo_parts = build_folds(
            traces=traces,
            split_mode="lomo7030",
            seeds=[0, 1, 2, 3, 4],
            target_modes=list(DEFAULT_MODES),
        )
        self.assertEqual(len(fold_names), 25)
        for fn in fold_names:
            self.assertFalse(fn.endswith("_bicycle"))
            test_set = set(split_test[fn])
            train_set = set(traces) - test_set
            self.assertEqual(len(test_set & train_set), 0)
            # bicycle has 2 files: 1 in train, 1 in seen_mode_30 test
            bike_test = [k for k in lomo_parts[fn]["seen_mode_30"] if traces[k].mode == "bicycle"]
            bike_train = [k for k in train_set if traces[k].mode == "bicycle"]
            self.assertEqual(len(bike_test), 1)
            self.assertEqual(len(bike_train), 1)


class TestCostModelAndPolicies(unittest.TestCase):
    def test_timeout_local_finish_physics(self) -> None:
        prof = load_profile(ROOT / "profiles", "nchw", "mobilenet_v3_large")["splits"]
        sc = Scenario(prof, rtt_ms=20.0, device_slowdown=25.0, tail_speedup=40.0, timeout_on=True, timeout_local_finish=True)
        # Severe outage (0.01 Mb/s) must trigger timeout + local finish
        parts = sc.realized_parts("input", bw_mbps=0.01)
        self.assertTrue(parts["timed_out"])
        expected_total = prof["input"]["ser_ms"] + sc.timeout_ms + sc.all_local_ms
        self.assertAlmostEqual(parts["total"], expected_total, places=5)
        self.assertGreater(parts["obs_bw"], 0.0)

    def test_per_step_rtt_csv_loading(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "report_car_9999.csv"
            p.write_text("elapsed_s,bw_mbps,rtt_ms\n0.0,1.0,5.0\n1.0,10.0,15.0\n2.0,20.0,45.0\n", encoding="utf-8")
            tr = load_trace_csv(p, drop_row0=True)
            self.assertTrue(tr.has_rtt_column)
            self.assertEqual(tr.bws, [10.0, 20.0])
            self.assertEqual(tr.rtts, [15.0, 45.0])

    def test_state_serialization_exact_parity(self) -> None:
        traces = load_belgian_traces(ROOT / "data" / "traces", drop_row0=True)
        train_bws = {k: v.bws for k, v in list(traces.items())[:20]}
        test_tr = list(traces.values())[25]
        prof = load_profile(ROOT / "profiles", "nchw", "mobilenet_v3_large")["splits"]
        sc = Scenario(prof, rtt_ms=20.0, device_slowdown=25.0, tail_speedup=40.0, timeout_on=True, timeout_local_finish=True)

        for spec in ("exp_lat", "exp_lat_cvar", "exp_tmo"):
            if spec == "exp_tmo":
                st = TimeoutAwareExpectedLatencyPolicy.fit_state(train_bws, n_bins=15)
            else:
                w = 0.10 if spec == "exp_lat_cvar" else 0.0
                st = ExpectedLatencyPolicy.fit_state(train_bws, n_bins=15, tail_weight=w)
            pol1 = make_cuong_policy(spec, n_bins=15, probe_every=1, model_state=st)
            out1 = run_trace(pol1, sc, test_tr)

            # Serialize through JSON and reload cleanly
            exported = json.loads(json.dumps(pol1.export_state()))
            pol2 = make_cuong_policy(spec, n_bins=15, probe_every=1, model_state=exported)
            out2 = run_trace(pol2, sc, test_tr)

            self.assertEqual(out1["cuts"], out2["cuts"], f"Cut mismatch after reload for {spec}")
            self.assertEqual(out1["lat"], out2["lat"], f"Latency mismatch after reload for {spec}")

    def test_cut_distribution_and_metrics(self) -> None:
        splits = ["input", "features2_4", "all_local"]
        cuts = ["input", "features2_4", "features2_4", "all_local"]
        counts, pcts = cut_distribution(cuts, splits)
        self.assertEqual(counts, {"input": 1, "features2_4": 2, "all_local": 1})
        self.assertEqual(pcts, {"input": 25.0, "features2_4": 50.0, "all_local": 25.0})
        st = summarize_group(
            lat=[100.0, 200.0, 200.0, 1100.0],
            oracle_lat=[100.0, 150.0, 150.0, 1000.0],
            bf_train_lat=[120.0, 220.0, 220.0, 1200.0],
            bf_hind_lat=[120.0, 220.0, 220.0, 1200.0],
            cuts=cuts,
            oracle_cuts_pairs=[(cuts, cuts)],
            decide_ns=[200, 200, 200, 200],
            probes=1,
            timeouts=[False, False, False, True],
            t_local_ms=1018.8,
            split_order=splits,
        )
        self.assertEqual(st["deadline_miss_count"], 1)
        self.assertEqual(st["timeout_count"], 1)
        self.assertEqual(st["switch_count"], 2)


class TestOfflineUI(unittest.TestCase):
    def test_ui_catalog_belgian_run_and_custom_csv(self) -> None:
        from src.ui.runner import list_catalog, run_ui_experiment

        cat = list_catalog()
        self.assertEqual(len(cat["traces"]), 40)
        self.assertEqual(cat["models"], ["mobilenet_v3_large", "resnet18"])
        self.assertIn("nchw", cat["layouts"])
        self.assertIn("nhwc", cat["layouts"])

        res = run_ui_experiment(
            {
                "model": "mobilenet_v3_large",
                "layout": "nchw",
                "trace_name": "report_car_0008.csv",
                "rtt_ms": 20.0,
                "ds": 25.0,
                "ts": 40.0,
            }
        )
        self.assertEqual(set(res["scorecard"].keys()), {
            "oracle",
            "best_fixed(train)",
            "best_fixed(hindsight)",
            "exp_lat",
            "exp_lat_cvar",
            "exp_tmo",
        })
        self.assertGreater(res["meta"]["steps"], 100)
        self.assertEqual(len(res["timelines"]["exp_tmo"]), res["meta"]["steps"])

        custom = "elapsed_s,bw_mbps,rtt_ms\n0.0,1.0,10.0\n1.0,45.0,12.0\n2.0,0.4,50.0\n3.0,30.0,18.0\n"
        cres = run_ui_experiment(
            {
                "model": "mobilenet_v3_large",
                "layout": "nhwc",
                "custom_csv": custom,
                "custom_name": "demo.csv",
                "drop_row0": True,
            }
        )
        self.assertEqual(cres["meta"]["trace_name"], "demo.csv")
        self.assertEqual(cres["meta"]["steps"], 3)
        self.assertTrue(cres["meta"]["has_rtt_column"])


if __name__ == "__main__":
    unittest.main()
