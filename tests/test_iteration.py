"""Iteration planning and trial-clock regressions."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.iteration import next_experiment
from rl_fault_proxy.study import gradient_alert_timing
from test_tool_benchmark import fixture, suite_sha256


class IterationTests(unittest.TestCase):
    def test_alert_uses_trial_clock_and_preserves_legacy_summary(self):
        field = "gradient_alert_since_trial_start_s"
        self.assertEqual(gradient_alert_timing([{"applied": False}], 33), {})
        healthy = {"applied": True, field: None}
        self.assertEqual(gradient_alert_timing([healthy], 33), {"first_detection_time_s": None})
        observed = {"applied": False, field: 24.5}
        self.assertEqual(gradient_alert_timing([healthy, observed], 33), {"first_detection_time_s": 24.5})
        for invalid in ({"applied": False, field: 34}, {"applied": False, field: None},
                        {"applied": True, field: 10}, {"applied": False}):
            with self.subTest(invalid=invalid), self.assertRaises(ContractError):
                gradient_alert_timing([healthy, invalid], 33)

    def test_planner_receives_action_and_no_heldout_answers(self):
        suite, baseline, candidate = fixture()
        data = b"checked input and failure manifest"
        suite["artifact_sha256"] = hashlib.sha256(data).hexdigest()
        for run in (baseline, candidate):
            run["workload_artifact_sha256"] = suite["artifact_sha256"]
            run["suite_sha256"] = suite_sha256(suite)
        self.assertEqual(next_experiment(suite, baseline, candidate)["decision"], "retest")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "workload"
            path.write_bytes(data)
            action = next_experiment(suite, baseline, candidate, workload_manifest=path)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ContractError, "manifest bytes"):
                next_experiment(suite, baseline, candidate, workload_manifest=path)
        self.assertEqual(action["next_action"], "replay_on_target_model_and_device")
        self.assertTrue(action["next_checks"])
        self.assertNotIn("fault-b", json.dumps(action))
        candidate["cases"][0].update(prediction="healthy", first_detection_time_s=None,
                                     diagnosed_location=None)
        blocked = next_experiment(suite, baseline, candidate)
        self.assertEqual(blocked["next_action"], "retain_baseline_and_diagnose_on_development_cases")
        self.assertNotEqual(action["candidate_sha256"], blocked["candidate_sha256"])
