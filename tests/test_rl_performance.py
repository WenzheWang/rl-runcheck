"""Synthetic tests for measured RL window comparisons."""

import copy
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from rl_fault_proxy.paired_quality import ValidationError
from rl_fault_proxy.rl_performance import compare, main


def fixture():
    config = {"workload_sha256": "a" * 64, "model_revision": "rev1",
              "device_sku": "A800-80G", "precision": "bf16", "samples_per_update": 128,
              "updates": 2, "token_budget_per_update": 8192, "policy_lag": 0,
              "settings": {"rollout_engine": "sync"}}
    baseline = {"run_id": "base", "checkpoint_id": "ckpt-b", "config": config,
                "window": {"actual_cards": 2, "effective_response_tokens": 10000,
                           "updates": [{"step": 10, "start_s": 0, "end_s": 60},
                                       {"step": 11, "start_s": 60, "end_s": 120}],
                           "phases": [{"role": "actor", "start_s": 0, "end_s": 60},
                                      {"role": "rollout", "start_s": 60, "end_s": 120}]}}
    candidate = copy.deepcopy(baseline)
    candidate["run_id"] = "cand"
    candidate["checkpoint_id"] = "ckpt-c"
    candidate["config"]["settings"]["rollout_engine"] = "async"
    candidate["window"] = {"actual_cards": 2, "effective_response_tokens": 10000,
                           "updates": [{"step": 10, "start_s": 0, "end_s": 45},
                                       {"step": 11, "start_s": 45, "end_s": 90}],
                           "phases": [{"role": "actor", "start_s": 0, "end_s": 70},
                                      {"role": "rollout", "start_s": 0, "end_s": 80},
                                      {"role": "sync", "start_s": 70, "end_s": 90},
                                      {"role": "prefill", "start_s": 0, "end_s": 20},
                                      {"role": "decode", "start_s": 20, "end_s": 80},
                                      {"role": "long_tail", "start_s": 75, "end_s": 90}]}
    audit = {"baseline_run_id": "base", "candidate_run_id": "cand",
             "baseline_checkpoint_id": "ckpt-b", "candidate_checkpoint_id": "ckpt-c",
             "baseline_execution": {"precision": "bf16", "hardware": "A800-80G"},
             "candidate_execution": {"precision": "bf16", "hardware": "A800-80G"},
             "sample_role": "heldout", "evidence_level": "protocol_declared_holdout_unverified",
             "protocol_sha256": "b" * 64, "margin": 0.1,
             "lower_bound": -0.03, "upper_bound": 0.04, "verdict": "noninferior"}
    return {"baseline": baseline, "candidate": candidate,
            "allowed_changes": {"settings.rollout_engine": "compare async scheduler"},
            "precision_check": {"train": {"measured": True, "status": "passed", "evidence_ref": "train-check",
                                          "run_id": "cand", "checkpoint_id": "ckpt-c"},
                                "inference": {"measured": True, "status": "passed", "evidence_ref": "infer-check",
                                              "run_id": "cand", "checkpoint_id": "ckpt-c"}},
            "quality_audit": audit,
            "preregistration": {"protocol_sha256": "b" * 64,
                                "recorded_before_run": True, "evidence_ref": "registration-record"}}


class RLPerformanceTests(unittest.TestCase):
    def test_async_overlap_uses_end_to_end_and_card_hours(self):
        result = compare(fixture())
        self.assertAlmostEqual(result["end_to_end_speedup"], 120 / 90)
        self.assertEqual(result["candidate"]["phase_seconds"]["actor"], 70)
        self.assertEqual(result["candidate"]["phase_seconds"]["rollout"], 80)
        self.assertEqual(result["candidate"]["phase_seconds"]["sync"], 20)
        self.assertEqual(result["candidate"]["phase_hotspots"][0], "rollout")
        self.assertEqual(result["candidate"]["seconds_per_update"], 45)
        self.assertEqual(result["effective_response_token_control"], "matched")
        self.assertAlmostEqual(result["candidate"]["allocated_card_hours"], 180 / 3600)
        self.assertEqual(result["decision"], "candidate_statistically_supported_pending_provenance_review")

    def test_local_phase_speedup_cannot_hide_global_slowdown(self):
        value = fixture()
        value["candidate"]["window"]["updates"][1]["end_s"] = 150
        value["candidate"]["window"]["phases"] = [
            {"role": "actor", "start_s": 0, "end_s": 40},
            {"role": "rollout", "start_s": 40, "end_s": 80}]
        result = compare(value)
        self.assertLess(result["end_to_end_speedup"], 1)
        self.assertEqual(result["decision"], "retain_baseline")
        self.assertEqual(result["candidate"]["window_seconds"], 150)
        self.assertEqual(result["candidate"]["phase_seconds"]["actor"], 40)

    def test_missing_and_failed_gates(self):
        value = fixture()
        value["precision_check"]["inference"] = {"measured": False, "status": "passed", "evidence_ref": "",
                                                   "run_id": "cand", "checkpoint_id": "ckpt-c"}
        self.assertEqual(compare(value)["decision"], "needs_measurement")
        value["precision_check"]["inference"] = {"measured": True, "status": "failed", "evidence_ref": "fail-log",
                                                   "run_id": "cand", "checkpoint_id": "ckpt-c"}
        self.assertEqual(compare(value)["decision"], "retain_baseline")
        value = fixture()
        value["quality_audit"]["lower_bound"] = -0.3
        value["quality_audit"]["upper_bound"] = -0.2
        value["quality_audit"]["verdict"] = "degradation"
        self.assertEqual(compare(value)["decision"], "retain_baseline")
        value = fixture()
        value["quality_audit"]["lower_bound"] = -0.2
        value["quality_audit"]["verdict"] = "inconclusive"
        self.assertEqual(compare(value)["decision"], "needs_measurement")
        value = fixture()
        value["quality_audit"]["candidate_checkpoint_id"] = "other"
        self.assertEqual(compare(value)["gates"]["paired_reward"], "missing")
        value = fixture()
        value["quality_audit"]["lower_bound"] = 0.2
        value["quality_audit"]["upper_bound"] = 0.1
        self.assertEqual(compare(value)["gates"]["paired_reward"], "missing")

    def test_config_control_and_window_validation(self):
        value = fixture()
        value["candidate"]["config"]["token_budget_per_update"] += 1
        with self.assertRaisesRegex(ValidationError, "fixed workload mismatch"):
            compare(value)
        value = fixture()
        value["candidate"]["config"]["precision"] = "fp8"
        with self.assertRaisesRegex(ValidationError, "allowed_changes"):
            compare(value)
        value["allowed_changes"]["precision"] = "precision trial"
        value["quality_audit"]["candidate_execution"]["precision"] = "fp8"
        self.assertIn("precision", compare(value)["controlled_changes"])
        value = fixture()
        value["candidate"]["window"]["updates"][1]["step"] = 12
        with self.assertRaisesRegex(ValidationError, "consecutive"):
            compare(value)
        value = fixture()
        value["candidate"]["window"]["updates"][0]["step"] = 9
        value["candidate"]["window"]["updates"][1]["step"] = 10
        with self.assertRaisesRegex(ValidationError, "same update step window"):
            compare(value)

    def test_phase_union_and_cost_cards(self):
        value = fixture()
        value["candidate"]["window"]["phases"] = [
            {"role": "actor", "start_s": 0, "end_s": 30},
            {"role": "actor", "start_s": 20, "end_s": 50}]
        value["candidate"]["window"]["actual_cards"] = 4
        result = compare(value)
        self.assertEqual(result["candidate"]["phase_seconds"]["actor"], 50)
        self.assertAlmostEqual(result["candidate"]["allocated_card_hours"], 360 / 3600)
        self.assertAlmostEqual(result["allocated_card_hours_ratio"], 1.5)
        self.assertEqual(result["decision"], "time_cost_tradeoff_pending_provenance_review")

    def test_effective_tokens_and_extra_phases_are_explicit(self):
        value = fixture()
        value["baseline"]["window"].pop("effective_response_tokens")
        value["candidate"]["window"]["phases"].extend([
            {"role": "reference", "start_s": 2, "end_s": 4},
            {"role": "reward", "start_s": 4, "end_s": 9},
            {"role": "critic", "start_s": 9, "end_s": 19},
            {"role": "eval", "start_s": 50, "end_s": 55},
            {"role": "checkpoint", "start_s": 55, "end_s": 60},
            {"role": "wait", "start_s": 80, "end_s": 90}])
        result = compare(value)
        self.assertEqual(result["effective_response_token_control"], "unmeasured")
        self.assertIsNone(result["effective_response_token_throughput_ratio"])
        self.assertEqual(result["decision"], "time_gain_effective_token_control_unverified")
        self.assertEqual(result["candidate"]["phase_seconds"]["critic"], 10)
        value = fixture()
        value["candidate"]["window"]["effective_response_tokens"] = 12000
        result = compare(value)
        self.assertEqual(result["effective_response_token_control"], "different")
        self.assertGreater(result["effective_response_token_throughput_ratio"], result["end_to_end_speedup"])

    def test_missing_precision_block_needs_measurement(self):
        value = fixture()
        value.pop("precision_check")
        result = compare(value)
        self.assertEqual(result["gates"]["train_inference_precision"], "missing")
        self.assertEqual(result["decision"], "needs_measurement")

    def test_module_main_emits_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparison.json"
            path.write_text(json.dumps(fixture()), encoding="utf-8")
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main([str(path)])
            self.assertEqual(code, 0)
            self.assertEqual(stderr.getvalue(), "")
            self.assertEqual(json.loads(stdout.getvalue())["gates"]["paired_reward"], "passed")
