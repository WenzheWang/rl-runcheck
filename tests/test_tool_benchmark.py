"""Adversarial examples for the frozen fault-tool comparison contract."""

import copy
import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.tool_benchmark import assess, main, suite_sha256


def fixture():
    workload_digest = hashlib.sha256(b"frozen workload fixture bytes v1\n").hexdigest()
    suite = {
        "schema_version": 1, "suite_id": "frozen-1", "task_id": "same-task",
        "check_mode": "detection", "artifact_sha256": workload_digest,
        "quality_targets": {"min_fault_recall": 1, "max_healthy_false_positive_rate": 0,
                            "max_first_detection_time_s": 50,
                            "min_heldout_localization_hit_rate": None},
        "cases": [
            {"id": "fault-a", "family": "sync", "role": "development", "truth": "fault",
             "truth_location": "checkpoint_manager.update_weights"},
            {"id": "fault-b", "family": "rollout", "role": "independent_heldout", "truth": "fault",
             "truth_location": None},
            {"id": "healthy-a", "family": "sync", "role": "independent_heldout", "truth": "healthy",
             "truth_location": None},
        ],
        "limits": {"max_total_card_hours": 10, "max_total_job_wall_time_s": 5000,
                   "max_false_positives": 0, "max_missed_faults": 0, "max_abstain_rate": 0},
    }

    def run(run_id, cost):
        return {
            "schema_version": 1, "suite_sha256": suite_sha256(suite), "run_id": run_id,
            "workload_artifact_sha256": workload_digest,
            "hardware": {"device_class": "A800-80GB", "card_hour_unit": "A800-card-hour",
                         "device_count": 1},
            "model": {"id": "small-model", "parameter_count": 500_000_000,
                      "task_id": "same-task", "reproducible": True},
            "cases": [
                {"id": "fault-a", "status": "completed", "prediction": "fault",
                 "card_hours": cost, "job_wall_time_s": cost * 100,
                 "first_detection_time_s": 20, "diagnosed_location": "checkpoint_manager.update_weights"},
                {"id": "fault-b", "status": "completed", "prediction": "fault",
                 "card_hours": cost, "job_wall_time_s": cost * 100,
                 "first_detection_time_s": 20, "diagnosed_location": None},
                {"id": "healthy-a", "status": "completed", "prediction": "healthy",
                 "card_hours": cost, "job_wall_time_s": cost * 100,
                 "first_detection_time_s": None, "diagnosed_location": None},
            ],
        }

    return suite, run("baseline", 2), run("candidate", 1)


class BenchmarkTests(unittest.TestCase):
    def test_favorable_is_only_next_check_candidate(self):
        suite, baseline, candidate = fixture()
        result = assess(suite, baseline, candidate)
        self.assertEqual(result["decision"], "no_regression_candidate_for_target_check")
        self.assertFalse(result["publication_authorized"])
        self.assertFalse(result["truth_and_heldout_independence_verified"])
        self.assertEqual(result["candidate"]["counts"]["coverage_rate"], 1)
        self.assertEqual(result["candidate"]["counts"]["localization_hit_rate"], 1)
        self.assertEqual(result["candidate"]["costs"]["total_card_hours"], 3)
        self.assertEqual(result["candidate"]["costs"]["sum_independent_job_wall_time_s"], 300)

    def test_equal_and_more_expensive_keep_baseline(self):
        suite, baseline, candidate = fixture()
        candidate["cases"] = copy.deepcopy(baseline["cases"])
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "keep_baseline")
        candidate["cases"][0]["card_hours"] += 1
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "keep_baseline")

    def test_lost_baseline_caught_fault_and_false_positive(self):
        suite, baseline, candidate = fixture()
        candidate["cases"][0].update(prediction="healthy", first_detection_time_s=None,
                                     diagnosed_location=None)
        candidate["cases"][2].update(prediction="fault", diagnosed_location="wrong")
        result = assess(suite, baseline, candidate)
        self.assertEqual(result["decision"], "keep_baseline")
        self.assertEqual(result["lost_baseline_caught_fault_ids"], ["fault-a"])
        self.assertEqual(result["candidate"]["by_family"]["sync"]["missed_faults"], 1)
        self.assertEqual(result["candidate"]["counts"]["false_positives"], 1)

    def test_failed_timeout_and_not_run_are_not_passes_or_free(self):
        suite, baseline, candidate = fixture()
        candidate["cases"][0].update(status="failed", prediction="abstain",
                                     first_detection_time_s=None, diagnosed_location=None,
                                     card_hours=0.3, job_wall_time_s=40)
        candidate["cases"][1].update(status="timeout", prediction="timeout",
                                     first_detection_time_s=None, diagnosed_location=None,
                                     card_hours=0.5, job_wall_time_s=100)
        candidate["cases"][2].update(status="not_run", prediction="abstain",
                                     card_hours=None, job_wall_time_s=None)
        result = assess(suite, baseline, candidate)
        self.assertEqual(result["decision"], "keep_baseline")
        self.assertEqual(result["candidate"]["counts"]["missed_faults"], 2)
        self.assertEqual(result["candidate"]["counts"]["coverage_rate"], 0)
        self.assertIsNone(result["candidate"]["costs"]["total_card_hours"])
        self.assertEqual(result["candidate"]["costs"]["known_total_card_hours"], 0.8)

    def test_missing_cost_and_missing_limit_are_not_zero(self):
        suite, baseline, candidate = fixture()
        candidate["cases"][0]["card_hours"] = None
        result = assess(suite, baseline, candidate)
        self.assertEqual(result["decision"], "retest")
        self.assertIsNone(result["candidate"]["costs"]["total_card_hours"])
        suite, baseline, candidate = fixture()
        suite["limits"]["max_total_card_hours"] = None
        digest = suite_sha256(suite)
        baseline["suite_sha256"] = candidate["suite_sha256"] = digest
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "retest")

    def test_changed_case_unknown_truth_and_no_holdout(self):
        suite, baseline, candidate = fixture()
        candidate["cases"].pop()
        with self.assertRaisesRegex(ContractError, "missing"):
            assess(suite, baseline, candidate)
        suite, baseline, candidate = fixture()
        suite["cases"][1]["truth"] = "unknown"
        baseline["suite_sha256"] = candidate["suite_sha256"] = suite_sha256(suite)
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "retest")
        suite, baseline, candidate = fixture()
        for case in suite["cases"]:
            case["role"] = "development"
        baseline["suite_sha256"] = candidate["suite_sha256"] = suite_sha256(suite)
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "retest")

    def test_digest_duplicate_and_hardware_mismatch_rejected(self):
        suite, baseline, candidate = fixture()
        candidate["suite_sha256"] = "0" * 64
        with self.assertRaisesRegex(ContractError, "suite_sha256"):
            assess(suite, baseline, candidate)
        suite, baseline, candidate = fixture()
        candidate["cases"].append(copy.deepcopy(candidate["cases"][0]))
        with self.assertRaisesRegex(ContractError, "duplicate"):
            assess(suite, baseline, candidate)
        suite, baseline, candidate = fixture()
        candidate["hardware"]["card_hour_unit"] = "H100-card-hour"
        with self.assertRaisesRegex(ContractError, "not comparable"):
            assess(suite, baseline, candidate)

    def test_budget_and_model_size_boundary(self):
        suite, baseline, candidate = fixture()
        suite["limits"]["max_total_card_hours"] = 2
        baseline["suite_sha256"] = candidate["suite_sha256"] = suite_sha256(suite)
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "keep_baseline")
        suite, baseline, candidate = fixture()
        candidate["model"]["reproducible"] = False
        self.assertFalse(assess(suite, baseline, candidate)["model_size"]["comparable"])
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "retest")

    def test_location_loss_and_false_positive_are_per_case(self):
        suite, baseline, candidate = fixture()
        candidate["cases"][0]["diagnosed_location"] = "wrong"
        result = assess(suite, baseline, candidate)
        self.assertEqual(result["decision"], "keep_baseline")
        self.assertEqual(result["lost_correct_location_ids"], ["fault-a"])
        suite, baseline, candidate = fixture()
        baseline["cases"][0].update(prediction="healthy", first_detection_time_s=None,
                                    diagnosed_location=None)
        candidate["cases"][0].update(prediction="fault", first_detection_time_s=20,
                                     diagnosed_location="checkpoint_manager.update_weights")
        candidate["cases"][2].update(prediction="fault", diagnosed_location="wrong")
        result = assess(suite, baseline, candidate)
        self.assertEqual(result["decision"], "keep_baseline")
        self.assertEqual(result["new_false_positive_ids"], ["healthy-a"])

    def test_pareto_tie_on_one_cost_is_allowed(self):
        suite, baseline, candidate = fixture()
        for row in candidate["cases"]:
            row["job_wall_time_s"] = 200
        self.assertEqual(assess(suite, baseline, candidate)["decision"],
                         "no_regression_candidate_for_target_check")

    def test_zero_budget_is_real_and_zero_parameters_invalid(self):
        suite, baseline, candidate = fixture()
        suite["limits"]["max_total_card_hours"] = 0
        baseline["suite_sha256"] = candidate["suite_sha256"] = suite_sha256(suite)
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "keep_baseline")
        suite, baseline, candidate = fixture()
        candidate["model"]["parameter_count"] = 0
        with self.assertRaisesRegex(ContractError, "positive integer"):
            assess(suite, baseline, candidate)

    def test_old_suite_and_missing_detection_time_require_retest(self):
        suite, baseline, candidate = fixture()
        for key in ("artifact_sha256", "quality_targets", "check_mode"):
            suite.pop(key)
        baseline["suite_sha256"] = candidate["suite_sha256"] = suite_sha256(suite)
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "retest")
        suite, baseline, candidate = fixture()
        candidate["cases"][1]["first_detection_time_s"] = None
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "retest")

    def test_first_detection_regression_is_per_case(self):
        suite, baseline, candidate = fixture()
        candidate["cases"][0]["first_detection_time_s"] = 21
        candidate["cases"][1]["first_detection_time_s"] = 1
        result = assess(suite, baseline, candidate)
        self.assertEqual(result["decision"], "keep_baseline")
        self.assertIn("candidate_first_detection_slower", result["reasons"])

    def test_healthy_development_abstain_is_costed_and_budgeted(self):
        suite, baseline, candidate = fixture()
        suite["cases"].append({"id": "healthy-dev", "family": "sync", "role": "development",
                               "truth": "healthy", "truth_location": None})
        suite["limits"]["max_abstain_rate"] = 0.25
        for run in (baseline, candidate):
            run["cases"].append({"id": "healthy-dev", "status": "completed", "prediction": "healthy",
                                 "card_hours": 0.5, "job_wall_time_s": 50,
                                 "first_detection_time_s": None, "diagnosed_location": None})
            run["suite_sha256"] = suite_sha256(suite)
        candidate["cases"][-1]["prediction"] = "abstain"
        result = assess(suite, baseline, candidate)
        self.assertEqual(result["decision"], "no_regression_candidate_for_target_check")
        self.assertEqual(result["candidate"]["counts"]["coverage_rate"], 0.75)
        self.assertEqual(result["candidate"]["counts"]["abstain_rate"], 0.25)
        suite["limits"]["max_abstain_rate"] = 0
        baseline["suite_sha256"] = candidate["suite_sha256"] = suite_sha256(suite)
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "keep_baseline")

    def test_localization_requires_labeled_heldout_and_target(self):
        suite, baseline, candidate = fixture()
        suite["check_mode"] = "localization"
        suite["quality_targets"]["min_heldout_localization_hit_rate"] = 1
        baseline["suite_sha256"] = candidate["suite_sha256"] = suite_sha256(suite)
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "retest")
        suite["cases"][1]["truth_location"] = "rollout.worker"
        baseline["cases"][1]["diagnosed_location"] = "rollout.worker"
        candidate["cases"][1]["diagnosed_location"] = "rollout.worker"
        baseline["suite_sha256"] = candidate["suite_sha256"] = suite_sha256(suite)
        self.assertEqual(assess(suite, baseline, candidate)["decision"],
                         "no_regression_candidate_for_target_check")
        candidate["cases"][1]["diagnosed_location"] = "wrong"
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "keep_baseline")

    def test_zero_localization_target_rejected(self):
        suite, baseline, candidate = fixture()
        suite["check_mode"] = "localization"
        suite["quality_targets"]["min_heldout_localization_hit_rate"] = 0
        with self.assertRaisesRegex(ContractError, "must be positive"):
            suite_sha256(suite)

    def test_run_workload_digest_must_match_suite(self):
        suite, baseline, candidate = fixture()
        candidate["workload_artifact_sha256"] = hashlib.sha256(b"different bytes").hexdigest()
        with self.assertRaisesRegex(ContractError, "differs from frozen suite artifact"):
            assess(suite, baseline, candidate)

    def test_missing_run_digest_or_device_count_only_retests(self):
        suite, baseline, candidate = fixture()
        candidate.pop("workload_artifact_sha256")
        self.assertEqual(assess(suite, baseline, candidate)["decision"], "retest")
        suite, baseline, candidate = fixture()
        baseline["hardware"].pop("device_count")
        candidate["hardware"].pop("device_count")
        result = assess(suite, baseline, candidate)
        self.assertEqual(result["decision"], "retest")
        self.assertIn("device_count_missing", result["reasons"])

    def test_summed_cost_overflow_rejected(self):
        suite, baseline, candidate = fixture()
        for row in candidate["cases"]:
            row["card_hours"] = 1e308
        with self.assertRaisesRegex(ContractError, "summed cost is not finite"):
            assess(suite, baseline, candidate)

    def test_cli(self):
        suite, baseline, candidate = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("suite.json", "baseline.json", "candidate.json")]
            for path, value in zip(paths, (suite, baseline, candidate)):
                path.write_text(json.dumps(value), encoding="utf-8")
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(main([str(path) for path in paths]), 0)
            self.assertEqual(json.loads(out.getvalue())["decision"],
                             "no_regression_candidate_for_target_check")
            candidate["suite_sha256"] = "bad"
            paths[2].write_text(json.dumps(candidate), encoding="utf-8")
            err = StringIO()
            with redirect_stderr(err):
                self.assertEqual(main([str(path) for path in paths]), 2)
            self.assertIn("suite_sha256", err.getvalue())


if __name__ == "__main__":
    unittest.main()
