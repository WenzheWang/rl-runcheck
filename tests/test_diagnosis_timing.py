import json
from hashlib import sha256
from unittest import TestCase

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diagnosis_timing import score


class DiagnosisTimingTest(TestCase):
    def setUp(self):
        protocol = {"schema_version": 1, "arms": ["baseline", "candidate"], "shared_parent_jobs": ["10"],
                    "cases": [{"id": "bad", "family": "weight", "source_kind": "live", "truth": "fault",
                               "truth_location": "scale"},
                              {"id": "good", "family": "weight", "source_kind": "archive", "truth": "healthy",
                               "truth_location": None}]}
        self.protocol = json.dumps(protocol).encode()
        self.report = {"schema_version": 1, "protocol_sha256": sha256(self.protocol).hexdigest(), "runs": [
            {"arm": "baseline", "case_id": "bad", "wall_s": 30, "parent_jobs": ["11", "12"], "submissions": [
                {"elapsed_s": 5, "prediction": "fault", "location": "kernel"},
                {"elapsed_s": 20, "prediction": "fault", "location": "scale"},
            ]},
            {"arm": "baseline", "case_id": "good", "wall_s": 9, "parent_jobs": [], "submissions": [
                {"elapsed_s": 2, "prediction": "fault", "location": None},
                {"elapsed_s": 7, "prediction": "healthy", "location": None},
            ]},
            {"arm": "candidate", "case_id": "bad", "wall_s": 30, "parent_jobs": ["13"], "submissions": []},
            {"arm": "candidate", "case_id": "good", "wall_s": 10, "parent_jobs": [], "submissions": [
                {"elapsed_s": 4, "prediction": "fault", "location": "scale"},
            ]},
        ]}
        self.accounting = (b"JobID|State|ElapsedRaw|AllocTRES\n10|COMPLETED|5|cpu=1,gres/gpu=1\n"
                           b"11|FAILED|4|cpu=1,gres/gpu=2\n12|COMPLETED|2|cpu=1,gres/gpu=2\n"
                           b"13|CANCELLED|1|cpu=1,gres/gpu=1\n")

    def score(self):
        return score(self.protocol, json.dumps(self.report).encode(), self.accounting)

    def test_distinguishes_alarm_localization_and_failed_job_cost(self):
        result = self.score()
        baseline = result["arms"]["baseline"]
        self.assertEqual(baseline["cases"][0]["first_fault_alarm_s"], 5)
        self.assertEqual(baseline["median_first_correct_location_s"], 20)
        self.assertEqual(baseline["allocations"]["total_device_seconds"], 12)
        self.assertEqual(result["shared_history"]["total_device_seconds"], 5)
        self.assertTrue(baseline["cases"][1]["ever_false_alarm"])
        self.assertEqual(baseline["healthy_cases_with_any_false_alarm"], 1)
        self.assertEqual(baseline["false_positives"], 0)
        self.assertEqual(result["arms"]["candidate"]["false_positives"], 1)
        self.assertEqual(result["arms"]["candidate"]["missed_faults"], 1)
        self.assertEqual(result["arms"]["candidate"]["unresolved_faults"], 1)
        self.assertEqual(result["arms"]["candidate"]["unlocalized_faults"], 1)
        self.assertEqual(baseline["final_location_accuracy"], 1.0)
        self.assertEqual(result["arms"]["candidate"]["false_negatives"], 0)
        self.assertEqual(result["cases_located_by_all_arms"], [])
        self.assertIsNone(result["paired_timing"]["baseline"]["median_first_correct_location_s"])

    def test_paired_timing_uses_mutually_located_cases(self):
        self.report["runs"][2]["submissions"] = [{"elapsed_s": 12, "prediction": "fault", "location": "scale"}]
        result = self.score()
        self.assertEqual(result["cases_located_by_all_arms"], ["bad"])
        self.assertEqual(result["paired_timing"]["candidate"]["median_delta_from_reference_s"], -8)

    def test_wrong_location_and_missing_location_are_distinct(self):
        baseline_run, _, candidate_run, _ = self.report["runs"]
        baseline_run["submissions"] = [{"elapsed_s": 5, "prediction": "fault", "location": "kernel"}]
        candidate_run["submissions"] = [{"elapsed_s": 6, "prediction": "fault", "location": None}]

        result = self.score()["arms"]
        baseline = result["baseline"]
        candidate = result["candidate"]
        self.assertTrue(baseline["cases"][0]["mislocalized_fault"])
        self.assertTrue(candidate["cases"][0]["unlocalized_fault"])
        self.assertEqual((baseline["mislocalized_faults"], baseline["unlocalized_faults"]), (1, 0))
        self.assertEqual((candidate["mislocalized_faults"], candidate["unlocalized_faults"]), (0, 1))
        for arm in result.values():
            self.assertEqual(arm["missed_faults"], 0)
            self.assertEqual(arm["final_location_accuracy"], 0.0)
            self.assertEqual(arm["correctly_located"], 0)

    def test_correct_first_location_does_not_hide_wrong_final_location(self):
        self.report["runs"][2]["submissions"] = [
            {"elapsed_s": 12, "prediction": "fault", "location": "scale"},
            {"elapsed_s": 18, "prediction": "fault", "location": "kernel"},
        ]

        result = self.score()
        baseline = result["arms"]["baseline"]
        candidate = result["arms"]["candidate"]
        self.assertEqual(result["cases_located_by_all_arms"], ["bad"])
        self.assertEqual(candidate["cases"][0]["first_correct_location_s"], 12)
        self.assertEqual(candidate["correctly_located"], 1)
        self.assertFalse(candidate["cases"][0]["final_location_correct"])
        self.assertEqual(candidate["mislocalized_faults"], 1)
        self.assertEqual(candidate["unlocalized_faults"], 0)
        self.assertEqual(candidate["final_location_accuracy"], 0.0)
        self.assertEqual(baseline["final_location_accuracy"], 1.0)

    def test_jobs_are_exclusive_to_one_arm_and_case(self):
        self.report["runs"][2]["parent_jobs"] = ["11"]
        with self.assertRaisesRegex(ContractError, "disjoint"):
            self.score()

    def test_rejects_missing_pairs(self):
        self.report["runs"].pop()
        with self.assertRaisesRegex(ContractError, "exactly one record"):
            self.score()
