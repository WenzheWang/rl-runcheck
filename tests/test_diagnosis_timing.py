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

    def set_v2_protocol(self, *, wall=30, device_seconds=12):
        protocol = json.loads(self.protocol)
        protocol["schema_version"] = 2
        protocol["resource"] = "gres/gpu"
        for case in protocol["cases"]:
            case["limits"] = {"max_wall_s": wall, "max_device_seconds": device_seconds}
        self.protocol = json.dumps(protocol).encode()
        self.report["schema_version"] = 2
        self.report["protocol_sha256"] = sha256(self.protocol).hexdigest()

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

    def test_quality_transitions_compare_each_arm_with_its_predecessor(self):
        protocol = json.loads(self.protocol)
        protocol["arms"].append("third")
        self.protocol = json.dumps(protocol).encode()
        self.report["protocol_sha256"] = sha256(self.protocol).hexdigest()
        self.report["runs"][0]["submissions"] = [
            {"elapsed_s": 5, "prediction": "fault", "location": "kernel"}]
        self.report["runs"][2]["submissions"] = [
            {"elapsed_s": 6, "prediction": "fault", "location": "scale"}]
        self.report["runs"][3]["submissions"] = [
            {"elapsed_s": 4, "prediction": "healthy", "location": None}]
        self.report["runs"].extend([
            {"arm": "third", "case_id": "bad", "wall_s": 10, "parent_jobs": [], "submissions": [
                {"elapsed_s": 7, "prediction": "fault", "location": "kernel"}]},
            {"arm": "third", "case_id": "good", "wall_s": 10, "parent_jobs": [], "submissions": [
                {"elapsed_s": 8, "prediction": "healthy", "location": None}]},
        ])

        transitions = self.score()["quality_transitions"]
        self.assertEqual([(row["previous_arm"], row["arm"]) for row in transitions],
                         [("baseline", "candidate"), ("candidate", "third")])
        self.assertEqual(transitions[0]["regressed_case_ids"], [])
        self.assertEqual(transitions[1]["regressed_case_ids"], ["bad"])
        self.assertEqual(transitions[1]["cases"], [
            {"case_id": "bad", "degradations": ["new_wrong_location", "lost_correct_final_location"]},
            {"case_id": "good", "degradations": []},
        ])

    def test_equal_aggregate_accuracy_can_hide_a_case_regression(self):
        protocol = json.loads(self.protocol)
        protocol["cases"].append({"id": "other", "family": "weight", "source_kind": "synthetic",
                                  "truth": "fault", "truth_location": "scale"})
        self.protocol = json.dumps(protocol).encode()
        self.report["protocol_sha256"] = sha256(self.protocol).hexdigest()
        self.report["runs"][2]["submissions"] = [
            {"elapsed_s": 12, "prediction": "fault", "location": "kernel"}]
        self.report["runs"].extend([
            {"arm": "baseline", "case_id": "other", "wall_s": 10, "parent_jobs": [], "submissions": [
                {"elapsed_s": 5, "prediction": "fault", "location": "kernel"}]},
            {"arm": "candidate", "case_id": "other", "wall_s": 10, "parent_jobs": [], "submissions": [
                {"elapsed_s": 5, "prediction": "fault", "location": "scale"}]},
        ])

        result = self.score()
        self.assertEqual(result["arms"]["baseline"]["final_location_accuracy"], 0.5)
        self.assertEqual(result["arms"]["candidate"]["final_location_accuracy"], 0.5)
        transition = result["quality_transitions"][0]
        self.assertEqual(transition["regressed_case_ids"], ["bad", "good"])
        self.assertEqual(transition["cases"][0], {"case_id": "bad", "degradations": [
            "new_wrong_location", "lost_correct_final_location"]})

    def test_quality_transitions_distinguish_final_and_ever_alarms(self):
        baseline_bad, baseline_good, candidate_bad, candidate_good = self.report["runs"]
        baseline_bad["submissions"] = [{"elapsed_s": 5, "prediction": "fault", "location": "scale"}]
        baseline_good["submissions"] = [{"elapsed_s": 5, "prediction": "healthy", "location": None}]
        candidate_bad["submissions"] = [{"elapsed_s": 5, "prediction": "healthy", "location": None}]
        candidate_good["submissions"] = [
            {"elapsed_s": 3, "prediction": "fault", "location": None},
            {"elapsed_s": 5, "prediction": "healthy", "location": None}]

        cases = self.score()["quality_transitions"][0]["cases"]
        self.assertEqual(cases[0]["degradations"], [
            "new_unlocalized_fault", "new_explicit_false_negative", "lost_correct_final_location"])
        self.assertEqual(cases[1]["degradations"], ["new_ever_false_alarm"])
        candidate_bad["submissions"] = [{"elapsed_s": 5, "prediction": "unknown", "location": None}]
        candidate_good["submissions"] = [{"elapsed_s": 5, "prediction": "fault", "location": None}]
        cases = self.score()["quality_transitions"][0]["cases"]
        self.assertEqual(cases[0]["degradations"], [
            "new_unlocalized_fault", "new_unresolved", "lost_correct_final_location"])
        self.assertEqual(cases[1]["degradations"], ["new_false_positive", "new_ever_false_alarm"])

    def test_jobs_are_exclusive_to_one_arm_and_case(self):
        self.report["runs"][2]["parent_jobs"] = ["11"]
        with self.assertRaisesRegex(ContractError, "disjoint"):
            self.score()

    def test_rejects_missing_pairs(self):
        self.report["runs"].pop()
        with self.assertRaisesRegex(ContractError, "exactly one record"):
            self.score()

    def test_v1_report_has_no_budget_fields(self):
        result = self.score()
        self.assertEqual(result["schema_version"], 1)
        self.assertNotIn("budget_status", result)
        for arm in result["arms"].values():
            self.assertNotIn("budget_status", arm)
            for case in arm["cases"]:
                self.assertTrue({"limits", "allocations", "budget_status", "budget_reasons"}.isdisjoint(case))

    def test_v2_scores_each_arm_against_same_limits_and_excludes_shared_history(self):
        self.set_v2_protocol()
        result = self.score()
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(result["budget_status"], "within_limits")
        self.assertEqual(result["shared_history"]["total_device_seconds"], 5)
        for arm, used in (("baseline", 12), ("candidate", 1)):
            with self.subTest(arm=arm):
                summary = result["arms"][arm]
                self.assertEqual(summary["budget_status"], "within_limits")
                fault, healthy = summary["cases"]
                self.assertEqual(fault["wall_s"], 30)
                self.assertEqual(fault["limits"], {"max_wall_s": 30, "max_device_seconds": 12})
                self.assertEqual(fault["allocations"]["total_device_seconds"], used)
                self.assertEqual(fault["budget_status"], "within_limits")
                self.assertEqual(fault["budget_reasons"], [])
                self.assertEqual(healthy["allocations"]["total_device_seconds"], 0)

    def test_v2_cannot_change_the_frozen_resource_on_replay(self):
        self.set_v2_protocol(device_seconds=7)
        self.assertEqual(self.score()["budget_status"], "over_limit")
        with self.assertRaisesRegex(ContractError, "resource differs"):
            score(self.protocol, json.dumps(self.report).encode(), self.accounting, resource="gres/npu")

    def test_v2_reports_wall_breach_even_without_accounting(self):
        self.set_v2_protocol(wall=29)
        self.accounting = None
        result = self.score()
        baseline = result["arms"]["baseline"]
        case = baseline["cases"][0]
        self.assertEqual(result["budget_status"], "over_limit")
        self.assertEqual(baseline["budget_status"], "over_limit")
        self.assertEqual(case["budget_status"], "over_limit")
        self.assertEqual(case["budget_reasons"], ["wall_s_exceeds_limit", "allocation_accounting_incomplete"])
        self.assertEqual(case["first_correct_location_s"], 20)

    def test_v2_reports_device_breach_from_complete_or_partial_accounting(self):
        self.set_v2_protocol(device_seconds=7)
        complete = self.accounting
        for accounting, expected_total, reasons in (
            (complete, 12, ["device_seconds_exceeds_limit"]),
            (complete.replace(b"12|COMPLETED|2|cpu=1,gres/gpu=2", b"12|COMPLETED|2|Unknown"), None,
             ["device_seconds_exceeds_limit", "allocation_accounting_incomplete"]),
        ):
            with self.subTest(expected_total=expected_total):
                self.accounting = accounting
                result = self.score()
                self.assertEqual(result["budget_status"], "over_limit")
                case = result["arms"]["baseline"]["cases"][0]
                self.assertEqual(case["allocations"]["total_device_seconds"], expected_total)
                self.assertEqual(case["budget_status"], "over_limit")
                self.assertEqual(case["budget_reasons"], reasons)
                self.assertEqual(result["arms"]["candidate"]["budget_status"], "within_limits")

    def test_v2_incomplete_accounting_cannot_establish_compliance(self):
        self.set_v2_protocol()
        partial = self.accounting.replace(b"12|COMPLETED|2|cpu=1,gres/gpu=2", b"12|RUNNING|2|cpu=1,gres/gpu=2")
        for accounting in (None, partial):
            with self.subTest(accounting=accounting):
                self.accounting = accounting
                result = self.score()
                self.assertEqual(result["budget_status"], "unverified")
                baseline = result["arms"]["baseline"]
                self.assertEqual(baseline["budget_status"], "unverified")
                fault, healthy = baseline["cases"]
                self.assertEqual(fault["budget_status"], "unverified")
                self.assertEqual(fault["budget_reasons"], ["allocation_accounting_incomplete"])
                self.assertIsNone(fault["allocations"]["total_device_seconds"])
                self.assertEqual(healthy["budget_status"], "within_limits")

    def test_v2_accepts_zero_device_limit_and_checks_frozen_bytes(self):
        self.set_v2_protocol(device_seconds=0)
        result = self.score()
        for arm in result["arms"].values():
            fault, healthy = arm["cases"]
            self.assertEqual(fault["budget_reasons"], ["device_seconds_exceeds_limit"])
            self.assertEqual(healthy["budget_status"], "within_limits")
        self.protocol += b"\n"
        with self.assertRaisesRegex(ContractError, "do not match"):
            self.score()

    def test_v2_rejects_malformed_versions_and_limits(self):
        self.set_v2_protocol()
        valid = self.protocol
        for version in (True, 2.0, "2", 3):
            with self.subTest(protocol_version=version):
                protocol = json.loads(valid)
                protocol["schema_version"] = version
                with self.assertRaisesRegex(ContractError, "unsupported diagnosis protocol"):
                    score(json.dumps(protocol).encode(), b"", None)
        for version in (True, 1, 2.0, "2", 3):
            with self.subTest(observation_version=version):
                self.report["schema_version"] = version
                with self.assertRaisesRegex(ContractError, "do not match"):
                    self.score()
        for key, values in (("max_wall_s", (0, -1, True, 1e309)),
                            ("max_device_seconds", (-1, True, 1e309)),
                            ("extra", (1,))):
            for value in values:
                with self.subTest(key=key, value=value):
                    protocol = json.loads(valid)
                    protocol["cases"][0]["limits"][key] = value
                    with self.assertRaises(ContractError):
                        score(json.dumps(protocol).encode(), b"", None)
        for key in ("limits", "max_wall_s", "max_device_seconds"):
            with self.subTest(missing=key):
                protocol = json.loads(valid)
                case = protocol["cases"][0]
                del (case if key == "limits" else case["limits"])[key]
                with self.assertRaisesRegex(ContractError, "missing"):
                    score(json.dumps(protocol).encode(), b"", None)
