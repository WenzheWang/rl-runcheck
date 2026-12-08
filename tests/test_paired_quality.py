"""Explicit paired examples for the standalone quality check."""

import copy
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from rl_fault_proxy.paired_quality import (ValidationError, assess, load_json, main,
                                           protocol_sha256)


def fixture(count=100, draws=2, source="independently_sampled_holdout"):
    protocol = {
        "schema_version": 1,
        "task_id": "one-task",
        "model_id": "one-model-family",
        "dataset_id": "heldout-v1",
        "scorer_id": "exact-match-v1",
        "sampling_protocol_id": "temperature-0.7-seeds-v1",
        "problem_source": source,
        "problem_ids": [f"p{i:03d}" for i in range(count)],
        "draws_per_problem": draws,
        "margin": 0.1,
        "confidence": 0.95,
    }
    role = "heldout" if source == "independently_sampled_holdout" else "diagnostic"

    def run(run_id, bit):
        return {
            "schema_version": 1,
            "protocol_sha256": protocol_sha256(protocol),
            "run_id": run_id,
            "checkpoint_id": f"checkpoint-{run_id}",
            "execution": {"precision": "bf16", "hardware": "A800", "framework": "verl-v1"},
            "sample_role": role,
            "problems": [{"problem_id": problem_id, "draws": [bit] * draws}
                         for problem_id in protocol["problem_ids"]],
        }

    return protocol, run("baseline", 1), run("candidate", 1)


class PairedQualityTests(unittest.TestCase):
    def test_large_decline_is_detected(self):
        protocol, baseline, candidate = fixture()
        for problem in candidate["problems"]:
            problem["draws"] = [0, 0]
        result = assess(protocol, baseline, candidate)
        self.assertEqual(result["verdict"], "degradation")
        self.assertEqual(result["difference_numerator"], -200)
        self.assertEqual(result["rate_denominator"], 200)
        self.assertLess(result["upper_bound"], -protocol["margin"])

    def test_small_sample_is_inconclusive(self):
        protocol, baseline, candidate = fixture(count=2)
        result = assess(protocol, baseline, candidate)
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertEqual(result["mean_paired_difference"], 0)

    def test_clear_noninferiority_needs_enough_problems(self):
        protocol, baseline, candidate = fixture(count=1000)
        result = assess(protocol, baseline, candidate)
        self.assertEqual(result["verdict"], "noninferior")
        self.assertGreaterEqual(result["lower_bound"], -protocol["margin"])

    def test_diagnostic_is_descriptive_only(self):
        protocol, baseline, candidate = fixture(source="diagnostic")
        result = assess(protocol, baseline, candidate)
        self.assertEqual(result["verdict"], "descriptive_only")
        self.assertEqual(result["evidence_level"], "diagnostic_descriptive")
        self.assertIsNone(result["lower_bound"])
        self.assertIsNone(result["upper_bound"])
        self.assertIs(result["promotion_authorized"], False)

    def test_same_checkpoint_different_runs_and_precision_are_descriptive_of_pair(self):
        protocol, baseline, candidate = fixture(count=1000)
        candidate["checkpoint_id"] = baseline["checkpoint_id"]
        candidate["execution"]["precision"] = "fp8"
        result = assess(protocol, baseline, candidate)
        self.assertEqual(result["verdict"], "noninferior")
        self.assertEqual(result["baseline_checkpoint_id"], result["candidate_checkpoint_id"])
        self.assertEqual(result["baseline_execution"]["precision"], "bf16")
        self.assertEqual(result["candidate_execution"]["precision"], "fp8")
        self.assertEqual(result["evidence_level"], "protocol_declared_holdout_unverified")
        self.assertIs(result["promotion_authorized"], False)
        self.assertIn("Causal attribution", " ".join(result["unverified_claims"]))

    def test_wide_margin_does_not_authorize_promotion(self):
        protocol, baseline, candidate = fixture(count=1000)
        protocol["margin"] = 0.9
        digest = protocol_sha256(protocol)
        baseline["protocol_sha256"] = digest
        candidate["protocol_sha256"] = digest
        for problem in candidate["problems"][:100]:
            problem["draws"] = [0, 0]
        result = assess(protocol, baseline, candidate)
        self.assertEqual(result["verdict"], "noninferior")
        self.assertEqual(result["mean_paired_difference"], -0.1)
        self.assertIs(result["promotion_authorized"], False)
        self.assertIn("margin", result["statistical_interpretation"])
        self.assertIn("acceptability", " ".join(result["unverified_claims"]))

    def test_external_digest_check_is_explicit(self):
        protocol, baseline, candidate = fixture(count=3)
        self.assertEqual(assess(protocol, baseline, candidate)["expected_digest_match_status"],
                         "not_provided")
        digest = protocol_sha256(protocol)
        self.assertEqual(assess(protocol, baseline, candidate,
                                expected_protocol_sha256=digest)["expected_digest_match_status"],
                         "matched")
        for bad in ("", "z" * 64, "0" * 64):
            with self.subTest(bad=bad):
                with self.assertRaises(ValidationError):
                    assess(protocol, baseline, candidate, expected_protocol_sha256=bad)

    def test_missing_duplicate_and_extra_problems_rejected(self):
        protocol, baseline, candidate = fixture(count=3)
        for change in (lambda run: run["problems"].pop(),
                       lambda run: run["problems"].append(copy.deepcopy(run["problems"][0])),
                       lambda run: run["problems"][0].update(problem_id="outsider")):
            with self.subTest(change=change):
                altered = copy.deepcopy(candidate)
                change(altered)
                with self.assertRaises(ValidationError):
                    assess(protocol, baseline, altered)

    def test_abnormal_draws_and_wrong_count_rejected(self):
        protocol, baseline, candidate = fixture(count=3)
        for draws in ([True, 1], [0, 2], [1], [1, None]):
            with self.subTest(draws=draws):
                altered = copy.deepcopy(candidate)
                altered["problems"][0]["draws"] = draws
                with self.assertRaises(ValidationError):
                    assess(protocol, baseline, altered)

    def test_identity_and_protocol_drift_rejected(self):
        protocol, baseline, candidate = fixture(count=3)
        mutations = [
            lambda p, b, c: c.update(run_id=b["run_id"]),
            lambda p, b, c: c.pop("checkpoint_id"),
            lambda p, b, c: c["execution"].update(precision=""),
            lambda p, b, c: c.update(sample_role="diagnostic"),
            lambda p, b, c: p.update(scorer_id="changed-scorer"),
            lambda p, b, c: p.update(problem_ids=list(reversed(p["problem_ids"]))),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                p, b, c = copy.deepcopy((protocol, baseline, candidate))
                mutate(p, b, c)
                with self.assertRaises(ValidationError):
                    assess(p, b, c)

    def test_duplicate_protocol_problem_and_duplicate_json_key_rejected(self):
        protocol, baseline, candidate = fixture(count=2)
        protocol["problem_ids"] = ["p000", "p000"]
        with self.assertRaises(ValidationError):
            assess(protocol, baseline, candidate)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.json"
            path.write_text('{"run_id":"first","run_id":"second"}', encoding="utf-8")
            with self.assertRaises(ValidationError):
                load_json(path)

    def test_cli_emits_one_json_object_and_failure_stays_off_stdout(self):
        protocol, baseline, candidate = fixture(count=3)
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("protocol.json", "baseline.json", "candidate.json")]
            for path, obj in zip(paths, (protocol, baseline, candidate)):
                path.write_text(json.dumps(obj), encoding="utf-8")
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main([str(path) for path in paths])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(stdout.getvalue())["verdict"], "inconclusive")
            self.assertEqual(stderr.getvalue(), "")

            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(["--expected-protocol-sha256", protocol_sha256(protocol),
                             *(str(path) for path in paths)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(stdout.getvalue())["expected_digest_match_status"], "matched")

            candidate["problems"].pop()
            paths[2].write_text(json.dumps(candidate), encoding="utf-8")
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main([str(path) for path in paths])
            self.assertEqual(code, 2)
            self.assertEqual(stdout.getvalue(), "")
            self.assertIn("problem set differs", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
