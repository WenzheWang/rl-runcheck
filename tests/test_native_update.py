import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from rl_fault_proxy.cli import main


CASE = Path(__file__).resolve().parents[1] / "examples/a800-native-update"


class NativeUpdateTest(unittest.TestCase):
    def invoke(self, name, receipt=None, *, text=False, full=False):
        with tempfile.TemporaryDirectory() as directory:
            path = CASE / f"{name}.json"
            if receipt is not None:
                path = Path(directory) / "receipt.json"
                path.write_text(json.dumps(receipt), encoding="utf-8")
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                code = main(["diagnose", "--exit-policy", "ci", "--format", "text" if text else "json",
                             "native-update", str(CASE / "spec.json"), str(path), "--case", name])
            self.assertEqual(stderr.getvalue(), "")
            if text:
                return code, stdout.getvalue()
            report = json.loads(stdout.getvalue())
            return code, report if full else report["native_update"]

    def load(self, name):
        return json.loads((CASE / f"{name}.json").read_bytes())

    def test_native_positive_and_negative_capture(self):
        for name, expected in {
            "healthy": (0, "aligned", None, [], [], 101, 1, True),
            "omitted_apply": (10, "mismatch", "worker", ["1"], [], 0, 0, False),
            "missing_readback": (20, "missing_evidence", "worker", [], ["1"], 0, 0, False),
            "repaired": (0, "aligned", None, [], [], 179, 1, True),
        }.items():
            with self.subTest(name=name):
                code, report = self.invoke(name)
                self.assertEqual((code, report["outcome"], report["first_boundary"],
                                  report["mismatched_worker_ranks"], report["missing_worker_ranks"],
                                  report["request"]["generated"], report["actual_loss_matches"],
                                  report["trace_joined"]), expected)
                self.assertEqual(report["request"]["delivered"], expected[5])

    def test_reject_same_update_with_another_attempt(self):
        code, report = self.invoke("omitted_apply", self.load("repaired"))
        self.assertEqual((code, report["outcome"], report["first_boundary"]), (10, "scope_mismatch", "binding"))
        self.assertEqual(report["conflicts"]["receipt"], ["attempt"])

    def test_reject_foreign_candidate_in_nested_loss_even_with_current_envelope(self):
        receipt = self.load("healthy")
        receipt["loss"]["binding"]["candidate_id"] = "0" * 64
        code, report = self.invoke("healthy", receipt)
        self.assertEqual((code, report["outcome"], report["conflicts"]), (10, "scope_mismatch", {"loss": ["candidate_id"]}))

    def test_reject_worker_report_from_another_attempt_under_current_envelope(self):
        receipt = copy.deepcopy(self.load("omitted_apply"))
        receipt["worker"] = self.load("repaired")["worker"]
        code, report = self.invoke("omitted_apply", receipt)
        self.assertEqual((code, report["conflicts"]), (10, {"worker": ["attempt"]}))

    def test_missing_transfer_with_observed_healthy_request_is_missing_evidence(self):
        receipt = self.load("healthy")
        receipt["transfer"]["digests"].pop("1")
        code, report = self.invoke("healthy", receipt)
        self.assertEqual((code, report["outcome"], report["first_boundary"]),
                         (20, "missing_evidence", "transfer"))

    def test_missing_readback_and_consumption_violation_fail_ci(self):
        receipt = self.load("missing_readback")
        receipt["loss"]["matches"] = 1
        code, full = self.invoke("missing_readback", receipt, full=True)
        report = full["native_update"]
        self.assertEqual((code, report["outcome"], report["first_boundary"]), (10, "mismatch", "worker"))
        self.assertIn({"boundary": "loss", "kind": "mismatch"}, report["findings"])
        self.assertEqual(full["observed_boundary"], {"stage": "worker", "kind": "missing_evidence"})

    def test_worker_can_prove_mismatch_with_missing_transfer(self):
        receipt = self.load("omitted_apply")
        receipt["transfer"]["digests"].pop("1")
        code, report = self.invoke("omitted_apply", receipt)
        self.assertEqual((code, report["outcome"], report["first_boundary"]), (10, "mismatch", "transfer"))
        self.assertEqual(report["mismatched_worker_ranks"], ["1"])

    def test_repeated_loss_is_a_failure_even_without_request_row(self):
        receipt = self.load("healthy")
        receipt["request"] = None
        receipt["loss"]["matches"] = 2
        code, report = self.invoke("healthy", receipt)
        self.assertEqual((code, report["outcome"], report["first_boundary"]), (10, "mismatch", "request"))
        self.assertIn({"boundary": "loss", "kind": "mismatch"}, report["findings"])

    def test_trace_and_loss_are_independently_bound_to_the_request(self):
        for boundary in ("trace", "loss"):
            with self.subTest(boundary=boundary):
                receipt = self.load("healthy")
                receipt[boundary]["request"] = "0" * 64
                code, report = self.invoke("healthy", receipt)
                self.assertEqual((code, report["outcome"], report["first_boundary"]), (10, "mismatch", boundary))

    def test_text_feedback_identifies_rank_and_next_action(self):
        code, report = self.invoke("omitted_apply", text=True)
        self.assertEqual(code, 10)
        self.assertIn("Mismatched worker ranks: 1", report)
        self.assertIn("collect fresh readbacks", report)
        self.assertIn("0 generated, 0 delivered", report)
