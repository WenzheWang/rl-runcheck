"""Forward-loop regressions for incomplete and unsupported evidence."""

from pathlib import Path
import tempfile
import unittest

from rl_fault_proxy.forward_loop import plan_next, run_round


class EmptyEvidence(unittest.TestCase):
    def test_incomplete_receipt_does_not_schedule_a_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            receipt = directory / "empty.json"
            receipt.write_text("{}")
            result = run_round(receipt, directory / "state")
            self.assertIn(result["round"]["assessment"]["decision"], {"inspect_evidence", "repair_integrity"})
            self.assertIsNone(plan_next(receipt, directory / "state")["probe"])
            self.assertEqual(result["launched_jobs"], 0)

    def test_invalid_input_cannot_create_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            receipt = directory / "invalid.json"
            for value in ('{"a":1,"a":2}', '{"a":NaN}', "[]"):
                receipt.write_text(value)
                with self.assertRaises(ValueError):
                    run_round(receipt, directory / "state")
            self.assertFalse((directory / "state").exists())

    def test_unrelated_receipt_returns_to_original_workflow_without_claiming_a_fault(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            receipt = directory / "job.json"
            receipt.write_text('{"schema": 2, "state": "FAILED", "stage": "verification"}')
            result = run_round(receipt, directory / "state")
            assessment = result["round"]["assessment"]
            self.assertEqual(assessment["decision"], "inspect_evidence")
            self.assertEqual(assessment["next_action"], "use_original_workflow")
            self.assertIsNone(assessment["baseline_metrics"])
            self.assertIsNone(plan_next(receipt, directory / "state")["fault_boundary"])


if __name__ == "__main__":
    unittest.main()
