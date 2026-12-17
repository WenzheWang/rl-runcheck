"""Fixed offline cohort replay and targeted contradiction checks."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from rl_fault_proxy.grpo_loss_cohort import audit

CASE = Path(__file__).resolve().parents[1] / "examples/ascend-grpo-loss-cohort/receipt.json"


class LossCohortTests(unittest.TestCase):
    def setUp(self):
        self.receipt = json.loads(CASE.read_bytes())

    def events(self, arm, name):
        return [r for r in self.receipt["arms"][arm]["receipt"]["resume"] if r["event"] == name]

    def test_fixed_cohort(self):
        stage, kind, _, result = audit(self.receipt)
        self.assertEqual((stage, kind), (None, None))
        self.assertEqual((result["cohort_rows"], result["active_loss_tokens"]), (4, 128))
        self.assertEqual({a: row["status"] for a, row in result["arms"].items()}, {
            "healthy": "verified", "old_weight": "failed_check", "missing_readback": "missing_evidence"})
        self.assertEqual([row["readbacks"]["observed"] for row in result["arms"].values()], [4, 4, 3])

    def test_loss_input_mismatch(self):
        self.events("missing_readback", "worker_policy_loss")[0]["loss_input_sha256"][0] = "0" * 64
        self.assertEqual(audit(self.receipt)[:2], ("cohort_inputs", "failed_check"))

    def test_failed_restoration(self):
        old = self.events("old_weight", "controlled_old_readback")[0]
        old["restored"]["active"]["sha256"] = old["old_source"]["sha256"]
        self.assertEqual(audit(self.receipt)[:2], ("release_gate", "failed_check"))

    def test_early_release(self):
        admission = self.events("old_weight", "native_generate_admitted")[1]
        release = next(r for r in self.events("old_weight", "native_cohort_released")
                       if r["request"] == admission["request"])
        release["time_ns"] = admission["time_ns"] - 1
        self.assertEqual(audit(self.receipt)[:2], ("release_gate", "failed_check"))

    def test_foreign_attempt_or_submit_slot(self):
        original = deepcopy(self.receipt)
        self.receipt["arms"]["old_weight"]["attempt_id"] = self.receipt["arms"]["healthy"]["attempt_id"]
        self.assertEqual(audit(self.receipt)[:2], ("cohort_inputs", "failed_check"))
        self.receipt = original
        self.events("old_weight", "native_cohort_released")[1]["submit_position"] = 3
        self.assertEqual(audit(self.receipt)[:2], ("release_gate", "failed_check"))


if __name__ == "__main__":
    unittest.main()
