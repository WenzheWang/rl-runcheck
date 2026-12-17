"""Fixed offline cohort replay and targeted contradiction checks."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.grpo_loss_cohort import audit, audit_tp2_gate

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


class TP2GateTests(unittest.TestCase):
    def setUp(self):
        self.receipt = json.loads(CASE.with_name("tp2-admission.json").read_bytes())
        self.healthy = self.receipt["arms"]["healthy"]
        self.faulty = self.receipt["arms"]["faulty"]

    def test_native_controls_and_repaired_cohort(self):
        self.assertEqual(audit_tp2_gate(self.receipt), {
            "loss_rows": 4, "active_tokens": 128, "first_request_policy": 1})

    def test_repair_with_old_rank(self):
        self.faulty["stages"][2]["readbacks"]["1"] = self.faulty["stages"][0]["readbacks"]["1"]
        with self.assertRaisesRegex(ContractError, "incorrect active shard"):
            audit_tp2_gate(self.receipt)

    def test_missing_repaired_rank_and_early_release(self):
        original = deepcopy(self.receipt)
        del self.faulty["stages"][2]["readbacks"]["1"]
        with self.assertRaisesRegex(ContractError, "incorrect rank readback coverage"):
            audit_tp2_gate(self.receipt)
        original["arms"]["faulty"]["stages"][1]["delivered_tokens"] = 1
        with self.assertRaisesRegex(ContractError, "generation or delivery before release"):
            audit_tp2_gate(original)

    def test_foreign_readback_and_changed_loss_input(self):
        original = deepcopy(self.receipt)
        self.faulty["stages"][2]["publication"] = self.healthy["stages"][0]["publication"]
        with self.assertRaisesRegex(ContractError, "crosses publications"):
            audit_tp2_gate(self.receipt)
        original["arms"]["faulty"]["cohort"][0]["loss_input_sha256"] = "0" * 64
        with self.assertRaisesRegex(ContractError, "disagree on cohort"):
            audit_tp2_gate(original)

    def test_changed_first_policy_and_token_logprob(self):
        original = deepcopy(self.receipt)
        self.faulty["first_request_policy"] = 2
        with self.assertRaisesRegex(ContractError, "first request policy"):
            audit_tp2_gate(self.receipt)
        original["arms"]["faulty"]["cohort"][0]["logprob_sha256"] = "0" * 64
        with self.assertRaisesRegex(ContractError, "disagree on cohort"):
            audit_tp2_gate(original)

    def test_publisher_identity_and_native_counter_boundary(self):
        original = deepcopy(self.receipt)
        self.faulty["capture"]["receiver_processes"]["1"] = self.faulty["capture"]["publisher_processes"][0]
        with self.assertRaisesRegex(ContractError, "observations are not distinct"):
            audit_tp2_gate(self.receipt)
        original["gate_boundary"] = "after_enqueue"
        with self.assertRaisesRegex(ContractError, "Unexpected native generation boundary"):
            audit_tp2_gate(original)

    def test_gate_timing_components(self):
        self.healthy["timing_ms"]["gate_wall_ms"] = 0.1
        with self.assertRaisesRegex(ContractError, "timing components exceed gate time"):
            audit_tp2_gate(self.receipt)


if __name__ == "__main__":
    unittest.main()
