import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_fault_proxy import late_recovery
from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diagnostic_evidence import render_text, resumed_update_evidence

FIXTURE = Path(__file__).resolve().parents[1] / "examples/a800-resume-update/late-synthetic.json"


def receipt():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def repair(value, *, delivered=True):
    value["late_delivery"].update(
        outcome="rejected_consumed" if delivered else "no_delivery",
        attempted_ids=["old-a", "old-b"] if delivered else [],
        waves=2 if delivered else 0,
    )
    value["queue"]["after"] = [{"wave": 0, "update": 3, "origin_update": 2, "present": {}}]
    for index, row in enumerate(value["worker_loss"]["rows"]):
        row["trajectory_id"] = f"fresh-{index}"


class LateRecoveryTests(unittest.TestCase):
    def test_queue_reentry_overwrite_and_actual_reconsumption(self):
        stage, kind, _, summary = late_recovery.audit(receipt())
        self.assertEqual((stage, kind), ("queue", "failed_check"))
        stages = summary["stages"]
        self.assertEqual(stages["queue"]["reentered_ids"], ["old-a", "old-b"])
        self.assertEqual([item["trajectory_id"] for item in stages["queue"]["overwrites"]], ["old-a"])
        self.assertEqual(stages["worker_loss"]["repeated_ids"], ["old-a", "old-b"])
        self.assertEqual(stages["worker_loss"]["denominator_status"], "verified")
        self.assertEqual(stages["worker_loss"]["matched_final_queue_ids"], ["old-a", "old-b"])

    def test_control_and_repair_verify_with_explicit_empty_queue_witness(self):
        for delivered in (False, True):
            with self.subTest(delivered=delivered):
                value = receipt()
                repair(value, delivered=delivered)
                self.assertEqual(late_recovery.audit(value)[:2], (None, None))

    def test_absence_of_capture_does_not_prove_rejection(self):
        value = receipt()
        repair(value)
        value["queue"]["after"] = []
        self.assertEqual(late_recovery.audit(value)[:2], ("queue", "missing_evidence"))

    def test_applied_waves_need_ordered_snapshots(self):
        value = receipt()
        repair(value)
        value["late_delivery"]["outcome"] = "apply_original_queue_writes"
        value["queue"]["after"] = [{"wave": 1, "update": 3, "origin_update": 2, "present": {}}]
        self.assertEqual(late_recovery.audit(value)[:2], ("queue", "missing_evidence"))

    def test_missing_queue_does_not_hide_actual_duplicate_training(self):
        value = receipt()
        del value["queue"]
        stage, kind, _, result = late_recovery.audit(value)
        self.assertEqual((stage, kind), ("worker_loss", "failed_check"))
        self.assertEqual(result["stages"]["queue"]["status"], "missing_evidence")

    def test_prior_scope_mismatch_does_not_supply_retired_ids(self):
        value = receipt()
        value["prior_loss"]["rank"] = 1
        stage, kind, _, result = late_recovery.audit(value)
        self.assertEqual((stage, kind), ("prior_loss", "failed_check"))
        self.assertEqual(result["stages"]["queue"]["reentered_ids"], [])
        self.assertEqual(result["stages"]["worker_loss"]["repeated_ids"], [])

    def test_independent_denominator_failure_with_partial_rows(self):
        value = receipt()
        repair(value)
        loss = value["worker_loss"]
        loss["rows"].pop()
        loss["denominator"] = 31
        stage, kind, _, result = late_recovery.audit(value)
        self.assertEqual((stage, kind), ("worker_loss", "failed_check"))
        self.assertEqual(result["stages"]["worker_loss"]["denominator_status"], "failed_check")

    def test_duplicate_wave_and_foreign_update_are_rejected(self):
        for field, replacement in (("wave", 1), ("update", 4)):
            with self.subTest(field=field):
                value = receipt()
                value["queue"]["after"][1][field] = replacement
                self.assertEqual(late_recovery.audit(value)[:2], ("queue", "failed_check"))

    def test_missing_first_wave_preserves_positive_reentry_evidence(self):
        value = receipt()
        del value["queue"]["after"][0]
        stage, kind, _, result = late_recovery.audit(value)
        self.assertEqual((stage, kind), ("queue", "failed_check"))
        self.assertEqual(result["stages"]["queue"]["reentered_ids"], ["old-a", "old-b"])
        self.assertEqual(result["stages"]["queue"]["overwrites"], [])
        self.assertTrue(result["stages"]["queue"]["gaps"])
        self.assertEqual(result["stages"]["worker_loss"]["matched_final_queue_ids"], ["old-a", "old-b"])

    def test_two_empty_applied_readbacks_remain_incomplete(self):
        value = receipt()
        repair(value)
        value["late_delivery"]["outcome"] = "apply_original_queue_writes"
        value["queue"]["after"] = [{"wave": wave, "update": 3, "origin_update": 2, "present": {}}
                                  for wave in (1, 2)]
        self.assertEqual(late_recovery.audit(value)[:2], ("queue", "missing_evidence"))

    def test_origin_update_scope_is_checked_separately(self):
        value = receipt()
        value["late_delivery"]["origin_update"] = 1
        self.assertEqual(late_recovery.audit(value)[:2], ("late_delivery", "failed_check"))

    def test_malformed_digest_and_boolean_denominator(self):
        for section, fields in (("queue", {"after": [{"wave": 1, "update": 3, "origin_update": 2,
                                                       "present": {"old-a": ""}}]}),
                                ("worker_loss", {"denominator": True})):
            with self.subTest(section=section):
                value = receipt()
                value[section].update(fields)
                with self.assertRaises(ContractError):
                    late_recovery.audit(value)

    def test_existing_cli_projection_records_verified_denominator_and_failed_loss(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            path.write_text(json.dumps(receipt()), encoding="utf-8")
            result = resumed_update_evidence(path)
        self.assertEqual(result["observed_boundary"], {"stage": "queue", "kind": "failed_check"})
        text = render_text(result)
        self.assertIn("worker_loss: failed_check", text)
        self.assertIn("loss denominator: 64 (verified)", text)
