import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_fault_proxy import async_recovery
from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diagnostic_evidence import render_text, resumed_update_evidence

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/a800-resume-update/async-synthetic.json"


def load_example():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


class AsyncRecoveryTests(unittest.TestCase):
    def test_normal_admission_write_and_consumption(self):
        stage, kind, _, summary = async_recovery.audit(load_example())
        self.assertEqual((stage, kind), (None, None))
        self.assertEqual(summary["stages"]["worker_loss"]["active_tokens"], 128)

    def test_duplicate_admission_and_write_leave_worker_result_visible(self):
        receipt = load_example()
        for section in ("rollout_admission", "trajectory_write"):
            rows = receipt[section]["rows"]
            rows.extend(dict(row, event_id=f"repeated-{row['event_id']}") for row in list(rows))
        stage, kind, _, summary = async_recovery.audit(receipt)
        self.assertEqual((stage, kind), ("rollout_admission", "failed_check"))
        stages = summary["stages"]
        self.assertEqual(stages["rollout_admission"]["duplicate_ids"], {"p1": 2, "p2": 2})
        self.assertEqual(stages["trajectory_write"]["observations"], 8)
        self.assertEqual(stages["worker_loss"]["status"], "verified")
        self.assertEqual(stages["worker_loss"]["observations"], 4)

    def test_duplicate_consumption_is_seen_at_the_same_denominator(self):
        receipt = load_example()
        receipt["worker_loss"]["rows"][1]["trajectory_id"] = "t1"
        stage, kind, _, summary = async_recovery.audit(receipt)
        self.assertEqual((stage, kind), ("worker_loss", "failed_check"))
        self.assertEqual(summary["stages"]["worker_loss"]["missing_ids"], ["t2"])

    def test_known_failure_remains_visible_when_an_earlier_stage_is_absent(self):
        receipt = load_example()
        del receipt["rollout_admission"]
        receipt["worker_loss"]["denominator"] = 127
        stage, kind, _, summary = async_recovery.audit(receipt)
        self.assertEqual((stage, kind), ("worker_loss", "failed_check"))
        self.assertEqual(summary["stages"]["rollout_admission"]["status"], "missing_evidence")

    def test_missing_loss_rows_or_denominator_cannot_pass(self):
        for omitted in ("section", "row", "denominator"):
            with self.subTest(omitted=omitted):
                receipt = load_example()
                if omitted == "section":
                    del receipt["worker_loss"]
                elif omitted == "row":
                    receipt["worker_loss"]["rows"].pop()
                else:
                    del receipt["worker_loss"]["denominator"]
                self.assertEqual(async_recovery.audit(receipt)[:2], ("worker_loss", "missing_evidence"))

    def test_partial_loss_rows_can_prove_a_bad_denominator(self):
        receipt = load_example()
        receipt["worker_loss"]["rows"].pop()
        receipt["worker_loss"]["denominator"] = 95
        self.assertEqual(async_recovery.audit(receipt)[:2], ("worker_loss", "failed_check"))

    def test_isolated_scope_is_enforced(self):
        for field, value in (("run_id", "foreign"), ("checkpoint_id", "older"), ("update", 3), ("rank", 1)):
            with self.subTest(field=field):
                receipt = load_example()
                receipt["trajectory_write"][field] = value
                stage, kind, _, summary = async_recovery.audit(receipt)
                self.assertEqual((stage, kind), ("trajectory_write", "failed_check"))
                self.assertIsNone(summary["stages"]["trajectory_write"]["observations"])

    def test_duplicate_receipt_record_is_malformed(self):
        receipt = load_example()
        rows = receipt["rollout_admission"]["rows"]
        rows.append(dict(rows[0]))
        with self.assertRaisesRegex(ContractError, "duplicate event ID"):
            async_recovery.audit(receipt)

    def test_unexpected_trajectory_cannot_fill_a_planned_slot(self):
        receipt = load_example()
        receipt["trajectory_write"]["rows"][1]["trajectory_id"] = "foreign"
        stage, kind, _, summary = async_recovery.audit(receipt)
        self.assertEqual((stage, kind), ("trajectory_write", "failed_check"))
        self.assertEqual(summary["stages"]["trajectory_write"]["unexpected_ids"], ["foreign"])

    def test_invalid_boolean_token_count(self):
        receipt = load_example()
        receipt["worker_loss"]["rows"][0]["active_tokens"] = True
        with self.assertRaises(ContractError):
            async_recovery.audit(receipt)

    def test_diagnostic_projection_and_text_preserve_all_three_outcomes(self):
        receipt = load_example()
        rows = receipt["rollout_admission"]["rows"]
        rows.append(dict(rows[0], event_id="repeat-p1"))
        with TemporaryDirectory() as work:
            path = Path(work) / "receipt.json"
            path.write_text(json.dumps(receipt), encoding="utf-8")
            result = resumed_update_evidence(path)
        self.assertEqual(result["observed_boundary"], {"stage": "rollout_admission", "kind": "failed_check"})
        self.assertEqual(result["last_verified_stage"], None)
        report = render_text(result)
        self.assertIn("Duplicate p1: 2 occurrences", report)
        self.assertIn("worker_loss: verified (4 observations)", report)
