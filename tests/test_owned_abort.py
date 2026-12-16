import json
from pathlib import Path
import unittest

from rl_fault_proxy import owned_abort
from rl_fault_proxy.contracts import ContractError


REQUEST = "a" * 64


def receipt(evidence_kind="native"):
    scope = {"run_id": "resume-run", "checkpoint_id": "checkpoint-1", "update": 2, "rank": 0}
    return {
        "schema": owned_abort.SCHEMA,
        "run_id": scope["run_id"],
        "plan": {
            "checkpoint_id": scope["checkpoint_id"],
            "checkpoint_step": 1,
            "rank": 0,
            "request_sha256": REQUEST,
            "max_tokens": 128,
            "evidence_kind": evidence_kind,
        },
        "pause": {**scope, "outcome": "failed"},
        "guard": {
            **scope,
            "closed": True,
            "new_engine_entries": 0,
            "old_delivered_tokens": 0,
            "engine_resume_entries": 0,
            "optimizer_or_publication_entries": 0,
        },
        "abort_submission": {**scope, "outcome": "submitted", "request_sha256": REQUEST, "elapsed_seconds": 0.1},
        "scheduler_terminal": {
            **scope,
            "request_sha256": REQUEST,
            "status": "FINISHED_ABORTED",
            "still_active": False,
            "old_tokens_before": 1,
            "output_tokens": 1,
            "before_retry": True,
        },
        "recovery": {
            **scope,
            "optimizer_updates": 1,
            "publications": 1,
            "first_request_step": 2,
            "first_request_tokens": 4,
            "first_request_logprobs": 4,
            "worker_loss_rows": 4,
            "worker_loss_tokens": 128,
        },
    }


class OwnedAbortTests(unittest.TestCase):
    def test_complete_receipt_preserves_declared_evidence_source(self):
        for evidence_kind in ("native", "synthetic"):
            with self.subTest(evidence_kind=evidence_kind):
                stage, kind, _, summary = owned_abort.audit(receipt(evidence_kind))
                self.assertEqual((stage, kind), (None, None))
                self.assertEqual(summary["step"], 2)
                self.assertEqual(summary["rank"], 0)
                self.assertEqual(summary["evidence_kind"], evidence_kind)
                self.assertEqual(tuple(summary["stages"]), owned_abort.STAGES)
                self.assertTrue(all(row["status"] == "verified" for row in summary["stages"].values()))
                scheduler = summary["stages"]["scheduler_terminal"]
                self.assertEqual(scheduler["scheduler_status"], "FINISHED_ABORTED")
                self.assertEqual(scheduler["output_tokens"], 1)

    def test_submission_cannot_supply_scheduler_terminal_evidence(self):
        value = receipt()
        del value["scheduler_terminal"]
        del value["recovery"]
        stage, kind, _, summary = owned_abort.audit(value)
        self.assertEqual((stage, kind), ("scheduler_terminal", "missing_evidence"))
        self.assertEqual(summary["stages"]["abort_submission"]["status"], "verified")

    def test_submission_without_digest_or_skipped_is_incomplete(self):
        for outcome in ("submitted", "skipped"):
            with self.subTest(outcome=outcome):
                value = receipt()
                value["abort_submission"]["outcome"] = outcome
                del value["abort_submission"]["request_sha256"]
                del value["scheduler_terminal"]
                del value["recovery"]
                self.assertEqual(owned_abort.audit(value)[:2], ("abort_submission", "missing_evidence"))

    def test_submission_timeout_and_error_fail_at_submission(self):
        for outcome in ("timeout", "failed"):
            with self.subTest(outcome=outcome):
                value = receipt()
                value["abort_submission"]["outcome"] = outcome
                del value["guard"]
                del value["scheduler_terminal"]
                self.assertEqual(owned_abort.audit(value)[:2], ("abort_submission", "failed_check"))

    def test_cancellation_fails_at_pause_even_with_other_failures(self):
        value = receipt()
        value["pause"]["outcome"] = "canceled"
        value["abort_submission"]["outcome"] = "timeout"
        self.assertEqual(owned_abort.audit(value)[:2], ("pause", "failed_check"))

    def test_wrong_request_digest_fails_at_observation_source(self):
        for stage in ("abort_submission", "scheduler_terminal"):
            with self.subTest(stage=stage):
                value = receipt()
                value[stage]["request_sha256"] = "b" * 64
                self.assertEqual(owned_abort.audit(value)[:2], (stage, "failed_check"))

    def test_scheduler_requires_aborted_inactive_request_below_cap_before_retry(self):
        for field, observed in (
            ("status", "FINISHED_LENGTH_CAPPED"),
            ("still_active", True),
            ("before_retry", False),
            ("old_tokens_before", 0),
            ("old_tokens_before", 2),
            ("output_tokens", 128),
        ):
            with self.subTest(field=field, observed=observed):
                value = receipt()
                value["scheduler_terminal"][field] = observed
                self.assertEqual(owned_abort.audit(value)[:2], ("scheduler_terminal", "failed_check"))

    def test_guard_leak_outweighs_missing_guard_count(self):
        value = receipt()
        del value["guard"]["old_delivered_tokens"]
        self.assertEqual(owned_abort.audit(value)[:2], ("guard", "missing_evidence"))
        value["guard"]["new_engine_entries"] = 1
        self.assertEqual(owned_abort.audit(value)[:2], ("guard", "failed_check"))

    def test_cpu_control_can_show_guard_closure_without_native_counts(self):
        value = receipt("cpu_control")
        del value["scheduler_terminal"]
        del value["recovery"]
        value["guard"] = {
            field: value["guard"][field] for field in ("run_id", "checkpoint_id", "update", "rank", "closed")
        }
        stage, kind, _, summary = owned_abort.audit(value)
        self.assertEqual((stage, kind), ("scheduler_terminal", "missing_evidence"))
        self.assertEqual(summary["evidence_kind"], "cpu_control")
        self.assertEqual(summary["stages"]["guard"]["status"], "verified")
        self.assertEqual(summary["stages"]["recovery"]["status"], "missing_evidence")

    def test_cpu_control_cannot_supply_scheduler_or_recovery_evidence(self):
        for stage in ("scheduler_terminal", "recovery"):
            with self.subTest(stage=stage):
                value = receipt("cpu_control")
                other = "recovery" if stage == "scheduler_terminal" else "scheduler_terminal"
                del value[other]
                with self.assertRaises(ContractError):
                    owned_abort.audit(value)

    def test_recovery_requires_one_update_and_publication_with_current_request_and_loss(self):
        for field, observed in (
            ("optimizer_updates", 2),
            ("publications", 0),
            ("first_request_step", 1),
            ("first_request_tokens", 0),
            ("first_request_logprobs", 3),
            ("worker_loss_rows", 0),
            ("worker_loss_tokens", 0),
        ):
            with self.subTest(field=field):
                value = receipt()
                value["recovery"][field] = observed
                self.assertEqual(owned_abort.audit(value)[:2], ("recovery", "failed_check"))

    def test_foreign_scope_is_failed_check(self):
        for field, observed in (("run_id", "other"), ("checkpoint_id", "other"), ("update", 3), ("rank", 1)):
            with self.subTest(field=field):
                value = receipt()
                value["scheduler_terminal"][field] = observed
                stage, kind, _, summary = owned_abort.audit(value)
                self.assertEqual((stage, kind), ("scheduler_terminal", "failed_check"))
                self.assertEqual(summary["stages"]["scheduler_terminal"]["scope_mismatches"], [field])

    def test_all_supplied_sections_are_shape_checked_before_stage_checks(self):
        for section, field, observed in (
            ("plan", "evidence_kind", "other"),
            ("plan", "checkpoint_step", True),
            ("guard", "closed", 1),
            ("guard", "old_delivered_tokens", -1),
            ("abort_submission", "outcome", "pending"),
            ("abort_submission", "elapsed_seconds", float("nan")),
            ("scheduler_terminal", "request_sha256", "invalid-digest"),
            ("scheduler_terminal", "status", False),
            ("scheduler_terminal", "extra_field", "unknown"),
            ("recovery", "worker_loss_rows", 2.0),
        ):
            with self.subTest(section=section, field=field):
                value = receipt()
                value["pause"]["outcome"] = "canceled"
                value[section][field] = observed
                with self.assertRaises(ContractError):
                    owned_abort.audit(value)


class EngineAbortTests(unittest.TestCase):
    @staticmethod
    def receipt():
        root = Path(__file__).resolve().parents[1]
        return json.loads((root / "examples/ascend-scheduler-abort/receipt.json").read_text(encoding="utf-8"))

    def test_recorded_ascend_engine_abort(self):
        stage, kind, _, summary = owned_abort.audit(self.receipt())
        self.assertEqual((stage, kind), (None, None))
        self.assertEqual(summary["stages"]["scheduler_terminal"]["output_tokens"], 1)
        self.assertEqual(summary["stages"]["first_after_resume"]["logprobs"], 4)

    def test_missing_engine_observations(self):
        for missing in ("abort_submission", "scheduler_terminal", "first_after_resume"):
            with self.subTest(missing=missing):
                receipt = self.receipt()
                del receipt[missing]
                stage, kind, _, _ = owned_abort.audit(receipt)
                self.assertEqual((stage, kind), (missing, "missing_evidence"))

    def test_engine_receipt_faults(self):
        for stage, mutation in (
            ("abort_submission", {"request_sha256": "b" * 64}),
            ("scheduler_terminal", {"request_sha256": "b" * 64}),
            ("scheduler_terminal", {"still_active": True}),
            ("scheduler_terminal", {"before_retry": False}),
            ("scheduler_terminal", {"output_tokens": 128}),
            ("first_after_resume", {"run_id": "foreign-run"}),
            ("first_after_resume", {"request_id": "other-request"}),
            ("first_after_resume", {"logprobs": 3}),
        ):
            with self.subTest(stage=stage, mutation=mutation):
                receipt = self.receipt()
                receipt[stage].update(mutation)
                boundary, kind, _, _ = owned_abort.audit(receipt)
                self.assertEqual((boundary, kind), (stage, "failed_check"))

    def test_engine_receipt_rejects_malformed_and_mixed_schema(self):
        with self.assertRaises(ContractError):
            owned_abort.audit([])
        malformed = self.receipt()
        malformed["scheduler_terminal"]["output_tokens"] = True
        with self.assertRaises(ContractError):
            owned_abort.audit(malformed)
        mixed = self.receipt()
        mixed["recovery"] = receipt()["recovery"]
        with self.assertRaises(ContractError):
            owned_abort.audit(mixed)
