"""Fixed offline cohort replay and targeted contradiction checks."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import unittest

from rl_fault_proxy.cli import main
from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.grpo_loss_cohort import audit, audit_tp2_gate, audit_tp2_late_gate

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

    def test_cli_archived_tp2_cases(self):
        for case, status, code, stale, missing in (
            ("healthy", "worker_observed", 0, [], []),
            ("stale", "blocked", 10, [1], []),
            ("missing", "awaiting_evidence", 20, [], [1]),
            ("repaired", "worker_observed", 0, [], []),
        ):
            with self.subTest(case=case):
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    exit_code = main(["diagnose", "--exit-policy", "ci", "resume-update",
                                      str(CASE.with_name("tp2-admission.json")), "--case", case])
                report = json.loads(stdout.getvalue())
                admission = report["tp2_admission"]
                self.assertEqual((exit_code, report["case"], report["check_status"]), (code, case, status))
                self.assertEqual((admission["update"], admission["stale_ranks"], admission["missing_ranks"]),
                                 (1, stale, missing))
                self.assertEqual(admission["before_admission"],
                                 {"engine_requests": 0, "generated_tokens": 0, "delivered_tokens": 0})
                self.assertEqual(admission["admitted"], code == 0)
                self.assertEqual("loss_cohort" in admission, code == 0)
                if code:
                    self.assertEqual(report["observed_boundary"]["stage"], "worker_readback")
                    self.assertIn("TP rank 1", report["next_action"]["detail"])

    def test_cli_tp2_text_and_report_policy(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(["diagnose", "--format", "text", "resume-update",
                         str(CASE.with_name("tp2-admission.json")), "--case", "missing"])
        self.assertEqual(code, 0)
        self.assertIn("Ascend GRPO TP2 update 1 (missing)", stdout.getvalue())
        self.assertIn("Missing TP rank readbacks: 1", stdout.getvalue())
        self.assertIn("0 generated tokens, 0 delivered tokens", stdout.getvalue())

    def test_cli_rejects_implicit_tp2_case_and_legacy_case_option(self):
        for path, options, detail in (
            (CASE.with_name("tp2-admission.json"), [], "select --case"),
            (CASE, ["--case", "healthy"], "--case applies only"),
        ):
            with self.subTest(path=path.name):
                stderr = io.StringIO()
                with redirect_stderr(stderr):
                    code = main(["diagnose", "resume-update", str(path), *options])
                self.assertEqual(code, 2)
                self.assertIn(detail, stderr.getvalue())


class TP2LateGateTests(unittest.TestCase):
    def setUp(self):
        self.receipt = json.loads(CASE.with_name("tp2-late-admission.json").read_bytes())

    def test_native_two_healthy_updates_then_late_receipt_and_recovery(self):
        results = audit_tp2_late_gate(self.receipt)
        self.assertEqual([row["policy"] for row in results], [1, 2, 3])
        self.assertEqual([row["rejected_ranks"] for row in results], [[], [], [1]])
        self.assertEqual([row["first_request_logprobs"] for row in results], [32, 32, 32])
        self.assertEqual([row["loss_tokens"] for row in results], [128, 128, 128])
        for row in results:
            self.assertEqual((row["pre_admission_generated_tokens"], row["pre_admission_delivered_tokens"]), (0, 0))

    def test_rejects_wrong_prior_origin_or_accepted_late_receipt(self):
        for field, value in (("admitted", True), ("foreign_ranks", [])):
            with self.subTest(field=field):
                receipt = deepcopy(self.receipt)
                receipt["updates"][2]["gates"][0][field] = value
                with self.assertRaisesRegex(ContractError, "actual prior-update rank 1"):
                    audit_tp2_late_gate(receipt)
        denied = self.receipt["updates"][2]["gates"][0]
        denied["readbacks"]["1"] = self.receipt["updates"][0]["loaded"]["1"]
        with self.assertRaisesRegex(ContractError, "actual prior-update rank 1"):
            audit_tp2_late_gate(self.receipt)

    def test_requires_both_fresh_readbacks_after_rejection(self):
        for rank in ("0", "1"):
            with self.subTest(rank=rank):
                receipt = deepcopy(self.receipt)
                del receipt["updates"][2]["gates"][1]["readbacks"][rank]
                with self.assertRaisesRegex(ContractError, "fresh readback from both ranks"):
                    audit_tp2_late_gate(receipt)
        denied, fresh = self.receipt["updates"][2]["gates"]
        fresh["readbacks"]["1"] = denied["readbacks"]["1"]
        with self.assertRaisesRegex(ContractError, "fresh readback from both ranks"):
            audit_tp2_late_gate(self.receipt)

    def test_rejects_nonzero_blocked_counters_and_early_entry(self):
        for field in ("gate_boundary", "engine_entry_event"):
            with self.subTest(field=field):
                receipt = deepcopy(self.receipt)
                receipt[field] = "caller_enqueue"
                with self.assertRaisesRegex(ContractError, "native engine entry boundary"):
                    audit_tp2_late_gate(receipt)
        for key in ("engine_requests", "generated_tokens", "delivered_tokens"):
            with self.subTest(key=key):
                receipt = deepcopy(self.receipt)
                receipt["updates"][2]["gates"][0][key] = 1
                with self.assertRaisesRegex(ContractError, "generation or delivery before release"):
                    audit_tp2_late_gate(receipt)
        late = self.receipt["updates"][2]
        late["replies"][0]["enter"] = late["gates"][0]["event"]
        with self.assertRaisesRegex(ContractError, "entered before release"):
            audit_tp2_late_gate(self.receipt)

    def test_requires_original_request_current_policy_and_all_logprobs(self):
        receipt = deepcopy(self.receipt)
        late = receipt["updates"][2]
        other_request = late["replies"][1]["request"]
        for event in [late["ready"], *late["gates"]]:
            event["request"] = other_request
        with self.assertRaisesRegex(ContractError, "original request did not resume first"):
            audit_tp2_late_gate(receipt)
        for key, value in (("policy", 2), ("logprobs", 31), ("delivered_tokens", 0)):
            with self.subTest(key=key):
                receipt = deepcopy(self.receipt)
                receipt["updates"][2]["replies"][0][key] = value
                with self.assertRaisesRegex(ContractError, "policy, token or logprob evidence"):
                    audit_tp2_late_gate(receipt)

    def test_rejects_duplicate_consumption_or_wrong_denominator(self):
        receipt = deepcopy(self.receipt)
        losses = receipt["updates"][2]["actor"]["losses"]
        losses[1]["consumed"] = losses[0]["consumed"]
        with self.assertRaisesRegex(ContractError, "exactly once"):
            audit_tp2_late_gate(receipt)
        self.receipt["updates"][2]["actor"]["active_tokens"] = 96
        with self.assertRaisesRegex(ContractError, "denominator differs"):
            audit_tp2_late_gate(self.receipt)



if __name__ == "__main__":
    unittest.main()
