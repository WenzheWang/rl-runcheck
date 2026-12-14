import argparse
import json
from pathlib import Path
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diagnostic_evidence import add_arguments, diagnose
from rl_fault_proxy.receiver_admission import CASES, inspect


RECEIPT = Path(__file__).resolve().parents[1] / "examples/rollout-receiver/receipt.json"


class ReceiverAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.receipt = json.loads(RECEIPT.read_text(encoding="utf-8"))

    def test_all_cases_through_the_diagnostic_entry(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser)
        for case in CASES:
            with self.subTest(case=case):
                args = parser.parse_args(["receiver-admission", str(RECEIPT), "--case", case])
                expected = (
                    "worker_observed" if case in ("healthy", "repaired")
                    else "awaiting_evidence" if case == "missing_readback"
                    else "blocked"
                )
                report = diagnose(args)
                self.assertEqual(report["check_status"], expected)
                self.assertEqual(report["case"], case)
                self.assertEqual(len(report["source_sha256"]["receipt"]), 64)

    def test_leak_is_a_failed_check_even_if_rejection_was_reported(self):
        row = self.receipt["negative"]["missing_readback"]
        row["after"]["enqueue_attempts"] += 1
        del row["after"]["tokens"]
        del row["after"]["labels"]
        del row["rejection"]
        self.assertEqual(inspect(self.receipt, "missing_readback")[:2],
                         ("failed_check", "native_generation"))

    def test_missing_counter_is_not_zero(self):
        del self.receipt["negative"]["old_after_commit"]["after"]["tokens"]
        self.assertEqual(inspect(self.receipt, "old_after_commit")[:2], ("missing_evidence", "receipt"))

    def test_counter_from_another_series_is_invalid(self):
        self.receipt["negative"]["old_after_commit"]["after"]["labels"]["engine"] = "1"
        with self.assertRaisesRegex(ContractError, "counter identity"):
            inspect(self.receipt, "old_after_commit")

    def test_lease_worker_and_digest_bind_the_repaired_request(self):
        self.receipt["leases"]["1"]["worker"] = self.receipt["leases"]["0"]["worker"]
        self.assertEqual(inspect(self.receipt, "repaired")[:2],
                         ("failed_check", "receiver_admission"))

    def test_repaired_outputs_must_match_tokenwise(self):
        self.receipt["positive"]["1"]["request"]["logprobs"][7] -= 0.01
        self.assertEqual(inspect(self.receipt, "repaired")[:2], ("failed_check", "token_logprob"))

    def test_swapped_negative_records_are_rejected(self):
        negative = self.receipt["negative"]
        negative["missing_readback"] = negative["new_during_resume"]
        with self.assertRaisesRegex(ContractError, "different case or replica"):
            inspect(self.receipt, "missing_readback")

    def test_swapped_positive_records_are_rejected(self):
        self.receipt["positive"] = self.receipt["baseline"]
        with self.assertRaisesRegex(ContractError, "different case or replica"):
            inspect(self.receipt, "repaired")

    def test_unchanged_digest_is_not_a_repair_control(self):
        self.receipt["publisher"]["old"] = self.receipt["publisher"]["fresh"]
        with self.assertRaisesRegex(ContractError, "distinct publisher digest"):
            inspect(self.receipt, "repaired")

    def test_incompatible_probe_version_is_invalid(self):
        self.receipt["vllm"] = "0.32.0"
        with self.assertRaisesRegex(ContractError, "vLLM 0.33.0"):
            inspect(self.receipt, "repaired")

    def test_repaired_requires_receiver_identity_from_its_starting_control(self):
        self.receipt["baseline"]["0"] = self.receipt["baseline"]["1"]
        with self.assertRaisesRegex(ContractError, "different case or replica"):
            inspect(self.receipt, "repaired")
