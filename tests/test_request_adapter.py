import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diagnostic_evidence import request_adapter_evidence


class RequestAdapterTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "receipt.json"
        identity = {"run_id": "run", "update_id": "update", "request_id": "1", "worker_rank": 0}
        self.receipt = {
            "schema": "rollout-request-adapter/v1", **identity, "expected_adapter_id": 8,
            "prefill_token_count": 2,
            "registration": {**identity, "adapter_ids": [8]},
            "request": {**identity, "adapter_id": 8},
            "execution": {**identity, "source": "vllm_v2_punica_gpu_slots",
                          "positions": [0, 1], "slot_indices": [0, 0], "slot_adapter_ids": [8]},
        }

    def diagnose(self, receipt=None):
        self.path.write_text(json.dumps(self.receipt if receipt is None else receipt))
        return request_adapter_evidence(self.path)

    def v2(self):
        receipt = deepcopy(self.receipt)
        receipt["schema"] = "rollout-request-adapter/v2"
        receipt["adapter_binding"] = {
            "version": "policy-4", "artifact_sha256": "a" * 64,
            "weights_sha256": "b" * 64, "scope": "engine-vllm-rank0-lora-A",
        }
        identity = {key: receipt[key] for key in ("run_id", "update_id", "request_id", "worker_rank")}
        receipt["request_artifact"] = {**identity, "sha256": "a" * 64}
        receipt["execution_weights"] = {
            **identity, "slot": 0, "scope": "engine-vllm-rank0-lora-A", "sha256": "b" * 64,
        }
        return receipt

    def test_v2_healthy_and_repaired_same_numeric_id(self):
        receipt = self.v2()
        result = self.diagnose(receipt)
        self.assertEqual(result["check_status"], "worker_observed")
        self.assertEqual(result["verified_adapter_version"], "policy-4")
        self.assertEqual(result["adapter_binding"], receipt["adapter_binding"])
        self.assertEqual(result["observations"]["request_artifact_sha256"], "a" * 64)
        self.assertEqual(result["observations"]["worker_weights_sha256"], "b" * 64)
        receipt["execution_weights"]["sha256"] = "c" * 64
        stale = self.diagnose(receipt)
        self.assertEqual(stale["observed_boundary"],
                         {"stage": "worker_adapter_weights", "kind": "failed_check"})
        self.assertEqual(stale["last_verified_stage"], "worker_adapter")
        self.assertNotIn("verified_adapter_version", stale)
        receipt["execution_weights"]["sha256"] = "b" * 64
        self.assertEqual(self.diagnose(receipt)["check_status"], "worker_observed")

    def test_v2_scheduled_artifact_precedes_worker_mismatch(self):
        receipt = self.v2()
        receipt["request_artifact"]["sha256"] = "c" * 64
        receipt["execution_weights"]["sha256"] = "d" * 64
        result = self.diagnose(receipt)
        self.assertEqual(result["observed_boundary"],
                         {"stage": "request_artifact", "kind": "failed_check"})
        self.assertEqual(result["stage_checks"]["worker_adapter_weights"], "failed_check")
        self.assertNotIn("verified_adapter_version", result)

    def test_v2_missing_weights_is_incomplete(self):
        receipt = self.v2()
        del receipt["execution_weights"]
        result = self.diagnose(receipt)
        self.assertEqual(result["check_status"], "awaiting_evidence")
        self.assertEqual(result["observed_boundary"],
                         {"stage": "worker_adapter_weights", "kind": "missing_evidence"})
        self.assertNotIn("verified_adapter_version", result)

    def test_v2_missing_artifact_precedes_complete_worker_evidence(self):
        receipt = self.v2()
        del receipt["request_artifact"]
        result = self.diagnose(receipt)
        self.assertEqual(result["observed_boundary"],
                         {"stage": "request_artifact", "kind": "missing_evidence"})
        self.assertEqual(result["stage_checks"]["worker_adapter_weights"], "verified")
        self.assertNotIn("verified_adapter_version", result)

    def test_v2_wrong_slot_and_scope_fail_with_unchanged_id(self):
        for field, value in (("slot", 1), ("scope", "other-engine-scope")):
            with self.subTest(field=field):
                receipt = self.v2()
                receipt["execution_weights"][field] = value
                result = self.diagnose(receipt)
                self.assertEqual(result["observed_boundary"],
                                 {"stage": "worker_adapter_weights", "kind": "failed_check"})
                self.assertEqual(result["stage_checks"]["worker_adapter"], "verified")

    def test_v2_rejects_foreign_or_malformed_evidence_even_after_earlier_mismatch(self):
        for section, field, value in (
            ("request_artifact", "request_id", "other"),
            ("execution_weights", "worker_rank", True),
            ("execution_weights", "sha256", "B" * 64),
            ("execution_weights", "slot", True),
            ("adapter_binding", "weights_sha256", "short"),
            ("adapter_binding", "scope", " "),
        ):
            with self.subTest(section=section, field=field):
                receipt = self.v2()
                receipt["request_artifact"]["sha256"] = "c" * 64
                receipt[section][field] = value
                with self.assertRaises(ContractError):
                    self.diagnose(receipt)
        receipt = self.v2()
        receipt["expected_adapter_id"] = None
        with self.assertRaises(ContractError):
            self.diagnose(receipt)
        receipt = self.v2()
        del receipt["adapter_binding"]
        with self.assertRaises(ContractError):
            self.diagnose(receipt)
        receipt = self.v2()
        receipt["execution_weights"]["sample_bytes"] = "private"
        with self.assertRaises(ContractError):
            self.diagnose(receipt)

    def test_registration_does_not_imply_request_selection(self):
        self.assertEqual(self.diagnose()["check_status"], "worker_observed")
        self.receipt["request"]["adapter_id"] = None
        self.receipt["execution"]["slot_indices"] = [-1, -1]
        result = self.diagnose()
        self.assertEqual(result["observed_boundary"], {"stage": "request_adapter", "kind": "failed_check"})
        self.assertEqual(result["stage_checks"],
                         {"adapter_registration": "verified", "request_adapter": "failed_check",
                          "worker_adapter": "failed_check"})
        self.assertEqual(result["observations"]["worker_prefill_adapter_ids"], [None])

    def test_correct_request_can_use_wrong_worker_slot(self):
        self.receipt["execution"]["slot_indices"] = [0, -1]
        result = self.diagnose()
        self.assertEqual(result["observed_boundary"], {"stage": "worker_adapter", "kind": "failed_check"})
        self.assertEqual(result["last_verified_stage"], "request_adapter")

    def test_missing_native_capture_is_not_success(self):
        del self.receipt["execution"]
        result = self.diagnose()
        self.assertEqual(result["check_status"], "awaiting_evidence")
        self.assertEqual(result["observed_boundary"], {"stage": "worker_adapter", "kind": "missing_evidence"})

    def test_optional_base_policy_and_registration_failure(self):
        corrupt = deepcopy(self.receipt)
        corrupt["registration"]["adapter_ids"] = []
        self.assertEqual(self.diagnose(corrupt)["observed_boundary"]["stage"], "adapter_registration")
        self.receipt["expected_adapter_id"] = None
        self.receipt["request"]["adapter_id"] = None
        self.receipt["execution"]["slot_indices"] = [-1, -1]
        self.assertEqual(self.diagnose()["check_status"], "worker_observed")

    def test_reject_invalid_identity_or_evidence(self):
        for section, field, value in (
            ("execution", "request_id", "2"),
            ("request", "update_id", "different-update"),
            ("registration", "worker_rank", True),
            ("execution", "positions", [0, 0]),
            ("execution", "slot_indices", [0]),
            ("execution", "slot_indices", [0, 1]),
            ("execution", "slot_adapter_ids", [None]),
            ("execution", "slot_adapter_ids", [8, 8]),
            ("execution", "source", "client"),
            ("request", "adapter_id", True),
        ):
            with self.subTest(section=section, field=field):
                receipt = deepcopy(self.receipt)
                receipt[section][field] = value
                with self.assertRaises(ContractError):
                    self.diagnose(receipt)
