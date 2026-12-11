import json
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.cli import main
from rl_fault_proxy.diagnostic_evidence import adapter_stream_evidence


class AdapterStreamTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "stream.json"
        self.receipt = {
            "schema": "rollout-adapter-stream/v1", "run_id": "run", "request_id": "request",
            "worker_rank": 0, "adapter_id": 8, "scope": "rank0-lora-A",
            "prompt_token_count": 2, "initial_artifact_sha256": "a" * 64,
            "expected_versions": ["A", "A", "B"],
            "version_weights": {"A": "b" * 64, "B": "c" * 64},
            "tokens": [],
        }
        for index, digest in enumerate(("b", "b", "c")):
            self.receipt["tokens"].append({
                "index": index, "run_id": "run", "request_id": "request", "worker_rank": 0,
                "positions": [0, 1] if index == 0 else [index + 1],
                "slot_indices": [0, 0] if index == 0 else [0],
                "slot_adapter_ids": [8], "scheduled_adapter_id": 8,
                "scheduled_artifact_sha256": "a" * 64, "weight_slot": 0,
                "weights_sha256": digest * 64, "token_id": index,
                "logprob": -0.5,
            })

    def diagnose(self, receipt=None):
        self.path.write_text(json.dumps(self.receipt if receipt is None else receipt))
        return adapter_stream_evidence(self.path)

    def test_healthy_mixed_version_stream(self):
        report = self.diagnose()
        self.assertEqual(report["check_status"], "worker_observed")
        self.assertEqual(report["adapter"], "request_adapter_stream")
        self.assertEqual(report["checked_tokens"], 3)
        self.assertEqual(report["expected_token_count"], 3)
        self.assertIsNone(report["first_unverified_token"])
        self.assertEqual([row["phase"] for row in report["token_results"]],
                         ["prefill", "decode", "decode"])
        self.assertEqual([row["observed_version"] for row in report["token_results"]],
                         ["A", "A", "B"])
        self.assertEqual([row["weights_sha256"] for row in report["token_results"]],
                         ["b" * 64, "b" * 64, "c" * 64])
        self.assertEqual(report["source_sha256"].keys(), {"receipt", "spec"})
        self.assertEqual(report["scope"], "rank0-lora-A")

    def test_cli_ci_exit_policy_and_json_report(self):
        self.path.write_text(json.dumps(self.receipt))
        output = StringIO()
        with redirect_stdout(output):
            code = main(["diagnose", "--exit-policy", "ci", "request-adapter-stream", str(self.path)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.getvalue())["source_sha256"].keys(), {"receipt", "spec"})
        self.receipt["tokens"][2]["weights_sha256"] = "b" * 64
        self.path.write_text(json.dumps(self.receipt))
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["diagnose", "--exit-policy", "ci", "request-adapter-stream", str(self.path)]), 10)
        del self.receipt["tokens"][2]["weights_sha256"]
        self.path.write_text(json.dumps(self.receipt))
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["diagnose", "--exit-policy", "ci", "request-adapter-stream", str(self.path)]), 20)

    def test_stale_weight_after_boundary_with_same_id_and_descriptor(self):
        self.receipt["tokens"][2]["weights_sha256"] = "b" * 64
        report = self.diagnose()
        self.assertEqual(report["check_status"], "blocked")
        self.assertEqual(report["observed_boundary"],
                         {"stage": "worker_adapter_weights", "kind": "failed_check"})
        self.assertEqual(report["first_unverified_token"], 2)
        self.assertEqual(report["token_results"][2]["observed_version"], "A")
        self.assertEqual(report["token_results"][2]["expected_version"], "B")
        self.assertEqual(report["token_results"][2]["stage_checks"]["request_artifact"], "verified")
        self.assertEqual(report["token_results"][2]["stage_checks"]["worker_adapter"], "verified")

    def test_missing_readback_and_partial_prefix(self):
        del self.receipt["tokens"][1]["weights_sha256"]
        report = self.diagnose()
        self.assertEqual(report["check_status"], "awaiting_evidence")
        self.assertEqual(report["first_unverified_token"], 1)
        self.assertEqual(report["observed_boundary"],
                         {"stage": "worker_adapter_weights", "kind": "missing_evidence"})
        self.receipt["tokens"] = self.receipt["tokens"][:1]
        report = self.diagnose()
        self.assertEqual(report["checked_tokens"], 1)
        self.assertEqual(report["observed_boundary"],
                         {"stage": "token_coverage", "kind": "missing_evidence"})
        self.assertEqual(len(report["token_results"]), 3)

    def test_request_and_artifact_boundaries(self):
        self.receipt["tokens"][0]["scheduled_adapter_id"] = 9
        self.receipt["tokens"][0]["scheduled_artifact_sha256"] = "d" * 64
        report = self.diagnose()
        self.assertEqual(report["observed_boundary"]["stage"], "request_adapter")
        self.assertEqual(report["token_results"][0]["stage_checks"]["request_artifact"], "failed_check")
        self.receipt["tokens"][0]["scheduled_adapter_id"] = 8
        self.assertEqual(self.diagnose()["observed_boundary"]["stage"], "request_artifact")

    def test_worker_adapter_and_wrong_weight_slot(self):
        self.receipt["tokens"][1]["slot_adapter_ids"] = [9, 8]
        self.receipt["tokens"][1]["slot_indices"] = [0]
        self.assertEqual(self.diagnose()["observed_boundary"]["stage"], "worker_adapter")
        self.receipt["tokens"][1]["slot_indices"] = [1]
        self.assertEqual(self.diagnose()["observed_boundary"]["stage"], "worker_adapter_weights")

    def test_foreign_and_malformed_later_rows_rejected_after_early_mismatch(self):
        mutations = (
            ("request_id", "foreign"), ("worker_rank", True), ("positions", [2]),
            ("weights_sha256", "C" * 64), ("logprob", float("nan")),
            ("token_id", True), ("weight_slot", True),
            ("slot_adapter_ids", [8, 8]), ("slot_indices", [True]),
        )
        for field, value in mutations:
            with self.subTest(field=field):
                receipt = deepcopy(self.receipt)
                receipt["tokens"][0]["scheduled_adapter_id"] = 9
                receipt["tokens"][2][field] = value
                with self.assertRaises(ContractError):
                    self.diagnose(receipt)

    def test_reject_gaps_duplicate_digests_unknown_versions_and_bool_fields(self):
        for change in (lambda r: r["tokens"][1].update(index=2),
                       lambda r: r["version_weights"].update(B="b" * 64),
                       lambda r: r["expected_versions"].__setitem__(2, "C"),
                       lambda r: r.update(adapter_id=True),
                       lambda r: r.update(initial_artifact_sha256="A" * 64)):
            receipt = deepcopy(self.receipt)
            change(receipt)
            with self.assertRaises(ContractError):
                self.diagnose(receipt)
