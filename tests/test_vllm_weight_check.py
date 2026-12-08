import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_fault_proxy.cli import main
from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.vllm_weight_check import audit


class WeightUpdateAudit(unittest.TestCase):
    def setUp(self):
        rank = "dp0:pp0:pcp0:tp0"
        self.key = f"{rank}:model.norm.weight"
        identity = {"update_id": "update-2", "worker_id": "rollout-0", "policy_version": "2"}
        self.spec = {"schema_version": 1, **identity, "rank": rank,
                     "parameters": ["model.norm.weight"], "first_requests": ["a", "b"]}
        self.evidence = {
            "schema_version": 1,
            "actor": {**identity, "sequence": 1, "checksums": {self.key: "a" * 64}},
            "transfer": {**identity, "sequence": 2, "checksums": {self.key: "a" * 64}},
            "worker": {**identity, "sequence": 3, "response": {"checksums": {self.key: "a" * 64,
                                                                            f"{rank}:other": "e" * 64}}},
            "requests": [{**identity, "sequence": index, "request_id": name}
                         for index, name in enumerate(("a", "b"), 4)],
        }

    def test_success_preserves_sampled_scope(self):
        result = audit(self.spec, self.evidence)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["checked_parameters"], 1)
        self.assertEqual(result["additional_worker_parameters"], 1)

    def test_first_boundary_locates_wrong_transfer_then_stale_worker(self):
        self.evidence["transfer"]["checksums"][self.key] = "b" * 64
        self.assertEqual(audit(self.spec, self.evidence)["first_boundary"], "transfer")
        self.evidence["transfer"]["checksums"][self.key] = "a" * 64
        self.evidence["worker"]["response"]["checksums"][self.key] = "b" * 64
        self.assertEqual(audit(self.spec, self.evidence)["first_boundary"], "worker")

    def test_valid_weight_digests_do_not_validate_stale_request_versions(self):
        self.evidence["requests"][0]["policy_version"] = "1"
        result = audit(self.spec, self.evidence)
        self.assertEqual(result["first_boundary"], "requests")
        self.assertEqual(result["boundaries"]["requests"]["wrong_policy_or_worker"], ["a"])

    def test_missing_checksums_and_reordered_or_partial_requests_fail_closed(self):
        self.evidence["worker"]["response"]["checksums"].pop(self.key)
        result = audit(self.spec, self.evidence)
        self.assertEqual(result["boundaries"]["worker"]["missing"], [self.key])
        self.evidence["worker"]["response"]["checksums"][self.key] = "a" * 64
        self.evidence["requests"].reverse()
        self.assertEqual(audit(self.spec, self.evidence)["first_boundary"], "requests")
        self.evidence["requests"].pop()
        self.assertEqual(audit(self.spec, self.evidence)["first_boundary"], "requests")

    def test_execution_order_can_differ_from_enqueue_order(self):
        self.spec["first_requests"].reverse()
        self.assertEqual(audit(self.spec, self.evidence)["status"], "verified")

    def test_wrong_rank_is_never_silently_merged(self):
        self.evidence["worker"]["response"]["checksums"][self.key.replace("dp0", "dp1")] = "a" * 64
        with self.assertRaisesRegex(ContractError, "under rank"):
            audit(self.spec, self.evidence)

    def test_cli_uses_nonzero_exit_for_unverified_policy_version(self):
        with TemporaryDirectory() as path:
            spec, evidence = Path(path, "spec.json"), Path(path, "evidence.json")
            self.evidence["requests"][0]["policy_version"] = "1"
            spec.write_text(json.dumps(self.spec))
            evidence.write_text(json.dumps(self.evidence))
            self.assertEqual(main(["check-vllm-weight-update", str(spec), str(evidence)]), 1)
