import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.launcher_update import audit


class LauncherUpdateTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bundle = self.root / "update"
        self.bundle.mkdir()
        self.sacct = self.root / "sacct.txt"
        self.sacct.write_text("JobID|State|Elapsed|AllocTRES\n42|COMPLETED|10|cpu=2,gres/gpu=1\n")
        self.plan = {"schema_version": 1, "job_id": "42", "step": 7,
                     "worker_id": "rollout-0", "update_id": "update-7",
                     "policy_version": "7", "parameter": "model.norm.weight", "requests": 2}
        self.identity = {key: self.plan[key] for key in
                         ("job_id", "update_id", "worker_id", "policy_version")}
        self.write("plan.json", self.plan)
        for stage in ("actor", "transfer", "worker"):
            self.write(f"{stage}.json", {**self.identity, "digest": "a" * 64})
        self.write("wire.json", {**self.identity, "digest": "a" * 64, "dtype": "torch.bfloat16",
                                "shape": [16], "nbytes": 32})
        for index in range(2):
            self.write(f"request-{index}.json", {**self.identity,
                       "request_id": f"r{index}", "weight_sha256": "a" * 64})
            self.write(f"trajectory-{index}.json", {"job_id": "42", "update_id": "update-7",
                       "request_id": f"r{index}", "prompt_ids": [1, 2], "response_ids": [3]})

    def write(self, name, value):
        (self.bundle / name).write_text(json.dumps(value))

    def check(self):
        return audit(self.bundle, self.sacct, "42")

    def test_healthy_bundle_and_terminal_parent(self):
        result = self.check()
        self.assertEqual(result["status"], "verified")
        self.assertIsNone(result["first_boundary"])
        self.assertEqual(result["allocation"]["device_seconds"], 10)
        self.assertEqual(result["stage_order_basis"], "collector_declared_fixed_filenames")
        self.assertEqual([(t["prompt_tokens"], t["response_tokens"]) for t in result["trajectories"]],
                         [(2, 1), (2, 1)])
        self.assertNotIn("a" * 64, str(result))

    def test_stale_request_digest_and_policy_are_request_boundary(self):
        request = json.loads((self.bundle / "request-0.json").read_text())
        request["weight_sha256"] = "b" * 64
        request["policy_version"] = "6"
        self.write("request-0.json", request)
        result = self.check()
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["first_boundary"], "requests")
        self.assertEqual(result["request_weight_mismatches"], ["r0"])
        self.assertEqual(result["weight"]["boundaries"]["requests"]["wrong_policy_or_worker"], ["r0"])

    def test_wrong_payload_rejected(self):
        trajectory = json.loads((self.bundle / "trajectory-0.json").read_text())
        trajectory["response_ids"] = [-1]
        self.write("trajectory-0.json", trajectory)
        with self.assertRaisesRegex(ContractError, "nonnegative integer list"):
            self.check()

    def test_missing_and_misbound_traces(self):
        (self.bundle / "trajectory-0.json").unlink()
        result = self.check()
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["first_boundary"], "trajectories")
        self.assertEqual(result["missing"], ["trajectory-0.json"])
        self.write("trajectory-0.json", {"job_id": "42", "update_id": "update-7",
                   "request_id": "r1", "prompt_ids": [1], "response_ids": [2]})
        with self.assertRaisesRegex(ContractError, "does not match request-0"):
            self.check()

    def test_wrong_allocation_and_nonterminal_distinct(self):
        self.sacct.write_text("JobID|State|Elapsed|AllocTRES\n43|COMPLETED|10|cpu=2,gres/gpu=1\n")
        result = self.check()
        self.assertEqual(result["first_boundary"], "allocation")
        self.assertEqual(result["allocation"]["status"], "unverified")
        self.sacct.write_text("JobID|State|Elapsed|AllocTRES\n42|RUNNING|10|cpu=2,gres/gpu=1\n")
        result = self.check()
        self.assertEqual(result["allocation"]["status"], "nonterminal")
        self.assertEqual(result["status"], "unverified")
        self.sacct.write_text("JobIDRaw|State|ElapsedRaw|AllocTRES\n42|COMPLETED|10|cpu=2\n")
        self.assertEqual(self.check()["allocation"]["status"], "unverified")
        self.sacct.write_text("JobIDRaw|State|ElapsedRaw|AllocTRES\n42|COMPLETED|10|cpu=2,gres/gpu=1\n")
        self.assertEqual(self.check()["status"], "verified")

    def test_transfer_failure_takes_precedence_over_missing_trajectory(self):
        self.write("transfer.json", {**self.identity, "digest": "b" * 64})
        (self.bundle / "trajectory-0.json").unlink()
        result = self.check()
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["first_boundary"], "transfer")

    def test_native_wire_and_earliest_request_coverage(self):
        self.write("request-coverage-error.json",
                   {**self.identity, "reason": "first_scheduled_request_not_bound_to_update"})
        self.assertEqual(self.check()["status"], "incomplete")
        self.assertEqual(self.check()["first_boundary"], "requests")
        (self.bundle / "request-coverage-error.json").unlink()
        self.write("wire.json", {**self.identity, "digest": "b" * 64, "dtype": "torch.bfloat16",
                                "shape": [16], "nbytes": 32})
        self.assertEqual(self.check()["first_boundary"], "transfer")

    def test_extra_numbered_file_and_symlink_rejected(self):
        self.write("request-2.json", {"unexpected": True})
        with self.assertRaisesRegex(ContractError, "unexpected numbered"):
            self.check()
        (self.bundle / "request-2.json").unlink()
        (self.bundle / "actor.json").unlink()
        (self.bundle / "actor.json").symlink_to(self.root / "foreign.json")
        with self.assertRaisesRegex(ContractError, "symlink"):
            self.check()
