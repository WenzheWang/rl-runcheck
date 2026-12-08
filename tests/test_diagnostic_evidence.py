import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diagnostic_evidence import launch_evidence


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.spec = self.write("spec", {
            "run_id": "local-test", "config_sha256": "a" * 64,
            "base_policy": "old", "next_policy": "new", "ranks": 1, "group_size": 1,
            "requires_reference": False, "requires_critic": False, "max_logprob_abs_delta": 0.001,
        })
        self.events = [
            {"stage": "rank_ready", "members": [0]},
            {"stage": "base_loaded", "policy": "old", "actor_digest": "b" * 64},
        ]

    def write(self, name, value):
        path = self.directory / (name + ".json")
        path.write_text(json.dumps(value))
        return path

    def trace(self):
        return self.write("trace", {"run_id": "local-test", "config_sha256": "a" * 64,
                                    "events": self.events})

    def job(self, trace, state, **overrides):
        return self.write("job", {"run_id": "local-test", "config_sha256": "a" * 64,
                                  "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
                                  "state": state, **overrides})

    def test_cancelled_job_and_missing_observation_are_independent(self):
        trace = self.trace()
        job = self.job(trace, "cancelled")
        report = launch_evidence(self.spec, trace, job)
        self.assertEqual(report["job_state"], "cancelled")
        self.assertEqual(report["check_status"], "awaiting_evidence")
        self.assertEqual(report["last_verified_stage"], "base_loaded")
        self.assertEqual(report["observed_boundary"], {"kind": "missing_evidence", "stage": "first_sync"})
        self.assertIsNone(report["root_cause"])
        self.assertEqual(report["next_action"]["kind"], "collect_stage_evidence")
        self.assertEqual(report["source_sha256"]["trace"], hashlib.sha256(trace.read_bytes()).hexdigest())

    def test_observed_bad_sync_is_different_from_a_missing_sync(self):
        self.events.append({"stage": "first_sync", "policy": "old", "worker_digest": "c" * 64})
        report = launch_evidence(self.spec, self.trace())
        self.assertEqual(report["job_state"], "unknown")
        self.assertEqual(report["observed_boundary"], {"kind": "failed_check", "stage": "first_sync"})
        self.assertIsNone(report["root_cause"])

    def test_completed_canary_with_failed_job_prefers_existing_outputs(self):
        self.events.extend([
            {"stage": "first_sync", "policy": "old", "worker_digest": "b" * 64},
            {"stage": "rollout", "policy": "old", "trajectory_ids": ["initial"]},
            {"stage": "score", "policy": "old", "rewards": {"initial": 1},
             "max_logprob_abs_delta": 0.0},
            {"stage": "update", "source_policy": "old", "policy": "new", "loss": 1,
             "optimizer_stepped": True, "actor_digest": "c" * 64},
            {"stage": "publish", "policy": "new", "worker_digest": "c" * 64},
            {"stage": "resumed_rollout", "policy": "new", "trajectory_ids": ["next"]},
        ])
        trace = self.trace()
        report = launch_evidence(self.spec, trace, self.job(trace, "failed"))
        self.assertEqual(report["check_status"], "canary_observed")
        self.assertEqual(report["next_action"]["kind"], "inspect_existing_outputs")

    def test_other_job_cannot_supply_terminal_state(self):
        trace = self.trace()
        for mismatched in ({"run_id": "elsewhere"}, {"config_sha256": "b" * 64},
                           {"trace_sha256": "c" * 64}):
            with self.subTest(mismatched=mismatched), self.assertRaisesRegex(ContractError, "different run"):
                launch_evidence(self.spec, trace, self.job(trace, "failed", **mismatched))

    def test_worker_cli_returns_same_contract_and_yields_on_foreign_input(self):
        path = self.write("foreign", {"schema": 2, "state": "FAILED"})
        stdout = subprocess.check_output(
            [sys.executable, "-B", "-m", "rl_fault_proxy.diagnostic_evidence", "worker", str(path)],
            text=True,
        )
        report = json.loads(stdout)
        self.assertEqual(report.keys(), launch_evidence(self.spec, self.trace()).keys())
        self.assertEqual(report["check_status"], "unsupported")
        self.assertIsNone(report["observed_boundary"])
        self.assertEqual(report["next_action"]["kind"], "use_original_workflow")
