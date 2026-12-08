import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diagnostic_evidence import diffusion_evidence, launch_evidence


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

    def diffusion_receipt(self):
        sample = {"update_id": "canary-2", "module": "fixture.proj", "shape": [4, 128],
                  "row": 0, "offset": 1, "count": 4}
        observation = dict(sample, dtype="bfloat16", sha256="a" * 64, adapter_id=7)
        return dict(sample, schema="verl-omni-diffusion-lora-a/v1", mode="diffusion-unmerged-peft-tp1",
                    request_id="fixture-request", stage_id=0, adapter_id=7,
                    actor=observation.copy(), publisher=observation.copy(), ipc_receiver_sha256="a" * 64,
                    active_worker=dict(observation, stage_id=0, request_id="fixture-request",
                                       worker_instance="fixture-worker", read_at="after_activation_before_forward"))

    def bound_diffusion_receipt(self):
        receipt = self.diffusion_receipt()
        transfer = {"transfer_id": "fixture-transfer", "stage_id": 0}
        receipt.update(transfer, schema="verl-omni-diffusion-lora-a/v2", worker_instance="fixture-worker")
        for stage in ("actor", "publisher", "active_worker"):
            receipt[stage].update(transfer)
        receipt["receiver"] = dict(receipt["publisher"], sha256=receipt.pop("ipc_receiver_sha256"),
                                   worker_instance="fixture-worker", read_at="ipc_bucket_callback")
        return receipt

    def test_diffusion_cli_replays_only_the_observed_slice(self):
        path = self.write("diffusion", self.bound_diffusion_receipt())
        stdout = subprocess.check_output(
            [sys.executable, "-B", "-m", "rl_fault_proxy.diagnostic_evidence", "diffusion", str(path)],
            text=True,
        )
        report = json.loads(stdout)
        self.assertEqual(report.keys(), launch_evidence(self.spec, self.trace()).keys())
        self.assertEqual(report["check_status"], "worker_observed")
        self.assertEqual(report["last_verified_stage"], "worker_readback")
        self.assertEqual(report["source_sha256"]["receipt"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertIsNone(report["run_id"])
        self.assertIn("one BF16 LoRA-A slice", report["next_action"]["detail"])

    def test_diffusion_legacy_hash_agreement_requires_a_new_capture_to_verify_transfer(self):
        report = diffusion_evidence(self.write("diffusion", self.diffusion_receipt()))
        self.assertEqual(report["check_status"], "sample_hashes_agree")
        self.assertEqual(report["next_action"]["kind"], "collect_stage_evidence")

    def test_diffusion_rejects_matching_hashes_from_another_transfer_or_worker(self):
        for record, field, value in (
                ("actor", "transfer_id", "old-transfer"),
                ("publisher", "stage_id", 1),
                ("receiver", "transfer_id", "old-transfer"),
                ("receiver", "worker_instance", "old-worker"),
                ("receiver", "read_at", "before_ipc"),
                ("active_worker", "worker_instance", "old-worker"),
        ):
            with self.subTest(record=record, field=field):
                receipt = self.bound_diffusion_receipt()
                receipt[record][field] = value
                with self.assertRaises(ContractError):
                    diffusion_evidence(self.write("diffusion", receipt))

    def test_diffusion_bound_receiver_has_distinct_missing_and_mismatch_results(self):
        receipt = self.bound_diffusion_receipt()
        receipt["receiver"]["sha256"] = "b" * 64
        report = diffusion_evidence(self.write("diffusion", receipt))
        self.assertEqual(report["observed_boundary"],
                         {"stage": "ipc_receiver", "kind": "failed_check", "path": "/receiver/sha256"})
        del receipt["receiver"]
        report = diffusion_evidence(self.write("diffusion", receipt))
        self.assertEqual(report["observed_boundary"]["kind"], "missing_evidence")

    def test_diffusion_localizes_each_observable_boundary(self):
        for record, field, value, stage, previous in (
                ("actor", "sha256", "b" * 64, "publisher_payload", "actor_expected"),
                (None, "ipc_receiver_sha256", "b" * 64, "ipc_receiver", "publisher_payload"),
                ("active_worker", "adapter_id", 8, "active_adapter", "ipc_receiver"),
                ("active_worker", "adapter_id", None, "active_adapter", "ipc_receiver"),
                ("active_worker", "sha256", "b" * 64, "worker_readback", "active_adapter"),
        ):
            with self.subTest(stage=stage, value=value):
                receipt = self.diffusion_receipt()
                (receipt if record is None else receipt[record])[field] = value
                report = diffusion_evidence(self.write("diffusion", receipt))
                self.assertEqual(report["check_status"], "blocked")
                self.assertEqual(report["observed_boundary"]["kind"], "failed_check")
                self.assertEqual(report["observed_boundary"]["stage"], stage)
                self.assertEqual(report["last_verified_stage"], previous)
                self.assertIsNone(report["root_cause"])

    def test_diffusion_distinguishes_incomplete_evidence_from_a_fault(self):
        for field, stage in (("ipc_receiver_sha256", "ipc_receiver"), ("active_worker", "active_adapter")):
            with self.subTest(stage=stage):
                receipt = self.diffusion_receipt()
                del receipt[field]
                report = diffusion_evidence(self.write("diffusion", receipt))
                self.assertEqual(report["check_status"], "awaiting_evidence")
                self.assertEqual(report["observed_boundary"]["stage"], stage)
                self.assertEqual(report["observed_boundary"]["kind"], "missing_evidence")

    def test_diffusion_prioritizes_the_first_observed_difference(self):
        receipt = self.diffusion_receipt()
        receipt["actor"]["sha256"] = "b" * 64
        del receipt["active_worker"]
        report = diffusion_evidence(self.write("diffusion", receipt))
        self.assertEqual(report["check_status"], "blocked")
        self.assertEqual(report["observed_boundary"]["stage"], "publisher_payload")

    def test_diffusion_rejects_unpaired_or_invalid_samples(self):
        for record, field, value in (
                ("active_worker", "request_id", "a-different-request"),
                ("active_worker", "read_at", "before_activation"),
                ("publisher", "stage_id", 0),
                ("publisher", "offset", True),
                ("actor", "shape", [4, 127]),
                ("actor", "count", 65),
                ("actor", "dtype", "float16"),
                (None, "ipc_receiver_sha256", "not-a-digest"),
        ):
            with self.subTest(record=record, field=field, value=value):
                receipt = self.diffusion_receipt()
                (receipt if record is None else receipt[record])[field] = value
                with self.assertRaises(ContractError):
                    diffusion_evidence(self.write("diffusion", receipt))

    def test_diffusion_reports_unsupported_layout(self):
        receipt = self.diffusion_receipt()
        receipt["mode"] = "diffusion-merged-peft-tp2"
        report = diffusion_evidence(self.write("diffusion", receipt))
        self.assertEqual(report["check_status"], "unsupported")
        self.assertIsNone(report["observed_boundary"])
