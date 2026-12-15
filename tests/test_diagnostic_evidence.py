import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diagnostic_evidence import (bf16_reload_evidence, capture_evidence, diffusion_evidence,
                                                launch_evidence, launcher_evidence,
                                                vllm_weight_update_evidence,
                                                vllm_weight_update_group_evidence)
from rl_fault_proxy.launcher_inspection import inspect_capture


class BF16ReloadEvidenceTests(unittest.TestCase):
    receipt = Path(__file__).resolve().parents[1] / "examples/bf16-rollout-reload/public-receipt.json"

    def changed_receipt(self, change):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        receipt = json.loads(self.receipt.read_bytes())
        change(receipt["records"][1])
        path = Path(directory.name) / "receipt.json"
        path.write_text(json.dumps(receipt), encoding="utf-8")
        return path

    def test_verdict_uses_payload_instead_of_case_label(self):
        def align(row):
            row["sent_sha256"] = row["actor_sha256"]
            for key in ("after", "after_forward"):
                row[key]["sha256"] = row["actor_sha256"]

        report = bf16_reload_evidence(self.changed_receipt(align), "fault")
        self.assertEqual(report["check_status"], "worker_observed")
        self.assertEqual(report["evidence_mode"], "archived_receipt")
        self.assertEqual(report["score_check_scope"], "fixed_token_presence_and_finiteness")

    def test_missing_scores_report_the_token_boundary(self):
        def remove_scores(row):
            row["sent_sha256"] = row["actor_sha256"]
            for key in ("after", "after_forward"):
                row[key]["sha256"] = row["actor_sha256"]
            del row["logprob"]["rollout"]

        report = bf16_reload_evidence(self.changed_receipt(remove_scores), "fault")
        self.assertEqual(report["check_status"], "awaiting_evidence")
        self.assertEqual(report["observed_boundary"], {"stage": "token_logprob", "kind": "missing_evidence"})

    def test_bad_present_readback_is_rejected(self):
        bad = self.changed_receipt(lambda row: row["after"].update(worker_pid=row["before"]["worker_pid"] + 1))
        with self.assertRaisesRegex(ContractError, "different workers"):
            bf16_reload_evidence(bad, "fault")

    def test_optional_exit_policy_and_missing_publication(self):
        missing = self.changed_receipt(lambda row: row.pop("sent_sha256"))
        for receipt, options, outcome in (
            (self.receipt, (), (0, "blocked", "failed_check")),
            (self.receipt, ("--exit-policy", "ci"), (10, "blocked", "failed_check")),
            (missing, (), (0, "awaiting_evidence", "missing_evidence")),
            (missing, ("--exit-policy", "ci"), (20, "awaiting_evidence", "missing_evidence")),
        ):
            with self.subTest(options=options, outcome=outcome):
                process = subprocess.run(
                    [sys.executable, "-m", "rl_fault_proxy", "diagnose", *options,
                     "bf16-reload", str(receipt), "--case", "fault"], capture_output=True, text=True,
                )
                self.assertEqual(process.returncode, outcome[0], process.stderr)
                report = json.loads(process.stdout)
                self.assertEqual(report["check_status"], outcome[1])
                self.assertEqual(report["observed_boundary"], {"stage": "publication", "kind": outcome[2]})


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

    def test_runcheck_alias_and_diagnose_match_existing_json_entry(self):
        project = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
        self.assertIn('rl-runcheck = "rl_fault_proxy.cli:main"', project)
        self.assertIn('rl-fault-proxy = "rl_fault_proxy.cli:main"', project)
        trace = self.trace()
        existing = subprocess.run([sys.executable, "-B", "-m", "rl_fault_proxy.diagnostic_evidence",
                                   "launch", str(self.spec), str(trace)], capture_output=True, text=True)
        nested = subprocess.run([sys.executable, "-B", "-m", "rl_fault_proxy", "diagnose",
                                 "launch", str(self.spec), str(trace)], capture_output=True, text=True)
        self.assertEqual((existing.returncode, nested.returncode), (0, 0))
        self.assertEqual(nested.stdout, existing.stdout)
        self.assertEqual(nested.stderr, existing.stderr)

    def test_diagnose_text_and_parse_failure(self):
        trace = self.trace()
        command = [sys.executable, "-B", "-m", "rl_fault_proxy", "diagnose"]
        text = subprocess.run(command + ["--format", "text", "launch", str(self.spec), str(trace)],
                              capture_output=True, text=True)
        self.assertEqual(text.returncode, 0, text.stderr)
        self.assertIn("Status: awaiting_evidence", text.stdout)
        self.assertIn("Last verified stage: base_loaded", text.stdout)
        self.assertIn("Boundary: first_sync (missing_evidence)", text.stdout)
        self.assertIn("Next action: collect_stage_evidence", text.stdout)
        for bad in (command + ["unknown"], command + ["--format", "text", "launch"],
                    command + ["launch", str(self.spec), str(self.directory / "absent.json")]):
            with self.subTest(command=bad):
                result = subprocess.run(bad, capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")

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


class LauncherEvidenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.capture = Path(directory.name)

    def write_update(self, step, *, expected_digest="a", worker_digest="a"):
        update = self.capture / f"update-{step:08d}"
        update.mkdir()
        identity = {"job_id": "42", "worker_id": "rollout-0", "update_id": f"update-{step}",
                    "policy_version": str(step)}
        request_id = f"private-request-for-step-{step}"
        rows = {
            "plan": dict(identity, schema_version=1, step=step, parameter="model.norm.weight", requests=1),
            "actor": dict(identity, digest=expected_digest * 64),
            "wire": dict(identity, digest=expected_digest * 64, dtype="torch.bfloat16", shape=[16], nbytes=32),
            "transfer": dict(identity, digest=expected_digest * 64),
            "worker": dict(identity, digest=worker_digest * 64),
            "request-0": dict(identity, request_id=request_id, weight_sha256=worker_digest * 64),
            "trajectory-0": {"job_id": "42", "update_id": identity["update_id"], "request_id": request_id,
                             "prompt_ids": [1, 2], "response_ids": [3]},
        }
        for name, row in rows.items():
            (update / f"{name}.json").write_text(json.dumps(row))
        return update

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "rl_fault_proxy.diagnostic_evidence", "launcher",
             str(self.capture), "--job-id", "42", *args],
            capture_output=True, text=True, check=False,
        )

    def run_capture(self, path=None, *args):
        return subprocess.run(
            [sys.executable, "-B", "-m", "rl_fault_proxy", "diagnose", "capture",
             str(path or self.capture), *args],
            capture_output=True, text=True, check=False,
        )

    def test_capture_discovers_single_update_and_attempt_child(self):
        update = self.write_update(7)
        legacy = json.loads(self.run_cli("--step", "7").stdout)
        direct = self.run_capture()
        self.assertEqual(direct.returncode, 0, direct.stderr)
        self.assertEqual(json.loads(direct.stdout), legacy)
        child = self.capture / "update-capture"
        child.mkdir()
        update.rename(child / update.name)
        (self.capture / "update-audit.json").write_text("{}")
        nested = self.run_capture()
        self.assertEqual(nested.returncode, 0, nested.stderr)
        self.assertEqual(json.loads(nested.stdout), legacy)

    def test_capture_requires_step_for_multiple_updates(self):
        self.write_update(6)
        self.write_update(7)
        ambiguous = self.run_capture()
        self.assertEqual(ambiguous.returncode, 2)
        self.assertIn("6, 7", ambiguous.stderr)
        selected = self.run_capture(None, "--step", "7")
        self.assertEqual(selected.returncode, 0, selected.stderr)
        self.assertEqual(json.loads(selected.stdout)["observed_update"]["step"], 7)

    def test_selected_step_reads_only_its_trajectory_and_adjacent_predecessor(self):
        for step in (2, 5, 6, 8):
            self.write_update(step)
        self.write_update(7, expected_digest="b", worker_digest="a")
        read_bytes = Path.read_bytes
        reads = []

        def observe(path):
            if path.name.startswith("trajectory-"):
                reads.append(path.parent.name)
            return read_bytes(path)

        full = inspect_capture(self.capture, "42")["updates"]
        row = next(r for r in full if r["step"] == 7)
        for diagnose in (lambda: capture_evidence(self.capture, step=7), lambda: launcher_evidence(self.capture, "42", 7)):
            reads.clear()
            with patch.object(Path, "read_bytes", observe):
                result = diagnose()
            self.assertEqual(result["observed_update"]["diagnosis"], "stale_worker_weight")
            self.assertEqual(result["source_sha256"]["bundle"], row["bundle_sha256"])
            self.assertEqual(result["observed_update"]["prior_worker"], row["prior_worker"])
            self.assertCountEqual(reads, ["update-00000006", "update-00000007"])
        reads.clear()
        with patch.object(Path, "read_bytes", observe):
            healthy = capture_evidence(self.capture, step=8)
        self.assertEqual(healthy["check_status"], "worker_observed")
        self.assertEqual(reads, ["update-00000008"])

    def test_selected_step_requires_a_complete_adjacent_worker_before_calling_it_stale(self):
        self.write_update(5)
        self.write_update(7, expected_digest="b", worker_digest="a")

        def verify_unattributed_mismatch():
            observed = capture_evidence(self.capture, step=7)["observed_update"]
            self.assertEqual(observed["diagnosis"], "worker_weight_mismatch")
            self.assertNotIn("prior_worker", observed)

        verify_unattributed_mismatch()
        prior = self.write_update(6)
        (prior / "trajectory-0.json").unlink()
        verify_unattributed_mismatch()

    def test_capture_rejects_conflicting_jobs_and_malformed_plan(self):
        self.write_update(6)
        update = self.write_update(7)
        plan = update / "plan.json"
        data = json.loads(plan.read_text())
        plan.write_text(json.dumps(dict(data, job_id="99")))
        for args in ((), ("--job-id", "42", "--step", "6")):
            result = self.run_capture(None, *args)
            self.assertEqual(result.returncode, 2)
            self.assertIn("conflicting job IDs", result.stderr)
        plan.write_text('{"private": "secret"')
        malformed = self.run_capture()
        self.assertEqual(malformed.returncode, 2)
        self.assertIn("malformed or unreadable plan.json", malformed.stderr)
        self.assertNotIn("secret", malformed.stderr)

    def test_capture_missing_plan_and_partial_file_guidance(self):
        update = self.write_update(7)
        (update / "trajectory-0.json").unlink()
        pending = self.run_capture()
        self.assertEqual(pending.returncode, 0, pending.stderr)
        report = json.loads(pending.stdout)
        self.assertEqual(report["capture_missing"], ["trajectory-0.json"])
        self.assertIn("trajectory-0.json", report["next_action"]["detail"])
        (update / "plan.json").unlink()
        missing = self.run_capture()
        self.assertEqual(missing.returncode, 2)
        self.assertIn("no readable plan.json", missing.stderr)
        selected = self.run_capture(None, "--job-id", "42", "--step", "7")
        self.assertEqual(selected.returncode, 0, selected.stderr)
        self.assertEqual(json.loads(selected.stdout)["capture_missing"], ["plan.json"])

    def test_capture_does_not_infer_identity_for_planless_step(self):
        self.write_update(6)
        update = self.write_update(7)
        (update / "plan.json").unlink()
        missing = self.run_capture(None, "--step", "7")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("step 7: no readable plan.json", missing.stderr)
        selected = self.run_capture(None, "--job-id", "42", "--step", "7")
        self.assertEqual(selected.returncode, 0, selected.stderr)
        self.assertEqual(json.loads(selected.stdout)["capture_missing"], ["plan.json"])

    def test_capture_rejects_symlinks_and_competing_layouts(self):
        update = self.write_update(7)
        child = self.capture / "update-capture"
        child.symlink_to(self.capture, target_is_directory=True)
        self.assertEqual(self.run_capture().returncode, 2)
        child.unlink()
        child.mkdir()
        (child / "update-00000008").symlink_to(update, target_is_directory=True)
        self.assertEqual(self.run_capture().returncode, 2)
        (child / "update-00000008").unlink()
        (child / "update-00000008").mkdir()
        self.assertIn("both direct and update-capture", self.run_capture().stderr)
        (child / "update-00000008").rmdir()
        (update / "plan.json").unlink()
        (update / "plan.json").symlink_to(self.capture / "missing.json")
        self.assertIn("plan.json symlink", self.run_capture().stderr)

    def test_legacy_launcher_keeps_required_flags(self):
        self.write_update(7)
        self.assertEqual(self.run_cli().returncode, 2)

    def test_aligned_cli_projects_the_exact_step_and_measured_bundle(self):
        self.write_update(0)
        self.write_update(1, expected_digest="b")
        inspected = inspect_capture(self.capture, "42")["updates"][0]
        invocation = self.run_cli("--step", "0")
        self.assertEqual(invocation.returncode, 0, invocation.stderr)
        result = json.loads(invocation.stdout)
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["adapter"], "launcher_update")
        self.assertEqual(result["run_id"], "42")
        self.assertEqual(result["job_state"], "unknown")
        self.assertEqual(result["check_status"], "worker_observed")
        self.assertEqual(result["next_action"]["kind"], "none")
        self.assertEqual(result["source_sha256"], {"bundle": inspected["bundle_sha256"]})
        self.assertEqual(result["observed_update"], {"step": 0, "diagnosis": "aligned",
                         "accounting": "deferred", "observed_trajectories": 1})
        self.assertIsNone(result["observed_boundary"])
        self.assertIsNone(result["root_cause"])
        self.assertNotIn("private-request", invocation.stdout)

    def test_mismatch_preserves_only_the_observed_boundary_and_prior_bundle(self):
        self.write_update(6)
        self.write_update(7, expected_digest="b")
        prior, current = inspect_capture(self.capture, "42")["updates"]
        result = launcher_evidence(self.capture, "42", 7)
        self.assertEqual(result["check_status"], "blocked")
        self.assertEqual(result["observed_boundary"], {"stage": "worker", "kind": "failed_check"})
        self.assertEqual(result["next_action"]["kind"], "inspect_failed_check")
        self.assertEqual(result["observed_update"]["diagnosis"], "stale_worker_weight")
        self.assertEqual(result["observed_update"]["prior_worker"],
                         {"step": 6, "bundle_sha256": prior["bundle_sha256"]})
        self.assertEqual(result["source_sha256"], {"bundle": current["bundle_sha256"]})
        self.assertIsNone(result["last_verified_stage"])
        self.assertIsNone(result["root_cause"])

    def test_pending_and_absent_steps_never_substitute_other_steps(self):
        self.write_update(6)
        pending = self.write_update(7, expected_digest="b")
        (pending / "trajectory-0.json").unlink()
        result = launcher_evidence(self.capture, "42", 7)
        self.assertEqual(result["check_status"], "awaiting_evidence")
        self.assertEqual(result["next_action"]["kind"], "collect_stage_evidence")
        self.assertEqual(result["observed_boundary"], {"stage": "worker", "kind": "incomplete_evidence"})
        self.assertEqual(result["observed_update"]["observed_trajectories"], 0)
        self.assertIsNone(result["observed_update"]["diagnosis"])
        self.assertIn("bundle", result["source_sha256"])

        result = launcher_evidence(self.capture, "42", 8)
        self.assertEqual(result["check_status"], "awaiting_evidence")
        self.assertEqual(result["next_action"]["kind"], "collect_stage_evidence")
        self.assertEqual(result["observed_update"]["step"], 8)
        self.assertIsNone(result["observed_update"]["observed_trajectories"])
        self.assertIsNone(result["observed_boundary"])
        self.assertEqual(result["source_sha256"], {})

    def test_wrong_job_and_invalid_step_binding_block_without_leaking_receipt_values(self):
        update = self.write_update(7)
        wrong_job = launcher_evidence(self.capture, "99", 7)
        plan = update / "plan.json"
        plan.write_text(json.dumps(dict(json.loads(plan.read_text()), step=8)))
        wrong_step = launcher_evidence(self.capture, "42", 7)
        plan.write_text(json.dumps({"private-request-attribute": "private log text"}))
        malformed = launcher_evidence(self.capture, "42", 7)
        for result in (wrong_job, wrong_step, malformed):
            self.assertEqual(result["check_status"], "blocked")
            self.assertEqual(result["next_action"]["kind"], "check_provenance")
            self.assertEqual(result["observed_boundary"], {"stage": "evidence", "kind": "invalid_evidence"})
            self.assertEqual(result["source_sha256"], {})
            self.assertIsNone(result["root_cause"])
            self.assertNotIn("private", json.dumps(result))

    def test_invalid_request_coverage_retains_the_measured_hash(self):
        update = self.write_update(7)
        plan = json.loads((update / "plan.json").read_text())
        bound = {key: plan[key] for key in ("job_id", "worker_id", "update_id", "policy_version")}
        (update / "request-coverage-error.json").write_text(json.dumps(dict(bound, reason="private log text")))
        (update / "actor.json").unlink()
        inspected = inspect_capture(self.capture, "42")["updates"][0]
        self.assertEqual(inspected["first_boundary"], "actor")
        result = launcher_evidence(self.capture, "42", 7)
        self.assertEqual(result["check_status"], "blocked")
        self.assertEqual(result["observed_boundary"], {"stage": "requests", "kind": "invalid_evidence"})
        self.assertEqual(result["source_sha256"], {"bundle": inspected["bundle_sha256"]})
        self.assertNotIn("private", json.dumps(result))

    def test_cli_requires_a_nonnegative_step(self):
        for args in ((), ("--step", "-1"), ("--step", "1.5")):
            with self.subTest(args=args):
                invocation = self.run_cli(*args)
                self.assertEqual(invocation.returncode, 2)
                self.assertEqual(invocation.stdout, "")


class VllmWeightUpdateEvidenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        rank = "dp0:pp0:pcp0:tp0"
        self.key = f"{rank}:model.norm.weight"
        identity = {"update_id": "update-2", "worker_id": "rollout-0", "policy_version": "2"}
        self.spec = {"schema_version": 1, **identity, "rank": rank,
                     "parameters": ["model.norm.weight"], "first_requests": ["a", "b"]}
        self.evidence = {
            "schema_version": 1,
            "actor": {**identity, "sequence": 1, "checksums": {self.key: "a" * 64}},
            "transfer": {**identity, "sequence": 2, "checksums": {self.key: "a" * 64}},
            "worker": {**identity, "sequence": 3, "response": {"checksums": {self.key: "a" * 64}}},
            "requests": [{**identity, "sequence": index, "request_id": name}
                         for index, name in enumerate(("a", "b"), 4)],
        }

    def project(self):
        spec = self.directory / "spec.json"
        evidence = self.directory / "evidence.json"
        spec.write_text(json.dumps(self.spec))
        evidence.write_text(json.dumps(self.evidence))
        return vllm_weight_update_evidence(spec, evidence), spec, evidence

    def test_healthy_projection_has_bounded_scope_and_exact_file_hashes(self):
        result, spec, evidence = self.project()
        self.assertEqual(set(result), {"schema_version", "adapter", "source_sha256", "run_id",
                                       "job_state", "check_status", "last_verified_stage",
                                       "observed_boundary", "root_cause", "next_action"})
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["adapter"], "vllm_weight_update")
        self.assertEqual(result["check_status"], "worker_observed")
        self.assertEqual(result["last_verified_stage"], "requests")
        self.assertIsNone(result["observed_boundary"])
        self.assertIsNone(result["root_cause"])
        self.assertEqual(result["next_action"]["kind"], "none")
        self.assertIn("one vLLM rank", result["next_action"]["detail"])
        self.assertEqual(result["source_sha256"], {
            "spec": hashlib.sha256(spec.read_bytes()).hexdigest(),
            "evidence": hashlib.sha256(evidence.read_bytes()).hexdigest(),
        })

    def test_transfer_and_worker_mismatch_name_the_observed_boundary(self):
        for stage, last in (("transfer", "actor"), ("worker", "transfer")):
            with self.subTest(stage=stage):
                self.evidence[stage]["checksums" if stage == "transfer" else "response"] = (
                    {self.key: "b" * 64} if stage == "transfer" else
                    {"checksums": {self.key: "b" * 64}})
                result, _, _ = self.project()
                self.assertEqual(result["check_status"], "blocked")
                self.assertEqual(result["observed_boundary"], {"stage": stage, "kind": "failed_check"})
                self.assertEqual(result["last_verified_stage"], last)
                self.assertIsNone(result["root_cause"])
                self.evidence[stage]["checksums" if stage == "transfer" else "response"] = (
                    {self.key: "a" * 64} if stage == "transfer" else
                    {"checksums": {self.key: "a" * 64}})

    def test_stale_request_policy_and_worker_are_failed_checks(self):
        for field, value in (("policy_version", "1"), ("worker_id", "old-worker")):
            with self.subTest(field=field):
                self.evidence["requests"][0][field] = value
                result, _, _ = self.project()
                self.assertEqual(result["check_status"], "blocked")
                self.assertEqual(result["last_verified_stage"], "worker")
                self.assertEqual(result["observed_boundary"], {"stage": "requests", "kind": "failed_check"})
                self.evidence["requests"][0][field] = self.spec[field]

    def test_missing_checksums_and_incomplete_requests_await_evidence(self):
        del self.evidence["worker"]["response"]["checksums"][self.key]
        result, _, _ = self.project()
        self.assertEqual(result["check_status"], "awaiting_evidence")
        self.assertEqual(result["observed_boundary"], {"stage": "worker", "kind": "missing_evidence"})
        self.evidence["worker"]["response"]["checksums"][self.key] = "a" * 64
        self.evidence["requests"].pop()
        result, _, _ = self.project()
        self.assertEqual(result["check_status"], "awaiting_evidence")
        self.assertEqual(result["observed_boundary"], {"stage": "requests", "kind": "missing_evidence"})

    def test_foreign_update_and_request_order_never_become_diagnoses(self):
        self.evidence["transfer"]["checksums"][self.key] = "b" * 64
        self.evidence["requests"][0]["update_id"] = "another-update"
        with self.assertRaises(ContractError):
            self.project()
        self.evidence["requests"][0]["update_id"] = self.spec["update_id"]
        self.evidence["requests"].reverse()
        with self.assertRaises(ContractError):
            self.project()

    def test_malformed_or_foreign_weight_capture_fails_closed(self):
        self.evidence["transfer"]["checksums"][self.key] = "b" * 64
        self.evidence["worker"]["update_id"] = "another-update"
        with self.assertRaises(ContractError):
            self.project()
        self.evidence["worker"]["update_id"] = self.spec["update_id"]
        self.evidence["transfer"]["checksums"][self.key] = "not-a-digest"
        with self.assertRaises(ContractError):
            self.project()

    def test_cli_end_to_end_preserves_schema_and_failure_exit(self):
        _, spec, evidence = self.project()
        command = [sys.executable, "-B", "-m", "rl_fault_proxy.diagnostic_evidence",
                   "vllm-weight-update", str(spec), str(evidence)]
        invocation = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(invocation.returncode, 0, invocation.stderr)
        self.assertEqual(json.loads(invocation.stdout)["check_status"], "worker_observed")
        self.evidence["requests"][0]["update_id"] = "foreign"
        evidence.write_text(json.dumps(self.evidence))
        invocation = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(invocation.returncode, 2)
        self.assertEqual(invocation.stdout, "")


class VllmWeightUpdateGroupEvidenceTests(unittest.TestCase):
    def setUp(self):
        VllmWeightUpdateEvidenceTests.setUp(self)
        rank0 = self.spec["rank"]
        rank1 = "dp0:pp0:pcp0:tp1"
        second_spec = {**self.spec, "rank": rank1, "worker_id": "rollout-1"}
        second_evidence = json.loads(json.dumps(self.evidence))
        for stage in ("actor", "transfer", "worker"):
            row = second_evidence[stage]
            row["worker_id"] = "rollout-1"
            checksums = row["response"]["checksums"] if stage == "worker" else row["checksums"]
            checksums[f"{rank1}:model.norm.weight"] = checksums.pop(self.key)
        for row in second_evidence["requests"]:
            row["worker_id"] = "rollout-1"
        self.group_spec = {"schema_version": 1, "run_id": "run-1", "update_id": "update-2",
                           "policy_version": "2", "ranks": {rank0: self.spec, rank1: second_spec}}
        self.group_evidence = {"schema_version": 1, "run_id": "run-1", "update_id": "update-2",
                               "ranks": {rank0: self.evidence, rank1: second_evidence}}
        self.rank0, self.rank1 = rank0, rank1

    def project_group(self):
        spec = self.directory / "group-spec.json"
        evidence = self.directory / "group-evidence.json"
        spec.write_text(json.dumps(self.group_spec))
        evidence.write_text(json.dumps(self.group_evidence))
        return vllm_weight_update_group_evidence(spec, evidence), spec, evidence

    def test_all_observed_and_exact_group_input_hashes(self):
        result, spec, evidence = self.project_group()
        self.assertEqual(result["check_status"], "worker_observed")
        self.assertEqual(result["run_id"], "run-1")
        self.assertEqual(result["update_id"], "update-2")
        self.assertEqual(result["declared_ranks"], [self.rank0, self.rank1])
        self.assertEqual(result["observed_ranks"], [self.rank0, self.rank1])
        self.assertEqual(result["missing_ranks"], [])
        self.assertEqual({rank: row["last_verified_stage"] for rank, row in result["rank_results"].items()},
                         {self.rank0: "requests", self.rank1: "requests"})
        self.assertIsNone(result["root_cause"])
        self.assertEqual(result["source_sha256"], {
            "spec": hashlib.sha256(spec.read_bytes()).hexdigest(),
            "evidence": hashlib.sha256(evidence.read_bytes()).hexdigest()})
        self.assertEqual(result["rank_results"][self.rank0]["source_sha256"], {
            "group_spec": result["source_sha256"]["spec"], "group_evidence": result["source_sha256"]["evidence"]})

    def test_absent_rank_awaits_but_declared_spec_is_validated(self):
        del self.group_evidence["ranks"][self.rank1]
        result, _, _ = self.project_group()
        self.assertEqual(result["check_status"], "awaiting_evidence")
        self.assertEqual(result["missing_ranks"], [self.rank1])
        self.assertIn(f"{self.rank1} (no receipt)", result["next_action"]["detail"])
        self.group_spec["ranks"][self.rank1]["parameters"] = []
        with self.assertRaises(ContractError):
            self.project_group()
        self.group_spec["ranks"][self.rank1]["parameters"] = ["model.norm.weight"]
        self.group_spec["ranks"][self.rank1]["rank"] = self.rank0
        with self.assertRaises(ContractError):
            self.project_group()

    def test_stale_worker_and_wrong_route_are_rank_local(self):
        self.group_evidence["ranks"][self.rank1]["worker"]["response"]["checksums"][f"{self.rank1}:model.norm.weight"] = "b" * 64
        self.group_evidence["ranks"][self.rank0]["requests"][0]["worker_id"] = "wrong-route"
        result, _, _ = self.project_group()
        self.assertEqual(result["check_status"], "blocked")
        self.assertIsNone(result["observed_boundary"])
        self.assertIsNone(result["last_verified_stage"])
        self.assertEqual(result["rank_results"][self.rank1]["observed_boundary"]["stage"], "worker")
        self.assertEqual(result["rank_results"][self.rank0]["observed_boundary"]["stage"], "requests")
        self.assertIn(f"{self.rank1} (worker)", result["next_action"]["detail"])
        self.assertIn(f"{self.rank0} (requests)", result["next_action"]["detail"])
        del self.group_evidence["ranks"][self.rank0]
        result, _, _ = self.project_group()
        self.assertEqual(result["missing_ranks"], [self.rank0])
        self.assertEqual(result["rank_results"][self.rank1]["observed_boundary"]["stage"], "worker")

    def test_stale_policy_with_matching_weights_blocks_only_that_rank(self):
        self.group_evidence["ranks"][self.rank1]["requests"][0]["policy_version"] = "1"
        result, _, _ = self.project_group()
        self.assertEqual(result["check_status"], "blocked")
        self.assertEqual(result["rank_results"][self.rank0]["check_status"], "worker_observed")
        self.assertEqual(result["rank_results"][self.rank1]["observed_boundary"],
                         {"stage": "requests", "kind": "failed_check"})

    def test_foreign_and_malformed_capture_fail_before_rank_diagnosis(self):
        self.group_evidence["ranks"][self.rank0]["worker"]["response"]["checksums"][self.key] = "b" * 64
        for mutate in (
            lambda: self.group_evidence.update(run_id="foreign"),
            lambda: self.group_evidence.update(update_id="foreign"),
            lambda: self.group_evidence["ranks"].update({"dp9:pp0:pcp0:tp0": self.evidence}),
            lambda: self.group_evidence["ranks"][self.rank1]["worker"].update(worker_id="foreign"),
            lambda: self.group_evidence["ranks"][self.rank1]["actor"].update(checksums={f"{self.rank1}:model.norm.weight": "bad"}),
        ):
            with self.subTest(mutate=mutate):
                saved = json.loads(json.dumps(self.group_evidence))
                mutate()
                with self.assertRaises(ContractError):
                    self.project_group()
                self.group_evidence = saved

    def test_group_cli_exact_dispatch_and_invalid_exit(self):
        _, spec, evidence = self.project_group()
        command = [sys.executable, "-B", "-m", "rl_fault_proxy.diagnostic_evidence",
                   "vllm-weight-update-group", str(spec), str(evidence)]
        invocation = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(invocation.returncode, 0, invocation.stderr)
        self.assertEqual(json.loads(invocation.stdout)["adapter"], "vllm_weight_update_group")
        self.group_evidence["update_id"] = "foreign"
        evidence.write_text(json.dumps(self.group_evidence))
        invocation = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(invocation.returncode, 2)
        self.assertEqual(invocation.stdout, "")

    def test_group_next_action_locates_missing_worker_and_request_evidence(self):
        self.group_evidence["ranks"][self.rank0]["requests"] = []
        second = self.group_evidence["ranks"][self.rank1]
        second["worker"]["response"]["checksums"] = {}
        second["requests"] = []
        result, _, _ = self.project_group()
        self.assertEqual(result["check_status"], "awaiting_evidence")
        self.assertEqual(result["missing_ranks"], [])
        self.assertIn(f"{self.rank0} (requests)", result["next_action"]["detail"])
        self.assertIn(f"{self.rank1} (worker)", result["next_action"]["detail"])

    def test_group_text_shows_coverage_and_rank_boundaries(self):
        self.group_evidence["ranks"][self.rank1]["worker"]["response"]["checksums"][f"{self.rank1}:model.norm.weight"] = "b" * 64
        result, spec, evidence = self.project_group()
        invocation = subprocess.run([sys.executable, "-B", "-m", "rl_fault_proxy", "diagnose",
                                     "--format", "text", "vllm-weight-update-group", str(spec), str(evidence)],
                                    capture_output=True, text=True)
        self.assertEqual(invocation.returncode, 0, invocation.stderr)
        self.assertIn("Expected ranks: " + ", ".join(result["declared_ranks"]), invocation.stdout)
        self.assertIn("Observed ranks: " + ", ".join(result["observed_ranks"]), invocation.stdout)
        self.assertIn("Missing ranks: none", invocation.stdout)
        self.assertIn(f"Rank {self.rank1}: blocked, last verified transfer, boundary worker (failed_check)",
                      invocation.stdout)

    def use_engine_requests(self):
        self.group_spec.update(schema_version=2, first_requests=["a", "b"])
        for rank_spec in self.group_spec["ranks"].values():
            rank_spec["first_requests"] = []
        for rank_evidence in self.group_evidence["ranks"].values():
            rank_evidence["requests"] = []
        self.group_evidence.update(schema_version=2, engine_requests=[
            {"update_id": "update-2", "request_id": name, "sequence": sequence, "token_count": 4,
             "weight_versions": [{"start": 0, "end": 1, "version": "2"},
                                 {"start": 1, "end": 4, "version": "2"}]}
            for sequence, name in enumerate(("a", "b"), 4)
        ])
        return self.group_evidence["engine_requests"]

    def test_engine_requests_are_checked_once_for_all_ranks(self):
        self.use_engine_requests()
        result, spec, evidence = self.project_group()
        self.assertEqual(result["check_status"], "worker_observed")
        self.assertEqual(result["request_scope"], "engine")
        self.assertEqual(result["engine_requests"],
                         {"check_status": "worker_observed", "observed_boundary": None})
        self.assertEqual(result["last_verified_stage"], "requests")
        for rank_result in result["rank_results"].values():
            self.assertEqual(rank_result["last_verified_stage"], "worker")

        invocation = subprocess.run([sys.executable, "-B", "-m", "rl_fault_proxy", "diagnose",
                                     "--format", "text", "--exit-policy", "ci",
                                     "vllm-weight-update-group", str(spec), str(evidence)],
                                    capture_output=True, text=True)
        self.assertEqual(invocation.returncode, 0, invocation.stderr)
        self.assertIn("Engine requests: worker_observed", invocation.stdout)

    def test_engine_request_pass_is_preserved_with_stale_or_missing_rank(self):
        self.use_engine_requests()
        transfer = self.group_evidence["ranks"][self.rank1]["transfer"]
        transfer["checksums"][f"{self.rank1}:model.norm.weight"] = "b" * 64
        result, _, _ = self.project_group()
        self.assertEqual(result["check_status"], "blocked")
        self.assertIsNone(result["observed_boundary"])
        self.assertEqual(result["rank_results"][self.rank1]["observed_boundary"],
                         {"stage": "transfer", "kind": "failed_check"})
        self.assertEqual(result["engine_requests"]["check_status"], "worker_observed")

        del self.group_evidence["ranks"][self.rank1]
        result, _, _ = self.project_group()
        self.assertEqual(result["check_status"], "awaiting_evidence")
        self.assertEqual(result["missing_ranks"], [self.rank1])
        self.assertIsNone(result["observed_boundary"])
        self.assertEqual(result["engine_requests"]["check_status"], "worker_observed")

    def test_omitted_engine_observations_and_empty_spans_are_incomplete(self):
        requests = self.use_engine_requests()
        requests[0]["weight_versions"] = []
        for records in (requests, requests[1:], []):
            with self.subTest(records=records):
                self.group_evidence["engine_requests"] = records
                result, spec, evidence = self.project_group()
                self.assertEqual(result["check_status"], "awaiting_evidence")
                self.assertEqual(result["missing_ranks"], [])
                self.assertEqual(result["last_verified_stage"], "worker")
                self.assertEqual(result["engine_requests"]["observed_boundary"],
                                 {"stage": "requests", "kind": "missing_evidence"})
                self.assertEqual(result["observed_boundary"], result["engine_requests"]["observed_boundary"])

        invocation = subprocess.run([sys.executable, "-B", "-m", "rl_fault_proxy", "diagnose",
                                     "--exit-policy", "ci", "vllm-weight-update-group",
                                     str(spec), str(evidence)], capture_output=True, text=True)
        self.assertEqual(invocation.returncode, 20, invocation.stderr)

    def test_engine_version_mismatch_blocks_but_invalid_spans_reject_evidence(self):
        requests = self.use_engine_requests()
        requests[0]["weight_versions"][1]["version"] = "old"
        result, spec, evidence = self.project_group()
        self.assertEqual(result["check_status"], "blocked")
        self.assertEqual(result["engine_requests"]["observed_boundary"],
                         {"stage": "requests", "kind": "failed_check"})
        command = [sys.executable, "-B", "-m", "rl_fault_proxy", "diagnose", "--exit-policy", "ci",
                   "vllm-weight-update-group", str(spec), str(evidence)]
        invocation = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(invocation.returncode, 10, invocation.stderr)

        for bad_span in (
            {"start": 0, "end": 4, "version": "2"},
            {"start": 2, "end": 4, "version": "2"},
            {"start": 1, "end": 3, "version": "2"},
            {"start": 1, "end": 5, "version": "2"},
            {"start": 1, "end": 4, "version": 2},
        ):
            with self.subTest(span=bad_span):
                requests[1]["weight_versions"][1] = bad_span
                with self.assertRaises(ContractError):
                    self.project_group()
        invocation = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(invocation.returncode, 2, invocation.stderr)
        self.assertEqual(invocation.stdout, "")

    def test_invalid_rank_and_request_facts_override_rank_failure(self):
        self.use_engine_requests()
        self.group_evidence["ranks"][self.rank0]["transfer"]["checksums"][self.key] = "b" * 64
        for mutate in (
            lambda record: record["ranks"][self.rank1]["worker"].update(update_id="foreign"),
            lambda record: record["ranks"][self.rank1].update(requests=[self.evidence["actor"]]),
            lambda record: record["engine_requests"][0].update(update_id="foreign"),
            lambda record: record["engine_requests"][0].update(request_id="foreign"),
            lambda record: record["engine_requests"][0].update(request_id="b"),
            lambda record: record["engine_requests"][0].update(token_count=0),
            lambda record: record["ranks"][self.rank1]["worker"].update(sequence=4),
            lambda record: record["engine_requests"].reverse(),
        ):
            with self.subTest(mutate=mutate):
                saved = json.loads(json.dumps(self.group_evidence))
                mutate(self.group_evidence)
                with self.assertRaises(ContractError):
                    self.project_group()
                self.group_evidence = saved

    def test_engine_spec_rejects_missing_duplicate_or_rank_local_request_ids(self):
        self.use_engine_requests()
        for request_ids in ([], ["a", "a"]):
            self.group_spec["first_requests"] = request_ids
            with self.assertRaises(ContractError):
                self.project_group()
        self.group_spec["first_requests"] = ["a", "b"]
        del self.group_evidence["ranks"][self.rank1]
        self.group_spec["ranks"][self.rank1]["first_requests"] = ["a"]
        with self.assertRaises(ContractError):
            self.project_group()
