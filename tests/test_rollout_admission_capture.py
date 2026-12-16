"""Synthetic producer events for the offline rollout admission directory."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO

from rl_fault_proxy.cli import main


_CANDIDATE = "1d39b1ecda79bc57baf75bba84cfd02103770de10dabf22c3489022a38cab8d9"


class RolloutAdmissionCaptureTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run_dir = Path(temporary.name) / "run-42"
        self.events_dir = self.run_dir / "guard" / "events"
        self.events_dir.mkdir(parents=True)
        self.manifest = self.run_dir / "checkpoint.sha256"
        self.manifest.write_text(
            f"{'a' * 64}  actor/model_world_size_1_rank_0.pt\n"
            f"{'b' * 64}  actor/optim_world_size_1_rank_0.pt\n",
            encoding="ascii",
        )
        self.event(20, "pause_candidate_loaded", source_sha256=_CANDIDATE)
        self.event(30, "optimizer_checkpoint_loaded", adam_step_range=[1.0, 1.0])
        self.event(10, "pause_probe_checkpoint_loaded", step=1, removed=4, pending=2)
        self.event(10, "pause_trainer_entered", step=2)
        self.event(20, "admission_fault_probe", old_before=1, old_engine_tokens=128,
                   old_delivered_tokens=0, old_rejected=True, pending_new_rejected=True,
                   failed_new_rejected=True, new_engine_entries=0, engine_paused=False,
                   engine_resume_entries=0, early_resume_rejected=True, pause_error="injected pause failure")
        self.event(10, "admission_trainer_rejected_fault", step=2, error_kind="RuntimeError")
        self.event(20, "admission_repause_probe", engine_paused=True, new_rejected=True,
                   new_engine_entries=0, pause_error=None)
        self.event(10, "pause_trainer_passed", step=2)
        self.event(10, "pause_probe_worker_input", step=2,
                   keys=["a_0", "a_1", "b_0", "b_1"], response_ids=[[1], [2], [3], [4]],
                   loss_masks=[[1], [1], [1], [1]])
        self.event(30, "engine_loss_applied", sample_uids=["b", "a", "b", "a"],
                   response_ids=[[3], [2], [4], [1]], loss_masks=[[1], [1], [1], [1]],
                   batch_num_tokens=4)
        self.event(30, "optimizer_step_before", adam_step_range=[1.0, 1.0])
        self.event(30, "optimizer_step_after", adam_step_range=[2.0, 2.0])
        self.event(10, "pause_publication_entered", step=2)
        self.event(20, "pause_first_probe_after_resume", server_step=2, request_step=2,
                   token_count=4, logprob_count=4)
        self.event(10, "pause_publication_returned", step=2)

    def event(self, pid, name, **fields):
        path = self.events_dir / f"{pid}.jsonl"
        time = 1 + sum(len(file.read_bytes().splitlines()) for file in self.events_dir.glob("*.jsonl"))
        with path.open("a", encoding="utf-8") as output:
            output.write(json.dumps({"pid": pid, "event": name, "time_ns": time, **fields}) + "\n")

    def edit(self, pid, name, transform):
        path = self.events_dir / f"{pid}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        with path.open("w", encoding="utf-8") as output:
            for row in rows:
                revised = transform(row) if row["event"] == name else row
                if revised is not None:
                    output.write(json.dumps(revised) + "\n")

    def diagnose(self, *, job="42", step="2", output_format="json"):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(["diagnose", "--exit-policy", "ci", "--format", output_format,
                         "capture", str(self.run_dir), "--job-id", job, "--step", step])
        return code, stdout.getvalue(), stderr.getvalue()

    def report(self, expected_exit):
        code, stdout, stderr = self.diagnose()
        self.assertEqual(code, expected_exit, stderr)
        return json.loads(stdout)

    def test_fault_and_recovery_report(self):
        report = self.report(10)
        self.assertEqual(report["check_status"], "blocked")
        self.assertEqual(report["observed_boundary"], {"stage": "pause", "kind": "failed_check"})
        self.assertEqual(report["job_state"], "unknown")
        self.assertEqual(report["source_sha256"]["checkpoint.sha256"],
                         hashlib.sha256(self.manifest.read_bytes()).hexdigest())
        self.assertEqual(report["source_sha256"]["guard/events/20.jsonl"],
                         hashlib.sha256((self.events_dir / "20.jsonl").read_bytes()).hexdigest())
        capture = report["admission_capture"]
        self.assertEqual(capture["schema"], "rollout-admission-capture/v1")
        self.assertEqual(capture["old_request"]["engine_generated_tokens"], 128)
        self.assertEqual(capture["old_request"]["delivered_tokens"], 0)
        self.assertEqual(capture["failure"]["optimizer_or_publication_entries"], 0)
        self.assertEqual(capture["recovery"]["worker_loss_rows"], 4)
        self.assertEqual(capture["recovery"]["publications"], 1)
        self.assertEqual(capture["recovery"]["first_request_after_resume"]["request_step"], 2)
        code, output, _ = self.diagnose(output_format="text")
        self.assertEqual(code, 10)
        self.assertIn("Boundary: pause (failed_check)", output)
        self.assertIn("Old request engine-generated tokens (cumulative): 128", output)
        self.assertIn("Old request delivered tokens: 0", output)

    def test_explicit_healthy_pause(self):
        self.edit(20, "admission_fault_probe", lambda row: None)
        self.edit(10, "admission_trainer_rejected_fault", lambda row: None)
        report = self.report(0)
        self.assertEqual(report["check_status"], "worker_observed")
        self.assertIsNone(report["observed_boundary"])
        self.assertIsNone(report["admission_capture"]["old_request"])
        self.assertTrue(report["admission_capture"]["recovery"]["pause_confirmed"])

    def test_missing_delivery_keeps_pause_boundary(self):
        self.edit(20, "admission_fault_probe",
                  lambda row: {key: value for key, value in row.items() if key != "old_delivered_tokens"})
        report = self.report(20)
        self.assertEqual(report["check_status"], "awaiting_evidence")
        self.assertEqual(report["capture_missing"], ["admission_fault_probe.old_delivered_tokens"])
        self.assertEqual(report["observed_boundary"], {"stage": "pause", "kind": "failed_check"})
        old = report["admission_capture"]["old_request"]
        self.assertEqual(old["engine_generated_tokens"], 128)
        self.assertIsNone(old["delivered_tokens"])
        self.assertIn("Old request delivered tokens: unknown", self.diagnose(output_format="text")[1])

    def test_missing_trainer_counterpart_does_not_bind_failed_pause(self):
        self.edit(10, "admission_trainer_rejected_fault", lambda row: None)
        report = self.report(20)
        self.assertIn("admission_trainer_rejected_fault", report["capture_missing"])
        self.assertIsNone(report["admission_capture"]["old_request"])

    def test_absent_manifest_is_incomplete(self):
        self.manifest.unlink()
        self.assertIn("checkpoint.sha256", self.report(20)["capture_missing"])

    def test_invalid_scope_and_manifest_exit_two(self):
        self.assertEqual(self.diagnose(job="43")[0], 2)
        self.assertEqual(self.diagnose(step="3")[0], 2)
        self.manifest.write_text(f"{'a' * 64}  ../model.pt\n")
        self.assertEqual(self.diagnose()[0], 2)

    def test_launcher_layout_uses_its_own_receipts_with_a_guard_sidecar(self):
        capture = self.run_dir / "update-capture"
        (capture / "update-00000002").mkdir(parents=True)
        report = self.report(20)
        self.assertEqual(report["adapter"], "launcher_update")
        self.assertEqual(report["capture_missing"], ["plan.json"])
        self.assertNotIn("admission_capture", report)

    def test_malformed_launcher_marker_preserves_launcher_error(self):
        (self.run_dir / "update-00000002").touch()
        code, _, stderr = self.diagnose()
        self.assertEqual(code, 2)
        self.assertIn("update directory: expected real directory", stderr)

    def test_first_request_counts_must_match_the_fixed_probe(self):
        self.edit(20, "pause_first_probe_after_resume",
                  lambda row: {**row, "token_count": 5, "logprob_count": 5})
        code, _, stderr = self.diagnose()
        self.assertEqual(code, 2)
        self.assertIn("expected four tokens and four logprobs", stderr)

    def test_foreign_candidate_pid_and_time_are_invalid(self):
        path = self.events_dir / "20.jsonl"
        original = path.read_bytes()
        for name, patch_fields in (
            ("pause_candidate_loaded", {"source_sha256": "f" * 64}),
            ("admission_fault_probe", {"pid": 100}),
            ("admission_repause_probe", {"time_ns": 1}),
        ):
            with self.subTest(name=name):
                path.write_bytes(original)
                self.edit(20, name, lambda row: {**row, **patch_fields})
                self.assertEqual(self.diagnose()[0], 2)
