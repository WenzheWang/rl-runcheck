from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rl_fault_proxy.cli import main
from rl_fault_proxy.launcher_attempt import audit_attempt


class LauncherAttemptTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.capture = self.root / "update-capture"
        self.capture.mkdir()
        self.update = self.capture / "update-00000007"
        self.update.mkdir()
        self.sacct = self.root / "sacct.txt"
        self.sacct.write_text("JobID|State|Elapsed|AllocTRES\n42|COMPLETED|10|cpu=2,gres/gpu=1\n")
        self.config = self.root / "config.json"
        self.checkpoint_ref = self.root / "checkpoint-ref.json"
        self.replay = self.root / "replay.json"
        self.config.write_text('{"trainer":"example"}')
        self.checkpoint_ref.write_text('{"provider":"example","revision":"fixed"}')
        self.replay.write_text('{"entry":"saved description only"}')
        self.plan = {"schema_version": 1, "job_id": "42", "step": 7,
                     "worker_id": "rollout-0", "update_id": "update-7",
                     "policy_version": "7", "parameter": "model.norm.weight", "requests": 1}
        identity = {key: self.plan[key] for key in
                    ("job_id", "update_id", "worker_id", "policy_version")}
        self.write("plan.json", self.plan)
        for stage in ("actor", "transfer", "worker"):
            self.write(f"{stage}.json", {**identity, "digest": "a" * 64})
        self.write("wire.json", {**identity, "digest": "a" * 64,
                                 "dtype": "torch.bfloat16", "shape": [16], "nbytes": 32})
        self.write("request-0.json", {**identity, "request_id": "r0",
                                      "weight_sha256": "a" * 64})
        self.write("trajectory-0.json", {"job_id": "42", "update_id": "update-7",
                                         "request_id": "r0", "prompt_ids": [1],
                                         "response_ids": [2]})

    def write(self, name, value):
        (self.update / name).write_text(json.dumps(value))

    def audit(self, **overrides):
        values = {"config": self.config, "checkpoint_ref": self.checkpoint_ref,
                  "replay": self.replay}
        values.update(overrides)
        return audit_attempt(self.root, "42", self.sacct, **values)

    def test_success_hashes_cwd_relative_sources_and_counts_parent_once(self):
        relative_config = Path(os.path.relpath(self.config, Path.cwd()))
        report = self.audit(config=relative_config)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["sources"]["config"]["path"], "config.json")
        self.assertEqual(len(report["sources"]["config"]["sha256"]), 64)
        self.assertEqual(report["allocation"]["device_seconds"], 10)
        self.assertEqual(report["capture"]["accounting"], "deferred")
        self.assertEqual(report["capture"]["counts"]["aligned"], 1)
        self.assertNotIn("allocation", report["capture"])

    def test_failed_before_first_capture_is_reported_incomplete(self):
        self.sacct.write_text("JobID|State|Elapsed|AllocTRES\n42|FAILED|4|cpu=2,gres/gpu=1\n")
        for path in self.update.iterdir():
            path.unlink()
        self.update.rmdir()
        report = self.audit()
        self.assertEqual(report["allocation"]["status"], "failed")
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["missing"], ["capture"])

    def test_terminal_accounting_survives_missing_attempt_root(self):
        missing_root = self.root / "attempt-never-created"
        self.sacct.write_text("JobID|State|Elapsed|AllocTRES\n42|FAILED|2|cpu=2,gres/gpu=1\n")
        report = audit_attempt(missing_root, "42", self.sacct)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["allocation"]["status"], "failed")
        self.assertEqual(report["allocation"]["device_seconds"], 2)
        self.assertEqual(report["capture"]["state"], "absent")
        self.assertEqual(report["missing"],
                         ["config", "checkpoint_ref", "replay", "capture"])

    def test_cancelled_partial_update_preserves_pending_row(self):
        self.sacct.write_text("JobID|State|Elapsed|AllocTRES\n42|CANCELLED|6|cpu=2,gres/gpu=1\n")
        (self.update / "trajectory-0.json").unlink()
        report = self.audit()
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["allocation"]["state"], "CANCELLED")
        self.assertEqual(report["capture"]["counts"]["pending"], 1)
        self.assertEqual(report["capture"]["updates"][0]["missing"], ["trajectory-0.json"])

    def test_failed_parent_and_complete_capture_keep_distinct_outcomes(self):
        self.sacct.write_text("JobIDRaw|State|ElapsedRaw|AllocTRES\n42|FAILED|9|cpu=2,gres/gpu=1\n")
        report = self.audit()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["allocation"]["status"], "failed")
        self.assertEqual(report["capture"]["updates"][0]["status"], "aligned")
        transfer = json.loads((self.update / "transfer.json").read_text())
        self.write("transfer.json", {**transfer, "digest": "b" * 64})
        blocked = self.audit()
        self.assertEqual(blocked["status"], "complete")
        self.assertEqual(blocked["capture"]["updates"][0]["status"], "mismatch")

    def test_nonterminal_is_incomplete_but_foreign_accounting_is_invalid(self):
        self.sacct.write_text("JobID|State|Elapsed|AllocTRES\n42|RUNNING|3|cpu=2,gres/gpu=1\n")
        self.assertEqual(self.audit()["status"], "incomplete")
        self.sacct.write_text("JobID|State|Elapsed|AllocTRES\n43|COMPLETED|3|cpu=2,gres/gpu=1\n")
        report = self.audit()
        self.assertEqual(report["status"], "invalid")
        self.assertEqual(report["allocation"]["reason"], "invalid_parent_receipt")

    def test_exact_multi_device_parent_is_complete_and_counted_once(self):
        self.sacct.write_text("JobID|State|Elapsed|AllocTRES\n42|COMPLETED|5|cpu=8,gres/gpu=4\n")
        report = self.audit()
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["allocation"]["status"], "verified")
        self.assertEqual(report["allocation"]["device_count"], 4)
        self.assertEqual(report["allocation"]["device_seconds"], 20)

    def test_missing_and_empty_sources_are_fixed_missing_items(self):
        self.replay.write_bytes(b"")
        report = self.audit(config=None, checkpoint_ref=self.root / "missing.json")
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["missing"], ["config", "checkpoint_ref", "replay"])

    def test_symlink_traversal_and_cross_job_evidence_are_invalid(self):
        outside = self.root.parent / f"{self.root.name}-foreign-config.json"
        outside.write_text("foreign")
        self.addCleanup(outside.unlink)
        self.assertEqual(self.audit(config=outside)["sources"]["config"]["reason"],
                         "outside_attempt_root")
        link = self.root / "linked-config"
        link.symlink_to(self.config)
        self.assertEqual(self.audit(config=link)["sources"]["config"]["reason"],
                         "symlink_not_accepted")
        directory_link = self.root / "linked-directory"
        directory_link.symlink_to(self.root, target_is_directory=True)
        ambiguous = directory_link / ".." / self.config.name
        self.assertEqual(self.audit(config=ambiguous)["sources"]["config"]["reason"],
                         "symlink_not_accepted")
        self.write("plan.json", {**self.plan, "job_id": "99"})
        report = self.audit()
        self.assertEqual(report["status"], "invalid")
        self.assertEqual(report["capture"]["counts"]["invalid"], 1)

    def test_source_replaced_after_path_validation_is_rejected(self):
        old = self.config.with_suffix(".old")
        external = self.root.parent / f"{self.root.name}-external.json"
        external.write_text("foreign")
        self.addCleanup(external.unlink)
        real_open = os.open

        def open_replaced(path, flags, **kwargs):
            if Path(path).name == self.config.name:
                self.config.rename(old)
                self.config.symlink_to(external)
            return real_open(path, flags, **kwargs)

        with patch("rl_fault_proxy.launcher_attempt.os.open", side_effect=open_replaced):
            report = self.audit()
        self.assertEqual(report["status"], "invalid")
        self.assertNotIn("sha256", report["sources"]["config"])

    def test_checkpoint_reference_growth_is_bounded(self):
        real_fstat = os.fstat
        inode = self.checkpoint_ref.stat().st_ino
        grown = False

        def grow_after_first_stat(fd):
            nonlocal grown
            info = real_fstat(fd)
            if info.st_ino == inode and not grown:
                with self.checkpoint_ref.open("ab") as stream:
                    stream.write(b"x" * (1024 * 1024))
                grown = True
            return info

        with patch("rl_fault_proxy.launcher_attempt.os.fstat", side_effect=grow_after_first_stat):
            report = self.audit()
        self.assertTrue(grown)
        self.assertEqual(report["sources"]["checkpoint_ref"]["reason"],
                         "checkpoint_ref_must_be_small_text_manifest")
        self.assertNotIn("sha256", report["sources"]["checkpoint_ref"])

    def test_malformed_update_directory_returns_invalid_cli_report(self):
        self.update.rename(self.capture / "update-7")
        with redirect_stdout(StringIO()) as output:
            exit_code = main(["audit-launcher-attempt", str(self.root), "--job-id", "42",
                              "--sacct", str(self.sacct)])
        report = json.loads(output.getvalue())
        self.assertEqual(exit_code, 10)
        self.assertEqual(report["status"], "invalid")
        self.assertEqual(report["capture"]["reason"], "update directory: expected canonical step name")


if __name__ == "__main__":
    unittest.main()
