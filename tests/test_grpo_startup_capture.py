import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


# The launcher record shape comes from the first failed native A800 GRPO run.
_EXIT = "job_id\t42\nhead_srun\t1\nworker_srun\t137\nexit_code\t1\n"


class GrpoStartupCaptureTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.run = Path(temporary.name) / "job-42"
        self.capture = self.run / "update-capture"
        self.capture.mkdir(parents=True)
        (self.run / "driver-phase").write_text("train\n", encoding="utf-8")

    def diagnose(self, *args, directory=None, output="json", cwd=None):
        return subprocess.run(
            [sys.executable, "-m", "rl_fault_proxy", "diagnose", "--exit-policy", "ci",
             "--format", output, "capture", str(directory or self.run), *args],
            capture_output=True, text=True, check=False, cwd=cwd,
        )

    def test_exit_before_first_publication_reports_launcher_failure(self):
        (self.run / "exit.tsv").write_text(_EXIT, encoding="utf-8")
        result = self.diagnose()
        self.assertEqual(result.returncode, 10, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["run_id"], "42")
        self.assertEqual(report["check_status"], "blocked")
        self.assertEqual(report["observed_boundary"]["stage"], "launcher_before_publication")
        self.assertEqual(report["grpo_startup_capture"], {"driver_phase": "train", "launcher_exit_code": 1})
        self.assertEqual(report["source_sha256"]["exit.tsv"], hashlib.sha256(_EXIT.encode()).hexdigest())
        self.assertEqual(report["job_state"], "unknown")
        self.assertIsNone(report["root_cause"])
        text = self.diagnose(output="text")
        self.assertIn("job 42", text.stdout)
        self.assertIn("train", text.stdout)
        self.assertIn("train.log", text.stdout)

    def test_in_progress_directory_preserves_unknown_scheduler_state(self):
        result = self.diagnose()
        self.assertEqual(result.returncode, 20, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["check_status"], "awaiting_evidence")
        self.assertEqual(report["job_state"], "unknown")
        self.assertIsNone(report["grpo_startup_capture"]["launcher_exit_code"])
        self.assertIn("scheduler", report["next_action"]["detail"])

    def test_relative_directory_paths_keep_the_job_identity(self):
        (self.run / "exit.tsv").write_text(_EXIT, encoding="utf-8")
        for path in (".", "update-capture", "update-capture/.."):
            with self.subTest(path=path):
                result = self.diagnose(directory=path, cwd=self.run)
                self.assertEqual(result.returncode, 10, result.stderr)
                self.assertEqual(json.loads(result.stdout)["run_id"], "42")

    def test_success_without_publication_remains_missing_evidence(self):
        (self.run / "driver-phase").write_text("complete\n", encoding="utf-8")
        (self.run / "exit.tsv").write_text(
            "job_id\t42\nhead_srun\t0\nworker_srun\t0\nexit_code\t0\n", encoding="utf-8")
        result = self.diagnose()
        self.assertEqual(result.returncode, 20, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["observed_boundary"]["stage"], "publication_release")
        self.assertEqual(report["grpo_startup_capture"]["launcher_exit_code"], 0)

    def test_foreign_exit_record_and_explicit_job_do_not_attribute_failure(self):
        (self.run / "exit.tsv").write_text(_EXIT.replace("42", "43"), encoding="utf-8")
        for args in ((), ("--job-id", "43")):
            with self.subTest(args=args):
                result = self.diagnose(*args)
                self.assertEqual(result.returncode, 10, result.stderr)
                report = json.loads(result.stdout)
                self.assertEqual(report["observed_boundary"]["stage"], "scope_conflict")
                self.assertIsNone(report["grpo_startup_capture"]["launcher_exit_code"])

    def test_invalid_exit_receipt_cannot_fall_back_to_waiting(self):
        exit_path = self.run / "exit.tsv"
        for contents in (_EXIT.replace("head_srun", "job_id"), _EXIT.replace("\t137", "\tbad")):
            with self.subTest(contents=contents):
                exit_path.write_text(contents, encoding="utf-8")
                self.assertEqual(self.diagnose().returncode, 2)
        exit_path.unlink()
        exit_path.symlink_to(self.run / "absent")
        self.assertEqual(self.diagnose().returncode, 2)

    def test_release_marker_remains_owned_by_publication_adapter(self):
        marker = self.capture / "gate-0-healthy-verified-0.json"
        marker.write_text('{"job_id":"42"}\n', encoding="utf-8")
        result = self.diagnose(directory=self.capture)
        self.assertEqual(result.returncode, 20, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["adapter"], "grpo_restart_capture")
        self.assertIn("restart-release-1.json", report["capture_missing"])
        marker.write_text('{"job_id":"43"}\n', encoding="utf-8")
        result = self.diagnose(directory="update-capture", cwd=self.run)
        self.assertEqual(result.returncode, 10, result.stderr)
        self.assertEqual(json.loads(result.stdout)["observed_boundary"]["stage"], "scope_conflict")
        marker.write_text("{}\n", encoding="utf-8")
        self.assertEqual(self.diagnose().returncode, 2)

    def test_numbered_layout_remains_owned_by_existing_adapter(self):
        (self.capture / "update-00000007").mkdir()
        result = self.diagnose("--job-id", "42", "--step", "7")
        self.assertEqual(result.returncode, 20, result.stderr)
        self.assertEqual(json.loads(result.stdout)["adapter"], "launcher_update")
