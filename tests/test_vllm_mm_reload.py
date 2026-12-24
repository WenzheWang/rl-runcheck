import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.diagnostic_evidence import capture_evidence
from rl_fault_proxy.vllm_mm_reload import FILENAME


CASES = Path(__file__).resolve().parents[1] / "examples" / "vllm-mm-reload"


class MultimodalReloadTests(unittest.TestCase):
    def test_capture_cli_and_exit_codes(self):
        cases = {
            "healthy": (0, "worker_observed", None, "completed", 32),
            "fault": (10, "blocked", "first_request", "not_called", None),
            "missing": (20, "awaiting_evidence", "encoder_cache_reset", None, None),
        }
        for case, (code, status, stage, reset, tokens) in cases.items():
            with self.subTest(case=case):
                args = ["diagnose", "--exit-policy", "ci", "capture", str(CASES / case)]
                run = subprocess.run([sys.executable, "-m", "rl_fault_proxy", *args],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, code, run.stderr)
                result = json.loads(run.stdout)
                self.assertEqual(result["adapter"], "vllm_mm_reload")
                self.assertEqual(result["check_status"], status)
                self.assertEqual((result["observed_boundary"] or {}).get("stage"), stage)
                self.assertIsNone(result["root_cause"])
                summary = result["vllm_mm_reload"]
                self.assertEqual(summary["weight_reload"], "completed")
                self.assertEqual(summary["prefix_cache_reset"], "completed")
                self.assertEqual(summary["encoder_cache_reset"], reset)
                self.assertEqual(summary["first_request_returned_tokens"], tokens)
                self.assertIs(summary["matches_before"], True if case == "healthy" else None)
                if case == "fault":
                    self.assertEqual(summary["first_request_error"], "encoder_cache_miss")
                if case == "missing":
                    self.assertEqual(result["capture_missing"], ["encoder_cache_reset", "first_request_terminal"])

    def test_human_output_names_the_three_boundaries(self):
        run = subprocess.run([sys.executable, "-m", "rl_fault_proxy", "diagnose", "--format", "text",
                              "capture", str(CASES / "fault")], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("Weight reload RPC: completed", run.stdout)
        self.assertIn("Explicit encoder-cache reset: not_called", run.stdout)
        self.assertIn("First repeated request: failed", run.stdout)
        self.assertIn("First request error: encoder_cache_miss", run.stdout)
        self.assertNotIn("returned tokens: 0", run.stdout)

    def test_rejects_other_job_and_grpo_step(self):
        with self.assertRaisesRegex(ContractError, "different job"):
            capture_evidence(CASES / "healthy", "a800-mm-fault")
        with self.assertRaisesRegex(ContractError, "without a GRPO step"):
            capture_evidence(CASES / "healthy", step=1)

    def test_failures_and_missing_evidence_stay_separate(self):
        receipt = json.loads((CASES / "fault" / FILENAME).read_text())
        with TemporaryDirectory() as directory:
            path = Path(directory)
            file = path / FILENAME
            receipt["stages"].pop("encoder_cache_reset")
            file.write_text(json.dumps(receipt))
            result = capture_evidence(path)
            self.assertEqual(result["check_status"], "blocked")
            self.assertEqual(result["capture_missing"], ["encoder_cache_reset"])
            receipt["stages"]["weight_reload"] = "failed"
            file.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ContractError, "observed after weight_reload failed"):
                capture_evidence(path)
            receipt["stages"] = {"weight_reload": "failed"}
            file.write_text(json.dumps(receipt))
            result = capture_evidence(path)
            self.assertEqual(result["observed_boundary"]["stage"], "weight_reload")
            self.assertNotIn("capture_missing", result)
            receipt["stages"] = {"weight_reload": "completed", "prefix_cache_reset": "completed",
                                 "encoder_cache_reset": "failed"}
            file.write_text(json.dumps(receipt))
            result = capture_evidence(path)
            self.assertEqual(result["observed_boundary"]["stage"], "encoder_cache_reset")


if __name__ == "__main__":
    unittest.main()
