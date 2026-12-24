"""Exercise the release gate using synthetic receipts without a Mac dependency."""

from copy import deepcopy
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/macos_release_gate.py"
GATE = runpy.run_path(str(SCRIPT))
COMMIT = "a" * 40


class MacOSReleaseGateTests(unittest.TestCase):
    def setUp(self):
        staging = TemporaryDirectory()
        self.addCleanup(staging.cleanup)
        self.bundle = Path(staging.name) / "bundle"
        self.bundle.mkdir()
        self.evidence = Path(staging.name) / "macos"
        self.evidence.mkdir()
        self.wheel = self.bundle / "rl_fault_proxy-0.2.0rc3-py3-none-any.whl"
        self.wheel.write_bytes(b"test wheel bytes")
        identity = {"filename": self.wheel.name, "sha256": GATE["digest"](self.wheel)}
        self.build = {"schema": GATE["BUILD_SCHEMA"], "commit": COMMIT, "wheel": identity,
                      "replay_inputs": GATE["replay_inputs"]()}
        (self.bundle / GATE["BUILD_NAME"]).write_text(json.dumps(self.build), encoding="utf-8")
        self.summary = {
            "schema": "rl-runcheck-release-wheel-validation/v1",
            "status": "passed",
            "platform": {"system": "Darwin", "machine": "arm64", "platform": "macOS-26.5-arm64-arm-64bit"},
            "python": {"implementation": "CPython", "version": "3.12.10"},
            "install": {"offline": True, "no_dependencies": True, "isolated_venv": True},
            "wheel": {**identity, "expected_sha256": identity["sha256"]},
            "cases": [{"name": case, "expected": {"exit": code}, "observed": {"exit": code}}
                      for case, code in GATE["REQUIRED_EXITS"].items()],
        }
        self.write_receipt(self.summary)

    def write_receipt(self, summary, build=None):
        path = self.evidence / GATE["SUMMARY_NAME"]
        path.write_text(json.dumps(summary), encoding="utf-8")
        receipt = {"schema": GATE["RECEIPT_SCHEMA"], "build": self.build if build is None else build,
                   "summary_sha256": GATE["digest"](path)}
        (self.evidence / GATE["RECEIPT_NAME"]).write_text(json.dumps(receipt), encoding="utf-8")

    def test_cli_accepts_bound_offline_evidence(self):
        result = subprocess.run([sys.executable, "-I", str(SCRIPT), "check", "--commit", COMMIT,
                                 "--bundle", str(self.bundle), "--evidence", str(self.evidence)],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(COMMIT, result.stdout)

    def test_rejects_different_commit_or_wheel(self):
        with self.assertRaisesRegex(ValueError, "commit"):
            GATE["check"](self.bundle, self.evidence, "b" * 40)
        self.wheel.write_bytes(b"replacement under the same filename")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            GATE["check"](self.bundle, self.evidence, COMMIT)

    def test_rejects_missing_or_substituted_replay_inputs(self):
        with TemporaryDirectory() as staging:
            root = Path(staging)
            for relative in GATE["REPLAY_INPUTS"]:
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((SCRIPT.parents[1] / relative).read_bytes())
            with patch.dict(GATE["replay_inputs"].__globals__, {"ROOT": root}):
                GATE["check"](self.bundle, self.evidence, COMMIT)
                fixture = root / GATE["REPLAY_INPUTS"][-1]
                fixture.write_text("substituted fixture", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "replay inputs"):
                    GATE["check"](self.bundle, self.evidence, COMMIT)
                fixture.unlink()
                with self.assertRaises(FileNotFoundError):
                    GATE["check"](self.bundle, self.evidence, COMMIT)

    def test_rejects_missing_or_cross_bound_receipt_and_changed_summary(self):
        receipt = self.evidence / GATE["RECEIPT_NAME"]
        receipt.unlink()
        with self.assertRaises(FileNotFoundError):
            GATE["check"](self.bundle, self.evidence, COMMIT)
        self.write_receipt(self.summary, build={**self.build, "commit": "b" * 40})
        with self.assertRaisesRegex(ValueError, "does not bind"):
            GATE["check"](self.bundle, self.evidence, COMMIT)
        self.write_receipt(self.summary)
        (self.evidence / GATE["SUMMARY_NAME"]).write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "does not match its receipt"):
            GATE["check"](self.bundle, self.evidence, COMMIT)

    def test_rejects_wrong_platform_and_incomplete_or_failed_replay(self):
        for changes, error in (
            ({"platform": {**self.summary["platform"], "machine": "x86_64"}}, "ARM64"),
            ({"platform": {**self.summary["platform"], "platform": "macOS-15.7-arm64"}}, "macOS 26"),
            ({"install": {}}, "offline installation"),
            ({"cases": self.summary["cases"][:-1]}, "missing a required case"),
            ({"status": "failed"}, "did not pass"),
        ):
            with self.subTest(changes=changes):
                self.write_receipt({**self.summary, **changes})
                with self.assertRaisesRegex(ValueError, error):
                    GATE["check"](self.bundle, self.evidence, COMMIT)
        changed = deepcopy(self.summary)
        changed["cases"][0]["observed"]["exit"] = 10
        self.write_receipt(changed)
        with self.assertRaisesRegex(ValueError, "failed cases"):
            GATE["check"](self.bundle, self.evidence, COMMIT)


if __name__ == "__main__":
    unittest.main()
