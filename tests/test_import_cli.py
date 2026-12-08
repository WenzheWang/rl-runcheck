"""CLI contracts for deterministic native JSON import and bundle verification."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from rl_fault_proxy.cli import main
from rl_fault_proxy.contracts import load_json
from rl_fault_proxy.demo_probe import create_demo


def call(*args):
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main([str(arg) for arg in args])
    return code, stdout.getvalue(), stderr.getvalue()


class ImportCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture = create_demo(self.root / "fixture", scenario="healthy")
        self.manifest = fixture["manifest"]
        self.spec = fixture["spec"]
        self.source = fixture["source_dir"]
        self.bundle = self.root / "bundle"

    def import_bundle(self):
        return call("import-probe", self.manifest, self.source, "--spec", self.spec,
                    "--out", self.bundle)

    def verify_bundle(self):
        return call("verify-import", self.bundle, "--source-run-dir", self.source)

    def test_import_and_verify_synthetic_bundle(self):
        code, output, err = self.import_bundle()
        self.assertEqual(code, 0, err)
        self.assertIn("(synthetic)", output)
        self.assertEqual(load_json(self.bundle / "manifest.json")["backend"], "import")
        report = load_json(self.bundle / "report.json")
        self.assertEqual(report["origin"], "synthetic")
        self.assertEqual(report["overall"], "uncovered")
        self.assertEqual([case["verdict"] for case in report["cases"]],
                         ["pass", "pass", "pass", "uncovered"])
        self.assertEqual({p.name for p in self.bundle.iterdir()},
                         {"manifest.json", "plan.json", "evidence.json", "report.json",
                          "report.md", "import-spec.json", "import-receipt.json"})
        code, output, err = self.verify_bundle()
        self.assertEqual(code, 0, err)
        status = json.loads(output)
        self.assertEqual(status["status"], "verified")
        self.assertEqual(status["scope"], "import integrity and deterministic reassessment only")
        self.assertGreater(status["artifact_count"], 0)
        self.assertEqual(self.import_bundle()[0], 2)  # Exclusive output directory.

    def test_source_mutation_rejected_even_if_saved_report_passes(self):
        self.assertEqual(self.import_bundle()[0], 0)
        source_file = self.source / "summary.json"
        source_file.write_bytes(source_file.read_bytes() + b" ")
        self.assertEqual(self.verify_bundle()[0], 2)

    def test_bundle_tampering_rejected(self):
        for name in ("plan.json", "evidence.json", "report.json", "import-spec.json",
                     "import-receipt.json", "report.md"):
            with self.subTest(name=name):
                self.bundle = self.root / name.replace(".", "-")
                self.assertEqual(self.import_bundle()[0], 0)
                path = self.bundle / name
                if name.endswith(".json"):
                    value = load_json(path)
                    value["tampered"] = True
                    path.write_text(json.dumps(value), encoding="utf-8")
                else:
                    path.write_text(path.read_text(encoding="utf-8") + "changed\n", encoding="utf-8")
                self.assertEqual(self.verify_bundle()[0], 2)

    def test_wrong_backend_or_missing_source_does_not_create_output(self):
        manifest = load_json(self.manifest)
        manifest["backend"] = "mock"
        wrong = self.root / "mock.json"
        wrong.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(call("import-probe", wrong, self.source, "--spec", self.spec,
                              "--out", self.bundle)[0], 2)
        self.assertFalse(self.bundle.exists())
        self.assertEqual(call("import-probe", self.manifest, self.root / "missing", "--spec", self.spec,
                              "--out", self.bundle)[0], 2)
        self.assertFalse(self.bundle.exists())


if __name__ == "__main__":
    unittest.main()
