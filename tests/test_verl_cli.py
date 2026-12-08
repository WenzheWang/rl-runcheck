import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from rl_fault_proxy.cli import main
from rl_fault_proxy.demo_verl import create_demo


class VerlCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def cli(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            status = main([str(arg) for arg in args])
        return status, output.getvalue()

    def import_demo(self, scenario="healthy"):
        paths = create_demo(self.root / "source", scenario)
        bundle = self.root / "bundle"
        result = self.cli("import-verl", paths["manifest"], paths["log"], "--spec", paths["spec"], "--out", bundle)
        return paths, bundle, result

    def test_scenarios_and_conservative_scope(self):
        for scenario, expected, overall in (("healthy", 0, "uncovered"), ("late_gradient", 1, "anomaly"),
                                            ("null_gradient", 0, "unknown"), ("damaged_suffix", 0, "unknown")):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as tmp:
                paths = create_demo(Path(tmp) / "source", scenario)
                out = Path(tmp) / "bundle"
                status, text = self.cli("import-verl", paths["manifest"], paths["log"], "--spec", paths["spec"], "--out", out)
                self.assertEqual(status, expected, text)
                self.assertIn("synthetic", text)
                report = json.loads((out / "report.json").read_text())
                evidence = json.loads((out / "evidence.json").read_text())
                self.assertEqual(report["overall"], overall)
                cases = {case["id"]: case for case in report["cases"]}
                for case in ("online-cycle-unobserved", "full-optimizer-unobserved"):
                    self.assertEqual(cases[case]["verdict"], "uncovered")
                self.assertEqual(cases["optimizer-budget-unobserved"]["verdict"],
                                 "unknown" if scenario == "damaged_suffix" else "uncovered")
                self.assertEqual(evidence["cases"]["gradient"]["exposure"], {})
                self.assertEqual(self.cli("verify-verl", out, "--source-log", paths["log"])[0], 0)
                self.assertTrue(any("optimizer" in value.lower() for value in report["limitations"]))

    def test_bundle_layout_and_no_overwrite(self):
        paths, bundle, (status, text) = self.import_demo()
        self.assertEqual(status, 0, text)
        self.assertEqual({p.name for p in bundle.iterdir()}, {"manifest.json", "plan.json", "evidence.json",
                                                            "report.json", "report.md", "verl-spec.json", "verl-receipt.json"})
        before = {p.name: p.read_bytes() for p in bundle.iterdir()}
        self.assertEqual(self.cli("import-verl", paths["manifest"], paths["log"], "--spec", paths["spec"], "--out", bundle)[0], 2)
        self.assertEqual(before, {p.name: p.read_bytes() for p in bundle.iterdir()})

    def test_source_byte_change_detected_and_restoration_verified(self):
        paths, bundle, _ = self.import_demo()
        original = paths["log"].read_bytes()
        paths["log"].write_bytes(original + b" ")
        status, text = self.cli("verify-verl", bundle, "--source-log", paths["log"])
        self.assertEqual(status, 2)
        self.assertIn("verl bundle mismatch", text)
        paths["log"].write_bytes(original)
        self.assertEqual(self.cli("verify-verl", bundle, "--source-log", paths["log"])[0], 0)

    def test_saved_artifact_tampering(self):
        paths, bundle, _ = self.import_demo()
        for name in ("manifest.json", "plan.json", "evidence.json", "report.json", "verl-spec.json", "verl-receipt.json", "report.md"):
            with self.subTest(name=name):
                target = bundle / name
                original = target.read_bytes()
                target.write_text("{}" if target.suffix == ".json" else "tampered", encoding="utf-8")
                self.assertEqual(self.cli("verify-verl", bundle, "--source-log", paths["log"])[0], 2)
                target.write_bytes(original)

    def test_invalid_spec_creates_no_output(self):
        paths = create_demo(self.root / "source")
        spec = json.loads(paths["spec"].read_text())
        spec["manifest_sha256"] = "0" * 64
        paths["spec"].write_text(json.dumps(spec))
        out = self.root / "bundle"
        status, text = self.cli("import-verl", paths["manifest"], paths["log"], "--spec", paths["spec"], "--out", out)
        self.assertEqual(status, 2)
        self.assertNotIn("Traceback", text)
        self.assertFalse(out.exists())

    def test_invalid_demo_does_not_create_directory(self):
        with self.assertRaises(ValueError):
            create_demo(self.root / "bad", "not-supported")
        self.assertFalse((self.root / "bad").exists())
