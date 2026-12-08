import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from rl_fault_proxy.cli import main
from rl_fault_proxy.demo_events import create_demo


class EventsCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def cli(self, args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            result = main([str(arg) for arg in args])
        return result, output.getvalue()

    def test_healthy_partial_scope_and_verify(self):
        paths = create_demo(self.root / "source")
        out = self.root / "bundle"
        status, text = self.cli(["import-events", paths["manifest"], paths["trace"], "--out", out])
        self.assertEqual(status, 0)
        self.assertIn("synthetic", text)
        self.assertEqual({p.name for p in out.iterdir()}, {"manifest.json", "plan.json", "evidence.json",
                                                        "report.json", "report.md", "events-receipt.json"})
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["overall"], "uncovered")
        self.assertEqual(self.cli(["verify-events", out, "--source-trace", paths["trace"]])[0], 0)

    def test_late_nonfinite_preserves_fault_under_exposure_budget(self):
        paths = create_demo(self.root / "source", "late_nonfinite")
        out = self.root / "bundle"
        self.assertEqual(self.cli(["import-events", paths["manifest"], paths["trace"], "--out", out])[0], 1)
        report = json.loads((out / "report.json").read_text())
        evidence = json.loads((out / "evidence.json").read_text())
        self.assertEqual(report["overall"], "anomaly")
        self.assertEqual(evidence["cases"]["numeric"]["exposure"]["optimizer_updates"], 300)
        self.assertEqual(evidence["cases"]["numeric"]["metrics"]["train_nonfinite_count"][-2:], [1, 1])

    def test_stale_policy_and_tampering(self):
        paths = create_demo(self.root / "source", "stale_policy")
        out = self.root / "bundle"
        self.assertEqual(self.cli(["import-events", paths["manifest"], paths["trace"], "--out", out])[0], 1)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["overall"], "anomaly")
        self.assertEqual(self.cli(["verify-events", out, "--source-trace", paths["trace"]])[0], 0)
        (out / "report.md").write_text("tampered")
        self.assertEqual(self.cli(["verify-events", out, "--source-trace", paths["trace"]])[0], 2)
        self.assertEqual(self.cli(["import-events", paths["manifest"], paths["trace"], "--out", out])[0], 2)

    def test_trace_tamper_and_no_output_for_bad_input(self):
        paths = create_demo(self.root / "source")
        out = self.root / "bundle"
        self.assertEqual(self.cli(["import-events", paths["manifest"], paths["trace"], "--out", out])[0], 0)
        trace = paths["trace"]
        trace.write_text(trace.read_text().replace('"generated_tokens":8', '"generated_tokens":9', 1))
        self.assertEqual(self.cli(["verify-events", out, "--source-trace", trace])[0], 2)
        invalid = self.root / "new"
        self.assertEqual(self.cli(["import-events", paths["manifest"], self.root / "missing", "--out", invalid])[0], 2)
        self.assertFalse(invalid.exists())
