"""Evidence bundle integrity and CLI exit semantics, independent of core tests."""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from rl_fault_proxy.resilience.cli import main, replay_bundle, write_bundle
from rl_fault_proxy.resilience.scenarios import make_scenario
from rl_fault_proxy.resilience.simulator import run_scenario


class ResilienceCLITest(unittest.TestCase):
    def call(self, argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main([str(v) for v in argv])

    def test_bundle_replays_in_a_fresh_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run_scenario(make_scenario("sampler_exit", seed=23))
            write_bundle(result, root / "first")
            replay = replay_bundle(root / "first", root / "second")
            self.assertEqual(replay["replay"], "exact_match")
            self.assertEqual(replay["verdict"], "pass")
            for name in ("events.jsonl", "report.json", "scenario.json"):
                self.assertEqual((root / "first" / name).read_bytes(), (root / "second" / name).read_bytes())
            self.assertIn("virtual ticks", (root / "first/timeline.svg").read_text())

    def test_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            self.assertEqual(self.call(["run", "--out", out]), 0)
            before = (out / "manifest.json").read_bytes()
            self.assertEqual(self.call(["run", "--out", out]), 2)
            self.assertEqual((out / "manifest.json").read_bytes(), before)

    def test_tampered_artifact_rejected_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(self.call(["run", "--out", root / "run"]), 0)
            path = root / "run/report.json"
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "artifact mismatch"):
                replay_bundle(root / "run", root / "replay")
            self.assertFalse((root / "replay").exists())

    def test_recomputed_hash_does_not_hide_changed_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(self.call(["run", "--out", root / "run"]), 0)
            report_path = root / "run/report.json"
            report = json.loads(report_path.read_text())
            report["metrics"]["effective_updates"] += 1
            report_path.write_text(json.dumps(report))
            receipt_path = root / "run/manifest.json"
            receipt = json.loads(receipt_path.read_text())
            receipt["files"]["report.json"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
            receipt_path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "execution mismatch"):
                replay_bundle(root / "run", root / "replay")

    def test_source_identity_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(self.call(["run", "--out", root / "run"]), 0)
            path = root / "run/manifest.json"
            receipt = json.loads(path.read_text())
            receipt["source"]["sha256"] = "0" * 64
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "source/schema mismatch"):
                replay_bundle(root / "run", root / "replay")

    def test_seed_zero_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            self.assertEqual(self.call(["run", "--seed", "0", "--out", out]), 0)
            self.assertEqual(json.loads((out / "scenario.json").read_text())["seed"], 0)

    def test_campaign_has_actual_individual_bundles(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "campaign"
            self.assertEqual(self.call(["campaign", "--seeds", "2", "--scenarios", "normal", "sampler_exit", "--out", out]), 0)
            summary = json.loads((out / "campaign.json").read_text())
            self.assertEqual(len(summary["runs"]), 4)
            self.assertEqual(summary["origin"], "synthetic")
            for row in summary["runs"]:
                self.assertTrue((out / row["bundle"] / "events.jsonl").is_file())

    def test_invalid_campaign_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index, args in enumerate((["--seeds", "0"], ["--seeds", "65"], ["--scenarios", "normal", "normal"])):
                out = Path(tmp) / str(index)
                self.assertEqual(self.call(["campaign", *args, "--out", out]), 2)
                self.assertFalse(out.exists())

    def test_invalid_config_and_seed_override_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "scenario.json"
            config.write_text('{"name":"normal","name":"normal"}')
            self.assertEqual(self.call(["run", "--config", config, "--out", root / "duplicate"]), 2)
            config.write_text(json.dumps(make_scenario("normal")))
            self.assertEqual(self.call(["run", "--config", config, "--seed", "3", "--out", root / "override"]), 2)
            self.assertFalse((root / "override").exists())

    def test_uncovered_has_distinct_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = make_scenario("sampler_exit")
            config["max_ticks"] = 1
            path = root / "config.json"
            path.write_text(json.dumps(config))
            self.assertEqual(self.call(["run", "--config", path, "--out", root / "run"]), 3)
            self.assertEqual(json.loads((root / "run/report.json").read_text())["verdict"], "uncovered")

    def test_fault_sensitivity_through_real_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for scenario, unsafe in (("stale_completion", "disable_fencing"), ("weight_interrupt", "publish_before_ack")):
                out = root / scenario
                self.assertEqual(self.call(["run", "--scenario", scenario, "--unsafe-test", unsafe, "--out", out]), 1)
                report = json.loads((out / "report.json").read_text())
                self.assertEqual(report["origin"], "synthetic")
                self.assertEqual(report["unsafe"], unsafe)
                self.assertTrue(any(c["passed"] is False for c in report["checks"]))
