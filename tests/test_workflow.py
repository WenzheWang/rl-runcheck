import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rl_fault_proxy.backends import MockBackend
from rl_fault_proxy.checks import assess
from rl_fault_proxy.contracts import ContractError, canonical_hash, load_json, validate_manifest
from rl_fault_proxy.planner import make_plan


ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.manifest = load_json(ROOT / "examples/mock-healthy.json")
        self.evidence = MockBackend().execute(self.manifest)

    def test_plan_is_declarative_and_bound(self):
        plan = make_plan(self.manifest)
        self.assertEqual(plan["manifest_sha256"], canonical_hash(self.manifest))
        self.assertEqual(plan["candidate_transforms"], self.manifest["proxy"]["transforms"])
        self.assertEqual([x["mode"] for x in plan["cases"]], ["F", "L"])

    def test_healthy_and_late_failure(self):
        healthy = assess(self.manifest, self.evidence)
        self.assertEqual(healthy["overall"], "pass")
        self.assertEqual(healthy["checker_id"], "rl-fault-proxy/0.1.0")
        self.assertEqual(healthy["evidence_sha256"], canonical_hash(self.evidence))
        late = assess(self.manifest, MockBackend("late_failure").execute(self.manifest))
        self.assertEqual(late["overall"], "anomaly")
        self.assertEqual(late["cases"][1]["verdict"], "anomaly")

    def test_late_failure_large_finite_bound(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["cases"][1]["checks"][0]["max"] = 1e20
        evidence = MockBackend("late_failure").execute(manifest)
        self.assertGreater(evidence["cases"]["late-online"]["metrics"]["policy_divergence"][0], 1e20)
        self.assertEqual(assess(manifest, evidence)["overall"], "anomaly")

    def test_missing_skipped_and_invalid_mapping_never_pass(self):
        for mutation in ("missing", "skipped", "mapping"):
            evidence = copy.deepcopy(self.evidence)
            if mutation == "missing":
                del evidence["cases"]["fixed-trajectory"]
            elif mutation == "skipped":
                evidence["cases"]["fixed-trajectory"]["skipped"] = True
            else:
                evidence["cases"]["fixed-trajectory"]["mapping_valid"] = False
            self.assertEqual(assess(self.manifest, evidence)["overall"], "unknown")

    def test_conditions_capabilities_and_exposure(self):
        for key, value in (("activated_conditions", []), ("capabilities", []), ("exposure", {})):
            evidence = copy.deepcopy(self.evidence)
            evidence["cases"]["fixed-trajectory"][key] = value
            self.assertEqual(assess(self.manifest, evidence)["cases"][0]["verdict"], "uncovered")

    def test_metric_observations_all_checked_and_missing(self):
        evidence = copy.deepcopy(self.evidence)
        evidence["cases"]["fixed-trajectory"]["metrics"]["loss_delta"] = [0, 0.3]
        evidence["cases"]["fixed-trajectory"]["exposure"] = {}
        self.assertEqual(assess(self.manifest, evidence)["cases"][0]["verdict"], "anomaly")
        evidence["cases"]["fixed-trajectory"]["metrics"]["loss_delta"] = [0, None]
        self.assertEqual(assess(self.manifest, evidence)["cases"][0]["verdict"], "unknown")

    def test_adapter_only_cannot_claim_backbone_coverage(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["proxy"]["update_scope"] = "adapter_only"
        manifest["proxy"]["transforms"] = [{"kind": "lora", "parameters": {"rank": 8}}]
        evidence = MockBackend().execute(manifest)
        self.assertEqual(assess(manifest, evidence)["cases"][0]["verdict"], "uncovered")
        self.assertEqual(assess(manifest, evidence)["cases"][1]["verdict"], "uncovered")
        manifest["proxy"]["update_scope"] = "full_parameter"
        with self.assertRaises(ContractError):
            validate_manifest(manifest)

    def test_provenance_errors(self):
        for field, value in (("run_id", "wrong"), ("manifest_sha256", "wrong")):
            evidence = copy.deepcopy(self.evidence)
            evidence[field] = value
            with self.assertRaises(ContractError):
                assess(self.manifest, evidence)
        evidence = copy.deepcopy(self.evidence)
        evidence["cases"]["extra"] = evidence["cases"]["fixed-trajectory"]
        with self.assertRaises(ContractError):
            assess(self.manifest, evidence)
        evidence = copy.deepcopy(self.evidence)
        evidence["origin"] = "imported"
        self.assertIn("not authenticated", assess(self.manifest, evidence)["limitations"][0])

    def test_nonfinite_and_duplicate_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            for body in ('{"a": NaN}', '{"a": 1, "a": 2}'):
                path.write_text(body)
                with self.assertRaises(ContractError):
                    load_json(path)
        evidence = copy.deepcopy(self.evidence)
        evidence["cases"]["fixed-trajectory"]["metrics"]["loss_delta"] = [float("nan")]
        with self.assertRaises(ContractError):
            assess(self.manifest, evidence)

    def test_cli_lifecycle_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "selected.json"
            alternate = copy.deepcopy(self.manifest)
            alternate["run_id"] = "selected-run"
            manifest.write_text(json.dumps(alternate))
            def call(*args):
                env = os.environ.copy()
                env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
                return subprocess.run([sys.executable, "-m", "rl_fault_proxy", *map(str, args)],
                                      cwd=ROOT, env=env, capture_output=True, text=True)
            planned = call("plan", manifest, "--out", root / "plan")
            self.assertEqual(planned.returncode, 0, planned.stderr)
            self.assertIn("planned", planned.stdout)
            self.assertFalse((root / "plan/report.json").exists())
            self.assertEqual(call("plan", manifest, "--out", root / "plan").returncode, 2)
            run = call("run", manifest, "--out", root / "run", "--scenario", "late_failure")
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertIn("anomaly (synthetic)", run.stdout)
            self.assertEqual(load_json(root / "run/report.json")["run_id"], "selected-run")
            assessed = call("assess", manifest, root / "run/evidence.json", "--out", root / "assessed")
            self.assertEqual(assessed.returncode, 1, assessed.stderr)
            self.assertTrue((root / "assessed/report.md").exists())
            self.assertNotIn("Traceback", call("assess", manifest, root / "missing.json", "--out", root / "bad").stderr)


if __name__ == "__main__":
    unittest.main()
