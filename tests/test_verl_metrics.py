import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rl_fault_proxy.checks import assess
from rl_fault_proxy.contracts import ContractError, canonical_hash, load_json
from rl_fault_proxy.demo_verl import create_demo
from rl_fault_proxy.verl_metrics import import_verl_metrics, validate_spec


class VerlMetricsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        paths = create_demo(Path(temp.name) / "demo")
        self.manifest = load_json(paths["manifest"])
        self.spec = load_json(paths["spec"])
        self.log = paths["log"]

    def rows(self, rows):
        self.log.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))

    def train(self, step, **data):
        return {"step": step, "data": {"training/global_step": step,
                "actor/grad_norm": 1, "critic/rewards/mean": 0.5, **data}}

    def run_import(self):
        evidence, receipt = import_verl_metrics(self.manifest, self.log, self.spec)
        return evidence, receipt, assess(self.manifest, evidence)

    def test_healthy_and_no_inferred_exposure_or_rank_capability(self):
        evidence, receipt, report = self.run_import()
        self.assertEqual(receipt["accepted_train_records"], 4)
        self.assertEqual(receipt["ignored_nontraining_records"], 1)
        self.assertEqual(report["cases"][0]["verdict"], "pass")
        self.assertEqual(report["cases"][3]["verdict"], "uncovered")
        for record in evidence["cases"].values():
            self.assertEqual(record["exposure"], {})
            self.assertEqual(record["capabilities"], ["aggregate_scalar_metrics"])
            self.assertEqual(record["activated_conditions"], ["verl_file_metrics"])
        cases = list(evidence["cases"].values())
        self.assertIsNot(cases[0]["metrics"], cases[1]["metrics"])
        self.assertIsNot(cases[0]["metrics"]["grad_norm"], cases[1]["metrics"]["grad_norm"])

    def test_late_finite_gradient_fault_and_rising_reward(self):
        for case in self.manifest["cases"]:
            case["mode"] = "L"
        self.spec["mode"] = "L"
        self.spec["manifest_sha256"] = canonical_hash(self.manifest)
        self.spec["first_train_step"] = 301
        self.rows([self.train(301, **{"actor/grad_norm": 100,
                                      "critic/rewards/mean": 1.1}),
                   self.train(302, **{"critic/rewards/mean": 1.2})])
        evidence, receipt, report = self.run_import()
        self.assertEqual(receipt["first_observed_train_step"], 301)
        self.assertEqual(receipt["accepted_train_records"], 2)
        self.assertEqual(evidence["cases"]["gradient"]["metrics"]["grad_norm"], [100, 1])
        self.assertEqual(evidence["cases"]["reward"]["metrics"]["reward_mean"], [1.1, 1.2])
        self.assertEqual(report["cases"][1]["verdict"], "anomaly")
        self.assertEqual(evidence["cases"]["gradient"]["exposure"], {})

    def test_missing_null_and_validation_only_are_unknown(self):
        self.rows([self.train(1), self.train(2, **{"actor/grad_norm": None})])
        self.assertEqual(self.run_import()[2]["cases"][1]["verdict"], "unknown")
        self.rows([self.train(1), {"step": 2, "data": {"training/global_step": 2,
                                                  "critic/rewards/mean": 0.5}}])
        self.assertEqual(self.run_import()[0]["cases"]["gradient"]["metrics"]["grad_norm"], [1, None])
        self.rows([{"step": 0, "data": {"val/score": 1}}])
        evidence, receipt, report = self.run_import()
        self.assertEqual(receipt["accepted_train_records"], 0)
        self.assertEqual(receipt["first_observed_train_step"], None)
        self.assertEqual(evidence["cases"]["gradient"]["metrics"]["grad_norm"], [])
        self.assertEqual(report["cases"][1]["verdict"], "unknown")

    def test_gap_marks_all_scalar_series_incomplete_but_retains_fault(self):
        self.rows([self.train(1), self.train(3)])
        evidence, receipt, report = self.run_import()
        self.assertEqual(receipt["accepted_train_records"], 1)
        self.assertEqual(evidence["cases"]["gradient"]["metrics"]["grad_norm"], [1, None])
        self.assertEqual(report["cases"][1]["verdict"], "unknown")
        self.rows([self.train(1, **{"actor/grad_norm": 100}), self.train(3)])
        self.assertEqual(self.run_import()[2]["cases"][1]["verdict"], "anomaly")

    def test_duplicate_out_of_order_and_envelope_mismatch_stop_suffix(self):
        for bad in (self.train(1), self.train(0),
                    {"step": 2, "data": {"training/global_step": 3}}):
            self.rows([self.train(1), bad])
            evidence, receipt, _ = self.run_import()
            self.assertEqual(receipt["accepted_train_records"], 1)
            self.assertEqual(evidence["cases"]["gradient"]["metrics"]["grad_norm"], [1, None])
            self.assertTrue(receipt["issues"])

    def test_malformed_suffix_duplicate_keys_and_invalid_scalar(self):
        for bad in ('{"step":2,"step":2,"data":{}}\n',
                    '{"step":2,"data":{"training/global_step":2,"actor/grad_norm":NaN}}\n',
                    '{"step":2,"data":'):
            self.log.write_text(json.dumps(self.train(1)) + "\n" + bad)
            evidence, receipt, _ = self.run_import()
            self.assertEqual(receipt["accepted_train_records"], 1)
            self.assertTrue(receipt["issues"])
            self.assertEqual(evidence["cases"]["gradient"]["metrics"]["grad_norm"], [1, None])
        self.rows([self.train(1), self.train(2, **{"actor/grad_norm": True})])
        self.assertTrue(self.run_import()[1]["issues"])
        self.rows([self.train(1), self.train(2, **{"actor/grad_norm": []})])
        self.assertTrue(self.run_import()[1]["issues"])
        self.log.write_text(json.dumps(self.train(1)) + "\n" +
                            '{"step":2,"data":{"training/global_step":2,"actor/grad_norm":1e400}}\n')
        self.assertTrue(self.run_import()[1]["issues"])

    def test_invalid_spec_binding_and_lora_scope(self):
        self.assertIs(validate_spec(self.manifest, self.spec), self.spec)
        for field, value in (("first_train_step", True), ("mode", "F"), ("mapping_valid", 1)):
            bad = copy.deepcopy(self.spec)
            bad[field] = value
            with self.assertRaises(ContractError):
                validate_spec(self.manifest, bad)
        bad = copy.deepcopy(self.spec)
        bad["metrics"] = {"source_prefix_valid": "x"}
        with self.assertRaises(ContractError):
            validate_spec(self.manifest, bad)
        bad = copy.deepcopy(self.spec)
        bad["metrics"] = {"first": "actor/grad_norm", "second": "actor/grad_norm"}
        with self.assertRaises(ContractError):
            validate_spec(self.manifest, bad)
        bad = copy.deepcopy(self.spec)
        bad["manifest_sha256"] = "0" * 64
        with self.assertRaises(ContractError):
            validate_spec(self.manifest, bad)
        self.manifest["proxy"]["transforms"] = [{"kind": "lora", "parameters": {}}]
        with self.assertRaises(ContractError):
            validate_spec(self.manifest, self.spec)
        self.manifest["proxy"]["update_scope"] = "adapter_only"
        self.spec["manifest_sha256"] = canonical_hash(self.manifest)
        self.assertEqual(self.run_import()[0]["cases"]["gradient"]["exposure"], {})

    def test_symlink_nonregular_empty_and_line_limit(self):
        original = self.log.read_bytes()
        target = self.log.with_name("target.jsonl")
        target.write_bytes(original)
        self.log.unlink()
        self.log.symlink_to(target)
        with self.assertRaises(ContractError):
            self.run_import()
        self.log.unlink()
        self.log.mkdir()
        with self.assertRaises(ContractError):
            self.run_import()
        self.log.rmdir()
        self.log.write_bytes(b"")
        with self.assertRaises(ContractError):
            self.run_import()
        self.log.write_bytes(b"x" * (1024 * 1024 + 1))
        with self.assertRaises(ContractError):
            self.run_import()

    def test_bounded_byte_and_line_count_limits(self):
        self.log.write_bytes(b"{}\n{}\n")
        with patch("rl_fault_proxy.verl_metrics.MAX_BYTES", 4):
            with self.assertRaises(ContractError):
                self.run_import()
        with patch("rl_fault_proxy.verl_metrics.MAX_LINES", 1):
            with self.assertRaises(ContractError):
                self.run_import()


if __name__ == "__main__":
    unittest.main()
