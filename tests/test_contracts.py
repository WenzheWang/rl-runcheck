"""Negative controls for the public manifest/evidence boundary."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from rl_fault_proxy.contracts import ContractError, load_json, validate_manifest
from rl_fault_proxy.backends import MockBackend
from rl_fault_proxy.checks import assess


class ManifestContracts(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((Path(__file__).resolve().parents[1] /
                                    "examples/mock-healthy.json").read_text())

    def test_unknown_fields_fail_closed(self):
        self.manifest["reward_is_rising"] = True
        with self.assertRaises(ContractError):
            validate_manifest(self.manifest)

    def test_enum_structural_type_errors_are_contract_errors(self):
        for field in ("backend",):
            for value in ([], {}, None, False):
                with self.subTest(field=field, value=value):
                    m = copy.deepcopy(self.manifest)
                    m[field] = value
                    with self.assertRaises(ContractError):
                        validate_manifest(m)
        for value in ([], {}, None):
            m = copy.deepcopy(self.manifest)
            m["cases"][0]["mode"] = value
            with self.assertRaises(ContractError):
                validate_manifest(m)

    def test_nonfinite_threshold_and_boolean_count_rejected(self):
        m = copy.deepcopy(self.manifest)
        m["cases"][0]["checks"][0]["max"] = float("inf")
        with self.assertRaises(ContractError):
            validate_manifest(m)
        m = copy.deepcopy(self.manifest)
        m["cases"][0]["min_exposure"] = {"optimizer_updates": True}
        with self.assertRaises(ContractError):
            validate_manifest(m)

    def test_fractional_update_count_rejected(self):
        self.manifest["cases"][0]["min_exposure"] = {"optimizer_updates": 1.5}
        with self.assertRaises(ContractError):
            validate_manifest(self.manifest)

    def test_duplicate_json_and_constants_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            for content in ('{"schema_version":1,"schema_version":1}',
                            '{"metric":NaN}', '{"metric":Infinity}'):
                path.write_text(content)
                with self.assertRaises(ContractError):
                    load_json(path)

    def test_healthy_mock_preserves_subnormal_closed_interval(self):
        check = self.manifest["cases"][0]["checks"][0]
        check["min"] = check["max"] = 5e-324
        evidence = MockBackend().execute(self.manifest)
        self.assertEqual(assess(self.manifest, evidence)["overall"], "pass")


if __name__ == "__main__":
    unittest.main()
