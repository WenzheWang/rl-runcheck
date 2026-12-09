from pathlib import Path
import runpy
import unittest

from rl_fault_proxy.contracts import ContractError, load_json


CASE = Path(__file__).resolve().parents[1] / "examples/autorlbench-bucket-sync"
check = runpy.run_path(str(CASE / "check.py"))["check"]


class BucketSyncRegression(unittest.TestCase):
    def setUp(self):
        self.receipt = load_json(CASE / "receipt.json")

    def test_healthy_fault_and_repaired(self):
        result = check(self.receipt)
        self.assertEqual([arm["first_boundary"] for arm in result["arms"]], [None, "worker", None])
        self.assertEqual(result["arms"][1]["unloaded_parameters"], ["first.weight"])

    def test_omitted_wire_acknowledgement_refuses_worker_diagnosis(self):
        self.receipt["records"][1]["acknowledged"].pop(0)
        with self.assertRaisesRegex(ContractError, "two acknowledged buckets"):
            check(self.receipt)

    def test_inconsistent_initial_worker_refuses_cross_arm_comparison(self):
        healthy, _, repaired = self.receipt["records"]
        repaired["before"] = {name: "f" * 64 for name in healthy["before"]}
        with self.assertRaisesRegex(ContractError, "initial worker or publication payload"):
            check(self.receipt)

    def test_repair_requires_actual_worker_readback(self):
        repaired = self.receipt["records"][2]
        repaired["active"] = dict(repaired["before"])
        with self.assertRaisesRegex(ContractError, "active weights"):
            check(self.receipt)
