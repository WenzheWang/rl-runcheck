"""Positionwise and admission checks for the CPU log-probability ablation audit."""

import copy
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.logprob_ablation import audit


def fixture():
    return {
        "schema_version": 1,
        "checkpoint_sha256": "a" * 64,
        "trajectory_sha256": "b" * 64,
        "repeat_max_abs": 0.00002,
        "arms": {
            "stock": {"prefill_minus_actor": [2.0, -4.0],
                      "decode_minus_actor": [3.0, -1.0]},
            "projection": {"prefill_minus_actor": [1.0, -2.0],
                           "decode_minus_actor": [2.0, -0.5]},
            "rmsnorm": {"prefill_minus_actor": [1.5, -3.0],
                        "decode_minus_actor": [2.5, -0.5]},
            "both": {"prefill_minus_actor": [0.75, -1.5],
                     "decode_minus_actor": [1.5, -0.25]},
        },
    }


class LogprobAblation(unittest.TestCase):
    def test_signed_metrics_and_subadditive_interaction(self):
        source = fixture()
        original = copy.deepcopy(source)
        result = audit(source)
        self.assertEqual(source, original)
        self.assertEqual(result["position_count"], 2)
        stock = result["arms"]["stock"]
        self.assertEqual(stock["prefill_actor"], {
            "signed_deltas": [2.0, -4.0], "max_abs": 4.0, "mean_abs": 3.0})
        self.assertEqual(stock["decode_actor"]["signed_deltas"], [3.0, -1.0])
        self.assertEqual(stock["decode_prefill"], {
            "signed_deltas": [1.0, 3.0], "max_abs": 3.0, "mean_abs": 2.0})
        prefill = result["comparisons"]["prefill_actor"]
        self.assertEqual(prefill["reductions"], {
            "projection": {"max_abs": 2.0, "mean_abs": 1.5},
            "rmsnorm": {"max_abs": 1.0, "mean_abs": 0.75},
            "both": {"max_abs": 2.5, "mean_abs": 1.875},
        })
        self.assertEqual(prefill["interaction_reduction"], {
            "max_abs": -0.5, "mean_abs": -0.375})
        self.assertEqual(prefill["signed_shifts_from_stock"]["projection"], [-1.0, 2.0])
        self.assertEqual(prefill["signed_interaction"], [0.25, -0.5])
        self.assertEqual(result["comparisons"]["decode_prefill"]
                         ["signed_shifts_from_stock"]["projection"], [0.0, -1.5])

    def test_worsening_arm_is_negative_reduction(self):
        source = fixture()
        source["arms"]["projection"]["prefill_minus_actor"] = [3.0, -5.0]
        result = audit(source)
        self.assertEqual(result["comparisons"]["prefill_actor"]
                         ["reductions"]["projection"],
                         {"max_abs": -1.0, "mean_abs": -1.0})

    def test_stale_or_invalid_aa_control(self):
        for value in (0.000020001, -0.1, float("nan"), float("inf"), True):
            source = fixture()
            source["repeat_max_abs"] = value
            with self.subTest(value=value), self.assertRaises(ContractError):
                audit(source)

    def test_missing_unpaired_or_malformed_dimensions(self):
        cases = []
        source = fixture()
        del source["arms"]["both"]
        cases.append(source)
        source = fixture()
        del source["arms"]["rmsnorm"]["decode_minus_actor"]
        cases.append(source)
        source = fixture()
        source["arms"]["projection"]["decode_minus_actor"] = [1.0]
        cases.append(source)
        source = fixture()
        source["arms"]["stock"]["prefill_minus_actor"] = []
        cases.append(source)
        source = fixture()
        source["arms"]["stock"]["prefill_minus_actor"] = [1.0, None]
        cases.append(source)
        source = fixture()
        source["arms"]["stock"]["decode_minus_actor"] = [1.0, float("inf")]
        cases.append(source)
        source = fixture()
        source["checkpoint_sha256"] = "A" * 64
        cases.append(source)
        source = fixture()
        source["schema_version"] = True
        cases.append(source)
        for source in cases:
            with self.subTest(source=source), self.assertRaises(ContractError):
                audit(source)


if __name__ == "__main__":
    unittest.main()
