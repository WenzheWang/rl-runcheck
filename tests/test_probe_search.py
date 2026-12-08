"""Boundary tests for bounded diagnostic probe selection."""

import copy
import json
import unittest

from rl_fault_proxy.contracts import ContractError, canonical_hash
from rl_fault_proxy.probe_search import evaluate, fit


def matrix(split="development"):
    prefix = "d" if split == "development" else "h"
    return {"schema_version": 1, "task_id": "fault-a", "split": split,
            "cost_unit": "probe_calls",
            "probes": [{"id": "a", "cost": 2}, {"id": "b", "cost": 1},
                       {"id": "c", "cost": 1}],
            "cases": [{"id": prefix + "1", "group_id": prefix + "g1", "truth": "fault",
                       "outcomes": {"a": "alert", "b": "unknown", "c": "clear"}},
                      {"id": prefix + "2", "group_id": prefix + "g2", "truth": "healthy",
                       "outcomes": {"a": "clear", "b": "clear", "c": "clear"}}]}


class ProbeSearchTests(unittest.TestCase):
    def test_minimum_cost_and_frozen_heldout(self):
        dev = matrix()
        result = fit(dev)
        self.assertEqual(result["status"], "optimal")
        self.assertEqual(result["selected_probes"], ["a"])
        self.assertEqual(result["total_cost"], 2)
        self.assertEqual(result["case_comparisons"], result["plans_considered"] * 2)
        assessed = evaluate(dev, result, matrix("heldout"))
        self.assertEqual(assessed["status"], "passed_heldout")
        self.assertEqual(assessed["next_step"], "requires_target_device")
        self.assertEqual(assessed["frozen_fit_sha256"], canonical_hash(result))
        self.assertEqual(assessed["training_sha256"], result["training_sha256"])
        self.assertEqual(assessed["selected_probes"], result["selected_probes"])
        self.assertEqual(assessed["total_cost"], result["total_cost"])

    def test_tie_break_count_then_id(self):
        dev = matrix()
        dev["cases"][0]["outcomes"]["b"] = "alert"
        dev["cases"][0]["outcomes"]["c"] = "alert"
        result = fit(dev)
        self.assertEqual(result["selected_probes"], ["b"])
        self.assertEqual(result["total_cost"], 1)

    def test_budget_exhaustion_and_exhaustive_no_solution(self):
        dev = matrix()
        self.assertEqual(fit(dev, max_plans=1)["status"], "budget_exhausted")
        dev["cases"][0]["outcomes"] = {"a": "clear", "b": "clear", "c": "clear"}
        self.assertEqual(fit(dev)["status"], "no_solution")

    def test_heldout_unknown_or_error_blocks(self):
        dev, held = matrix(), matrix("heldout")
        held["cases"][0]["outcomes"]["a"] = "unknown"
        result = evaluate(dev, fit(dev), held)
        self.assertEqual(result["status"], "failed_heldout")
        self.assertEqual(result["heldout_effect"]["unknown"], 1)
        self.assertEqual(result["next_step"], "return_to_development")
        self.assertEqual(result["frozen_fit_sha256"], canonical_hash(fit(dev)))
        self.assertEqual(result["training_sha256"], fit(dev)["training_sha256"])
        self.assertEqual(result["selected_probes"], ["a"])

    def test_non_evaluable_next_steps_and_binding(self):
        dev, held = matrix(), matrix("heldout")
        exhausted = fit(dev, max_plans=1)
        assessed = evaluate(dev, exhausted, held)
        self.assertEqual(assessed["status"], "not_evaluable")
        self.assertEqual(assessed["next_step"], "increase_search_budget")
        self.assertEqual(assessed["frozen_fit_sha256"], canonical_hash(exhausted))
        self.assertEqual(assessed["training_sha256"], exhausted["training_sha256"])
        self.assertEqual(assessed["selected_probes"], [])
        self.assertIsNone(assessed["total_cost"])
        dev["cases"][0]["outcomes"] = {"a": "clear", "b": "clear", "c": "clear"}
        infeasible = fit(dev)
        assessed = evaluate(dev, infeasible, held)
        self.assertEqual(assessed["status"], "not_evaluable")
        self.assertEqual(assessed["next_step"], "return_to_development")
        self.assertEqual(assessed["frozen_fit_sha256"], canonical_hash(infeasible))

    def test_tampering_and_leakage_rejected(self):
        dev, held = matrix(), matrix("heldout")
        frozen = fit(dev)
        altered = copy.deepcopy(frozen)
        altered["selected_probes"] = ["a", "c"]
        with self.assertRaises(ContractError):
            evaluate(dev, altered, held)
        altered = copy.deepcopy(frozen)
        altered["schema_version"] = True
        with self.assertRaises(ContractError):
            evaluate(dev, altered, held)
        held["cases"][0]["group_id"] = dev["cases"][0]["group_id"]
        with self.assertRaises(ContractError):
            evaluate(dev, frozen, held)
        held = matrix("heldout")
        held["probes"][0]["cost"] = 3
        with self.assertRaises(ContractError):
            evaluate(dev, frozen, held)

    def test_malformed_inputs_rejected(self):
        dev = matrix()
        for value in (0, True, 65536):
            with self.subTest(max_plans=value), self.assertRaises(ContractError):
                fit(dev, max_plans=value)
        variants = []
        altered = copy.deepcopy(dev)
        altered["probes"][0]["cost"] = True
        variants.append(altered)
        altered = copy.deepcopy(dev)
        altered["cases"][0]["outcomes"].pop("b")
        variants.append(altered)
        altered = copy.deepcopy(dev)
        altered["probes"] = [{"id": str(i), "cost": 1} for i in range(17)]
        variants.append(altered)
        altered = copy.deepcopy(dev)
        altered["cases"][0]["outcomes"]["a"] = float("nan")
        variants.append(altered)
        for altered in variants:
            with self.assertRaises(ContractError):
                fit(altered)
        raw = json.dumps(dev).replace('"task_id": "fault-a"', '"task_id": "fault-a", "task_id": "other"')
        with self.assertRaises(ContractError):
            fit(raw)


if __name__ == "__main__":
    unittest.main()
