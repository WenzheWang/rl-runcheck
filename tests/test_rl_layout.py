import copy
import json
from pathlib import Path
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.rl_layout import plan_layout


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/rl-layout.json"


class LayoutTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(EXAMPLE.read_text())

    def test_role_parallelism_and_colocation(self):
        result = plan_layout(self.spec)
        self.assertEqual(result["readiness"], "estimate_only_not_executed")
        self.assertEqual(result["budget_feasible_candidates"], ["shared-two-rank", "split-two-pools"])
        shared, split = result["candidates"]
        self.assertEqual(shared["devices"], 2)
        self.assertEqual(shared["pools"][0]["rank_peak_gib"], 38)
        self.assertEqual(split["devices"], 4)
        self.assertEqual(shared["roles"][0]["rank_count"], 2)  # EP overlaps DP.
        self.assertEqual(next(a for a in result["alignment"] if a["path"] == "model.experts")["state"], "different")

    def test_exact_trigger_and_missing_values(self):
        self.spec["surrogate"]["model"]["router_top_k"] = 1
        result = plan_layout(self.spec)
        self.assertFalse(result["budget_feasible_candidates"])
        self.assertIn("exact_trigger_not_preserved", result["candidates"][0]["reasons"])
        del self.spec["surrogate"]["model"]["router_top_k"]
        result = plan_layout(self.spec)
        self.assertIn("exact_trigger_unknown", result["candidates"][0]["reasons"])
        self.assertEqual(next(a for a in result["alignment"] if a["path"] == "model.router_top_k")["state"], "unknown")

    def test_budget_and_missing_local_model(self):
        self.spec["hardware"]["devices"] = 1
        self.spec["target"]["recipe"]["local_models"]["ref"] = True
        result = plan_layout(self.spec)
        reasons = result["candidates"][0]["reasons"]
        self.assertIn("device_budget_exceeded", reasons)
        self.assertIn("local_ref_model_role_missing", reasons)

    def test_moon_ep_rfc_cannot_claim_native_support(self):
        self.spec["hardware"]["backend"] = "ascend_npu"
        moon = {"implementation": "npu_rfc", "capability_evidence": "RFC only",
                "redundant_buffer_gib": 1, "backward_supported": False}
        self.spec["candidates"][0]["moon_ep"] = moon
        result = plan_layout(self.spec)
        reasons = next(c for c in result["candidates"] if c["id"] == "shared-two-rank")["reasons"]
        self.assertIn("npu_rfc_is_not_native_capability", reasons)
        self.assertIn("moon_ep_actor_backward_unverified", reasons)

    def test_moon_ep_rollout_only_does_not_require_actor_backward(self):
        self.spec["candidates"][0]["moon_ep"] = {
            "implementation": "cuda", "feature_role": "rollout",
            "capability_evidence": "rollout import and forward receipt",
            "redundant_buffer_gib": 1, "backward_supported": False,
        }
        result = plan_layout(self.spec)
        shared = next(c for c in result["candidates"] if c["id"] == "shared-two-rank")
        self.assertNotIn("moon_ep_actor_backward_unverified", shared["reasons"])
        self.assertNotIn("moon_ep_feature_role_unknown", shared["reasons"])
        self.assertEqual(shared["status"], "within_estimated_budget")

    def test_tp_ep_cp_shapes_and_ppo_critic_are_not_silently_feasible(self):
        cases = (("tp", 3, "actor_hidden_size_tp_not_divisible"),
                 ("ep", 3, "actor_experts_ep_not_divisible"),
                 ("cp", 3, "actor_context_cp_not_divisible"))
        for dimension, count, expected in cases:
            spec = copy.deepcopy(self.spec)
            actor = spec["candidates"][0]["roles"][0]
            actor[dimension] = count
            if dimension == "ep":
                actor["dp"] = 3
            result = plan_layout(spec)
            reasons = next(c for c in result["candidates"] if c["id"] == "shared-two-rank")["reasons"]
            self.assertIn(expected, reasons)
        self.spec["target"]["recipe"]["algorithm"] = "ppo"
        reasons = plan_layout(self.spec)["candidates"][0]["reasons"]
        self.assertIn("ppo_critic_role_missing", reasons)

    def test_invalid_model_shapes_rejected(self):
        spec = copy.deepcopy(self.spec)
        spec["surrogate"]["model"]["hidden_size"] = 2049
        with self.assertRaises(ContractError):
            plan_layout(spec)
        spec = copy.deepcopy(self.spec)
        spec["surrogate"]["model"]["router_top_k"] = 9
        with self.assertRaises(ContractError):
            plan_layout(spec)

    def test_weight_floor_is_explicitly_unknown_or_blocks_underbudgeted_model(self):
        result = plan_layout(self.spec)
        shared = next(c for c in result["candidates"] if c["id"] == "shared-two-rank")
        self.assertIsNone(shared["weight_model_lower_bound_gib"]["actor"])
        self.assertEqual(shared["backend_partition_support"], "unknown_not_executed")
        self.spec["surrogate"]["model"]["parameter_count"] = 20_000_000_000
        result = plan_layout(self.spec)
        shared = next(c for c in result["candidates"] if c["id"] == "shared-two-rank")
        self.assertIn("actor_model_memory_below_weight_floor", shared["reasons"])
        self.assertGreater(shared["weight_model_lower_bound_gib"]["actor"], 8)

    def test_uncovered_backend_is_unknown(self):
        self.spec["hardware"]["backend"] = "rocm"
        result = plan_layout(self.spec)
        self.assertFalse(result["budget_feasible_candidates"])
        self.assertTrue(all("backend_capability_unknown" in c["reasons"] for c in result["candidates"]))

    def test_reject_invalid_ep_and_nonfinite_or_boolean_memory(self):
        for changed in (3, True):
            spec = copy.deepcopy(self.spec)
            spec["candidates"][0]["roles"][0]["ep"] = changed
            with self.assertRaises(ContractError):
                plan_layout(spec)
        spec = copy.deepcopy(self.spec)
        spec["candidates"][0]["roles"][0]["memory_gib"]["model"] = float("inf")
        with self.assertRaises(ContractError):
            plan_layout(spec)


if __name__ == "__main__":
    unittest.main()
