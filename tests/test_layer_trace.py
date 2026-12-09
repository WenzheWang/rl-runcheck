"""Focused contract tests for positionwise layer trace receipts."""

import unittest

from rl_fault_proxy.contracts import ContractError, canonical_hash
from rl_fault_proxy.layer_trace import audit


def fixture():
    spec = {"schema_version": 1, "checkpoint_sha256": "a" * 64,
            "trajectory_sha256": "b" * 64, "positions": 2,
            "stages": ["embed", "block", "head"], "absolute_tolerance": 0.01}
    pairs = {name: [{"stage": stage, "position_max_abs": [0.0, 0.0]}
                    for stage in spec["stages"]]
             for name in ("prefill_decode", "prefill_actor", "decode_actor")}
    evidence = {"schema_version": 1, "spec_sha256": canonical_hash(spec),
                "pairs": pairs, "controls": []}
    return spec, evidence


def control(stage="block", position=1, observed=0.2):
    return {"stage": stage, "position": position, "changed_variable": "kernel_mode",
            "shared_input_max_abs": 0.0, "observed_output_max_abs": observed,
            "replayed_output_max_abs": observed,
            "prefill_replay_residual": 0.0, "decode_replay_residual": 0.0}


class LayerTraceTests(unittest.TestCase):
    def test_aligned_and_first_divergence(self):
        spec, evidence = fixture()
        self.assertEqual(audit(spec, evidence)["status"], "aligned")
        evidence["pairs"]["prefill_decode"][1]["position_max_abs"][1] = 0.2
        evidence["pairs"]["prefill_decode"][2]["position_max_abs"][0] = 0.3
        result = audit(spec, evidence)
        self.assertEqual(result["status"], "divergence_unresolved")
        self.assertEqual(result["pairs"]["prefill_decode"]["first_divergence"],
                         {"stage": "block", "positions": [1], "max_abs": 0.2})
        self.assertEqual(result["pairs"]["prefill_decode"]["first_divergence_by_position"],
                         [{"stage": "head", "max_abs": 0.3}, {"stage": "block", "max_abs": 0.2}])
        self.assertIsNone(result["pairs"]["decode_actor"]["first_divergence"])

    def test_same_stage_control_reproduces_selected_position(self):
        spec, evidence = fixture()
        evidence["pairs"]["prefill_decode"][1]["position_max_abs"][1] = 0.2
        evidence["controls"].append(control())
        result = audit(spec, evidence)
        self.assertEqual(result["status"], "divergence_reproduced")
        self.assertEqual(result["controls"][0]["status"], "reproduced")
        self.assertEqual(result["controls"][0]["reasons"], [])

    def test_hf_pair_can_diverge_earlier_without_invalidating_control(self):
        spec, evidence = fixture()
        evidence["pairs"]["prefill_actor"][0]["position_max_abs"][1] = 0.5
        evidence["pairs"]["prefill_decode"][1]["position_max_abs"][1] = 0.2
        evidence["controls"].append(control())
        self.assertEqual(audit(spec, evidence)["controls"][0]["status"], "reproduced")

    def test_stale_and_cross_stage_controls_are_inconclusive(self):
        spec, evidence = fixture()
        evidence["pairs"]["prefill_decode"][0]["position_max_abs"][1] = 0.1
        evidence["pairs"]["prefill_decode"][1]["position_max_abs"][1] = 0.2
        evidence["controls"].append(control())
        self.assertEqual(audit(spec, evidence)["controls"][0]["status"], "inconclusive")
        evidence["pairs"]["prefill_decode"][0]["position_max_abs"][1] = 0
        evidence["controls"][0]["shared_input_max_abs"] = 0.001
        self.assertEqual(audit(spec, evidence)["controls"][0]["status"], "inconclusive")
        evidence["controls"][0]["shared_input_max_abs"] = 0
        evidence["controls"][0]["replayed_output_max_abs"] = 0.1
        self.assertEqual(audit(spec, evidence)["controls"][0]["status"], "inconclusive")

    def test_replay_residual_and_observed_binding(self):
        spec, evidence = fixture()
        evidence["pairs"]["prefill_decode"][1]["position_max_abs"][1] = 0.2
        evidence["controls"].append(control())
        evidence["controls"][0]["prefill_replay_residual"] = 0.02
        self.assertEqual(audit(spec, evidence)["controls"][0]["status"], "inconclusive")
        evidence["controls"][0]["prefill_replay_residual"] = 0.005
        evidence["controls"][0]["replayed_output_max_abs"] = 0.204
        self.assertEqual(audit(spec, evidence)["controls"][0]["status"], "reproduced")
        evidence["controls"][0]["observed_output_max_abs"] = 0.3
        with self.assertRaisesRegex(ContractError, "observed_output_max_abs"):
            audit(spec, evidence)

    def test_malformed_unpaired_and_misbound_receipts_rejected(self):
        mutations = [
            lambda s, e: e["pairs"].pop("decode_actor"),
            lambda s, e: e["pairs"]["prefill_decode"][1]["position_max_abs"].pop(),
            lambda s, e: e["pairs"]["prefill_decode"][1].__setitem__("stage", "head"),
            lambda s, e: e["pairs"]["prefill_decode"][0]["position_max_abs"].__setitem__(0, float("nan")),
            lambda s, e: e["controls"].append(control(position=True)),
            lambda s, e: e["controls"].append(control(position=2)),
            lambda s, e: e["controls"].append(control(stage="unknown")),
            lambda s, e: e["controls"].append(control(observed=0.2)),
            lambda s, e: e.__setitem__("spec_sha256", "c" * 64),
            lambda s, e: s.__setitem__("stages", ["embed", "embed"]),
            lambda s, e: s.__setitem__("positions", True),
        ]
        for index, mutation in enumerate(mutations):
            with self.subTest(index=index):
                spec, evidence = fixture()
                mutation(spec, evidence)
                with self.assertRaises(ContractError):
                    audit(spec, evidence)

    def test_no_difference_control_does_not_create_divergence(self):
        spec, evidence = fixture()
        evidence["controls"].append(control(observed=0.0))
        result = audit(spec, evidence)
        self.assertEqual(result["status"], "aligned")
        self.assertEqual(result["controls"][0]["status"], "inconclusive")

    def test_replayed_gap_must_also_exceed_tolerance(self):
        spec, evidence = fixture()
        evidence["pairs"]["prefill_decode"][1]["position_max_abs"][1] = 0.013
        row = control(observed=0.013)
        row.update(replayed_output_max_abs=0.009, prefill_replay_residual=0.004)
        evidence["controls"].append(row)
        result = audit(spec, evidence)
        self.assertEqual(result["status"], "divergence_unresolved")
        self.assertIn("replayed output within tolerance", result["controls"][0]["reasons"])


if __name__ == "__main__":
    unittest.main()
