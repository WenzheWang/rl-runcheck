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


class ScopedReplayTests(unittest.TestCase):
    def trace(self, positions=(114, 218), pairs=("prefill_actor",), deltas=(0.2, 0.1)):
        spec = {"schema_version": 2, "checkpoint_sha256": "a" * 64, "trajectory_sha256": "b" * 64,
                "probe_scope_sha256": "d" * 64, "positions": list(positions), "pairs": list(pairs),
                "stages": ["hidden", "head"], "absolute_tolerance": 0.01}
        evidence = {"schema_version": 2, "spec_sha256": canonical_hash(spec), "controls": [],
                    "pairs": {pair: [{"stage": "hidden", "position_max_abs": [0.0] * len(positions)},
                                     {"stage": "head", "position_max_abs": list(deltas)}] for pair in pairs}}
        return spec, evidence

    def replay(self, pair="prefill_actor", pos=114, gap=0.2, change="rows"):
        return {"pair": pair, "stage": "head", "position": pos, "changed_variable": change,
                "shared_input_max_abs": 0, "observed_output_max_abs": gap, "replayed_output_max_abs": gap,
                "replay_residuals": {side: 0.0 for side in pair.split("_")}}

    def test_partial_coverage_and_real_indices(self):
        spec, evidence = self.trace()
        evidence["controls"] = [self.replay()]
        result = audit(spec, evidence)
        self.assertEqual(result["status"], "divergence_partially_reproduced")
        self.assertEqual(result["response_positions"], [114, 218])
        self.assertEqual(result["pairs"]["prefill_actor"]["reproduced_positions"], [114])
        self.assertEqual(result["next_probe"], {"kind": "replay_matched_inputs", "position": 218,
                                                "stage": "head", "pair": "prefill_actor", "suggested_change": "rows"})
        evidence["controls"].append(self.replay(pos=218, gap=0.1))
        self.assertEqual(audit(spec, evidence)["next_probe"]["kind"], "verify_full_trajectory")

    def test_wrong_side_position_and_duplicate_rejected(self):
        for mutation in (lambda r: r["replay_residuals"].update(decode=0), lambda r: r.update(pair="decode_actor"),
                         lambda r: r.update(position=0), lambda r: r.update(observed_output_max_abs=0.5)):
            spec, evidence = self.trace()
            row = self.replay()
            mutation(row)
            evidence["controls"] = [row]
            with self.assertRaises(ContractError):
                audit(spec, evidence)
        spec, evidence = self.trace()
        evidence["controls"] = [self.replay(), self.replay()]
        with self.assertRaises(ContractError):
            audit(spec, evidence)

    def test_malformed_sparse_scope(self):
        for key, value in (("positions", [218, 114]), ("positions", [0, 0]), ("positions", [True, 1]),
                           ("pairs", []), ("pairs", ["prefill_actor"] * 2), ("probe_scope_sha256", None)):
            with self.subTest(key=key):
                spec, evidence = self.trace()
                spec[key] = value
                evidence["spec_sha256"] = canonical_hash(spec)
                with self.assertRaises(ContractError):
                    audit(spec, evidence)

    def test_multiple_sufficient_interventions_do_not_create_unique_history(self):
        calibration, proof = self.trace(positions=(114,), deltas=(0.2,))
        proof["controls"] = [self.replay(), self.replay(change="columns")]
        result = audit(calibration, proof)
        self.assertEqual(result["pairs"]["prefill_actor"]["matching_experiments_by_position"],
                         {"114": ["rows", "columns"]})
        current, initial = self.trace(positions=(218,), deltas=(0.1,))
        history = audit(current, initial, prior=(calibration, proof))["history"]
        self.assertEqual(history["status"], "conflicting_changes")
        self.assertIsNone(history["suggested_change"])

    def test_pair_isolation_and_earliest_instrumented_stage(self):
        spec, evidence = self.trace(pairs=("prefill_actor", "decode_actor"))
        evidence["controls"] = [self.replay()]
        evidence["pairs"]["decode_actor"][0]["position_max_abs"][0] = 0.02
        result = audit(spec, evidence)
        self.assertEqual(result["pairs"]["decode_actor"]["reproduced_positions"], [])
        self.assertEqual(result["next_probe"], {"kind": "replay_matched_inputs", "position": 114,
                                                "stage": "hidden", "pair": "decode_actor"})

    def test_history_is_a_suggestion_for_a_different_case(self):
        prior_spec, prior_evidence = self.trace(positions=(114,), deltas=(0.2,))
        prior_evidence["controls"] = [self.replay()]
        spec, evidence = self.trace(positions=(218,), deltas=(0.1,))
        result = audit(spec, evidence, prior=(prior_spec, prior_evidence))
        self.assertEqual(result["status"], "divergence_unresolved")
        self.assertEqual(result["history"]["suggested_change"], "rows")
        self.assertEqual(result["history"]["prior_evidence_sha256"], canonical_hash(prior_evidence))
        same = dict(prior_evidence, controls=[])
        self.assertEqual(audit(prior_spec, same, prior=(prior_spec, prior_evidence))["history"]["status"],
                         "no_matching_control")
        for key in ("checkpoint_sha256", "probe_scope_sha256"):
            other = dict(spec, **{key: "9" * 64})
            evidence["spec_sha256"] = canonical_hash(other)
            self.assertEqual(audit(other, evidence, prior=(prior_spec, prior_evidence))["history"]["status"],
                             "different_scope")

    def test_history_rechecks_input_and_does_not_mix_variables(self):
        previous, proof = self.trace()
        proof["controls"] = [self.replay(), self.replay(pos=218, gap=0.1, change="columns")]
        spec, evidence = self.trace(positions=(999,), deltas=(0.1,))
        self.assertEqual(audit(spec, evidence, prior=(previous, proof))["history"]["status"], "conflicting_changes")
        proof["controls"][0]["replayed_output_max_abs"] = 0.1
        self.assertEqual(audit(spec, evidence, prior=(previous, proof))["history"]["suggested_change"], "columns")
        proof["spec_sha256"] = "9" * 64
        with self.assertRaises(ContractError):
            audit(spec, evidence, prior=(previous, proof))

    def test_matched_miss_records_the_tried_change_and_alignment_still_stops(self):
        spec, evidence = self.trace(positions=(114,), deltas=(0.2,))
        row = self.replay()
        row["replay_residuals"]["actor"] = 0.03
        evidence["controls"] = [row]
        action = audit(spec, evidence)["next_probe"]
        self.assertEqual(action["kind"], "replay_matched_inputs")
        self.assertEqual(action["tested_without_reproduction"], ["rows"])
        self.assertNotIn("suggested_change", action)
        good_spec, good_evidence = self.trace(deltas=(0, 0.01))
        self.assertEqual(audit(good_spec, good_evidence)["next_probe"], {"kind": "no_replay_in_scope"})

    def test_paired_replays_distinguish_a_widely_reproduced_change(self):
        prior, proof = self.trace()
        miss = self.replay(pos=218, gap=0.1, change="columns")
        miss["replay_residuals"]["actor"] = 0.05
        proof["controls"] = [self.replay(), self.replay(change="columns"), self.replay(pos=218, gap=0.1), miss]
        current, initial = self.trace(positions=(999,), deltas=(0.1,))
        result = audit(current, initial, prior=(prior, proof))
        self.assertEqual(result["status"], "divergence_unresolved")
        self.assertEqual(result["history"]["suggested_change"], "rows")
        self.assertEqual(result["history"]["comparisons"]["columns"], {"reproduced": 1, "did_not_reproduce": 1})
        # A missing control, different inputs, or impossible residuals cannot count against columns.
        for invalid in (None, dict(miss, shared_input_max_abs=0.01), dict(miss, replayed_output_max_abs=0.9)):
            proof["controls"] = proof["controls"][:3] + ([invalid] if invalid else [])
            self.assertIsNone(audit(current, initial, prior=(prior, proof))["history"]["suggested_change"])

    def test_no_hint_when_the_only_candidate_has_an_observed_miss(self):
        prior, proof = self.trace()
        miss = self.replay(pos=218, gap=0.1)
        miss["replay_residuals"]["actor"] = 0.2
        proof["controls"] = [self.replay(), miss]
        current, initial = self.trace(positions=(999,), deltas=(0.1,))
        self.assertIsNone(audit(current, initial, prior=(prior, proof))["history"]["suggested_change"])

    def test_current_position_cannot_decide_a_history_tie(self):
        prior, proof = self.trace()
        miss = self.replay(pos=218, gap=0.1, change="columns")
        miss["replay_residuals"]["actor"] = 0.05
        proof["controls"] = [self.replay(), self.replay(change="columns"), self.replay(pos=218, gap=0.1), miss]
        current, initial = self.trace(positions=(218,), deltas=(0.1,))
        self.assertIsNone(audit(current, initial, prior=(prior, proof))["history"]["suggested_change"])

    def test_failed_columns_selects_untested_rows_without_resolving_the_divergence(self):
        prior, history = self.trace(positions=(218,), deltas=(0.1,))
        history["controls"] = [self.replay(pos=218, gap=0.1, change=name) for name in ("columns", "rows")]
        spec, evidence = self.trace(positions=(114,), deltas=(0.2,))
        baseline = audit(spec, evidence, prior=(prior, history))
        self.assertIsNone(baseline["history"]["suggested_change"])

        miss = self.replay(change="columns")
        miss["replay_residuals"]["actor"] = 0.0625
        evidence["controls"] = [miss]
        result = audit(spec, evidence, prior=(prior, history))
        self.assertEqual(result["status"], "divergence_unresolved")
        self.assertEqual(result["next_probe"], {"kind": "replay_matched_inputs", "pair": "prefill_actor",
                         "stage": "head", "position": 114, "tested_without_reproduction": ["columns"],
                         "suggested_change": "rows"})
        self.assertEqual(result["history"]["suggested_change"], "rows")

        evidence["controls"].append(self.replay(change="rows"))
        confirmed = audit(spec, evidence, prior=(prior, history))
        self.assertEqual(confirmed["status"], "divergence_reproduced")
        self.assertEqual(confirmed["next_probe"], {"kind": "verify_full_trajectory"})

    def test_does_not_repeat_a_failed_change_or_guess_when_the_remainder_is_ambiguous(self):
        prior, history = self.trace(positions=(218,), deltas=(0.1,))
        spec, evidence = self.trace(positions=(114,), deltas=(0.2,))
        miss = self.replay(change="rows")
        miss["replay_residuals"]["actor"] = 0.05
        evidence["controls"] = [miss]
        for choices, expected in ((["rows"], "no_untried_change"),
                                  (["rows", "columns", "accumulation"], "conflicting_changes")):
            with self.subTest(choices=choices):
                history["controls"] = [self.replay(pos=218, gap=0.1, change=name) for name in choices]
                result = audit(spec, evidence, prior=(prior, history))
                self.assertEqual(result["history"]["status"], expected)
                self.assertIsNone(result["history"]["suggested_change"])
                self.assertNotIn("suggested_change", result["next_probe"])

    def test_unreliable_control_requests_specific_evidence_before_another_trial(self):
        prior, history = self.trace(positions=(218,), deltas=(0.1,))
        history["controls"] = [self.replay(pos=218, gap=0.1)]
        spec, evidence = self.trace(positions=(114,), deltas=(0.2,))
        miss = self.replay(change="columns")
        miss["replay_residuals"]["actor"] = 0.0625
        for changes, expected in (
            ({"shared_input_max_abs": 0.001}, ["match_shared_inputs"]),
            ({"replayed_output_max_abs": 0.4}, ["remeasure_outputs_and_residuals"]),
            ({"replay_residuals": {"actor": 1.0, "prefill": 0}}, ["remeasure_outputs_and_residuals"]),
            ({"shared_input_max_abs": 0.001, "replayed_output_max_abs": 0.4},
             ["match_shared_inputs", "remeasure_outputs_and_residuals"]),
        ):
            with self.subTest(changes=changes):
                evidence["controls"] = [miss, dict(self.replay(change="padding"), **changes)]
                result = audit(spec, evidence, prior=(prior, history))
                self.assertEqual(result["next_probe"]["kind"], "inspect_inconclusive_control")
                self.assertEqual(result["next_probe"]["evidence_needed"], {"padding": expected})
                self.assertEqual(result["next_probe"]["tested_without_reproduction"], ["columns"])
                self.assertIsNone(result["history"]["suggested_change"])

    def test_impossible_historical_residual_cannot_break_a_tie(self):
        prior, history = self.trace()
        bad = self.replay(pos=218, gap=0.1, change="columns")
        bad["replay_residuals"]["actor"] = 1.0
        history["controls"] = [self.replay(), self.replay(change="columns"), self.replay(pos=218, gap=0.1), bad]
        spec, evidence = self.trace(positions=(999,), deltas=(0.1,))
        result = audit(spec, evidence, prior=(prior, history))
        self.assertIsNone(result["history"]["suggested_change"])
        self.assertEqual(result["history"]["comparisons"]["columns"], {"reproduced": 1, "did_not_reproduce": 0})

    def test_tried_changes_are_local_to_the_selected_position_and_pair(self):
        pairs = ("prefill_actor", "decode_actor")
        spec, evidence = self.trace(pairs=pairs)
        prior, history = self.trace(positions=(999,), pairs=pairs, deltas=(0.1,))
        history["controls"] = [self.replay(pos=999, gap=0.1)]
        misses = [self.replay(change="columns"), self.replay(pos=218, gap=0.1), self.replay(pair="decode_actor")]
        for row in misses:
            row["replay_residuals"]["actor"] = 0.05
        evidence["controls"] = misses
        report = audit(spec, evidence, prior=(prior, history))
        action = report["next_probe"]
        self.assertEqual((action["position"], action["pair"]), (114, "prefill_actor"))
        self.assertEqual(action["tested_without_reproduction"], ["columns"])
        self.assertNotIn("suggested_change", action)
        self.assertEqual(report["history"]["comparisons"]["rows"], {"reproduced": 1, "did_not_reproduce": 1})
        evidence["controls"] = [misses[0], misses[2]]
        self.assertEqual(audit(spec, evidence, prior=(prior, history))["next_probe"]["suggested_change"], "rows")

    def test_reproduced_control_is_sufficient_even_if_another_trial_needs_repair(self):
        spec, evidence = self.trace(positions=(114,), deltas=(0.2,))
        evidence["controls"] = [dict(self.replay(change="columns"), shared_input_max_abs=1), self.replay()]
        result = audit(spec, evidence)
        self.assertEqual(result["next_probe"], {"kind": "verify_full_trajectory"})
        self.assertEqual(result["pairs"]["prefill_actor"]["matching_experiments_by_position"], {"114": ["rows"]})

    def test_self_history_and_overlapping_prior_each_count_one_observation(self):
        spec, evidence = self.trace()
        evidence["controls"] = [self.replay()]
        local = audit(spec, evidence)
        duplicate = audit(spec, evidence, prior=(spec, evidence))
        for result in (local, duplicate):
            self.assertEqual(result["next_probe"]["suggested_change"], "rows")
            self.assertEqual(result["history"]["comparisons"]["rows"], {"reproduced": 1, "did_not_reproduce": 0})

    def test_different_trajectory_is_a_distinct_site_and_wrong_scope_can_use_local_evidence(self):
        spec, evidence = self.trace()
        evidence["controls"] = [self.replay()]
        prior = dict(spec, trajectory_sha256="c" * 64)
        proof = dict(evidence, spec_sha256=canonical_hash(prior))
        result = audit(spec, evidence, prior=(prior, proof))
        self.assertEqual(result["history"]["comparisons"]["rows"]["reproduced"], 2)
        foreign = dict(prior, checkpoint_sha256="9" * 64)
        proof = dict(proof, spec_sha256=canonical_hash(foreign))
        result = audit(spec, evidence, prior=(foreign, proof))
        self.assertEqual(result["next_probe"]["suggested_change"], "rows")
        self.assertEqual(result["history"]["prior_status"], "different_scope")
        self.assertEqual(result["history"]["comparisons"]["rows"]["reproduced"], 1)

    def test_conflicting_duplicate_outcomes_cannot_vote(self):
        spec, evidence = self.trace()
        evidence["controls"] = [self.replay()]
        miss = self.replay()
        miss["replay_residuals"]["actor"] = 0.05
        outcome = audit(spec, evidence, prior=(spec, dict(evidence, controls=[miss])))
        self.assertEqual(outcome["history"]["status"], "conflicting_observations")
        self.assertNotIn("suggested_change", outcome["next_probe"])

    def test_preserves_priority_while_offering_a_separate_runnable_position(self):
        spec, evidence = self.trace()
        evidence["controls"] = [dict(self.replay(change="columns"), shared_input_max_abs=1)]
        prior, history = self.trace(positions=(9,), deltas=(0.1,))
        history["controls"] = [self.replay(pos=9, gap=0.1)]
        result = audit(spec, evidence, prior=(prior, history))
        self.assertEqual(result["next_probe"]["position"], 114)
        self.assertEqual(result["next_probe"]["kind"], "inspect_inconclusive_control")
        self.assertEqual(result["runnable_probe"]["position"], 218)
        self.assertEqual(result["runnable_probe"]["suggested_change"], "rows")
        self.assertEqual(result["status"], "divergence_unresolved")

    def test_mixed_result_can_prompt_a_discriminating_test_but_never_confirm_a_site(self):
        spec, evidence = self.trace()
        miss = self.replay(change="columns")
        miss["replay_residuals"]["actor"] = 0.05
        evidence["controls"] = [miss]
        prior, history = self.trace(positions=(9,), deltas=(0.1,))
        history["controls"] = [self.replay(pos=9, gap=0.1, change="columns")]
        result = audit(spec, evidence, prior=(prior, history))
        self.assertEqual(result["history"]["status"], "no_untried_change")
        other = result["runnable_probe"]
        self.assertEqual((other["kind"], other["position"], other["changed_variable"]),
                         ("test_mixed_history", 218, "columns"))
        self.assertEqual(other["comparisons"], {"reproduced": 1, "did_not_reproduce": 1})
        self.assertNotIn("suggested_change", other)
        self.assertEqual(result["pairs"]["prefill_actor"]["reproduced_positions"], [])


if __name__ == "__main__":
    unittest.main()
