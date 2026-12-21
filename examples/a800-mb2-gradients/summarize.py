"""Recompute the case's per-rank totals from a sanitized paired-gradient receipt."""

import argparse
import json
import math
import struct
from itertools import combinations
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize_recovery(receipt):
    require(receipt["fixed_positions"] == 16 and receipt["restart_processes"] == 3,
            "unexpected recovery calibration cohort")
    restarts = receipt["restart_pair_distances"]
    require(set(restarts) == {"r1-r2", "r1-r3", "r2-r3"}
            and all(type(value) in (int, float) and math.isfinite(value) and value >= 0
                    for value in restarts.values()), "invalid restart pair distances")
    threshold = max(restarts.values())
    require(type(receipt["threshold"]) in (int, float) and receipt["threshold"] == threshold,
            "threshold must be the restart-pair maximum")

    continuous = receipt["continuous_pair_distances"]
    exact = receipt["continuous_exact_gates_passed"]
    require(type(exact) is bool, "missing continuous-versus-restart comparability check")
    verdict = "incomparable_continuous_exact_gate"
    if exact:
        require(set(continuous) == {"c-r1", "c-r2", "c-r3"}
                and all(type(value) in (int, float) and math.isfinite(value) and value >= 0
                        for value in continuous.values()), "invalid continuous pair distances")
        inside = sum(value <= threshold for value in continuous.values())
        verdict = {0: "all_outside", 3: "all_within"}.get(inside, "mixed_inconclusive")
    else:
        require(continuous == {}, "incomparable recovery has scored comparisons")
    require(receipt["verdict"] == verdict, "paired recovery verdict disagrees with the frozen rule")
    return {**receipt, "threshold": threshold, "verdict": verdict}


def summarize_attention(receipt):
    coverage = receipt["nodes_per_rank_and_microbatch"]
    differing = receipt["differing_nodes"]
    require(coverage == 28 and set(differing) == {"mb1_rank0", "mb1_rank1", "mb3_rank0", "mb3_rank1"}
            and all(type(count) is int and 0 <= count <= coverage for count in differing.values()),
            "incomplete native SDPA replay coverage")
    candidate = receipt["selected_candidate"]
    capture = receipt["frozen_capture"]
    require(candidate["rank"] == 1 and candidate["microbatch"] == 1
            and 1 <= candidate["nearest_decoder_layer"] <= coverage
            and candidate["operator"] == "aten::_scaled_dot_product_efficient_attention_backward"
            and candidate["output"] == "dQ" and differing["mb1_rank1"] > 0
            and candidate["elements"] == capture["elements"] == 2_637_824,
            "unexpected attention gradient candidate")
    for observation in (candidate, capture):
        require(0 < observation["differing_elements"] <= observation["elements"]
                and math.isfinite(observation["max_abs_delta"]) and observation["max_abs_delta"] > 0,
                "attention replay has no finite numeric difference")
    require(0 < capture["differing_replays"] <= capture["replays"] == 8,
            "frozen capture does not have an observed alternate output")
    returned = receipt["frozen_return"]
    require(returned["verdict"] == "operand_guard_rejected" and returned["replacement_applied"] is False
            and returned["fixed_positions"] == 16 and returned["pre_differing_positions"] == 0
            and 0 < returned["post_differing_positions"] <= returned["fixed_positions"]
            and math.isfinite(returned["post_max_abs_delta"]) and returned["post_max_abs_delta"] > 0,
            "frozen return must report scores and the operand-guard rejection")
    control = receipt["within_process_guard"]
    differences = control["changed_bytes_against_first_sham"]
    scores = control["post_max_abs_delta"]
    require(control["changed_operand"] == "incoming_dout" and control["unchanged_operands"] == 12
            and control["same_worker_processes"] is True and control["replacement_applied"] is False
            and control["fixed_positions"] == 16 and control["pre_differing_positions"] == 0
            and set(differences) == {"sealed_capture", "proposed_replacement", "second_sham"}
            and all(type(count) is int and count > 0 for count in differences.values())
            and set(scores) == {"sham1-replace", "sham1-sham2", "replace-sham2"}
            and all(math.isfinite(value) and value >= 0 for value in scores.values()),
            "same-process result must distinguish incoming-gradient drift from dQ delivery")
    clamped = receipt["clamped_comparison"]
    require(clamped["same_worker_processes"] is True and clamped["same_consumer_edge"] is True
            and clamped["exact_operand_fields"] == 13
            and clamped["delivered"] == {"sham1": "A", "replace": "B", "sham2": "A"}
            and clamped["elements"] == capture["elements"]
            and clamped["a_b_differing_elements"] == capture["differing_elements"]
            and clamped["a_b_max_abs_delta"] == capture["max_abs_delta"]
            and clamped["differing_elements_vs_own_native"] == {"sham1": 5, "replace": 0, "sham2": 5}
            and clamped["fixed_positions"] == 16 and clamped["pre_differing_positions"] == 0,
            "clamped result lacks matched operands or confirmed dQ delivery")
    comparisons = clamped["post_scores"]
    require(set(comparisons) == set(scores)
            and all(0 < row["different_positions"] <= 16 and math.isfinite(row["max_abs_delta"])
                    and row["max_abs_delta"] > 0 for row in comparisons.values()),
            "incomplete fixed-position scores for the delivered dQ comparison")
    observed_aa = comparisons["sham1-sham2"]["max_abs_delta"]
    both_ab_exceed_aa = all(comparisons[key]["max_abs_delta"] > observed_aa
                            for key in ("sham1-replace", "replace-sham2"))
    return {**receipt, "clamped_comparison": {**clamped, "both_ab_exceed_observed_aa": both_ab_exceed_aa}}


def summarize_holdout(receipt, recovery):
    require(receipt["exact_gates_passed"] is True, "held-out health checks did not pass their exact gates")
    distances = receipt["distances"]
    threshold = recovery["threshold"]
    original = distances["original_healthy"]
    new = distances["holdout_healthy"]
    cross = distances["cross_cohort_healthy"]
    continuous = distances["continuous_to_holdout"]
    require(distances["old_envelope"] == threshold and original == recovery["restart_pair_distances"]
            and set(new) == {"r4-r5"}
            and set(cross) == {f"r{old}-r{held_out}" for old in (1, 2, 3) for held_out in (4, 5)}
            and set(continuous) == {"c-r4", "c-r5"}, "holdout omitted or changed a frozen comparison")
    healthy = [*original.values(), *new.values(), *cross.values()]
    require(all(type(value) in (int, float) and math.isfinite(value) and value >= 0
                for value in (*healthy, *continuous.values())), "invalid held-out distances")
    maximum = max(healthy)
    require(distances["descriptive_combined_healthy_max"] == maximum, "wrong descriptive health maximum")
    verdicts = {
        "primary_r4_r5_within_old_envelope": new["r4-r5"] <= threshold,
        "all_matched_healthy_pairs_within_old_envelope": maximum <= threshold,
        "continuous_to_holdout_within_old_envelope": {key: value <= threshold for key, value in continuous.items()},
    }
    require(verdicts == receipt["verdicts"], "holdout verdict moved the frozen envelope or omitted a comparison")
    return receipt


def summarize_revalidation(receipt, holdout):
    candidate = holdout["distances"]["descriptive_combined_healthy_max"]
    healthy = receipt["descriptive_new_pairs"]
    cross = receipt["descriptive_cross_cohort_pairs"]
    require(receipt["planning_candidate"] == candidate and receipt["exact_gates_passed"] is True
            and receipt["new_restore_processes"] == 4 and receipt["score_positions"] == 16
            and receipt["hard_threshold_validated"] is False
            and set(healthy) == {f"r{a}-r{b}" for a in range(6, 10) for b in range(a + 1, 10)}
            and set(cross) == {f"r{a}-r{b}" for a in range(1, 6) for b in range(6, 10)}
            and all(type(value) in (int, float) and math.isfinite(value) and value >= 0
                    for value in (*healthy.values(), *cross.values())),
            "held-out revalidation changed its frozen scope or candidate")
    independent = {
        pair: {"max_abs_fp32_delta_of_delta": healthy[pair], "within_candidate": healthy[pair] <= candidate}
        for pair in ("r6-r7", "r8-r9")
    }
    require(receipt["primary"] == independent, "incorrect disjoint health verdict")
    return receipt


def summarize_repeated_controls(receipt):
    groups = receipt["post_update_distances"]
    require(receipt["score_positions"] == 16 and receipt["all_pre_scores_exact"] is True
            and receipt.get("training_forward_and_loss_exact") is True
            and receipt["independent_worker_pairs"] == 1 and len(groups) == 4
            and all(len(group["ab"]) == 2 for group in groups)
            and all(math.isfinite(value) and value >= 0
                    for group in groups for value in (group["aa"], *group["ab"])),
            "four clamped triplets require complete fixed-position distances")
    complete = receipt["exact_deliveries"] == 12
    require(type(receipt["exact_deliveries"]) is int and 0 <= receipt["exact_deliveries"] <= 12
            and 0 <= receipt["b_deliveries_changing_own_native"] <= receipt["exact_b_deliveries"] <= 4
            and 0 <= receipt["a_deliveries_changing_own_native"]
            <= receipt["exact_deliveries"] - receipt["exact_b_deliveries"] <= 8
            and (not complete or receipt["exact_b_deliveries"] == 4),
            "exact output delivery counts disagree")
    maximum = max(group["aa"] for group in groups) if complete else None
    minimum = min(value for group in groups for value in group["ab"]) if complete else None
    computed = {"max_aa_distance": maximum, "min_ab_distance": minimum,
                "min_ab_exceeds_max_aa": minimum > maximum if complete else None}
    above = sum(value > maximum for group in groups for value in group["ab"]) if complete else None
    require(receipt["comparison"] == computed and receipt["ab_above_aa_max"] == above,
            "clamped comparison disagrees with the frozen envelope rule")
    return receipt


def summarize_upstream_trace(receipt):
    target = receipt["target"]
    coverage = receipt["coverage"]
    comparisons = receipt["comparisons"]
    require(receipt["same_two_workers"] is True and receipt["same_training_and_start_scores"] is True
            and target["rank"] == target["microbatch"] == 1
            and target["operator"] == "ScaledDotProductEfficientAttentionBackward0"
            and set(coverage) == {"N1", "N2", "N3"} and set(comparisons) == {"N1-N2", "N1-N3", "N2-N3"}
            and all(0 < row["nodes"] <= row["graph_nodes"] and row["fully_fingerprinted_bytes"] > 0
                    for row in coverage.values()), "incomplete first-microbatch dO trace")
    require(all(row["fixed_score_positions"] == 16 and row["direct_producers"]
                and type(row["target_dout_bytes_changed"]) is bool
                and (row["target_dout_bytes_changed"] or not row["frontier"])
                and 0 <= row["post_logprob"]["different_positions"] <= 16
                and math.isfinite(row["post_logprob"]["max_abs_delta"])
                and row["post_logprob"]["max_abs_delta"] >= 0 for row in comparisons.values()),
            "upstream observations or fixed scores are incomplete")
    if "whole_cone_scan" in receipt:
        scan = receipt["whole_cone_scan"]
        counts = ("changed_internal_output_edges", "unavailable_internal_output_edges")
        require(set(scan) == set(comparisons)
                and all(row.get("boundary_edges") == 0 for row in coverage.values())
                and all(set(row) == set(counts) and all(type(value) is int and value >= 0 for value in row.values())
                        for row in scan.values()),
                "whole-cone scan omitted a pair or includes untracked boundaries")
    return receipt


def summarize_grouped_boundaries(receipt, schedule):
    groups = receipt["groups"]
    require(receipt["same_two_workers"] is True
            and receipt["exact_train_forward_loss_and_pre_scores"] is True
            and receipt["paired_arms"] == 12 and receipt["adoptions"] == 0
            and groups.keys() == schedule.keys(), "incomplete grouped dO screen")
    equal_classes = receipt["dout_equal_classes"]
    dout_class = {label: index for index, labels in enumerate(equal_classes) for label in labels}
    require(all(equal_classes) and len(dout_class) == sum(map(len, equal_classes)) == 12,
            "dO fingerprints omitted an arm or assign it twice")
    summary = {}
    arms = set()
    for group, (expected, scheduled) in schedule.items():
        row = groups[group]
        coverage = row["coverage"]
        labels = [arm["arm"] for arm in coverage]
        require(row["consumer_edges"] == expected and tuple(labels) == scheduled
            and not arms.intersection(labels) and set(labels) <= dout_class.keys(),
                "boundary group count or trial identity changed")
        arms.update(labels)
        require(all(arm["sampled_nodes"] >= 168 and 0 < arm["bytes"] <= 2 * 1024 ** 3
                    and all(type(arm[key]) is int and arm[key] >= 0
                            for key in ("uncaptured_edges", "unavailable_slots", "extra_producer_slots_with_tensor"))
                    and arm["extra_producer_slots_with_tensor"] >= expected
                    for arm in coverage), "boundary producer coverage is incomplete")
        pairs = row["pairs"]
        require([tuple(pair["arms"]) for pair in pairs] == list(combinations(labels, 2)),
                "grouped trace omitted a matched pair")
        require(all(pair["fixed_positions"] == 16 and type(pair["dout_changed"]) is bool
                    and pair["dout_changed"] == (dout_class[pair["arms"][0]] != dout_class[pair["arms"][1]])
                    and type(pair["changed_edges"]) is int and pair["changed_edges"] >= 0
                    and (pair["dout_changed"] or pair["changed_edges"] == 0)
                    and math.isfinite(pair["post_max_abs_delta"]) and pair["post_max_abs_delta"] >= 0
                    for pair in pairs), "inconsistent grouped dO or score comparisons")
        summary[group] = {
            "consumer_edges": expected,
            "dout_differing_pairs": sum(pair["dout_changed"] for pair in pairs),
            "max_post_logprob_distance": max(pair["post_max_abs_delta"] for pair in pairs),
            "node_range": [min(arm["sampled_nodes"] for arm in coverage),
                           max(arm["sampled_nodes"] for arm in coverage)],
        }
    return summary


def summarize_closed_interval(receipt):
    schedule = {"baseline": ("sham1", "replace", "sham2"),
                "bridge": ("b1", "b2", "b3", "b4", "b5", "b6"),
                "bridge_window": ("w1", "w2", "w3")}
    groups = receipt["groups"]
    require(receipt["bridge_nodes"] == 89 and receipt["same_two_workers"] is True
            and receipt["exact_train_forward_loss_and_pre_scores"] is True and receipt["adoptions"] == 0
            and groups.keys() == schedule.keys(), "incomplete interval trace")
    result = {}
    for name, labels in schedule.items():
        row = groups[name]
        require(tuple(arm["arm"] for arm in row["coverage"]) == labels
                and all(89 <= arm["nodes"] and 0 < arm["bytes"] <= 3 * 1024 ** 3 for arm in row["coverage"]),
                "interval trace coverage or scope changed")
        pairs = row["pairs"]
        require([tuple(pair["arms"]) for pair in pairs] == list(combinations(labels, 2))
                and all(pair["fixed_positions"] == 16 and type(pair["final_dout_changed"]) is bool
                        and math.isfinite(pair["post_max_abs_delta"]) and pair["post_max_abs_delta"] >= 0
                        for pair in pairs), "incomplete interval trace comparison")
        summary = {
            "final_dout_differing_pairs": sum(pair["final_dout_changed"] for pair in pairs),
            "max_post_logprob_distance": max(pair["post_max_abs_delta"] for pair in pairs),
        }
        if name != "baseline":
            require(all(type(pair["bridge_dout_changed"]) is bool and len(pair["cut_states"]) == 4
                        and set(pair["cut_states"]) <= {"same", "different"} for pair in pairs),
                    "interval pair must account for every external input")
            summary.update(
                interval_dout_differing_pairs=sum(pair["bridge_dout_changed"] for pair in pairs),
                interval_changed_with_equal_cut=sum(
                    pair["bridge_dout_changed"] and set(pair["cut_states"]) == {"same"} for pair in pairs),
                downstream_changed_with_equal_interval_and_cut=sum(
                    pair["final_dout_changed"] and not pair["bridge_dout_changed"]
                    and set(pair["cut_states"]) == {"same"} for pair in pairs),
            )
        result[name] = summary
    return result


def summarize_downstream_screen(receipt):
    anchors = ("4983", "5074", "5176", "5283", "5390", "5497", "5604")
    allowed = {"same", "different", "unknown", "metadata_only", "bytes_and_metadata", "inactive"}
    require(tuple(map(str, receipt["anchors"])) == anchors and receipt["same_worker_pair"] is True
            and receipt["matched_forward_loss_and_pre_scores"] is True and receipt["replacements"] == 0,
            "downstream screen lacks a matched observation cohort")
    labels = receipt["arms"]
    scopes = receipt["scopes"]
    require(len(labels) == len(set(labels)) == 12 and set(labels) == scopes.keys() == receipt["coverage"].keys(),
            "downstream screen is missing an arm")
    expected = [(a, b) for a, b in combinations(labels, 2) if scopes[a] == scopes[b]]
    pairs = receipt["pairs"]
    require([tuple(pair["arms"]) for pair in pairs] == expected,
            "downstream screen skipped a pair or crossed observation scopes")
    counts = {name: {"pairs": 0, "final_dout_different": 0, "matched_upstream_final_different": 0,
                     "matched_5283_different_5497": 0, "qualified_native_5390_dq_only": 0,
                     "first_next_cut_different": 0, "matches_at_next_cut": 0,
                     "furthest_equal_cut_by_anchor": {}, "qualified_cut_states": {},
                     "max_post_logprob_distance": 0.0}
              for name in scopes.values()}
    for pair in pairs:
        douts, cuts = pair["dout"], pair["cuts"]
        require(douts.keys() == set(anchors) and set(douts.values()) <= allowed
                and len(cuts) == 6 and all(len(cut) == 4 and set(cut) <= allowed for cut in cuts)
                and pair["fixed_positions"] == 16 and math.isfinite(pair["post_max_abs_delta"])
                and pair["post_max_abs_delta"] >= 0, "missing downstream cut, dO, or score evidence")
        qualified = douts["5074"] == "same" and cuts[0] == ["same"] * 4 and douts["5604"] == "different"
        require(pair["qualified"] is qualified, "downstream pair qualification disagrees with the measured cut")
        group = counts[scopes[pair["arms"][0]]]
        group["pairs"] += 1
        group["final_dout_different"] += douts["5604"] == "different"
        group["matched_upstream_final_different"] += qualified
        group["first_next_cut_different"] += qualified and "different" in cuts[1]
        group["matches_at_next_cut"] += qualified and cuts[1] == ["same"] * 4
        target = qualified and cuts[3] == ["same"] * 4 and douts["5497"] == "different"
        group["matched_5283_different_5497"] += target
        hotspot = pair.get("hotspot", {})
        group["qualified_native_5390_dq_only"] += (
            target and hotspot.get("inputs") == hotspot.get("saved") == "same"
            and hotspot.get("dq_dk_dv") == ["different", "same", "same"]
            and hotspot.get("consumer") == "different" and hotspot.get("verified_consumer") is True
        )
        if qualified:
            last = max(i for i, cut in enumerate(cuts) if cut == ["same"] * 4)
            name = anchors[last]
            last_counts = group["furthest_equal_cut_by_anchor"]
            last_counts[name] = last_counts.get(name, 0) + 1
            for name, cut in zip(anchors, cuts):
                statuses = group["qualified_cut_states"].setdefault(name, {"same": 0, "different": 0, "unresolved": 0})
                state = "same" if cut == ["same"] * 4 else "different" if "different" in cut else "unresolved"
                statuses[state] += 1
        group["max_post_logprob_distance"] = max(group["max_post_logprob_distance"], pair["post_max_abs_delta"])
    return counts


def summarize_minimal_readback(receipt):
    scopes = {}
    for arm, name in receipt["scopes"].items():
        row = receipt["coverage"][arm]
        tap_bytes = row["minimal_original_hook_bytes"]
        require(name in ("cut_endpoints", "minimal_hotspot")
                and row["held_reads"] == row["held_changed"] == row["unavailable_slots"] == 0
                and row["bytes"] > tap_bytes
                and ((name == "minimal_hotspot" and row["nodes"] == 99 and 0 < tap_bytes <= 32 * 1024 ** 2)
                     or (name == "cut_endpoints" and row["nodes"] == 97 and tap_bytes == 0)),
                "minimal readback changed the declared capture scope")
    for pair in receipt["pairs"]:
        name = receipt["scopes"][pair["arms"][0]]
        douts, cuts = pair["dout"], pair["cuts"]
        retained = (pair["qualified"] and douts["5283"] == "same"
                    and cuts[3] == ["same"] * 4 and douts["5497"] == "different")
        require(pair["retained_target"] is retained, "minimal readback target retention disagrees")
        result = scopes.setdefault(name, {"pairs": 0, "historical": 0, "retained": 0})
        result["pairs"] += 1
        result["historical"] += pair["qualified"]
        result["retained"] += retained
        if name == "minimal_hotspot":
            edge = pair["minimal_hotspot"]
            require(edge.keys() == {"dout", "dq", "consumer"}
                    and edge["dout"] == douts["5390"]
                    and edge["dq"] in ("same", "different", "metadata_only", "bytes_and_metadata")
                    and edge["consumer"] in ("same", "different", "metadata_only", "bytes_and_metadata"),
                    "minimal readback lacks the producer or consumer evidence")
            result["candidate"] = result.get("candidate", 0) + (
                retained and edge == {"dout": "same", "dq": "different", "consumer": "different"})
        else:
            require("minimal_hotspot" not in pair, "unobserved control cannot claim dQ evidence")
    require(scopes == receipt["minimal_gate"], "minimal readback gate does not match the paired receipt")
    return scopes


def summarize_5390_controls(receipt):
    deliveries = receipt["deliveries"]
    require(receipt["same_worker_pair"] is True and receipt["matched_train_forward_loss_and_pre_scores"] is True
            and len(deliveries) == 12 and len(receipt["triplets"]) == 4,
            "the 5390 controls do not cover the registered triplets")
    distances = {"A/A": [], "A/B": []}
    used = set()
    for group in receipt["triplets"]:
        arms = group["arms"]
        require(len(arms) == 3 and not used.intersection(arms) and set(arms) <= deliveries.keys()
                and sorted(deliveries[arm]["assigned"] for arm in arms) == ["A", "A", "B"]
                and [tuple(pair["arms"]) for pair in group["comparisons"]] == list(combinations(arms, 2)),
                "invalid A/A or A/B arm assignment")
        used.update(arms)
        if group["accepted"]:
            require(all(deliveries[arm]["applied"] and deliveries[arm]["delivered"]
                        and deliveries[arm]["fixed_dout_applied"] is True for arm in arms),
                    "a controlled comparison lacks the fixed dO or dQ delivery")
        for pair in group["comparisons"]:
            a, b = pair["arms"]
            expected = "A/A" if deliveries[a]["assigned"] == deliveries[b]["assigned"] else "A/B"
            values = pair["fixed_token_differences"]
            require(pair["kind"] == expected and len(values) == 16 and all(math.isfinite(value) for value in values)
                    and max(map(abs, values)) == pair["max_abs"], "invalid fixed-position score comparison")
            if group["accepted"]:
                distances[expected].append(pair["max_abs"])
    aa, ab = distances["A/A"], distances["A/B"]
    computed = {"complete_triplets": len(aa),
                "observed_aa_range": [min(aa), max(aa)] if aa else None,
                "observed_ab_range": [min(ab), max(ab)] if ab else None,
                "all_ab_exceed_all_aa": min(ab) > max(aa) if len(aa) == 4 else None}
    require(all(receipt[key] == outcome for key, outcome in computed.items()) and used == deliveries.keys(),
            "the 5390 control result changed the registered comparison")
    computed["dout_pin_changed_native_arms"] = sum(
        row["fixed_dout_changed_native"] is True for row in deliveries.values())
    computed["ab_above_aa_max"] = sum(distance > max(aa) for distance in ab) if aa else None
    return computed


def summarize_full_5390_witness(receipt):
    native = receipt["native"]
    require(native["source_audit"] == "frozen_97_node_full_witness"
            and native["same_worker_pair"] is True and native["matched_forward_loss_and_pre_scores"] is True
            and native["replacements"] == 0, "native comparison lacks a matched, unmodified update")
    roles = {"5390.dO", "5390.dQ", "5390.dK", "5390.dV", "5425.dQ", "_saved_attn_bias",
             "_saved_key", "_saved_log_sumexp", "_saved_output", "_saved_philox_offset",
             "_saved_philox_seed", "_saved_query", "_saved_value"}
    scalars = {"_saved_dropout_p", "_saved_is_causal", "_saved_scale"}
    groups = {"cut_endpoints": [], "byte_witness": []}
    scopes = {}
    witness = {}
    for arm, row in native["witness"].items():
        tensors = row.get("tensors")
        scope = "cut_endpoints" if tensors is None else "byte_witness"
        require(row["nodes"] == (97 if tensors is None else 99) and row["unavailable"] == 0,
                "native audit projection has an unexpected node count or missing slot")
        groups[scope].append(arm)
        scopes[arm] = scope
        if tensors is None:
            continue
        require(row["gradient_mask"] == [True, True, True, False],
                "5390 gradient mask must certify dQ/dK/dV and undefined dBias")
        require(tensors.keys() == roles, "5390/5425 byte witness is incomplete")
        for original, delayed, version_unchanged, size in tensors.values():
            require(type(original) is int and original > 0 and original == delayed
                    and version_unchanged is True and type(size) is int and size > 0,
                    "original and delayed tensor bytes are not bound to the same execution")
        require(tensors["5390.dQ"] == tensors["5425.dQ"], "5425 did not read the witnessed dQ")
        witness[arm] = {role: values[0] for role, values in tensors.items()}

    require(all(len(arms) == 6 for arms in groups.values()), "the paired capture has a missing update")
    expected = {frozenset(pair) for arms in groups.values() for pair in combinations(arms, 2)}
    totals = {name: {"pairs": 0, "historical": 0, "retained": 0} for name in groups}
    totals["byte_witness"].update(retained_with_equal_bytes=0, dq_only_confirmed=0)
    positive_arms = set()
    for pair in native["pairs"]:
        a, b = pair["arms"]
        key = frozenset((a, b))
        require(key in expected, "native comparison duplicates or mixes pairs")
        expected.remove(key)
        qualified = (pair["input_5074"] == "same" and pair["cut_before"] == ["same"] * 4
                     and pair["input_5604"] == "different")
        retained = (qualified and pair["input_5283"] == "same" and pair["cut_5283"] == ["same"] * 4
                    and pair["input_5497"] == "different")
        require(pair["qualified"] is qualified and pair["retained"] is retained,
                "native pair changed the endpoint qualification")
        totals[scopes[a]]["pairs"] += 1
        totals[scopes[a]]["historical"] += qualified
        totals[scopes[a]]["retained"] += retained
        if a in witness:
            require(pair["scalars"].keys() == scalars, "5390 is missing a saved scalar comparison")
            changed = {role for role in roles if witness[a][role] != witness[b][role]}
            isolated = (retained and changed == {"5390.dQ", "5425.dQ"}
                        and all(value == "same" for value in pair["scalars"].values()))
            require(pair["dq_only"] is isolated, "native pair does not establish a dQ-only difference")
            totals["byte_witness"]["retained_with_equal_bytes"] += retained
            totals["byte_witness"]["dq_only_confirmed"] += isolated
            if isolated:
                positive_arms.update((a, b))
    require(not expected and totals == native["reported"] and positive_arms,
            "native witness totals do not match the qualified pairs")

    controls = receipt["controlled"]
    arms = controls["arms"]
    labels = ("a1", "a2", "b")
    require(arms.keys() == set(labels) and [arms[label]["assignment"] for label in labels] == ["A", "A", "B"],
            "independent process arms must be assigned A, A and B")
    anchor = arms["a1"]
    require(anchor["cohort"].keys() == {"seed_sha256", "gpu_allocation_sha256", "matched_prestate_sha256"}
            and len(anchor["non_target"]) == 3 and anchor["non_target"][:2].count(None) == 0
            and anchor["non_target"][2] is None, "independent control lacks a shared donor or gradient mask")
    require(len({pid for label in labels for pid in arms[label]["processes"]}) == 6
            and all(len(arms[label]["processes"]) == 2 for label in labels),
            "independent control reused a worker")
    require(arms["a2"]["received"] == anchor["received"] != arms["b"]["received"],
            "assigned dQ did not reach the three consumers")
    require(all(len(arm["scores"]) == 16 and [pre for pre, _ in arm["scores"]] ==
                [pre for pre, _ in anchor["scores"]] and arm["cohort"] == anchor["cohort"]
                and arm["non_target"] == anchor["non_target"] and arm["operand_guard"] is True
                and arm["delivered"] is True for arm in arms.values()),
            "independent control lacks a matched start, fixed operand or consumer evidence")

    def fp32_sub(a, b):
        return struct.unpack("<f", struct.pack("<f", float(a) - float(b)))[0]

    contrasts = []
    for a, b in combinations(labels, 2):
        deltas = [fp32_sub(fp32_sub(post_a, pre_a), fp32_sub(post_b, pre_b))
                  for (pre_a, post_a), (pre_b, post_b) in zip(arms[a]["scores"], arms[b]["scores"])]
        require(all(math.isfinite(delta) for delta in deltas), "non-finite fixed-token score difference")
        contrasts.append({"arms": [a, b], "differing_tokens": sum(delta != 0 for delta in deltas),
                          "max_abs": max(map(abs, deltas))})
    maxima = [row["max_abs"] for row in contrasts]
    require(maxima == controls["reported_maxima"], "fixed-token scores disagree with the independent audit")
    return {"native": totals, "qualifying_native_updates": len(positive_arms),
            "verified_tensor_reads": len(witness) * len(roles), "fixed_token_positions": 16,
            "controlled_comparisons": contrasts, "ab_above_aa": sum(value > maxima[0] for value in maxima[1:]),
            "recovery_hard_gate": "structural_only"}


def summarize(receipt):
    require(receipt["schema"] == "bb01-step52-mb2-sampled-path/v1"
            and receipt["status"] == "comparable", "paired audit did not establish comparability")
    controls = receipt["comparability_controls"]
    for control in ("same_ordered_physical_gpus", "same_actual_training_forward_and_loss",
                    "same_sampled_adamw_initial_inputs", "same_collective_schedule"):
        require(controls[control] is True, f"missing comparability control {control}")

    gradient = {}
    for micro in (1, 2):
        for rank in (0, 1):
            for stage in ("contribution", "retained"):
                rows = [row for row in receipt["gradient_stages"]
                        if (row["microbatch"], int(row["rank"]), row["stage"]) == (micro, rank, stage)]
                layers = [row["layer"] for row in rows]
                require(len(layers) == len(set(layers)) and set(range(28)).issubset(layers),
                        f"incomplete decoder layer coverage for micro-batch {micro}, rank {rank}, {stage}")
                for row in rows:
                    require(0 <= row["differing_sampled_tensors"] <= row["sampled_tensors"]
                            and 0 <= row["differing_sampled_elements"] <= row["sampled_elements"]
                            and math.isfinite(row["max_abs_delta"]) and row["max_abs_delta"] >= 0,
                            "invalid sampled divergence statistic")
                total = sum(row["sampled_tensors"] for row in rows)
                require(total == 36, "paired tensor cohort changed")
                gradient[f"mb{micro}_rank{rank}_{stage}"] = dict(
                    sampled_tensors=total,
                    differing_tensors=sum(row["differing_sampled_tensors"] for row in rows),
                    differing_layers=sum(type(row["layer"]) is int and row["differing_sampled_tensors"] > 0
                                         for row in rows),
                    max_abs_delta=max(row["max_abs_delta"] for row in rows),
                )

    replays = receipt["fixed_operand_totals"]
    require(set(replays) == {"fsdp_cast", "fsdp_add"} and all(
        row["paired_tensor_samples"] == 72 and row["native_replay_mismatches"] == 0
        for row in replays.values()
    ), "missing or unequal fixed-operand replay")
    scores = controls["fixed_token_logprob"]
    require(scores["pre"]["tokens"] == scores["post"]["tokens"] == 16
            and scores["pre"]["differing_tokens"] == scores["pre"]["max_abs_delta"] == 0,
            "fixed-token pre-update control differs")
    factor = receipt["factor_replay"]
    require(factor["schema"] == "bb01-step52-mb2-factors/v1", "invalid second micro-batch factor replay")
    split = factor["mb2_sampled_fp32_add"]
    require(set(split) == {"0", "1"}, "missing rank in second micro-batch factor replay")
    for data in split.values():
        require(data["sampled_tensors"] == 36, "second micro-batch factor coverage differs")
        for axis in ("prior", "raw"):
            for anchor in ("a", "b"):
                count = data[f"{axis}_only_changes_from_{anchor}"]
                delta = data[f"max_abs_{axis}_only_from_{anchor}"]
                require(0 <= count <= 36 and math.isfinite(delta) and delta >= 0,
                        "invalid one-factor replay statistic")
    positions = factor["score_a_minus_b"]
    require([(item["trajectory"], item["selected_position"]) for item in positions] ==
            [(row, position) for row in (1, 2) for position in range(1, 9)],
            "fixed-token position coverage differs")
    for phase in ("pre", "post", "delta"):
        values = [item[phase] for item in positions]
        require(all(math.isfinite(value) for value in values)
                and sum(value != 0 for value in values) == scores[phase]["differing_tokens"]
                and max(map(abs, values)) == scores[phase]["max_abs_delta"],
                "fixed-token differences disagree with their aggregate")
    peak = max(positions, key=lambda item: abs(item["post"]))
    best = receipt["earliest_sampled_mismatch"]
    result = dict(first_observed_gradient_difference=best, operator_path=receipt["operator_path_verdict"],
                  gradients=gradient, fixed_operand_totals=replays, second_microbatch_factors=split,
                  fixed_token_logprob=scores,
                  peak_post_update_difference={key: peak[key] for key in ("trajectory", "selected_position", "post")})
    if "recovery_repeatability" in receipt:
        result["recovery_repeatability"] = summarize_recovery(receipt["recovery_repeatability"])
    if "recovery_holdout" in receipt:
        result["recovery_holdout"] = summarize_holdout(receipt["recovery_holdout"], result["recovery_repeatability"])
    if "recovery_revalidation" in receipt:
        result["recovery_revalidation"] = summarize_revalidation(receipt["recovery_revalidation"],
                                                               result["recovery_holdout"])
    if "repeated_dq_controls" in receipt:
        result["repeated_dq_controls"] = summarize_repeated_controls(receipt["repeated_dq_controls"])
    for key in ("upstream_dout_trace", "upstream_dout_deferred", "upstream_dout_with_replay", "upstream_dout_deep"):
        if key in receipt:
            result[key] = summarize_upstream_trace(receipt[key])
    if "upstream_dout_grouped" in receipt:
        result["upstream_dout_grouped"] = summarize_grouped_boundaries(
            receipt["upstream_dout_grouped"],
            {"baseline": (0, ("sham1", "replace", "sham2")),
             "projection": (8, ("p1", "p2", "p3")),
             "normalization": (7, ("n1", "n2", "n3")),
             "residual": (7, ("r1", "r2", "r3"))})
    if "upstream_dout_focus" in receipt:
        result["upstream_dout_focus"] = summarize_grouped_boundaries(
            receipt["upstream_dout_focus"],
            {"baseline": (0, ("sham1", "replace", "sham2")),
             "merge_input": (12, ("m1", "m2", "m3")),
             "earlier_attention": (12, ("e1", "e2", "e3")),
             "later_attention": (15, ("l1", "l2", "l3"))})
    if "upstream_dout_bridge" in receipt:
        result["upstream_dout_bridge"] = summarize_closed_interval(receipt["upstream_dout_bridge"])
    if "upstream_dout_joint" in receipt:
        result["upstream_dout_joint"] = summarize_grouped_boundaries(
            receipt["upstream_dout_joint"],
            {"baseline": (0, ("sham1", "replace", "sham2")),
             "joint": (16, ("j1", "j2", "j3", "j4", "j5", "j6")),
             "earliest_local": (14, ("e1", "e2", "e3"))})
    if "downstream_dout_screens" in receipt:
        screens = receipt["downstream_dout_screens"]
        result["downstream_dout_screens"] = {name: summarize_downstream_screen(screen)
                                             for name, screen in screens.items()}
        if "sparse_hook_time" in screens:
            screen = screens["sparse_hook_time"]
            for arm, scope in screen["scopes"].items():
                row = screen["coverage"][arm]
                expected_nodes = {"cut_endpoints": 97, "lean_hotspot": 11}
                require(scope in expected_nodes and row["nodes"] == expected_nodes[scope]
                        and row["held_reads"] == row["held_changed"] == row["unavailable_slots"] == 0
                        and row["bytes"] > 0 and row["arena_bytes"] == (row["bytes"] if scope == "lean_hotspot" else 0),
                        "sparse screen is missing original-hook coverage")
        if "minimal_hook_time" in screens:
            result["minimal_hook_time"] = summarize_minimal_readback(screens["minimal_hook_time"])
    if "downstream_held_candidate" in receipt:
        candidate = receipt["downstream_held_candidate"]
        screen = receipt["downstream_dout_screens"]["held_interval"]
        pairs = [pair["arms"] for pair in screen["pairs"]
                 if pair["qualified"] and pair["cuts"][3] == ["same"] * 4 and pair["dout"]["5390"] == "same"
                 and pair["cuts"][4] == ["same", "different", "same", "same"] and pair["dout"]["5497"] == "different"]
        require(candidate["node"] == 5390 and candidate["output"] == "dQ" and candidate["consumer"] == 5425
                and candidate["source"] == "delayed_observation" and candidate["pairs"] == pairs
                and len(set(candidate["matching_saved_fields"])) == 11
                and candidate["consumer_difference_on_measured_path"] is True,
                "held candidate cannot substitute for hook-time evidence")
        result["downstream_held_candidate"] = {**candidate, "pair_count": len(pairs)}
    if "independent_local_5390_replays" in receipt:
        replays = receipt["independent_local_5390_replays"]
        require(len(replays) == 2 and len({row["job"] for row in replays}) == 2
                and all(row["node"] == 5390 and row["all_compared"] == 12
                        and 0 < len(row["same_operand_dq_only_replays"]) <= row["all_compared"] for row in replays),
                "the local 5390 replay evidence is incomplete")
        result["independent_local_5390_replays"] = [
            {"dq_only_count": len(row["same_operand_dq_only_replays"]),
             "max_abs": max(item["max_abs"] for item in row["same_operand_dq_only_replays"])}
            for row in replays]
    if "controlled_5390_replay" in receipt:
        result["controlled_5390_replay"] = summarize_5390_controls(receipt["controlled_5390_replay"])
    if "full_5390_witness" in receipt:
        result["full_5390_witness"] = summarize_full_5390_witness(receipt["full_5390_witness"])
    if "attention_backward_replay" in receipt:
        result["attention_backward_replay"] = summarize_attention(receipt["attention_backward_replay"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        result = summarize(json.loads(args.receipt.read_text(encoding="utf-8")))
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"receipt rejected: {exc}\n")


if __name__ == "__main__":
    main()
