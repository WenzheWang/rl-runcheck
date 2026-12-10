"""Audit a frozen, positionwise prefill/decode/actor layer trace receipt."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import math
import re
from typing import Any

from .contracts import ContractError, canonical_hash, nonempty, number, object_keys, string_list

PAIRS = ("prefill_decode", "prefill_actor", "decode_actor")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_CONTROL_FIELDS = {"stage", "position", "changed_variable", "shared_input_max_abs",
                   "observed_output_max_abs", "replayed_output_max_abs"}


def _hash(value: Any, where: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ContractError(f"{where}: expected lowercase SHA-256")


def _consistent_gap(observed, replayed, residuals):
    return abs(replayed - observed) <= sum(residuals.values())


def _control_repairs(row):
    """Identify measurements that prevent an unsuccessful schema 2 replay from being comparable."""
    repairs = []
    if row["shared_input_max_abs"] != 0:
        repairs.append("match_shared_inputs")
    observed = row["observed_output_max_abs"]
    replayed = row["replayed_output_max_abs"]
    residuals = row["replay_residuals"]
    left, right = residuals.values()
    # These four max-norm distances connect the recorded and replayed outputs
    # in a loop. Each distance is bounded by the sum of the other three.
    if not _consistent_gap(observed, replayed, residuals) or abs(left - right) > observed + replayed:
        repairs.append("remeasure_outputs_and_residuals")
    return repairs


def _layout(spec: Any) -> tuple[range | list[int], tuple[str, ...]]:
    object_keys(spec, {"schema_version", "checkpoint_sha256", "trajectory_sha256",
                       "positions", "stages", "absolute_tolerance"}, {"pairs", "probe_scope_sha256"}, "spec")
    version = spec["schema_version"]
    if type(version) is not int or version not in (1, 2):
        raise ContractError("spec: expected schema_version 1 or 2")
    for name in ("checkpoint_sha256", "trajectory_sha256"):
        _hash(spec[name], f"spec.{name}")
    string_list(spec["stages"], "spec.stages")
    if not spec["stages"]:
        raise ContractError("spec.stages: expected nonempty list")
    number(spec["absolute_tolerance"], "spec.absolute_tolerance", nonnegative=True)
    if version == 1:
        if ("pairs" in spec or "probe_scope_sha256" in spec or
                type(spec["positions"]) is not int or spec["positions"] <= 0):
            raise ContractError("schema 1 requires a positive positions count and all three pairs")
        # Delay allocation until the row lengths have been checked.
        return range(spec["positions"]), PAIRS
    positions = spec["positions"]
    _hash(spec.get("probe_scope_sha256"), "spec.probe_scope_sha256")
    if (not isinstance(positions, list) or not positions or
            any(type(p) is not int or p < 0 for p in positions) or
            any(previous >= current for previous, current in zip(positions, positions[1:]))):
        raise ContractError("spec.positions: expected strictly increasing nonnegative response indices")
    pairs = spec.get("pairs")
    string_list(pairs, "spec.pairs")
    if not pairs or any(pair not in PAIRS for pair in pairs):
        raise ContractError("spec.pairs: expected a nonempty selection of known comparisons")
    return positions, tuple(pairs)


def _evidence(evidence: Any, spec: dict, pairs: tuple[str, ...], position_count: int) -> dict[str, list[list[float]]]:
    object_keys(evidence, {"schema_version", "spec_sha256", "pairs", "controls"}, set(), "evidence")
    if type(evidence["schema_version"]) is not int or evidence["schema_version"] != spec["schema_version"]:
        raise ContractError("evidence.schema_version differs from frozen spec")
    _hash(evidence["spec_sha256"], "evidence.spec_sha256")
    if evidence["spec_sha256"] != canonical_hash(spec):
        raise ContractError("evidence.spec_sha256 differs from frozen spec")
    object_keys(evidence["pairs"], set(pairs), set(), "evidence.pairs")
    values: dict[str, list[list[float]]] = {}
    for pair in pairs:
        rows = evidence["pairs"][pair]
        if not isinstance(rows, list) or len(rows) != len(spec["stages"]):
            raise ContractError(f"evidence.pairs.{pair}: expected every ordered stage")
        values[pair] = []
        for index, row in enumerate(rows):
            where = f"evidence.pairs.{pair}[{index}]"
            object_keys(row, {"stage", "position_max_abs"}, set(), where)
            if row["stage"] != spec["stages"][index]:
                raise ContractError(f"{where}.stage: differs from frozen order")
            deltas = row["position_max_abs"]
            if not isinstance(deltas, list) or len(deltas) != position_count:
                raise ContractError(f"{where}.position_max_abs: expected {position_count} positions")
            for delta in deltas:
                number(delta, f"{where}.position_max_abs", nonnegative=True)
            values[pair].append(deltas)
    return values


def _assess(spec: dict, evidence: dict) -> dict:
    """Validate a receipt and identify the first instrumented difference at each position."""
    positions, pairs = _layout(spec)
    version = spec["schema_version"]
    count = spec["positions"] if version == 1 else len(positions)
    values = _evidence(evidence, spec, pairs, count)
    offsets = {position: offset for offset, position in enumerate(positions)} if version == 2 else None
    tolerance = spec["absolute_tolerance"]
    stages = spec["stages"]
    controls = evidence["controls"]
    if not isinstance(controls, list):
        raise ContractError("evidence.controls: expected list")
    assessments = []
    seen = set()
    for index, row in enumerate(controls):
        where = f"evidence.controls[{index}]"
        if version == 1:
            object_keys(row, _CONTROL_FIELDS | {"prefill_replay_residual", "decode_replay_residual"}, set(), where)
            pair = "prefill_decode"
            residuals = {"prefill": row["prefill_replay_residual"], "decode": row["decode_replay_residual"]}
        else:
            object_keys(row, _CONTROL_FIELDS | {"pair", "replay_residuals"}, set(), where)
            pair = row["pair"]
            if not isinstance(pair, str) or pair not in pairs:
                raise ContractError(f"{where}.pair: outside frozen comparisons")
            residuals = row["replay_residuals"]
            object_keys(residuals, set(pair.split("_")), set(), f"{where}.replay_residuals")
        for side, value in residuals.items():
            number(value, f"{where}.{side}_replay_residual", nonnegative=True)
        stage = row["stage"]
        if not isinstance(stage, str) or stage not in stages:
            raise ContractError(f"{where}.stage: unknown stage")
        position = row["position"]
        if type(position) is not int or position not in (positions if offsets is None else offsets):
            raise ContractError(f"{where}.position: outside frozen trajectory")
        offset = position if offsets is None else offsets[position]
        nonempty(row["changed_variable"], f"{where}.changed_variable")
        identity = (pair, stage, position) if version == 1 else (pair, stage, position, row["changed_variable"])
        if identity in seen:
            raise ContractError(f"{where}: duplicate control for this comparison and position")
        seen.add(identity)
        for field in _CONTROL_FIELDS - {"stage", "position", "changed_variable"}:
            number(row[field], f"{where}.{field}", nonnegative=True)
        stage_index = stages.index(stage)
        observed = values[pair][stage_index][offset]
        declared = row["observed_output_max_abs"]
        if not math.isclose(declared, observed, rel_tol=1e-12, abs_tol=1e-15):
            raise ContractError(f"{where}.observed_output_max_abs: differs from paired trace")
        earlier_aligned = all(values[pair][before][offset] <= tolerance
                              for before in range(stage_index))
        residual = max(residuals.values())
        replayed = row["replayed_output_max_abs"]
        replay_consistent = _consistent_gap(declared, replayed, residuals)
        reproduced = (earlier_aligned and row["shared_input_max_abs"] == 0
                      and observed > tolerance and replayed > tolerance and residual <= tolerance
                      and replay_consistent)
        reasons = []
        if not earlier_aligned:
            reasons.append(f"earlier {pair} divergence at position")
        if row["shared_input_max_abs"] != 0:
            reasons.append("shared input differs")
        if observed <= tolerance:
            reasons.append("observed output within tolerance")
        if replayed <= tolerance:
            reasons.append("replayed output within tolerance")
        if residual > tolerance:
            reasons.append("replay residual exceeds tolerance")
        if not replay_consistent:
            reasons.append("replayed output differs from observed output")
        assessments.append({**row, "status": "reproduced" if reproduced else "inconclusive", "reasons": reasons})

    pair_results = {}
    divergent = False
    for pair in pairs:
        first = None
        by_position = [None] * len(positions)
        for index, deltas in enumerate(values[pair]):
            above = [offset for offset, delta in enumerate(deltas) if delta > tolerance]
            if above and first is None:
                first = {"stage": stages[index], "positions": [positions[i] for i in above],
                         "max_abs": max(deltas[i] for i in above)}
                divergent = True
            for offset in above:
                if by_position[offset] is None:
                    by_position[offset] = {"stage": stages[index], "max_abs": deltas[offset]}
        pair_results[pair] = {"first_divergence": first, "first_divergence_by_position": by_position}
    status = ("aligned" if not divergent else
              "divergence_reproduced" if any(row["status"] == "reproduced" for row in assessments)
              else "divergence_unresolved")
    return {"schema_version": version, "spec_sha256": evidence["spec_sha256"],
            "status": status, "pairs": pair_results, "controls": assessments}


def audit(spec: dict, evidence: dict, *, prior: tuple[dict, dict] | None = None) -> dict:
    """Classify the current receipt and choose experiments supported by comparable observations."""
    result = _assess(spec, evidence)
    if spec["schema_version"] == 1:
        if prior is not None:
            raise ContractError("replay hints require a schema 2 trace")
        return result
    groups = defaultdict(_ReplayHistory)
    _index_controls(groups, spec, result)
    provenance = {}
    if prior is not None:
        prior_spec, prior_evidence = prior
        previous = _assess(prior_spec, prior_evidence)
        provenance = {"prior_spec_sha256": previous["spec_sha256"], "prior_evidence_sha256": canonical_hash(prior_evidence)}
        scope = ("schema_version", "checkpoint_sha256", "probe_scope_sha256", "pairs", "stages", "absolute_tolerance")
        if all(spec[key] == prior_spec.get(key) for key in scope):
            _index_controls(groups, prior_spec, previous)
        else:
            provenance["prior_status"] = "different_scope"
    result.update(_next_replay(spec, result["pairs"], result["controls"], groups, provenance))
    return result


def _pending_replay(pair, stage, position, trials):
    action = {"kind": "replay_matched_inputs", "pair": pair, "stage": stage, "position": position}
    measured_misses = []
    evidence_needed = {}
    for row in trials:
        change = row["changed_variable"]
        repairs = _control_repairs(row)
        if repairs:
            evidence_needed[change] = repairs
        else:
            measured_misses.append(change)
    if measured_misses:
        action["tested_without_reproduction"] = sorted(measured_misses)
    if evidence_needed:
        action["kind"] = "inspect_inconclusive_control"
        action["evidence_needed"] = evidence_needed
    return action


def _next_replay(spec, pair_results, assessments, groups, provenance):
    """Preserve diagnostic priority, even when the next runnable experiment is elsewhere."""
    positions = spec["positions"]
    trajectory = spec["trajectory_sha256"]
    controls = {}
    for row in assessments:
        controls.setdefault((row["pair"], row["stage"], row["position"]), []).append(row)
    order = {stage: index for index, stage in enumerate(spec["stages"])}
    confirmed = 0
    best_key = None
    selected = None
    for pair_index, (pair, result) in enumerate(pair_results.items()):
        verified = []
        matching_experiments = {}
        outstanding = 0
        for position, first in zip(positions, result["first_divergence_by_position"]):
            if first is None:
                continue
            stage = first["stage"]
            trials = controls.get((pair, stage, position), [])
            matched = [row["changed_variable"] for row in trials if row["status"] == "reproduced"]
            if matched:
                verified.append(position)
                matching_experiments[str(position)] = matched
                continue
            outstanding += 1
            key = (order[stage], -first["max_abs"], position, pair_index)
            if best_key is None or key < best_key:
                best_key = key
                selected = (pair, stage, position, trials)
        result["reproduced_positions"] = verified
        result["matching_experiments_by_position"] = matching_experiments
        result["unresolved_count"] = outstanding
        confirmed += len(verified)
    if selected is not None:
        status = "divergence_partially_reproduced" if confirmed else "divergence_unresolved"
        action = _pending_replay(*selected)
    elif confirmed:
        status, action = "divergence_reproduced", {"kind": "verify_full_trajectory"}
    else:
        status, action = "aligned", {"kind": "no_replay_in_scope"}
    plan = {"status": status, "response_positions": positions, "next_probe": action}
    if not (groups or provenance):
        return plan
    hint = {"status": "no_new_replay_requested", "suggested_change": None}
    if action["kind"] == "replay_matched_inputs":
        group = groups.get((action["pair"], action["stage"]))
        hint = group.hint(trajectory, action) if group else {"status": "no_matching_control", "suggested_change": None}
    if provenance.get("prior_status") == "different_scope" and not hint.get("comparisons"):
        hint = {**hint, "status": "different_scope"}
    plan["history"] = {**provenance, **hint}
    if hint["suggested_change"] is not None:
        action["suggested_change"] = hint["suggested_change"]
    elif selected and groups:
        other = _runnable_elsewhere(positions, order, pair_results, controls, groups, trajectory, action)
        if other is not None:
            plan["runnable_probe"] = other
    return plan


class _ReplayHistory:
    """Distinct comparable trial outcomes for one pair and stage in a single scope."""

    def __init__(self):
        self.sites = {}
        self.totals = {}
        self.conflicts = set()
        self.unseen_site_hint = None

    def add(self, site, variable, reproduced):
        outcomes = self.sites.setdefault(site, {})
        if variable in outcomes:
            if outcomes[variable] != reproduced:
                self.conflicts.add(site)
            return
        outcomes[variable] = reproduced
        count = self.totals.setdefault(variable, {"reproduced": 0, "did_not_reproduce": 0})
        count["reproduced" if reproduced else "did_not_reproduce"] += 1

    def hint(self, trajectory, action):
        site = (trajectory, action["position"])
        local = self.sites.get(site, {})
        tried = action.get("tested_without_reproduction", ())
        if not local and not tried and self.unseen_site_hint is not None:
            return self.unseen_site_hint
        if len(self.conflicts) > int(site in self.conflicts):
            return {"status": "conflicting_observations", "suggested_change": None}
        comparisons = {}
        for name, count in self.totals.items():
            yes = count["reproduced"] - int(local.get(name) is True)
            no = count["did_not_reproduce"] - int(local.get(name) is False)
            if yes or no:
                comparisons[name] = {"reproduced": yes, "did_not_reproduce": no}
        sites = len(self.sites) - int(bool(local))
        matches = {name for name, count in comparisons.items() if count["reproduced"]}
        untried = matches.difference(tried)
        undefeated = [name for name in untried if not comparisons[name]["did_not_reproduce"]]
        suggestion = None
        if not matches:
            status = "no_matching_control"
        elif not untried:
            status = "no_untried_change"
        elif len(undefeated) == 1 and comparisons[undefeated[0]]["reproduced"] == sites:
            status, suggestion = "retest_suggested_change", undefeated[0]
        else:
            status = "conflicting_changes"
        result = {"status": status, "suggested_change": suggestion, "comparisons": comparisons}
        if not local and not tried:
            self.unseen_site_hint = result
        return result


def _index_controls(groups, spec, report):
    for row in report["controls"]:
        pair, stage, position = row["pair"], row["stage"], row["position"]
        index = bisect_left(spec["positions"], position)
        first = report["pairs"][pair]["first_divergence_by_position"][index]
        if first is not None and first["stage"] == stage and not _control_repairs(row):
            groups[pair, stage].add((spec["trajectory_sha256"], position), row["changed_variable"],
                                    row["status"] == "reproduced")


def _runnable_elsewhere(positions, order, pair_results, controls, groups, trajectory, primary):
    best_key = None
    best = None
    for pair_index, (pair, result) in enumerate(pair_results.items()):
        for position, first in zip(positions, result["first_divergence_by_position"]):
            if first is None or (pair, position) == (primary["pair"], primary["position"]):
                continue
            stage = first["stage"]
            group = groups.get((pair, stage))
            if group is None or str(position) in result["matching_experiments_by_position"]:
                continue
            priority = (order[stage], -first["max_abs"], position, pair_index)
            if best_key is not None and best_key[0] is False and priority >= best_key[1]:
                continue
            action = _pending_replay(pair, stage, position, controls.get((pair, stage, position), ()))
            if action["kind"] != "replay_matched_inputs":
                continue
            hint = group.hint(trajectory, action)
            change = hint["suggested_change"]
            exploratory = change is None
            if exploratory:
                if hint["status"] != "conflicting_changes":
                    continue
                tried = action.get("tested_without_reproduction", ())
                untried = [name for name, c in hint["comparisons"].items() if c["reproduced"] and name not in tried]
                if len(untried) != 1 or not hint["comparisons"][untried[0]]["did_not_reproduce"]:
                    continue
                change = untried[0]
                action.update(kind="test_mixed_history", changed_variable=change, comparisons=hint["comparisons"][change])
            else:
                action["suggested_change"] = change
            key = (exploratory, priority)
            if best_key is None or key < best_key:
                best_key, best = key, action
    return best
