"""Bounded, deterministic selection of fixed-cost diagnostic probe sets."""

from __future__ import annotations

from itertools import combinations
from typing import Any

from .contracts import ContractError, canonical_hash, nonempty, object_keys, parse_json

MAX_PROBES = 16
MAX_PLANS = (1 << MAX_PROBES) - 1


def _object(value: Any, where: str) -> dict:
    if isinstance(value, (str, bytes)):
        value = parse_json(value, where)
    if not isinstance(value, dict):
        raise ContractError(f"{where}: expected object")
    return value


def _matrix(value: Any, split: str) -> dict:
    matrix = _object(value, "matrix")
    object_keys(matrix, {"schema_version", "task_id", "split", "cost_unit", "probes", "cases"}, set(), "matrix")
    if type(matrix["schema_version"]) is not int or matrix["schema_version"] != 1:
        raise ContractError("matrix.schema_version: expected 1")
    nonempty(matrix["task_id"], "matrix.task_id")
    nonempty(matrix["cost_unit"], "matrix.cost_unit")
    if matrix["split"] != split:
        raise ContractError(f"matrix.split: expected {split}")
    probes = matrix["probes"]
    if not isinstance(probes, list) or not 1 <= len(probes) <= MAX_PROBES:
        raise ContractError(f"matrix.probes: expected 1..{MAX_PROBES} probes")
    probe_ids = set()
    for probe in probes:
        object_keys(probe, {"id", "cost"}, set(), "probe")
        nonempty(probe["id"], "probe.id")
        if probe["id"] in probe_ids:
            raise ContractError("duplicate probe ID")
        probe_ids.add(probe["id"])
        if type(probe["cost"]) is not int or probe["cost"] <= 0:
            raise ContractError("probe.cost: expected positive integer")
    cases = matrix["cases"]
    if not isinstance(cases, list) or len(cases) < 2:
        raise ContractError("matrix.cases: expected at least two cases")
    case_ids, truths = set(), set()
    for case in cases:
        object_keys(case, {"id", "group_id", "truth", "outcomes"}, set(), "case")
        nonempty(case["id"], "case.id")
        nonempty(case["group_id"], "case.group_id")
        if case["id"] in case_ids:
            raise ContractError("duplicate case ID")
        case_ids.add(case["id"])
        if type(case["truth"]) is not str or case["truth"] not in ("fault", "healthy"):
            raise ContractError("case.truth: expected fault or healthy")
        truths.add(case["truth"])
        outcomes = case["outcomes"]
        if not isinstance(outcomes, dict) or set(outcomes) != probe_ids:
            raise ContractError("case.outcomes: expected exactly every probe ID")
        if any(type(v) is not str or v not in ("alert", "clear", "unknown") for v in outcomes.values()):
            raise ContractError("case.outcomes: expected alert, clear, or unknown")
    if truths != {"fault", "healthy"}:
        raise ContractError("matrix.cases: expected fault and healthy controls")
    canonical_hash(matrix)
    return matrix


def _score(cases: list[dict], selected: tuple[str, ...]) -> dict:
    correct = false_alerts = missed_faults = unknown = 0
    for case in cases:
        values = [case["outcomes"][p] for p in selected]
        prediction = "fault" if "alert" in values else "healthy" if all(v == "clear" for v in values) else "unknown"
        if prediction == "unknown":
            unknown += 1
        elif prediction == case["truth"]:
            correct += 1
        elif prediction == "fault":
            false_alerts += 1
        else:
            missed_faults += 1
    return {"cases": len(cases), "correct": correct, "false_alerts": false_alerts,
            "missed_faults": missed_faults, "unknown": unknown}


def fit(matrix: Any, *, max_plans: int = 4096) -> dict:
    """Find a zero-error set by fixed nominal additive cost, count, then ID.

    An exhausted budget never establishes optimality or infeasibility. Strict JSON
    text/bytes detects duplicate JSON keys; Python objects cannot represent them.
    """
    m = _matrix(matrix, "development")
    if type(max_plans) is not int or not 1 <= max_plans <= MAX_PLANS:
        raise ContractError(f"max_plans: expected integer in 1..{MAX_PLANS}")
    costs = {p["id"]: p["cost"] for p in m["probes"]}
    ids = tuple(sorted(costs))
    plans = sorted((sum(costs[p] for p in selected), size, selected)
                   for size in range(1, len(ids) + 1) for selected in combinations(ids, size))
    for rank, (cost, _, selected) in enumerate(plans[:max_plans], 1):
        effect = _score(m["cases"], selected)
        if effect["correct"] == len(m["cases"]):
            return {"schema_version": 1, "status": "optimal", "task_id": m["task_id"],
                    "cost_unit": m["cost_unit"], "cost_model": "fixed_additive_no_early_stop",
                    "training_sha256": canonical_hash(m), "max_plans": max_plans,
                    "plans_considered": rank, "case_comparisons": rank * len(m["cases"]),
                    "total_candidate_plans": len(plans), "selected_probes": list(selected),
                    "total_cost": cost, "development_effect": effect}
    considered = min(len(plans), max_plans)
    return {"schema_version": 1, "status": "no_solution" if considered == len(plans) else "budget_exhausted",
            "task_id": m["task_id"], "cost_unit": m["cost_unit"],
            "cost_model": "fixed_additive_no_early_stop", "training_sha256": canonical_hash(m),
            "max_plans": max_plans, "plans_considered": considered,
            "case_comparisons": considered * len(m["cases"]),
            "total_candidate_plans": len(plans), "selected_probes": [], "total_cost": None,
            "development_effect": None}


def evaluate(training_matrix: Any, frozen_fit: Any, eval_matrix: Any) -> dict:
    """Recompute the frozen fit and assess an ID/group-disjoint heldout matrix."""
    training = _matrix(training_matrix, "development")
    frozen = _object(frozen_fit, "frozen_fit")
    object_keys(frozen, {"schema_version", "status", "task_id", "cost_unit", "cost_model",
                         "training_sha256", "max_plans", "plans_considered", "case_comparisons",
                         "total_candidate_plans", "selected_probes", "total_cost", "development_effect"},
                set(), "frozen_fit")
    expected = fit(training, max_plans=frozen["max_plans"])
    try:
        matches = canonical_hash(frozen) == canonical_hash(expected)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ContractError(f"frozen_fit: invalid JSON value: {exc}") from exc
    if not matches:
        raise ContractError("frozen_fit: does not match recomputed training fit")
    evaluation = _matrix(eval_matrix, "heldout")
    if evaluation["task_id"] != training["task_id"] or evaluation["cost_unit"] != training["cost_unit"]:
        raise ContractError("heldout task_id or cost_unit mismatch")
    if {p["id"]: p["cost"] for p in training["probes"]} != {p["id"]: p["cost"] for p in evaluation["probes"]}:
        raise ContractError("heldout probe IDs or costs mismatch")
    if ({c["id"] for c in training["cases"]} & {c["id"] for c in evaluation["cases"]} or
            {c["group_id"] for c in training["cases"]} & {c["group_id"] for c in evaluation["cases"]}):
        raise ContractError("heldout case IDs and group IDs must be disjoint from development")
    binding = {"training_sha256": frozen["training_sha256"],
               "frozen_fit_sha256": canonical_hash(frozen),
               "selected_probes": list(frozen["selected_probes"]),
               "total_cost": frozen["total_cost"]}
    if frozen["status"] != "optimal":
        return {"schema_version": 1, "status": "not_evaluable", "reason": frozen["status"],
                "next_step": "increase_search_budget" if frozen["status"] == "budget_exhausted" else "return_to_development",
                "heldout_sha256": canonical_hash(evaluation), "heldout_effect": None, **binding}
    effect = _score(evaluation["cases"], tuple(frozen["selected_probes"]))
    passed = effect["correct"] == effect["cases"]
    return {"schema_version": 1,
            "status": "passed_heldout" if passed else "failed_heldout",
            "next_step": "requires_target_device" if passed else "return_to_development",
            "heldout_sha256": canonical_hash(evaluation), "heldout_effect": effect, **binding}
