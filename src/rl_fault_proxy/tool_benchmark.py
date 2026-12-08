"""Conservative, paired tool benchmark for a frozen fault-check suite.

Usage: python -m rl_fault_proxy.tool_benchmark SUITE BASELINE CANDIDATE
The suite digest binds case identities, declared truth, and decision limits.
Truth and heldout roles are producer declarations, not verified provenance.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any

from .contracts import ContractError, canonical_hash, load_json, nonempty, number, object_keys

_ROLES = {"development", "independent_heldout"}
_TRUTHS = {"fault", "healthy", "unknown"}
_STATUSES = {"completed", "failed", "timeout", "not_run"}
_PREDICTIONS = {"fault", "healthy", "abstain", "timeout"}
_QUALITY_KEYS = {"min_fault_recall", "max_healthy_false_positive_rate",
                 "max_first_detection_time_s", "min_heldout_localization_hit_rate"}


def _choice(value: Any, allowed: set[str], where: str) -> None:
    if not isinstance(value, str) or value not in allowed:
        raise ContractError(f"{where}: expected one of {sorted(allowed)}")


def _nullable_number(value: Any, where: str, *, integer: bool = False) -> None:
    if value is None:
        return
    number(value, where, nonnegative=True)
    if integer and (type(value) is not int):
        raise ContractError(f"{where}: expected nonnegative integer or null")


def _nullable_string(value: Any, where: str) -> None:
    if value is not None:
        nonempty(value, where)


def _finite_sum(values: list[int | float], where: str) -> float:
    try:
        total = math.fsum(values)
    except OverflowError as exc:
        raise ContractError(f"{where}: summed cost is not finite") from exc
    if not math.isfinite(total):
        raise ContractError(f"{where}: summed cost is not finite")
    return total


def validate_suite(value: Any) -> dict:
    object_keys(value, {"schema_version", "suite_id", "task_id", "cases", "limits"},
                {"quality_targets", "artifact_sha256", "check_mode"}, "suite")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ContractError("suite.schema_version: expected 1")
    for key in ("suite_id", "task_id"):
        nonempty(value[key], f"suite.{key}")
    if "check_mode" in value:
        _choice(value["check_mode"], {"detection", "localization"}, "suite.check_mode")
    if "artifact_sha256" in value:
        digest = value["artifact_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ContractError("suite.artifact_sha256: expected lowercase SHA-256")
    if "quality_targets" in value:
        targets = value["quality_targets"]
        object_keys(targets, _QUALITY_KEYS, set(), "suite.quality_targets")
        for key in _QUALITY_KEYS:
            _nullable_number(targets[key], f"suite.quality_targets.{key}")
        for key in ("min_fault_recall", "max_healthy_false_positive_rate",
                    "min_heldout_localization_hit_rate"):
            if targets[key] is not None and targets[key] > 1:
                raise ContractError(f"suite.quality_targets.{key}: expected at most 1")
        if value.get("check_mode", "detection") == "localization" and \
                targets["min_heldout_localization_hit_rate"] == 0:
            raise ContractError("suite.quality_targets.min_heldout_localization_hit_rate: localization target must be positive")
    limits = value["limits"]
    object_keys(limits, {"max_total_card_hours", "max_total_job_wall_time_s",
                         "max_false_positives", "max_missed_faults", "max_abstain_rate"},
                set(), "suite.limits")
    for key in ("max_total_card_hours", "max_total_job_wall_time_s", "max_abstain_rate"):
        _nullable_number(limits[key], f"suite.limits.{key}")
    for key in ("max_false_positives", "max_missed_faults"):
        _nullable_number(limits[key], f"suite.limits.{key}", integer=True)
    if limits["max_abstain_rate"] is not None and limits["max_abstain_rate"] > 1:
        raise ContractError("suite.limits.max_abstain_rate: expected at most 1")
    cases = value["cases"]
    if not isinstance(cases, list) or not cases:
        raise ContractError("suite.cases: expected nonempty list")
    ids = set()
    for i, case in enumerate(cases):
        where = f"suite.cases[{i}]"
        object_keys(case, {"id", "family", "role", "truth", "truth_location"}, set(), where)
        for key in ("id", "family"):
            nonempty(case[key], f"{where}.{key}")
        _choice(case["role"], _ROLES, f"{where}.role")
        _choice(case["truth"], _TRUTHS, f"{where}.truth")
        _nullable_string(case["truth_location"], f"{where}.truth_location")
        if case["truth"] != "fault" and case["truth_location"] is not None:
            raise ContractError(f"{where}.truth_location: only fault cases may locate a fault")
        if case["id"] in ids:
            raise ContractError(f"suite.cases: duplicate id {case['id']}")
        ids.add(case["id"])
    canonical_hash(value)
    return value


def suite_sha256(suite: dict) -> str:
    return canonical_hash(validate_suite(suite))


def _validate_run(value: Any, suite: dict, digest: str, where: str) -> dict:
    object_keys(value, {"schema_version", "suite_sha256", "run_id", "hardware", "model", "cases"},
                {"workload_artifact_sha256", "strategy_sha256"}, where)
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ContractError(f"{where}.schema_version: expected 1")
    if value["suite_sha256"] != digest:
        raise ContractError(f"{where}.suite_sha256: differs from frozen suite")
    if "strategy_sha256" in value:
        strategy = value["strategy_sha256"]
        if not isinstance(strategy, str) or len(strategy) != 64 or any(c not in "0123456789abcdef" for c in strategy):
            raise ContractError(f"{where}.strategy_sha256: expected lowercase SHA-256")
    if "workload_artifact_sha256" in value:
        artifact_digest = value["workload_artifact_sha256"]
        if not isinstance(artifact_digest, str) or len(artifact_digest) != 64 or \
                any(c not in "0123456789abcdef" for c in artifact_digest):
            raise ContractError(f"{where}.workload_artifact_sha256: expected lowercase SHA-256")
        if "artifact_sha256" in suite and artifact_digest != suite["artifact_sha256"]:
            raise ContractError(f"{where}.workload_artifact_sha256: differs from frozen suite artifact")
    nonempty(value["run_id"], f"{where}.run_id")
    object_keys(value["hardware"], {"device_class", "card_hour_unit"},
                {"device_count"}, f"{where}.hardware")
    for key in ("device_class", "card_hour_unit"):
        nonempty(value["hardware"][key], f"{where}.hardware.{key}")
    if "device_count" in value["hardware"] and (type(value["hardware"]["device_count"]) is not int or
                                                 value["hardware"]["device_count"] <= 0):
        raise ContractError(f"{where}.hardware.device_count: expected positive integer")
    object_keys(value["model"], {"id", "parameter_count", "task_id", "reproducible"},
                set(), f"{where}.model")
    for key in ("id", "task_id"):
        nonempty(value["model"][key], f"{where}.model.{key}")
    _nullable_number(value["model"]["parameter_count"], f"{where}.model.parameter_count", integer=True)
    if value["model"]["parameter_count"] == 0:
        raise ContractError(f"{where}.model.parameter_count: expected positive integer or null")
    if type(value["model"]["reproducible"]) is not bool:
        raise ContractError(f"{where}.model.reproducible: expected boolean")
    if value["model"]["task_id"] != suite["task_id"]:
        raise ContractError(f"{where}.model.task_id: differs from suite.task_id")
    rows = value["cases"]
    if not isinstance(rows, list):
        raise ContractError(f"{where}.cases: expected list")
    seen = set()
    for i, row in enumerate(rows):
        location = f"{where}.cases[{i}]"
        object_keys(row, {"id", "status", "prediction", "card_hours", "job_wall_time_s",
                          "first_detection_time_s", "diagnosed_location"}, set(), location)
        nonempty(row["id"], f"{location}.id")
        if row["id"] in seen:
            raise ContractError(f"{where}.cases: duplicate id {row['id']}")
        seen.add(row["id"])
        _choice(row["status"], _STATUSES, f"{location}.status")
        _choice(row["prediction"], _PREDICTIONS, f"{location}.prediction")
        for key in ("card_hours", "job_wall_time_s", "first_detection_time_s"):
            _nullable_number(row[key], f"{location}.{key}")
        _nullable_string(row["diagnosed_location"], f"{location}.diagnosed_location")
        if row["status"] == "completed" and row["prediction"] == "timeout":
            raise ContractError(f"{location}: completed case cannot predict timeout")
        if row["status"] == "timeout" and row["prediction"] != "timeout":
            raise ContractError(f"{location}: timeout case must predict timeout")
        if row["status"] in ("failed", "not_run") and row["prediction"] != "abstain":
            raise ContractError(f"{location}: failed/not_run case must predict abstain")
        if row["status"] == "not_run" and any(row[key] is not None for key in
                                               ("card_hours", "job_wall_time_s", "first_detection_time_s")):
            raise ContractError(f"{location}: not_run case must have null measured costs/timing")
        if row["prediction"] != "fault" and (row["first_detection_time_s"] is not None or
                                             row["diagnosed_location"] is not None):
            raise ContractError(f"{location}: detection time/location requires fault prediction")
        if row["first_detection_time_s"] is not None and row["job_wall_time_s"] is not None and \
                row["first_detection_time_s"] > row["job_wall_time_s"]:
            raise ContractError(f"{location}: first detection exceeds job wall time")
        if row["first_detection_time_s"] == 0:
            raise ContractError(f"{location}: first detection must be positive measured time")
    expected = {case["id"] for case in suite["cases"]}
    if seen != expected:
        raise ContractError(f"{where}.cases: missing={sorted(expected - seen)}, unexpected={sorted(seen - expected)}")
    return value


def _summarize(suite: dict, run: dict) -> dict:
    by_id = {row["id"]: row for row in run["cases"]}
    families: dict[str, dict[str, int]] = {}
    totals = {"fault_cases": 0, "missed_faults": 0, "healthy_cases": 0,
              "false_positives": 0, "unknown_truth_cases": 0, "correct_faults": 0,
              "correct_healthy": 0, "located_faults": 0, "locatable_faults": 0,
              "heldout_locatable_faults": 0, "heldout_located_faults": 0,
              "covered_cases": 0, "abstentions": 0, "timeouts": 0,
              "failed_cases": 0, "not_run_cases": 0}
    baseline_caught = set()
    false_positive_ids = set()
    located_ids = set()
    for case in suite["cases"]:
        row = by_id[case["id"]]
        fam = families.setdefault(case["family"], {"fault_cases": 0, "missed_faults": 0,
                                                   "healthy_cases": 0, "false_positives": 0})
        truth, pred = case["truth"], row["prediction"]
        if truth == "fault":
            totals["fault_cases"] += 1
            fam["fault_cases"] += 1
            if pred == "fault" and row["status"] == "completed":
                totals["correct_faults"] += 1
                baseline_caught.add(case["id"])
            else:
                totals["missed_faults"] += 1
                fam["missed_faults"] += 1
            if case["truth_location"] is not None:
                totals["locatable_faults"] += 1
                if case["role"] == "independent_heldout":
                    totals["heldout_locatable_faults"] += 1
                if pred == "fault" and row["diagnosed_location"] == case["truth_location"]:
                    totals["located_faults"] += 1
                    located_ids.add(case["id"])
                    if case["role"] == "independent_heldout":
                        totals["heldout_located_faults"] += 1
        elif truth == "healthy":
            totals["healthy_cases"] += 1
            fam["healthy_cases"] += 1
            if pred == "fault":
                totals["false_positives"] += 1
                fam["false_positives"] += 1
                false_positive_ids.add(case["id"])
            if pred == "healthy" and row["status"] == "completed":
                totals["correct_healthy"] += 1
        else:
            totals["unknown_truth_cases"] += 1
        if row["status"] == "completed" and pred in ("fault", "healthy"):
            totals["covered_cases"] += 1
        if pred == "abstain":
            totals["abstentions"] += 1
        if pred == "timeout":
            totals["timeouts"] += 1
        if row["status"] == "failed":
            totals["failed_cases"] += 1
        if row["status"] == "not_run":
            totals["not_run_cases"] += 1
    n = len(suite["cases"])
    totals["coverage_rate"] = totals["covered_cases"] / n
    totals["abstain_rate"] = (totals["abstentions"] + totals["timeouts"]) / n
    totals["localization_hit_rate"] = (totals["located_faults"] / totals["locatable_faults"]
                                        if totals["locatable_faults"] else None)
    totals["heldout_localization_hit_rate"] = (
        totals["heldout_located_faults"] / totals["heldout_locatable_faults"]
        if totals["heldout_locatable_faults"] else None)
    totals["fault_recall"] = totals["correct_faults"] / totals["fault_cases"] if totals["fault_cases"] else None
    totals["healthy_false_positive_rate"] = (
        totals["false_positives"] / totals["healthy_cases"] if totals["healthy_cases"] else None)
    costs = {}
    for field, output in (("card_hours", "total_card_hours"),
                          ("job_wall_time_s", "sum_independent_job_wall_time_s")):
        vals = [row[field] for row in run["cases"]]
        costs[output] = _finite_sum(vals, output) if all(v is not None for v in vals) else None
        costs[f"known_{output}"] = _finite_sum([v for v in vals if v is not None], f"known_{output}")
        costs[f"missing_{field}_count"] = sum(v is None for v in vals)
    return {"counts": totals, "by_family": families, "costs": costs,
            "caught_fault_ids": sorted(baseline_caught),
            "false_positive_ids": sorted(false_positive_ids),
            "correct_location_ids": sorted(located_ids)}


def assess(suite_value: Any, baseline_value: Any, candidate_value: Any) -> dict:
    suite = validate_suite(suite_value)
    digest = suite_sha256(suite)
    baseline = _validate_run(baseline_value, suite, digest, "baseline")
    candidate = _validate_run(candidate_value, suite, digest, "candidate")
    if baseline["run_id"] == candidate["run_id"]:
        raise ContractError("baseline and candidate require different run_id values")
    if baseline["hardware"] != candidate["hardware"]:
        raise ContractError("hardware device_class/card_hour_unit differ; costs are not comparable")
    b, c = _summarize(suite, baseline), _summarize(suite, candidate)
    bt, ct = b["counts"], c["counts"]
    bc, cc = b["costs"], c["costs"]
    limits = suite["limits"]
    targets = suite.get("quality_targets")
    reasons = []
    if "artifact_sha256" not in suite:
        reasons.append("frozen_artifact_digest_missing")
    if "workload_artifact_sha256" not in baseline or "workload_artifact_sha256" not in candidate:
        reasons.append("run_workload_artifact_digest_missing")
    if "device_count" not in baseline["hardware"] or "device_count" not in candidate["hardware"]:
        reasons.append("device_count_missing")
    if targets is None or any(targets[key] is None for key in
                              ("min_fault_recall", "max_healthy_false_positive_rate",
                               "max_first_detection_time_s")):
        reasons.append("frozen_quality_targets_missing")
    if suite.get("check_mode", "detection") == "localization":
        if targets is None or targets["min_heldout_localization_hit_rate"] is None:
            reasons.append("heldout_localization_target_missing")
        if ct["heldout_locatable_faults"] == 0:
            reasons.append("heldout_location_labels_missing")
    if any(v is None for v in limits.values()):
        reasons.append("frozen_budget_or_quality_limit_missing")
    if any(case["truth"] == "unknown" for case in suite["cases"]):
        reasons.append("unknown_authoritative_truth")
    heldout_truths = {case["truth"] for case in suite["cases"]
                      if case["role"] == "independent_heldout"}
    if not {"fault", "healthy"} <= heldout_truths:
        reasons.append("declared_heldout_lacks_fault_or_healthy_control")
    if not baseline["model"]["reproducible"] or not candidate["model"]["reproducible"]:
        reasons.append("model_run_not_reproducible")
    baseline_rows = {row["id"]: row for row in baseline["cases"]}
    candidate_rows = {row["id"]: row for row in candidate["cases"]}
    for label, rows in (("baseline", baseline_rows), ("candidate", candidate_rows)):
        for case in suite["cases"]:
            row = rows[case["id"]]
            if row["status"] != "completed":
                reasons.append(f"{label}_execution_incomplete")
                break
            if row["prediction"] == "abstain" and not (
                case["role"] == "development" and case["truth"] == "healthy" and
                row["card_hours"] is not None and row["job_wall_time_s"] is not None
            ):
                reasons.append(f"{label}_ineligible_abstention")
                break
    if any(candidate_rows[case["id"]]["prediction"] != "fault" for case in suite["cases"]
           if case["truth"] == "fault"):
        reasons.append("candidate_known_fault_not_detected")
    if any(candidate_rows[case["id"]]["prediction"] != case["truth"] for case in suite["cases"]
           if case["role"] == "independent_heldout" and case["truth"] in ("fault", "healthy")):
        reasons.append("candidate_heldout_control_incorrect")
    for case in suite["cases"]:
        if case["truth"] != "fault":
            continue
        old, new = baseline_rows[case["id"]], candidate_rows[case["id"]]
        if old["prediction"] == "fault" and old["status"] == "completed":
            if old["first_detection_time_s"] is None:
                reasons.append("baseline_detection_time_missing")
            if new["prediction"] == "fault" and new["status"] == "completed":
                if new["first_detection_time_s"] is None:
                    reasons.append("candidate_detection_time_missing")
                elif old["first_detection_time_s"] is not None and \
                        new["first_detection_time_s"] > old["first_detection_time_s"]:
                    reasons.append("candidate_first_detection_slower")
        elif new["prediction"] == "fault" and new["status"] == "completed" and \
                new["first_detection_time_s"] is None:
            reasons.append("candidate_detection_time_missing")
        if targets is not None and targets["max_first_detection_time_s"] is not None and \
                new["prediction"] == "fault" and new["first_detection_time_s"] is not None and \
                new["first_detection_time_s"] > targets["max_first_detection_time_s"]:
            reasons.append("first_detection_time_target_exceeded")
    if targets is not None:
        if targets["min_fault_recall"] is not None and ct["fault_recall"] is not None and \
                ct["fault_recall"] < targets["min_fault_recall"]:
            reasons.append("fault_recall_target_missed")
        if targets["max_healthy_false_positive_rate"] is not None and \
                ct["healthy_false_positive_rate"] is not None and \
                ct["healthy_false_positive_rate"] > targets["max_healthy_false_positive_rate"]:
            reasons.append("false_positive_rate_target_exceeded")
        if suite.get("check_mode", "detection") == "localization" and \
                targets["min_heldout_localization_hit_rate"] is not None and \
                ct["heldout_localization_hit_rate"] is not None and \
                ct["heldout_localization_hit_rate"] < targets["min_heldout_localization_hit_rate"]:
            reasons.append("heldout_localization_target_missed")
    if cc["total_card_hours"] is None or bc["total_card_hours"] is None:
        reasons.append("card_hours_missing")
    if cc["sum_independent_job_wall_time_s"] is None or bc["sum_independent_job_wall_time_s"] is None:
        reasons.append("job_wall_time_missing")
    lost = sorted(set(b["caught_fault_ids"]) - set(c["caught_fault_ids"]))
    new_false_positives = sorted(set(c["false_positive_ids"]) - set(b["false_positive_ids"]))
    lost_locations = sorted(set(b["correct_location_ids"]) - set(c["correct_location_ids"]))
    if lost:
        reasons.append("candidate_lost_baseline_caught_faults")
    if new_false_positives:
        reasons.append("candidate_added_false_positives")
    if lost_locations:
        reasons.append("candidate_lost_correct_locations")
    if ct["missed_faults"] > bt["missed_faults"] or ct["false_positives"] > bt["false_positives"]:
        reasons.append("candidate_quality_regression")
    if limits["max_missed_faults"] is not None and ct["missed_faults"] > limits["max_missed_faults"]:
        reasons.append("missed_fault_limit_exceeded")
    if limits["max_false_positives"] is not None and ct["false_positives"] > limits["max_false_positives"]:
        reasons.append("false_positive_limit_exceeded")
    if limits["max_abstain_rate"] is not None and ct["abstain_rate"] > limits["max_abstain_rate"]:
        reasons.append("abstain_limit_exceeded")
    if limits["max_total_card_hours"] is not None and cc["total_card_hours"] is not None and \
            cc["total_card_hours"] > limits["max_total_card_hours"]:
        reasons.append("card_hour_budget_exceeded")
    if limits["max_total_job_wall_time_s"] is not None and \
            cc["sum_independent_job_wall_time_s"] is not None and \
            cc["sum_independent_job_wall_time_s"] > limits["max_total_job_wall_time_s"]:
        reasons.append("job_wall_time_budget_exceeded")
    if cc["total_card_hours"] is not None and bc["total_card_hours"] is not None and \
            cc["sum_independent_job_wall_time_s"] is not None and \
            bc["sum_independent_job_wall_time_s"] is not None:
        card_better_or_equal = cc["total_card_hours"] <= bc["total_card_hours"]
        wall_better_or_equal = (cc["sum_independent_job_wall_time_s"] <=
                                bc["sum_independent_job_wall_time_s"])
        strictly_better = (cc["total_card_hours"] < bc["total_card_hours"] or
                           cc["sum_independent_job_wall_time_s"] < bc["sum_independent_job_wall_time_s"])
        if not (card_better_or_equal and wall_better_or_equal and strictly_better):
            reasons.append("candidate_cost_not_pareto_improved")
    proven_regressions = {"candidate_lost_baseline_caught_faults", "candidate_added_false_positives",
                          "candidate_lost_correct_locations", "candidate_quality_regression",
                          "candidate_known_fault_not_detected", "candidate_heldout_control_incorrect",
                          "candidate_first_detection_slower", "first_detection_time_target_exceeded",
                          "fault_recall_target_missed", "false_positive_rate_target_exceeded",
                          "heldout_localization_target_missed",
                          "missed_fault_limit_exceeded", "false_positive_limit_exceeded",
                          "abstain_limit_exceeded", "card_hour_budget_exceeded",
                          "job_wall_time_budget_exceeded", "candidate_cost_not_pareto_improved"}
    if proven_regressions.intersection(reasons):
        decision = "keep_baseline"
    elif reasons:
        decision = "retest"
    else:
        decision = "no_regression_candidate_for_target_check"
    bm, cm = baseline["model"], candidate["model"]
    size_comparable = (bm["reproducible"] and cm["reproducible"] and
                       bm["task_id"] == cm["task_id"] and
                       bm["parameter_count"] is not None and cm["parameter_count"] is not None)
    return {"schema_version": 1, "suite_id": suite["suite_id"], "suite_sha256": digest,
            "artifact_sha256_declared": suite.get("artifact_sha256"),
            "truth_and_heldout_independence_verified": False,
            "hardware_and_device_count_verified": False,
            "model_reproducibility_verified": False,
            "actual_workload_execution_verified": False,
            "authoritative_truth_verified": False,
            "billing_verified": False,
            "publication_authorized": False,
            "wall_time_interpretation": "sum of independent case job durations; not concurrent end-to-end latency",
            "hardware": baseline["hardware"], "limits": limits,
            "quality_targets": targets,
            "planned_case_coverage_rate": 1.0,
            "coverage_interpretation": "all frozen case rows present; prediction coverage excludes abstain and timeout",
            "abstention_interpretation": "only completed, costed healthy development abstentions can satisfy a nonzero budget",
            "baseline": {"run_id": baseline["run_id"], **b},
            "candidate": {"run_id": candidate["run_id"], **c},
            "lost_baseline_caught_fault_ids": lost,
            "new_false_positive_ids": new_false_positives,
            "lost_correct_location_ids": lost_locations,
            "model_size": {"comparable": size_comparable,
                           "baseline_parameter_count": bm["parameter_count"],
                           "candidate_parameter_count": cm["parameter_count"],
                           "interpretation": "same declared task and self-reported reproducibility only"},
            "decision": decision, "reasons": sorted(set(reasons)),
            "decision_scope": "next target check only; no statistical or global optimality claim"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite")
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args(argv)
    try:
        result = assess(load_json(args.suite), load_json(args.baseline), load_json(args.candidate))
    except ContractError as exc:
        print(f"benchmark: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
