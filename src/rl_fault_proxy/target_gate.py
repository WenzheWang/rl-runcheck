"""Check a frozen diagnostic strategy against evaluator-supplied target evidence."""

from __future__ import annotations

import re

from .contracts import ContractError, canonical_hash, nonempty, object_keys
from .iteration import next_experiment
from .tool_benchmark import suite_sha256


def validate_scope(value: dict) -> dict:
    object_keys(value, {"schema_version", "task_id", "suite_sha256", "workload_sha256",
                        "model_id", "parameter_count", "hardware", "baseline_strategy_sha256",
                        "candidate_implementation_sha256"},
                set(), "target scope")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ContractError("target scope schema_version must be 1")
    for field in ("suite_sha256", "workload_sha256", "baseline_strategy_sha256",
                  "candidate_implementation_sha256"):
        if not isinstance(value[field], str) or not re.fullmatch("[0-9a-f]{64}", value[field]):
            raise ContractError(f"target scope {field} must be a SHA-256")
    for field in ("task_id", "model_id"):
        nonempty(value[field], f"target scope {field}")
    hardware = value["hardware"]
    object_keys(hardware, {"device_class", "card_hour_unit", "device_count"}, set(), "target hardware")
    for field in ("device_class", "card_hour_unit"):
        nonempty(hardware[field], f"target hardware {field}")
    if (type(value["parameter_count"]) is not int or value["parameter_count"] < 1 or
            type(hardware["device_count"]) is not int or hardware["device_count"] < 1):
        raise ContractError("target scope requires positive parameter and device counts")
    return value


def check_target(scope, fit_digest, suite, baseline, candidate, *, workload, accounting, attempt_map):
    """Require the registered target, exact probe fit and reconciled parent allocations."""
    validate_scope(scope)
    if (suite_sha256(suite) != scope["suite_sha256"] or
            suite.get("artifact_sha256") != scope["workload_sha256"] or
            suite["task_id"] != scope["task_id"]):
        raise ContractError("target suite or workload differs from evaluator registration")
    candidate_digest = canonical_hash({"fit_sha256": fit_digest,
                                       "implementation_sha256": scope["candidate_implementation_sha256"]})
    for name, arm, digest in (("baseline", baseline, scope["baseline_strategy_sha256"]),
                              ("candidate", candidate, candidate_digest)):
        model = arm.get("model")
        if (not isinstance(model, dict) or arm.get("hardware") != scope["hardware"] or
                model.get("id") != scope["model_id"] or
                model.get("parameter_count") != scope["parameter_count"]):
            raise ContractError(f"{name}: wrong target model or hardware")
        if arm.get("strategy_sha256") != digest:
            raise ContractError(f"{name}: target evidence belongs to a different diagnostic strategy")
    if candidate_digest == scope["baseline_strategy_sha256"]:
        raise ContractError("baseline and candidate strategies must differ")
    result = next_experiment(suite, baseline, candidate, workload_manifest=workload,
                             accounting_path=accounting, attempt_map=attempt_map)
    allocation = result["allocation_audit"]
    baseline_s = allocation["baseline"]["summary"]["total_job_elapsed_seconds"]
    candidate_s = allocation["candidate"]["summary"]["total_job_elapsed_seconds"]
    max_s = suite["limits"]["max_total_job_wall_time_s"]
    decision = result["decision"]
    reasons = list(result["reasons"])
    if candidate_s is not None and max_s is not None and candidate_s > max_s:
        reasons.append("allocated_job_elapsed_budget_exceeded")
        decision = "keep_baseline"
    if baseline_s is not None and candidate_s is not None and candidate_s > baseline_s:
        reasons.append("candidate_uses_more_allocated_job_seconds")
        decision = "keep_baseline"
    if baseline_s is None or candidate_s is None:
        reasons.append("allocated_job_elapsed_incomplete")
        if decision != "keep_baseline":
            decision = "retest"
    verdict = {
        "no_regression_candidate_for_target_check": "target_evidence_passed",
        "keep_baseline": "keep_baseline",
        "retest": "target_evidence_incomplete",
    }[decision]
    return {"status": verdict, "diagnostic_fit_sha256": fit_digest,
            "candidate_strategy_sha256": candidate_digest,
            "target_decision_reasons": reasons,
            "comparison": result}
