"""Use a frozen benchmark decision to choose the next RL fault experiment."""

import hashlib
import math
import csv
from io import StringIO
from pathlib import Path

from .allocation_cost import allocation_cost
from .contracts import ContractError, canonical_hash, object_keys
from .tool_benchmark import assess, suite_sha256


def next_experiment(suite, baseline, candidate, *, workload_manifest=None, accounting_path=None, attempt_map=None):
    """Return a decision for the experiment planner without disclosing held-out answers."""
    evaluation = assess(suite, baseline, candidate)
    verified_digest = None
    if workload_manifest is not None:
        digest = hashlib.sha256()
        with Path(workload_manifest).open("rb") as stream:
            for chunk in iter(lambda: stream.read(65536), b""):
                digest.update(chunk)
        verified_digest = digest.hexdigest()
        if verified_digest != suite.get("artifact_sha256"):
            raise ContractError("workload manifest bytes differ from the frozen suite artifact_sha256")
    elif evaluation["decision"] == "no_regression_candidate_for_target_check":
        evaluation = {**evaluation, "decision": "retest",
                      "reasons": [*evaluation["reasons"], "workload_manifest_bytes_missing"]}
    if (accounting_path is None) != (attempt_map is None):
        raise ContractError("accounting_path and attempt_map are required together")
    audit = None
    if accounting_path is not None:
        audit, warnings, exceeded = _audit_allocations(
            Path(accounting_path).read_bytes(), attempt_map, evaluation, baseline, candidate)
        if exceeded:
            evaluation = {**evaluation, "decision": "keep_baseline"}
        elif warnings and evaluation["decision"] != "keep_baseline":
            evaluation = {**evaluation, "decision": "retest"}
        evaluation = {**evaluation, "reasons": [*evaluation["reasons"], *warnings]}
    receipt = _next_action(evaluation, baseline, candidate)
    if audit is not None:
        receipt["allocation_audit"] = audit
    receipt["checked_workload_sha256"] = verified_digest
    return receipt


def _audit_allocations(raw, mapping, evaluation, baseline, candidate):
    """Check declared exclusive allocations. Shared jobs cannot establish cost per arm."""
    object_keys(mapping, {"schema_version", "resource", "baseline", "candidate"}, set(), "attempt_map")
    if type(mapping["schema_version"]) is not int or mapping["schema_version"] != 1:
        raise ContractError("attempt_map.schema_version must be 1")
    warnings, totals, used = [], {}, set()
    audit = {"attempt_map_sha256": canonical_hash(mapping), "source_sha256": hashlib.sha256(raw).hexdigest(),
             "resource": mapping["resource"], "attribution": "exclusive parent jobs declared by caller"}
    inventory = list(csv.DictReader(StringIO(raw.decode("utf-8-sig")), delimiter="|"))
    if baseline["run_id"] == candidate["run_id"]:
        raise ContractError("baseline and candidate need distinct run IDs for cost attribution")
    run_ids = {baseline["run_id"], candidate["run_id"]}
    if any((row.get("JobID") or "").strip().isdecimal() and row.get("Comment") not in run_ids
           for row in inventory):
        warnings.append("unattributed_parent_in_scoped_allocation_export")
    for role, run in (("baseline", baseline), ("candidate", candidate)):
        arm = mapping[role]
        object_keys(arm, {"run_id", "job_ids"}, set(), f"attempt_map.{role}")
        if arm["run_id"] != run["run_id"]:
            raise ContractError(f"attempt_map.{role}.run_id differs from benchmark")
        result = allocation_cost(raw, arm["job_ids"], resource=mapping["resource"])
        if used.intersection(arm["job_ids"]):
            raise ContractError("shared allocation cannot be attributed to two arms")
        used.update(arm["job_ids"])
        tagged = {row["JobID"].strip() for row in inventory
                  if row.get("Comment") == run["run_id"] and row.get("JobID", "").strip().isdecimal()}
        if tagged != set(arm["job_ids"]):
            warnings.append(f"{role}_allocation_inventory_not_reconciled")
        declared = evaluation[role]["costs"]["total_card_hours"]
        total = result["complete_card_hours"]
        totals[role] = total
        active = {job["device_count"] for job in result["jobs"] if job["device_count"]}
        if not active or active != {run["hardware"].get("device_count")}:
            warnings.append(f"{role}_allocation_device_count_unconfirmed")
        audit[role] = {"jobs": result["jobs"], "summary": result["summary"],
                       "declared_card_hours": declared, "complete_card_hours": total}
        if total is None or declared is None:
            warnings.append(f"{role}_allocation_card_hours_incomplete")
        elif not math.isclose(total, declared, abs_tol=1e-9, rel_tol=0):
            warnings.append(f"{role}_allocation_card_hours_differ_from_declaration")
    candidate_hours = totals["candidate"]
    limit = evaluation["limits"]["max_total_card_hours"]
    exceeded = limit is not None and candidate_hours is not None and candidate_hours > limit
    if exceeded:
        warnings.append("allocation_card_hour_budget_exceeded")
    if candidate_hours is not None and totals["baseline"] is not None and candidate_hours > totals["baseline"]:
        warnings.append("candidate_uses_more_allocated_card_hours")
        exceeded = True
    audit["inventory_scope"] = "scheduler Comment must equal run_id for every parent in the supplied complete export"
    return audit, warnings, exceeded


def _next_action(evaluation, baseline, candidate):
    decision = evaluation["decision"]
    actions = {
        "keep_baseline": "retain_baseline_and_diagnose_on_development_cases",
        "retest": "complete_missing_measurements_or_independent_controls",
        "no_regression_candidate_for_target_check": "replay_on_target_model_and_device",
    }
    reasons = evaluation["reasons"]
    if decision == "retest":
        objectives = []
        if any("heldout" in reason or "truth" in reason for reason in reasons):
            objectives.append("freeze an independently held fault and healthy control before proposing another candidate")
        if any("time" in reason or "card_hour" in reason or "measurement" in reason for reason in reasons):
            objectives.append("record allocated devices, start, first correct alert and finish on both arms")
        if any("limit" in reason or "budget" in reason for reason in reasons):
            objectives.append("declare the deployment budget and allowed errors before replay")
        if any("artifact" in reason or "workload" in reason for reason in reasons):
            objectives.append("match the frozen workload manifest against both run receipts")
        if not objectives:
            objectives.append("complete the missing evidence in the evaluator decision")
    elif decision == "keep_baseline":
        objectives = ["use development cases to reproduce the regression", "submit a revised candidate against a frozen evaluation"]
    else:
        objectives = ["restore the target model, precision and topology",
                      "replay the trigger and healthy control, and evaluate independent task quality"]
    return {
        "decision": decision, "next_action": actions[decision],
        "reasons": reasons, "next_checks": objectives, "suite_sha256": evaluation["suite_sha256"],
        "baseline_sha256": canonical_hash(baseline), "candidate_sha256": canonical_hash(candidate),
        "baseline_run": baseline["run_id"], "candidate_run": candidate["run_id"],
    }


def benchmark_verified_study(spec, summary):
    """Adapt the verified four-trial HF study. Its trials share one development fault."""
    task = "detect-injected-gradient-inf"
    suite = {
        "schema_version": 1, "suite_id": spec["study_id"] + "-retrospective", "task_id": task,
        "cases": [
            {"id": case, "family": "gradient-finiteness", "role": "development",
             "truth": truth, "truth_location": None}
            for case, truth in (("healthy", "healthy"), ("injected", "fault"))
        ],
        "limits": dict.fromkeys(("max_total_card_hours", "max_total_job_wall_time_s",
                                 "max_false_positives", "max_missed_faults", "max_abstain_rate")),
    }
    digest = suite_sha256(suite)
    arms = []
    paired = {}
    for arm in ("reference", "candidate"):
        rows = []
        for case in ("healthy", "injected"):
            trial = summary["trials"][f"{arm}-{case}"]
            verdict = trial["case_verdicts"]["numeric"]
            rows.append({
                "id": case, "status": "completed",
                "prediction": {"pass": "healthy", "anomaly": "fault"}[verdict],
                "job_wall_time_s": trial["wall_time_s"], "card_hours": None,
                "first_detection_time_s": trial.get("first_detection_time_s"), "diagnosed_location": None,
            })
            paired.setdefault(case, {})[arm + "_trial_seconds"] = trial["wall_time_s"]
            paired[case][arm + "_first_detection_s"] = trial.get("first_detection_time_s")
        arms.append({
            "schema_version": 1, "suite_sha256": digest, "run_id": spec["study_id"] + "/" + arm,
            "hardware": {"device_class": "single CUDA process", "card_hour_unit": "allocated CUDA card-hours"},
            "model": {"id": spec["model"]["revision"] + "/" + arm, "task_id": task,
                      "parameter_count": summary["trials"][arm + "-healthy"]["parameter_count"],
                      "reproducible": False},
            "cases": rows,
        })
    for values in paired.values():
        values["candidate_to_reference_time"] = values["candidate_trial_seconds"] / values["reference_trial_seconds"]
    evaluation = assess(suite, *arms)
    return {
        "scope": "Detection of the injected gradient fault on development trials, single seed per arm.",
        "source_spec_sha256": summary["spec_sha256"], "source_summary_sha256": canonical_hash(summary),
        "paired_cases": paired, "benchmark": evaluation,
        "next_experiment": _next_action(evaluation, *arms),
        "cost_scope": "Trial wall time includes setup and checkpoint handling. Per-arm scheduler charges are unknown. Alerts use the trial clock when present in progress records.",
    }
