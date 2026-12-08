"""Score frozen, paired diagnosis submissions and reconcile allocation cost."""

from hashlib import sha256
from statistics import median

from .allocation_cost import allocation_cost
from .contracts import ContractError, nonempty, number, object_keys, parse_json, string_list


def _cases(protocol):
    version = protocol.get("schema_version")
    if type(version) is not int or version not in (1, 2):
        raise ContractError("unsupported diagnosis protocol")
    protocol_fields = {"schema_version", "arms", "cases", "shared_parent_jobs"}
    if version == 2:
        protocol_fields.add("resource")
    object_keys(protocol, protocol_fields, set(), "protocol")
    if version == 2 and protocol["resource"] not in ("gres/gpu", "gres/npu"):
        raise ContractError("protocol.resource must be gres/gpu or gres/npu")
    string_list(protocol["arms"], "protocol.arms")
    string_list(protocol["shared_parent_jobs"], "protocol.shared_parent_jobs")
    if len(protocol["arms"]) < 2 or not isinstance(protocol["cases"], list) or not protocol["cases"]:
        raise ContractError("diagnosis requires a paired comparison and at least one case")
    cases = {}
    fields = {"id", "family", "source_kind", "truth", "truth_location"}
    if version == 2:
        fields.add("limits")
    for row in protocol["cases"]:
        object_keys(row, fields, set(), "protocol case")
        nonempty(row["id"], "case.id")
        nonempty(row["family"], "case.family")
        if row["id"] in cases or row["source_kind"] not in ("archive", "live", "injected", "synthetic"):
            raise ContractError("duplicate case or unsupported source kind")
        if row["truth"] == "fault":
            nonempty(row["truth_location"], "case.truth_location")
        elif row["truth"] != "healthy" or row["truth_location"] is not None:
            raise ContractError("healthy case must have null truth location")
        if version == 2:
            limits = row["limits"]
            location = f"case {row['id']}.limits"
            object_keys(limits, {"max_wall_s", "max_device_seconds"}, set(), location)
            number(limits["max_wall_s"], f"{location}.max_wall_s")
            if limits["max_wall_s"] <= 0:
                raise ContractError(f"{location}.max_wall_s: expected positive number")
            number(limits["max_device_seconds"], f"{location}.max_device_seconds", nonnegative=True)
        cases[row["id"]] = row
    return cases


def _classification(events, wall, truth):
    if not isinstance(events, list):
        raise ContractError("submissions must be a list")
    previous = 0
    first_correct = None
    first_fault_alarm = None
    verdict = "unknown"
    final_location = None
    is_fault = truth["truth"] == "fault"
    truth_location = truth["truth_location"]
    for event in events:
        object_keys(event, {"elapsed_s", "prediction", "location"}, set(), "submission")
        at = event["elapsed_s"]
        number(at, "submission.elapsed_s", nonnegative=True)
        if not previous < at <= wall:
            raise ContractError("submission times must increase within the case wall time")
        previous = at
        verdict, final_location = event["prediction"], event["location"]
        if verdict == "fault":
            if final_location is not None:
                nonempty(final_location, "submission.location")
            if first_fault_alarm is None:
                first_fault_alarm = at
            if first_correct is None and is_fault and final_location == truth_location:
                first_correct = at
        elif verdict not in ("healthy", "unknown") or final_location is not None:
            raise ContractError("only a fault prediction can provide a location")
    return {
        "prediction": verdict, "location": final_location,
        "first_fault_alarm_s": first_fault_alarm, "first_correct_location_s": first_correct,
        "missed_fault": is_fault and verdict != "fault",
        "false_negative": is_fault and verdict == "healthy",
        "unresolved_fault": is_fault and verdict == "unknown",
        "mislocalized_fault": is_fault and final_location is not None and final_location != truth_location,
        "unlocalized_fault": is_fault and final_location is None,
        "final_location_correct": is_fault and final_location == truth_location,
        "false_positive": not is_fault and verdict == "fault",
        "ever_false_alarm": not is_fault and first_fault_alarm is not None,
        "unresolved": verdict == "unknown",
    }


def _account(raw, jobs, resource):
    if not jobs:
        return {"job_count": 0, "total_device_seconds": 0, "total_device_hours": 0, "complete": True}
    if raw is None:
        return {"job_count": len(jobs), "total_device_seconds": None,
                "total_device_hours": None, "complete": False}
    return allocation_cost(raw, jobs, resource=resource)["summary"]


def _budget(wall, limits, allocations):
    reasons = []
    if wall > limits["max_wall_s"]:
        reasons.append("wall_s_exceeds_limit")
    device_seconds = allocations.get("known_device_seconds", allocations["total_device_seconds"])
    if device_seconds is not None and device_seconds > limits["max_device_seconds"]:
        reasons.append("device_seconds_exceeds_limit")
    if reasons:
        status = "over_limit"
    elif allocations["complete"]:
        status = "within_limits"
    else:
        status = "unverified"
    if not allocations["complete"]:
        reasons.append("allocation_accounting_incomplete")
    return {
        "limits": limits, "allocations": allocations,
        "budget_status": status, "budget_reasons": reasons,
    }


def _budget_status(rows):
    statuses = {row["budget_status"] for row in rows}
    if "over_limit" in statuses:
        return "over_limit"
    if "unverified" in statuses:
        return "unverified"
    return "within_limits"


def _quality_transitions(named_arms, arms):
    flags = (
        ("mislocalized_fault", "new_wrong_location"),
        ("unlocalized_fault", "new_unlocalized_fault"),
        ("false_negative", "new_explicit_false_negative"),
        ("false_positive", "new_false_positive"),
        ("ever_false_alarm", "new_ever_false_alarm"),
        ("unresolved", "new_unresolved"),
    )
    transitions = []
    for previous_arm, arm in zip(named_arms, named_arms[1:]):
        previous = {row["case_id"]: row for row in arms[previous_arm]}
        cases = []
        for row in arms[arm]:
            before = previous[row["case_id"]]
            degradations = [name for flag, name in flags if row[flag] and not before[flag]]
            if before["final_location_correct"] and not row["final_location_correct"]:
                degradations.append("lost_correct_final_location")
            cases.append({"case_id": row["case_id"], "degradations": degradations})
        transitions.append({
            "previous_arm": previous_arm, "arm": arm, "cases": cases,
            "regressed_case_ids": [case["case_id"] for case in cases if case["degradations"]],
        })
    return transitions


def score(protocol_bytes: bytes, observations_bytes: bytes, accounting: bytes | None, *, resource=None) -> dict:
    protocol = parse_json(protocol_bytes, "frozen diagnosis protocol")
    cases = _cases(protocol)
    version = protocol["schema_version"]
    if version == 2:
        if resource is not None and resource != protocol["resource"]:
            raise ContractError("resource differs from frozen diagnosis protocol")
        resource = protocol["resource"]
    elif resource is None:
        resource = "gres/gpu"
    digest = sha256(protocol_bytes).hexdigest()
    observations = parse_json(observations_bytes, "diagnosis submissions")
    object_keys(observations, {"schema_version", "protocol_sha256", "runs"}, set(), "observations")
    if (type(observations["schema_version"]) is not int or observations["schema_version"] != version
            or observations["protocol_sha256"] != digest):
        raise ContractError("submissions do not match the frozen protocol bytes")
    if not isinstance(observations["runs"], list):
        raise ContractError("runs must be a list")
    named_arms = protocol["arms"]
    shared = protocol["shared_parent_jobs"]
    assigned = set(shared)
    seen = set()
    arms = {name: [] for name in named_arms}
    for run in observations["runs"]:
        object_keys(run, {"arm", "case_id", "wall_s", "submissions", "parent_jobs"}, set(), "case run")
        arm, case_id = run["arm"], run["case_id"]
        nonempty(arm, "run.arm")
        nonempty(case_id, "run.case_id")
        if arm not in arms or case_id not in cases or (arm, case_id) in seen:
            raise ContractError("unexpected or repeated arm/case pair")
        seen.add((arm, case_id))
        wall = run["wall_s"]
        number(wall, "run.wall_s", nonnegative=True)
        jobs = run["parent_jobs"]
        string_list(jobs, "run.parent_jobs")
        if assigned.intersection(jobs):
            raise ContractError("shared history and arm/case allocations must be disjoint")
        assigned.update(jobs)
        case = cases[case_id]
        arms[arm].append({
            "case_id": case_id, "family": case["family"], "truth": case["truth"],
            "source_kind": case["source_kind"], "wall_s": wall, "parent_jobs": jobs,
            **_classification(run["submissions"], wall, case),
        })
    if len(seen) != len(named_arms) * len(cases):
        raise ContractError("all arms must report exactly one record for each frozen case")
    summaries = {}
    for arm, rows in arms.items():
        rows.sort(key=lambda row: row["case_id"])
        if version == 2:
            for row in rows:
                row.update(_budget(row["wall_s"], cases[row["case_id"]]["limits"],
                                   _account(accounting, row["parent_jobs"], resource)))
        located = [row["first_correct_location_s"] for row in rows if row["first_correct_location_s"] is not None]
        faults = sum(row["truth"] == "fault" for row in rows)
        final_correct = sum(row["final_location_correct"] for row in rows)
        summaries[arm] = {
            "cases": rows, "fault_cases": faults, "healthy_cases": len(rows) - faults,
            "missed_faults": sum(row["missed_fault"] for row in rows),
            "false_negatives": sum(row["false_negative"] for row in rows),
            "unresolved_faults": sum(row["unresolved_fault"] for row in rows),
            "mislocalized_faults": sum(row["mislocalized_fault"] for row in rows),
            "unlocalized_faults": sum(row["unlocalized_fault"] for row in rows),
            "final_location_accuracy": final_correct / faults if faults else None,
            "false_positives": sum(row["false_positive"] for row in rows),
            "healthy_cases_with_any_false_alarm": sum(row["ever_false_alarm"] for row in rows),
            "unresolved": sum(row["unresolved"] for row in rows),
            "correctly_located": len(located),
            "median_first_correct_location_s": median(located) if located else None,
            "allocations": _account(accounting, [job for row in rows for job in row["parent_jobs"]], resource),
        }
        if version == 2:
            summaries[arm]["budget_status"] = _budget_status(rows)
    common = set(cases)
    for rows in arms.values():
        common.intersection_update(row["case_id"] for row in rows if row["first_correct_location_s"] is not None)
    reference = {row["case_id"]: row["first_correct_location_s"] for row in arms[named_arms[0]]}
    paired_timing = {}
    for arm, rows in arms.items():
        times = {row["case_id"]: row["first_correct_location_s"] for row in rows if row["case_id"] in common}
        paired_timing[arm] = {
            "compared_cases": len(times),
            "median_first_correct_location_s": median(times.values()) if times else None,
            "median_delta_from_reference_s": median(time - reference[case_id] for case_id, time in times.items())
            if times else None,
        }
    result = {
        "schema_version": version, "protocol_sha256": digest, "observations_sha256": sha256(observations_bytes).hexdigest(),
        "accounting_sha256": sha256(accounting).hexdigest() if accounting is not None else None,
        "resource": resource, "shared_history": _account(accounting, shared, resource),
        "cases_located_by_all_arms": sorted(common),
        "paired_timing_reference": named_arms[0], "paired_timing": paired_timing,
        "quality_transitions": _quality_transitions(named_arms, arms),
        "arms": summaries,
    }
    if version == 2:
        result["budget_status"] = _budget_status(summaries.values())
    return result
