"""Audit admission, trajectory writes, and worker loss for one resumed update."""

from __future__ import annotations

from collections import Counter

from .contracts import ContractError, nonempty, object_keys, string_list

SCHEMA = "resume-update-async/v1"
STAGES = ("rollout_admission", "trajectory_write", "worker_loss")
_SCOPE_FIELDS = ("run_id", "checkpoint_id", "update", "rank")


def _integer(value, where, minimum=0):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{where}: expected integer >= {minimum}")


def _subject_field(stage):
    return "prompt_id" if stage == "rollout_admission" else "trajectory_id"


def _shape(receipt):
    """Validate every supplied section before evaluating any audit outcome."""
    object_keys(receipt, {"schema", "run_id", "plan"}, set(STAGES), "receipt")
    if receipt["schema"] != SCHEMA:
        raise ContractError(f"receipt.schema: expected {SCHEMA}")
    nonempty(receipt["run_id"], "receipt.run_id")

    plan = receipt["plan"]
    object_keys(plan, {"checkpoint_id", "checkpoint_step", "rank", "groups"}, set(), "plan")
    nonempty(plan["checkpoint_id"], "plan.checkpoint_id")
    _integer(plan["checkpoint_step"], "plan.checkpoint_step")
    _integer(plan["rank"], "plan.rank")
    groups = plan["groups"]
    if not isinstance(groups, dict) or not groups:
        raise ContractError("plan.groups: expected nonempty prompt map")
    trajectories = set()
    for prompt_id, group in groups.items():
        nonempty(prompt_id, "plan.groups prompt ID")
        where = f"plan.groups.{prompt_id}"
        string_list(group, where)
        if not group:
            raise ContractError(f"{where}: expected nonempty trajectory list")
        if trajectories.intersection(group):
            raise ContractError(f"{where}: trajectory assigned to multiple prompts")
        trajectories.update(group)

    for stage in STAGES:
        if stage in receipt:
            _section_shape(stage, receipt[stage])
    return set(groups), trajectories


def _section_shape(stage, section):
    worker = stage == "worker_loss"
    optional_fields = {"denominator"} if worker else set()
    object_keys(section, {*_SCOPE_FIELDS, "rows"}, optional_fields, stage)
    for field in ("run_id", "checkpoint_id"):
        nonempty(section[field], f"{stage}.{field}")
    _integer(section["update"], f"{stage}.update", 1)
    _integer(section["rank"], f"{stage}.rank")
    if "denominator" in section:
        _integer(section["denominator"], f"{stage}.denominator", 1)

    rows = section["rows"]
    if not isinstance(rows, list):
        raise ContractError(f"{stage}.rows: expected list")
    subject_field = _subject_field(stage)
    required_fields = {"event_id", subject_field}
    if worker:
        required_fields.add("active_tokens")
    event_ids = set()
    for index, row in enumerate(rows):
        where = f"{stage}.rows[{index}]"
        object_keys(row, required_fields, set(), where)
        event_id = row["event_id"]
        nonempty(event_id, f"{where}.event_id")
        nonempty(row[subject_field], f"{where}.{subject_field}")
        if event_id in event_ids:
            raise ContractError(f"{where}.event_id: duplicate event ID")
        event_ids.add(event_id)
        if worker:
            _integer(row["active_tokens"], f"{where}.active_tokens")


def _outcome(stage, section, expected_scope, expected_ids):
    result = {
        "status": "missing_evidence",
        "observations": None,
        "duplicate_ids": {},
        "missing_ids": sorted(expected_ids),
        "unexpected_ids": [],
    }

    if section is None:
        result["reason"] = f"Collect the {stage} section."
        return result

    mismatches = [field for field in _SCOPE_FIELDS if section[field] != expected_scope[field]]
    if mismatches:
        result["status"] = "failed_check"
        result["reason"] = f"Section scope differs from the plan for {', '.join(mismatches)}."
        return result

    subject_field = _subject_field(stage)
    rows = section["rows"]
    counts = Counter(row[subject_field] for row in rows)
    result.update(
        observations=len(rows),
        duplicate_ids={item: count for item, count in sorted(counts.items()) if count > 1},
        missing_ids=sorted(expected_ids - counts.keys()),
        unexpected_ids=sorted(counts.keys() - expected_ids),
    )
    if result["duplicate_ids"] or result["unexpected_ids"]:
        result["status"] = "failed_check"
        result["reason"] = "Observed duplicate or unexpected IDs."
        return result
    if stage == "worker_loss":
        active_tokens = sum(row["active_tokens"] for row in rows)
        denominator = section.get("denominator")
        result.update(active_tokens=active_tokens, denominator=denominator)
        if denominator is not None and active_tokens > denominator:
            result["status"] = "failed_check"
            result["reason"] = "Observed active tokens already exceed the loss denominator."
            return result
    if result["missing_ids"]:
        result["reason"] = "Collect rows for the remaining planned IDs."
        return result
    if stage == "worker_loss":
        if denominator is None:
            result["reason"] = "Collect the observed loss denominator."
            return result
        if denominator != active_tokens:
            result["status"] = "failed_check"
            result["reason"] = "Observed loss denominator differs from summed active tokens."
            return result

    result["status"] = "verified"
    return result


def audit(receipt):
    """Return (boundary stage, kind, detail, summary) for the captured update."""
    prompts, trajectories = _shape(receipt)
    plan = receipt["plan"]
    step = plan["checkpoint_step"] + 1
    expected_scope = {
        "run_id": receipt["run_id"],
        "checkpoint_id": plan["checkpoint_id"],
        "update": step,
        "rank": plan["rank"],
    }
    outcomes = {}
    for stage in STAGES:
        expected_ids = prompts if stage == "rollout_admission" else trajectories
        outcomes[stage] = _outcome(stage, receipt.get(stage), expected_scope, expected_ids)
    summary = {"step": step, "rank": plan["rank"], "stages": outcomes}
    for kind in ("failed_check", "missing_evidence"):
        for stage, result in outcomes.items():
            if result["status"] == kind:
                return stage, kind, result["reason"], summary
    return None, None, "One resumed update passed all captured async checks.", summary
