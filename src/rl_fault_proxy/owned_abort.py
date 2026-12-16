"""Audit scoped owned-request abort and recovery evidence after a failed pause."""

from __future__ import annotations

import re

from .contracts import ContractError, nonempty, number, object_keys

SCHEMA = "resume-update-abort/v1"
ENGINE_SCHEMA = "resume-update-engine-abort/v1"
STAGES = ("pause", "guard", "abort_submission", "scheduler_terminal", "recovery")

_SCOPE = ("run_id", "checkpoint_id", "update", "rank")
_EVIDENCE_KINDS = ("native", "synthetic", "cpu_control")
_PAUSE_OUTCOMES = ("failed", "canceled")
_SUBMISSION_OUTCOMES = ("submitted", "timeout", "failed", "skipped")
_GUARD_COUNTS = (
    "new_engine_entries",
    "old_delivered_tokens",
    "engine_resume_entries",
    "optimizer_or_publication_entries",
)
_RECOVERY_COUNTS = (
    "optimizer_updates",
    "publications",
    "first_request_step",
    "first_request_tokens",
    "first_request_logprobs",
    "worker_loss_rows",
    "worker_loss_tokens",
)
_REQUIRED = {
    "pause": {"outcome"},
    "guard": {"closed"},
    "abort_submission": {"outcome"},
    "scheduler_terminal": {
        "request_sha256", "status", "still_active", "old_tokens_before", "output_tokens", "before_retry",
    },
    "recovery": set(_RECOVERY_COUNTS),
}
_OPTIONAL = {
    "guard": set(_GUARD_COUNTS),
    "abort_submission": {"request_sha256", "elapsed_seconds"},
}


def _integer(value, where, minimum=0):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{where}: expected integer >= {minimum}")


def _boolean(value, where):
    if type(value) is not bool:
        raise ContractError(f"{where}: expected boolean")


def _digest(value, where):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ContractError(f"{where}: expected lowercase SHA-256 digest")


def _choice(value, choices, where):
    if value not in choices:
        raise ContractError(f"{where}: expected one of {', '.join(choices)}")


def _scheduler_fields(section, stage):
    nonempty(section["status"], f"{stage}.status")
    for field in ("still_active", "before_retry"):
        _boolean(section[field], f"{stage}.{field}")
    for field in ("old_tokens_before", "output_tokens"):
        _integer(section[field], f"{stage}.{field}")


def _section_shape(stage, section):
    object_keys(section, set(_SCOPE) | _REQUIRED[stage], _OPTIONAL.get(stage, set()), stage)
    for field in ("run_id", "checkpoint_id"):
        nonempty(section[field], f"{stage}.{field}")
    _integer(section["update"], f"{stage}.update", 1)
    _integer(section["rank"], f"{stage}.rank")

    if stage == "pause":
        _choice(section["outcome"], _PAUSE_OUTCOMES, "pause.outcome")
    elif stage == "guard":
        _boolean(section["closed"], "guard.closed")
        for field in _GUARD_COUNTS:
            if field in section:
                _integer(section[field], f"guard.{field}")
    elif stage == "abort_submission":
        _choice(section["outcome"], _SUBMISSION_OUTCOMES, "abort_submission.outcome")
        if "request_sha256" in section:
            _digest(section["request_sha256"], "abort_submission.request_sha256")
        if "elapsed_seconds" in section:
            number(section["elapsed_seconds"], "abort_submission.elapsed_seconds", nonnegative=True)
    elif stage == "scheduler_terminal":
        _digest(section["request_sha256"], "scheduler_terminal.request_sha256")
        _scheduler_fields(section, stage)
    else:
        for field in _RECOVERY_COUNTS:
            _integer(section[field], f"recovery.{field}")


def _shape(receipt):
    object_keys(receipt, {"schema", "run_id", "plan"}, set(STAGES), "receipt")
    if receipt["schema"] != SCHEMA:
        raise ContractError(f"receipt.schema: expected {SCHEMA}")
    nonempty(receipt["run_id"], "receipt.run_id")
    plan = receipt["plan"]
    object_keys(plan, {"checkpoint_id", "checkpoint_step", "rank", "request_sha256", "max_tokens", "evidence_kind"},
                set(), "plan")
    nonempty(plan["checkpoint_id"], "plan.checkpoint_id")
    _integer(plan["checkpoint_step"], "plan.checkpoint_step")
    _integer(plan["rank"], "plan.rank")
    _digest(plan["request_sha256"], "plan.request_sha256")
    _integer(plan["max_tokens"], "plan.max_tokens", 1)
    _choice(plan["evidence_kind"], _EVIDENCE_KINDS, "plan.evidence_kind")
    for stage in STAGES:
        if stage in receipt:
            _section_shape(stage, receipt[stage])
    if plan["evidence_kind"] == "cpu_control" and receipt.keys() & {"scheduler_terminal", "recovery"}:
        raise ContractError("CPU control receipts cannot include scheduler or recovery evidence.")


def _result(failures, gaps, **observations):
    if failures:
        status, reasons = "failed_check", failures
    elif gaps:
        status, reasons = "missing_evidence", gaps
    else:
        status, reasons = "verified", ["Supplied evidence meets the stage checks."]
    return {"status": status, "reason": " ".join(reasons), **observations}


def _pause(section):
    failures = []
    if section["outcome"] == "canceled":
        failures.append("Pause cancellation is outside the verified cleanup scope.")
    return failures, []


def _guard(section, evidence_kind):
    failures = []
    if not section["closed"]:
        failures.append("Admission guard opened during the failed pause.")
    for field in _GUARD_COUNTS:
        if section.get(field, 0):
            failures.append(f"Observed nonzero {field} while the guard should be closed.")
    missing = [field for field in _GUARD_COUNTS if field not in section]
    gaps = []
    if evidence_kind != "cpu_control" and missing:
        gaps.append(f"Collect guard counts for {', '.join(missing)}.")
    return failures, gaps


def _abort_submission(section, expected_digest):
    failures, gaps = [], []
    outcome = section["outcome"]
    digest = section.get("request_sha256")
    if digest is not None and digest != expected_digest:
        failures.append("Abort submission digest differs from the planned request.")
    if outcome in ("timeout", "failed"):
        failures.append(f"Abort submission outcome was {outcome}.")
    elif outcome == "skipped":
        gaps.append("Collect an abort submission for the planned request.")
    elif digest is None:
        gaps.append("Collect the submitted request digest.")
    return failures, gaps


def _scheduler_terminal(section, plan):
    failures = []
    if section["request_sha256"] != plan["request_sha256"]:
        failures.append("Scheduler request digest differs from the planned request.")
    if section["status"] != "FINISHED_ABORTED":
        failures.append("Scheduler did not report FINISHED_ABORTED.")
    if section["still_active"]:
        failures.append("The scheduler still reports an active request.")
    if not section["before_retry"]:
        failures.append("Scheduler terminal evidence was not captured before retry.")
    if not 0 < section["old_tokens_before"] <= section["output_tokens"] < plan["max_tokens"]:
        failures.append("Expected positive pre-fault tokens and final output below the planned token cap.")
    return failures, []


def _recovery(section, step):
    failures = []
    if (section["optimizer_updates"], section["publications"]) != (1, 1):
        failures.append("Expected exactly one optimizer update and one publication.")
    if section["first_request_step"] != step:
        failures.append("First request step differs from the recovered update.")
    if not 0 < section["first_request_tokens"] == section["first_request_logprobs"]:
        failures.append("Expected a positive first-request token count and one logprob per token.")
    if not section["worker_loss_rows"] or not section["worker_loss_tokens"]:
        failures.append("Expected positive worker loss rows and tokens.")
    return failures, []


def audit(receipt):
    """Return (stage, kind, detail, summary) for supplied pause and recovery evidence."""
    if isinstance(receipt, dict) and receipt.get("schema") == ENGINE_SCHEMA:
        return _audit_engine(receipt)
    _shape(receipt)
    plan = receipt["plan"]
    step = plan["checkpoint_step"] + 1
    evidence_kind = plan["evidence_kind"]
    scope = {"run_id": receipt["run_id"], "checkpoint_id": plan["checkpoint_id"], "update": step, "rank": plan["rank"]}
    checks = {
        "pause": (_pause, ()),
        "guard": (_guard, (evidence_kind,)),
        "abort_submission": (_abort_submission, (plan["request_sha256"],)),
        "scheduler_terminal": (_scheduler_terminal, (plan,)),
        "recovery": (_recovery, (step,)),
    }
    stages = {}
    for stage in STAGES:
        section = receipt.get(stage)
        if section is None:
            if evidence_kind == "cpu_control" and stage in ("scheduler_terminal", "recovery"):
                gap = "Collect this evidence from a scheduler and recovery run outside the CPU control."
            else:
                gap = f"Collect the {stage} section."
            stages[stage] = _result([], [gap])
            continue
        observations = {field: value for field, value in section.items() if field not in _SCOPE}
        # Scheduler evidence names the observed request status as well as the stage's check status.
        if stage == "scheduler_terminal":
            observations["scheduler_status"] = observations.pop("status")
        mismatches = [field for field in _SCOPE if section[field] != scope[field]]
        if mismatches:
            message = f"Section scope differs from the plan for {', '.join(mismatches)}."
            stages[stage] = _result([message], [], scope_mismatches=mismatches, **observations)
            continue
        check, args = checks[stage]
        failures, gaps = check(section, *args)
        stages[stage] = _result(failures, gaps, **observations)

    summary = {"step": step, "rank": plan["rank"], "evidence_kind": evidence_kind, "stages": stages}
    for kind in ("failed_check", "missing_evidence"):
        for stage in STAGES:
            if stages[stage]["status"] == kind:
                return stage, kind, stages[stage]["reason"], summary
    return None, None, "Pause, guard, abort submission, scheduler terminal state, and recovery checks passed.", summary

_ENGINE_STAGES = ("abort_submission", "scheduler_terminal", "first_after_resume")
_ENGINE_FIELDS = {
    "abort_submission": {"request_sha256"},
    "scheduler_terminal": _REQUIRED["scheduler_terminal"],
    "first_after_resume": {"request_id", "tokens", "logprobs"},
}


def _engine_stage_fields(stage, section):
    object_keys(section, {"run_id"} | _ENGINE_FIELDS[stage], set(), stage)
    nonempty(section["run_id"], f"{stage}.run_id")
    if stage == "first_after_resume":
        nonempty(section["request_id"], f"{stage}.request_id")
        for field in ("tokens", "logprobs"):
            _integer(section[field], f"{stage}.{field}")
        return
    _digest(section["request_sha256"], f"{stage}.request_sha256")
    if stage == "scheduler_terminal":
        _scheduler_fields(section, stage)


def _first_after_resume(section, plan):
    failures = []
    if section["request_id"] != plan["first_request_id"]:
        failures.append("Observed request differs from the planned first request after resume.")
    if not section["tokens"] == section["logprobs"] == plan["first_request_tokens"]:
        failures.append("Expected the planned tokens and one logprob per token on the first request.")
    return failures


def _audit_engine(receipt):
    object_keys(receipt, {"schema", "run_id", "plan"}, set(_ENGINE_STAGES), "receipt")
    nonempty(receipt["run_id"], "receipt.run_id")
    plan = receipt["plan"]
    object_keys(plan, {"request_sha256", "max_tokens", "first_request_id", "first_request_tokens"}, set(), "plan")
    _digest(plan["request_sha256"], "plan.request_sha256")
    _integer(plan["max_tokens"], "plan.max_tokens", 1)
    nonempty(plan["first_request_id"], "plan.first_request_id")
    _integer(plan["first_request_tokens"], "plan.first_request_tokens", 1)

    stages = {}
    for stage in _ENGINE_STAGES:
        if stage not in receipt:
            stages[stage] = _result([], [f"Collect the {stage} section."])
            continue
        section = receipt[stage]
        _engine_stage_fields(stage, section)
        observations = {key: value for key, value in section.items() if key != "run_id"}
        if stage == "scheduler_terminal":
            observations["scheduler_status"] = observations.pop("status")
        if section["run_id"] != receipt["run_id"]:
            failures = ["Section run ID differs from the planned run."]
        elif stage == "abort_submission":
            failures, _ = _abort_submission({**section, "outcome": "submitted"}, plan["request_sha256"])
        elif stage == "scheduler_terminal":
            failures, _ = _scheduler_terminal(section, plan)
        else:
            failures = _first_after_resume(section, plan)
        stages[stage] = _result(failures, [], **observations)

    summary = {"stages": stages}
    for kind in ("failed_check", "missing_evidence"):
        for stage in _ENGINE_STAGES:
            if stages[stage]["status"] == kind:
                return stage, kind, stages[stage]["reason"], summary
    return None, None, "Abort submission, scheduler terminal state, and first request after resume passed.", summary
