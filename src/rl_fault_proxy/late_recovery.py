"""Audit a prior loss cohort and late delivery around the next resumed update."""

from __future__ import annotations

from collections import Counter

from .contracts import ContractError, nonempty, object_keys, string_list

SCHEMA = "resume-update-late/v1"
STAGES = ("prior_loss", "late_delivery", "queue", "worker_loss")
_SCOPE_FIELDS = ("run_id", "checkpoint_id", "rank", "update")
_OUTCOMES = ("no_delivery", "rejected_consumed", "apply_original_queue_writes")


def _integer(value, where, minimum=0):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{where}: expected integer >= {minimum}")


def _snapshot_shape(snapshot, where):
    if not isinstance(snapshot, dict):
        raise ContractError(f"{where}: expected trajectory digest map")
    for trajectory_id, digest in snapshot.items():
        nonempty(trajectory_id, f"{where} trajectory ID")
        nonempty(digest, f"{where}.{trajectory_id}")


def _section_shape(stage, section):
    fields = {
        "prior_loss": {"rows"},
        "late_delivery": {"origin_update", "outcome", "attempted_ids", "waves"},
        "queue": {"before", "after"},
        "worker_loss": {"rows"},
    }[stage]
    optional = {"denominator"} if "rows" in fields else set()
    object_keys(section, set(_SCOPE_FIELDS) | fields, optional, stage)
    for field in ("run_id", "checkpoint_id"):
        nonempty(section[field], f"{stage}.{field}")
    _integer(section["rank"], f"{stage}.rank")
    _integer(section["update"], f"{stage}.update", 1)

    if stage == "late_delivery":
        _integer(section["origin_update"], "late_delivery.origin_update", 1)
        _integer(section["waves"], "late_delivery.waves")
        if section["outcome"] not in _OUTCOMES:
            raise ContractError("late_delivery.outcome: unsupported declaration")
        string_list(section["attempted_ids"], "late_delivery.attempted_ids")
    elif stage == "queue":
        _snapshot_shape(section["before"], "queue.before")
        if not isinstance(section["after"], list):
            raise ContractError("queue.after: expected ordered snapshot list")
        for index, snapshot in enumerate(section["after"]):
            where = f"queue.after[{index}]"
            object_keys(snapshot, {"wave", "update", "origin_update", "present"}, set(), where)
            _integer(snapshot["wave"], f"{where}.wave")
            _integer(snapshot["update"], f"{where}.update", 1)
            _integer(snapshot["origin_update"], f"{where}.origin_update", 1)
            _snapshot_shape(snapshot["present"], f"{where}.present")
    else:
        if "denominator" in section:
            _integer(section["denominator"], f"{stage}.denominator", 1)
        if not isinstance(section["rows"], list):
            raise ContractError(f"{stage}.rows: expected list")
        for index, row in enumerate(section["rows"]):
            where = f"{stage}.rows[{index}]"
            object_keys(row, {"trajectory_id", "active_tokens", "payload_digest"}, set(), where)
            nonempty(row["trajectory_id"], f"{where}.trajectory_id")
            nonempty(row["payload_digest"], f"{where}.payload_digest")
            _integer(row["active_tokens"], f"{where}.active_tokens")


def _shape(receipt):
    object_keys(receipt, {"schema", "run_id", "plan"}, set(STAGES), "receipt")
    if receipt["schema"] != SCHEMA:
        raise ContractError(f"receipt.schema: expected {SCHEMA}")
    nonempty(receipt["run_id"], "receipt.run_id")
    plan = receipt["plan"]
    object_keys(plan, {"checkpoint_id", "checkpoint_step", "rank", "rows_per_update"}, set(), "plan")
    nonempty(plan["checkpoint_id"], "plan.checkpoint_id")
    _integer(plan["checkpoint_step"], "plan.checkpoint_step")
    _integer(plan["rank"], "plan.rank")
    _integer(plan["rows_per_update"], "plan.rows_per_update", 1)
    for stage in STAGES:
        if stage in receipt:
            _section_shape(stage, receipt[stage])


def _result(failures, gaps, **observations):
    if failures:
        status, reasons = "failed_check", failures
    elif gaps:
        status, reasons = "missing_evidence", gaps
    else:
        status, reasons = "verified", []
    result = {"status": status, "failures": failures, "gaps": gaps, **observations}
    if reasons:
        result["reason"] = " ".join(reasons)
    return result


def _loss(section, expected_rows, retired=None, *, prior_complete=True, final_queue=None):
    rows = section["rows"]
    counts = Counter(row["trajectory_id"] for row in rows)
    duplicates = {item: count for item, count in sorted(counts.items()) if count > 1}
    repeated = sorted(counts.keys() & retired) if retired is not None else []
    active_tokens = sum(row["active_tokens"] for row in rows)
    denominator = section.get("denominator")
    failures, gaps = [], []
    if duplicates:
        failures.append("Observed duplicate trajectory IDs within the loss.")
    if repeated:
        failures.append("Worker loss contains trajectories already observed in the prior loss.")
    matches = sorted({
        row["trajectory_id"] for row in rows
        if row["trajectory_id"] in repeated and final_queue is not None
        and final_queue.get(row["trajectory_id"]) == row["payload_digest"]
    })
    if repeated and set(matches) != set(repeated):
        gaps.append("Collect queue readbacks that identify the repeated worker payloads.")
    if len(rows) > expected_rows:
        failures.append("Observed loss rows exceed the planned count.")
    elif len(rows) < expected_rows:
        gaps.append("Collect the remaining planned loss rows.")
    if not prior_complete:
        gaps.append("Collect the complete prior loss cohort.")

    if denominator is None:
        denominator_status = "missing_evidence"
        gaps.append("Collect the observed loss denominator.")
    elif active_tokens > denominator or (len(rows) == expected_rows and active_tokens != denominator):
        denominator_status = "failed_check"
        failures.append("Observed loss denominator disagrees with the active-token count.")
    elif len(rows) != expected_rows:
        denominator_status = "missing_evidence"
    else:
        denominator_status = "verified"
    return _result(
        failures,
        gaps,
        expected_rows=expected_rows,
        observed_rows=len(rows),
        trajectory_ids=sorted(counts),
        duplicate_ids=duplicates,
        repeated_ids=repeated,
        matched_final_queue_ids=matches,
        active_tokens=active_tokens,
        denominator=denominator,
        denominator_status=denominator_status,
    )


def _delivery(section, prior_update, retired, prior_complete):
    failures, gaps = [], []
    attempted = set(section["attempted_ids"])
    outcome, waves = section["outcome"], section["waves"]
    if section["origin_update"] != prior_update:
        failures.append("Late delivery origin does not match the prior update.")
    if outcome == "no_delivery":
        if waves or attempted:
            failures.append("No-delivery declaration requires zero waves and no attempted IDs.")
    elif not waves or not attempted:
        failures.append("Delivery declaration requires positive waves and attempted IDs.")
    if attempted and not prior_complete:
        gaps.append("Collect the prior loss cohort to verify the attempted IDs.")
    unconfirmed = sorted(attempted - retired)
    if prior_complete and unconfirmed:
        failures.append("Late delivery attempted IDs outside the prior loss cohort.")
    return _result(
        failures,
        gaps,
        origin_update=section["origin_update"],
        outcome=outcome,
        waves=waves,
        attempted_ids=section["attempted_ids"],
        unconfirmed_ids=unconfirmed,
    )


def _queue(section, retired, prior_complete, delivery):
    boundary = section["update"]
    snapshots = section["after"]
    for entry in snapshots:
        if (entry["update"], entry["origin_update"]) != (boundary, boundary - 1):
            return _result(["Queue snapshot scope differs from the adjacent updates."], [],
                           before={}, after=[], already_present_ids=[], reentered_ids=[], overwrites=[])

    apply = delivery is not None and delivery["outcome"] == "apply_original_queue_writes"
    snapshot_waves = [entry["wave"] for entry in snapshots]
    if delivery is None:
        expected_first_wave = 0
        expected_count = max(snapshot_waves, default=0) + 1
    else:
        expected_count = max(1, delivery["waves"]) if apply else 1
        expected_first_wave = 1 if apply else 0
    if snapshot_waves != sorted(set(snapshot_waves)) or any(
        wave < expected_first_wave or wave >= expected_first_wave + expected_count
        for wave in snapshot_waves
    ):
        return _result(["Queue readback waves are duplicated or out of order."], [],
                       before={}, after=[], already_present_ids=[], reentered_ids=[], overwrites=[])

    raw = [section["before"], *(entry["present"] for entry in snapshots)]
    observed = [{item: snapshot[item] for item in sorted(retired & snapshot.keys())} for snapshot in raw]
    before, *after = observed
    reentered = set().union(*(snapshot.keys() for snapshot in after)) - before.keys()
    overwrites = []
    observation_waves = [0, *snapshot_waves]
    for start, wave, previous, current in zip(observation_waves, snapshot_waves, observed, after):
        if wave > start + 1:
            continue
        for item in sorted(previous.keys() & current.keys()):
            if previous[item] != current[item]:
                overwrites.append({
                    "trajectory_id": item,
                    "wave": wave,
                    "previous_digest": previous[item],
                    "current_digest": current[item],
                })

    failures, gaps = [], []
    if before:
        failures.append("Retired trajectories were already present in the queue before delivery.")
    if reentered:
        failures.append("Retired trajectories reentered the queue.")
    if overwrites:
        failures.append("Retired queue entries changed payload between consecutive snapshots.")
    if delivery is None:
        gaps.append("Collect the scoped late-delivery declaration.")
    if len(after) < expected_count:
        gaps.append("Collect each required queue readback.")
    if apply and any(set(delivery["attempted_ids"]) - snapshot.keys() for snapshot in after):
        gaps.append("Collect the applied-wave readback for every attempted trajectory.")
    if not prior_complete:
        gaps.append("Collect the complete prior loss cohort.")
    return _result(
        failures,
        gaps,
        before=before,
        after=after,
        waves=snapshot_waves,
        already_present_ids=sorted(before),
        reentered_ids=sorted(reentered),
        overwrites=overwrites,
    )


def audit(receipt):
    """Return (stage, kind, detail, summary) for the supplied rank and updates."""
    _shape(receipt)
    plan = receipt["plan"]
    prior_update = plan["checkpoint_step"] + 1
    resumed_update = prior_update + 1
    expected_rows = plan["rows_per_update"]
    scope = {"run_id": receipt["run_id"], "checkpoint_id": plan["checkpoint_id"], "rank": plan["rank"]}

    stages, sections = {}, {}
    for stage in STAGES:
        section = receipt.get(stage)
        if section is None:
            stages[stage] = _result([], [f"Collect the {stage} section."])
            continue
        expected_update = prior_update if stage == "prior_loss" else resumed_update
        expected_scope = {**scope, "update": expected_update}
        mismatches = [field for field in _SCOPE_FIELDS if section[field] != expected_scope[field]]
        if mismatches:
            stages[stage] = _result(
                [f"Section scope differs from the plan for {', '.join(mismatches)}."],
                [],
                scope_mismatches=mismatches,
            )
        else:
            sections[stage] = section

    retired = set()
    prior_complete = False
    if "prior_loss" in sections:
        prior = _loss(sections["prior_loss"], expected_rows)
        stages["prior_loss"] = prior
        retired.update(prior["trajectory_ids"])
        prior_complete = len(retired) == prior["observed_rows"] == expected_rows
    if "late_delivery" in sections:
        stages["late_delivery"] = _delivery(sections["late_delivery"], prior_update, retired, prior_complete)
    if "queue" in sections:
        stages["queue"] = _queue(sections["queue"], retired, prior_complete, sections.get("late_delivery"))
    if "worker_loss" in sections:
        final = None
        delivery = sections.get("late_delivery")
        queue = stages["queue"]
        if delivery is not None and stages["late_delivery"]["status"] != "failed_check" and queue.get("waves"):
            expected_final = delivery["waves"] if delivery["outcome"] == "apply_original_queue_writes" else 0
            if queue["waves"][-1] == expected_final:
                final = queue["after"][-1]
        stages["worker_loss"] = _loss(
            sections["worker_loss"], expected_rows, retired, prior_complete=prior_complete, final_queue=final
        )

    summary = {
        **scope,
        "prior_update": prior_update,
        "resumed_update": resumed_update,
        "rows_per_update": expected_rows,
        "stages": {stage: stages[stage] for stage in STAGES},
    }
    for kind in ("failed_check", "missing_evidence"):
        for stage in STAGES:
            if stages[stage]["status"] == kind:
                return stage, kind, stages[stage]["reason"], summary
    return None, None, "Captured prior loss, late-delivery declaration, queue snapshots, and worker loss passed.", summary
