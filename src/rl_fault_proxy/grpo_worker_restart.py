"""Replay native two-node GRPO worker restart observations."""

from collections import Counter
import re

from .allocation_cost import _TERMINAL
from .contracts import ContractError, nonempty, number, object_keys
from .grpo_apply_omission import _count


SCHEMA = "rollout-grpo-worker-restart-summary/v1"
JOB_SCHEMA = "rollout-grpo-worker-restart-job/v1"
JOB_RECEIPT = "grpo-job-receipt.json"
REPLICAS = (0, 1)
RANK_KEYS = {"0", "1"}
GATE_FIELDS = {
    "job_id", "replica", "step", "host", "update_id", "full_bf16_digest", "arm",
    "parameter", "server_pid", "gate_ns", "from_late_probe_to_release_ns",
    "verified_workers", "restart",
}
RANK_FIELDS = {"job_id", "replica", "step", "host", "update_id", "tp_rank",
               "pid", "start_tick", "digest", "parameter", "pre_omission", "shape", "dtype"}
SCOPE_FIELDS = ("job_id", "replica", "step", "host", "update_id", "parameter")
HOLD_COUNTERS = ("generated_tokens", "delivered_tokens")
BATCH_FIELDS = {"reply_count", "unique_request_ids", "distinct_trajectories", "matched_exactly_once"}


def _object(value, fields, label, required=()):
    if value is None:
        return {}
    object_keys(value, set(required), fields - set(required), label)
    return value


def _text(value, label):
    if value is not None:
        nonempty(value, label)
    return value


def _digest(value, label):
    if value is not None and (not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None):
        raise ContractError(f"{label}: expected SHA-256 or null")
    return value


def _same(left, right):
    return None if left is None or right is None else left == right


def _indexed(rows, fields, label, key="replica"):
    if rows is None:
        return {}
    if not isinstance(rows, list):
        raise ContractError(f"{label}: expected a list")
    indexed = {}
    for row in rows:
        row = _object(row, fields, label, required=(key,))
        coordinate = row.get(key)
        if key == "replica" and (type(coordinate) is not int or coordinate not in REPLICAS):
            raise ContractError(f"{label}: expected a replica coordinate")
        if key != "replica":
            nonempty(coordinate, key)
        if coordinate in indexed:
            raise ContractError(f"{label}: duplicate {key}")
        indexed[coordinate] = row
    return indexed


def _worker(row):
    pid, start = (_count(row.get(key), key) for key in ("pid", "start_tick"))
    return None if pid is None or start is None else (pid, start)


def _rank_checks(row, gate, rank):
    worker = _worker(row)
    return _scope_checks(row, gate, SCOPE_FIELDS) + [
        _same(_count(row.get("tp_rank"), "tp_rank"), rank),
        _same(_text(row.get("dtype"), "rank dtype"), "torch.bfloat16"),
        None if worker is None else min(worker) > 0,
        None if _digest(row.get("digest"), "rank digest") is None else True,
    ]


def _scope_checks(row, reference, fields):
    return [
        _same((_count if key in ("step", "replica") else _digest if key == "full_bf16_digest" else _text)(
            row.get(key), key), reference.get(key))
        for key in fields
    ]


def _gate_checks(gates, job, arm):
    hosts = []
    digests = []
    checks = []
    rank_digests = {}
    for replica in REPLICAS:
        gate = gates.get(replica, {})
        hosts.append(_text(gate.get("host"), "gate host"))
        digests.append(_digest(gate.get("full_bf16_digest"), "sampled projection digest"))
        workers = _object(gate.get("verified_workers"), RANK_KEYS, "verified_workers")
        checks.extend((
            _same(_text(gate.get("job_id"), "gate job_id"), job),
            _same(_count(gate.get("step"), "gate update"), 0),
            _same(_text(gate.get("arm"), "gate arm"), arm),
            None if _text(gate.get("update_id"), "gate update_id") is None else True,
            None if _count(gate.get("gate_ns"), "gate_ns") is None else gate["gate_ns"] > 0,
        ))
        if (arm, replica) != ("late", 1):
            checks.append(gate.get("restart") is None)
        identities = []
        for rank in REPLICAS:
            worker = _object(workers.get(str(rank)), RANK_FIELDS, "current worker")
            checks.extend(_rank_checks(worker, gate, rank))
            identities.append(_worker(worker))
            digest = worker.get("digest")
            if replica == 0:
                rank_digests[rank] = digest
            else:
                checks.append(_same(rank_digests[rank], digest))
        checks.append(None if None in identities else identities[0] != identities[1])
    checks.extend((None if None in hosts else hosts[0] != hosts[1], _same(*digests)))
    checks.extend(_same(gates.get(0, {}).get(key), gates.get(1, {}).get(key))
                  for key in ("update_id", "parameter"))
    return checks


def _hold_checks(observation, gates):
    fields = {"replica", "scope", "entry_rejected", "native_scheduler_paused",
              "counter_before", "counter_after", "samples", *HOLD_COUNTERS}
    rows = _indexed(observation, fields, "held replicas")
    checks, observations = [], []
    for replica in REPLICAS:
        row = rows.get(replica, {})
        scope = _object(row.get("scope"), GATE_FIELDS, "hold scope")
        reference = gates.get(replica, {})
        checks.extend(_scope_checks(scope, reference, (*SCOPE_FIELDS, "full_bf16_digest")))
        samples = _count(row.get("samples"), "hold samples")
        checks.append(None if samples is None else samples > 0)
        for key in ("counter_before", "counter_after"):
            value = row.get(key)
            if value is not None:
                if not isinstance(value, dict):
                    raise ContractError(f"{key}: expected native counter snapshot")
                for sample in value.values():
                    number(sample, key, nonnegative=True)
        before, after = row.get("counter_before"), row.get("counter_after")
        frozen = _same(before or None, after or None)
        checks.append(frozen)
        for key in ("entry_rejected", "native_scheduler_paused"):
            value = row.get(key)
            if value is not None and type(value) is not bool:
                raise ContractError(f"{key}: expected boolean or null")
            checks.append(value)
        counters = {key: _count(row.get(key), key) for key in HOLD_COUNTERS}
        checks.extend(_same(value, 0) for value in counters.values())
        observations.append({"replica": replica, "native_counters_frozen": frozen, **counters})
    return checks, observations


def _late_checks(restart, gate):
    checks = []
    after = _object(restart.get("after"), RANK_KEYS, "fresh readbacks")
    before = _object(restart.get("before"), RANK_KEYS, "retired readbacks")
    injected = _object(restart.get("injected_readback"), RANK_FIELDS, "late readback")
    checks.extend(_rank_checks(injected, gate, 1))
    retired_workers, current_workers = [], []
    for rank in REPLICAS:
        retired = _object(before.get(str(rank)), RANK_FIELDS, "retired readback")
        current = _object(after.get(str(rank)), RANK_FIELDS, "fresh readback")
        checks.extend(_rank_checks(retired, gate, rank))
        checks.extend(_rank_checks(current, gate, rank))
        retired_workers.append(_worker(retired))
        current_workers.append(_worker(current))
        checks.append(_same(retired.get("digest"), current.get("digest")))
        if rank == 1:
            checks.extend(_same(injected.get(key), retired.get(key)) for key in ("digest", "update_id"))
            checks.append(_same(_worker(injected), retired_workers[-1]))
    known_retired = set(retired_workers) - {None}
    known_current = set(current_workers) - {None}
    retired_complete = None not in retired_workers
    current_complete = None not in current_workers
    checks.append(None if not retired_complete else len(known_retired) == len(REPLICAS))
    if known_retired & known_current:
        checks.append(False)
    else:
        checks.append(True if retired_complete and current_complete else None)
    verdict = _object(restart.get("late_verdict"), {"missing_ranks", "stale_ranks"}, "late verdict")
    for observed, expected in ((restart.get("late_accepted_ranks"), [0]), (restart.get("replaced_ranks"), [0, 1]),
                               (verdict.get("missing_ranks"), [1]), (verdict.get("stale_ranks"), [])):
        if observed is not None and (not isinstance(observed, list) or
                                     any(type(rank) is not int for rank in observed)):
            raise ContractError("expected a list of TP ranks")
        checks.append(_same(observed, expected))
    return checks


def _fresh_checks(recovery, healthy, restart, job):
    checks = _gate_checks(recovery, job, "late")
    after = restart.get("after") or {}
    for replica in REPLICAS:
        current, control = recovery.get(replica, {}), healthy.get(replica, {})
        checks.extend(_same(current.get(key), control.get(key)) for key in ("full_bf16_digest", "parameter"))
        for rank in RANK_KEYS:
            fresh = (current.get("verified_workers") or {}).get(rank) or {}
            matched = (control.get("verified_workers") or {}).get(rank) or {}
            checks.append(_same(fresh.get("digest"), matched.get("digest")))
            if replica == 1:
                recovered = after.get(rank) or {}
                checks.extend(_same(fresh.get(key), recovered.get(key)) for key in ("digest", "update_id"))
                checks.append(_same(_worker(fresh), _worker(recovered)))
    return checks


def _batch_rows(arm, field, fields):
    rows = arm.get(field)
    if rows is None:
        return None
    if not isinstance(rows, list):
        raise ContractError(f"{field}: expected a list")
    return [_object(row, fields, field) for row in rows]


def _trajectory_key(row):
    return (_digest(row.get("trajectory"), "trajectory fingerprint"), _count(row.get("tokens"), "tokens"))


def _loss_checks(arm, *, partial_loss=False, incomplete_stream=False):
    fields = {"replica", "policy", "first_tokens", "loss_matches", "request", "trajectory"}
    requests = _indexed(arm.get("first_requests"), fields, "first requests")
    batch = _object(arm.get("first_policy_batch"), BATCH_FIELDS, "first policy batch")
    replies = _batch_rows(arm, "first_batch_replies", {"request", "trajectory", "tokens", "replica", "policy"})
    losses = _batch_rows(arm, "first_batch_loss_rows", {"trajectory", "tokens", "rank"})
    checks = []
    measured = None
    if replies is not None and losses is not None:
        keys = [_trajectory_key(row) for row in replies]
        loss_keys = [_trajectory_key(row) for row in losses]
        request_ids = [_digest(row.get("request"), "request fingerprint") for row in replies]
        replicas = [_count(row.get("replica"), "reply replica") for row in replies]
        policies = [_count(row.get("policy"), "reply policy") for row in replies]
        ranks = [_count(row.get("rank"), "actor rank") for row in losses]
        checks.extend(None if replica is None else replica in REPLICAS for replica in replicas)
        checks.extend(_same(policy, 0) for policy in policies)
        checks.extend(None if rank is None else rank in range(4) for rank in ranks)
        checks.extend(None if tokens is None else tokens > 0 for _, tokens in keys + loss_keys)
        checks.append(None if incomplete_stream and len(replies) < 32 else len(replies) == 32)
        for observed in (request_ids, [fingerprint for fingerprint, _ in keys]):
            known = [value for value in observed if value is not None]
            checks.append(False if len(known) != len(set(known)) else None if None in observed else True)
        if partial_loss:
            known_losses = [key for key in loss_keys if None not in key]
            checks.append(len(known_losses) == len(set(known_losses)))
            if (not incomplete_stream or len(replies) == 32) and all(None not in key for key in keys):
                checks.append(set(known_losses).issubset(keys))
        complete = all(None not in key for key in keys + loss_keys)
        if complete and None not in request_ids:
            delivered, consumed = Counter(keys), Counter(loss_keys)
            measured = {
                "reply_count": len(replies),
                "unique_request_ids": len(set(request_ids)),
                "distinct_trajectories": len({fingerprint for fingerprint, _ in keys}),
                "matched_exactly_once": sum(count == consumed[key] == 1 for key, count in delivered.items()),
            }
            if not partial_loss:
                checks.append(consumed.keys() == delivered.keys())
    for key in sorted(BATCH_FIELDS):
        claimed = _count(batch.get(key), key)
        observed = measured.get(key) if measured is not None else None
        if incomplete_stream or (partial_loss and key == "matched_exactly_once"):
            checks.append(_same(claimed, observed))
        else:
            checks.extend((_same(claimed, 32), _same(observed, 32)))
    first_requests = []
    for replica in REPLICAS:
        row = requests.get(replica, {})
        policy = _count(row.get("policy"), "first reply policy")
        tokens = _count(row.get("first_tokens"), "first_tokens")
        matches_loss = _count(row.get("loss_matches"), "actual loss matches")
        checks.extend((_same(policy, 0), None if tokens is None else tokens > 0))
        if not partial_loss:
            checks.append(_same(matches_loss, 1))
        first_requests.append({"replica": replica, "policy": policy, "tokens": tokens,
                               "actual_loss_matches": matches_loss})
        request = _digest(row.get("request"), "first request fingerprint")
        trajectory = _digest(row.get("trajectory"), "first trajectory fingerprint")
        if request is not None and trajectory is not None and tokens is not None and measured is not None:
            matches = [reply for reply in replies if reply["request"] == request]
            checks.append(len(matches) == 1)
            if len(matches) == 1:
                checks.extend((_same(matches[0].get("replica"), replica),
                               _same(_trajectory_key(matches[0]), (trajectory, tokens))))
                if partial_loss:
                    checks.append(_same(matches_loss, consumed[(trajectory, tokens)]))
        else:
            checks.append(None)
    return checks, measured, first_requests


def _accounting_rows(accounting):
    fields = {"job_id", "state", "exit_code", "elapsed_seconds", "gpu_count"}
    return _indexed(accounting.get("rows"), fields, "allocation rows", key="job_id")


def _parent_components(rows, job, expected_cards):
    expected = {f"{job}+0", f"{job}+1"} if expected_cards == 4 else {job}
    components = {row_id: row for row_id, row in rows.items() if row_id.split("+", 1)[0] == job}
    return components, expected


def parent_bill(accounting, job):
    """Recompute the selected two-node A800 parent's settled allocation."""
    accounting = _object(accounting, {"rows", "card_seconds_by_job", "total_card_seconds"}, "accounting")
    components, expected = _parent_components(_accounting_rows(accounting), job, 4)
    report = {"job_id": job, "status": "deferred", "card_seconds": None, "card_hours": None}
    if components.keys() - expected:
        raise ContractError("expected the two heterogeneous allocation components for the selected parent")
    if components.keys() != expected:
        return {**report, "detail": "Collect both Slurm allocation components for this parent."}
    total = 0
    for row in components.values():
        state = _text(row.get("state"), "Slurm state")
        code = _text(row.get("exit_code"), "Slurm exit code")
        elapsed = _count(row.get("elapsed_seconds"), "elapsed_seconds")
        cards = _count(row.get("gpu_count"), "gpu_count")
        if state not in _TERMINAL or None in (code, elapsed, cards):
            return {**report, "detail": "Wait for both Slurm components to settle with elapsed time and GPU counts."}
        if not re.fullmatch(r"[0-9]+:[0-9]+", code) or (state == "COMPLETED") != (code == "0:0") or cards != 2:
            raise ContractError("Slurm terminal state, exit code or allocated GPU count is inconsistent")
        total += elapsed * cards
    claims = accounting.get("card_seconds_by_job")
    if claims is not None and (not isinstance(claims, dict) or
                               (job in claims and _count(claims[job], "claimed card seconds") != total)):
        raise ContractError("Slurm parent total disagrees with its components")
    return {**report, "status": "verified", "card_seconds": total, "card_hours": total / 3600}


def _accounting_checks(accounting, jobs):
    rows = _accounting_rows(accounting)
    job_ids = set(jobs) - {None}
    checks = [False] if len(job_ids) != len([job for job in jobs if job is not None]) or any(
        (None not in jobs and row_id.split("+", 1)[0] not in job_ids) or not re.fullmatch(r"[0-9]+(?:\+[0-9]+)?", row_id)
        for row_id in rows
    ) else []
    by_job = accounting.get("card_seconds_by_job")
    if by_job is None:
        by_job = {}
    elif not isinstance(by_job, dict):
        raise ContractError("card_seconds_by_job: expected an object")
    if None not in jobs and by_job.keys() - job_ids:
        checks.append(False)
    measured = {}
    for job, expected_cards, expected_state in zip(jobs, (2, 4, 4, 4), ("COMPLETED", "FAILED", "COMPLETED", "COMPLETED")):
        by_component, expected_components = _parent_components(rows, job, expected_cards)
        components = list(by_component.values())
        if not components:
            checks.append(None)
            continue
        observed_components = set(by_component)
        complete = observed_components == expected_components
        checks.append(False if observed_components - expected_components else True if complete else None)
        cards = [_count(row.get("gpu_count"), "gpu_count") for row in components]
        elapsed = [_count(row.get("elapsed_seconds"), "elapsed_seconds") for row in components]
        checks.extend(_same(count, 2) for count in cards)
        checks.append(None if None in elapsed else min(elapsed) > 0)
        for row in components:
            state = _text(row.get("state"), "Slurm state")
            code = _text(row.get("exit_code"), "Slurm exit code")
            if code is not None and re.fullmatch(r"[0-9]+:[0-9]+", code) is None:
                raise ContractError("Slurm exit code: expected exit:signal")
            checks.append(_same(state, expected_state))
            checks.append(None if code is None else ((code == "0:0") == (expected_state == "COMPLETED")))
        if complete and None not in cards and None not in elapsed:
            measured[job] = sum(count * duration for count, duration in zip(cards, elapsed))
        checks.append(_same(_count(by_job.get(job), "allocation card seconds"), measured.get(job)))
    total = sum(measured.values()) if None not in jobs and measured.keys() == job_ids else None
    checks.append(_same(_count(accounting.get("total_card_seconds"), "total card seconds"), total))
    return checks, measured, total


def _receipt_header(receipt):
    observation_fields = {"healthy", "recovery", "preflight_job", "failed_attempt_job", "accounting"}
    object_keys(receipt, {"schema", "capture_inputs_manifest_sha256", "topology"}, observation_fields, "worker restart summary")
    _digest(receipt["capture_inputs_manifest_sha256"], "capture_inputs_manifest_sha256")
    if receipt["capture_inputs_manifest_sha256"] is None:
        raise ContractError("capture_inputs_manifest_sha256 is required")
    topology = receipt["topology"]
    fields = ("device", "cards", "nodes", "replicas", "tp")
    object_keys(topology, set(fields), set(), "topology")
    if (receipt["schema"] != SCHEMA or topology["device"] != "a800" or
            tuple(_count(topology[key], key) for key in fields[1:]) != (4, 2, 2, 2)):
        raise ContractError("expected four A800 GPUs in two single-node TP2 replicas")


def job_receipt_header(receipt, job):
    object_keys(receipt, {"schema", "job_id", "arm", "accounting"},
                {"first_actor_step", "first_loss_unsealed", "native_event_issues"},
                "GRPO job receipt")
    if receipt["schema"] != JOB_SCHEMA or receipt["job_id"] != job:
        raise ContractError("GRPO job receipt does not belong to the selected Slurm parent")
    arm = receipt["arm"]
    if "first_actor_step" in receipt and (
            type(receipt["first_actor_step"]) is not int or receipt["first_actor_step"] != 1 or arm is None):
        raise ContractError("step-bound GRPO job receipt requires a first actor step and an observed arm")
    if "first_loss_unsealed" in receipt and (receipt["first_loss_unsealed"] is not True or "first_actor_step" not in receipt):
        raise ContractError("an unsealed loss snapshot requires explicit first actor step evidence")
    if "native_event_issues" in receipt:
        issues = receipt["native_event_issues"]
        if receipt.get("first_loss_unsealed") is not True or not isinstance(issues, list) or not issues:
            raise ContractError("native event issues require an unsealed loss snapshot")
        for issue in issues:
            fields = {"file", "line", "kind"}
            object_keys(issue, fields, set(), "native event issue")
            name = _text(issue["file"], "native event filename")
            if (not name or re.fullmatch(r"coordinator-native-[A-Za-z0-9_.-]+\.jsonl", name) is None
                    or not _count(issue["line"], "native event line")
                    or issue["kind"] not in ("truncated_tail", "invalid_line")):
                raise ContractError("invalid native event issue")
    if arm is not None:
        object_keys(arm, {"job_id", "gates", "first_requests", "first_policy_batch",
                          "first_batch_replies", "first_batch_loss_rows"}, set(), "GRPO job arm")
        if arm["job_id"] != job:
            raise ContractError("GRPO loss rows do not belong to the selected Slurm parent")


def inspect(receipt):
    """Return the first confirmed disagreement or evidence gap and checked measurements."""
    _receipt_header(receipt)
    arm_fields = {"job_id", "gates", "first_requests", "first_policy_batch", "effective_config_sha256",
                  "first_batch_replies", "first_batch_loss_rows"}
    healthy = _object(receipt.get("healthy"), arm_fields, "healthy arm")
    recovery = _object(receipt.get("recovery"), arm_fields | {"holds", "republish_ns"}, "recovery arm")
    good_gates = _indexed(healthy.get("gates"), GATE_FIELDS, "healthy gates")
    repaired = _indexed(recovery.get("gates"), GATE_FIELDS, "recovery gates")
    holds = _object(recovery.get("holds"), {"held", "late"}, "hold windows")
    restart = _object(repaired.get(1, {}).get("restart"), {
        "replaced_ranks", "late_accepted_ranks", "late_verdict", "before", "after",
        "injected_readback", "rebuild_ns",
    }, "target replica restart")
    jobs = [_text(value, "Slurm parent job") for value in (
        receipt.get("preflight_job"), receipt.get("failed_attempt_job"), healthy.get("job_id"), recovery.get("job_id"),
    )]
    configs = [_digest(arm.get("effective_config_sha256"), "effective_config_sha256") for arm in (healthy, recovery)]
    timing = {field: _count(row.get(field), field) for field, row in
              (("rebuild_ns", restart), ("republish_ns", recovery))}
    late_intervals = [_count(repaired.get(replica, {}).get("from_late_probe_to_release_ns"), "late interval")
                      for replica in REPLICAS]
    repair_gates = [_count(repaired.get(replica, {}).get("gate_ns"), "recovery gate") for replica in REPLICAS]
    intervals = list(zip(late_intervals, repair_gates)) + [(value, repair_gates[1]) for value in timing.values()]
    timing_checks = [None if duration is None or gate is None else 0 < duration <= gate
                     for duration, gate in intervals]
    accounting = _object(receipt.get("accounting"), {"rows", "card_seconds_by_job", "total_card_seconds"}, "accounting")
    cost_checks, measured, total = _accounting_checks(accounting, jobs)
    healthy_loss, healthy_batch, healthy_first = _loss_checks(healthy)
    recovery_loss, recovery_batch, recovery_first = _loss_checks(recovery)
    held_checks, held = _hold_checks(holds.get("held"), repaired)
    late_hold_checks, late_hold = _hold_checks(holds.get("late"), repaired)
    summary = {
        "capture_inputs_manifest_sha256": receipt["capture_inputs_manifest_sha256"],
        "healthy_gate_ns": [good_gates.get(replica, {}).get("gate_ns") for replica in REPLICAS],
        "recovery_gate_ns": repair_gates,
        "from_late_probe_to_release_ns": late_intervals,
        "late_accepted_ranks": restart.get("late_accepted_ranks"),
        "holds": {"held": held, "late": late_hold},
        "first_requests": {"healthy": healthy_first, "recovery": recovery_first},
        "first_policy_batch": {"healthy": healthy_batch, "recovery": recovery_batch},
        "card_seconds_by_job": measured,
        "total_card_seconds": total,
        **timing,
    }
    stages = (
        ("paired_configuration", [_same(*configs)], "Compare the effective GRPO configurations."),
        ("healthy_readback", _gate_checks(good_gates, jobs[2], "healthy"),
         "Collect the current publication readbacks from both TP ranks on each replica."),
        ("held_before_restart", held_checks,
         "Check both replicas for frozen native counters and zero generated and delivered tokens before restart."),
        ("late_worker_rejection", _late_checks(restart, repaired.get(1, {})),
         "Compare the retired readback to its original worker and the fresh worker at the same update and digest."),
        ("held_after_late_receipt", late_hold_checks,
         "Check both replicas for frozen native counters and zero generated and delivered tokens after the late receipt."),
        ("fresh_readback", _fresh_checks(repaired, good_gates, restart, jobs[3]) + timing_checks,
         "Verify both ranks of both replicas at the current publication before release."),
        ("worker_loss", healthy_loss + recovery_loss,
         "Join each arm's unique first-batch replies to exactly one actual actor loss input each."),
        ("device_time", cost_checks, "Reconcile both arm allocations, the preflight and the failed attempt."),
    )
    last = None
    for stage, checks, detail in stages:
        if False in checks:
            return "failed_check", stage, detail, last, summary
        if None in checks:
            return "missing_evidence", stage, detail, last, summary
        last = stage
    return (None, None, "Both replicas stayed held through the retired receipt and resumed after fresh readbacks.",
            last, summary)
