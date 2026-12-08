"""Conservative analysis of a synchronous online-RL event window.

All rank, model and runtime identities are producer declarations. Linking records
does not authenticate a real RL run or prove that full parameters were updated.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .contracts import ContractError, canonical_hash, parse_json, validate_evidence, validate_manifest
from .event_contracts import EXECUTION_FIELDS, PROTOCOL, validate_record


def import_event_trace(manifest: dict, trace: str | Path) -> tuple[dict, dict]:
    validate_manifest(manifest)
    if manifest["backend"] != "import":
        raise ContractError("event trace import requires backend=import")
    path = Path(trace)
    if path.is_symlink() or not path.is_file():
        raise ContractError("event trace must be a regular nonsymlink file")
    before = path.stat()
    if before.st_size > 64 * 1024 * 1024:
        raise ContractError("event trace exceeds 64 MiB")
    raw = path.read_bytes()
    after = path.stat()
    if path.is_symlink() or (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ContractError("event trace changed during snapshot")
    if not raw or len(raw) > 64 * 1024 * 1024:
        raise ContractError("empty or oversized event trace")
    lines = raw.splitlines()
    if len(lines) > 100000:
        raise ContractError("event trace exceeds 100000 records")
    if len(lines[0]) > 1024 * 1024:
        raise ContractError("event header exceeds 1 MiB")
    first = validate_record(parse_json(lines[0], "event line 1"))
    if first["kind"] != "run_start" or first["seq"] != 0:
        raise ContractError("event trace must start with run_start at seq=0")
    header = first["payload"]
    if header["run_id"] != manifest["run_id"] or header["manifest_sha256"] != canonical_hash(manifest):
        raise ContractError("event run_id or manifest SHA256 mismatch")
    if header["update_scope"] != manifest["proxy"]["update_scope"]:
        raise ContractError("event update scope disagrees with manifest")
    if "event_contract" not in manifest or canonical_hash({key: header[key] for key in EXECUTION_FIELDS}) != canonical_hash(manifest["event_contract"]):
        raise ContractError("event header differs from frozen event_contract")
    expected_ranks = set(header["expected_train_ranks"])
    expected_workers = set(header["expected_rollout_workers"])
    current_policy = header["initial_policy_version"]
    initial_step = header["initial_optimizer_step"]
    cycle = None
    seen_rollouts = set()
    next_iteration = 0
    updates, completed_cycles, tokens = 0, 0, 0
    protocol_errors, version_errors = 0, 0
    diagnostics, issues = [], []
    metrics = {"reward_mean": [], "train_nonfinite_count": [], "unapplied_rank_step_count": []}
    measurement_keys = set()
    measurement_events = 0
    capabilities = set()
    previous_time = first["time_s"]
    accepted_records = 1
    end_status = None
    framing_valid = True

    def problem(code, line, detail, *, version=False):
        nonlocal protocol_errors, version_errors
        if version:
            version_errors += 1
        else:
            protocol_errors += 1
        if cycle is not None:
            cycle["valid"] = False
        diagnostics.append({"line": line, "code": code, "detail": detail})

    def measure(payload):
        nonlocal measurement_events
        values = payload["measurements"]
        for name in values:
            if name not in measurement_keys:
                measurement_keys.add(name)
                metrics[f"train_{name}"] = [None] * measurement_events
        for name in measurement_keys:
            metrics[f"train_{name}"].append(values.get(name))
        measurement_events += 1
        metrics["train_nonfinite_count"].append(payload["nonfinite_count"])
        metrics["unapplied_rank_step_count"].append(int(not payload["applied"]))

    for index, line in enumerate(lines[1:], 2):
        if end_status is not None:
            framing_valid = False
            issues.append(f"line {index}: data after terminal event; remaining suffix not analyzed")
            break
        try:
            if len(line) > 1024 * 1024:
                raise ContractError("event record exceeds 1 MiB")
            record = validate_record(parse_json(line, f"event line {index}"))
            if record["seq"] != accepted_records:
                raise ContractError("missing/duplicate/out-of-order sequence number")
            if record["time_s"] < previous_time:
                raise ContractError("event time moved backwards")
            if record["kind"] == "run_start":
                raise ContractError("unexpected second run_start")
        except ContractError as exc:
            framing_valid = False
            issues.append(f"line {index}: {exc}; remaining suffix not analyzed")
            break
        previous_time = record["time_s"]
        accepted_records += 1
        kind, p = record["kind"], record["payload"]
        if kind == "run_end":
            end_status = p["status"]
            if end_status == "completed" and cycle is not None:
                problem("incomplete_completed_cycle", index, "completed stream has an unfinished cycle")
            continue
        if kind == "rollout":
            if cycle is not None:
                problem("rollout_before_sync", index, "previous cycle has not finished")
            valid = cycle is None
            cycle = {"iteration": p["iteration"], "rollout_id": p["rollout_id"], "policy": p["policy_version"],
                     "sample_count": p["sample_count"], "reward": False, "steps": {}, "valid": valid, "counted": False}
            if p["iteration"] != next_iteration:
                problem("iteration_mismatch", index, "expected the next local-window iteration")
            if p["rollout_id"] in seen_rollouts:
                problem("duplicate_rollout", index, "rollout identity reused")
            else:
                seen_rollouts.add(p["rollout_id"])
                tokens += p["generated_tokens"]
            if p["policy_version"] != current_policy:
                problem("stale_rollout_policy", index, "rollout version differs from last acknowledged policy", version=True)
            capabilities.add("rollout_event")
            continue
        if cycle is None or p["iteration"] != cycle["iteration"]:
            problem("event_without_cycle", index, f"{kind} has no matching rollout iteration")
            continue
        if "rollout_id" in p and p["rollout_id"] != cycle["rollout_id"]:
            problem("rollout_identity_mismatch", index, f"{kind} refers to another rollout")
            continue
        if kind == "reward":
            if cycle["reward"] or cycle["steps"]:
                problem("reward_order", index, "reward is duplicated or follows optimizer events")
                continue
            if p["reward_id"] != header["reward_id"] or p["reward_count"] != cycle["sample_count"]:
                problem("reward_binding_mismatch", index, "reward identity/count differs from header/rollout")
                continue
            cycle["reward"] = True
            metrics["reward_mean"].append(p["mean_reward"])
            capabilities.add("reward_event")
        elif kind == "optimizer_step":
            if not cycle["reward"]:
                problem("update_before_reward", index, "update lacks a matching reward record")
                continue
            rank = p["rank"]
            if rank not in expected_ranks or rank in cycle["steps"]:
                problem("unexpected_or_duplicate_rank", index, "optimizer rank is unexpected or duplicated")
                continue
            measure(p)
            capabilities.add("optimizer_step_event")
            wanted_step = initial_step + updates + int(p["applied"])
            if p["optimizer_step"] != wanted_step:
                problem("optimizer_counter_mismatch", index, "rank counter disagrees with observed update window")
            if p["from_policy_version"] != current_policy or p["from_policy_version"] != cycle["policy"]:
                problem("optimizer_policy_mismatch", index, "optimizer source differs from rollout/acknowledged policy", version=True)
            if (p["applied"] and p["to_policy_version"] == p["from_policy_version"]) or (
                    not p["applied"] and p["to_policy_version"] != p["from_policy_version"]):
                problem("optimizer_target_version", index, "target version disagrees with applied flag", version=True)
            cycle["steps"][rank] = p
            if set(cycle["steps"]) == expected_ranks:
                steps = list(cycle["steps"].values())
                if len({(s["applied"], s["optimizer_step"], s["to_policy_version"]) for s in steps}) != 1:
                    problem("rank_update_disagreement", index, "ranks disagree on application, counter or target version")
                if cycle["valid"] and all(s["applied"] for s in steps):
                    updates += 1
                    cycle["counted"] = True
        elif kind == "weight_sync":
            if set(cycle["steps"]) != expected_ranks or not cycle["counted"]:
                problem("sync_without_complete_update", index, "not all expected ranks applied a coherent update")
                continue
            if set(p["acknowledged_rollout_workers"]) != expected_workers:
                problem("missing_sync_ack", index, "rollout worker acknowledgements are incomplete or unexpected")
            target = next(iter(cycle["steps"].values()))["to_policy_version"]
            if p["policy_version"] != target:
                problem("sync_policy_mismatch", index, "acknowledged policy differs from optimizer target", version=True)
            capabilities.add("weight_sync_event")
            if cycle["valid"]:
                completed_cycles += 1
                current_policy = target
                next_iteration += 1
                cycle = None
    complete = framing_valid and end_status is not None and end_status != "interrupted"
    if end_status is None:
        issues.append("terminal event absent in analyzed prefix")
    metrics.update({"trace_complete": [1 if complete else None], "protocol_error_count": [protocol_errors],
                    "policy_version_error_count": [version_errors], "failed_run_count": [int(end_status == "failed")],
                    "completed_online_cycle_count": [completed_cycles]})
    conditions = ["online_event_trace"]
    if completed_cycles:
        conditions.append("observed_online_cycle")
    if complete:
        conditions.append("complete_event_trace")
    evidence = {"schema_version": 1, "run_id": manifest["run_id"], "manifest_sha256": canonical_hash(manifest),
                "origin": header["origin"], "producer": f"{PROTOCOL}; producer_revision={header['producer_revision']}",
                "cases": {case["id"]: {"mode": header["mode"], "activated_conditions": conditions.copy(),
                          "capabilities": sorted(capabilities),
                          "exposure": {"optimizer_updates": updates, "generated_tokens": tokens,
                                       "wall_time_s": previous_time - first["time_s"]},
                          "metrics": {key: values.copy() for key, values in metrics.items()},
                          "mapping_valid": header["mapping_valid"], "skipped": False}
                          for case in manifest["cases"]}}
    validate_evidence(evidence)
    receipt = {"schema_version": 1, "protocol": PROTOCOL, "manifest_sha256": canonical_hash(manifest),
               "evidence_sha256": canonical_hash(evidence), "header": header,
               "artifacts": [{"path": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}],
               "accepted_records": accepted_records, "total_lines": len(lines), "issues": issues,
               "diagnostics": diagnostics,
               "limitations": ["Events, rank membership, identities and applied flags are producer declarations, not authentication.",
                               "One synchronous rollout/reward/update/sync per local iteration only; no asynchronous or replay semantics.",
                               "Counts cover this observed window only; initial optimizer step does not add exposure.",
                               "No parameter tensor, optimizer state, reward correctness or full-parameter coverage verified.",
                               "S/L mode is declared; adequate duration comes from frozen case exposure, not a universal step threshold.",
                               "Framing loss stops suffix analysis; a valid prior fault remains visible, incomplete healthy data cannot pass completion checks."]}
    return evidence, receipt
