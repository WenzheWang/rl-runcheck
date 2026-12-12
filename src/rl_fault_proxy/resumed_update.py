"""Audit one captured GRPO or PPO update after a checkpoint restore.

The receipt describes one DP rank and one optimizer minibatch. Field values are
opaque aliases; this module compares them without interpreting tensor content.
"""

from __future__ import annotations

from collections import Counter

from .contracts import ContractError, nonempty, number, object_keys, string_list

STAGES = ("restore", "rollout", "dispatch", "worker_loss", "optimizer", "commit")
FIELDS = {"grpo": {"actor": ("old_log_probs", "advantages", "ref_log_prob")},
          "ppo": {"critic": ("returns", "values"),
                  "actor": ("old_log_probs", "advantages")}}


def _integer(value, where, minimum=0):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{where}: expected integer >= {minimum}")


def _bool(value, where):
    if type(value) is not bool:
        raise ContractError(f"{where}: expected boolean")


def _list(value, where):
    if not isinstance(value, list):
        raise ContractError(f"{where}: expected list")


def _roles(value, roles, where):
    if not isinstance(value, dict):
        raise ContractError(f"{where}: expected role map")
    for role in value:
        if role not in roles:
            raise ContractError(f"{where}: unknown role {role}")


def _fields(value, aliases, where):
    object_keys(value, set(), set(aliases), where)
    for alias, content in value.items():
        nonempty(content, f"{where}.{alias}")


def _shape(receipt):
    """Validate supplied observations even when an earlier stage is absent."""
    object_keys(receipt, {"schema", "run_id", "algorithm", "plan"},
                set(STAGES) - {"worker_loss"} | {"worker"}, "receipt")
    if receipt["schema"] != "resume-update/v1":
        raise ContractError("receipt.schema: expected resume-update/v1")
    nonempty(receipt["run_id"], "receipt.run_id")
    algorithm = receipt["algorithm"]
    if not isinstance(algorithm, str) or algorithm not in FIELDS:
        raise ContractError("receipt.algorithm: expected grpo or ppo")
    roles = FIELDS[algorithm]
    plan = receipt["plan"]
    object_keys(plan, {"checkpoint_step", "checkpoint_id", "groups", "samples_per_group"}, set(), "plan")
    _integer(plan["checkpoint_step"], "plan.checkpoint_step")
    nonempty(plan["checkpoint_id"], "plan.checkpoint_id")
    string_list(plan["groups"], "plan.groups")
    if not plan["groups"]:
        raise ContractError("plan.groups: expected nonempty list")
    _integer(plan["samples_per_group"], "plan.samples_per_group", 1)
    if "restore" in receipt:
        row = receipt["restore"]
        object_keys(row, {"step", "dataloader", "roles"}, {"checkpoint_id"}, "restore")
        _integer(row["step"], "restore.step")
        if "checkpoint_id" in row:
            nonempty(row["checkpoint_id"], "restore.checkpoint_id")
        _bool(row["dataloader"], "restore.dataloader")
        _roles(row["roles"], roles, "restore.roles")
        for role, state in row["roles"].items():
            where = f"restore.roles.{role}"
            object_keys(state, {"model", "optimizer", "rng", "scheduler_step"}, set(), where)
            for key in ("model", "optimizer", "rng"):
                _bool(state[key], f"{where}.{key}")
            _integer(state["scheduler_step"], f"{where}.scheduler_step")
    if "rollout" in receipt:
        _list(receipt["rollout"], "rollout")
        for index, row in enumerate(receipt["rollout"]):
            where = f"rollout[{index}]"
            object_keys(row, {"id", "group", "policy_start", "policy_end"}, set(), where)
            nonempty(row["id"], f"{where}.id")
            nonempty(row["group"], f"{where}.group")
            for key in ("policy_start", "policy_end"):
                _integer(row[key], f"{where}.{key}")
    for stage in ("dispatch", "worker"):
        if stage not in receipt:
            continue
        rows_by_role = receipt[stage]
        _roles(rows_by_role, roles, stage)
        for role, batches in rows_by_role.items():
            where = f"{stage}.{role}"
            _list(batches, where)
            for index, item in enumerate(batches):
                location = f"{where}[{index}]"
                if stage == "dispatch":
                    object_keys(item, {"id", "trajectory", "mask", "active_tokens", "fields"}, set(), location)
                    nonempty(item["id"], f"{location}.id")
                    _dispatch_row(item, roles[role], location)
                else:
                    object_keys(item, {"denominator", "rows"}, set(), location)
                    _integer(item["denominator"], f"{location}.denominator", 1)
                    _list(item["rows"], f"{location}.rows")
                    for j, row in enumerate(item["rows"]):
                        row_where = f"{location}.rows[{j}]"
                        object_keys(row, {"trajectory", "mask", "loss_mask", "active_tokens", "fields"}, set(), row_where)
                        _dispatch_row(row, roles[role], row_where)
                        nonempty(row["loss_mask"], f"{row_where}.loss_mask")
    if "optimizer" in receipt:
        _roles(receipt["optimizer"], roles, "optimizer")
        for role, row in receipt["optimizer"].items():
            where = f"optimizer.{role}"
            object_keys(row, {"steps_before", "steps_after", "changed_parameters", "grad_norm"}, set(), where)
            for key in ("steps_before", "steps_after"):
                _list(row[key], f"{where}.{key}")
                for i, step in enumerate(row[key]):
                    _integer(step, f"{where}.{key}[{i}]")
            _integer(row["changed_parameters"], f"{where}.changed_parameters")
            number(row["grad_norm"], f"{where}.grad_norm", nonnegative=True)
    if "commit" in receipt:
        row = receipt["commit"]
        object_keys(row, {"step", "sample_ids"}, {"usage"}, "commit")
        _integer(row["step"], "commit.step")
        _list(row["sample_ids"], "commit.sample_ids")
        for sample_id in row["sample_ids"]:
            nonempty(sample_id, "commit.sample_ids entry")
        if "usage" in row:
            if not isinstance(row["usage"], dict):
                raise ContractError("commit.usage: expected sample map")
            for sample_id, usage in row["usage"].items():
                nonempty(sample_id, "commit.usage sample ID")
                _usage_tokens(usage, f"commit.usage.{sample_id}")
    return roles


def _dispatch_row(row, aliases, where):
    for key in ("trajectory", "mask"):
        nonempty(row[key], f"{where}.{key}")
    _integer(row["active_tokens"], f"{where}.active_tokens", 1)
    _fields(row["fields"], aliases, f"{where}.fields")


def _signature(row, aliases):
    return (row["trajectory"], row["mask"], row["active_tokens"],
            *(row["fields"][name] for name in aliases))


def _usage_tokens(usage, where):
    object_keys(usage, {"mask", "response_length", "active_ranges"}, set(), where)
    nonempty(usage["mask"], f"{where}.mask")
    _integer(usage["response_length"], f"{where}.response_length", 1)
    _list(usage["active_ranges"], f"{where}.active_ranges")
    end_of_previous = count = 0
    for span in usage["active_ranges"]:
        if not isinstance(span, list) or len(span) != 2:
            raise ContractError(f"{where}: expected [start, end] mask range")
        start, end = span
        _integer(start, where, end_of_previous)
        _integer(end, where, start + 1)
        if end > usage["response_length"]:
            raise ContractError(f"{where}: mask range exceeds response length")
        count += end - start
        end_of_previous = end
    return count


def audit(receipt):
    """Return (first boundary stage, kind, detail, observed summary)."""
    roles = _shape(receipt)
    step = receipt["plan"]["checkpoint_step"]
    role_names = tuple(roles)
    expected_count = len(receipt["plan"]["groups"]) * receipt["plan"]["samples_per_group"]
    summary = {"algorithm": receipt["algorithm"], "checkpoint_step": step,
               "step": step + 1, "roles": list(role_names), "trajectories": expected_count,
               "active_tokens": {}}

    def boundary(stage, kind, detail):
        return stage, kind, detail, summary

    restore = receipt.get("restore")
    if restore is None:
        return boundary("restore", "missing_evidence", "Collect restored model, optimizer, RNG, scheduler and dataloader state.")
    if restore["step"] != step or not restore["dataloader"]:
        return boundary("restore", "failed_check", "Restore checkpoint step or dataloader state differs from the plan.")
    if "checkpoint_id" not in restore:
        return boundary("restore", "missing_evidence", "Collect the identity of the loaded checkpoint.")
    if restore["checkpoint_id"] != receipt["plan"]["checkpoint_id"]:
        return boundary("restore", "failed_check", "Loaded checkpoint identity differs from the restore plan.")
    for role, state in restore["roles"].items():
        if not all(state[key] for key in ("model", "optimizer", "rng")) or state["scheduler_step"] != step:
            return boundary("restore", "failed_check", f"{role} model, optimizer, RNG or scheduler was not restored at checkpoint step {step}.")
    for role in role_names:
        if role not in restore["roles"]:
            return boundary("restore", "missing_evidence", f"Collect {role} restore state.")

    rollout = receipt.get("rollout")
    if rollout is None:
        return boundary("rollout", "missing_evidence", "Collect the resumed rollout sample IDs, groups and policy versions.")
    ids = [row["id"] for row in rollout]
    if len(ids) != len(set(ids)):
        return boundary("rollout", "failed_check", "Duplicate rollout sample ID.")
    groups = set(receipt["plan"]["groups"])
    if any(row["group"] not in groups for row in rollout):
        return boundary("rollout", "failed_check", "Rollout contains a group outside the plan.")
    if any(row["policy_start"] != step or row["policy_end"] != step for row in rollout):
        return boundary("rollout", "failed_check", "Rollout used a policy other than the restored checkpoint version.")
    counts = Counter(row["group"] for row in rollout)
    if any(counts[group] > receipt["plan"]["samples_per_group"] for group in groups):
        return boundary("rollout", "failed_check", "Rollout exceeds the planned sample count for a group.")
    if len(rollout) < expected_count:
        return boundary("rollout", "missing_evidence", "Collect the remaining planned rollout samples.")

    dispatch = receipt.get("dispatch")
    if dispatch is None:
        return boundary("dispatch", "missing_evidence", "Collect dispatch observations for all required roles.")
    rollout_ids = set(ids)
    cohort = None
    for role, rows in dispatch.items():
        seen = [row["id"] for row in rows]
        if len(seen) != len(set(seen)):
            return boundary("dispatch", "failed_check", f"Duplicate {role} dispatch sample ID.")
        if not set(seen) <= rollout_ids:
            return boundary("dispatch", "failed_check", f"{role} dispatch contains a foreign sample ID.")
        by_id = {row["id"]: _signature(row, ()) for row in rows}
        if cohort is None:
            cohort = by_id
        elif any(signature != cohort[sample_id] for sample_id, signature in by_id.items()
                 if sample_id in cohort):
            return boundary("dispatch", "failed_check", f"{role} token IDs or mask differ for a shared sample ID.")
        summary["active_tokens"][role] = sum(row["active_tokens"] for row in rows)
    for role in role_names:
        if role not in dispatch:
            return boundary("dispatch", "missing_evidence", f"Collect {role} dispatch observations.")
        if len(dispatch[role]) < expected_count:
            return boundary("dispatch", "missing_evidence", f"Collect the remaining {role} dispatch rows.")
        if any(set(roles[role]) - row["fields"].keys() for row in dispatch[role]):
            return boundary("dispatch", "missing_evidence", f"Collect required {role} dispatch fields.")

    worker = receipt.get("worker")
    if worker is None:
        return boundary("worker_loss", "missing_evidence", "Collect worker loss observations for all required roles.")
    missing_worker = None
    for role, batches in worker.items():
        if not batches:
            missing_worker = role
            continue
        expected = Counter(_signature(row, roles[role]) for row in dispatch[role])
        observed = Counter()
        for batch in batches:
            if batch["denominator"] != summary["active_tokens"][role]:
                return boundary("worker_loss", "failed_check", f"{role} loss denominator differs from dispatched active tokens.")
            for row in batch["rows"]:
                if row["loss_mask"] != row["mask"]:
                    return boundary("worker_loss", "failed_check", f"{role} loss mask differs from response mask.")
                if set(roles[role]) - row["fields"].keys():
                    missing_worker = role
                    continue
                observed[_signature(row, roles[role])] += 1
        if observed - expected:
            return boundary("worker_loss", "failed_check", f"{role} worker trajectory, mask, token count or required field alias differs from dispatch.")
        if expected - observed:
            missing_worker = role
    for role in role_names:
        if role not in worker:
            missing_worker = role
    if missing_worker:
        return boundary("worker_loss", "missing_evidence", f"Collect remaining {missing_worker} worker loss rows.")

    optimizer = receipt.get("optimizer")
    if optimizer is None:
        return boundary("optimizer", "missing_evidence", "Collect optimizer step, parameter change and gradient observations.")
    missing_optimizer = None
    for role, row in optimizer.items():
        if not row["steps_before"] or not row["steps_after"]:
            missing_optimizer = role
            continue
        if (len(row["steps_before"]) != len(row["steps_after"])
                or row["changed_parameters"] > len(row["steps_after"])):
            return boundary("optimizer", "failed_check", f"{role} sampled optimizer observations do not pair.")
        if row["changed_parameters"] == 0 or row["grad_norm"] <= 0:
            return boundary("optimizer", "failed_check", f"{role} sampled parameters did not change under a positive finite gradient.")
        if any(value != step for value in row["steps_before"]) or any(value != step + 1 for value in row["steps_after"]):
            return boundary("optimizer", "failed_check", f"{role} optimizer steps do not advance from {step} to {step + 1}.")
    for role in role_names:
        if role not in optimizer:
            missing_optimizer = role
    if missing_optimizer:
        return boundary("optimizer", "missing_evidence", f"Collect {missing_optimizer} sampled optimizer observations.")

    commit = receipt.get("commit")
    if commit is None:
        return boundary("commit", "missing_evidence", "Collect the committed step and sample IDs.")
    if commit["step"] != step + 1:
        return boundary("commit", "failed_check", "Committed step does not equal checkpoint step plus one.")
    if len(commit["sample_ids"]) != len(set(commit["sample_ids"])):
        return boundary("commit", "failed_check", "Duplicate committed sample ID.")
    if not set(commit["sample_ids"]) <= rollout_ids:
        return boundary("commit", "failed_check", "Commit contains a foreign sample ID.")
    if set(commit["sample_ids"]) != rollout_ids:
        return boundary("commit", "missing_evidence", "Collect remaining committed sample IDs.")
    usage = commit.get("usage", {})
    if usage.keys() - rollout_ids:
        return boundary("commit", "failed_check", "Committed mask usage contains a foreign sample ID.")
    for sample_id, row in usage.items():
        _, mask, active = cohort[sample_id]
        if row["mask"] != mask or _usage_tokens(row, f"commit.usage.{sample_id}") != active:
            return boundary("commit", "failed_check", "Committed mask or its active-token count differs from dispatch.")
    if rollout_ids - usage.keys():
        return boundary("commit", "missing_evidence", "Collect committed mask ranges for all sample IDs.")
    return None, None, "One resumed update passed all captured lifecycle checks.", summary
