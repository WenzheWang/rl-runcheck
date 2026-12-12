"""Audit matched continuous and restored updates on two data-parallel ranks."""

from __future__ import annotations

from collections import Counter

from .contracts import ContractError, nonempty, number, object_keys
from .resumed_update import (
    FIELDS, _bool, _dispatch_row, _integer, _list, _roles, _signature, _usage_tokens,
)

ARMS = ("continuous", "resumed")
RANKS = ("0", "1")
GROUPS = 8
SAMPLES_PER_GROUP = 4
ROWS_PER_RANK = GROUPS * SAMPLES_PER_GROUP // len(RANKS)
STEPS = ("steps_before", "steps_after")
PARAMETERS = ("parameters_before", "parameters_after")
MISSING = "missing_evidence"
FAILED = "failed_check"


def _sample_map(value, where):
    if not isinstance(value, dict):
        raise ContractError(f"{where}: expected sample map")
    for sample_id in value:
        nonempty(sample_id, f"{where} sample ID")


def _rank_map(value, where):
    if not isinstance(value, dict) or any(rank not in RANKS for rank in value):
        raise ContractError(f"{where}: expected a map with rank keys '0' and '1'")


def _shape(receipt):
    object_keys(receipt, {"schema", "run_id", "algorithm", "checkpoint_step", "checkpoint_id"},
                set(ARMS), "receipt")
    if receipt["schema"] != "resume-update-pair/v1":
        raise ContractError("receipt.schema: expected resume-update-pair/v1")
    nonempty(receipt["run_id"], "receipt.run_id")
    algorithm = receipt["algorithm"]
    if not isinstance(algorithm, str) or algorithm not in FIELDS:
        raise ContractError("receipt.algorithm: expected grpo or ppo")
    roles = FIELDS[algorithm]
    _integer(receipt["checkpoint_step"], "receipt.checkpoint_step")
    nonempty(receipt["checkpoint_id"], "receipt.checkpoint_id")
    for name in ARMS:
        if name not in receipt:
            continue
        arm = receipt[name]
        keys = {"step", "checkpoint_id", "input", "dispatch", "worker", "commit"}
        if name == "resumed":
            keys.add("restore")
        object_keys(arm, set(), keys, name)
        if "step" in arm:
            _integer(arm["step"], f"{name}.step")
        if "checkpoint_id" in arm:
            nonempty(arm["checkpoint_id"], f"{name}.checkpoint_id")
        if "restore" in arm:
            _restore_shape(arm["restore"], roles)
        if "input" in arm:
            _sample_map(arm["input"], f"{name}.input")
            for sample_id, row in arm["input"].items():
                where = f"{name}.input.{sample_id}"
                aliases = {"group", "trajectory", "mask", "reward"}
                object_keys(row, aliases | {"policy"}, set(), where)
                for key in aliases:
                    nonempty(row[key], f"{where}.{key}")
                _integer(row["policy"], f"{where}.policy")
        if "dispatch" in arm:
            _roles(arm["dispatch"], roles, f"{name}.dispatch")
            for role, rows in arm["dispatch"].items():
                _sample_map(rows, f"{name}.dispatch.{role}")
                for sample_id, row in rows.items():
                    where = f"{name}.dispatch.{role}.{sample_id}"
                    object_keys(row, {"trajectory", "mask", "reward", "active_tokens", "fields"}, set(), where)
                    _dispatch_row(row, roles[role], where)
                    nonempty(row["reward"], f"{where}.reward")
        if "worker" in arm:
            _roles(arm["worker"], roles, f"{name}.worker")
            for role, ranks in arm["worker"].items():
                where = f"{name}.worker.{role}"
                _rank_map(ranks, where)
                for rank, record in ranks.items():
                    _worker_shape(record, roles[role], f"{where}.{rank}")
        if "commit" in arm:
            _sample_map(arm["commit"], f"{name}.commit")
            for sample_id, row in arm["commit"].items():
                _usage_tokens(row, f"{name}.commit.{sample_id}")
    return roles


def _restore_shape(restore, roles):
    object_keys(restore, {"dataloader", "ranks"}, set(), "resumed.restore")
    _bool(restore["dataloader"], "resumed.restore.dataloader")
    _roles(restore["ranks"], roles, "resumed.restore.ranks")
    for role, ranks in restore["ranks"].items():
        where = f"resumed.restore.ranks.{role}"
        _rank_map(ranks, where)
        for rank, state in ranks.items():
            location = f"{where}.{rank}"
            object_keys(state, {"model", "optimizer", "rng", "scheduler_step"}, set(), location)
            for key in ("model", "optimizer", "rng"):
                _bool(state[key], f"{location}.{key}")
            _integer(state["scheduler_step"], f"{location}.scheduler_step")


def _worker_shape(record, aliases, where):
    object_keys(record, set(), {"local_tokens", "denominators", "rows", "optimizer"}, where)
    if "local_tokens" in record:
        _integer(record["local_tokens"], f"{where}.local_tokens")
    if "denominators" in record:
        _list(record["denominators"], f"{where}.denominators")
        for index, value in enumerate(record["denominators"]):
            _integer(value, f"{where}.denominators[{index}]", 1)
    if "rows" in record:
        _list(record["rows"], f"{where}.rows")
        for index, row in enumerate(record["rows"]):
            location = f"{where}.rows[{index}]"
            object_keys(row, {"id", "trajectory", "mask", "loss_mask", "active_tokens", "fields"}, set(), location)
            nonempty(row["id"], f"{location}.id")
            _dispatch_row(row, aliases, location)
            nonempty(row["loss_mask"], f"{location}.loss_mask")
    if "optimizer" in record:
        optimizer = record["optimizer"]
        object_keys(optimizer, set(), set(STEPS + PARAMETERS) | {"scheduler_epoch", "learning_rates"}, f"{where}.optimizer")
        for key, values in optimizer.items():
            if key == "scheduler_epoch":
                _integer(values, f"{where}.optimizer.scheduler_epoch")
                continue
            _list(values, f"{where}.optimizer.{key}")
            for index, value in enumerate(values):
                location = f"{where}.optimizer.{key}[{index}]"
                if key in STEPS:
                    _integer(value, location)
                elif key == "learning_rates":
                    number(value, location, nonnegative=True)
                else:
                    nonempty(value, location)


def _restore(receipt, roles, step):
    for name in ARMS:
        arm = receipt.get(name, {})
        if "checkpoint_id" not in arm or "step" not in arm:
            return MISSING, f"Collect the {name} checkpoint identity and update step."
        if arm["checkpoint_id"] != receipt["checkpoint_id"] or arm["step"] != step + 1:
            return FAILED, f"The {name} checkpoint identity or update step differs from the plan."
    restore = receipt["resumed"].get("restore")
    if restore is None:
        return MISSING, "Collect the resumed dataloader and per-rank restore state."
    if not restore["dataloader"]:
        return FAILED, "The resumed dataloader state was not restored."
    for role in roles:
        for rank in RANKS:
            state = restore["ranks"].get(role, {}).get(rank)
            if state is None:
                return MISSING, f"Collect resumed {role} rank {rank} restore state."
            if not all(state[key] for key in ("model", "optimizer", "rng")) or state["scheduler_step"] != step:
                return FAILED, f"Resumed {role} rank {rank} restore state differs from checkpoint step {step}."
    return None


def _rollout(receipt, step):
    for name in ARMS:
        inputs = receipt[name].get("input")
        if inputs is None:
            return MISSING, f"Collect the {name} input cohort."
        counts = Counter(row["group"] for row in inputs.values())
        if len(counts) > GROUPS or any(count > SAMPLES_PER_GROUP for count in counts.values()):
            return FAILED, f"The {name} input exceeds {GROUPS} groups of {SAMPLES_PER_GROUP} samples."
        if any(row["policy"] != step for row in inputs.values()):
            return FAILED, f"The {name} input policy differs from checkpoint step {step}."
        if len(inputs) < GROUPS * SAMPLES_PER_GROUP:
            return MISSING, f"Collect the remaining {name} input samples."
    if receipt["continuous"]["input"] != receipt["resumed"]["input"]:
        return FAILED, "The continuous and resumed input IDs, groups, policy, trajectories, masks or rewards differ."
    return None


def _dispatch(receipt, roles):
    for name in ARMS:
        arm = receipt[name]
        for role, aliases in roles.items():
            rows = arm.get("dispatch", {}).get(role, {})
            if rows.keys() - arm["input"].keys():
                return FAILED, f"The {name} {role} dispatch contains a foreign sample ID."
            for sample_id, row in rows.items():
                source = arm["input"][sample_id]
                if any(row[key] != source[key] for key in ("trajectory", "mask", "reward")):
                    return FAILED, f"The {name} {role} dispatch trajectory, mask or reward differs from input."
            if arm["input"].keys() - rows.keys():
                return MISSING, f"Collect remaining {name} {role} dispatch rows."
            if any(set(aliases) - row["fields"].keys() for row in rows.values()):
                return MISSING, f"Collect required {name} {role} dispatch fields."
    for role in roles:
        continuous = receipt["continuous"]["dispatch"][role]
        resumed = receipt["resumed"]["dispatch"][role]
        if any(row["active_tokens"] != resumed[sample_id]["active_tokens"]
               for sample_id, row in continuous.items()):
            return FAILED, f"The continuous and resumed {role} dispatch token counts differ."
    return None


def _worker(receipt, roles, summary):
    for role, aliases in roles.items():
        cohort = {}
        for name in ARMS:
            dispatch = receipt[name]["dispatch"][role]
            ranks = receipt[name].get("worker", {}).get(role, {})
            cohort[name] = {}
            totals = {}
            consumed = set()
            for rank in RANKS:
                where = f"{name} {role} rank {rank}"
                record = ranks.get(rank, {})
                if not {"rows", "local_tokens"} <= record.keys() or not record.get("denominators"):
                    return MISSING, f"Collect {where} worker loss observations."
                rank_ids = set()
                for row in record["rows"]:
                    sample_id = row["id"]
                    if sample_id in rank_ids or sample_id in consumed:
                        return FAILED, f"Duplicate worker sample ID observed at {where}."
                    if sample_id not in dispatch:
                        return FAILED, f"The {where} worker consumed a sample outside dispatch."
                    if row["loss_mask"] != row["mask"]:
                        return FAILED, f"The {where} loss mask differs from the response mask."
                    if set(aliases) - row["fields"].keys():
                        return MISSING, f"Collect required {where} worker loss fields."
                    if _signature(row, aliases) != _signature(dispatch[sample_id], aliases):
                        return FAILED, f"The {where} worker input differs from dispatch for its sample ID."
                    rank_ids.add(sample_id)
                if len(rank_ids) > ROWS_PER_RANK:
                    return FAILED, f"The {where} worker exceeded the planned rank-local row count."
                if len(rank_ids) < ROWS_PER_RANK:
                    return MISSING, f"Collect the remaining {where} worker rows."
                cohort[name][rank] = rank_ids
                consumed.update(rank_ids)
                totals[rank] = sum(row["active_tokens"] for row in record["rows"])
            global_tokens = sum(totals.values())
            for rank in RANKS:
                where = f"{name} {role} rank {rank}"
                record = ranks[rank]
                if record["local_tokens"] != totals[rank]:
                    return FAILED, f"The {where} local token count differs from its worker rows."
                if any(value != global_tokens for value in record["denominators"]):
                    return FAILED, f"The {where} loss denominator differs from the total active tokens across ranks."
        for rank in RANKS:
            if cohort["continuous"][rank] != cohort["resumed"][rank]:
                return FAILED, f"The continuous and resumed {role} rank {rank} worker trajectories, masks or token counts differ."
        summary["active_tokens"][role] = global_tokens
        summary["rank_active_tokens"][role] = totals
    return None


def _optimizer(receipt, roles, step):
    for role in roles:
        for rank in RANKS:
            before = {}
            learning_rates = {}
            for name in ARMS:
                where = f"{name} {role} rank {rank}"
                optimizer = receipt[name]["worker"][role][rank].get("optimizer", {})
                if any(not optimizer.get(key) for key in STEPS + PARAMETERS):
                    return MISSING, f"Collect sampled {where} optimizer observations."
                if "scheduler_epoch" not in optimizer or not optimizer.get("learning_rates"):
                    return MISSING, f"Collect the {where} scheduler and learning rates."
                if optimizer["scheduler_epoch"] != step:
                    return FAILED, f"The {where} scheduler epoch differs from checkpoint step {step}."
                if len({len(optimizer[key]) for key in STEPS + PARAMETERS}) != 1:
                    return FAILED, f"The {where} sampled optimizer observations do not pair."
                if (any(value != step for value in optimizer["steps_before"])
                        or any(value != step + 1 for value in optimizer["steps_after"])):
                    return FAILED, f"The {where} optimizer counters do not advance from {step} to {step + 1}."
                if optimizer["parameters_before"] == optimizer["parameters_after"]:
                    return FAILED, f"The {where} sampled parameters did not change."
                before[name] = optimizer["parameters_before"]
                learning_rates[name] = optimizer["learning_rates"]
            if before["continuous"] != before["resumed"]:
                return FAILED, f"The continuous and resumed {role} rank {rank} pre-update parameter aliases differ."
            if learning_rates["continuous"] != learning_rates["resumed"]:
                return FAILED, f"The continuous and resumed {role} rank {rank} learning rates differ."
    return None


def _commit(receipt, roles, global_tokens):
    for name in ARMS:
        arm = receipt[name]
        usage = arm.get("commit", {})
        if usage.keys() - arm["input"].keys():
            return FAILED, f"The {name} commit contains a foreign sample ID."
        if arm["input"].keys() - usage.keys():
            return MISSING, f"Collect remaining {name} committed mask ranges."
        counts = {sample_id: _usage_tokens(row, f"{name}.commit.{sample_id}")
                  for sample_id, row in usage.items()}
        total = sum(counts.values())
        for role in roles:
            if total != global_tokens[role]:
                return FAILED, f"The {name} {role} committed active tokens differ from the audited worker total."
            for sample_id, row in usage.items():
                dispatched = arm["dispatch"][role][sample_id]
                if row["mask"] != dispatched["mask"] or counts[sample_id] != dispatched["active_tokens"]:
                    return FAILED, f"The {name} {role} committed mask or active-token count differs from dispatch."
    return None


def audit(receipt):
    """Return (first boundary stage, kind, detail, observed summary)."""
    roles = _shape(receipt)
    step = receipt["checkpoint_step"]
    summary = {"algorithm": receipt["algorithm"], "checkpoint_step": step, "step": step + 1,
               "roles": list(roles), "trajectories": GROUPS * SAMPLES_PER_GROUP,
               "active_tokens": {}, "rank_active_tokens": {}}
    checks = (
        ("restore", _restore, (receipt, roles, step)),
        ("rollout", _rollout, (receipt, step)),
        ("dispatch", _dispatch, (receipt, roles)),
        ("worker_loss", _worker, (receipt, roles, summary)),
        ("optimizer", _optimizer, (receipt, roles, step)),
        ("commit", _commit, (receipt, roles, summary["active_tokens"])),
    )
    for stage, check, arguments in checks:
        issue = check(*arguments)
        if issue is not None:
            kind, detail = issue
            return stage, kind, detail, summary
    return None, None, "The matched continuous and resumed updates passed all captured lifecycle checks.", summary
