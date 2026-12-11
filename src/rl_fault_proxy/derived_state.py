"""Compare one active component against a cold load of the same update."""

import re

from .contracts import ContractError, nonempty, object_keys


_STAGES = (
    ("worker", "source_weight_sha256"),
    ("derived_state", "derived_weight_sha256"),
    ("fixed_input_output", "output_sha256"),
)
_DIGEST_FIELDS = {field for _, field in _STAGES}
_SCOPE_DIGESTS = ("runtime_sha256", "layout_sha256", "input_sha256")
_SCOPE_FIELDS = {"run_id", "component", "rank", "update", *_SCOPE_DIGESTS}


def _check_digest(value, where):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ContractError(f"{where}: expected lowercase SHA-256")


def _check_scope(scope, where):
    object_keys(scope, _SCOPE_FIELDS, set(), where)
    for field in ("run_id", "component"):
        nonempty(scope[field], f"{where}.{field}")
    for field in ("rank", "update"):
        if type(scope[field]) is not int or scope[field] < 0:
            raise ContractError(f"{where}.{field}: expected a nonnegative integer")
    for field in _SCOPE_DIGESTS:
        _check_digest(scope[field], f"{where}.{field}")


def _read_observation(receipt, name, target, seen):
    if name not in receipt:
        return {}
    row = receipt[name]
    object_keys(row, {"scope", "origin", "digests"}, set(), name)
    scope = row["scope"]
    _check_scope(scope, f"{name}.scope")
    if name == "previous":
        same_context = all(scope[field] == target[field] for field in _SCOPE_FIELDS - {"update"})
        if not same_context or scope["update"] >= target["update"]:
            raise ContractError("previous: expected an earlier update of the same scoped component")
    elif scope != target:
        raise ContractError(f"{name}: foreign update, rank, component, runtime, layout, or input")
    origin = row["origin"]
    object_keys(origin, {"capture_sha256", "observation"}, set(), f"{name}.origin")
    _check_digest(origin["capture_sha256"], f"{name}.origin.capture_sha256")
    nonempty(origin["observation"], f"{name}.origin.observation")
    observation_id = (origin["capture_sha256"], origin["observation"])
    if observation_id in seen:
        raise ContractError(f"{name}: observation reused across comparison roles")
    seen.add(observation_id)
    digests = row["digests"]
    object_keys(digests, set(), _DIGEST_FIELDS, f"{name}.digests")
    for field, value in digests.items():
        _check_digest(value, f"{name}.digests.{field}")
    return digests


def audit(receipt):
    """Return the first mismatch or evidence gap in execution order."""
    object_keys(receipt, {"schema", "target"}, {"cold_reference", "active", "previous"}, "derived state")
    if receipt["schema"] != "derived-state-receipt/v1":
        raise ContractError("unsupported derived state receipt schema")
    target = receipt["target"]
    _check_scope(target, "target")
    seen = set()
    reference = _read_observation(receipt, "cold_reference", target, seen)
    active = _read_observation(receipt, "active", target, seen)
    previous = _read_observation(receipt, "previous", target, seen)
    checks = []
    for stage, field in _STAGES:
        if field not in reference or field not in active:
            return checks, stage, "missing_evidence"
        if reference[field] != active[field]:
            if stage == "derived_state" and previous.get(field) == active[field]:
                return checks, stage, "matches_previous_derived"
            return checks, stage, "digest_mismatch"
        checks.append(stage)
    return checks, None, None
