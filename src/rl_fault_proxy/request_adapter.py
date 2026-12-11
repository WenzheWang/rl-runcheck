"""Check registration, scheduled artifacts, and worker-side LoRA routing."""

import re

from .contracts import ContractError, nonempty, object_keys


_IDENTITY = {"run_id", "update_id", "request_id", "worker_rank"}
_SOURCE = "vllm_v2_punica_gpu_slots"
_STAGES = ("adapter_registration", "request_adapter", "worker_adapter")
_V2_STAGES = ("adapter_registration", "request_adapter", "request_artifact",
              "worker_adapter", "worker_adapter_weights")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _digest(value, where):
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ContractError(f"{where}: expected lowercase SHA-256 digest")


def _v2_fields(receipt):
    binding = receipt["adapter_binding"]
    object_keys(binding, {"version", "artifact_sha256", "weights_sha256", "scope"},
                set(), "adapter_binding")
    for field in ("version", "scope"):
        nonempty(binding[field], f"adapter_binding.{field}")
    for field in ("artifact_sha256", "weights_sha256"):
        _digest(binding[field], f"adapter_binding.{field}")
    artifact = _observation(receipt, "request_artifact", {"sha256"})
    if artifact is not None:
        _digest(artifact["sha256"], "request_artifact.sha256")
    weights = _observation(receipt, "execution_weights", {"slot", "scope", "sha256"})
    if weights is not None:
        if type(weights["slot"]) is not int or weights["slot"] < 0:
            raise ContractError("execution_weights.slot: expected nonnegative integer")
        nonempty(weights["scope"], "execution_weights.scope")
        _digest(weights["sha256"], "execution_weights.sha256")
    return binding, artifact, weights


def _adapter_id(value, where):
    if value is not None and (type(value) is not int or value <= 0):
        raise ContractError(f"{where}: adapter ID must be a positive integer or null for base")
    return value


def _observation(receipt, name, fields):
    if name not in receipt:
        return None
    row = receipt[name]
    object_keys(row, _IDENTITY | fields, set(), name)
    if any(type(row[key]) is not type(receipt[key]) or row[key] != receipt[key] for key in _IDENTITY):
        raise ContractError(f"{name}: observation belongs to a different run, update, request, or rank")
    return row


def audit(receipt):
    schema = receipt.get("schema") if isinstance(receipt, dict) else None
    if schema not in ("rollout-request-adapter/v1", "rollout-request-adapter/v2"):
        raise ContractError("unsupported request adapter receipt schema")
    v2 = schema == "rollout-request-adapter/v2"
    object_keys(receipt, _IDENTITY | {"schema", "expected_adapter_id", "prefill_token_count"} |
                ({"adapter_binding"} if v2 else set()),
                ({"registration", "request", "execution", "request_artifact", "execution_weights"}
                 if v2 else {"registration", "request", "execution"}), "request adapter receipt")
    for key in ("run_id", "request_id", "update_id"):
        nonempty(receipt[key], f"receipt.{key}")
    if type(receipt["worker_rank"]) is not int or receipt["worker_rank"] < 0:
        raise ContractError("worker_rank must be a nonnegative integer")
    count = receipt["prefill_token_count"]
    if type(count) is not int or count <= 0:
        raise ContractError("prefill_token_count must be a positive integer")
    expected = _adapter_id(receipt["expected_adapter_id"], "expected_adapter_id")
    if v2 and expected is None:
        raise ContractError("expected_adapter_id: v2 requires a positive adapter ID")
    binding, artifact, weights = _v2_fields(receipt) if v2 else (None, None, None)
    registration = _observation(receipt, "registration", {"adapter_ids"})
    request = _observation(receipt, "request", {"adapter_id"})
    execution = _observation(receipt, "execution", {"source", "positions", "slot_indices", "slot_adapter_ids"})
    statuses = dict.fromkeys(_V2_STAGES if v2 else _STAGES, "missing_evidence")
    executed = None

    if registration is not None:
        registered = registration["adapter_ids"]
        if (not isinstance(registered, list)
                or any(_adapter_id(item, "registration.adapter_ids") is None for item in registered)
                or len(set(registered)) != len(registered)):
            raise ContractError("registration.adapter_ids: expected distinct positive IDs")
        statuses["adapter_registration"] = "verified" if expected is None or expected in registered else "failed_check"
    if request is not None:
        selected = _adapter_id(request["adapter_id"], "request.adapter_id")
        statuses["request_adapter"] = "verified" if selected == expected else "failed_check"
    if artifact is not None:
        statuses["request_artifact"] = ("verified" if artifact["sha256"] == binding["artifact_sha256"]
                                        else "failed_check")
    if execution is not None:
        if execution["source"] != _SOURCE:
            raise ContractError("execution.source: expected a supported worker-side slot observation")
        positions, slots, layout = (execution[key] for key in ("positions", "slot_indices", "slot_adapter_ids"))
        if (not isinstance(positions, list) or len(positions) != count
                or any(type(value) is not int or value != i for i, value in enumerate(positions))):
            raise ContractError("execution.positions: expected the complete initial prefill")
        if not isinstance(layout, list) or not layout:
            raise ContractError("execution.slot_adapter_ids: missing worker slot layout")
        ids = [_adapter_id(item, "execution.slot_adapter_ids") for item in layout if item is not None]
        if len(set(ids)) != len(ids):
            raise ContractError("execution.slot_adapter_ids: duplicate occupied adapter ID")
        if (not isinstance(slots, list) or len(slots) != count
                or any(type(slot) is not int or slot < -1 or slot >= len(layout)
                       or (slot >= 0 and layout[slot] is None) for slot in slots)):
            raise ContractError("execution.slot_indices: each token must reference base or an occupied slot")
        executed = [None if slot == -1 else layout[slot] for slot in slots]
        statuses["worker_adapter"] = ("verified" if all(item == expected for item in executed)
                                      else "failed_check")
    if weights is not None:
        # A weight hash only speaks for the captured active slot. Every prefill
        # token must have used that slot before the byte comparison is meaningful.
        if (execution is None or executed is None or
                statuses["worker_adapter"] != "verified"):
            statuses["worker_adapter_weights"] = "missing_evidence"
        elif (weights["scope"] != binding["scope"] or
              any(slot != weights["slot"] for slot in execution["slot_indices"]) or
              weights["slot"] >= len(execution["slot_adapter_ids"]) or
              execution["slot_adapter_ids"][weights["slot"]] != expected or
              weights["sha256"] != binding["weights_sha256"]):
            statuses["worker_adapter_weights"] = "failed_check"
        else:
            statuses["worker_adapter_weights"] = "verified"
    return statuses, executed
