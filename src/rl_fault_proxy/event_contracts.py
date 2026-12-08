"""Narrow synchronous online-RL event protocol, independent of training frameworks."""

from __future__ import annotations

import re

from .contracts import (ContractError, canonical_hash, nonempty, number, object_keys,
                        string_list, validate_manifest)

PROTOCOL = "rl-events/v1"
EXECUTION_FIELDS = {"protocol", "mode", "expected_train_ranks", "expected_rollout_workers",
                    "initial_policy_version", "initial_optimizer_step", "initial_state_id",
                    "algorithm_id", "reward_id", "sampling_id"}


def integer(value, where, minimum=0):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{where}: expected integer >= {minimum}")


def ranks(value, where):
    if not isinstance(value, list) or not value or len(value) > 4096:
        raise ContractError(f"{where}: expected 1..4096 rank IDs")
    for rank in value:
        integer(rank, where)
    if len(set(value)) != len(value):
        raise ContractError(f"{where}: duplicate ranks")


def validate_execution_contract(contract):
    object_keys(contract, EXECUTION_FIELDS, set(), "event_contract")
    if contract["protocol"] != PROTOCOL or contract["mode"] not in ("S", "L"):
        raise ContractError("unsupported planned event protocol or mode")
    ranks(contract["expected_train_ranks"], "expected_train_ranks")
    string_list(contract["expected_rollout_workers"], "expected_rollout_workers")
    if not 1 <= len(contract["expected_rollout_workers"]) <= 4096:
        raise ContractError("expected_rollout_workers: expected 1..4096 IDs")
    integer(contract["initial_optimizer_step"], "initial_optimizer_step")
    for key in ("initial_policy_version", "initial_state_id", "algorithm_id", "reward_id", "sampling_id"):
        nonempty(contract[key], key)
    return contract


def validate_header(header):
    object_keys(header, {"schema_version", "protocol", "objective", "run_id", "manifest_sha256", "origin", "mode",
                        "expected_train_ranks", "expected_rollout_workers", "initial_policy_version", "initial_optimizer_step",
                        "initial_state_id", "update_scope", "producer_revision", "algorithm_id", "reward_id", "sampling_id",
                        "mapping_valid"}, set(), "event header")
    if type(header["schema_version"]) is not int or header["schema_version"] != 1 or header["protocol"] != PROTOCOL:
        raise ContractError("unsupported event protocol")
    if header["objective"] != "online_rl":
        raise ContractError("only explicitly declared online_rl events are supported")
    if header["origin"] not in ("synthetic", "imported") or header["mode"] not in ("S", "L"):
        raise ContractError("event header requires explicit origin and S/L mode")
    if header["update_scope"] not in ("full_parameter", "adapter_only") or type(header["mapping_valid"]) is not bool:
        raise ContractError("invalid update scope or mapping declaration")
    for key in ("run_id", "initial_policy_version", "initial_state_id", "producer_revision", "algorithm_id", "reward_id", "sampling_id"):
        nonempty(header[key], key)
    if not isinstance(header["manifest_sha256"], str) or not re.fullmatch(r"[a-f0-9]{64}", header["manifest_sha256"]):
        raise ContractError("invalid event manifest SHA256")
    ranks(header["expected_train_ranks"], "expected_train_ranks")
    string_list(header["expected_rollout_workers"], "expected_rollout_workers")
    if not 1 <= len(header["expected_rollout_workers"]) <= 4096:
        raise ContractError("expected_rollout_workers: expected 1..4096 IDs")
    integer(header["initial_optimizer_step"], "initial_optimizer_step")
    return header


def make_header(manifest, *, mode, origin, expected_train_ranks, expected_rollout_workers,
                initial_policy_version, initial_optimizer_step, initial_state_id, producer_revision,
                algorithm_id, reward_id, sampling_id, mapping_valid):
    validate_manifest(manifest)
    if manifest["backend"] != "import":
        raise ContractError("event import requires backend=import")
    header = validate_header({"schema_version": 1, "protocol": PROTOCOL, "objective": "online_rl",
                           "run_id": manifest["run_id"], "manifest_sha256": canonical_hash(manifest),
                           "origin": origin, "mode": mode, "expected_train_ranks": list(expected_train_ranks),
                           "expected_rollout_workers": list(expected_rollout_workers),
                           "initial_policy_version": initial_policy_version, "initial_optimizer_step": initial_optimizer_step,
                           "initial_state_id": initial_state_id, "update_scope": manifest["proxy"]["update_scope"],
                           "producer_revision": producer_revision, "algorithm_id": algorithm_id,
                           "reward_id": reward_id, "sampling_id": sampling_id, "mapping_valid": mapping_valid})
    if "event_contract" not in manifest or canonical_hash({key: header[key] for key in EXECUTION_FIELDS}) != canonical_hash(manifest["event_contract"]):
        raise ContractError("event header differs from frozen event_contract")
    return header


def validate_record(record):
    object_keys(record, {"seq", "time_s", "kind", "payload"}, set(), "event")
    integer(record["seq"], "event.seq")
    number(record["time_s"], "event.time_s", nonnegative=True)
    kind, payload = record["kind"], record["payload"]
    if kind == "run_start":
        validate_header(payload)
        return record
    fields = {
        "rollout": ({"iteration", "rollout_id", "policy_version", "generated_tokens", "sample_count"}, set()),
        "reward": ({"iteration", "rollout_id", "reward_id", "reward_count", "mean_reward"}, set()),
        "optimizer_step": ({"iteration", "rollout_id", "rank", "applied", "from_policy_version", "to_policy_version",
                            "optimizer_step", "nonfinite_count", "measurements"}, set()),
        "weight_sync": ({"iteration", "policy_version", "acknowledged_rollout_workers"}, set()),
        "run_end": ({"status"}, {"reason"})}
    if not isinstance(kind, str) or kind not in fields:
        raise ContractError("unsupported event kind")
    object_keys(payload, *fields[kind], f"event.{kind}")
    if kind == "run_end":
        if payload["status"] not in ("completed", "failed", "interrupted"):
            raise ContractError("unsupported terminal event status")
        if "reason" in payload:
            nonempty(payload["reason"], "run_end.reason")
        return record
    integer(payload["iteration"], "iteration")
    if "rollout_id" in payload:
        nonempty(payload["rollout_id"], "rollout_id")
    if kind == "rollout":
        nonempty(payload["policy_version"], "policy_version")
        integer(payload["generated_tokens"], "generated_tokens", 1)
        integer(payload["sample_count"], "sample_count", 1)
    elif kind == "reward":
        nonempty(payload["reward_id"], "reward_id")
        integer(payload["reward_count"], "reward_count", 1)
        number(payload["mean_reward"], "mean_reward")
    elif kind == "optimizer_step":
        integer(payload["rank"], "rank")
        integer(payload["optimizer_step"], "optimizer_step")
        integer(payload["nonfinite_count"], "nonfinite_count")
        if type(payload["applied"]) is not bool:
            raise ContractError("optimizer_step.applied must be boolean")
        for key in ("from_policy_version", "to_policy_version"):
            nonempty(payload[key], key)
        object_keys(payload["measurements"], set(), set(payload["measurements"]) if isinstance(payload["measurements"], dict) else set(), "measurements")
        if len(payload["measurements"]) > 64:
            raise ContractError("at most 64 measurements per event")
        for name, value in payload["measurements"].items():
            if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
                raise ContractError("invalid measurement name")
            if name == "nonfinite_count":
                raise ContractError("nonfinite_count is reserved; use its dedicated optimizer field")
            if value is not None:
                number(value, f"measurements.{name}")
    else:
        nonempty(payload["policy_version"], "policy_version")
        string_list(payload["acknowledged_rollout_workers"], "acknowledged_rollout_workers")
    return record
