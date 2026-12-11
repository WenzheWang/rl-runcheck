"""Validate and audit one captured in-flight rollout adapter token stream."""

from __future__ import annotations

import re

from .contracts import ContractError, nonempty, number, object_keys

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_REQUIRED = {"schema", "run_id", "request_id", "worker_rank", "adapter_id", "scope",
             "prompt_token_count", "initial_artifact_sha256", "expected_versions",
             "version_weights", "tokens"}
_TOKEN_REQUIRED = {"index", "run_id", "request_id", "worker_rank", "positions",
                   "slot_indices", "slot_adapter_ids", "scheduled_adapter_id",
                   "scheduled_artifact_sha256", "weight_slot", "token_id", "logprob"}
_STAGES = ("request_adapter", "request_artifact", "worker_adapter",
           "worker_adapter_weights", "token_coverage")


def _integer(value, where, minimum=0):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{where}: expected integer >= {minimum}")


def _digest(value, where):
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise ContractError(f"{where}: expected lowercase SHA-256 digest")


def _adapter_id(value, where):
    if type(value) is not int or value <= 0:
        raise ContractError(f"{where}: expected positive adapter ID")


def audit(receipt: dict) -> dict:
    """Return per-token checks after validating every present observation."""
    object_keys(receipt, _REQUIRED, set(), "adapter stream receipt")
    if receipt["schema"] != "rollout-adapter-stream/v1":
        raise ContractError("unsupported adapter stream receipt schema")
    for key in ("run_id", "request_id", "scope"):
        nonempty(receipt[key], key)
    _integer(receipt["worker_rank"], "worker_rank")
    _adapter_id(receipt["adapter_id"], "adapter_id")
    _integer(receipt["prompt_token_count"], "prompt_token_count", 1)
    _digest(receipt["initial_artifact_sha256"], "initial_artifact_sha256")
    versions = receipt["expected_versions"]
    weights = receipt["version_weights"]
    if not isinstance(weights, dict) or not weights:
        raise ContractError("version_weights: expected nonempty version digest map")
    for version, digest in weights.items():
        nonempty(version, "version_weights label")
        _digest(digest, f"version_weights.{version}")
    if len(set(weights.values())) != len(weights):
        raise ContractError("version_weights: GPU digests must identify unique versions")
    if not isinstance(versions, list) or len(versions) < 2:
        raise ContractError("expected_versions: expected at least two token versions")
    for i, version in enumerate(versions):
        if type(version) is not str or version not in weights:
            raise ContractError(f"expected_versions[{i}]: unknown version")
    tokens = receipt["tokens"]
    if not isinstance(tokens, list) or len(tokens) > len(versions):
        raise ContractError("tokens: expected an observed prefix of expected_versions")

    reverse = {digest: version for version, digest in weights.items()}
    results = []
    for i, row in enumerate(tokens):
        where = f"tokens[{i}]"
        object_keys(row, _TOKEN_REQUIRED, {"weights_sha256"}, where)
        _integer(row["index"], f"{where}.index")
        if row["index"] != i:
            raise ContractError(f"{where}.index: duplicate or gapped token index")
        for key in ("run_id", "request_id", "worker_rank"):
            if type(row[key]) is not type(receipt[key]) or row[key] != receipt[key]:
                raise ContractError(f"{where}.{key}: foreign stream observation")
        _adapter_id(row["scheduled_adapter_id"], f"{where}.scheduled_adapter_id")
        _digest(row["scheduled_artifact_sha256"], f"{where}.scheduled_artifact_sha256")
        if "weights_sha256" in row:
            _digest(row["weights_sha256"], f"{where}.weights_sha256")
        _integer(row["weight_slot"], f"{where}.weight_slot")
        _integer(row["token_id"], f"{where}.token_id")
        number(row["logprob"], f"{where}.logprob")
        positions = row["positions"]
        expected_count = receipt["prompt_token_count"] if i == 0 else 1
        first_position = 0 if i == 0 else receipt["prompt_token_count"] + i - 1
        if (not isinstance(positions, list) or len(positions) != expected_count or
                any(type(x) is not int or x != first_position + offset for offset, x in enumerate(positions))):
            raise ContractError(f"{where}.positions: invalid prefill/decode positions")
        layout = row["slot_adapter_ids"]
        slots = row["slot_indices"]
        if not isinstance(layout, list) or not layout:
            raise ContractError(f"{where}.slot_adapter_ids: expected nonempty slot layout")
        occupied = []
        for slot_id in layout:
            if slot_id is not None:
                _adapter_id(slot_id, f"{where}.slot_adapter_ids")
                occupied.append(slot_id)
        if len(occupied) != len(set(occupied)):
            raise ContractError(f"{where}.slot_adapter_ids: reused adapter binding")
        if (not isinstance(slots, list) or len(slots) != len(positions) or
                any(type(slot) is not int or slot < -1 or slot >= len(layout) or
                    (slot >= 0 and layout[slot] is None) for slot in slots)):
            raise ContractError(f"{where}.slot_indices: invalid or unoccupied slot")
        observed = [None if slot == -1 else layout[slot] for slot in slots]
        checks = {
            "request_adapter": "verified" if row["scheduled_adapter_id"] == receipt["adapter_id"] else "failed_check",
            "request_artifact": ("verified" if row["scheduled_artifact_sha256"] == receipt["initial_artifact_sha256"]
                                 else "failed_check"),
            "worker_adapter": "verified" if all(adapter == receipt["adapter_id"] for adapter in observed) else "failed_check",
        }
        readback = row.get("weights_sha256")
        weight_slot = row["weight_slot"]
        slot_bound = (weight_slot < len(layout) and layout[weight_slot] == receipt["adapter_id"]
                      and all(slot == weight_slot for slot in slots))
        if readback is None:
            checks["worker_adapter_weights"] = "missing_evidence"
        elif not slot_bound or readback != weights[versions[i]]:
            checks["worker_adapter_weights"] = "failed_check"
        else:
            checks["worker_adapter_weights"] = "verified"
        first = next(((stage, checks[stage]) for stage in _STAGES[:-1] if checks[stage] != "verified"), None)
        results.append({"index": i, "phase": "prefill" if i == 0 else "decode",
                        "expected_version": versions[i], "observed_version": reverse.get(readback) if slot_bound else None,
                        "weights_sha256": readback, "token_id": row["token_id"], "logprob": row["logprob"],
                        "check_status": first[1] if first else "verified",
                        "stage_checks": checks, "first_boundary": first[0] if first else None})
    for i in range(len(tokens), len(versions)):
        results.append({"index": i, "phase": "decode" if i else "prefill",
                        "expected_version": versions[i], "observed_version": None,
                        "weights_sha256": None, "token_id": None, "logprob": None, "check_status": "missing_evidence",
                        "stage_checks": {"token_coverage": "missing_evidence"},
                        "first_boundary": "token_coverage"})
    first_unverified = next((row for row in results if row["check_status"] != "verified"), None)
    return {"token_results": results, "checked_tokens": len(tokens),
            "expected_token_count": len(versions),
            "first_unverified_token": first_unverified["index"] if first_unverified else None,
            "boundary": ({"stage": first_unverified["first_boundary"],
                          "kind": first_unverified["check_status"]} if first_unverified else None)}
