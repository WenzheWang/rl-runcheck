"""Audit a direct vLLM weight update using offline, rank-local evidence."""

from __future__ import annotations

import re

from .contracts import ContractError, canonical_hash, nonempty, object_keys, string_list


_RANK = re.compile(r"dp[0-9]+:pp[0-9]+:pcp[0-9]+:tp[0-9]+")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_IDENTITY = {"update_id", "policy_version", "worker_id", "sequence"}


def _identity(row, fields, where):
    object_keys(row, _IDENTITY | fields, set(), where)
    for field in _IDENTITY - {"sequence"}:
        nonempty(row[field], f"{where}.{field}")
    if type(row["sequence"]) is not int or row["sequence"] < 0:
        raise ContractError(f"{where}.sequence: expected nonnegative integer")


def _checksums(value, rank, where):
    if not isinstance(value, dict):
        raise ContractError(f"{where}: expected checksum map")
    for key, digest in value.items():
        prefix, _, parameter = key.rpartition(":") if isinstance(key, str) else ("", "", "")
        if prefix != rank or not parameter.strip():
            raise ContractError(f"{where}: expected a parameter under rank {rank}")
        if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
            raise ContractError(f"{where}: expected lowercase SHA-256 for {key}")
    return value


def validate_spec(spec, *, rank_only=False):
    """Validate a declared rank even when no rank evidence was captured."""
    object_keys(spec, {"schema_version", "worker_id", "update_id", "policy_version",
                       "rank", "parameters", "first_requests"}, set(), "spec")
    if type(spec["schema_version"]) is not int or spec["schema_version"] != 1:
        raise ContractError("expected schema_version 1")
    for field in _IDENTITY - {"sequence"}:
        nonempty(spec[field], f"spec.{field}")
    rank = spec["rank"]
    if not isinstance(rank, str) or not _RANK.fullmatch(rank):
        raise ContractError("spec.rank: expected one vLLM dp:pp:pcp:tp rank key")
    for key in ("parameters", "first_requests"):
        string_list(spec[key], f"spec.{key}")
        require_empty = key == "first_requests" and rank_only
        if require_empty and spec[key]:
            raise ContractError("spec.first_requests: expected empty list for engine-scoped requests")
        if not require_empty and not spec[key]:
            raise ContractError(f"spec.{key}: expected selected parameters or request IDs")
    if any(":" in name for name in spec["parameters"]):
        raise ContractError("spec.parameters: expected names without rank prefixes")
    return spec


def audit(spec, evidence, *, rank_only=False):
    """Check selected parameter bytes and the first completed request batch.

    The trusted collector supplies ordering and execution-side request versions.
    The checker does not create or infer policy versions from weight digests.
    """
    validate_spec(spec, rank_only=rank_only)
    object_keys(evidence, {"schema_version", "actor", "transfer", "worker", "requests"},
                set(), "evidence")
    if type(evidence["schema_version"]) is not int or evidence["schema_version"] != 1:
        raise ContractError("expected schema_version 1")
    rank = spec["rank"]

    actor, transfer, worker = (evidence[name] for name in ("actor", "transfer", "worker"))
    _identity(actor, {"checksums"}, "actor")
    _identity(transfer, {"checksums"}, "transfer")
    _identity(worker, {"response"}, "worker")
    object_keys(worker["response"], {"checksums"}, set(), "worker.response")
    keys = {f"{rank}:{parameter}" for parameter in spec["parameters"]}
    intended = _checksums(actor["checksums"], rank, "actor.checksums")
    sent = _checksums(transfer["checksums"], rank, "transfer.checksums")
    active = _checksums(worker["response"]["checksums"], rank, "worker.response.checksums")

    def bound(row):
        return all(row[field] == spec[field] for field in _IDENTITY - {"sequence"})

    boundaries = {
        "actor": {"bound": bound(actor), "missing": sorted(keys - intended.keys())},
        "transfer": {"bound": bound(transfer) and actor["sequence"] < transfer["sequence"],
                     "missing": sorted(keys - sent.keys()),
                     "mismatches": sorted(key for key in keys & intended.keys() & sent.keys()
                                          if intended[key] != sent[key])},
        "worker": {"bound": bound(worker) and transfer["sequence"] < worker["sequence"],
                   "missing": sorted(keys - active.keys()),
                   "mismatches": sorted(key for key in keys & sent.keys() & active.keys()
                                        if sent[key] != active[key])},
    }

    requests = evidence["requests"]
    if not isinstance(requests, list):
        raise ContractError("requests: expected list of worker execution observations")
    if rank_only and requests:
        raise ContractError("requests: expected empty list for engine-scoped requests")
    for row in requests:
        _identity(row, {"request_id"}, "request")
        nonempty(row["request_id"], "request.request_id")
    ids = [row["request_id"] for row in requests]
    string_list(ids, "requests.request_id")
    request_sequences = [row["sequence"] for row in requests]
    boundaries["requests"] = {
        "bound": set(ids) == set(spec["first_requests"]) and request_sequences == sorted(set(request_sequences))
        and all(worker["sequence"] < sequence for sequence in request_sequences),
        "wrong_policy_or_worker": [row["request_id"] for row in requests if not bound(row)],
    }
    first = next((stage for stage, row in boundaries.items()
                  if not row["bound"] or any(value for field, value in row.items() if field != "bound")), None)
    return {"status": "verified" if first is None else "unverified", "first_boundary": first,
            "boundaries": boundaries, "checked_parameters": len(keys),
            "additional_worker_parameters": len(active.keys() - keys),
            "observed_requests": len(ids), "spec_sha256": canonical_hash(spec),
            "evidence_sha256": canonical_hash(evidence)}
