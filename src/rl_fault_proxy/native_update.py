"""Replay a scoped publication, native readback, request trace and trainer loss."""

from __future__ import annotations

import re

from .contracts import ContractError, nonempty, object_keys


_BINDING = {"candidate_id", "change_digest", "attempt", "update"}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SCOPE = {"model", "precision", "device", "vllm", "rl_insight", "transport", "parameter"}
_RANK = re.compile(r"0|[1-9][0-9]*")
_SECTIONS = {
    "transfer": {"digests"},
    "worker": {"readbacks"},
    "request": {"id", "decision", "policy", "trajectory", "generated", "delivered"},
    "trace": {"request", "trace", "span"},
    "loss": {"request", "trajectory", "matches"},
}


def _sha(value, where):
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ContractError(f"{where}: expected a SHA-256-sized identifier")


def _integer(value, where, minimum=0):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{where}: expected integer >= {minimum}")


def _binding(value, where):
    object_keys(value, _BINDING, set(), where)
    for field in ("candidate_id", "change_digest", "attempt"):
        _sha(value[field], f"{where}.{field}")
    _integer(value["update"], f"{where}.update")


def _ranks(value, where):
    if not isinstance(value, dict) or any(not _RANK.fullmatch(rank) for rank in value):
        raise ContractError(f"{where}: expected a map indexed by TP rank")


def audit(spec, receipt, case):
    """Check one attempt against the caller's independently selected specification."""
    object_keys(spec, {"schema", "scope", "cases"}, set(), "spec")
    object_keys(receipt, {"schema", "binding", *_SECTIONS}, set(), "receipt")
    if spec["schema"] != "native-update-spec/v1" or receipt["schema"] != "native-update-receipt/v1":
        raise ContractError("unsupported native update evidence version")
    object_keys(spec["scope"], _SCOPE, set(), "spec.scope")
    for field, value in spec["scope"].items():
        nonempty(value, f"spec.scope.{field}")
    if not isinstance(spec["cases"], dict) or case not in spec["cases"]:
        raise ContractError(f"spec.cases: unknown case {case!r}")
    plan = spec["cases"][case]
    object_keys(plan, {"binding", "published", "request", "policy"}, set(), "case spec")
    _binding(plan["binding"], "case spec.binding")
    _ranks(plan["published"], "case spec.published")
    if not plan["published"]:
        raise ContractError("case spec.published: expected at least one TP rank")
    for digest in plan["published"].values():
        _sha(digest, "case spec.published digest")
    _sha(plan["request"], "case spec.request")
    nonempty(plan["policy"], "case spec.policy")

    _binding(receipt["binding"], "receipt.binding")
    bindings = {"receipt": receipt["binding"]}
    for name, fields in _SECTIONS.items():
        row = receipt[name]
        if row is not None:
            object_keys(row, fields | {"binding"}, set(), name)
            _binding(row["binding"], f"{name}.binding")
            bindings[name] = row["binding"]
    conflicts = {name: sorted(k for k in _BINDING if binding[k] != plan["binding"][k])
                 for name, binding in bindings.items() if binding != plan["binding"]}
    if conflicts:
        return {"case": case, "binding": plan["binding"], "scope": spec["scope"],
                "first_boundary": "binding", "outcome": "scope_mismatch", "conflicts": conflicts}

    published = plan["published"]
    transfer = receipt["transfer"]
    worker = receipt["worker"]
    sent = transfer["digests"] if transfer is not None else {}
    active = worker["readbacks"] if worker is not None else {}
    _ranks(sent, "transfer.digests")
    _ranks(active, "worker.readbacks")
    for digest in sent.values():
        _sha(digest, "transfer digest")
    for record in active.values():
        object_keys(record, {"digest", "parameter_count"}, set(), "worker readback")
        _sha(record["digest"], "worker digest")
        _integer(record["parameter_count"], "worker parameter count", 1)
    requests, trace, loss = (receipt[k] for k in ("request", "trace", "loss"))
    if requests is not None:
        _sha(requests["id"], "request.id")
        if requests["decision"] not in ("released", "native_rejected"):
            raise ContractError("request.decision: unsupported native request state")
        for field in ("generated", "delivered"):
            _integer(requests[field], f"request.{field}")
        if requests["policy"] is not None:
            nonempty(requests["policy"], "request.policy")
        if requests["trajectory"] is not None:
            _sha(requests["trajectory"], "request.trajectory")
    if trace is not None:
        for field in ("request", "trace", "span"):
            _sha(trace[field], f"trace.{field}")
    if loss is not None:
        _sha(loss["request"], "loss.request")
        if loss["trajectory"] is not None:
            _sha(loss["trajectory"], "loss.trajectory")
        _integer(loss["matches"], "loss.matches")

    missing_transfer = sorted(published.keys() - sent.keys(), key=int)
    bad_transfer = sorted((sent.keys() - published.keys()) |
                          {rank for rank in published.keys() & sent.keys() if published[rank] != sent[rank]}, key=int)
    missing_worker = sorted(published.keys() - active.keys(), key=int)
    bad_worker = sorted((active.keys() - published.keys()) |
                        {rank for rank in published.keys() & active.keys()
                         if published[rank] != active[rank]["digest"]}, key=int)
    rejected = requests is not None and requests["decision"] == "native_rejected"
    bad_request = requests is not None and (
        requests["id"] != plan["request"]
        or (rejected and not (bad_transfer or missing_transfer or bad_worker or missing_worker))
        or (rejected and (
            requests["policy"] is not None or requests["generated"] or requests["delivered"]
            or requests["trajectory"] is not None))
        or (not rejected and (
            bad_transfer or bad_worker or requests["policy"] != plan["policy"] or requests["generated"] == 0
            or requests["generated"] != requests["delivered"] or requests["trajectory"] is None))
    )
    bad_trace = trace is not None and (rejected or trace["request"] != plan["request"])
    bad_loss = loss is not None and (
        loss["request"] != plan["request"] or loss["matches"] > 1
        or (requests is not None and loss["matches"] != (0 if rejected else 1))
        or (requests is not None and loss["trajectory"] != requests["trajectory"])
    )
    gates = (
        ("transfer", bad_transfer, missing_transfer),
        ("worker", bad_worker, missing_worker),
        ("request", bad_request, requests is None),
        ("trace", bad_trace, trace is None and requests is not None and not rejected),
        ("loss", bad_loss, loss is None),
    )
    findings = [{"boundary": stage, "kind": kind}
                for stage, mismatch, missing in gates
                for kind, occurred in (("mismatch", mismatch), ("missing_evidence", missing)) if occurred]
    first = findings[0] if findings else {"boundary": None, "kind": "aligned"}
    # A confirmed violation still fails CI when an earlier boundary lacks evidence.
    outcome = "mismatch" if any(row["kind"] == "mismatch" for row in findings) else first["kind"]
    return {
        "case": case, "binding": plan["binding"], "scope": spec["scope"],
        "first_boundary": first["boundary"], "outcome": outcome, "findings": findings,
        "missing_transfer_ranks": missing_transfer, "mismatched_transfer_ranks": bad_transfer,
        "missing_worker_ranks": missing_worker, "mismatched_worker_ranks": bad_worker,
        "native_parameter_counts": {rank: record["parameter_count"] for rank, record in active.items()},
        "request": {k: requests[k] for k in ("decision", "policy", "generated", "delivered")}
        if requests is not None else None,
        "trace_joined": trace is not None and not bad_trace and requests is not None
        and trace["request"] == requests["id"],
        "actual_loss_matches": loss["matches"] if loss is not None else None,
    }
