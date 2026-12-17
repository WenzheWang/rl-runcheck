"""Audit complete rollout-publication readbacks against a declared worker roster.

This is a receipt auditor only.  It does not launch workers or infer hardware
topology.  Each declared slot binds a publisher-provided tensor digest to the
publication scope, worker identity, and TP coordinate.
"""

from __future__ import annotations

import re
from typing import Any

from .contracts import ContractError, object_keys


SCHEMA = "rollout-publication-roster/v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_COUNT_KEYS = ("missing", "duplicate", "unexpected", "foreign", "wrong_worker", "stale")


def _scope(value: Any, where: str) -> dict:
    object_keys(value, {"run", "attempt", "update", "publication"}, set(), where)
    for key in ("run", "attempt", "publication"):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ContractError(f"{where}.{key}: expected nonempty string")
    if type(value["update"]) is not int or value["update"] <= 0:
        raise ContractError(f"{where}.update: expected positive integer")
    return value


def _row(value: Any, where: str, *, readback: bool) -> dict:
    required = {"replica", "tp_rank", "worker", "sha256"}
    if readback:
        required.add("scope")
    object_keys(value, required, set(), where)
    for key in ("replica", "tp_rank"):
        if type(value[key]) is not int or value[key] < 0:
            raise ContractError(f"{where}.{key}: expected integer >= 0")
    if not isinstance(value["worker"], str) or not value["worker"].strip():
        raise ContractError(f"{where}.worker: expected nonempty string")
    if not isinstance(value["sha256"], str) or _SHA256.fullmatch(value["sha256"]) is None:
        raise ContractError(f"{where}.sha256: expected lowercase SHA-256 digest")
    if readback:
        _scope(value["scope"], f"{where}.scope")
    return value


def _mark(first: dict, code: str, slot: tuple[int, int]) -> None:
    previous = first.get(code)
    if previous is None or slot < (previous["replica"], previous["tp_rank"]):
        first[code] = {"replica": slot[0], "tp_rank": slot[1]}


def audit(receipt: Any) -> dict:
    """Return a deterministic, bounded publication-roster audit report.

    Structure errors raise :class:`ContractError`.  Well-formed receipts with
    incomplete or mismatched evidence return a blocking non-verified verdict.
    """
    object_keys(receipt, {"schema", "scope", "roster", "readbacks"}, set(), "receipt")
    if receipt["schema"] != SCHEMA:
        raise ContractError("unsupported publication roster schema")
    scope = _scope(receipt["scope"], "receipt.scope")
    if not isinstance(receipt["roster"], list) or not receipt["roster"]:
        raise ContractError("receipt.roster: expected nonempty list")
    if not isinstance(receipt["readbacks"], list):
        raise ContractError("receipt.readbacks: expected list")

    targets: dict[tuple[int, int], dict] = {}
    workers: set[str] = set()
    for index, item in enumerate(receipt["roster"]):
        row = _row(item, f"receipt.roster[{index}]", readback=False)
        slot = (row["replica"], row["tp_rank"])
        if slot in targets:
            raise ContractError(f"receipt.roster[{index}]: duplicate replica/tp_rank")
        if row["worker"] in workers:
            raise ContractError(f"receipt.roster[{index}]: duplicate worker identity")
        targets[slot] = row
        workers.add(row["worker"])

    counts = dict.fromkeys(_COUNT_KEYS, 0)
    first: dict[str, dict[str, int]] = {}
    seen: set[tuple[int, int]] = set()
    for index, item in enumerate(receipt["readbacks"]):
        row = _row(item, f"receipt.readbacks[{index}]", readback=True)
        slot = (row["replica"], row["tp_rank"])
        if row["scope"] != scope:
            counts["foreign"] += 1
            _mark(first, "foreign", slot)
            continue
        target = targets.get(slot)
        if target is None:
            counts["unexpected"] += 1
            _mark(first, "unexpected", slot)
            continue
        if slot in seen:
            counts["duplicate"] += 1
            _mark(first, "duplicate", slot)
            continue
        seen.add(slot)
        if row["worker"] != target["worker"]:
            counts["wrong_worker"] += 1
            _mark(first, "wrong_worker", slot)
        if row["sha256"] != target["sha256"]:
            counts["stale"] += 1
            _mark(first, "stale", slot)

    for slot in targets:
        if slot not in seen:
            counts["missing"] += 1
            _mark(first, "missing", slot)

    conflicting = any(counts[key] for key in _COUNT_KEYS if key != "missing")
    # A pure coverage gap is incomplete evidence.  Any conflicting or invalid
    # observation is a failed check, even if it also leaves slots missing.
    verdict = "failed_check" if conflicting else "missing_evidence" if counts["missing"] else "verified"
    return {
        "verdict": verdict,
        "counts": counts,
        "first": first,
        "expected_slots": len(targets),
        "observed_slots": len(receipt["readbacks"]),
    }
