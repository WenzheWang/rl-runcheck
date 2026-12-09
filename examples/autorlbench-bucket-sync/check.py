# SPDX-License-Identifier: Apache-2.0
"""Recompute the AutoRLBench dropped-bucket comparison without CUDA."""

import argparse
import json
import re
from pathlib import Path

from rl_fault_proxy.contracts import ContractError, canonical_hash, load_json, nonempty, object_keys


DEFECTIVE = "06386ae7c04a67295d96548cf11045532c15d6c2b5e1205f44c7b6037e20e290"
REPAIRED = "be71c1e0accd41b1ea54d38409c8ae92e91eef0fa70998f286a79d6db7cedeb3"
NAMES = ("first.weight", "last.weight")
SHA256 = re.compile(r"[0-9a-f]{64}")


def require(condition, detail):
    if not condition:
        raise ContractError(detail)


def checksum_map(row, names, where):
    object_keys(row, set(names), set(), where)
    for name in names:
        digest = row[name]
        require(isinstance(digest, str) and SHA256.fullmatch(digest), f"{where}.{name}: invalid digest")


def observe(row, case, expected_source):
    object_keys(row, {"case", "receiver_sha256", "before", "actor", "acknowledged", "applied", "active"},
                set(), case)
    require(row["case"] == case and row["receiver_sha256"] == expected_source,
            f"{case}: unexpected arm or receiver source")
    for field in ("before", "actor", "active"):
        checksum_map(row[field], NAMES, f"{case}.{field}")
    buckets = row["acknowledged"]
    require(isinstance(buckets, list) and len(buckets) == len(NAMES), f"{case}: expected two acknowledged buckets")
    sent = {}
    for name, bucket in zip(NAMES, buckets, strict=True):
        checksum_map(bucket, (name,), f"{case}.acknowledged")
        sent[name] = bucket[name]
    require(row["actor"] == sent, f"{case}: actor and acknowledged wire bytes differ")
    require(all(row["before"][name] != sent[name] for name in NAMES), f"{case}: no effective update")
    missed = [name for name in NAMES if row["active"][name] != sent[name]]
    if case == "fault":
        require(missed == [NAMES[0]] and row["active"][NAMES[0]] == row["before"][NAMES[0]],
                "fault: expected only the first worker parameter to retain its old bytes")
        require(row["applied"] == [[NAMES[1]]], "fault: unexpected receiver callback coverage")
    else:
        require(not missed and row["applied"] == [[name] for name in NAMES],
                f"{case}: both receiver callbacks and active weights must match the wire")
    return {"case": case, "first_boundary": "worker" if missed else None,
            "unloaded_parameters": missed, "acknowledged_buckets": len(buckets),
            "applied_buckets": len(row["applied"])}


def check(receipt):
    object_keys(receipt, {"schema", "runtime", "sender_sha256", "records"}, set(), "receipt")
    require(receipt["schema"] == "autorlbench-cuda-ipc-buckets/v1"
            and receipt["sender_sha256"] == DEFECTIVE, "invalid receipt schema or sender source")
    runtime = receipt["runtime"]
    object_keys(runtime, {"device", "capability", "torch", "cuda", "zmq"}, set(), "runtime")
    for field in ("device", "torch", "cuda", "zmq"):
        nonempty(runtime[field], f"runtime.{field}")
    capability = runtime["capability"]
    require(isinstance(capability, list) and len(capability) == 2
            and all(type(part) is int and part >= 0 for part in capability), "invalid CUDA capability")
    records = receipt["records"]
    require(isinstance(records, list) and len(records) == 3, "expected three matched arms")
    scopes = (("healthy", REPAIRED), ("fault", DEFECTIVE), ("repaired", REPAIRED))
    arms = [observe(row, *scope) for row, scope in zip(records, scopes, strict=True)]
    reference = records[0]
    for row in records[1:]:
        require(all(row[field] == reference[field] for field in ("actor", "before", "acknowledged")),
                "initial worker or publication payload differs across arms")
    return {"status": "verified", "scope": "two BF16 buckets, CUDA IPC, worker load callback",
            "arms": arms, "receipt_sha256": canonical_hash(receipt)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        result = check(load_json(args.receipt))
    except (ContractError, OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
