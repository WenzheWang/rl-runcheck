"""Join a frozen GRPO publisher roster to the actual TP worker readbacks."""

from __future__ import annotations

import os
from pathlib import Path

from .contracts import ContractError, canonical_hash
from .native_update import _binding, _sha
from .publication_roster import SCHEMA, audit


def local_incarnation():
    """Return an opaque Linux worker identity, or None when it is unavailable."""
    try:
        proc = Path("/proc/self")
        fields = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
        start_tick = int(fields[19])
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        namespace = os.readlink(proc / "ns/pid")
    except (OSError, IndexError, ValueError):
        return None
    if not boot_id or not namespace or start_tick <= 0:
        return None
    return canonical_hash([boot_id, namespace, os.getpid(), start_tick])


def freeze_publisher_roster(job_id, binding, expected_weights, inventory):
    """Declare the expected identities from a separate pre-readback RPC."""
    _binding(binding, "worker roster binding")
    for digest in expected_weights.values():
        _sha(digest, "publisher weight digest")
    workers = {}
    for row in inventory:
        rank = row["rank"]
        if type(rank) is not int or rank not in expected_weights or rank in workers:
            raise ContractError("publisher inventory contains a foreign or repeated TP rank")
        workers[rank] = row["incarnation"]
    return {
        "binding": dict(binding),
        "scope": {
            "run": str(job_id),
            "attempt": binding["attempt"],
            # Roster v1 counts publications from one, while native updates start at zero.
            "update": binding["update"] + 1,
            "publication": f"{job_id}:{binding['update']}",
        },
        "ranks": [
            {"replica": 0, "tp_rank": rank, "worker": workers.get(rank), "sha256": digest}
            for rank, digest in sorted(expected_weights.items())
        ],
    }


def audit_worker_readbacks(snapshot, rows):
    """Return an advisory verdict without changing the native request gate."""
    scope = snapshot["scope"]
    expected = {entry["tp_rank"]: entry["sha256"] for entry in snapshot["ranks"]}
    roster = [entry for entry in snapshot["ranks"] if entry["worker"] is not None]
    missing_publisher = [
        entry["tp_rank"] for entry in snapshot["ranks"] if entry["worker"] is None
    ]
    unknown_publishers = set(missing_publisher)
    readbacks = []
    conflicts_without_identity = {"stale": set(), "unexpected": set()}
    for row in rows:
        if row is None:
            continue
        if row.get("runcheck_binding") != snapshot["binding"]:
            raise ContractError("worker generation readback belongs to a different native attempt")
        identity = row.get("worker_incarnation")
        rank = row["tp_rank"]
        if type(rank) is not int or rank < 0:
            raise ContractError("worker generation readback has an invalid TP rank")
        digest = row["digest"]
        _sha(digest, "worker generation readback digest")
        if identity is None or rank in unknown_publishers:
            if rank not in expected:
                conflicts_without_identity["unexpected"].add(rank)
            elif digest != expected[rank]:
                conflicts_without_identity["stale"].add(rank)
            continue
        readbacks.append({
            "replica": 0,
            "tp_rank": rank,
            "worker": identity,
            "sha256": digest,
            "scope": scope,
        })

    report = audit({
        "schema": SCHEMA, "scope": scope, "roster": roster, "readbacks": readbacks,
    }) if roster else None
    verdict = report["verdict"] if report else "missing_evidence"
    if any(conflicts_without_identity.values()):
        verdict = "failed_check"
    elif verdict == "verified" and missing_publisher:
        verdict = "missing_evidence"
    return {
        "binding": snapshot["binding"],
        "scope": scope,
        "roster_audit": report,
        "missing_publisher_ranks": missing_publisher,
        "conflicts_without_worker_identity": {
            key: sorted(ranks) for key, ranks in conflicts_without_identity.items()
        },
        "verdict": verdict,
        "authorizes_promotion": False,
    }
