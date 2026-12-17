"""Check rollout-coordinator recovery receipts.

The device archive and the native GRPO summary have separate contracts.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .contracts import ContractError, canonical_hash, object_keys
from .publication_roster import SCHEMA as ROSTER_SCHEMA, audit as audit_roster


SCHEMA = "rollout-coordinator-recovery/v1"
NATIVE_GRPO_SCHEMA = "rollout-coordinator-grpo-summary/v1"
_PROJECTIONS = ("before_crash", "after_stale_rejection", "after_fresh_readback")
_NATIVE_COUNTS = {
    "policy_before", "policy_after", "stale_ranks", "generated_tokens_while_held",
    "delivered_tokens_while_held", "first_reply_policy", "first_reply_tokens",
    "first_reply_actor_loss_matches",
}


def _nonempty(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{where}: expected nonempty string")
    return value


def _positive_integer(value: Any, where: str) -> int:
    if type(value) is not int or value <= 0:
        raise ContractError(f"{where}: expected positive integer")
    return value


def _topology(value: Any) -> dict:
    object_keys(value, {"device", "nodes", "replicas", "tp"}, set(), "receipt.topology")
    if value["device"] != "a800":
        raise ContractError("receipt.topology.device: expected a800")
    for key in ("nodes", "replicas", "tp"):
        _positive_integer(value[key], f"receipt.topology.{key}")
    if (value["nodes"], value["replicas"], value["tp"]) != (2, 2, 2):
        raise ContractError("receipt.topology: expected two nodes, two replicas, and TP=2")
    return value


def _packet(value: Any, roster: list, where: str) -> tuple[dict, dict]:
    object_keys(value, {"scope", "readbacks"}, set(), where)
    packet = {"schema": ROSTER_SCHEMA, "scope": value["scope"], "roster": roster,
              "readbacks": value["readbacks"]}
    report = audit_roster(packet)
    if report["verdict"] != "verified":
        raise ContractError(f"{where}: expected complete verified roster readbacks")
    return packet, report


def _scope_transition(prior: dict, recovered: dict) -> None:
    old, new = prior["scope"], recovered["scope"]
    if old["run"] != new["run"] or old["attempt"] != new["attempt"]:
        raise ContractError("recovered.scope: expected the same run and attempt as prior.scope")
    if new["update"] != old["update"] + 1:
        raise ContractError("recovered.scope.update: expected prior update + 1")
    if old["publication"] == new["publication"]:
        raise ContractError("recovered.scope.publication: expected a distinct publication")


def _commit(value: Any, recovered_scope: dict, roster: list) -> dict:
    object_keys(value, {"previous_instance", "reopened_instance", "previous_revision",
                        "reopened_revision", "reaped", "reopen_ms", "sequence", "manifest_sha256"},
                set(), "receipt.commit")
    _nonempty(value["previous_instance"], "receipt.commit.previous_instance")
    _nonempty(value["reopened_instance"], "receipt.commit.reopened_instance")
    if value["previous_instance"] == value["reopened_instance"]:
        raise ContractError("receipt.commit: expected a new reopened process instance")
    previous = _positive_integer(value["previous_revision"], "receipt.commit.previous_revision")
    reopened = _positive_integer(value["reopened_revision"], "receipt.commit.reopened_revision")
    if previous != reopened:
        raise ContractError("receipt.commit: reopened revision must equal the prior positive revision")
    _positive_integer(value["sequence"], "receipt.commit.sequence")
    if value["manifest_sha256"] != canonical_hash({"scope": recovered_scope, "roster": roster}):
        raise ContractError("receipt.commit.manifest_sha256: does not bind the recovered scope and roster")
    if type(value["reaped"]) is not bool or not value["reaped"]:
        raise ContractError("receipt.commit.reaped: expected true")
    elapsed = value["reopen_ms"]
    if (not isinstance(elapsed, (int, float)) or isinstance(elapsed, bool)
            or not math.isfinite(elapsed) or elapsed <= 0):
        raise ContractError("receipt.commit.reopen_ms: expected positive finite number")
    return value


def _projection_counts(value: Any, roster: list[dict]) -> dict[str, dict[tuple[int, int], int]]:
    object_keys(value, set(_PROJECTIONS), set(), "receipt.observed.device_projection_counts")
    expected = {(row["replica"], row["tp_rank"]): row["worker"] for row in roster}
    result = {}
    for key in _PROJECTIONS:
        counts = value[key]
        if not isinstance(counts, list) or len(counts) != len(expected):
            raise ContractError(f"receipt.observed.device_projection_counts.{key}: expected one count per declared slot")
        phase = {}
        for index, row in enumerate(counts):
            where = f"receipt.observed.device_projection_counts.{key}[{index}]"
            object_keys(row, {"replica", "tp_rank", "worker", "completed"}, set(), where)
            if type(row["replica"]) is not int or type(row["tp_rank"]) is not int:
                raise ContractError(f"{where}: expected integer replica and tp_rank")
            slot = (row["replica"], row["tp_rank"])
            if slot in phase:
                raise ContractError(f"{where}: duplicate declared slot")
            if slot not in expected:
                raise ContractError(f"{where}: unknown declared slot")
            if row["worker"] != expected[slot]:
                raise ContractError(f"{where}: worker does not match declared roster")
            if type(row["completed"]) is not int or row["completed"] < 0:
                raise ContractError(f"{where}.completed: expected nonnegative integer")
            phase[slot] = row["completed"]
        if set(phase) != set(expected):
            raise ContractError(f"receipt.observed.device_projection_counts.{key}: incomplete declared slot coverage")
        result[key] = phase
    if result["after_stale_rejection"] != result["before_crash"]:
        raise ContractError("stale rejection must not complete a device projection")
    if result["after_fresh_readback"] != {slot: count + 1 for slot, count in result["before_crash"].items()}:
        raise ContractError("fresh readback must complete exactly one device projection per slot")
    return result


def _verifications(value: Any, commit: dict) -> None:
    object_keys(value, {"stale", "fresh"}, set(), "receipt.observed.verifications")
    sequences = {}
    for phase in ("stale", "fresh"):
        row = value[phase]
        where = f"receipt.observed.verifications.{phase}"
        object_keys(row, {"instance", "revision", "sequence"}, set(), where)
        if row["instance"] != commit["reopened_instance"]:
            raise ContractError(f"{where}.instance: expected reopened coordinator instance")
        if type(row["revision"]) is not int or row["revision"] != commit["reopened_revision"]:
            raise ContractError(f"{where}.revision: expected reopened revision")
        sequences[phase] = _positive_integer(row["sequence"], f"{where}.sequence")
    # Command IDs restart with each coordinator process. The revision joins
    # the old freeze acknowledgement to the new process's verification pair.
    if sequences["stale"] >= sequences["fresh"]:
        raise ContractError("reopened coordinator must reject stale readbacks before fresh verification")


def audit(receipt: Any) -> dict:
    """Validate one complete, archived coordinator recovery sequence.

    Structural and semantic contradictions raise :class:`ContractError`; a
    successful return is therefore a complete worker-observed sequence.
    """
    object_keys(receipt, {"schema", "topology", "roster", "prior", "recovered", "commit", "observed"},
                set(), "receipt")
    if receipt["schema"] != SCHEMA:
        raise ContractError("unsupported coordinator recovery schema")
    topology = _topology(receipt["topology"])
    roster = receipt["roster"]
    if not isinstance(roster, list) or len(roster) != topology["replicas"] * topology["tp"]:
        raise ContractError("receipt.roster: expected one declared slot per replica and TP rank")
    prior_packet, prior_report = _packet(receipt["prior"], roster, "receipt.prior")
    recovered_packet, recovered_report = _packet(receipt["recovered"], roster, "receipt.recovered")
    expected_slots = {(replica, tp_rank) for replica in range(topology["replicas"])
                      for tp_rank in range(topology["tp"])}
    declared_slots = {(row["replica"], row["tp_rank"]) for row in roster}
    if declared_slots != expected_slots:
        raise ContractError("receipt.roster: declared slots do not match the topology")
    _scope_transition(prior_packet, recovered_packet)
    commit = _commit(receipt["commit"], recovered_packet["scope"], roster)

    object_keys(receipt["observed"], {"stale_report", "fresh_report", "device_projection_counts", "verifications"},
                set(), "receipt.observed")
    stale_packet = dict(recovered_packet, readbacks=prior_packet["readbacks"])
    stale_report = audit_roster(stale_packet)
    expected_foreign = len(roster)
    if (stale_report["verdict"] != "failed_check" or stale_report["counts"] != {
            "missing": expected_foreign, "duplicate": 0, "unexpected": 0, "foreign": expected_foreign,
            "wrong_worker": 0, "stale": 0}):
        raise ContractError("prior readbacks must all be foreign and missing under the recovered scope")
    if receipt["observed"]["stale_report"] != stale_report:
        raise ContractError("receipt.observed.stale_report: does not equal recomputed audit")
    if receipt["observed"]["fresh_report"] != recovered_report:
        raise ContractError("receipt.observed.fresh_report: does not equal recomputed audit")
    _verifications(receipt["observed"]["verifications"], commit)
    counts = _projection_counts(receipt["observed"]["device_projection_counts"], roster)

    return {
        "schema": SCHEMA,
        "status": "verified",
        "archived_summary": {
            "topology": topology,
            "declared_slots": len(roster),
            "prior_scope": prior_packet["scope"],
            "recovered_scope": recovered_packet["scope"],
            "previous_instance": commit["previous_instance"],
            "reopened_instance": commit["reopened_instance"],
            "revision": commit["reopened_revision"],
            "reopen_ms": commit["reopen_ms"],
            "completed_device_projections": {key: sum(counts[key].values()) for key in _PROJECTIONS},
            "fresh_projection_delta": sum(counts["after_fresh_readback"].values()) - sum(counts["before_crash"].values()),
            "rl_tokens": "not_measured",
        },
        "prior_report": prior_report,
        "stale_report": stale_report,
        "fresh_report": recovered_report,
    }


def inspect_native_grpo(receipt: dict) -> tuple[str | None, str | None, str, str | None]:
    """Check the order of claims in a saved two-card GRPO aggregate."""
    object_keys(
        receipt, {"schema", "topology", "scope", "capture_inputs_manifest_sha256"},
        _NATIVE_COUNTS | {"status", "first_reply_digest_unique", "first_reply_logprobs",
                          "completed_normal_requests", "coordinator_reopen_ms", "gate_ms",
                          "fresh_readback_ms", "allocation"},
        "native GRPO summary",
    )
    if receipt["schema"] != NATIVE_GRPO_SCHEMA:
        raise ContractError("unsupported native GRPO recovery schema")
    topology = receipt["topology"]
    object_keys(topology, {"device", "cards", "tp"}, set(), "native GRPO topology")
    if (topology["device"], _positive_integer(topology["cards"], "topology.cards"),
            _positive_integer(topology["tp"], "topology.tp")) != ("a800", 2, 2):
        raise ContractError("native GRPO recovery summary covers A800 TP2 on two cards")
    _nonempty(receipt["scope"], "native GRPO scope")
    manifest = receipt["capture_inputs_manifest_sha256"]
    if not isinstance(manifest, str) or re.fullmatch("[0-9a-f]{64}", manifest) is None:
        raise ContractError("capture_inputs_manifest_sha256: expected a SHA-256 digest")
    for field in sorted(_NATIVE_COUNTS):
        count = receipt.get(field)
        if count is not None and (type(count) is not int or count < 0):
            raise ContractError(f"{field}: expected nonnegative integer or null")
    unique = receipt.get("first_reply_digest_unique")
    if unique is not None and type(unique) is not bool:
        raise ContractError("first_reply_digest_unique: expected boolean or null")

    stale = receipt.get("stale_ranks")
    generated = receipt.get("generated_tokens_while_held")
    delivered = receipt.get("delivered_tokens_while_held")
    before, current = receipt.get("policy_before"), receipt.get("policy_after")
    reply, tokens = receipt.get("first_reply_policy"), receipt.get("first_reply_tokens")
    matches = receipt.get("first_reply_actor_loss_matches")
    stages = (
        ("prior_readback_rejection", (None if stale is None else stale == topology["tp"],),
         "Check how many ranks' prior readbacks were rejected before reopening admission."),
        ("paused_rollout", (None if generated is None else generated == 0,
                            None if delivered is None else delivered == 0),
         "Check the generation counter delta and the response returned by the paused request."),
        ("first_request_after_resume", (None if before is None or current is None else current == before + 1,
                                        None if reply is None or current is None else reply == current,
                                        None if tokens is None else tokens > 0),
         "Check the reply to the first request admitted after resume against the current policy."),
        ("worker_loss", (True if unique is True else None,
                         None if unique is not True or matches is None else matches == 1),
         "Match a unique first-reply fingerprint against the actual actor loss inputs."),
    )
    last = None
    for stage, checks, detail in stages:
        if False in checks:
            return "failed_check", stage, detail, last
        if None in checks:
            return "missing_evidence", stage, detail, last
        last = stage
    detail = ("The saved summary records zero paused tokens, a current-policy reply, "
              "and one matched actor loss input.")
    return None, None, detail, last
