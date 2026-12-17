"""Replay a redacted two-node BF16 GRPO publication gate."""

import re

from .contracts import ContractError, object_keys
from .grpo_apply_omission import _count


SCHEMA = "rollout-grpo-two-replica-summary/v1"
REPLICAS = (0, 1)
JOIN = "unique_response_token_fingerprint_across_observed_updates"


def _equal(observed, expected, field):
    return None if _count(observed, field) is None else observed == expected


def _by_replica(rows, fields, where):
    if rows is None:
        return {}
    if not isinstance(rows, list):
        raise ContractError(f"{where}: expected a list of replica rows")
    result = {}
    for row in rows:
        object_keys(row, {"replica"}, fields, where)
        replica = row["replica"]
        if type(replica) is not int or replica not in REPLICAS or replica in result:
            raise ContractError(f"{where}: expected unique replica coordinates")
        result[replica] = row
    return result


def _readbacks(receipt, field):
    rows = _by_replica(receipt.get(field), {"verified_ranks", "gate_ms"}, field)
    results = []
    for replica in REPLICAS:
        ranks = rows.get(replica, {}).get("verified_ranks")
        if ranks is not None and (
                not isinstance(ranks, list) or any(type(rank) is not int for rank in ranks)
                or len(ranks) != len(set(ranks))):
            raise ContractError(f"{field}: expected unique integer TP ranks")
        results.append(None if ranks is None else sorted(ranks) == list(REPLICAS))
    return tuple(results)


def _hold(receipt, field):
    arm = receipt.get(field)
    if arm is None:
        return (None,)
    counters = ("generated_by_replica", "delivered_by_replica")
    fields = {"replica", "rank", *counters}
    if field == "stale":
        fields.update({"active_unchanged", "matches_previous_publication"})
    object_keys(arm, set(), fields, field)
    verdicts = [_equal(arm.get(key), 1, f"{field}.{key}") for key in ("replica", "rank")]
    for counter in counters:
        values = arm.get(counter)
        if values is None:
            verdicts.append(None)
            continue
        if not isinstance(values, list) or len(values) != len(REPLICAS):
            raise ContractError(f"{field}.{counter}: expected one count per replica")
        verdicts.extend(_equal(value, 0, f"{field}.{counter}") for value in values)
    if field == "stale":
        for key in ("active_unchanged", "matches_previous_publication"):
            if arm.get(key) is not None and type(arm[key]) is not bool:
                raise ContractError(f"{field}.{key}: expected boolean or null")
        verdicts.append(arm.get("active_unchanged"))
    return tuple(verdicts)


def _reply_checks(receipt):
    rows = _by_replica(receipt.get("first_replies"), {"policy", "tokens", "actual_loss_matches"},
                       "first_replies")
    replies, consumption = [], []
    for replica in REPLICAS:
        row = rows.get(replica, {})
        count = _count(row.get("tokens"), "first_replies.tokens")
        replies.extend((_equal(row.get("policy"), 1, "first_replies.policy"),
                        None if count is None else count > 0))
        consumption.append(_equal(row.get("actual_loss_matches"), 1, "first_replies.actual_loss_matches"))
    definition = receipt.get("loss_join")
    consumption.append(None if definition is None else definition == JOIN)
    return tuple(replies), tuple(consumption)


def inspect(receipt):
    """Distinguish a disagreement from evidence missing at the same boundary."""
    object_keys(receipt, {"schema", "topology", "receipt_manifest_sha256"},
                {"healthy", "stale", "missing", "repaired", "first_replies", "loss_join"},
                "GRPO two-replica summary")
    topology = receipt["topology"]
    object_keys(topology, {"device", "cards", "nodes", "replicas", "tp"}, set(), "GRPO two-replica topology")
    declared = tuple(_count(topology[key], f"topology.{key}") for key in ("cards", "nodes", "replicas", "tp"))
    if receipt["schema"] != SCHEMA or topology["device"] != "a800" or declared != (4, 2, 2, 2):
        raise ContractError("expected four A800 GPUs in two single-node TP2 replicas")
    manifest = receipt["receipt_manifest_sha256"]
    if not isinstance(manifest, str) or re.fullmatch("[0-9a-f]{64}", manifest) is None:
        raise ContractError("receipt_manifest_sha256: expected a SHA-256 digest")
    replies, loss = _reply_checks(receipt)
    stages = (
        ("healthy_readback", _readbacks(receipt, "healthy"), "Collect both current TP ranks on each replica."),
        ("stale_weight_rejection", _hold(receipt, "stale"),
         "Check replica 1, rank 1 and the generated and delivered counts on both replicas."),
        ("missing_readback_rejection", _hold(receipt, "missing"),
         "Collect replica 1, rank 1 and confirm both held replicas generated and delivered zero tokens."),
        ("repair_readback", _readbacks(receipt, "repaired"), "Read back the current publication on both replicas."),
        ("first_request_after_resume", replies, "Check each first reply's current policy and nonempty response."),
        ("worker_loss", loss, "Join each current-policy first reply with one actual actor loss input."),
    )
    last = None
    for stage, checks, detail in stages:
        if False in checks:
            return "failed_check", stage, detail, last
        if None in checks:
            return "missing_evidence", stage, detail, last
        last = stage
    return None, None, "Both replicas held generation and delivery at zero and resumed into actual actor loss.", last
