"""Validate a saved two-arm native Ascend TP2 replica comparison."""

import math
import re

from .contracts import ContractError, object_keys


SCHEMA = "ascend-tp2-replica-scale/v1"
CASES = (
    ("healthy", "healthy_replica_readback"),
    ("stale", "stale_weight_hold"),
    ("missing", "missing_readback_hold"),
    ("repaired", "recovered_replica_requests"),
)
TIMINGS = ("repair_apply_ms", "final_readback_ms", "hold_to_release_ms", "release_to_first_replies_ms")


def _integer(value, field):
    if type(value) is not int or value < 0:
        raise ContractError(f"{field}: expected a nonnegative integer")
    return value


def _indexed(items, expected):
    if not isinstance(items, list):
        raise ContractError("Expected a list of replica observations")
    result = {}
    for row in items:
        if not isinstance(row, dict):
            raise ContractError("Expected a replica observation object")
        number = _integer(row.get("replica"), "replica")
        if number not in range(expected) or number in result:
            raise ContractError("Duplicate or undeclared replica")
        result[number] = row
    return result


def _case(observation, count, arm):
    if observation is None:
        return None
    object_keys(observation, set(), {"readbacks", "requests", "repair_apply_ms", "final_readback_ms",
                                    "hold_to_release_ms", "release_to_first_replies_ms"}, arm)
    if observation.get("readbacks") is None or observation.get("requests") is None:
        return None
    ranks = _indexed(observation["readbacks"], count)
    replies = _indexed(observation["requests"], count)
    if ranks.keys() != set(range(count)) or replies.keys() != set(range(count)):
        return None
    held = arm in ("stale", "missing")
    checks = []
    for replica in range(count):
        rank = ranks[replica]
        request = replies[replica]
        object_keys(rank, {"replica"}, {"ranks", "stale_ranks"}, "readback")
        object_keys(request, {"replica"}, {"status", "generated_tokens", "delivered_tokens",
                                          "engine_entries", "paused"}, "request")
        expected = ([0] if arm == "missing" and replica == 1 else [0, 1])
        stale = [1] if arm == "stale" and replica == 1 else []
        for field, values in (("ranks", expected), ("stale_ranks", stale)):
            value = rank.get(field)
            if value is not None:
                if not isinstance(value, list):
                    raise ContractError(f"{field}: expected a list of rank numbers")
                for number in value:
                    _integer(number, field)
            checks.append(None if value is None else value == values)
        for field, value in (("status", 503 if held else 200),
                             ("engine_entries", 0 if held else 1),
                             ("generated_tokens", 0 if held else 8),
                             ("delivered_tokens", 0 if held else 8)):
            measured = request.get(field)
            checks.append(None if measured is None else _integer(measured, field) == value)
        paused = request.get("paused")
        if paused is not None and type(paused) is not bool:
            raise ContractError("paused: expected boolean or null")
        checks.append(None if paused is None else paused is held)
    if arm == "repaired":
        for field in TIMINGS:
            value = observation.get(field)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ContractError(f"{field}: expected a finite nonnegative duration")
            checks.append(None if value is None else True)
    return False if False in checks else None if None in checks else True


def _allocation(allocation, cards):
    object_keys(allocation, {"cards", "elapsed_ns"}, set(), "allocation")
    observed = _integer(allocation["cards"], "allocation.cards")
    elapsed = _integer(allocation["elapsed_ns"], "allocation.elapsed_ns")
    if observed != cards or elapsed == 0:
        raise ContractError("Allocation device count or duration does not match the arm")
    return cards * elapsed


def inspect(receipt):
    """Return the first mismatch or evidence gap with the replica count."""
    object_keys(receipt, {"schema", "source_manifest_sha256"}, {"arms", "accounting"}, "Ascend scale receipt")
    manifest = receipt["source_manifest_sha256"]
    if receipt["schema"] != SCHEMA or not isinstance(manifest, str) or re.fullmatch("[0-9a-f]{64}", manifest) is None:
        raise ContractError("Expected an Ascend TP2 scale summary with a SHA-256 manifest")
    arms = receipt.get("arms")
    if arms is None:
        return "missing_evidence", "replica_topology", None, None
    if not isinstance(arms, list):
        raise ContractError("arms: expected the 2- and 4-replica observations")
    indexed = {}
    for arm in arms:
        object_keys(arm, {"replicas", "cards", "tp"}, {"healthy", "stale", "missing", "repaired", "allocation"}, "arm")
        count = _integer(arm["replicas"], "replicas")
        if (count not in (2, 4) or count in indexed or _integer(arm["cards"], "cards") != count * 2
                or _integer(arm["tp"], "tp") != 2):
            raise ContractError("Each arm requires two Ascend cards per replica")
        indexed[count] = arm
    last = None
    group_card_ns = 0
    elapsed_ns = 0
    for count in (2, 4):
        if count not in indexed:
            return "missing_evidence", "replica_topology", count, last
        arm = indexed[count]
        for field, stage in CASES:
            status = _case(arm.get(field), count, field)
            if status is not True:
                return ("missing_evidence" if status is None else "failed_check"), stage, count, last
            last = stage
        if arm.get("allocation") is None:
            return "missing_evidence", "device_time", count, last
        group_card_ns += _allocation(arm["allocation"], count * 2)
        arm_elapsed = arm["allocation"]["elapsed_ns"]
        elapsed_ns += arm_elapsed
        repair, readback, hold, replies = (arm["repaired"][field] for field in TIMINGS)
        if repair + readback > hold + 0.002 or hold + replies > arm_elapsed / 1e6 + 0.002:
            return "failed_check", "device_time", count, last
    accounting = receipt.get("accounting")
    fields = {"reserved", "failed_attempts",
              "container_card_nanoseconds", "reservation_card_nanoseconds"}
    if accounting is None:
        return "missing_evidence", "device_time", None, last
    object_keys(accounting, set(), fields, "accounting")
    if any(accounting.get(field) is None for field in fields):
        return "missing_evidence", "device_time", None, last
    container = group_card_ns
    reservation = _allocation(accounting["reserved"], 8)
    if accounting["reserved"]["elapsed_ns"] < elapsed_ns:
        return "failed_check", "device_time", None, last
    attempts = accounting["failed_attempts"]
    if not isinstance(attempts, list):
        raise ContractError("failed_attempts: expected a list")
    for attempt in attempts:
        object_keys(attempt, {"containers", "reserved"}, set(), "failed attempt")
        if not isinstance(attempt["containers"], list):
            raise ContractError("containers: expected a list")
        failed_elapsed = 0
        for allocation in attempt["containers"]:
            if not isinstance(allocation, dict) or allocation.get("cards") not in (4, 8):
                raise ContractError("A failed arm must use four or eight cards")
            container += _allocation(allocation, allocation["cards"])
            failed_elapsed += allocation["elapsed_ns"]
        reservation += _allocation(attempt["reserved"], 8)
        if attempt["reserved"]["elapsed_ns"] < failed_elapsed:
            return "failed_check", "device_time", None, last
    if (_integer(accounting["container_card_nanoseconds"], "container_card_nanoseconds") != container
            or _integer(accounting["reservation_card_nanoseconds"], "reservation_card_nanoseconds") != reservation):
        return "failed_check", "device_time", None, last
    return None, None, None, "device_time"
