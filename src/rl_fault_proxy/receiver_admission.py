"""Replay evidence from the two-replica vLLM receiver admission probe."""

from __future__ import annotations

import math
import re

from .contracts import ContractError


_NEGATIVE = {
    "old_during_resume": (0, "obsolete_epoch", "Get a new lease for the current publication."),
    "new_during_resume": (0, "unconfirmed_publication", "Wait for both replicas to confirm the publication."),
    "missing_lease": (0, "missing_lease", "Attach the publication lease to the generation request."),
    "missing_readback": (1, "unconfirmed_publication", "Collect both worker readbacks before releasing requests."),
    "old_after_commit": (0, "obsolete_epoch", "Get a new lease for the current publication."),
    "wrong_worker": (0, "wrong_receiver", "Refresh the replica handle and worker identity together."),
}
CASES = ("healthy", *_NEGATIVE, "repaired")
SCHEMA = "rollout-receiver/v1"
# The original native probe predates per-arm identity fields and is supported by exact digest.
ARCHIVED_SHA256 = "850bc80293678856e44763eaaea6d9c7a45bd1cadcf9475e94c5a6412d09a4fb"
RANKS = ("0", "1")


class MissingObservation(Exception):
    """A field required for this case was not captured."""


def _field(row, key, path):
    if row is None:
        raise MissingObservation(path)
    if not isinstance(row, dict):
        raise ContractError(f"{path}: expected an object")
    if key not in row or row[key] is None:
        raise MissingObservation(path)
    return row[key]


def _count(row, key, path):
    value = _field(row, key, path)
    if type(value) is not int or value < 0:
        raise ContractError(f"{path}: expected a nonnegative integer")
    return value


def _digest(row, key, path):
    value = _field(row, key, path)
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ContractError(f"{path}: expected a SHA-256 digest")
    return value


def _labels(state, path):
    labels = _field(state, "labels", f"{path}.labels")
    if not isinstance(labels, dict) or not labels or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in labels.items()
    ):
        raise ContractError(f"{path}.labels: expected native metric labels")
    return labels


def _deltas(row, path):
    before = _field(row, "before", f"{path}.before")
    after = _field(row, "after", f"{path}.after")
    observed, missing = [], None
    for key in ("enqueue_attempts", "tokens"):
        try:
            if key == "tokens" and _labels(before, f"{path}.before") != _labels(after, f"{path}.after"):
                raise ContractError(f"{path}: native counter identity changed")
            delta = _count(after, key, f"{path}.after.{key}") - _count(before, key, f"{path}.before.{key}")
        except MissingObservation as error:
            missing = error
            observed.append(None)
            continue
        if delta < 0:
            raise ContractError(f"{path}: native counters regressed")
        observed.append(delta)
    return tuple(observed), missing


def _require_binding(row, case, rank, path):
    observed_case = _field(row, "case", f"{path}.case")
    observed_rank = _count(row, "replica", f"{path}.replica")
    if (observed_case, observed_rank) != (case, rank):
        raise ContractError(f"{path}: evidence belongs to a different case or replica")


def _trajectory(row, path, case, rank, *, legacy):
    if not legacy:
        _require_binding(row, case, int(rank), path)
    request = _field(row, "request", f"{path}.request")
    phase = "before" if case == "healthy" else "after"
    if _field(request, "id", f"{path}.request.id") != f"healthy-{phase}-{rank}":
        raise ContractError(f"{path}: request belongs to a different case or replica")
    tokens = _field(request, "tokens", f"{path}.request.tokens")
    scores = _field(request, "logprobs", f"{path}.request.logprobs")
    if (
        not isinstance(tokens, list) or any(type(token) is not int or token < 0 for token in tokens)
        or not isinstance(scores, list) or any(type(score) not in (int, float) or not math.isfinite(score) for score in scores)
    ):
        raise ContractError(f"{path}: expected valid token IDs and finite logprobs")
    return tokens, scores


def _positive(receipt, case, *, legacy):
    publisher = _field(receipt, "publisher", "publisher")
    epoch = 0 if case == "healthy" else 1
    digest_key = "old" if epoch == 0 else "fresh"
    target = _digest(publisher, digest_key, f"publisher.{digest_key}")
    if epoch == 1 and _digest(publisher, "old", "publisher.old") == target:
        raise ContractError("repair has no distinct publisher digest")
    initial = _field(receipt, "initial", "initial")
    readbacks = initial if epoch == 0 else _field(receipt, "repaired_readback", "repaired_readback")
    arm = "baseline" if epoch == 0 else "positive"
    responses = _field(receipt, arm, arm)
    trajectories = []
    worker_ids = set()
    for rank in RANKS:
        row = _field(readbacks, rank, f"readback.{rank}")
        worker = _count(row, "pid", f"readback.{rank}.pid")
        starting_worker = _field(initial, rank, f"initial.{rank}")
        if worker == 0 or worker in worker_ids or worker != _count(starting_worker, "pid", f"initial.{rank}.pid"):
            return "failed_check", "worker_identity", f"Refresh replica {rank}'s worker identity.", int(rank)
        worker_ids.add(worker)
        if _digest(row, "digest", f"readback.{rank}.digest") != target:
            return "failed_check", "worker_readback", f"Verify the active weights on replica {rank}.", int(rank)
        if epoch == 1:
            lease = _field(_field(receipt, "leases", "leases"), rank, f"leases.{rank}")
            identity = (
                _count(lease, "epoch", f"leases.{rank}.epoch"),
                _count(lease, "replica", f"leases.{rank}.replica"),
                _count(lease, "worker", f"leases.{rank}.worker"),
                _digest(lease, "digest", f"leases.{rank}.digest"),
            )
            if identity != (epoch, int(rank), worker, target):
                return "failed_check", "receiver_admission", f"Refresh the publication lease for replica {rank}.", int(rank)
        path = f"{arm}.{rank}"
        response = _field(responses, rank, path)
        tokens, scores = _trajectory(response, path, case, rank, legacy=legacy)
        if epoch == 1:
            baseline_path = f"baseline.{rank}"
            baseline = _field(_field(receipt, "baseline", "baseline"), rank, baseline_path)
            starting_tokens, starting_scores = _trajectory(baseline, baseline_path, "healthy", rank, legacy=legacy)
            starting_deltas, starting_missing = _deltas(baseline, baseline_path)
            if starting_missing:
                raise starting_missing
            if starting_deltas != (1, 8) or len(starting_tokens) != 8 or len(starting_scores) != 8:
                return "failed_check", "native_generation", f"Capture a valid starting request on replica {rank}.", int(rank)
            if _field(baseline, "after", f"{baseline_path}.after") != _field(response, "before", f"{path}.before"):
                raise ContractError(f"{path}: counter continuity with the starting control changed")
        deltas, missing = _deltas(response, path)
        if missing:
            raise missing
        if deltas != (1, 8) or len(tokens) != 8 or len(scores) != 8:
            return "failed_check", "native_generation", f"Check submission, tokens and logprobs on replica {rank}.", int(rank)
        trajectories.append((tokens, scores))
    if trajectories[0] != trajectories[1]:
        return "failed_check", "token_logprob", "Replay the fixed prompt against the same weights on both replicas.", None
    return None, None, "Both replicas submitted once and produced the same eight tokens and logprobs.", None


def inspect(receipt, case, *, legacy=False):
    """Return the observation kind, boundary, next step and replica for one case."""
    if case not in CASES:
        raise ContractError(f"unknown receiver admission case: {case}")
    try:
        if not legacy and _field(receipt, "schema", "schema") != SCHEMA:
            raise ContractError("unsupported receiver receipt schema")
        if _field(receipt, "vllm", "vllm") != "0.33.0":
            raise ContractError("receiver replay requires the vLLM 0.33.0 probe receipt")
        if case not in _NEGATIVE:
            return _positive(receipt, case, legacy=legacy)
        rank, expected, detail = _NEGATIVE[case]
        row = _field(_field(receipt, "negative", "negative"), case, f"negative.{case}")
        if not legacy:
            _require_binding(row, case, rank, f"negative.{case}")
        deltas, missing = _deltas(row, f"negative.{case}")
        if any(delta for delta in deltas):
            return "failed_check", "native_generation", "Check the native submission and token counters.", rank
        if missing:
            raise missing
        recorded = _field(row, "rejection", f"negative.{case}.rejection")
        if not isinstance(recorded, str):
            raise ContractError("receiver rejection must be a string")
        if recorded != expected:
            return "failed_check", "native_generation", "Check the rejection and native submission on the receiver.", rank
        if case == "missing_readback":
            return "missing_evidence", "worker_readback", detail, rank
        return "failed_check", "receiver_admission", f"Receiver rejected with {recorded}. {detail}", rank
    except MissingObservation as error:
        return "missing_evidence", "receipt", f"Collect the receiver observation at {error}.", None
