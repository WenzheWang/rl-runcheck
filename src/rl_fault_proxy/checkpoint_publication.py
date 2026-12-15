"""Audit a saved optimizer checkpoint through CUDA IPC and native rollout."""
from __future__ import annotations

import re

from .contracts import ContractError, nonempty, number


SCHEMA = "checkpoint-publication/v1"
CASES = ("blocked", "repaired")
RANKS = ("0", "1")


class _Missing(Exception):
    pass


def _get(row, key, where):
    if not isinstance(row, dict):
        raise ContractError(f"{where}: expected an object")
    if key not in row or row[key] is None:
        raise _Missing(f"{where}.{key}")
    return row[key]


def _int(value, where, minimum=0):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{where}: expected integer >= {minimum}")
    return value


def _sha(value, where):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ContractError(f"{where}: expected a SHA-256 digest")
    return value


def _scope(row, run, step, where):
    if _get(row, "run_id", where) != run or _int(_get(row, "step", where), where, 1) != step:
        raise ContractError(f"{where}: receipt belongs to a different run or update")


def _ranks(value, where):
    if not isinstance(value, dict) or set(value) - set(RANKS):
        raise ContractError(f"{where}: expected TP/DP ranks 0 and 1")
    return [_get(value, rank, where) for rank in RANKS]


def _manifest(row, where):
    return (_int(_get(row, "tensor_count", where), where, 1),
            _sha(_get(row, "manifest_sha256", where), where))


def _counter(values, where):
    if not isinstance(values, dict) or not values:
        raise ContractError(f"{where}: expected native counter series")
    for name, count in values.items():
        if re.fullmatch(r"vllm:generation_tokens_total(?:\{[^}]*\})?", name) is None:
            raise ContractError(f"{where}: expected vLLM generation-token metrics")
        _int(count, where)
    return values


def _delta(row, where):
    before = _counter(_get(row, "before", where), f"{where}.before")
    after = _counter(_get(row, "after", where), f"{where}.after")
    if after.keys() != before.keys() or any(after[key] < before[key] for key in before):
        raise ContractError(f"{where}: native counter identity changed or regressed")
    return (sum(after.values()) - sum(before.values()), before)


def _request(row, run, step, where):
    _scope(row, run, step, where)
    request_id = _get(row, "request_id", where)
    nonempty(request_id, f"{where}.request_id")
    ids = _get(row, "token_ids", where)
    scores = _get(row, "logprobs", where)
    if not isinstance(ids, list) or not isinstance(scores, list):
        raise ContractError(f"{where}: expected token and logprob arrays")
    for token in ids:
        _int(token, f"{where}.token_ids")
    for score in scores:
        number(score, f"{where}.logprobs")
    delta, _ = _delta(row, where)
    return request_id, ids, scores, delta


def _worker_group(rows, run, step, parameter, where, workers=None):
    digests, ids = [], []
    for rank, row in enumerate(_ranks(rows, where)):
        path = f"{where}.{rank}"
        _scope(row, run, step, path)
        if (_int(_get(row, "rank", path), path) != rank
                or _get(row, "parameter", path) != parameter):
            raise ContractError(f"{path}: readback belongs to another rank or parameter")
        ids.append(_int(_get(row, "pid", path), path, 1))
        digests.append(_sha(_get(row, "digest", path), path))
    if ids[0] == ids[1] or (workers is not None and ids != workers):
        raise ContractError(f"{where}: worker identity changed")
    return digests, ids


def _inspect(receipt, case, measured):
    if _get(receipt, "schema", "receipt") != SCHEMA:
        raise ContractError("unsupported checkpoint publication schema")
    run = _get(receipt, "run_id", "receipt")
    step = _int(_get(receipt, "step", "receipt"), "receipt.step", 1)
    nonempty(run, "receipt.run_id")

    def fail(stage, detail, rank=None):
        return "failed_check", stage, detail, rank, measured

    checkpoint = _get(receipt, "checkpoint", "receipt")
    _scope(checkpoint, run, step, "checkpoint")
    count, digest = _manifest(checkpoint, "checkpoint")
    optimizer = _ranks(_get(checkpoint, "optimizer", "checkpoint"), "checkpoint.optimizer")
    for rank, row in enumerate(optimizer):
        _scope(row, run, step, f"checkpoint.optimizer.{rank}")
        _int(_get(row, "state_count", "optimizer"), "optimizer.state_count", 1)
        if _int(_get(row, "completed_step", "optimizer"), "optimizer.completed_step") != step:
            return fail("optimizer_step", "Verify the optimizer state saved by this rank.", rank)
    measured.update(step=step, checkpoint_tensors=count)

    publication = _get(receipt, "publication", "receipt")
    for boundary in ("actor", "wire", "received"):
        rows = _get(publication, boundary, "publication")
        if not isinstance(rows, dict) or set(rows) - set(RANKS):
            raise ContractError(f"{boundary}: expected publication ranks 0 and 1")
        missing = None
        for rank in RANKS:
            path = f"{boundary}.{rank}"
            try:
                row = _get(rows, rank, boundary)
            except _Missing as error:
                missing = missing or error
                continue
            _scope(row, run, step, path)
            if _int(_get(row, "rank", path), path) != int(rank):
                raise ContractError(f"{path}: unexpected publication rank")
            if _manifest(row, path) != (count, digest):
                return fail(boundary, f"Compare {boundary} with the saved checkpoint manifest.", int(rank))
        if missing is not None:
            raise missing
        measured["matched_publication_boundary"] = boundary

    sample = _get(receipt, "sample", "receipt")
    _scope(sample, run, step, "sample")
    parameter = _get(sample, "parameter", "sample")
    nonempty(parameter, "sample.parameter")
    expected = [_sha(value, "sample.expected") for value in
                _ranks(_get(sample, "expected", "sample"), "sample.expected")]
    initial, workers = _worker_group(_get(sample, "initial", "sample"), run, step, parameter, "sample.initial")
    mismatched = [rank for rank, digest in enumerate(initial) if digest != expected[rank]]
    measured["initial_mismatched_ranks"] = mismatched

    # A rejected request is evaluated before any repair can hide a token leak.
    if not mismatched:
        return fail("worker_readback", "The recorded fault did not reproduce an active-weight mismatch.")
    blocked = _get(receipt, "blocked", "receipt")
    _scope(blocked, run, step, "blocked")
    blocked_id = _get(blocked, "request_id", "blocked")
    nonempty(blocked_id, "blocked.request_id")
    delta, before = _delta(blocked, "blocked")
    measured["blocked_generated_tokens"] = delta
    if delta:
        return fail("native_generation", "Investigate why the paused request generated tokens.")
    samples = _get(blocked, "post_rejection_samples", "blocked")
    if not isinstance(samples, list):
        raise ContractError("blocked.post_rejection_samples: expected native samples")
    if len(samples) < 4:
        raise _Missing("blocked.post_rejection_samples (four native samples)")
    for snapshot in samples:
        seen = _counter(snapshot, "blocked.post_rejection_samples")
        if seen.keys() != before.keys() or any(seen[key] < before[key] for key in before):
            raise ContractError("blocked: counter identity changed after rejection")
        if seen != before:
            measured["blocked_generated_tokens"] = sum(seen.values()) - sum(before.values())
            return fail("native_generation", "Investigate tokens generated after the rejected request.")
    reason = _get(blocked, "native_rejection", "blocked")
    nonempty(reason, "blocked.native_rejection")
    if _get(blocked, "native_exception", "blocked") != "RetryableRequestError" or "paus" not in reason.lower():
        return fail("native_admission", "Verify that the native scheduler rejected the request.")
    if case == "blocked":
        return fail("worker_readback", "Reapply the current weight and read back both TP ranks.", mismatched[0])

    repaired, _ = _worker_group(_get(sample, "repaired", "sample"), run, step, parameter, "sample.repaired", workers)
    for rank, digest in enumerate(repaired):
        if digest != expected[rank]:
            return fail("worker_readback", "Read the active weight again before releasing requests.", rank)

    first = _get(receipt, "first", "receipt")
    request_id, ids, scores, delta = _request(first, run, step, "first")
    if request_id == blocked_id or first["before"] != blocked["after"]:
        raise ContractError("first request does not follow the native rejection window")
    execution = _get(first, "execution", "first")
    execution_digests, _ = _worker_group(execution, run, step, parameter, "first.execution", workers)
    scheduler_id = _get(first, "scheduler_id", "first")
    nonempty(scheduler_id, "first.scheduler_id")
    for rank, row in enumerate(_ranks(execution, "first.execution")):
        if (_get(row, "request_id", "first.execution"), _get(row, "scheduler_id", "first.execution")) != (
                request_id, scheduler_id):
            raise ContractError("first execution belongs to another request")
        if execution_digests[rank] != expected[rank]:
            return fail("first_request_weights", "Verify the actual weight at first native execution.", rank)
    control = _get(receipt, "control", "receipt")
    control_id, control_ids, control_scores, control_delta = _request(control, run, step, "control")
    if control_id in (request_id, blocked_id):
        raise ContractError("expected distinct blocked, first and control request IDs")

    if control["before"] != first["after"]:
        raise ContractError("native counter windows do not describe the same continuous request sequence")
    if (not ids or len(ids) != delta or len(scores) != delta or control_delta != len(control_ids)
            or len(control_scores) != control_delta or _get(first, "completed_token_ids", "first") != ids
            or _get(control, "completed_token_ids", "control") != control_ids):
        return fail("native_generation", "Check native counters and the matching completion receipt.")
    prompt = _sha(_get(first, "prompt_sha256", "first"), "first.prompt_sha256")
    control_prompt = _sha(_get(control, "prompt_sha256", "control"), "control.prompt_sha256")
    if prompt != control_prompt:
        raise ContractError("fixed requests used different prompts")
    if (ids, scores) != (control_ids, control_scores):
        return fail("token_logprob", "Compare first and cache-reset requests with the same weights and prompt.")
    measured.update(first_request_tokens=len(ids), max_logprob_delta=0.0, sampled_worker_ranks=len(workers))
    return None, None, "Checkpoint, IPC, sampled active weights and the fixed first request agree.", None, measured


def inspect(receipt, case):
    if case not in CASES:
        raise ContractError("unknown checkpoint publication case")
    measured = {}
    try:
        return _inspect(receipt, case, measured)
    except _Missing as error:
        return "missing_evidence", "receipt", f"Collect {error}.", None, measured
