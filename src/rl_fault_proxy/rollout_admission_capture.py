"""Read the saved, single-update colocated vLLM admission probe."""

from collections import Counter
import hashlib
from pathlib import Path
import re

from .contracts import ContractError, nonempty, parse_json, string_list


SCHEMA = "rollout-admission-capture/v1"
# This legacy emitter has no schema tag. Its loader checks the exact server
# source before emitting pause_candidate_loaded.
_CANDIDATE = "1d39b1ecda79bc57baf75bba84cfd02103770de10dabf22c3489022a38cab8d9"
_CHECKPOINT_STEP = 1
_UPDATE_STEP = 2
_TRAINER = ("pause_probe_checkpoint_loaded", "pause_trainer_entered", "pause_trainer_passed",
            "pause_probe_worker_input", "pause_publication_entered", "pause_publication_returned")
_SERVER = ("admission_repause_probe", "pause_first_probe_after_resume")
_WORKER = ("optimizer_checkpoint_loaded", "engine_loss_applied", "optimizer_step_before", "optimizer_step_after")
_ENTERED = "pause_trainer_entered"
_FAULT = "admission_fault_probe"
_REJECTED = "admission_trainer_rejected_fault"
_CONFIRMED = "admission_repause_probe"
_CANDIDATE_EVENT = "pause_candidate_loaded"
_FIRST_REQUEST = "pause_first_probe_after_resume"
_REQUIRED = _TRAINER + _SERVER + _WORKER + (_CANDIDATE_EVENT,)
_KNOWN = frozenset(_REQUIRED + (_FAULT, _REJECTED))
_ORDER = ("optimizer_checkpoint_loaded", "pause_probe_checkpoint_loaded", _ENTERED, _FAULT,
          _REJECTED, _CONFIRMED, "pause_trainer_passed", "pause_probe_worker_input",
          "engine_loss_applied", "optimizer_step_before", "optimizer_step_after",
          "pause_publication_entered", _FIRST_REQUEST, "pause_publication_returned")
_MODEL = "actor/model_world_size_1_rank_0.pt"
_OPTIMIZER = "actor/optim_world_size_1_rank_0.pt"
_MANIFEST_PATHS = {_MODEL, _OPTIMIZER, "data.pt", "transfer_queue/metadata.json"}
_FAULT_COUNTS = ("old_before", "old_engine_tokens", "old_delivered_tokens",
                 "new_engine_entries", "engine_resume_entries")
_FAULT_FLAGS = ("old_rejected", "pending_new_rejected", "failed_new_rejected", "early_resume_rejected")


def layout_present(root: Path) -> bool:
    """Recognize the legacy guard layout without probing arbitrary subtrees."""
    if root.is_symlink() or not root.is_dir():
        return False
    guard = root / "guard"
    if not _present(guard):
        return False
    return _present(root / "checkpoint.sha256") or (
        not guard.is_symlink() and guard.is_dir() and _present(guard / "events")
    )


def _present(path):
    return path.is_symlink() or path.exists()


def _require(condition, message):
    if not condition:
        raise ContractError(message)


def _integer(value, label, minimum=0):
    _require(type(value) is int and value >= minimum, f"{label}: expected integer >= {minimum}")
    return value


def _manifest(root, sources, missing):
    name = "checkpoint.sha256"
    path = root / name
    if not _present(path):
        missing.append(name)
        return
    _require(path.is_file() and not path.is_symlink(), f"{name}: expected regular file")
    data = path.read_bytes()
    entries = set()
    for line in data.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        _require(match is not None, f"{name}: expected SHA-256 manifest entry")
        entry = match[2]
        _require(entry in _MANIFEST_PATHS and entry not in entries, f"{name}: unexpected or duplicate path")
        entries.add(entry)
    _require({_MODEL, _OPTIMIZER} <= entries and data.endswith(b"\n"),
             f"{name}: expected a complete model and optimizer manifest")
    sources[name] = hashlib.sha256(data).hexdigest()


def _events(root, sources):
    guard = root / "guard"
    _require(guard.is_dir() and not guard.is_symlink(), "guard: expected real directory")
    directory = guard / "events"
    events = {}
    candidates = {}
    if not _present(directory):
        return events, candidates
    _require(directory.is_dir() and not directory.is_symlink(), "guard/events: expected real directory")
    for file in sorted(directory.iterdir()):
        label = f"guard/events/{file.name}"
        match = re.fullmatch(r"([1-9][0-9]*)\.jsonl", file.name)
        _require(match is not None and file.is_file() and not file.is_symlink(),
                 "guard/events: expected regular PID.jsonl files")
        pid = int(match[1])
        data = file.read_bytes()
        _require(not data or data.endswith(b"\n"), f"{label}: incomplete JSONL record")
        sources[label] = hashlib.sha256(data).hexdigest()
        previous = 0
        for line_number, line in enumerate(data.splitlines(), start=1):
            where = f"{label}:{line_number}"
            row = parse_json(line, where)
            _require(type(row.get("pid")) is int and row["pid"] == pid, f"{where}: PID mismatch")
            time = _integer(row.get("time_ns"), f"{where}.time_ns", minimum=1)
            _require(time > previous, f"{where}: time_ns must increase within one process")
            previous = time
            name = row.get("event")
            nonempty(name, f"{where}.event")
            if name == _CANDIDATE_EVENT:
                _require(pid not in candidates, f"{where}: duplicate candidate load")
                _require(row.get("source_sha256") == _CANDIDATE, f"{where}: unsupported server candidate")
                candidates[pid] = row
            elif name in _KNOWN:
                _require(name not in events, f"{where}: duplicate {name}")
                events[name] = row
    return events, candidates


def _process(events, names, label):
    pids = {events[name]["pid"] for name in names if name in events}
    _require(len(pids) <= 1, f"{label}: inconsistent process identity")
    return next(iter(pids), None)


def _scope(events, candidates, missing):
    trainer = _process(events, (*_TRAINER, _REJECTED), "trainer")
    server = _process(events, (*_SERVER, _FAULT), "server")
    worker = _process(events, _WORKER, "actor worker")
    pids = [pid for pid in (trainer, server, worker) if pid is not None]
    _require(len(set(pids)) == len(pids), "admission events: expected distinct trainer, server and actor worker")
    candidate = candidates.get(server)
    if candidate is None:
        missing.append(_CANDIDATE_EVENT)
    else:
        for name in (*_SERVER, _FAULT):
            if name in events:
                _require(candidate["time_ns"] < events[name]["time_ns"], f"{name}: before server candidate load")
    for name in (*_TRAINER, _REJECTED):
        if name in events:
            expected = _CHECKPOINT_STEP if name == _TRAINER[0] else _UPDATE_STEP
            _require(_integer(events[name].get("step"), f"{name}.step") == expected,
                     f"{name}: event step does not match the admission capture scope")
    ordered = [events[name]["time_ns"] for name in _ORDER if name in events]
    _require(all(a < b for a, b in zip(ordered, ordered[1:])), "admission events: inconsistent boundary order")
    return candidate


def _fields(row, counts, flags, missing, *, nullable=()):
    values = {}
    for field in (*counts, *flags, "pause_error"):
        value = row.get(field)
        label = f"{row['event']}.{field}"
        if field not in row or (value is None and field in nullable):
            missing.append(label)
        elif field in counts:
            _integer(value, label)
        elif field in flags:
            _require(type(value) is bool, f"{label}: expected boolean")
        elif value is not None:
            nonempty(value, label)
        values[field] = value
    return values


def _fault(row, missing):
    if row is None:
        return None, False
    values = _fields(row, _FAULT_COUNTS, (*_FAULT_FLAGS, "engine_paused"), missing,
                     nullable=("old_delivered_tokens", "engine_paused"))
    before, generated, delivered = (values[key] for key in _FAULT_COUNTS[:3])
    if before is not None:
        _require(0 < before < 128, "admission_fault_probe: expected a partially generated request")
    if generated is not None:
        _require(generated <= 128 and (before is None or before <= generated),
                 "admission_fault_probe: invalid cumulative engine token count")
    if delivered is not None and generated is not None:
        _require(delivered <= generated, "admission_fault_probe: delivered count exceeds generated count")
    if values["old_rejected"] is True and delivered is not None:
        _require(delivered == 0, "admission_fault_probe: rejected call has delivered tokens")
    error = values["pause_error"]
    failed = error is not None and values["engine_paused"] is False
    if "pause_error" in row and values["engine_paused"] is not None:
        _require(failed, "admission_fault_probe: expected an engine pause failure")
    return {
        "tokens_before_pause": before,
        "engine_generated_tokens": generated,
        "delivered_tokens": delivered,
        "retryably_rejected": values["old_rejected"],
    }, failed


def _cohort(row, *, trainer):
    source = row["event"]
    identities = row.get("keys" if trainer else "sample_uids")
    _require(isinstance(identities, list) and len(identities) == 4, f"{source}: expected four identities")
    for identity in identities:
        nonempty(identity, f"{source}.identity")
    if trainer:
        string_list(identities, f"{source}.keys")
        identities = [key.split("_", 1)[0] for key in identities]
    _require(all(identities) and sorted(Counter(identities).values()) == [2, 2],
             f"{source}: expected two responses from each of two prompts")
    tokens, masks = row.get("response_ids"), row.get("loss_masks")
    _require(all(isinstance(column, list) and len(column) == 4 for column in (tokens, masks)),
             f"{source}: expected four response and mask rows")
    for response, mask in zip(tokens, masks, strict=True):
        _require(isinstance(response, list) and isinstance(mask, list) and len(response) == len(mask) and mask,
                 f"{source}: invalid response and mask shape")
        _require(all(type(token) is int and token >= 0 for token in response), f"{source}: invalid response token")
        _require(all(type(value) in (int, float, bool) and value in (0, 1) for value in mask),
                 f"{source}: expected binary loss mask")
    return Counter((uid, tuple(response), tuple(mask))
                   for uid, response, mask in zip(identities, tokens, masks, strict=True))


def _recovery(events, missing):
    confirmation = events.get(_CONFIRMED)
    confirmed = None
    values = {}
    if confirmation is not None:
        values = _fields(confirmation, ("new_engine_entries",), ("engine_paused", "new_rejected"),
                         missing, nullable=("engine_paused",))
        if "pause_error" in confirmation and values["engine_paused"] is not None:
            confirmed = values["engine_paused"] is True and values["pause_error"] is None
    for name, step in (("optimizer_checkpoint_loaded", _CHECKPOINT_STEP),
                       ("optimizer_step_before", _CHECKPOINT_STEP), ("optimizer_step_after", _UPDATE_STEP)):
        if name in events:
            span = events[name].get("adam_step_range")
            _require(isinstance(span, list) and len(span) == 2
                     and all(type(value) in (int, float) and value == step for value in span),
                     f"{name}: Adam step range does not match capture scope")
    trainer = events.get("pause_probe_worker_input")
    loss = events.get("engine_loss_applied")
    selected = _cohort(trainer, trainer=True) if trainer is not None else None
    consumed = _cohort(loss, trainer=False) if loss is not None else None
    rows = denominator = None
    if loss is not None:
        denominator = loss.get("batch_num_tokens")
        if isinstance(denominator, str) and re.fullmatch(r"[1-9][0-9]*", denominator):
            denominator = int(denominator)
        _integer(denominator, "engine_loss_applied.batch_num_tokens", minimum=1)
        _require(denominator == sum(sum(mask) * count for (_, _, mask), count in consumed.items()),
                 "engine_loss_applied: loss denominator does not match observed masks")
        if selected is not None:
            _require(selected == consumed, "engine_loss_applied: trainer and worker cohorts differ")
            rows = sum(consumed.values())
    first = None
    if _FIRST_REQUEST in events:
        request = events[_FIRST_REQUEST]
        for key in ("server_step", "request_step"):
            _require(_integer(request.get(key), f"{_FIRST_REQUEST}.{key}") == _UPDATE_STEP,
                     f"{_FIRST_REQUEST}: event step does not match the admission capture scope")
        tokens = _integer(request.get("token_count"), f"{_FIRST_REQUEST}.token_count", minimum=1)
        logprobs = _integer(request.get("logprob_count"), f"{_FIRST_REQUEST}.logprob_count")
        _require(tokens == logprobs == 4, f"{_FIRST_REQUEST}: expected four tokens and four logprobs")
        first = {key: request[key] for key in ("request_step", "token_count", "logprob_count")}
    return {
        "pause_confirmed": confirmed,
        "new_request_rejected": values.get("new_rejected"),
        "new_engine_entries": values.get("new_engine_entries"),
        "worker_loss_rows": rows,
        "worker_loss_denominator": denominator,
        "actor_updates": 1 if "optimizer_step_after" in events else None,
        "publications": 1 if "pause_publication_returned" in events else None,
        "first_request_after_resume": first,
    }


def inspect(root: Path, job_id: str | None, step: int | None) -> dict:
    """Report admission and explicit recovery from the retained producer events."""
    _require(isinstance(job_id, str) and re.fullmatch(r"[1-9][0-9]*", job_id) is not None,
             "admission capture: provide an explicit decimal whole-job --job-id")
    _require(root.name == f"run-{job_id}", "admission capture: run directory basename does not match --job-id")
    _require(type(step) is int and step == _UPDATE_STEP, "admission capture: expected explicit --step 2")
    sources, missing = {}, []
    _manifest(root, sources, missing)
    events, candidates = _events(root, sources)
    missing.extend(name for name in _TRAINER + _SERVER + _WORKER if name not in events)
    candidate = _scope(events, candidates, missing)
    if (_FAULT in events) != (_REJECTED in events):
        missing.append(_REJECTED if _FAULT in events else _FAULT)
    if _REJECTED in events:
        _require(events[_REJECTED].get("error_kind") == "RuntimeError",
                 f"{_REJECTED}: expected trainer RuntimeError")
    fault = events.get(_FAULT)
    old_request, failed = _fault(fault, missing)
    paired = failed and candidate is not None and _ENTERED in events and _REJECTED in events
    recovery = _recovery(events, missing)
    failure = None
    if paired:
        failure = {
            "pending_new_rejected": fault.get("pending_new_rejected"),
            "failed_new_rejected": fault.get("failed_new_rejected"),
            "new_engine_entries": fault.get("new_engine_entries"),
            "early_resume_rejected": fault.get("early_resume_rejected"),
            "engine_resume_entries": fault.get("engine_resume_entries"),
            # A complete pair and ordered optimizer/publication edges bound this count.
            "optimizer_or_publication_entries": 0 if all(
                name in events for name in (_CONFIRMED, "optimizer_step_before", "pause_publication_entered")
            ) else None,
        }
    return {
        "sources": sources,
        "missing": missing,
        "pause_failed": paired,
        "capture": {
            "schema": SCHEMA,
            "step": step,
            "checkpoint_step": _CHECKPOINT_STEP,
            "candidate_sha256": candidate["source_sha256"] if candidate is not None else None,
            "old_request": old_request if paired else None,
            "failure": failure,
            "recovery": recovery,
        },
    }
