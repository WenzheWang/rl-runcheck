"""Rank-local capture for a pinned, co-located BF16 rollout launcher.

The integration calls these functions at the exporter, IPC buffer, post-load
worker, and request boundaries. Raw trajectory files stay with the job.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile

_PARAMETER = "model.layers.0.input_layernorm.weight"
_REQUESTS = 2
_SENDER_STEP = ContextVar("runcheck_sender_step", default=None)
_LOG = logging.getLogger(__name__)


def _write(step, name, data):
    directory = _directory(step)
    directory.mkdir(mode=0o700, exist_ok=True)
    descriptor, pending = tempfile.mkstemp(prefix=".write-", dir=directory)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(data, output, separators=(",", ":"), allow_nan=False)
            output.write("\n")
        os.link(pending, directory / f"{name}.json")
    finally:
        os.unlink(pending)


def _observe(callback, *args):
    try:
        return callback(*args)
    except Exception:
        # Missing evidence should be visible without turning an otherwise
        # successful training update into a new failure.
        _LOG.warning("RunCheck observation failed at %s", callback.__name__, exc_info=True)
        return None


def _directory(step):
    return Path(os.environ["RUN_CHECK_CAPTURE_DIR"]) / f"update-{step:08d}"


def selected_step(step):
    if not os.environ.get("RUN_CHECK_CAPTURE_DIR") or type(step) is not int or step < 0:
        return None
    configured = os.environ.get("RUN_CHECK_CAPTURE_STEPS")
    return step if configured is None or str(step) in configured.split(",") else None


def _identity(step):
    job = os.environ["SLURM_JOB_ID"]
    return {"job_id": job, "update_id": f"{job}:{step}", "policy_version": f"step-{step}",
            "worker_id": f"{job}:dp0:pp0:pcp0:tp0"}


def _checksum(value, *, normalized=True):
    import torch

    tensor = value.detach()
    if normalized:
        tensor = tensor.to(torch.bfloat16)
    payload = tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return hashlib.sha256(payload).hexdigest()


def _plan(step):
    _write(step, "plan", {**_identity(step), "schema_version": 1, "step": step,
                          "parameter": _PARAMETER, "requests": _REQUESTS})


def actor_weights(weights, step, enabled):
    step = selected_step(step) if enabled else None
    if step is None:
        return weights
    _observe(_plan, step)

    async def record():
        from verl.workers.rollout.utils import ensure_async_iterator

        async for name, weight in ensure_async_iterator(weights):
            if name == _PARAMETER:
                _observe(_record_actor, step, weight)
            yield name, weight

    return record()


def _record_actor(step, weight):
    _write(step, "actor", {**_identity(step), "digest": _checksum(weight)})


@contextmanager
def sender(step):
    token = _SENDER_STEP.set(step)
    try:
        yield
    finally:
        _SENDER_STEP.reset(token)


def record_transfer(name, buffer, metadata):
    step = _SENDER_STEP.get()
    if step is None or name != _PARAMETER:
        return
    _observe(_record_transfer, step, buffer, metadata)


def _record_transfer(step, buffer, metadata):
    import math

    offset = metadata["offset"]
    nbytes = math.prod(metadata["shape"]) * metadata["dtype"].itemsize
    packed = buffer[offset:offset + nbytes].view(metadata["dtype"]).view(metadata["shape"])
    actual_wire_digest = _checksum(packed, normalized=False)
    _write(step, "wire", {**_identity(step), "digest": actual_wire_digest, "nbytes": nbytes,
                          "dtype": str(packed.dtype), "shape": list(packed.shape)})
    _write(step, "transfer", {**_identity(step), "digest": _checksum(packed)})


def activate(worker, model, step):
    if step is not None:
        _observe(_activate, worker, model, step)


def _activate(worker, model, step):
    import torch

    runner = worker.model_runner
    parameter = model.get_parameter(_PARAMETER)
    if parameter.dtype != torch.bfloat16:
        raise ValueError("diagnostic parameter did not load as BF16")
    previous = getattr(runner, "_runcheck_active_policy", None)
    policy = _identity(step)["policy_version"]
    if str(step) == os.environ.get("RUN_CHECK_VALIDATION_STALE_STEP"):
        if previous is None:
            raise ValueError("stale-version control requires a previous publication")
        policy = previous
    runner._runcheck_active_policy = policy
    digest = _checksum(parameter, normalized=False)
    _write(step, "worker", {**_identity(step), "digest": digest})
    runner._runcheck_update = (step, parameter)
    runner._runcheck_first_requests = 0
    runner._runcheck_invalid_order = False
    if hasattr(runner, "_runcheck_original_execute"):
        return
    original = runner.execute_model
    runner._runcheck_original_execute = original

    @wraps(original)
    def execute(scheduler_output, *args, **kwargs):
        snapshot = _observe(_snapshot_requests, runner, scheduler_output)
        result = original(scheduler_output, *args, **kwargs)
        if snapshot:
            _observe(_save_requests, runner, snapshot)
        return result

    runner.execute_model = execute


def mark_request(params, step, request_id):
    step = selected_step(step)
    if step is None:
        return None
    _observe(_mark_request, params, step, request_id)
    return step


def _mark_request(params, step, request_id):
    tag = {"step": step, "request_id": request_id}
    params.extra_args = {**(params.extra_args or {}), "rl_runcheck_capture": tag}


def _snapshot_requests(runner, schedule):
    step, parameter = runner._runcheck_update
    remaining = _REQUESTS - runner._runcheck_first_requests
    if remaining <= 0 or runner._runcheck_invalid_order:
        return None
    ids = []
    for request in schedule.scheduled_new_reqs:
        if schedule.num_scheduled_tokens.get(request.req_id, 0) <= 0:
            continue
        params = request.sampling_params
        tag = (params.extra_args or {}).get("rl_runcheck_capture") if params is not None else None
        if not tag or tag.get("step") != step or not tag.get("request_id"):
            runner._runcheck_invalid_order = True
            _write(step, "request-coverage-error",
                   {**_identity(step), "reason": "first_scheduled_request_not_bound_to_update"})
            return None
        ids.append(tag["request_id"])
        if len(ids) == remaining:
            break
    if not ids:
        return None
    return step, runner._runcheck_active_policy, _checksum(parameter, normalized=False), ids


def _save_requests(runner, snapshot):
    step, policy, digest, ids = snapshot
    for request_id in ids:
        index = runner._runcheck_first_requests
        row = {**_identity(step), "request_id": request_id, "policy_version": policy,
               "weight_sha256": digest}
        _write(step, f"request-{index}", row)
        runner._runcheck_first_requests += 1


def record_trajectory(step, request_id, prompt, completion):
    if step is not None:
        _observe(_record_trajectory, step, request_id, prompt, completion)


def _record_trajectory(step, request_id, prompt, completion):
    for index in range(_REQUESTS):
        path = _directory(step) / f"request-{index}.json"
        if path.is_file() and json.loads(path.read_text())["request_id"] == request_id:
            row = {"job_id": _identity(step)["job_id"], "update_id": _identity(step)["update_id"],
                   "request_id": request_id, "prompt_ids": list(prompt), "response_ids": list(completion)}
            _write(step, f"trajectory-{index}", row)
            return
