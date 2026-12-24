"""Read a bounded receipt for one offline vLLM multimodal checkpoint reload."""

from pathlib import Path

from .contracts import ContractError, load_json_with_sha256, nonempty, object_keys

SCHEMA = "vllm-mm-reload-capture/v1"
FILENAME = "vllm-mm-reload.json"
STAGES = ("weight_reload", "prefix_cache_reset", "encoder_cache_reset", "first_request")
_RESET_STATES = {"completed", "failed", "not_called"}


def _digest(value, field):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)):
        raise ContractError(f"{field}: expected a lowercase SHA-256 digest")


def _response(response, field):
    object_keys(response, {"input_sha256", "output_sha256", "output_tokens", "finish_reason"}, set(), field)
    for key in ("input_sha256", "output_sha256"):
        _digest(response[key], f"{field}.{key}")
    if type(response["output_tokens"]) is not int or response["output_tokens"] < 0:
        raise ContractError(f"{field}.output_tokens: expected a nonnegative integer")
    nonempty(response["finish_reason"], f"{field}.finish_reason")


def inspect(path: Path, job_id: str | None) -> dict:
    receipt, digest = load_json_with_sha256(path / FILENAME)
    object_keys(receipt, {"schema", "run_id", "provenance", "image_sha256", "prompt_sha256",
                          "before", "stages"}, set(), "multimodal reload receipt")
    if receipt["schema"] != SCHEMA:
        raise ContractError(f"{FILENAME}: expected {SCHEMA}")
    nonempty(receipt["run_id"], "run_id")
    if job_id is not None and receipt["run_id"] != job_id:
        raise ContractError("multimodal reload receipt belongs to a different job")
    provenance = receipt["provenance"]
    hashes = {"phase_log_sha256", "runtime_log_sha256", "launcher_sha256", "checkpoint_manifest_sha256"}
    object_keys(provenance, hashes | {"model", "vllm", "torch", "device"}, set(), "provenance")
    for key in hashes:
        _digest(provenance[key], f"provenance.{key}")
    for key in ("model", "vllm", "torch", "device"):
        nonempty(provenance[key], f"provenance.{key}")
    for key in ("image_sha256", "prompt_sha256"):
        _digest(receipt[key], key)
    before = receipt["before"]
    if before is not None:
        _response(before, "before")

    saved = receipt["stages"]
    object_keys(saved, set(), set(STAGES), "stages")
    stages = {stage: saved.get(stage) for stage in STAGES}
    request = stages["first_request"]
    states = dict(stages)
    if request is not None:
        object_keys(request, {"state"}, {"response", "error"}, "first_request")
        state = request["state"]
        if state == "completed" and set(request) == {"state", "response"}:
            _response(request["response"], "first_request.response")
        elif state == "failed" and set(request) == {"state", "error"}:
            if request["error"] not in ("encoder_cache_miss", "engine_error"):
                raise ContractError("first_request.error: unsupported runtime observation")
        elif state != "submitted" or set(request) != {"state"}:
            raise ContractError("first_request: inconsistent state and outcome")
        states["first_request"] = state

    last = failure = None
    missing = [] if before is not None else ["before"]
    for stage, state in states.items():
        if state is None:
            if failure is None:
                missing.append(stage)
            continue
        if failure is not None:
            raise ContractError(f"{stage}: observed after {failure} failed in the same reload")
        if stage == "first_request":
            if state == "submitted":
                missing.append("first_request_terminal")
        else:
            allowed = {"completed", "failed"} if stage == "weight_reload" else _RESET_STATES
            if not isinstance(state, str) or state not in allowed:
                raise ContractError(f"{stage}: unsupported state")
        if state == "failed":
            failure = stage
        else:
            last = stage if state == "completed" else last
    response = request.get("response") if request is not None else None
    return {
        "run_id": receipt["run_id"],
        "source_sha256": {"receipt": digest},
        "last_verified_stage": last,
        "failed_stage": failure,
        "missing": missing,
        "summary": {
            **states,
            "first_request_error": request.get("error") if request is not None else None,
            "first_request_returned_tokens": response["output_tokens"] if response is not None else None,
            "matches_before": before == response if before is not None and response is not None else None,
            "provenance": provenance,
        },
    }
