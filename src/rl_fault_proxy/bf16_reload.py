"""Check an archived TP=1 BF16 publication without rerunning its worker."""

import re

from .contracts import ContractError, number


CASES = ("healthy", "fault", "repaired")


def _digest(value, where, length=64):
    if not isinstance(value, str) or re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is None:
        raise ContractError(f"{where}: invalid digest")


def _tokens(value, where):
    if not isinstance(value, list) or not value or any(type(token) is not int or token < 0 for token in value):
        raise ContractError(f"{where}: expected a nonempty token list")


def _positive(value, where):
    if type(value) is not int or value <= 0:
        raise ContractError(f"{where}: expected positive integer")


def _readback(value, where):
    if not isinstance(value, dict) or value.get("dtype") != "bfloat16":
        raise ContractError(f"{where}: expected a BF16 worker readback")
    shape = value.get("shape")
    if not isinstance(shape, list) or len(shape) != 2:
        raise ContractError(f"{where}.shape: expected a matrix")
    for dimension in shape:
        _positive(dimension, f"{where}.shape")
    _positive(value.get("worker_pid"), f"{where}.worker_pid")
    _digest(value.get("sha256"), f"{where}.sha256")
    return value["worker_pid"], shape


def _read_scores(row, count):
    scores = row.get("logprob", {})
    if not isinstance(scores, dict):
        raise ContractError("logprob: expected object")
    for side in ("actor", "rollout"):
        if side not in scores:
            continue
        values = scores[side]
        if not isinstance(values, list) or len(values) != count:
            raise ContractError(f"logprob.{side}: expected one score per response token")
        for value in values:
            number(value, f"logprob.{side}")
    return [f"logprob.{side}" for side in ("actor", "rollout") if side not in scores]


def inspect(receipt, case):
    """Validate the captured envelope and find the first unresolved boundary for one arm."""
    if (receipt.get("schema") != "bf16-rollout-reload/v1"
            or receipt.get("transport") != "verl_bucketed_cuda_ipc"
            or type(receipt.get("tp")) is not int or receipt["tp"] != 1):
        raise ContractError("expected a bf16-rollout-reload/v1 TP=1 CUDA IPC receipt")
    _digest(receipt.get("config_sha256"), "config_sha256")
    _digest(receipt.get("model_revision"), "model_revision", 40)
    parameter = receipt.get("parameter")
    if not isinstance(parameter, str) or re.fullmatch(r"model\.layers\.[0-9]+\.mlp\.down_proj\.weight", parameter) is None:
        raise ContractError("parameter: expected a down_proj matrix")
    for field in ("prompt_ids", "response_ids"):
        _tokens(receipt.get(field), field)
    rows = receipt.get("records")
    if (not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows)
            or tuple(row.get("case") for row in rows) != CASES):
        raise ContractError("records: expected healthy, fault, and repaired publications")
    index = CASES.index(case)
    row = rows[index]
    if type(row.get("publication")) is not int or row["publication"] != index + 1:
        raise ContractError("publication: unexpected arm sequence")
    _positive(row.get("policy_version"), "policy_version")
    for field in ("actor_sha256", "sent_sha256"):
        if field in row:
            _digest(row[field], field)

    readbacks = ("before", "after", "after_forward")
    observed = [field for field in readbacks if field in row]
    identities = [_readback(row[field], field) for field in observed]
    if identities and any(identity != identities[0] for identity in identities):
        raise ContractError("readbacks refer to different workers or parameter shapes")
    missing_scores = _read_scores(row, len(receipt["response_ids"]))

    # The first incomplete stage takes precedence over any later mismatch.
    if "actor_sha256" not in row:
        return "actor", "missing_evidence", "Collect the actor's intended BF16 parameter digest."
    if "sent_sha256" not in row:
        return "publication", "missing_evidence", "Collect sent_sha256 from the actual publication payload."
    if row["sent_sha256"] != row["actor_sha256"]:
        return "publication", "failed_check", "The published parameter differs from the actor's intent. Check payload selection."
    missing = [field for field in readbacks if field not in row]
    if missing:
        return "worker_readback", "missing_evidence", "Collect worker readbacks: " + ", ".join(missing) + "."
    if any(row[field]["sha256"] != row["sent_sha256"] for field in ("after", "after_forward")):
        return "worker_readback", "failed_check", "The active worker parameter differs from the published payload."
    if missing_scores:
        return "token_logprob", "missing_evidence", "Collect fixed-token scores: " + ", ".join(missing_scores) + "."
    return None, None, "The actor, sent payload and worker digests agree, and fixed-token scores are present."
