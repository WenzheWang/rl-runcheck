"""Replay one sender and two native rollout receivers through a sampled publication."""

from __future__ import annotations

import math
import re

from .contracts import ContractError


SCHEMA = "nccl-publication/v1"
ARCHIVE_SHA256 = "59b862b8655a8ced6c7ef193163e01f1a9721fd8bfc247cf010a2c997751b0f4"
REPLICAS = ("0", "1")


class _Missing(Exception):
    pass


def _pick(record, field, path):
    if not isinstance(record, dict):
        raise ContractError(f"{path}: expected an object")
    if field not in record or record[field] is None:
        raise _Missing(f"{path}.{field}")
    return record[field]


def _integer(value, path, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ContractError(f"{path}: expected an integer of at least {minimum}")
    return value


def _checksum(value, path):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ContractError(f"{path}: expected a SHA-256 digest")
    return value


def _measurement(weights, path):
    count = _integer(_pick(weights, "bytes", path), f"{path}.bytes", minimum=1)
    return count, _checksum(_pick(weights, "sha256", path), f"{path}.sha256")


def _identity(row, run_id, epoch, replica, worker):
    if not isinstance(row, dict):
        raise ContractError(f"replica {replica}: expected an object")
    identity = (row.get("run_id"), row.get("epoch"), row.get("replica"), row.get("worker"))
    if (identity != (run_id, epoch, replica, worker) or type(row.get("epoch")) is not int
            or type(row.get("worker")) is not int):
        raise ContractError(f"replica {replica}: receipt belongs to a different run, epoch, or worker")


def _delta(observation, path):
    before = _pick(observation, "before", path)
    after = _pick(observation, "after", path)
    deltas, missing = [], None
    for field in ("submissions", "tokens"):
        try:
            if field == "tokens":
                labels = _pick(before, "labels", f"{path}.before")
                if not isinstance(labels, dict) or not labels or labels != _pick(after, "labels", f"{path}.after"):
                    raise ContractError(f"{path}: native counter identity changed")
            a = _integer(_pick(before, field, f"{path}.before"), f"{path}.before.{field}")
            b = _integer(_pick(after, field, f"{path}.after"), f"{path}.after.{field}")
        except _Missing as error:
            missing = error
            deltas.append(None)
            continue
        if b < a:
            raise ContractError(f"{path}: native counter regressed")
        deltas.append(b - a)
    return tuple(deltas), missing


def _trajectory(observation, path):
    ids = _pick(observation, "tokens", path)
    scores = _pick(observation, "logprobs", path)
    if (not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids)
            or not isinstance(scores, list)
            or any(type(score) not in (int, float) or not math.isfinite(score) for score in scores)):
        raise ContractError(f"{path}: expected valid token IDs and finite logprobs")
    return ids, scores


def _failed(stage, detail, replica=None):
    return "failed_check", stage, detail, replica


def _blocked_probes(update, run_id, epoch, roster):
    probes = update.get("blocked_probes", [])
    if not isinstance(probes, list):
        raise ContractError("blocked_probes: expected a list")
    first_leak, missing = None, None
    for index, probe in enumerate(probes):
        path = f"blocked_probes.{index}"
        replica = _pick(probe, "replica", path)
        if replica not in REPLICAS:
            raise ContractError(f"{path}: unexpected replica")
        _identity(probe, run_id, epoch, replica, roster[replica])
        try:
            deltas, incomplete = _delta(probe, path)
        except _Missing as error:
            missing = error
            continue
        if any(delta for delta in deltas) and first_leak is None:
            first_leak = _failed("native_generation", "Inspect the rejected request's native counters.", replica)
        missing = missing or incomplete
    if first_leak is not None:
        return first_leak
    if missing is not None:
        raise missing
    return None


def _inspect(receipt, epoch):
    if _pick(receipt, "schema", "receipt") != SCHEMA:
        raise ContractError("unsupported NCCL publication schema")
    run_id = _pick(receipt, "run_id", "receipt")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ContractError("invalid publication run ID")
    target = _measurement(_pick(receipt, "publisher", "receipt"), "publisher")
    roster = _pick(receipt, "workers", "receipt")
    if not isinstance(roster, dict) or roster.keys() != set(REPLICAS):
        raise ContractError("expected exactly two declared replicas")
    workers = [_integer(roster[rank], f"workers.{rank}", minimum=1) for rank in REPLICAS]
    if len(set(workers)) != 2:
        raise ContractError("worker identities must be distinct")
    update = _pick(_pick(receipt, "epochs", "receipt"), str(epoch), "epochs")
    if type(_pick(update, "epoch", "update")) is not int or update["epoch"] != epoch:
        raise ContractError("selected epoch and receipt epoch differ")
    replicas = _pick(update, "receivers", "update")
    if not isinstance(replicas, dict) or replicas.keys() - set(REPLICAS):
        raise ContractError("unexpected receiver")
    for rank, row in replicas.items():
        if not isinstance(row, dict):
            raise ContractError(f"replica {rank}: expected an object")
        _identity(row, run_id, epoch, rank, roster[rank])

    leak = _blocked_probes(update, run_id, epoch, roster)
    if leak is not None:
        return leak

    sent = _pick(update, "sender", "update")
    phase = _pick(sent, "state", "sender")
    if phase not in ("withheld", "sent"):
        raise ContractError("unknown sender state")
    if phase == "sent":
        send_epoch = _pick(sent, "epoch", "sender")
        if type(send_epoch) is not int or (sent.get("run_id"), send_epoch) != (run_id, epoch):
            raise ContractError("sender receipt belongs to a different run or epoch")
    for rank in REPLICAS:
        row = _pick(replicas, rank, "receivers")
        paused = _pick(row, "pause_confirmed", f"receivers.{rank}")
        if type(paused) is not bool:
            raise ContractError(f"replica {rank}: expected a boolean pause acknowledgement")
        if not paused:
            detail = ("Collect a positive pause acknowledgement before starting NCCL."
                      if phase == "withheld" else "Stop publication. NCCL started before all pauses were confirmed.")
            return _failed("pause", detail, rank)
    if phase == "withheld":
        return _failed("sender", "Both replicas confirmed pause, but publication did not start.")
    if _measurement(sent, "sender") != target:
        return _failed("sender", "Compare the source tensor with the expected publisher digest.")

    for rank in REPLICAS:
        path = f"receivers.{rank}"
        wire = _pick(replicas[rank], "wire", path)
        _identity(wire, run_id, epoch, rank, roster[rank])
        if _measurement(wire, f"{path}.wire") != target:
            return _failed("nccl_receive", "Compare the completed NCCL receive with the sender.", rank)
    for rank in REPLICAS:
        path = f"receivers.{rank}"
        ipc = _pick(replicas[rank], "ipc", path)
        _identity(ipc, run_id, epoch, rank, roster[rank])
        ipc_state = _pick(ipc, "state", f"{path}.ipc")
        if ipc_state == "skipped":
            return _failed("cuda_ipc", "Inspect why the receiver skipped the IPC handoff after NCCL.", rank)
        if ipc_state != "packed":
            raise ContractError(f"{path}.ipc: unknown handoff state")
        if _measurement(ipc, f"{path}.ipc") != target:
            return _failed("cuda_ipc", "Check the CUDA IPC buffer against the completed NCCL receive.", rank)
    for rank in REPLICAS:
        path = f"receivers.{rank}"
        active = _pick(replicas[rank], "active", path)
        _identity(active, run_id, epoch, rank, roster[rank])
        if _checksum(_pick(active, "sha256", f"{path}.active"), f"{path}.active.sha256") != target[1]:
            return _failed("worker_readback", "Check the parameter the native vLLM worker actually loaded.", rank)

    trajectories, requests = [], set()
    for rank in REPLICAS:
        path = f"receivers.{rank}.first_request"
        request = _pick(replicas[rank], "first_request", f"receivers.{rank}")
        _identity(request, run_id, epoch, rank, roster[rank])
        lease = _pick(request, "lease_epoch", path)
        if type(lease) is not int or lease != epoch:
            return _failed("receiver_admission", "Capture the first request using the current publication lease.", rank)
        request_id = _pick(request, "request_id", path)
        if not isinstance(request_id, str) or not request_id or request_id in requests:
            raise ContractError(f"{path}: invalid or duplicate request ID")
        requests.add(request_id)
        ids, scores = _trajectory(request, path)
        deltas, missing = _delta(request, path)
        if missing:
            raise missing
        if deltas != (1, len(ids)) or not ids or len(scores) != len(ids):
            return _failed("native_generation", "Recompute submissions, generated tokens, and logprobs.", rank)
        trajectories.append((ids, scores))
    if trajectories[0] != trajectories[1]:
        return _failed("token_logprob", "Compare native scores on the same prompt and weight version.")
    return None, None, "NCCL, CUDA IPC, worker readback, and the first two requests agree.", None


def inspect(receipt, epoch):
    try:
        return _inspect(receipt, epoch)
    except _Missing as error:
        return "missing_evidence", "receipt", f"Collect {error}.", None


def project_archive(receipt):
    """Project the checksum-pinned original device probe without publishing its raw fields."""
    run_id = receipt["job"]
    result = {"schema": SCHEMA, "run_id": run_id,
              "publisher": {"sha256": receipt["sender"]["digest"], "bytes": receipt["sender"]["bytes"]},
              "workers": {rank: receipt["initial"][rank]["pid"] for rank in REPLICAS}, "epochs": {}}

    def counters(before, after, rank, epoch, lease):
        return {"run_id": run_id, "epoch": epoch, "replica": rank, "worker": result["workers"][rank],
                "lease_epoch": lease, "before": before, "after": after}

    source = (receipt["no_pause"], receipt["stale"], receipt["final"])
    for epoch, states in enumerate(source, 1):
        sent = next((row for row in receipt["sender_rounds"] if row["epoch"] == epoch), None)
        frame = {"epoch": epoch, "sender": {"state": "sent", "run_id": run_id, **sent} if sent else {"state": "withheld"},
                 "receivers": {}, "blocked_probes": []}
        for rank in REPLICAS:
            state = states[rank]
            ack = state["abort_receipt"]
            paused = bool(ack and ack["epoch"] == epoch and ack["paused"])
            bound = {"run_id": run_id, "epoch": state["epoch"], "replica": str(state["replica"]),
                     "worker": state["worker"]}
            row = {**bound, "pause_confirmed": paused, "active": {**bound, "sha256": state["digest"]}}
            transfer = next((item for item in state["transfers"] if item["epoch"] == epoch), None)
            if transfer is not None:
                row["wire"] = {**bound, **transfer["wire"]}
                row["ipc"] = ({"state": "packed", **bound, **transfer["ipc"][0]}
                              if transfer["ipc"] else {"state": "skipped", **bound})
            if epoch == 2 and rank == "0":
                frame["blocked_probes"].append(counters(
                    state["native"], receipt["stale_after_request"][rank]["native"], rank, epoch, epoch))
            elif epoch == 3:
                before = receipt["after_stale_handle"][rank]["native"]
                if rank == "0":
                    frame["blocked_probes"].append(counters(
                        receipt["before_stale_handle"][rank]["native"], before, rank, epoch, 0))
                request = receipt["outputs"][int(rank)]
                row["first_request"] = {**counters(before, state["native"], rank, epoch, request["epoch"]),
                                        "request_id": request["request_id"], "replica": str(request["replica"]),
                                        "worker": request["worker"], "epoch": request["global_steps"],
                                        "tokens": request["tokens"], "logprobs": request["logprobs"]}
            frame["receivers"][rank] = row
        result["epochs"][str(epoch)] = frame
    return result
