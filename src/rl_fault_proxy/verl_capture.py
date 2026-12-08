"""Opt-in, rank-local gradient health capture at the unscaled pre-clip boundary.

Each record describes only this rank's local parameter gradients. Replicated
parameters may appear on several ranks; counts must not be added to infer global
parameter coverage. An observer error fails the opted-in training call promptly.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import threading
import uuid

from .contracts import ContractError
from .torch_observations import summarize_tensors


SOURCE_REVISION = "bfff4d90b911f412a0856abecffc15eeafb78977"
_STATE_ATTRIBUTE = "_rl_fault_proxy_capture"


def _file_stamp(info) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _configuration() -> tuple[Path, str]:
    directory = os.environ.get("RL_FAULT_PROXY_CAPTURE_DIR", "")
    run_id = os.environ.get("RL_FAULT_PROXY_RUN_ID", "")
    if not directory.strip() or not run_id.strip():
        raise ContractError("gradient capture requires nonempty capture directory and run ID")
    path = Path(directory)
    try:
        info = path.lstat()
    except OSError as exc:
        raise ContractError(f"gradient capture directory: {exc}") from exc
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise ContractError("gradient capture directory must be an existing owned nonsymlink directory")
    return path, run_id


def _rank(torch) -> int:
    distributed = torch.distributed
    return distributed.get_rank() if distributed.is_available() and distributed.is_initialized() else 0


def _append(state: dict, payload: bytes) -> None:
    path = state["path"]
    flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
    if state["inode"] is None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        if state["inode"] is not None:
            before = path.lstat()
            if not stat.S_ISREG(before.st_mode) or _file_stamp(before) != state["stamp"]:
                raise ContractError("gradient capture file changed")
        fd = os.open(path, flags, 0o600)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode):
                raise ContractError("gradient capture file is not regular")
            inode = (opened.st_dev, opened.st_ino)
            if state["inode"] is not None and _file_stamp(opened) != state["stamp"]:
                raise ContractError("gradient capture file changed")
            # One append syscall keeps each short JSONL record together.
            if os.write(fd, payload) != len(payload):
                raise OSError("short gradient capture write")
            state["inode"] = inode
            state["stamp"] = _file_stamp(os.fstat(fd))
        finally:
            os.close(fd)
    except BaseException:
        state["poisoned"] = True
        raise


def capture_gradients(engine) -> dict:
    """Append one local gradient-health record and return it.

    The caller must invoke this only at the explicitly patched, unscaled
    pre-clipping site. This function never changes gradients or optimizer state.
    """
    try:
        import torch
    except ImportError as exc:
        raise ContractError("PyTorch is required for gradient capture") from exc
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        DTensor = ()

    directory, run_id = _configuration()
    rank, pid, thread = _rank(torch), os.getpid(), threading.get_ident()
    state = getattr(engine, _STATE_ATTRIBUTE, None)
    if state is None:
        path = directory / f"rank-{rank}-pid-{pid}-{uuid.uuid4().hex}.jsonl"
        state = {"directory": directory, "run_id": run_id, "rank": rank,
                 "pid": pid, "thread": thread, "path": path, "inode": None,
                 "stamp": None, "seq": 0, "poisoned": False}
        setattr(engine, _STATE_ATTRIBUTE, state)
    if state["poisoned"]:
        raise ContractError("gradient capture is poisoned after an output failure")
    if ((directory, run_id, rank, pid, thread) !=
            (state["directory"], state["run_id"], state["rank"],
             state["pid"], state["thread"])):
        raise ContractError("gradient capture configuration or owner changed")

    selected = {}
    for name, parameter in engine.module.named_parameters():
        if parameter.requires_grad:
            gradient = parameter.grad
            selected[name] = (gradient.to_local() if isinstance(gradient, DTensor)
                              else gradient)
    if not selected:
        raise ContractError("gradient capture found no trainable parameters")
    record = {"protocol": "verl-gradient/v1", "source_revision": SOURCE_REVISION,
              "run_id": run_id, "rank": rank, "pid": pid, "seq": state["seq"],
              "phase": "unscaled_pre_clip", "health": summarize_tensors(selected)}
    payload = (json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
    _append(state, payload)
    state["seq"] += 1
    return record
